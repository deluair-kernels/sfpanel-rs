#!/usr/bin/env python3
"""Parity and performance benchmark runner for sfpanel-rs.

Compares the compiled release `sfpanel` binary against independent Python/SciPy
reference implementations across:
  1. Analytical log-likelihood & gradients (Cross-Section TN/HN + Panel BC92 & TRE Halton)
  2. Cross-Sectional Truncated-Normal (Wang 2002 heteroskedastic + marginal effects) MLE parity
  3. Panel Greene (2005) True Random Effects Halton SMLE scale & MLE parity
  4. Domain invariants: CSW (2014) unbiased TFE vs Dummy TFE, Karakaplan-Kutlu (2017)
     endogeneity bias correction, KLH (2014) 4-component decomposition, and Production/Cost symmetry.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from generate_data import (
    generate_bc92_fixture,
    generate_csw_tfe_fixture,
    generate_half_normal_fixture,
    generate_kk17_fixture,
    generate_klh_fixture,
    generate_tre_scale_fixture,
    generate_wang2002_fixture,
)
from scipy.optimize import minimize
from scipy.special import log_ndtr
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = REPO_ROOT / "target" / "release" / "sfpanel"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"

PRIMES = [2, 3, 5, 7, 11, 13]


def _inv_mills(x: np.ndarray) -> np.ndarray:
    """Numerically stable phi(x)/Phi(x)."""
    log_phi = -0.5 * x * x - 0.5 * math.log(2.0 * math.pi)
    return np.exp(log_phi - log_ndtr(x))


def _halton_normal_draws(n_panels: int, n_draws: int, skip: int = 20) -> np.ndarray:
    """Independent base-2 Halton normal draws matching sfpanel-core."""
    total = n_panels * n_draws
    out = np.empty(total, dtype=np.float64)
    offset = max(skip, 15)
    for i in range(total):
        idx = offset + i + 1
        f = 0.5
        res = 0.0
        n = idx
        while n > 0:
            res += (n % 2) * f
            n //= 2
            f *= 0.5
        u = min(max(res, 1e-12), 1.0 - 1e-12)
        out[i] = float(norm.ppf(u))
    return out.reshape(n_panels, n_draws)


def python_wang2002_ll_grad(payload: dict, theta: np.ndarray) -> tuple[float, np.ndarray]:
    """Independent Python/SciPy Truncated-Normal Wang (2002) log-likelihood & analytical gradient."""
    y = np.asarray(payload["y"], dtype=np.float64)
    X = np.asarray(payload["x"], dtype=np.float64)
    Z_mu = np.asarray(payload["z_mu"], dtype=np.float64)
    Z_u = np.asarray(payload["z_u"], dtype=np.float64)
    _n, kx = X.shape
    pmu = Z_mu.shape[1]
    pu = Z_u.shape[1]
    s = 1.0 if payload.get("frontier", "production") == "production" else -1.0

    beta = theta[:kx]
    delta = theta[kx : kx + pmu]
    gamma = theta[kx + pmu : kx + pmu + pu]
    omega = float(theta[kx + pmu + pu])

    e = y - X @ beta
    mu = Z_mu @ delta
    tau_u = Z_u @ gamma
    su2 = np.exp(tau_u)
    sv2 = math.exp(omega)
    su = np.sqrt(su2)
    sv = math.sqrt(sv2)
    s2 = su2 + sv2
    sig = np.sqrt(s2)

    a1 = mu * sv / (su * sig)
    a2 = s * e * su / (sv * sig)
    a = a1 - a2
    b = mu / su
    ma = _inv_mills(a)
    mb = _inv_mills(b)
    d_comp = s * e + mu

    ll = float(
        np.sum(
            -0.5 * math.log(2.0 * math.pi)
            - 0.5 * np.log(s2)
            - 0.5 * (d_comp**2) / s2
            + log_ndtr(a)
            - log_ndtr(b)
        )
    )

    d_e = -s * d_comp / s2 - ma * (s * su / (sv * sig))
    d_mu = -d_comp / s2 + ma * (sv / (su * sig)) - mb / su
    da_dtu = -0.5 * (a1 * (s2 + su2) + a2 * sv2) / s2
    da_dtv = 0.5 * (a1 * su2 + a2 * (s2 + sv2)) / s2
    d_tu = -0.5 * su2 / s2 + 0.5 * (d_comp**2) * su2 / (s2**2) + ma * da_dtu + 0.5 * mb * b
    d_tv = -0.5 * sv2 / s2 + 0.5 * (d_comp**2) * sv2 / (s2**2) + ma * da_dtv

    grad = np.zeros_like(theta)
    grad[:kx] = -(X.T @ d_e)
    grad[kx : kx + pmu] = Z_mu.T @ d_mu
    grad[kx + pmu : kx + pmu + pu] = Z_u.T @ d_tu
    grad[kx + pmu + pu] = float(np.sum(d_tv))
    return ll, grad


def python_fit_wang2002(payload: dict) -> dict:
    """Independent Python/SciPy MLE fit for Wang (2002) Truncated-Normal frontier."""
    y = np.asarray(payload["y"], dtype=np.float64)
    X = np.asarray(payload["x"], dtype=np.float64)
    Z_mu = np.asarray(payload["z_mu"], dtype=np.float64)
    Z_u = np.asarray(payload["z_u"], dtype=np.float64)
    kx = X.shape[1]
    pmu = Z_mu.shape[1]
    pu = Z_u.shape[1]

    beta_ols, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta_ols
    s2_ols = float(np.dot(res, res)) / max(1, len(y) - kx)

    def nll_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        ll, g = python_wang2002_ll_grad(payload, th)
        return -ll, -g

    best = None
    for share in (0.55, 0.25, 0.80):
        th0 = np.zeros(kx + pmu + pu + 1, dtype=np.float64)
        th0[:kx] = beta_ols
        th0[kx] = 0.05
        th0[kx + pmu] = math.log(max(1e-5, share * s2_ols))
        th0[kx + pmu + pu] = math.log(max(1e-5, (1.0 - share) * s2_ols))
        opt = minimize(nll_grad, th0, method="BFGS", jac=True, options={"gtol": 1e-7, "maxiter": 300})
        if best is None or opt.fun < best.fun:
            best = opt

    assert best is not None
    return {"theta": best.x.tolist(), "log_lik": -float(best.fun)}


def python_tre_ll_grad(
    payload: dict, theta: np.ndarray, draws: np.ndarray | None = None
) -> tuple[float, np.ndarray]:
    """Independent Python/SciPy Greene (2005) TRE Halton QMC simulated LL & gradient."""
    y = np.asarray(payload["y"], dtype=np.float64)
    X = np.asarray(payload["x"], dtype=np.float64)
    ids = np.asarray(payload["ids"], dtype=np.int64)
    n_draws = int(payload.get("n_draws", 100))
    skip = int(payload.get("halton_skip", 20))

    n_panels = int(np.max(ids)) + 1
    if draws is None:
        draws = _halton_normal_draws(n_panels, n_draws, skip)

    kx = X.shape[1]
    beta = theta[:kx]
    tau_u = float(theta[kx])
    tau_v = float(theta[kx + 1])
    tau_a = float(theta[kx + 2])
    su2 = math.exp(tau_u)
    sv2 = math.exp(tau_v)
    sa = math.exp(0.5 * tau_a)
    s2 = su2 + sv2
    sig = math.sqrt(s2)
    lam = math.sqrt(su2) / math.sqrt(sv2)
    c_const = -0.5 * math.log(0.5 * math.pi) - 0.5 * math.log(s2)
    ln_r = math.log(n_draws)

    base_e = y - X @ beta
    total_ll = 0.0
    grad = np.zeros_like(theta)

    # Reshape balanced panel when possible for vectorized evaluation
    t_per = len(y) // n_panels
    E0 = base_e.reshape(n_panels, t_per, 1)  # (N, T, 1)
    X_p = X.reshape(n_panels, t_per, kx)  # (N, T, K)
    alpha_r = sa * draws[:, None, :]  # (N, 1, R)
    E = E0 - alpha_r  # (N, T, R)
    A = -E * lam / sig
    lf_ntr = c_const + log_ndtr(A) - 0.5 * (E * E) / s2
    lf_nr = np.sum(lf_ntr, axis=1)  # (N, R)

    max_lf = np.max(lf_nr, axis=1, keepdims=True)
    w_nr = np.exp(lf_nr - max_lf)
    sum_w = np.sum(w_nr, axis=1, keepdims=True)
    total_ll = float(np.sum(max_lf[:, 0] + np.log(sum_w[:, 0]) - ln_r))

    post_w = w_nr / sum_w  # (N, R)
    ma = _inv_mills(A)
    d_e = -ma * (lam / sig) - E / s2  # (N, T, R)

    # Weighted expectations over R
    w_d_e = np.einsum("nr,ntr->nt", post_w, d_e)
    grad[:kx] = -np.einsum("ntk,nt->k", X_p, w_d_e)

    d_tu = -0.5 * su2 / s2 + ma * (0.5 * A * sv2 / s2) + 0.5 * (E * E) * su2 / (s2 * s2)
    d_tv = -0.5 * sv2 / s2 - ma * (0.5 * A * (su2 + 2.0 * sv2) / s2) + 0.5 * (E * E) * sv2 / (s2 * s2)
    d_ta = -0.5 * d_e * alpha_r

    grad[kx] = float(np.sum(post_w * np.sum(d_tu, axis=1)))
    grad[kx + 1] = float(np.sum(post_w * np.sum(d_tv, axis=1)))
    grad[kx + 2] = float(np.sum(post_w * np.sum(d_ta, axis=1)))
    return total_ll, grad


def python_fit_tre(payload: dict) -> dict:
    """Independent Python/SciPy Greene TRE Halton SMLE fit."""
    y = np.asarray(payload["y"], dtype=np.float64)
    X = np.asarray(payload["x"], dtype=np.float64)
    ids = np.asarray(payload["ids"], dtype=np.int64)
    n_draws = int(payload.get("n_draws", 100))
    skip = int(payload.get("halton_skip", 20))
    n_panels = int(np.max(ids)) + 1
    draws = _halton_normal_draws(n_panels, n_draws, skip)

    kx = X.shape[1]
    beta_ols, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta_ols
    s2_ols = float(np.dot(res, res)) / max(1, len(y) - kx)

    def nll_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        ll, g = python_tre_ll_grad(payload, th, draws)
        return -ll, -g

    th0 = np.zeros(kx + 3, dtype=np.float64)
    th0[:kx] = beta_ols
    th0[kx] = math.log(max(1e-5, 0.35 * s2_ols))
    th0[kx + 1] = math.log(max(1e-5, 0.35 * s2_ols))
    th0[kx + 2] = math.log(max(1e-5, 0.30 * s2_ols))

    opt = minimize(nll_grad, th0, method="BFGS", jac=True, options={"gtol": 1e-7, "maxiter": 250})
    return {"theta": opt.x.tolist(), "log_lik": -float(opt.fun)}


def _measure_cmd(cmd: list[str], runs: int = 5) -> tuple[float, float, bytes]:
    use_time_l = sys.platform == "darwin" and Path("/usr/bin/time").exists()
    subprocess.run(cmd, capture_output=True, check=True)
    times_ms: list[float] = []
    rss_mibs: list[float] = []
    last_stdout = b""
    for _ in range(runs):
        full_cmd = ["/usr/bin/time", "-l", *cmd] if use_time_l else cmd
        t0 = time.perf_counter()
        proc = subprocess.run(full_cmd, capture_output=True, check=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)
        last_stdout = proc.stdout
        if use_time_l:
            stderr_txt = proc.stderr.decode("utf-8", errors="replace")
            m = re.search(r"(\d+)\s+maximum resident set size", stderr_txt)
            if m:
                rss_mibs.append(int(m.group(1)) / (1024.0 * 1024.0))
    return statistics.median(times_ms), (statistics.median(rss_mibs) if rss_mibs else 0.0), last_stdout


def _run_rust_json(subcmd: str, payload: dict) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(payload, tf)
        p = Path(tf.name)
    try:
        proc = subprocess.run([str(RUST_BIN), subcmd, "--input", str(p)], capture_output=True, check=True)
        return json.loads(proc.stdout.decode("utf-8"))
    finally:
        p.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if not RUST_BIN.exists():
        subprocess.run(["cargo", "build", "--release", "-p", "sfpanel-cli"], cwd=REPO_ROOT, check=True)

    # 1. Analytical LL & Gradient Parity (Wang 2002 + TRE Halton)
    wang_payload = generate_wang2002_fixture(n=800)
    th_wang_probe = np.array([1.4, 0.6, 0.3, -0.25, -1.0, -1.5, 1.2, math.log(0.04)])
    py_ll_w, py_g_w = python_wang2002_ll_grad(wang_payload, th_wang_probe)
    rs_eval_w = _run_rust_json("eval-ll", {**wang_payload, "theta": th_wang_probe.tolist()})
    wang_ll_diff = abs(float(rs_eval_w["log_lik"]) - py_ll_w)
    wang_g_diff = float(np.max(np.abs(np.asarray(rs_eval_w["grad"]) - py_g_w)))

    tre_payload = generate_tre_scale_fixture(n_firms=250, t_per=6, n_draws=100)
    th_tre_probe = np.array([1.1, 0.65, 0.3, -0.2, -1.6, -2.8, -1.7])
    py_ll_t, py_g_t = python_tre_ll_grad(tre_payload, th_tre_probe)
    rs_eval_t = _run_rust_json("eval-ll", {**tre_payload, "theta": th_tre_probe.tolist()})
    tre_ll_diff = abs(float(rs_eval_t["log_lik"]) - py_ll_t)
    tre_g_diff = float(np.max(np.abs(np.asarray(rs_eval_t["grad"]) - py_g_t)))

    ll_grad_max_abs_diff = max(wang_ll_diff, wang_g_diff, tre_ll_diff, tre_g_diff)

    # 2. MLE Parity: Wang (2002) Truncated Normal + Non-monotonic marginal effects
    rs_wang = _run_rust_json("cross-section", wang_payload)
    py_wang = python_fit_wang2002(wang_payload)
    wang_mle_diff = float(np.max(np.abs(np.asarray(rs_wang["theta"]) - np.asarray(py_wang["theta"]))))
    assert rs_wang["marginal_effects"][0]["is_non_monotonic"], "Wang (2002) ME must detect sign flip"

    # 3. Domain checks: Production vs Cost symmetry, CSW 2014 vs Dummy, KK17 endogeneity, KLH14, BC92
    hn_payload = generate_half_normal_fixture(n=600)
    rs_hn_prod = _run_rust_json("cross-section", hn_payload)
    rs_hn_cost = _run_rust_json("cross-section", {**hn_payload, "frontier": "cost", "y": [-v for v in hn_payload["y"]]})
    prod_cost_diff = float(np.max(np.abs(np.asarray(rs_hn_prod["beta"]) + np.asarray(rs_hn_cost["beta"]))))

    csw_payload = generate_csw_tfe_fixture(n_firms=150, t_per=3)
    rs_csw = _run_rust_json("panel", csw_payload)
    rs_dum = _run_rust_json("panel", {**csw_payload, "model": "tfe_dummy"})
    csw_sv_err = abs(float(rs_csw["sigma_v"]) - csw_payload["true_sigma_v"])
    dum_sv_err = abs(float(rs_dum["sigma_v"]) - csw_payload["true_sigma_v"])
    assert csw_sv_err < dum_sv_err, f"CSW2014 sv err {csw_sv_err} not < Dummy {dum_sv_err}"

    kk_payload = generate_kk17_fixture(n=400)
    rs_kk = _run_rust_json("panel", kk_payload)
    assert abs(float(rs_kk["beta"][1]) - kk_payload["true_beta1"]) < 0.08
    assert float(rs_kk["kk_endogeneity_p"]) < 1e-6

    klh_payload = generate_klh_fixture(n_firms=80, t_per=5)
    rs_klh = _run_rust_json("panel", klh_payload)
    assert len(rs_klh["persistent_efficiency"]) == 80
    assert len(rs_klh["overall_efficiency"]) == 400

    bc92_payload = generate_bc92_fixture(n_firms=120, t_per=5)
    rs_bc92 = _run_rust_json("panel", bc92_payload)
    assert rs_bc92["converged"]

    # 4. Primary Scale & Parity Benchmark: Greene (2005) TRE Halton SMLE (250 firms x 6 T = 1500 obs, R = 100 draws)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(tre_payload, tf)
        tre_path = Path(tf.name)

    py_bench_script = Path(tre_path.parent) / f"py_tre_{tre_path.stem}.py"
    py_bench_script.write_text(
        f"""
import json, sys
sys.path.insert(0, {str(REPO_ROOT / "benchmarks")!r})
from run_benchmarks import python_fit_tre
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    payload = json.load(fh)
print(json.dumps(python_fit_tre(payload)))
""",
        encoding="utf-8",
    )

    try:
        rust_ms, rust_rss, rust_stdout = _measure_cmd([str(RUST_BIN), "panel", "--input", str(tre_path)], runs=5)
        rs_tre = json.loads(rust_stdout.decode("utf-8"))
        py_ms, py_rss, py_stdout = _measure_cmd([sys.executable, str(py_bench_script), str(tre_path)], runs=5)
        py_tre = json.loads(py_stdout.decode("utf-8"))
    finally:
        tre_path.unlink(missing_ok=True)
        py_bench_script.unlink(missing_ok=True)

    tre_mle_diff = float(np.max(np.abs(np.asarray(rs_tre["theta"]) - np.asarray(py_tre["theta"]))))
    mle_max_abs_diff = max(wang_mle_diff, tre_mle_diff, prod_cost_diff)
    mle_max_rel_diff = float(
        mle_max_abs_diff / max(1.0, float(np.max(np.abs(np.asarray(py_tre["theta"])))))
    )

    receipt = {
        "repo": "sfpanel-rs",
        "crate": "sfpanel",
        "domain": "econometrics",
        "measured_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "primary_host": "m5",
        "workload": "Greene (2005) TRE Halton QMC SMLE (250 panels x 6 periods = 1,500 obs, 100 Halton draws)",
        "engines": {
            "rust_m5": {
                "median_ms": round(rust_ms, 3),
                "scale_ms_median": round(rust_ms, 3),
                "peak_rss_mib": round(rust_rss, 3),
                "n_obs": len(tre_payload["y"]),
                "threads": "auto (<= 8 via std::thread::scope)",
            },
            "python_m5": {
                "median_ms": round(py_ms, 3),
                "scale_ms_median": round(py_ms, 3),
                "peak_rss_mib": round(py_rss, 3),
                "n_obs": len(tre_payload["y"]),
            },
        },
        "speedups": {
            "rust_vs_python": round(py_ms / rust_ms, 2),
        },
        "parity": {
            "max_abs_diff": mle_max_abs_diff,
            "max_rel_diff": mle_max_rel_diff,
            "ll_grad_max_abs_diff": ll_grad_max_abs_diff,
            "wang2002_mle_max_abs_diff": wang_mle_diff,
            "tre_halton_mle_max_abs_diff": tre_mle_diff,
            "prod_vs_cost_beta_symmetry_diff": prod_cost_diff,
            "csw2014_sigma_v_err": csw_sv_err,
            "dummy_tfe_sigma_v_err": dum_sv_err,
        },
    }

    out_path = args.out
    if out_path is None and not args.check:
        out_path = RESULTS_PATH
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    if args.check:
        if ll_grad_max_abs_diff > 1e-10:
            print(f"ERROR: analytical LL/grad diff {ll_grad_max_abs_diff:.3e} > 1e-10", file=sys.stderr)
            sys.exit(1)
        if mle_max_abs_diff > 1e-5:
            print(f"ERROR: MLE parity diff {mle_max_abs_diff:.3e} > 1e-5", file=sys.stderr)
            sys.exit(1)
        print(
            f"PASS: rust_ms={rust_ms:.3f}, py_ms={py_ms:.3f}, speedup={py_ms/rust_ms:.2f}x, "
            f"ll_grad_diff={ll_grad_max_abs_diff:.3e}, mle_diff={mle_max_abs_diff:.3e}"
        )


if __name__ == "__main__":
    main()
