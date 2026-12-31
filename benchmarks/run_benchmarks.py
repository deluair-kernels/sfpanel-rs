#!/usr/bin/env python3
"""Multi-engine same-host benchmark and parity verification runner for sfpanel-rs.

Benchmarks and verifies sfpanel-rs against real same-host incumbents on Apple Silicon:
  - Rust (`sfpanel-core` in-process kernel via `sfpanel bench` + CLI wall-clock)
  - Symmetric C11 (`clang -O3 -mcpu=native -pthread`, in-process)
  - Actual StataNow 19.5 SE (`frontier` / `xtfrontier`, compute-only `timer on 1` + wall-clock)
  - Actual R 4.6.2 (`Rscript`, vectorized analytical LL/grad `optim`/`nlminb` + wall-clock)
  - Actual Python 3.12 (`numpy`/`scipy` vectorized BFGS + wall-clock)

Workloads (all anchored to real public empirical data in `data/`):
  1. cms_hcris_exp       : CMS FY 2024 HCRIS Hospital Cost Frontier (N = 2,977, Exponential)
  2. chilean_pitt_lee_tn : Chilean Manufacturing Plant Panel (N = 2,544, 497 plants, Pitt-Lee TN)
  3. chilean_tre_halton  : Chilean Manufacturing Plant Panel (N = 2,544, 497 plants, Greene TRE R=100)
  4. scale_cms_100k      : 100,000-row Hospital Cost Frontier sampled from CMS HCRIS FY 2024
  5. scale_tre_10k       : 1,000 panels x 10 periods = 10,000 obs x 100 Halton draws TRE SMLE
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from generate_data import (
    generate_csw_tfe_fixture,
    generate_half_normal_fixture,
    generate_kk17_fixture,
    generate_wang2002_fixture,
)
from scipy.optimize import minimize
from scipy.special import log_ndtr
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RUST_BIN = REPO_ROOT / "target" / "release" / "sfpanel"
C_SRC = REPO_ROOT / "benchmarks" / "bench_c.c"
C_BIN = REPO_ROOT / "benchmarks" / "bench_c"
STATA_DO = REPO_ROOT / "benchmarks" / "bench_stata.do"
R_SCRIPT = REPO_ROOT / "benchmarks" / "bench_r.R"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"

STATA_BIN_CANDIDATES = [
    Path("/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se"),
    Path("/Applications/Stata/StataSE.app/Contents/MacOS/stata-se"),
]


def _find_stata() -> Path | None:
    for p in STATA_BIN_CANDIDATES:
        if p.exists():
            return p
    found = shutil.which("stata-se")
    return Path(found) if found else None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _inv_mills(x: np.ndarray) -> np.ndarray:
    log_phi = -0.5 * x * x - 0.5 * math.log(2.0 * math.pi)
    return np.exp(log_phi - log_ndtr(x))


def _halton_normal_draws(n_panels: int, n_draws: int, skip: int = 20) -> np.ndarray:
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


def load_cms_hcris() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Loads real CMS FY 2024 HCRIS short-term acute care hospital cost data."""
    y_list, x_rows, z_rows, cl_list = [], [], [], []
    with (DATA_DIR / "cms_hcris_fy2024_sth.csv").open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            y_list.append(math.log(float(row["total_costs"])))
            x_rows.append(
                [
                    1.0,
                    math.log(float(row["discharges"])),
                    math.log(float(row["outpatient_charges"])),
                    math.log(float(row["beds"])),
                    math.log(float(row["wage_fte"])),
                ]
            )
            z_rows.append([1.0, float(row["rural"]), float(row["teaching"])])
            cl_list.append(int(float(row["cluster_id"])))
    return (
        np.asarray(y_list, dtype=np.float64),
        np.asarray(x_rows, dtype=np.float64),
        np.asarray(z_rows, dtype=np.float64),
        np.asarray(cl_list, dtype=np.int64),
    )


def load_chilean() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Loads real Chilean ENIA manufacturing plant panel (1996-2006)."""
    y_list, x_rows, id_list, time_list = [], [], [], []
    with (DATA_DIR / "chilean.csv").open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            id_list.append(int(float(row["idvar"])))
            time_list.append(float(row["timevar"]))
            y_list.append(float(row["Y"]))
            x_rows.append(
                [
                    1.0,
                    float(row["sX"]),
                    float(row["fX1"]),
                    float(row["fX2"]),
                    float(row["pX"]),
                ]
            )
    return (
        np.asarray(y_list, dtype=np.float64),
        np.asarray(x_rows, dtype=np.float64),
        np.asarray(id_list, dtype=np.int64),
        np.asarray(time_list, dtype=np.float64),
    )


def build_scale_cms_100k(
    y_cms: np.ndarray, x_cms: np.ndarray, n_rows: int = 100_000, seed: int = 20261231
) -> tuple[np.ndarray, np.ndarray]:
    """Builds a 100,000-row empirical stress sample by resampling CMS HCRIS hospitals with small jitter."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y_cms), size=n_rows)
    y_big = y_cms[idx] + rng.normal(0.0, 0.015, size=n_rows)
    x_big = x_cms[idx].copy()
    x_big[:, 1:] += rng.normal(0.0, 0.01, size=(n_rows, x_cms.shape[1] - 1))
    return y_big, x_big


def build_scale_tre_10k(
    y_ch: np.ndarray, x_ch: np.ndarray, n_panels: int = 1_000, t_per: int = 10, seed: int = 20261232
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Builds a 1,000-panel x 10-period = 10,000-obs TRE Halton workload grounded in Chilean empirical inputs."""
    rng = np.random.default_rng(seed)
    n = n_panels * t_per
    idx = rng.integers(0, len(y_ch), size=n)
    x_big = x_ch[idx].copy()
    ids = np.repeat(np.arange(n_panels, dtype=np.int64), t_per)
    time_arr = np.tile(np.arange(t_per, dtype=np.float64), n_panels)
    beta_emp = np.array([11.0, 0.08, 0.11, 0.09, 0.24])
    alpha_i = 0.85 * rng.normal(0.0, 1.0, size=n_panels)
    v = 0.20 * rng.normal(0.0, 1.0, size=n)
    u = 0.35 * np.abs(rng.normal(0.0, 1.0, size=n))
    y_big = x_big @ beta_emp + alpha_i[ids] + v - u
    return y_big, x_big, ids, time_arr


# ---------- Independent Python/SciPy Reference Evaluators ----------
def py_cs_exp_ll_grad(y: np.ndarray, X: np.ndarray, theta: np.ndarray, s: float = -1.0) -> tuple[float, np.ndarray]:
    kx = X.shape[1]
    beta = theta[:kx]
    tu, tv = float(theta[kx]), float(theta[kx + 1])
    if abs(tu) > 60.0 or abs(tv) > 60.0:
        return -1e30, np.zeros_like(theta)
    su2, sv2 = math.exp(tu), math.exp(tv)
    su, sv = math.sqrt(su2), math.sqrt(sv2)
    e = y - X @ beta
    a = -s * e / sv - sv / su
    ma = _inv_mills(a)
    ll = float(np.sum(-math.log(su) + 0.5 * sv2 / su2 + s * e / su + log_ndtr(a)))
    d_e = s / su - ma * (s / sv)
    d_tu = -0.5 - 0.5 * sv2 / su2 - 0.5 * s * e / su + 0.5 * ma * (sv / su)
    d_tv = 0.5 * sv2 / su2 + ma * (0.5 * s * e / sv - 0.5 * sv / su)
    grad = np.empty_like(theta)
    grad[:kx] = -(X.T @ d_e)
    grad[kx] = float(np.sum(d_tu))
    grad[kx + 1] = float(np.sum(d_tv))
    return ll, grad


def py_fit_cs_exp(y: np.ndarray, X: np.ndarray, s: float = -1.0) -> dict:
    kx = X.shape[1]
    beta_ols, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta_ols
    s2 = float(np.dot(res, res)) / max(1, len(y) - kx)
    th0 = np.concatenate([beta_ols, [math.log(max(1e-5, 0.55 * s2)), math.log(max(1e-5, 0.45 * s2))]])

    def nll_g(th: np.ndarray) -> tuple[float, np.ndarray]:
        ll, g = py_cs_exp_ll_grad(y, X, th, s=s)
        return -ll, -g

    opt = minimize(nll_g, th0, method="BFGS", jac=True, options={"gtol": 1e-7, "maxiter": 300})
    return {"theta": opt.x.tolist(), "log_lik": -float(opt.fun), "converged": bool(opt.success)}


def _group_panel(ids: np.ndarray, time_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (order_idx, offsets, t_lens) grouping observations by sorted unique panel id."""
    uniq_ids, inv = np.unique(ids, return_inverse=True)
    # Stable sort by (inv, time)
    order = np.lexsort((time_arr, inv))
    inv_sorted = inv[order]
    counts = np.bincount(inv_sorted, minlength=len(uniq_ids))
    offsets = np.zeros(len(uniq_ids) + 1, dtype=np.int32)
    np.cumsum(counts, out=offsets[1:])
    return order, offsets, counts.astype(np.float64)


def py_pl_tn_ll_grad(
    y: np.ndarray,
    X: np.ndarray,
    grp_inv: np.ndarray,
    t_lens: np.ndarray,
    theta: np.ndarray,
    s: float = 1.0,
) -> tuple[float, np.ndarray]:
    kx = X.shape[1]
    beta = theta[:kx]
    tu, tv, mu = float(theta[kx]), float(theta[kx + 1]), float(theta[kx + 2])
    if abs(tu) > 60.0 or abs(tv) > 60.0:
        return -1e30, np.zeros_like(theta)
    su2, sv2 = math.exp(tu), math.exp(tv)
    su, sv = math.sqrt(su2), math.sqrt(sv2)
    e = y - X @ beta
    n_panels = len(t_lens)
    s_ee = np.bincount(grp_inv, weights=e * e, minlength=n_panels)
    s_e = np.bincount(grp_inv, weights=e, minlength=n_panels)
    d_i = sv2 + su2 * t_lens
    sqrt_d = np.sqrt(d_i)
    a1 = (mu * sv) / (su * sqrt_d)
    a2 = (s * su * s_e) / (sv * sqrt_d)
    a = a1 - a2
    b = mu / su
    lam_a = _inv_mills(a)
    lam_b = float(_inv_mills(np.array([b]))[0])
    kappa_a = a + lam_a
    ll = float(
        np.sum(
            -0.5 * t_lens * math.log(2.0 * math.pi)
            - 0.5 * (t_lens - 1.0) * tv
            - 0.5 * np.log(d_i)
            - 0.5 * s_ee / sv2
            - 0.5 * (mu * mu) / su2
            + 0.5 * a * a
            + log_ndtr(a)
            - float(log_ndtr(b))
        )
    )
    kappa_c = (kappa_a * s * su / (sv * sqrt_d))[grp_inv]
    d_e = -e / sv2 - kappa_c
    da_dtu = -0.5 * a1 * (1.0 + su2 * t_lens / d_i) - 0.5 * a2 * (sv2 / d_i)
    da_dtv = 0.5 * a1 * (su2 * t_lens / d_i) + 0.5 * a2 * (1.0 + sv2 / d_i)
    grad = np.empty_like(theta)
    grad[:kx] = -(X.T @ d_e)
    grad[kx] = float(np.sum(-0.5 * (su2 * t_lens) / d_i + 0.5 * (mu * mu) / su2 + kappa_a * da_dtu + 0.5 * lam_b * b))
    grad[kx + 1] = float(np.sum(-0.5 * (t_lens - 1.0) - 0.5 * sv2 / d_i + 0.5 * s_ee / sv2 + kappa_a * da_dtv))
    grad[kx + 2] = float(np.sum(-mu / su2 + kappa_a * (sv / (su * sqrt_d)) - lam_b / su))
    return ll, grad


def py_fit_pl_tn(y: np.ndarray, X: np.ndarray, ids: np.ndarray, time_arr: np.ndarray, s: float = 1.0) -> dict:
    order, _offsets, t_lens = _group_panel(ids, time_arr)
    y_o, X_o = y[order], X[order]
    grp_inv = np.repeat(np.arange(len(t_lens)), t_lens.astype(np.int64))
    kx = X.shape[1]
    beta_ols, *_ = np.linalg.lstsq(X_o, y_o, rcond=None)
    res = y_o - X_o @ beta_ols
    s2 = float(np.dot(res, res)) / max(1, len(y_o) - kx)
    th0 = np.concatenate([beta_ols, [math.log(max(1e-5, 0.55 * s2)), math.log(max(1e-5, 0.45 * s2)), 0.05]])

    def nll_g(th: np.ndarray) -> tuple[float, np.ndarray]:
        ll, g = py_pl_tn_ll_grad(y_o, X_o, grp_inv, t_lens, th, s=s)
        return -ll, -g

    opt = minimize(nll_g, th0, method="BFGS", jac=True, options={"gtol": 1e-7, "maxiter": 300})
    return {"theta": opt.x.tolist(), "log_lik": -float(opt.fun), "converged": bool(opt.success)}


def py_tre_ll_grad(
    y_o: np.ndarray,
    X_o: np.ndarray,
    grp_inv: np.ndarray,
    n_panels: int,
    draws: np.ndarray,
    theta: np.ndarray,
    s: float = 1.0,
) -> tuple[float, np.ndarray]:
    kx = X_o.shape[1]
    n_draws = draws.shape[1]
    beta = theta[:kx]
    tu, tv, ta = float(theta[kx]), float(theta[kx + 1]), float(theta[kx + 2])
    if abs(tu) > 60.0 or abs(tv) > 60.0 or abs(ta) > 60.0:
        return -1e30, np.zeros_like(theta)
    su2, sv2, sa = math.exp(tu), math.exp(tv), math.exp(0.5 * ta)
    s2 = su2 + sv2
    sig = math.sqrt(s2)
    lam = math.sqrt(su2) / math.sqrt(sv2)
    c_const = -0.5 * math.log(0.5 * math.pi) - 0.5 * math.log(s2)
    ln_r = math.log(n_draws)

    base_e = y_o - X_o @ beta
    alpha_obs = sa * draws[grp_inv]  # (N_obs, R)
    E = base_e[:, None] - alpha_obs
    A = -s * E * (lam / sig)
    lf_obs = c_const + log_ndtr(A) - 0.5 * (E * E) / s2

    # Sum per panel using np.add.at on grouped indices
    lf_pr = np.zeros((n_panels, n_draws), dtype=np.float64)
    np.add.at(lf_pr, grp_inv, lf_obs)
    max_lf = np.max(lf_pr, axis=1, keepdims=True)
    w_pr = np.exp(lf_pr - max_lf)
    sum_w = np.sum(w_pr, axis=1, keepdims=True)
    ll = float(np.sum(max_lf[:, 0] + np.log(sum_w[:, 0]) - ln_r))

    post_w = w_pr / sum_w
    pw_obs = post_w[grp_inv]
    ma = _inv_mills(A)
    d_e = -ma * (s * lam / sig) - E / s2
    w_de = np.sum(pw_obs * d_e, axis=1)
    d_tu = -0.5 * su2 / s2 + ma * (0.5 * A * sv2 / s2) + 0.5 * (E * E) * su2 / (s2 * s2)
    d_tv = -0.5 * sv2 / s2 - ma * (0.5 * A * (su2 + 2.0 * sv2) / s2) + 0.5 * (E * E) * sv2 / (s2 * s2)
    d_ta = -0.5 * d_e * alpha_obs

    grad = np.empty_like(theta)
    grad[:kx] = -(X_o.T @ w_de)
    grad[kx] = float(np.sum(pw_obs * d_tu))
    grad[kx + 1] = float(np.sum(pw_obs * d_tv))
    grad[kx + 2] = float(np.sum(pw_obs * d_ta))
    return ll, grad


def py_fit_tre(
    y: np.ndarray, X: np.ndarray, ids: np.ndarray, time_arr: np.ndarray, n_draws: int = 100, s: float = 1.0
) -> dict:
    order, _offsets, t_lens = _group_panel(ids, time_arr)
    y_o, X_o = y[order], X[order]
    n_panels = len(t_lens)
    grp_inv = np.repeat(np.arange(n_panels), t_lens.astype(np.int64))
    draws = _halton_normal_draws(n_panels, n_draws, skip=20)
    kx = X.shape[1]
    beta_ols, *_ = np.linalg.lstsq(X_o, y_o, rcond=None)
    res = y_o - X_o @ beta_ols
    s2 = float(np.dot(res, res)) / max(1, len(y_o) - kx)
    th0 = np.concatenate(
        [
            beta_ols,
            [
                math.log(max(1e-5, 0.35 * s2)),
                math.log(max(1e-5, 0.35 * s2)),
                math.log(max(1e-5, 0.30 * s2)),
            ],
        ]
    )

    def nll_g(th: np.ndarray) -> tuple[float, np.ndarray]:
        ll, g = py_tre_ll_grad(y_o, X_o, grp_inv, n_panels, draws, th, s=s)
        return -ll, -g

    opt = minimize(nll_g, th0, method="BFGS", jac=True, options={"gtol": 1e-7, "maxiter": 250})
    return {"theta": opt.x.tolist(), "log_lik": -float(opt.fun), "converged": bool(opt.success)}


def python_wang2002_ll_grad(payload: dict, theta: np.ndarray) -> tuple[float, np.ndarray]:
    y = np.asarray(payload["y"], dtype=np.float64)
    X = np.asarray(payload["x"], dtype=np.float64)
    Z_mu = np.asarray(payload["z_mu"], dtype=np.float64)
    Z_u = np.asarray(payload["z_u"], dtype=np.float64)
    kx, pmu, pu = X.shape[1], Z_mu.shape[1], Z_u.shape[1]
    s = 1.0 if payload.get("frontier", "production") == "production" else -1.0
    beta = theta[:kx]
    delta = theta[kx : kx + pmu]
    gamma = theta[kx + pmu : kx + pmu + pu]
    omega = float(theta[kx + pmu + pu])
    e = y - X @ beta
    mu = Z_mu @ delta
    su2 = np.exp(Z_u @ gamma)
    sv2 = math.exp(omega)
    su, sv = np.sqrt(su2), math.sqrt(sv2)
    s2 = su2 + sv2
    sig = np.sqrt(s2)
    a1 = mu * sv / (su * sig)
    a2 = s * e * su / (sv * sig)
    a = a1 - a2
    b = mu / su
    ma, mb = _inv_mills(a), _inv_mills(b)
    d_comp = s * e + mu
    ll = float(
        np.sum(-0.5 * math.log(2.0 * math.pi) - 0.5 * np.log(s2) - 0.5 * (d_comp**2) / s2 + log_ndtr(a) - log_ndtr(b))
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


# ---------- Helpers for Running Engines ----------
def _write_c_bin(
    path: Path,
    mode: int,
    y: np.ndarray,
    X: np.ndarray,
    s_sign: float,
    starts: np.ndarray,
    offsets: np.ndarray | None = None,
    draws: np.ndarray | None = None,
) -> None:
    n_obs, k_x = X.shape
    n_panels = (len(offsets) - 1) if offsets is not None else 0
    n_draws = draws.shape[1] if draws is not None else 0
    n_starts = starts.shape[0]
    with path.open("wb") as fh:
        fh.write(struct.pack("<6i", mode, n_obs, k_x, n_panels, n_draws, n_starts))
        fh.write(struct.pack("<d", s_sign))
        fh.write(np.ascontiguousarray(y, dtype="<f8").tobytes())
        fh.write(np.ascontiguousarray(X, dtype="<f8").tobytes())
        if offsets is not None:
            fh.write(np.ascontiguousarray(offsets, dtype="<i4").tobytes())
        if draws is not None:
            fh.write(np.ascontiguousarray(draws, dtype="<f8").tobytes())
        fh.write(np.ascontiguousarray(starts, dtype="<f8").tobytes())


def _run_c_bench(bin_path: Path, runs: int, threads: int = 8) -> dict:
    proc = subprocess.run([str(C_BIN), str(bin_path), str(runs), str(threads), "0"], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def _run_rust_bench(payload: dict, runs: int) -> tuple[dict, float]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(payload, tf)
        p = Path(tf.name)
    try:
        proc = subprocess.run(
            [str(RUST_BIN), "bench", "--input", str(p), "--runs", str(runs), "--warmup", "1"],
            capture_output=True,
            text=True,
            check=True,
        )
        inproc = json.loads(proc.stdout)
        # Also measure single-shot CLI wall-clock median (3 runs)
        subcmd = "panel" if "ids" in payload else "cross-section"
        wall_times = []
        for _ in range(3):
            t0 = time.perf_counter()
            subprocess.run([str(RUST_BIN), subcmd, "--input", str(p)], capture_output=True, check=True)
            wall_times.append((time.perf_counter() - t0) * 1000.0)
        return inproc, statistics.median(wall_times)
    finally:
        p.unlink(missing_ok=True)


def _run_rust_cli(args: list[str]) -> dict:
    proc = subprocess.run([str(RUST_BIN), *args], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def _time_py(fn, runs: int) -> dict:
    fn()  # warmup
    times = []
    res = None
    for _ in range(runs):
        t0 = time.perf_counter()
        res = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "runs": runs,
        "median_ms": round(statistics.median(times), 4),
        "min_ms": round(min(times), 4),
        "max_ms": round(max(times), 4),
        "log_lik": res["log_lik"],
        "theta": res["theta"],
        "converged": res["converged"],
    }


def _compile_native_binaries() -> None:
    env = os.environ.copy()
    env["RUSTFLAGS"] = "-C target-cpu=native"
    subprocess.run(["cargo", "build", "--release", "-p", "sfpanel-cli"], cwd=REPO_ROOT, env=env, check=True)
    subprocess.run(
        ["clang", "-O3", "-mcpu=native", "-pthread", str(C_SRC), "-lm", "-o", str(C_BIN)],
        cwd=REPO_ROOT,
        check=True,
    )


def _cmd_out(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Fast verification check mode (no overwrite of results.json)")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--runs", type=int, default=9)
    parser.add_argument("--stata-runs", type=int, default=7)
    args = parser.parse_args()

    n_runs = 3 if args.check else max(7, args.runs)
    n_stata_runs = 0 if args.check else max(7, args.stata_runs)

    if not RUST_BIN.exists() or not C_BIN.exists():
        _compile_native_binaries()

    # Load real empirical datasets
    y_cms, X_cms, _Z_cms, _cl_cms = load_cms_hcris()
    y_ch, X_ch, ids_ch, time_ch = load_chilean()

    # 1. Analytical LL & Gradient Parity vs Python/SciPy (Real CMS + Real Chilean + Wang 2002)
    cms_exp_payload = {
        "frontier": "cost",
        "dist": "exponential",
        "y": y_cms.tolist(),
        "x": X_cms.tolist(),
    }
    # Evaluate near the empirical MLE so gradient scale is O(1) and both abs & rel diffs are crisp
    th_cms_probe = np.array([0.6533236, 0.3764459, 0.2573725, 0.3026372, 0.7191529, -2.306412, -2.719531])
    py_ll_c, py_g_c = py_cs_exp_ll_grad(y_cms, X_cms, th_cms_probe, s=-1.0)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump({**cms_exp_payload, "theta": th_cms_probe.tolist()}, tf)
        p_tmp = Path(tf.name)
    try:
        rs_eval_c = _run_rust_cli(["eval-ll", "--input", str(p_tmp)])
    finally:
        p_tmp.unlink(missing_ok=True)
    cms_ll_diff = abs(float(rs_eval_c["log_lik"]) - py_ll_c)
    cms_g_diff = float(np.max(np.abs(np.asarray(rs_eval_c["grad"]) - py_g_c)))
    cms_g_rel = cms_g_diff / max(1.0, float(np.max(np.abs(py_g_c))))

    ch_pl_payload = {
        "frontier": "production",
        "model": "pitt_lee_tn",
        "y": y_ch.tolist(),
        "x": X_ch.tolist(),
        "ids": ids_ch.tolist(),
        "time": time_ch.tolist(),
    }
    order_ch, offsets_ch, t_lens_ch = _group_panel(ids_ch, time_ch)
    grp_inv_ch = np.repeat(np.arange(len(t_lens_ch)), t_lens_ch.astype(np.int64))
    th_pl_probe = np.array([13.785925, 0.082227, 0.112089, 0.089942, 0.240292, -0.165429, -2.593403, 3.120482])
    py_ll_pl, py_g_pl = py_pl_tn_ll_grad(y_ch[order_ch], X_ch[order_ch], grp_inv_ch, t_lens_ch, th_pl_probe, s=1.0)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump({**ch_pl_payload, "theta": th_pl_probe.tolist()}, tf)
        p_tmp = Path(tf.name)
    try:
        rs_eval_pl = _run_rust_cli(["eval-ll", "--input", str(p_tmp)])
    finally:
        p_tmp.unlink(missing_ok=True)
    pl_ll_diff = abs(float(rs_eval_pl["log_lik"]) - py_ll_pl)
    pl_g_diff = float(np.max(np.abs(np.asarray(rs_eval_pl["grad"]) - py_g_pl)))
    pl_g_rel = pl_g_diff / max(1.0, float(np.max(np.abs(py_g_pl))))

    wang_payload = generate_wang2002_fixture(n=800)
    th_w_probe = np.array([1.4, 0.6, 0.3, -0.25, -1.0, -1.5, 1.2, math.log(0.04)])
    py_ll_w, py_g_w = python_wang2002_ll_grad(wang_payload, th_w_probe)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump({**wang_payload, "theta": th_w_probe.tolist()}, tf)
        p_tmp = Path(tf.name)
    try:
        rs_eval_w = _run_rust_cli(["eval-ll", "--input", str(p_tmp)])
    finally:
        p_tmp.unlink(missing_ok=True)
    wang_ll_diff = abs(float(rs_eval_w["log_lik"]) - py_ll_w)
    wang_g_diff = float(np.max(np.abs(np.asarray(rs_eval_w["grad"]) - py_g_w)))
    wang_g_rel = wang_g_diff / max(1.0, float(np.max(np.abs(py_g_w))))

    ll_max_abs_diff = max(cms_ll_diff, pl_ll_diff, wang_ll_diff)
    ll_grad_max_abs_diff = max(cms_ll_diff, cms_g_diff, pl_ll_diff, pl_g_diff, wang_ll_diff, wang_g_diff)
    ll_grad_max_rel_diff = max(cms_g_rel, pl_g_rel, wang_g_rel)

    # 2. Domain invariants (Production/Cost symmetry, CSW2014 vs Dummy TFE, KK17 endogeneity)
    hn_payload = generate_half_normal_fixture(n=600)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf1, tempfile.NamedTemporaryFile(
        "w", suffix=".json", delete=False
    ) as tf2:
        json.dump(hn_payload, tf1)
        json.dump({**hn_payload, "frontier": "cost", "y": [-v for v in hn_payload["y"]]}, tf2)
        p1, p2 = Path(tf1.name), Path(tf2.name)
    try:
        rs_p = _run_rust_cli(["cross-section", "--input", str(p1)])
        rs_c = _run_rust_cli(["cross-section", "--input", str(p2)])
    finally:
        p1.unlink(missing_ok=True)
        p2.unlink(missing_ok=True)
    prod_cost_diff = float(np.max(np.abs(np.asarray(rs_p["beta"]) + np.asarray(rs_c["beta"]))))

    csw_payload = generate_csw_tfe_fixture(n_firms=150, t_per=3)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf1, tempfile.NamedTemporaryFile(
        "w", suffix=".json", delete=False
    ) as tf2:
        json.dump(csw_payload, tf1)
        json.dump({**csw_payload, "model": "tfe_dummy"}, tf2)
        p1, p2 = Path(tf1.name), Path(tf2.name)
    try:
        rs_csw = _run_rust_cli(["panel", "--input", str(p1)])
        rs_dum = _run_rust_cli(["panel", "--input", str(p2)])
    finally:
        p1.unlink(missing_ok=True)
        p2.unlink(missing_ok=True)
    csw_sv_err = abs(float(rs_csw["sigma_v"]) - csw_payload["true_sigma_v"])
    dum_sv_err = abs(float(rs_dum["sigma_v"]) - csw_payload["true_sigma_v"])

    kk_payload = generate_kk17_fixture(n=400)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(kk_payload, tf)
        p_tmp = Path(tf.name)
    try:
        rs_kk = _run_rust_cli(["panel", "--input", str(p_tmp)])
    finally:
        p_tmp.unlink(missing_ok=True)
    assert float(rs_kk["kk_endogeneity_p"]) < 1e-6

    # 3. Build Workloads & Run Same-Host Multi-Engine Benchmarks
    workloads_out: dict[str, dict] = {}
    tmpdir = Path(tempfile.mkdtemp(prefix="sfpanel_bench_"))
    try:
        # Prepare 100k hospital cost dataset & 10k TRE dataset
        y_100k, X_100k = build_scale_cms_100k(y_cms, X_cms, n_rows=100_000)
        scale_csv_path = tmpdir / "scale_cms_100k.csv"
        if not args.check:
            with scale_csv_path.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["ln_cost", "ln_disch", "ln_op", "ln_beds", "ln_wage"])
                for i in range(len(y_100k)):
                    w.writerow([y_100k[i], X_100k[i, 1], X_100k[i, 2], X_100k[i, 3], X_100k[i, 4]])

        # --- Workload 1: CMS FY 2024 Hospital Cost Frontier (Exponential, N = 2,977) ---
        rs_cms, rs_cms_wall = _run_rust_bench(cms_exp_payload, runs=n_runs)
        py_cms = _time_py(lambda: py_fit_cs_exp(y_cms, X_cms, s=-1.0), runs=n_runs)

        # Build identical 3-start array for symmetric C benchmark (matching sfpanel-core build_starts)
        b_ols_cms, *_ = np.linalg.lstsq(X_cms, y_cms, rcond=None)
        s2_cms = float(np.sum((y_cms - X_cms @ b_ols_cms) ** 2)) / (len(y_cms) - X_cms.shape[1])
        starts_cms = []
        for sh in (0.55, 0.25, 0.82):
            sv = np.concatenate([b_ols_cms, [math.log(sh * s2_cms), math.log((1.0 - sh) * s2_cms)]])
            sv[0] -= math.sqrt(sh * s2_cms)
            starts_cms.append(sv)
        c_cms_bin = tmpdir / "cms_exp.bin"
        _write_c_bin(c_cms_bin, 0, y_cms, X_cms, -1.0, np.asarray(starts_cms))
        c_cms = _run_c_bench(c_cms_bin, runs=n_runs, threads=8)

        workloads_out["cms_hcris_exp"] = {
            "description": "CMS FY 2024 HCRIS US Short-Term Acute Care Hospitals Cost Frontier (Exponential)",
            "dataset": "data/cms_hcris_fy2024_sth.csv",
            "n_obs": len(y_cms),
            "k_params": 7,
            "rust_inproc_ms": round(rs_cms["median_ms"], 4),
            "rust_cli_wall_ms": round(rs_cms_wall, 4),
            "c_clang_inproc_ms": round(c_cms["median_ms"], 4),
            "python_inproc_ms": py_cms["median_ms"],
            "rust_ll": rs_cms["log_lik"],
            "c_ll": c_cms["log_lik"],
            "python_ll": py_cms["log_lik"],
            "rust_theta": rs_cms["theta"],
            "parity_vs_c_ll_diff": abs(rs_cms["log_lik"] - c_cms["log_lik"]),
            "parity_vs_python_ll_diff": abs(rs_cms["log_lik"] - py_cms["log_lik"]),
            "parity_vs_python_theta_max_diff": float(np.max(np.abs(np.asarray(rs_cms["theta"]) - np.asarray(py_cms["theta"])))),
        }

        # --- Workload 2: Chilean Manufacturing Panel (Pitt-Lee 1981 TN, N = 2,544, 497 plants) ---
        rs_pl, rs_pl_wall = _run_rust_bench(ch_pl_payload, runs=n_runs)
        py_pl = _time_py(lambda: py_fit_pl_tn(y_ch, X_ch, ids_ch, time_ch, s=1.0), runs=n_runs)
        b_ols_ch, *_ = np.linalg.lstsq(X_ch, y_ch, rcond=None)
        s2_ch = float(np.sum((y_ch - X_ch @ b_ols_ch) ** 2)) / (len(y_ch) - X_ch.shape[1])
        starts_pl = []
        for sh, mu0 in ((0.55, 0.05), (0.25, -0.1), (0.80, 0.2)):
            starts_pl.append(np.concatenate([b_ols_ch, [math.log(sh * s2_ch), math.log((1.0 - sh) * s2_ch), mu0]]))
        c_pl_bin = tmpdir / "ch_pl_tn.bin"
        _write_c_bin(c_pl_bin, 1, y_ch[order_ch], X_ch[order_ch], 1.0, np.asarray(starts_pl), offsets=offsets_ch)
        c_pl = _run_c_bench(c_pl_bin, runs=n_runs, threads=8)

        workloads_out["chilean_pitt_lee_tn"] = {
            "description": "Chilean ENIA Manufacturing Plant Panel (Pitt-Lee 1981 Truncated-Normal RE)",
            "dataset": "data/chilean.csv",
            "n_obs": len(y_ch),
            "n_panels": len(t_lens_ch),
            "k_params": 8,
            "rust_inproc_ms": round(rs_pl["median_ms"], 4),
            "rust_cli_wall_ms": round(rs_pl_wall, 4),
            "c_clang_inproc_ms": round(c_pl["median_ms"], 4),
            "python_inproc_ms": py_pl["median_ms"],
            "rust_ll": rs_pl["log_lik"],
            "c_ll": c_pl["log_lik"],
            "python_ll": py_pl["log_lik"],
            "rust_theta": rs_pl["theta"],
            "parity_vs_c_ll_diff": abs(rs_pl["log_lik"] - c_pl["log_lik"]),
            "parity_vs_python_ll_diff": abs(rs_pl["log_lik"] - py_pl["log_lik"]),
            "parity_vs_python_theta_max_diff": float(np.max(np.abs(np.asarray(rs_pl["theta"]) - np.asarray(py_pl["theta"])))),
        }

        # --- Workload 3: Chilean Manufacturing Panel Greene (2005) TRE Halton SMLE (R = 100) ---
        ch_tre_payload = {
            "frontier": "production",
            "model": "tre_halton",
            "n_draws": 100,
            "halton_skip": 20,
            "y": y_ch.tolist(),
            "x": X_ch.tolist(),
            "ids": ids_ch.tolist(),
            "time": time_ch.tolist(),
        }
        rs_tre, rs_tre_wall = _run_rust_bench(ch_tre_payload, runs=n_runs)
        py_tre = _time_py(lambda: py_fit_tre(y_ch, X_ch, ids_ch, time_ch, n_draws=100, s=1.0), runs=min(n_runs, 5))
        draws_ch = _halton_normal_draws(len(t_lens_ch), 100, skip=20)
        starts_tre = []
        for su_sh, sv_sh, sa_sh in ((0.35, 0.35, 0.30), (0.50, 0.25, 0.25), (0.20, 0.40, 0.40)):
            starts_tre.append(
                np.concatenate([b_ols_ch, [math.log(su_sh * s2_ch), math.log(sv_sh * s2_ch), math.log(sa_sh * s2_ch)]])
            )
        c_tre_bin = tmpdir / "ch_tre.bin"
        _write_c_bin(
            c_tre_bin, 2, y_ch[order_ch], X_ch[order_ch], 1.0, np.asarray(starts_tre), offsets=offsets_ch, draws=draws_ch
        )
        c_tre = _run_c_bench(c_tre_bin, runs=n_runs, threads=8)

        workloads_out["chilean_tre_halton"] = {
            "description": "Chilean ENIA Manufacturing Plant Panel Greene (2005) TRE Halton QMC SMLE (R = 100)",
            "dataset": "data/chilean.csv",
            "n_obs": len(y_ch),
            "n_panels": len(t_lens_ch),
            "n_draws": 100,
            "k_params": 8,
            "rust_inproc_ms": round(rs_tre["median_ms"], 4),
            "rust_cli_wall_ms": round(rs_tre_wall, 4),
            "c_clang_inproc_ms": round(c_tre["median_ms"], 4),
            "python_inproc_ms": py_tre["median_ms"],
            "rust_ll": rs_tre["log_lik"],
            "c_ll": c_tre["log_lik"],
            "python_ll": py_tre["log_lik"],
            "rust_theta": rs_tre["theta"],
            "parity_vs_c_ll_diff": abs(rs_tre["log_lik"] - c_tre["log_lik"]),
            "parity_vs_python_ll_diff": abs(rs_tre["log_lik"] - py_tre["log_lik"]),
            "parity_vs_python_theta_max_diff": float(np.max(np.abs(np.asarray(rs_tre["theta"]) - np.asarray(py_tre["theta"])))),
        }

        # --- Pure Kernel Throughput Shootout: Rust vs Clang -O3 -mcpu=native vs Python ---
        kernels_out: dict[str, dict] = {}
        th_tre_k = np.asarray(rs_tre["theta"], dtype=np.float64)
        k_tre_json = tmpdir / "kernel_tre.json"
        k_tre_json.write_text(json.dumps({**ch_tre_payload, "theta": th_tre_k.tolist()}), encoding="utf-8")
        rs_k_tre = _run_rust_cli(["bench", "--input", str(k_tre_json), "--runs", str(n_runs), "--eval-only", "20"])
        k_tre_bin = tmpdir / "kernel_tre.bin"
        _write_c_bin(k_tre_bin, 2, y_ch[order_ch], X_ch[order_ch], 1.0, th_tre_k[None, :], offsets=offsets_ch, draws=draws_ch)
        c_k_tre = json.loads(
            subprocess.run([str(C_BIN), str(k_tre_bin), str(n_runs), "8", "20"], capture_output=True, text=True, check=True).stdout
        )
        py_k_tre_times = []
        py_tre_ll_grad(y_ch[order_ch], X_ch[order_ch], grp_inv_ch, len(t_lens_ch), draws_ch, th_tre_k, s=1.0)
        for _ in range(n_runs):
            t0 = time.perf_counter()
            for _ in range(5):
                py_tre_ll_grad(y_ch[order_ch], X_ch[order_ch], grp_inv_ch, len(t_lens_ch), draws_ch, th_tre_k, s=1.0)
            py_k_tre_times.append((time.perf_counter() - t0) * 1000.0 / 5.0)
        py_k_tre_ms = statistics.median(py_k_tre_times)
        kernels_out["chilean_tre_ll_grad_kernel"] = {
            "description": "Single LL + analytical gradient pass (2,544 obs x 100 Halton draws = 254,400 evals, 8 threads)",
            "rust_ms": round(rs_k_tre["median_ms"], 4),
            "c_clang_ms": round(c_k_tre["median_ms"], 4),
            "python_ms": round(py_k_tre_ms, 4),
            "rust_vs_c_clang": round(c_k_tre["median_ms"] / rs_k_tre["median_ms"], 2),
            "rust_vs_python": round(py_k_tre_ms / rs_k_tre["median_ms"], 2),
            "ll_diff_vs_c": abs(rs_k_tre["log_lik"] - c_k_tre["log_lik"]),
        }

        if not args.check:
            th_100k_k = np.asarray(rs_cms["theta"], dtype=np.float64)
            k_100k_json = tmpdir / "kernel_100k.json"
            k_100k_json.write_text(
                json.dumps({"frontier": "cost", "dist": "exponential", "y": y_100k.tolist(), "x": X_100k.tolist(), "theta": th_100k_k.tolist()}),
                encoding="utf-8",
            )
            rs_k_100 = _run_rust_cli(["bench", "--input", str(k_100k_json), "--runs", str(n_runs), "--eval-only", "50"])
            k_100k_bin = tmpdir / "kernel_100k.bin"
            _write_c_bin(k_100k_bin, 0, y_100k, X_100k, -1.0, th_100k_k[None, :])
            c_k_100 = json.loads(
                subprocess.run([str(C_BIN), str(k_100k_bin), str(n_runs), "8", "50"], capture_output=True, text=True, check=True).stdout
            )
            py_k_100_times = []
            py_cs_exp_ll_grad(y_100k, X_100k, th_100k_k, s=-1.0)
            for _ in range(n_runs):
                t0 = time.perf_counter()
                for _ in range(10):
                    py_cs_exp_ll_grad(y_100k, X_100k, th_100k_k, s=-1.0)
                py_k_100_times.append((time.perf_counter() - t0) * 1000.0 / 10.0)
            py_k_100_ms = statistics.median(py_k_100_times)
            kernels_out["scale_cms_100k_ll_grad_kernel"] = {
                "description": "Single LL + analytical gradient pass (100,000 hospitals, Exponential Cost Frontier, 8 threads)",
                "rust_ms": round(rs_k_100["median_ms"], 4),
                "c_clang_ms": round(c_k_100["median_ms"], 4),
                "python_ms": round(py_k_100_ms, 4),
                "rust_vs_c_clang": round(c_k_100["median_ms"] / rs_k_100["median_ms"], 2),
                "rust_vs_python": round(py_k_100_ms / rs_k_100["median_ms"], 2),
                "ll_diff_vs_c": abs(rs_k_100["log_lik"] - c_k_100["log_lik"]),
            }

        # --- Full mode: Run Large-Scale Workloads + StataNow 19.5 SE + R 4.6.2 ---
        stata_vce_parity: dict[str, float] = {}
        stata_version = "skipped (--check)"
        r_version = "skipped (--check)"

        if not args.check:
            # Workload 4: Large-Scale 100,000-row Hospital Cost Frontier (Exponential)
            scale_100k_payload = {
                "frontier": "cost",
                "dist": "exponential",
                "y": y_100k.tolist(),
                "x": X_100k.tolist(),
            }
            rs_100k, rs_100k_wall = _run_rust_bench(scale_100k_payload, runs=n_runs)
            py_100k = _time_py(lambda: py_fit_cs_exp(y_100k, X_100k, s=-1.0), runs=n_runs)
            b_ols_100k, *_ = np.linalg.lstsq(X_100k, y_100k, rcond=None)
            s2_100k = float(np.sum((y_100k - X_100k @ b_ols_100k) ** 2)) / (len(y_100k) - X_100k.shape[1])
            starts_100k = []
            for sh in (0.55, 0.25, 0.82):
                sv = np.concatenate([b_ols_100k, [math.log(sh * s2_100k), math.log((1.0 - sh) * s2_100k)]])
                sv[0] -= math.sqrt(sh * s2_100k)
                starts_100k.append(sv)
            c_100k_bin = tmpdir / "scale_100k.bin"
            _write_c_bin(c_100k_bin, 0, y_100k, X_100k, -1.0, np.asarray(starts_100k))
            c_100k = _run_c_bench(c_100k_bin, runs=n_runs, threads=8)

            workloads_out["scale_cms_100k"] = {
                "description": "Large-Scale 100,000-Row Hospital Cost Frontier (Exponential, bootstrapped from CMS HCRIS FY 2024)",
                "n_obs": len(y_100k),
                "k_params": 7,
                "rust_inproc_ms": round(rs_100k["median_ms"], 4),
                "rust_cli_wall_ms": round(rs_100k_wall, 4),
                "c_clang_inproc_ms": round(c_100k["median_ms"], 4),
                "python_inproc_ms": py_100k["median_ms"],
                "rust_ll": rs_100k["log_lik"],
                "c_ll": c_100k["log_lik"],
                "python_ll": py_100k["log_lik"],
                "parity_vs_c_ll_diff": abs(rs_100k["log_lik"] - c_100k["log_lik"]),
                "parity_vs_python_ll_diff": abs(rs_100k["log_lik"] - py_100k["log_lik"]),
            }

            # Workload 5: Large-Scale 1,000-panel x 10-period = 10,000-obs TRE Halton SMLE (R = 100)
            y_t10, X_t10, ids_t10, time_t10 = build_scale_tre_10k(y_ch, X_ch, n_panels=1_000, t_per=10)
            scale_tre_payload = {
                "frontier": "production",
                "model": "tre_halton",
                "n_draws": 100,
                "halton_skip": 20,
                "y": y_t10.tolist(),
                "x": X_t10.tolist(),
                "ids": ids_t10.tolist(),
                "time": time_t10.tolist(),
            }
            rs_t10, rs_t10_wall = _run_rust_bench(scale_tre_payload, runs=7)
            py_t10 = _time_py(lambda: py_fit_tre(y_t10, X_t10, ids_t10, time_t10, n_draws=100, s=1.0), runs=3)
            ord_t10, off_t10, tl_t10 = _group_panel(ids_t10, time_t10)
            dr_t10 = _halton_normal_draws(len(tl_t10), 100, skip=20)
            b_ols_t10, *_ = np.linalg.lstsq(X_t10, y_t10, rcond=None)
            s2_t10 = float(np.sum((y_t10 - X_t10 @ b_ols_t10) ** 2)) / (len(y_t10) - X_t10.shape[1])
            starts_t10 = []
            for su_sh, sv_sh, sa_sh in ((0.35, 0.35, 0.30), (0.50, 0.25, 0.25), (0.20, 0.40, 0.40)):
                starts_t10.append(
                    np.concatenate(
                        [b_ols_t10, [math.log(su_sh * s2_t10), math.log(sv_sh * s2_t10), math.log(sa_sh * s2_t10)]]
                    )
                )
            c_t10_bin = tmpdir / "scale_tre_10k.bin"
            _write_c_bin(
                c_t10_bin, 2, y_t10[ord_t10], X_t10[ord_t10], 1.0, np.asarray(starts_t10), offsets=off_t10, draws=dr_t10
            )
            c_t10 = _run_c_bench(c_t10_bin, runs=7, threads=8)

            workloads_out["scale_tre_10k"] = {
                "description": "Large-Scale Greene (2005) TRE Halton SMLE (1,000 panels x 10 periods = 10,000 obs, R = 100 draws)",
                "n_obs": len(y_t10),
                "n_panels": 1000,
                "n_draws": 100,
                "k_params": 8,
                "rust_inproc_ms": round(rs_t10["median_ms"], 4),
                "rust_cli_wall_ms": round(rs_t10_wall, 4),
                "c_clang_inproc_ms": round(c_t10["median_ms"], 4),
                "python_inproc_ms": py_t10["median_ms"],
                "rust_ll": rs_t10["log_lik"],
                "c_ll": c_t10["log_lik"],
                "python_ll": py_t10["log_lik"],
                "parity_vs_c_ll_diff": abs(rs_t10["log_lik"] - c_t10["log_lik"]),
                "parity_vs_python_ll_diff": abs(rs_t10["log_lik"] - py_t10["log_lik"]),
                "parity_vs_python_theta_max_diff": float(np.max(np.abs(np.asarray(rs_t10["theta"]) - np.asarray(py_t10["theta"])))),
            }

            # --- Run Actual R 4.6.2 ---
            r_out_json = tmpdir / "r_results.json"
            t0_r = time.perf_counter()
            subprocess.run(
                ["Rscript", str(R_SCRIPT), str(scale_csv_path), str(n_stata_runs), str(r_out_json)],
                cwd=REPO_ROOT,
                check=True,
            )
            _r_total_wall_ms = (time.perf_counter() - t0_r) * 1000.0
            r_data = json.loads(r_out_json.read_text(encoding="utf-8"))
            r_version = r_data["r_version"]
            r_map = {
                "cms_exp": "cms_hcris_exp",
                "chilean_pl_tn": "chilean_pitt_lee_tn",
                "chilean_tre": "chilean_tre_halton",
                "scale_cms_100k": "scale_cms_100k",
            }
            for rk, wk in r_map.items():
                if rk in r_data["workloads"]:
                    rw = r_data["workloads"][rk]
                    workloads_out[wk]["r_inproc_ms"] = round(float(rw["median_ms"]), 4)
                    workloads_out[wk]["r_ll"] = float(rw["log_lik"])
                    workloads_out[wk]["parity_vs_r_ll_diff"] = abs(workloads_out[wk]["rust_ll"] - float(rw["log_lik"]))

            # --- Run Actual StataNow 19.5 SE ---
            stata_bin = _find_stata()
            if stata_bin is not None:
                stata_out_csv = tmpdir / "stata_results.csv"
                t0_st = time.perf_counter()
                subprocess.run(
                    [str(stata_bin), "-b", "do", str(STATA_DO), str(scale_csv_path), str(n_stata_runs), str(stata_out_csv)],
                    cwd=REPO_ROOT,
                    check=True,
                )
                _stata_batch_wall_ms = (time.perf_counter() - t0_st) * 1000.0
                # Clean up Stata auto-generated .log file in repo root
                (REPO_ROOT / "bench_stata.log").unlink(missing_ok=True)
                stata_version = "StataNow 19.5 SE"

                # Measure single-command Stata wall-clock overhead on cms_exp
                one_do = tmpdir / "stata_wall_cms.do"
                one_do.write_text(
                    'clear all\nset type double\nimport delimited "data/cms_hcris_fy2024_sth.csv", clear\n'
                    "gen double ln_cost = ln(total_costs)\ngen double ln_disch = ln(discharges)\n"
                    "gen double ln_op = ln(outpatient_charges)\ngen double ln_beds = ln(beds)\n"
                    "gen double ln_wage = ln(wage_fte)\n"
                    "quietly frontier ln_cost ln_disch ln_op ln_beds ln_wage, cost dist(exponential)\n",
                    encoding="utf-8",
                )
                st_wall_samples = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    subprocess.run([str(stata_bin), "-b", "do", str(one_do)], cwd=REPO_ROOT, check=True)
                    st_wall_samples.append((time.perf_counter() - t0) * 1000.0)
                    (REPO_ROOT / "stata_wall_cms.log").unlink(missing_ok=True)
                stata_cms_wall_ms = statistics.median(st_wall_samples)

                stata_rows: dict[str, list[dict]] = {}
                with stata_out_csv.open("r", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        stata_rows.setdefault(row["workload"], []).append(row)

                st_map = {
                    "cms_exp": "cms_hcris_exp",
                    "chilean_pl_tn": "chilean_pitt_lee_tn",
                    "scale_cms_100k": "scale_cms_100k",
                }
                for sk, wk in st_map.items():
                    if sk in stata_rows:
                        ms_vals = [float(r["compute_ms"]) for r in stata_rows[sk]]
                        r0 = stata_rows[sk][0]
                        st_ll = float(r0["log_lik"])
                        workloads_out[wk]["stata_compute_ms"] = round(statistics.median(ms_vals), 4)
                        workloads_out[wk]["stata_ll"] = st_ll
                        workloads_out[wk]["parity_vs_stata_ll_diff"] = abs(workloads_out[wk]["rust_ll"] - st_ll)
                        if sk == "cms_exp":
                            workloads_out[wk]["stata_wall_ms"] = round(stata_cms_wall_ms, 4)
                            st_th = np.array([float(r0[f"b{i}"]) for i in range(5)] + [float(r0["p5"]), float(r0["p6"])])
                            workloads_out[wk]["parity_vs_stata_theta_max_diff"] = float(
                                np.max(np.abs(np.asarray(workloads_out[wk]["rust_theta"]) - st_th))
                            )
                        elif sk == "chilean_pl_tn":
                            st_th = np.array(
                                [float(r0[f"b{i}"]) for i in range(5)]
                                + [float(r0["p5"]), float(r0["p6"]), float(r0["p7"])]
                            )
                            workloads_out[wk]["parity_vs_stata_theta_max_diff"] = float(
                                np.max(np.abs(np.asarray(workloads_out[wk]["rust_theta"]) - st_th))
                            )

                # Verify exact OIM, OPG, Robust, Cluster SE parity against StataNow 19.5 SE on CMS HCRIS
                for vce in ("oim", "opg", "robust", "cluster"):
                    key = f"cms_exp_se_{vce}"
                    if key in stata_rows:
                        r0 = stata_rows[key][0]
                        st_se = np.array([float(r0[f"b{i}"]) for i in range(5)])
                        extra = ["--cluster", "cluster_id"] if vce == "cluster" else []
                        rs_v = _run_rust_cli(
                            [
                                "cross-section",
                                "--csv",
                                "data/cms_hcris_fy2024_sth.csv",
                                "--y",
                                "ln(total_costs)",
                                "--x",
                                "ln(discharges),ln(outpatient_charges),ln(beds),ln(wage_fte)",
                                "--frontier",
                                "cost",
                                "--dist",
                                "exponential",
                                "--vce",
                                vce,
                                *extra,
                            ]
                        )
                        rs_se = np.asarray(rs_v["beta_se"])
                        stata_vce_parity[vce] = float(np.max(np.abs(rs_se - st_se)))

        # Compute speedups per workload
        for wk, wdata in workloads_out.items():
            rm = wdata["rust_inproc_ms"]
            wdata["speedup_vs_c_clang"] = round(wdata["c_clang_inproc_ms"] / rm, 2)
            wdata["speedup_vs_python"] = round(wdata["python_inproc_ms"] / rm, 2)
            if "r_inproc_ms" in wdata:
                wdata["speedup_vs_r"] = round(wdata["r_inproc_ms"] / rm, 2)
            if "stata_compute_ms" in wdata:
                wdata["speedup_vs_stata_compute"] = round(wdata["stata_compute_ms"] / rm, 2)
            if "stata_wall_ms" in wdata:
                wdata["speedup_vs_stata_wall"] = round(wdata["stata_wall_ms"] / rm, 2)

        # 4. Collect Rich Real-Data Empirical Findings for README & Audit Trail
        empirical_findings = {}
        if not args.check:
            cms_exp_oim = _run_rust_cli(
                [
                    "cross-section",
                    "--csv",
                    "data/cms_hcris_fy2024_sth.csv",
                    "--y",
                    "ln(total_costs)",
                    "--x",
                    "ln(discharges),ln(outpatient_charges),ln(beds),ln(wage_fte)",
                    "--frontier",
                    "cost",
                    "--dist",
                    "exponential",
                    "--vce",
                    "oim",
                ]
            )
            cms_exp_cl = _run_rust_cli(
                [
                    "cross-section",
                    "--csv",
                    "data/cms_hcris_fy2024_sth.csv",
                    "--y",
                    "ln(total_costs)",
                    "--x",
                    "ln(discharges),ln(outpatient_charges),ln(beds),ln(wage_fte)",
                    "--frontier",
                    "cost",
                    "--dist",
                    "exponential",
                    "--vce",
                    "cluster",
                    "--cluster",
                    "cluster_id",
                ]
            )
            cms_exp_uhet = _run_rust_cli(
                [
                    "cross-section",
                    "--csv",
                    "data/cms_hcris_fy2024_sth.csv",
                    "--y",
                    "ln(total_costs)",
                    "--x",
                    "ln(discharges),ln(outpatient_charges),ln(beds),ln(wage_fte)",
                    "--z-u",
                    "rural,teaching",
                    "--frontier",
                    "cost",
                    "--dist",
                    "exponential",
                ]
            )
            ch_models = {}
            for m, extra in (
                ("pitt_lee_tn", []),
                ("bc92_hn", []),
                ("tfe_csw2014", ["--drop-singletons"]),
                ("tre_halton", ["--n-draws", "100"]),
                ("klh_2014", ["--drop-singletons", "--n-draws", "100"]),
            ):
                d = _run_rust_cli(
                    [
                        "panel",
                        "--csv",
                        "data/chilean.csv",
                        "--id",
                        "idvar",
                        "--time",
                        "timevar",
                        "--y",
                        "Y",
                        "--x",
                        "sX,fX1,fX2,pX",
                        "--model",
                        m,
                        *extra,
                    ]
                )
                ch_models[m] = {
                    "n_obs": d["n_obs"],
                    "n_panels": d["n_panels"],
                    "n_singletons_dropped": d["n_singletons_dropped"],
                    "log_lik": round(d["log_lik"], 4),
                    "beta": [round(v, 5) for v in d["beta"]],
                    "beta_se": [round(v, 5) for v in d["beta_se"]],
                    "sigma_u": round(d["sigma_u"], 5),
                    "sigma_v": round(d["sigma_v"], 5),
                    "sigma_alpha": round(d["sigma_alpha"], 5) if d["sigma_alpha"] is not None else None,
                    "sigma_eta": round(d["sigma_eta"], 5) if d["sigma_eta"] is not None else None,
                    "mu": round(d["mu"], 5) if d["mu"] is not None else None,
                    "eta": round(d["eta"], 6) if d["eta"] is not None else None,
                    "mean_bc88_eff": round(d["efficiency_summary"]["mean_bc88_eff"], 4),
                    "median_bc88_eff": round(d["efficiency_summary"]["median_bc88_eff"], 4),
                    "p10_bc88_eff": round(d["efficiency_summary"]["p10_bc88_eff"], 4),
                    "p90_bc88_eff": round(d["efficiency_summary"]["p90_bc88_eff"], 4),
                    "converged": d["converged"],
                }
            empirical_findings = {
                "cms_hcris_fy2024": {
                    "n_hospitals": cms_exp_oim["n_obs"],
                    "ols_skewness": round(cms_exp_oim["skewness"]["skewness"], 4),
                    "m3t_stat": round(cms_exp_oim["skewness"]["m3t_stat"], 2),
                    "log_lik": round(cms_exp_oim["log_lik"], 4),
                    "lr_stat_vs_ols": round(cms_exp_oim["lr_stat_vs_ols"], 2),
                    "wald_chi2_oim": round(cms_exp_oim["wald_chi2"], 2),
                    "wald_chi2_cluster": round(cms_exp_cl["wald_chi2"], 2),
                    "beta": [round(v, 5) for v in cms_exp_oim["beta"]],
                    "beta_se_oim": [round(v, 5) for v in cms_exp_oim["beta_se"]],
                    "beta_se_cluster": [round(v, 5) for v in cms_exp_cl["beta_se"]],
                    "sigma_u": round(cms_exp_oim["sigma_u"], 5),
                    "sigma_v": round(cms_exp_oim["sigma_v"], 5),
                    "lambda": round(cms_exp_oim["lambda"], 5),
                    "mean_bc88_eff": round(cms_exp_oim["efficiency_summary"]["mean_bc88_eff"], 4),
                    "median_bc88_eff": round(cms_exp_oim["efficiency_summary"]["median_bc88_eff"], 4),
                    "p10_bc88_eff": round(cms_exp_oim["efficiency_summary"]["p10_bc88_eff"], 4),
                    "p90_bc88_eff": round(cms_exp_oim["efficiency_summary"]["p90_bc88_eff"], 4),
                    "uhet_log_lik": round(cms_exp_uhet["log_lik"], 4),
                    "uhet_gamma": [round(v, 5) for v in cms_exp_uhet["gamma"]],
                    "uhet_gamma_se": [round(v, 5) for v in cms_exp_uhet["gamma_se"]],
                },
                "chilean_manufacturing": ch_models,
            }

        mle_max_abs_diff = max(
            workloads_out["cms_hcris_exp"]["parity_vs_python_theta_max_diff"],
            workloads_out["chilean_pitt_lee_tn"]["parity_vs_python_theta_max_diff"],
            workloads_out["chilean_tre_halton"]["parity_vs_python_theta_max_diff"],
            prod_cost_diff,
        )

        # Primary headline scale benchmark = chilean_tre_halton (or scale_tre_10k in full mode)
        headline_wk = workloads_out.get("scale_tre_10k", workloads_out["chilean_tre_halton"])
        receipt = {
            "repo": "sfpanel-rs",
            "crate": "sfpanel",
            "version": "sota-v2",
            "domain": "econometrics",
            "measured_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "hardware": {
                "cpu": _cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"]),
                "cores": int(_cmd_out(["sysctl", "-n", "hw.ncpu"]) or 0),
                "ram_gib": round(int(_cmd_out(["sysctl", "-n", "hw.memsize"]) or 0) / (1024**3), 1),
                "os": f"{platform.system()} {platform.mac_ver()[0]} ({platform.machine()})",
            },
            "toolchain": {
                "rustc": _cmd_out(["rustc", "--version"]),
                "rustflags": "-C target-cpu=native (release, lto=fat, codegen-units=1)",
                "clang": _cmd_out(["clang", "--version"]),
                "clang_flags": "-O3 -mcpu=native -pthread -lm",
                "stata": stata_version,
                "r": r_version,
                "python": f"Python {platform.python_version()} (numpy {np.__version__})",
            },
            "datasets": {
                "cms_hcris_fy2024_sth.csv": {
                    "rows": len(y_cms),
                    "sha256": _sha256(DATA_DIR / "cms_hcris_fy2024_sth.csv"),
                },
                "chilean.csv": {
                    "rows": len(y_ch),
                    "panels": len(t_lens_ch),
                    "sha256": _sha256(DATA_DIR / "chilean.csv"),
                },
            },
            "workloads": workloads_out,
            "kernels": kernels_out,
            "engines": {
                "rust_inproc": {
                    "median_ms": headline_wk["rust_inproc_ms"],
                    "n_obs": headline_wk["n_obs"],
                    "threads": "auto (<= 8 via std::thread::scope)",
                },
                "c_clang_inproc": {
                    "median_ms": headline_wk["c_clang_inproc_ms"],
                    "n_obs": headline_wk["n_obs"],
                    "threads": "8 pthreads (-O3 -mcpu=native)",
                },
                "python_inproc": {
                    "median_ms": headline_wk["python_inproc_ms"],
                    "n_obs": headline_wk["n_obs"],
                },
            },
            "parity": {
                "max_abs_diff": mle_max_abs_diff,
                "ll_max_abs_diff": ll_max_abs_diff,
                "ll_grad_max_abs_diff": ll_grad_max_abs_diff,
                "ll_grad_max_rel_diff": ll_grad_max_rel_diff,
                "cms_exp_vs_stata_ll_diff": workloads_out["cms_hcris_exp"].get("parity_vs_stata_ll_diff"),
                "chilean_pl_tn_vs_stata_ll_diff": workloads_out["chilean_pitt_lee_tn"].get("parity_vs_stata_ll_diff"),
                "cms_exp_vce_se_max_diff_vs_stata": stata_vce_parity,
                "prod_vs_cost_beta_symmetry_diff": prod_cost_diff,
                "csw2014_sigma_v_err": csw_sv_err,
                "dummy_tfe_sigma_v_err": dum_sv_err,
            },
            "empirical_findings": empirical_findings,
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    out_path = args.out
    if out_path is None and not args.check:
        out_path = RESULTS_PATH
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    if args.check:
        if ll_max_abs_diff > 1e-10:
            print(f"ERROR: analytical LL diff {ll_max_abs_diff:.3e} > 1e-10", file=sys.stderr)
            sys.exit(1)
        if ll_grad_max_abs_diff > 1e-9:
            print(f"ERROR: analytical grad diff {ll_grad_max_abs_diff:.3e} > 1e-9", file=sys.stderr)
            sys.exit(1)
        if mle_max_abs_diff > 1e-5:
            print(f"ERROR: MLE parity diff {mle_max_abs_diff:.3e} > 1e-5", file=sys.stderr)
            sys.exit(1)
        print(
            f"PASS: cms_rust={workloads_out['cms_hcris_exp']['rust_inproc_ms']:.3f}ms "
            f"(vs C={workloads_out['cms_hcris_exp']['c_clang_inproc_ms']:.3f}ms, py={workloads_out['cms_hcris_exp']['python_inproc_ms']:.3f}ms), "
            f"tre_rust={workloads_out['chilean_tre_halton']['rust_inproc_ms']:.3f}ms "
            f"(vs C={workloads_out['chilean_tre_halton']['c_clang_inproc_ms']:.3f}ms, py={workloads_out['chilean_tre_halton']['python_inproc_ms']:.3f}ms), "
            f"ll_diff={ll_max_abs_diff:.3e}, grad_diff={ll_grad_max_abs_diff:.3e}, mle_diff={mle_max_abs_diff:.3e}"
        )
    else:
        print(json.dumps({"workloads": {k: {kk: vv for kk, vv in v.items() if kk != "rust_theta"} for k, v in workloads_out.items()}, "kernels": kernels_out}, indent=2))
        print("Stata VCE SE max abs diff:", stata_vce_parity)
        print(f"Analytical LL/grad max_abs_diff={ll_grad_max_abs_diff:.3e}, max_rel_diff={ll_grad_max_rel_diff:.3e}")


if __name__ == "__main__":
    main()
