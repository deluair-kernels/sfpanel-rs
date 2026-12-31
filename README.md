# sfpanel-rs

General-purpose cross-sectional and panel Stochastic Frontier Analysis (SFA) engine in pure `std` Rust (`#![forbid(unsafe_code)]`, zero external runtime crate dependencies).

Built as a high-performance, self-contained replacement for Stata `frontier`, `xtfrontier`, `sfpanel`, and `xtsfkk` workflows across hospital cost benchmarking, industrial productivity panels, utility regulation, and endogenous frontier econometrics.

## Capabilities

- **Cross-Sectional Frontiers (`cross_section`)**:
  - **Production (`y = x'b + v - u`)** and **Cost (`y = x'b + v + u`)** frontiers.
  - **Half-Normal**, **Exponential**, and **Truncated-Normal (Stevenson 1980)** distributions.
  - **Battese & Coelli (1995)** conditional inefficiency mean $\mu_i = z_i'\delta$ and **heteroskedastic variances** $\sigma_{u,i}^2 = \exp(z_{u,i}'\gamma)$, $\sigma_{v,i}^2 = \exp(w_i'\omega)$ — including doubly-heteroskedastic Truncated-Normal models that Stata's built-in `frontier` rejects (`r(198)`).
  - **Wang (2002)** non-monotonic analytical marginal effects $\partial E[u_i]/\partial z_{ik}$ and $\partial V[u_i]/\partial z_{ik}$ (`AME` & `MEM`) with delta-method standard errors.
- **Panel SFA Estimators (`panel`)**:
  - **Pitt & Lee (1981)** time-invariant Random Effects (`HalfNormal` and `TruncatedNormal` — exact match to Stata `xtfrontier, ti`).
  - **Battese & Coelli (1992)** time-varying decay $u_{it} = \exp(-\eta(t_{it} - T_i^{\max})) u_i$ (`BatteseCoelli92` with free $\mu$ and `BatteseCoelli92HalfNormal` with $\mu = 0$).
  - **Greene (2005) True Fixed Effects (TFE)**: **Chen, Schmidt & Wang (2014)** incidental-parameter-free exact within-transformed closed-skew-normal (CSN) MLE via adaptive Gauss-Hermite quadrature, plus concentrated dummy TFE (`TfeDummy`) and graceful singleton-panel dropping (`--drop-singletons`).
  - **Greene (2005) True Random Effects (TRE)**: Halton QMC simulated MLE parallelized via `std::thread::scope` with zero inner-loop heap allocations.
  - **Kumbhakar, Lien & Hardaker (2014) 4-Component Model**: Separates firm heterogeneity $\mu_i$, persistent inefficiency $\eta_i$, noise $v_{it}$, and transient inefficiency $u_{it}$ via 3-step and joint 2D Halton QMC SMLE.
  - **Karakaplan & Kutlu (2017) Endogenous SFA**: Cholesky-factorized control-function joint MLE with joint endogeneity Wald test ($H_0: \eta = 0$).
- **Inference, Diagnostics & Real-Data Ingestion (`optim`, `linalg`, `csv`, `efficiency`)**:
  - **Variance-Covariance Estimators (`VceType`)**: `Oim` (observed information), `Opg` (BHHH), `Robust` (Huber-White sandwich), and `Cluster` (CRV1 cluster-robust sandwich), verified to `2.8e-11`–`2.3e-7` against StataNow 19.5 SE.
  - **Efficiency Scoring & Quantiles**: JLMS $E[u|e]$, Battese & Coelli (1988) $E[\exp(-u)|e]$, Horrace & Schmidt (1996) conditional $(1-\alpha)$ confidence intervals, and full efficiency quantiles (`p10`, `p25`, `median`, `p75`, `p90`).
  - **Diagnostics & Data Guards**: Joint slope Wald $\chi^2$, Coelli (1995) `M3T` skewness test, mixed $\frac{1}{2}\chi^2(1)$ LR test vs OLS, column-pivoted QR collinearity detection (`--drop-collinear`), RFC-4180 CSV parser with quoted fields, string cluster/panel ID encoding, listwise missing-value handling (`--drop-missing`), and inline `ln(col)` expressions.
  - **Numerical Speed**: Scaled `erfcx` left-tail cancellation (`log_phi_and_mills` eliminates all `exp()` calls in left tails), exact forward-FD initial-Hessian BFGS with safeguarded Wolfe line search, flat thread-local scratch buffers, and `std::thread::scope` parallelism (`<= 8` threads).

## Real Empirical Datasets (`data/`)

All empirical tables and same-host benchmarks run directly on real public microdata documented in [`data/MANIFEST.md`](data/MANIFEST.md):

1. **`data/cms_hcris_fy2024_sth.csv`** (`2,977` US short-term acute care hospitals, FY 2024 CMS HCRIS Form 2552-10; `55` state/territory clusters; SHA-256 `610e1b61...df3`).
2. **`data/chilean.csv`** (`2,544` plant-years across `497` Chilean ENIA manufacturing plants, 1996–2006; `406` multi-period plants with $T_i \ge 2$ and `91` singletons; SHA-256 `ba3db35e...0de`).

## Real Empirical Findings

### 1. US Hospital Cost Frontier (CMS HCRIS FY 2024, $N = 2,977$)

Specification: $\ln(\text{total\_costs}_i) = \beta_0 + \beta_1 \ln(\text{discharges}_i) + \beta_2 \ln(\text{outpatient\_charges}_i) + \beta_3 \ln(\text{beds}_i) + \beta_4 \ln(\text{wage\_fte}_i) + v_i + u_i$ (Exponential cost frontier; OLS residual skewness `+1.1864`, Coelli `M3T = 26.43`, LR vs OLS $= 559.92$, $p < 10^{-16}$).

| Parameter | Estimate | OIM SE | State-Clustered SE (55 states) | Max SE Diff vs StataNow 19.5 SE |
|---|---:|---:|---:|---:|
| `ln(discharges)` | `0.37645` | `0.01696` | `0.04462` | `8.08e-08` (OIM) / `2.28e-07` (Cluster) |
| `ln(outpatient_charges)` | `0.25737` | `0.01027` | `0.03583` | `2.84e-11` (OPG) / `1.85e-07` (Robust) |
| `ln(beds)` | `0.30264` | `0.01875` | `0.04020` | — |
| `ln(wage_fte)` | `0.71915` | `0.02896` | `0.06759` | — |
| `_cons` | `0.65332` | `0.30854` | `0.53947` | — |
| $\sigma_u$ / $\sigma_v$ / $\lambda$ | `0.31562` / `0.25672` / `1.22944` | — | — | LL diff vs Stata: `1.82e-12` |

- **Cost Efficiency (`BC88`):** Mean `0.7637`, Median `0.8044`, P10 `0.5796`, P90 `0.8948`.
- **State-level clustering matters:** Clustering across 55 states widens discharge/bed/wage standard errors by `2.1x–3.5x` and reduces the joint slope Wald $\chi^2(4)$ from `22,931.16` (OIM) to `3,319.55`.
- **Heteroskedastic inefficiency (`uhet(rural, teaching)`):** Log-likelihood rises from `-1391.0301` to `-1389.3556` ($\hat\gamma_{\text{rural}} = +0.13967$, SE `0.08972`; $\hat\gamma_{\text{teaching}} = +0.10230$, SE `0.10575`).

### 2. Chilean Manufacturing Plant Production Panel (ENIA 1996–2006, $N = 2,544$, $497$ Plants)

Specification: $Y_{it} = \beta_0 + \beta_K \text{sX}_{it} + \beta_{L1} \text{fX1}_{it} + \beta_{L2} \text{fX2}_{it} + \beta_M \text{pX}_{it} + \alpha_i + v_{it} - u_{it}$.

| Panel Estimator | $N$ (Plants) | Log-Lik | $\hat\beta_K$ (`sX`) | $\hat\beta_M$ (`pX`) | $\hat\sigma_u$ | $\hat\sigma_v$ | $\hat\sigma_\alpha$ / $\hat\sigma_\eta$ | Mean / Median Eff (`BC88`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pitt-Lee (1981) TN (`xtfrontier, ti`) | 2,544 (497) | `-1253.4875` | `0.08223` | `0.24029` | `0.92061` | `0.27343` | $\hat\mu = 3.12048$ | `0.0725` / `0.0451` |
| Battese-Coelli (1992) HN ($\mu=0$) | 2,544 (497) | `-1459.8197` | `0.09078` | `0.24247` | `2.48196` | `0.28020` | $\hat\eta = 0.001102$ | `0.1516` / `0.1011` |
| Greene TFE — CSW (2014) | 2,453 (406)* | `-183.2375` | `0.04798` | `0.18383` | `0.36291` | `0.15864` | FE absorbed | `0.7712` / `0.7953` |
| Greene TRE — Halton QMC ($R=100$) | 2,544 (497) | `-1240.0182` | `0.08105` | `0.24211` | `0.31472` | `0.19660` | $\hat\sigma_\alpha = 1.03793$ | `0.7940` / `0.8080` |
| KLH (2014) 4-Component SMLE | 2,453 (406)* | `-1102.4957` | `0.07555` | `0.21991` | `0.33058` | `0.18367` | $\hat\sigma_\mu = 1.11897$, $\hat\sigma_\eta = 0.03687$ | `0.7863` / `0.8044` |

*\*`91` singleton plants ($T_i = 1$) dropped via `--drop-singletons`.*

**Key empirical result:** Time-invariant Pitt-Lee (1981) confounds unobserved plant heterogeneity with inefficiency ($\hat\sigma_u = 0.921$, collapsing mean efficiency to `7.3%`). Separating firm heterogeneity via CSW (2014) TFE, Greene TRE, or KLH (2014) recovers realistic transient technical efficiency (`77.1%–79.4%`) and attributes nearly all time-invariant dispersion to firm heterogeneity ($\hat\sigma_\mu = 1.119$) rather than persistent inefficiency ($\hat\sigma_\eta = 0.037$).

## Same-Host Multi-Engine Benchmarks (`benchmarks/results.json`)

Measured on **Apple M4** (`10` cores, `16 GiB RAM`, macOS `arm64`), `rustc 1.101.0` (`-C target-cpu=native`, `lto = "fat"`, `codegen-units = 1`, `<= 8` threads via `std::thread::scope`), `Apple clang 21.0.0` (`-O3 -mcpu=native -pthread -lm`, 8 pthreads), **StataNow 19.5 SE** (`set type double`, `timer on 1` compute-only + batch wall-clock), **R 4.6.2**, and **Python 3.12.13** (`NumPy 2.6.0` / `SciPy`). All medians are 7–9 runs with warmup.

### End-to-End Estimator Speed & Parity (In-Process Compute Median, ms)

| Workload | Rust (`sfpanel-core`) | Rust CLI Wall | C (`clang -O3`) | StataNow 19.5 SE (compute) | R 4.6.2 | Python (`SciPy`) | Speedup vs Stata / Py / R / C | Max LL Diff |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **CMS Hospitals Exp** ($N=2,977$) | **`2.28 ms`** | `10.05 ms` | `24.06 ms` | `28.0 ms` (`1,091.7 ms` wall) | `9.0 ms` | `8.82 ms` | **`12.3x`** (`478x` wall) / `3.9x` / `3.9x` / `10.5x` | `1.82e-12` (vs Stata) |
| **Chilean Panel Pitt-Lee TN** ($N=2,544$) | **`4.50 ms`** | `12.64 ms` | `7.05 ms` | `221.0 ms` (`xtfrontier, ti`) | `16.0 ms` | `12.92 ms` | **`49.1x`** / `2.9x` / `3.6x` / `1.6x` | `7.02e-09` (vs Stata) |
| **Chilean Panel TRE Halton** ($R=100$) | **`196.3 ms`** | `267.5 ms` | `534.6 ms` | *not in built-in SE* | `1,724.0 ms` | `1,951.7 ms` | — / **`9.9x`** / **`8.8x`** / `2.7x` | `2.27e-13` (vs Py/R/C) |
| **Scale CMS Hospitals** ($N=100,000$) | **`126.8 ms`** | `283.7 ms` | `9,272.2 ms`* | `601.0 ms` | `464.0 ms` | `430.7 ms` | **`4.7x`** / `3.4x` / `3.7x` / `73.1x`* | `1.09e-10` (vs Stata) |
| **Scale TRE Halton** ($10,000 \times R=100$) | **`707.8 ms`** | `1,167.6 ms` | `1,464.3 ms` | *not in built-in SE* | — | `3,719.6 ms`† | — / **`5.3x`** / — / `2.1x` | `4.55e-13` (vs C) |

*\*C solver uses unpreconditioned Armijo BFGS while Rust uses exact initial-Hessian Wolfe BFGS; see the pure kernel table below for a solver-free apples-to-apples Rust vs `clang -O3 -mcpu=native` comparison.*
*†Single-start Python/SciPy BFGS converged to a suboptimal local basin (`LL = -3984.5076`), whereas Rust multi-start and C both found the global optimum (`LL = -3984.4334`).*

### Raw Likelihood + Analytical Gradient Kernel Throughput (Solver-Free, 8 Threads)

| Kernel Pass (Single LL + Grad Eval) | Rust (`sfpanel-core`, safe `std`) | C (`clang -O3 -mcpu=native -pthread`) | Python (`NumPy`/`SciPy`) | Rust vs C | Rust vs Python | LL Diff (Rust vs C) |
|---|---:|---:|---:|---:|---:|---:|
| **CMS 100k Exponential** (`100,000` obs) | **`0.6661 ms`** | `0.7984 ms` | `4.6913 ms` | **`1.20x`** | **`7.04x`** | **`0.0`** |
| **Chilean TRE Halton** (`254,400` obs-draws) | **`1.6858 ms`** | `2.0200 ms` | `9.9222 ms` | **`1.20x`** | **`5.89x`** | **`2.27e-13`** |

## CLI Usage

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release -p sfpanel-cli

# Real CMS FY 2024 hospital cost frontier with state-clustered standard errors
./target/release/sfpanel cross-section \
  --csv data/cms_hcris_fy2024_sth.csv \
  --y "ln(total_costs)" \
  --x "ln(discharges),ln(outpatient_charges),ln(beds),ln(wage_fte)" \
  --frontier cost --dist exponential --vce cluster --cluster state

# Real Chilean manufacturing panel: Chen-Schmidt-Wang (2014) TFE dropping T=1 singletons
./target/release/sfpanel panel \
  --csv data/chilean.csv --id idvar --time timevar \
  --y Y --x sX,fX1,fX2,pX --model tfe_csw2014 --drop-singletons

# Real Chilean panel: Greene (2005) TRE Halton QMC SMLE (R = 100 draws)
./target/release/sfpanel panel \
  --csv data/chilean.csv --id idvar --time timevar \
  --y Y --x sX,fX1,fX2,pX --model tre_halton --n-draws 100

# In-process kernel/estimator benchmark
./target/release/sfpanel bench --input request.json --runs 9 --warmup 1
```

## Honest Limitations

- **Karakaplan-Kutlu (2017) panel fixed effects:** Currently implements the cross-sectional / pooled Cholesky control-function joint MLE (covering endogenous frontier inputs and heteroskedastic $z_u, w_v$ with joint Wald test and panel-clustered VCE), rather than the dynamic within-FE endogenous panel estimator.
- **Bootstrap VCE:** OIM, OPG, Robust, and Cluster-Robust CRV1 VCE are built in analytically; non-parametric panel-block bootstrap covariance is left to callers wrapping `fit_panel`.
- **Cross-sectional `TruncatedNormal` with simultaneous `z_mu` + `z_u`:** Like all Wang (2002) doubly-heteroskedastic truncated-normal likelihoods, extreme collinearity between `z_mu` and `z_u` on empirical data with heavy tails can produce flat ridges where multi-start convergence should be inspected via `converged` and `grad_inf_norm`.

## Local Verification

```bash
./scripts/verify.sh
```
