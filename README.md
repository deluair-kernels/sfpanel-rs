# sfpanel-rs

General-purpose cross-sectional and panel Stochastic Frontier Analysis (SFA) engine in pure `std` Rust (`#![forbid(unsafe_code)]`, zero external runtime crate dependencies).

Designed as a fast, self-contained replacement for Stata `frontier`, `xtfrontier`, `sfpanel`, and `xtsfkk` workflows across central bank efficiency benchmarking, utility regulation, hospital/agricultural productivity, and panel econometrics.

## Capabilities

- **Cross-Sectional Frontiers (`cross_section`)**:
  - **Production (`y = x'b + v - u`)** and **Cost (`y = x'b + v + u`)** frontiers.
  - **Half-Normal**, **Exponential**, and **Truncated-Normal (Stevenson 1980)** distributions.
  - **Battese & Coelli (1995)** conditional inefficiency mean $\mu_i = z_i'\delta$ and **heteroskedastic variances** $\sigma_{u,i}^2 = \exp(z_{u,i}'\gamma)$, $\sigma_{v,i}^2 = \exp(w_i'\omega)$.
  - **Wang (2002)** non-monotonic analytical marginal effects $\partial E[u_i]/\partial z_{ik}$ and $\partial V[u_i]/\partial z_{ik}$ (`AME` & `MEM`) with **delta-method standard errors**.
- **Panel SFA Estimators (`panel`)**:
  - **Pitt & Lee (1981)** time-invariant Random Effects (`HalfNormal` & `TruncatedNormal`).
  - **Battese & Coelli (1992)** time-varying decay $u_{it} = \exp(-\eta(t_{it} - T_i^{\max})) u_i$.
  - **Greene (2005) True Fixed Effects (TFE)**: **Chen, Schmidt & Wang (2014)** incidental-parameter-free exact within-transformed closed-skew-normal (CSN) MLE evaluated via adaptive Gauss-Hermite quadrature, plus concentrated dummy TFE (`TfeDummy`) for comparison.
  - **Greene (2005) True Random Effects (TRE)**: Halton QMC simulated MLE parallelized via `std::thread::scope`.
  - **Kumbhakar, Lien & Hardaker (2014) 4-Component Model**: Separating firm heterogeneity $\mu_i$, persistent inefficiency $\eta_i$, noise $v_{it}$, and transient inefficiency $u_{it}$ via 3-step (RE + CSW2014 + firm-mean SFA) and joint 2D Halton QMC SMLE.
  - **Karakaplan & Kutlu (2017) Endogenous SFA**: Cholesky-factorized control-function joint MLE handling endogenous frontier covariates & determinants with joint endogeneity Wald test ($H_0: \eta = 0$).
- **Efficiency & Inference (`efficiency`)**:
  - **JLMS** conditional expected inefficiency $E[u|e]$ and point efficiency $\exp(-E[u|e])$.
  - **Battese & Coelli (1988)** conditional efficiency $E[\exp(-u)|e]$.
  - **Horrace & Schmidt (1996)** conditional $(1 - \alpha)$ confidence intervals via cancellation-free log-tail inversion.
  - **Multi-start BFGS / L-BFGS** likelihood solvers, OLS residual skewness / Coelli (1995) `M3T` diagnostics, and mixed $\frac{1}{2}\chi^2(1)$ LR tests against OLS.

## Workspace Layout

- `crates/sfpanel-core`: Pure `std` library (`[dependencies]` empty, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`)
- `crates/sfpanel-cli`: Zero-dependency `sfpanel` CLI (`cross-section`, `panel`, `eval-ll`)
- `benchmarks/`: Deterministic data generator and Python (`NumPy`/`SciPy`) parity & scale runner (`results.json`)
- `scripts/verify.sh`: Local CI gate (zero `.github/workflows`, zero-leakage scan, `fmt`, `clippy -D warnings`, `cargo test --release`, `ruff`, idempotent parity/scale benchmark)

## CLI Usage

```bash
cargo build --release -p sfpanel-cli
./target/release/sfpanel cross-section --input request.json
./target/release/sfpanel cross-section --csv firms.csv --y log_y --x log_k,log_l --frontier production --dist truncated_normal --z-mu size,age --z-u size,age
./target/release/sfpanel panel --input panel_request.json
./target/release/sfpanel panel --csv panel.csv --id firm_id --time year --y log_y --x log_k,log_l --model tfe_csw2014
```

## Measured Parity & Scale Benchmark

Evaluated on Apple Silicon (`primary_host = "m5"`) using **Greene (2005) True Random Effects Halton QMC SMLE** (`250` panels $\times$ `6` periods = `1,500` observations, `100` Halton draws per firm, with `3` multi-starts + full Hessian covariance + JLMS/BC88/HS96 scores in Rust vs single-start vectorized `NumPy`/`SciPy` BFGS in Python), alongside analytical likelihood/gradient parity on Wang (2002) Truncated-Normal and TRE Halton:

- **Thread-count disclosure:** `sfpanel` uses `std::thread::scope` across up to 8 threads (`auto (<= 8 via std::thread::scope)`) for per-panel and cross-sectional likelihood/gradient passes.

| Engine | Median Time (ms) | Peak RSS (MiB) | Speedup | Max Abs Diff |
|---|---:|---:|---:|---:|
| `sfpanel` (`rust_m5`, release, `<= 8` threads) | 575.394 | 5.297 | 6.30x vs Python | 2.813e-08 (MLE) / 1.137e-12 (LL & grad) |
| Python (`numpy`/`scipy` BFGS) | 3623.431 | 119.125 | 1.00x | reference (Wang02 `4.764e-09`, TRE `2.813e-08`) |

Additional verified parity receipts in `benchmarks/results.json`:
- Production vs Cost $\beta$ sign symmetry diff: `0.0`
- Chen-Schmidt-Wang (2014) small-$T$ ($T=3$) $\sigma_v$ error: `0.0278` vs Greene Dummy TFE error: `0.3000`

## Local Verification

```bash
./scripts/verify.sh
```
