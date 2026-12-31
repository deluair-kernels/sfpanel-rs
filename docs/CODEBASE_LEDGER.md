# Codebase Ledger (`sfpanel-rs`)

Authoritative architecture, invariant, dataset, and verification ledger for `sfpanel-rs` (SOTA v2).

## Workspace Structure

- `Cargo.toml`: Workspace root (`sfpanel-core`, `sfpanel-cli`), `[profile.release]` tuned with `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`.
- `crates/sfpanel-core/`: Pure `std` Rust library (`[dependencies]` empty, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, zero `.unwrap()`/`.expect()`/`panic!`/`todo!`/`unimplemented!`).
  - `src/dist.rs`: Cody (1969) `erfc_approx`, scaled `erfcx_pos_ge` with zero-`exp()` left-tail cancellation in `log_phi_and_mills`, `inv_mills_with_derivs`, Acklam + Halley `inv_norm_cdf`, cancellation-free `inv_norm_cdf_log_upper`, Golub-Welsch `gauss_hermite`, Halton QMC draws, Lanczos `lgamma`, `gamma_q`, `chi2_sf`, `mixed_chi2_p_value`, Coelli (1995) `ols_skewness_diagnostics`.
  - `src/linalg.rs`: Row-major `DenseMatrix`, Cholesky with adaptive ridge, LU partial pivoting, Jacobi `sym_eigen`, Householder QR `ols_fit` (returning exact `vcov`), `multi_ols_fit`, column-pivoted QR `pivoted_qr_reduce`, `sandwich_vcov`, and `wald_joint_slopes`.
  - `src/optim.rs`: `VceType::{Oim, Opg, Robust, Cluster}`, safeguarded Wolfe BFGS (`minimize_bfgs`) with exact forward-FD initial-Hessian Cholesky preconditioning (`d <= 20`), bounded L-BFGS (`minimize_lbfgs` for `d > 36`), basin-aware `multi_start_maximize`, central-FD `hessian_covariance`, and `apply_vce`.
  - `src/efficiency.rs`: JLMS $E[u|e]$, BC88 $E[\exp(-u)|e]$, fast draw-loop `jlms_and_bc88_only`, Horrace-Schmidt (1996) conditional CIs via `inv_norm_cdf_log_upper`, and `EfficiencySummary` with exact linear-interpolated quantiles (`p10`, `p25`, `median`, `p75`, `p90`).
  - `src/csv.rs`: RFC-4180 CSV parser (`CsvTable`) handling quoted commas, arbitrary non-numeric columns, listwise missing-value deletion (`CsvMissingPolicy::DropRow`), inline `ln(col)` / `log(col)` transforms, and deterministic integer/string cluster & panel ID extraction.
  - `src/cross_section.rs`: Production & Cost frontiers across `HalfNormal`, `Exponential`, `TruncatedNormal` (Stevenson 1980 / BC95 / Wang 2002), hoisted homoskedastic fast paths, parallel observation chunks (`n >= 4096`), `CrossSectionEvaluator`, per-observation score matrix for `Opg`/`Robust`/`Cluster` VCE, parallel efficiency scoring, and delta-method Wang (2002) marginal effects.
  - `src/panel.rs`: `PittLeeHalfNormal`, `PittLeeTruncNormal`, `BatteseCoelli92`, `BatteseCoelli92HalfNormal`, `TfeChenSchmidtWang2014` (adaptive Gauss-Hermite CSN-MLE), `TfeDummy`, `TreHalton` (Halton QMC SMLE), `KlhFourComponent` (3-step & joint 2D SMLE), `KarakaplanKutlu2017` (Cholesky control-function endogenous MLE), chunk-level zero-allocation `parallel_panel_chunk`, `PanelEvaluator`, panel-level score matrices for VCE, and `drop_singletons`.
  - `src/json.rs`: Zero-dependency JSON parser and serializer.
  - `tests/sfa_tests.rs`: 11 comprehensive tests covering 4th-order Richardson FD gradient checks for all 11 cross-section & panel models, production/cost symmetry, Wang (2002) non-monotonicity, CSW2014 vs Dummy TFE bias, KK17 endogeneity correction, KLH 4-component decomposition, bounded L-BFGS, RFC-4180 CSV + pivoted QR collinearity drop, and exact real-data parity against StataNow 19.5 SE on CMS HCRIS FY 2024 and Chilean ENIA panels.
- `crates/sfpanel-cli/`: Zero-dependency CLI binary (`sfpanel`) supporting `cross-section`, `panel`, `eval-ll`, and in-process `bench` (`--runs`, `--warmup`, `--eval-only`).
- `data/`: Real public empirical datasets (`cms_hcris_fy2024_sth.csv`, `chilean.csv`) + `data/MANIFEST.md` with exact sources, vintages, and SHA-256 checksums.
- `benchmarks/`:
  - `bench_c.c`: Symmetric C11 multi-threaded (`clang -O3 -mcpu=native -pthread -lm`) harness.
  - `bench_stata.do`: Actual StataNow 19.5 SE batch benchmark (`set type double`, `timer on 1`, OIM/OPG/Robust/Cluster VCE export).
  - `bench_r.R`: Actual R 4.6.2 vectorized analytical benchmark.
  - `run_benchmarks.py`: Multi-engine orchestrator and parity verifier producing `benchmarks/results.json`.
- `scripts/verify.sh`: 100% local CI gate (zero `.github/workflows`, zero-leakage scan, core purity scan, `cargo fmt --check`, `cargo clippy -D warnings`, `cargo test --release`, `ruff check`, live multi-engine parity check).

## Key Engineering Invariants & Gotchas

1. **Stata Double Precision:** Stata defaults to `float32` on `gen` and `import delimited`; parity scripts MUST set `set type double` to achieve `1e-12` log-likelihood parity.
2. **Tail Cutoff Unification:** `log_norm_cdf`, `inv_mills_with_derivs`, and `log_phi_and_mills` share exact continuous asymptotics; `log_phi_and_mills` uses `erfcx_pos_ge` to eliminate `exp(-x^2/2)` cancellation in left tails (`x <= -0.663`), outperforming Apple `libm erfc` by `1.20x` in safe Rust.
3. **Zero Inner-Loop Allocations in QMC SMLE:** `eval_tre_halton_ll_grad_scores` and `eval_klh_joint_ll_grad_scores` allocate flat `n_draws * d` scratch buffers once per worker thread, and posterior efficiency loops use `jlms_and_bc88_only` to avoid redundant Horrace-Schmidt inverse-normal calls per draw.
4. **Local CI Only:** No `.github/workflows/*.yml` files exist; all verification runs locally via `./scripts/verify.sh`.
