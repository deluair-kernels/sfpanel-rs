//! `sfpanel-core`: Pure `std` general-purpose Cross-Sectional and Panel Stochastic Frontier
//! Analysis (SFA) engine.
//!
//! Covers:
//! - Cross-sectional Production (`y = x'b + v - u`) and Cost (`y = x'b + v + u`) frontiers
//!   across `HalfNormal`, `Exponential`, and `TruncatedNormal` (Stevenson 1980) with
//!   Battese & Coelli (1995) heteroskedastic inefficiency determinants (`mu_i = z_i' delta`,
//!   `sigma_{u,i}^2 = exp(z_i' gamma)`, `sigma_{v,i}^2 = exp(w_i' omega)`) and Wang (2002)
//!   non-monotonic analytical marginal effects with delta-method standard errors.
//! - Panel SFA estimators:
//!   - Pitt & Lee (1981) time-invariant Random Effects (`HalfNormal` / `TruncatedNormal`)
//!   - Battese & Coelli (1992) time-varying decay (`eta(t - T_i)`)
//!   - Greene (2005) True Fixed Effects via Chen-Schmidt-Wang (2014) incidental-parameter-free
//!     within-transformed closed-skew-normal (CSN) MLE plus concentrated dummy TFE
//!   - Greene (2005) True Random Effects via Halton QMC simulated MLE (`std::thread::scope`)
//!   - Kumbhakar-Lien-Hardaker (2014) 4-component persistent + transient inefficiency
//!   - Karakaplan & Kutlu (2017) endogenous SFA via Cholesky-factorized control-function MLE
//! - Efficiency & Inference:
//!   - Jondrow-Lovell-Materov-Schmidt (`JLMS`) `E[u|e]`
//!   - Battese-Coelli (1988) `E[exp(-u)|e]`
//!   - Horrace & Schmidt (1996) conditional confidence intervals
//!   - OLS residual skewness diagnostics (`M3T`) and mixed chi-squared (`0.5 * chi2(1)`) LR tests

#![forbid(unsafe_code)]
#![warn(missing_docs)]

/// Cross-sectional Stochastic Frontier estimators and Wang (2002) marginal effects.
pub mod cross_section;
/// RFC-4180 CSV ingestion with missing-value handling and string-ID encoding.
pub mod csv;
/// Statistical distributions, special functions, quadrature, Halton QMC, and skewness tests.
pub mod dist;
/// Conditional inefficiency/efficiency scoring and Horrace-Schmidt (1996) confidence intervals.
pub mod efficiency;
/// Error types.
pub mod error;
/// Minimal zero-dependency JSON parser and serializer.
pub mod json;
/// Contiguous dense linear algebra, pivoted QR rank reduction, and OLS primitives.
pub mod linalg;
/// Multi-start BFGS/L-BFGS likelihood optimizer and OIM/OPG/Robust/Cluster VCE estimation.
pub mod optim;
/// Panel Stochastic Frontier estimators (Pitt-Lee, BC92, TFE CSW2014/Dummy, TRE, KLH14, KK17).
pub mod panel;

pub use cross_section::{
    cross_section_loglik_and_grad, fit_cross_section, CrossSectionDist, CrossSectionEvaluator,
    CrossSectionFit, CrossSectionSpec, FrontierType, WangMarginalEffect,
};
pub use csv::{matrix_from_columns, CsvExtraction, CsvMissingPolicy, CsvTable};
pub use dist::{
    chi2_sf, halton_normal_draws, halton_uniform_draws, inv_mills, inv_mills_with_derivs,
    inv_norm_cdf, log_norm_cdf, log_phi_and_mills, mixed_chi2_p_value, norm_cdf, norm_pdf,
    ols_skewness_diagnostics, SkewnessDiagnostics,
};
pub use efficiency::{
    score_from_cond_trunc_norm, summarize_scores, EfficiencyScore, EfficiencySummary,
};
pub use error::SfError;
pub use json::JsonValue;
pub use linalg::{multi_ols_fit, ols_fit, pivoted_qr_reduce, DenseMatrix, OlsFit};
pub use optim::{OptimOptions, OptimResult, VceType};
pub use panel::{
    fit_panel, panel_loglik_and_grad, KlhMethod, PanelEvaluator, PanelFit, PanelModel, PanelSpec,
};
