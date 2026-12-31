use std::collections::BTreeMap;
use std::f64::consts::{LN_2, PI, SQRT_2};
use std::thread;

use crate::cross_section::{fit_cross_section, CrossSectionDist, CrossSectionSpec, FrontierType};
use crate::dist::{
    chi2_sf, gauss_hermite, halton_normal_draws, halton_uniform_draws, inv_mills,
    inv_mills_with_derivs, inv_norm_cdf, log_norm_cdf, log_phi_and_mills, mixed_chi2_p_value,
    norm_cdf, ols_skewness_diagnostics, SkewnessDiagnostics,
};
use crate::efficiency::{
    jlms_and_bc88_only, score_from_cond_trunc_norm, summarize_scores, EfficiencyScore,
    EfficiencySummary,
};
use crate::error::SfError;
use crate::linalg::{multi_ols_fit, ols_fit, wald_joint_slopes, DenseMatrix};
use crate::optim::{apply_vce, hessian_covariance, multi_start_maximize, OptimOptions, VceType};

/// Panel Stochastic Frontier estimator family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PanelModel {
    /// Pitt & Lee (1981) time-invariant random-effects Half-Normal SFA.
    PittLeeHalfNormal,
    /// Pitt & Lee (1981) time-invariant random-effects Truncated-Normal SFA.
    PittLeeTruncNormal,
    /// Battese & Coelli (1992) time-varying decay SFA with truncated-normal mean `mu`
    /// (`u_{it} = exp(-eta * (t - T_i)) * u_i`, `u_i ~ N+(mu, sigma_u^2)`).
    BatteseCoelli92,
    /// Battese & Coelli (1992) time-varying decay SFA with half-normal `u_i ~ N+(0, sigma_u^2)`
    /// (restricted `mu = 0`, avoiding the `(mu -> inf, eta -> 0)` trend ridge).
    BatteseCoelli92HalfNormal,
    /// Greene (2005) True Fixed Effects estimated via Chen-Schmidt-Wang (2014)
    /// incidental-parameter-free exact within-transformed closed-skew-normal (CSN) MLE.
    TfeChenSchmidtWang2014,
    /// Greene (2005) True Fixed Effects via concentrated dummy-variable MLE (`alpha_i` concentrated out).
    TfeDummy,
    /// Greene (2005) True Random Effects via Halton QMC simulated MLE (`std::thread::scope`).
    TreHalton,
    /// Kumbhakar-Lien-Hardaker (2014) 4-component persistent + transient inefficiency SFA.
    KlhFourComponent,
    /// Karakaplan & Kutlu (2017) endogenous SFA via Cholesky-factorized control-function likelihood.
    KarakaplanKutlu2017,
}

impl PanelModel {
    /// Canonical snake_case identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PittLeeHalfNormal => "pitt_lee_hn",
            Self::PittLeeTruncNormal => "pitt_lee_tn",
            Self::BatteseCoelli92 => "battese_coelli_92",
            Self::BatteseCoelli92HalfNormal => "battese_coelli_92_hn",
            Self::TfeChenSchmidtWang2014 => "tfe_csw2014",
            Self::TfeDummy => "tfe_dummy",
            Self::TreHalton => "tre_halton",
            Self::KlhFourComponent => "klh_2014",
            Self::KarakaplanKutlu2017 => "karakaplan_kutlu_2017",
        }
    }
}

/// Estimation method for Kumbhakar-Lien-Hardaker (2014) 4-component SFA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KlhMethod {
    /// Classic 3-step RE-GLS + within-SFA + firm-effect SFA decomposition.
    ThreeStep,
    /// Joint 2D Halton QMC Simulated MLE warm-started from 3-step estimates.
    JointSmle,
}

/// Specification for panel Stochastic Frontier estimation.
#[derive(Debug, Clone)]
pub struct PanelSpec {
    /// Outcome vector `y` of length `N_obs`.
    pub y: Vec<f64>,
    /// Frontier design matrix `X` (`N_obs x K`).
    pub x: DenseMatrix,
    /// Firm / panel identifier per observation (length `N_obs`).
    pub ids: Vec<usize>,
    /// Time index per observation (length `N_obs`, used by BC92 and panel sorting).
    pub time: Vec<f64>,
    /// Production or Cost frontier.
    pub frontier: FrontierType,
    /// Panel estimator family.
    pub model: PanelModel,
    /// Number of Halton QMC draws per firm for TRE / KLH joint SMLE (default `200`).
    pub n_draws: usize,
    /// Skip prefix for Halton sequences (default `20`).
    pub halton_skip: usize,
    /// Estimation mode for KLH (2014) 4-component SFA (default `JointSmle`).
    pub klh_method: KlhMethod,
    /// Confidence level alpha for Horrace-Schmidt (1996) CIs (default `0.05`).
    pub alpha: f64,
    /// Optional endogenous covariates matrix `X_end` (`N_obs x K_end`) for Karakaplan-Kutlu (2017).
    pub x_endog: Option<DenseMatrix>,
    /// Optional instrument matrix `Z_iv` (`N_obs x Q_iv`) for Karakaplan-Kutlu (2017) reduced form.
    /// Must include all exogenous controls plus excluded instruments.
    pub z_iv: Option<DenseMatrix>,
    /// Optional heteroskedastic inefficiency log-variance matrix `Z_u` (`N_obs x P_u`) for KK17.
    pub z_u: Option<DenseMatrix>,
    /// Optional noise log-variance matrix `W_v` (`N_obs x P_v`) for KK17.
    pub w_v: Option<DenseMatrix>,
    /// Variance-covariance estimator (`Oim`, `Opg`, `Robust`, or `Cluster` at panel level).
    pub vce: VceType,
    /// If `true`, drop singleton panels (`T_i < 2`) for TFE/KLH instead of returning an error.
    pub drop_singletons: bool,
    /// Optimizer configuration.
    pub optim: OptimOptions,
}

impl PanelSpec {
    /// Creates a standard panel SFA specification with sensible defaults.
    pub fn new(
        y: Vec<f64>,
        x: DenseMatrix,
        ids: Vec<usize>,
        time: Vec<f64>,
        frontier: FrontierType,
        model: PanelModel,
    ) -> Self {
        Self {
            y,
            x,
            ids,
            time,
            frontier,
            model,
            n_draws: 200,
            halton_skip: 20,
            klh_method: KlhMethod::JointSmle,
            alpha: 0.05,
            x_endog: None,
            z_iv: None,
            z_u: None,
            w_v: None,
            vce: VceType::Oim,
            drop_singletons: false,
            optim: OptimOptions::default(),
        }
    }
}

/// Panel estimation result covering all 6 panel SFA families.
#[derive(Debug, Clone, PartialEq)]
pub struct PanelFit {
    /// Panel model estimated.
    pub model: PanelModel,
    /// Frontier type.
    pub frontier: FrontierType,
    /// Number of observations.
    pub n_obs: usize,
    /// Number of panels / firms.
    pub n_panels: usize,
    /// Frontier slope coefficients `beta`.
    pub beta: Vec<f64>,
    /// Standard errors for `beta`.
    pub beta_se: Vec<f64>,
    /// Estimated `sigma_u` (transient inefficiency scale).
    pub sigma_u: f64,
    /// Estimated `sigma_v` (idiosyncratic noise scale).
    pub sigma_v: f64,
    /// Estimated `lambda = sigma_u / sigma_v`.
    pub lambda: f64,
    /// Optional firm-effect heterogeneity scale `sigma_alpha` (TRE / KLH `sigma_mu`).
    pub sigma_alpha: Option<f64>,
    /// Optional persistent inefficiency scale `sigma_eta` (KLH 2014).
    pub sigma_eta: Option<f64>,
    /// Optional truncated-normal mean `mu` (Pitt-Lee TN / BC92).
    pub mu: Option<f64>,
    /// Optional BC92 time-decay parameter `eta`.
    pub eta: Option<f64>,
    /// Estimated firm fixed effects `alpha_i` (for TFE models) or RE posterior means.
    pub firm_effects: Vec<f64>,
    /// Karakaplan-Kutlu (2017) endogeneity correction coefficients `eta_endog`.
    pub kk_eta_endog: Vec<f64>,
    /// Karakaplan-Kutlu (2017) standard errors for `eta_endog`.
    pub kk_eta_endog_se: Vec<f64>,
    /// Karakaplan-Kutlu (2017) joint Wald test statistic `H0: eta_endog = 0`.
    pub kk_endogeneity_wald: Option<f64>,
    /// Karakaplan-Kutlu (2017) joint Wald test p-value.
    pub kk_endogeneity_p: Option<f64>,
    /// Maximized log-likelihood.
    pub log_lik: f64,
    /// OLS log-likelihood (or within-OLS for TFE).
    pub ols_log_lik: f64,
    /// LR test statistic vs OLS (`H0: no inefficiency`).
    pub lr_stat_vs_ols: f64,
    /// Mixed chi-squared (`0.5 * chi2(1)`) p-value for `lr_stat_vs_ols`.
    pub lr_p_value: f64,
    /// AIC.
    pub aic: f64,
    /// BIC.
    pub bic: f64,
    /// OLS residual skewness diagnostics.
    pub skewness: SkewnessDiagnostics,
    /// Full parameter vector `theta`.
    pub theta: Vec<f64>,
    /// Asymptotic parameter covariance matrix `V(theta)`.
    pub vcov: DenseMatrix,
    /// Per-observation efficiency scores in original observation order (transient / overall).
    pub efficiency: Vec<EfficiencyScore>,
    /// Per-panel persistent efficiency scores (for Pitt-Lee and KLH 2014).
    pub persistent_efficiency: Vec<EfficiencyScore>,
    /// Overall efficiency `PTE_i * RTE_{it}` for KLH 2014 (equals `efficiency` for non-KLH).
    pub overall_efficiency: Vec<f64>,
    /// Summary of primary efficiency scores.
    pub efficiency_summary: EfficiencySummary,
    /// Optimizer convergence flag.
    pub converged: bool,
    /// Gradient infinity norm at optimum.
    pub grad_inf_norm: f64,
    /// Optimizer iterations.
    pub iterations: usize,
    /// Whether Hessian covariance required eigenvalue floor clamping.
    pub hessian_repaired: bool,
    /// Variance-covariance estimator used for standard errors and Wald test.
    pub vce: VceType,
    /// Joint Wald chi-squared statistic testing all non-intercept frontier slopes equal zero.
    pub wald_chi2: f64,
    /// Degrees of freedom for `wald_chi2`.
    pub wald_df: usize,
    /// P-value for `wald_chi2`.
    pub wald_p_value: f64,
    /// Number of singleton (`T_i < 2`) panels dropped when `drop_singletons` is enabled.
    pub n_singletons_dropped: usize,
}

#[derive(Debug, Clone)]
struct PanelGroup {
    obs_indices: Vec<usize>,
    y: Vec<f64>,
    x: DenseMatrix,
    time: Vec<f64>,
    t_max: f64,
    // Within-demeaned copies (used by CSW2014 and KLH)
    y_within: Vec<f64>,
    x_within: DenseMatrix,
}

#[derive(Debug, Clone)]
struct PreparedPanel {
    n_obs: usize,
    n_panels: usize,
    k_x: usize,
    s: f64,
    groups: Vec<PanelGroup>,
    y_all: Vec<f64>,
    x_all: DenseMatrix,
    ids_all: Vec<usize>,
    time_all: Vec<f64>,
    n_singletons_dropped: usize,
    max_t: usize,
}

fn prepare_panel(spec: &PanelSpec, require_t_ge_2: bool) -> Result<PreparedPanel, SfError> {
    let n_obs = spec.y.len();
    if n_obs < 4 {
        return Err(SfError::InvalidInput(format!(
            "panel SFA requires at least 4 observations, got {n_obs}"
        )));
    }
    if spec.x.rows != n_obs || spec.x.cols == 0 {
        return Err(SfError::InvalidInput(format!(
            "X shape {}x{} incompatible with n_obs={n_obs}",
            spec.x.rows, spec.x.cols
        )));
    }
    if spec.ids.len() != n_obs || spec.time.len() != n_obs {
        return Err(SfError::InvalidInput(
            "ids and time vectors must match y length".to_string(),
        ));
    }
    if spec.y.iter().any(|v| !v.is_finite())
        || spec.x.data.iter().any(|v| !v.is_finite())
        || spec.time.iter().any(|v| !v.is_finite())
    {
        return Err(SfError::InvalidInput(
            "non-finite entries in y, X, or time".to_string(),
        ));
    }
    if !spec.alpha.is_finite() || spec.alpha <= 0.0 || spec.alpha >= 1.0 {
        return Err(SfError::InvalidInput(format!(
            "alpha must be in (0, 1), got {}",
            spec.alpha
        )));
    }

    let k_x = spec.x.cols;
    let mut by_id: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (idx, &id) in spec.ids.iter().enumerate() {
        by_id.entry(id).or_default().push(idx);
    }

    let mut groups = Vec::with_capacity(by_id.len());
    let mut n_singletons_dropped = 0usize;
    let mut kept_obs_mask = vec![false; n_obs];
    let mut max_t = 0usize;

    for (id, mut obs_indices) in by_id {
        obs_indices.sort_by(|&a, &b| spec.time[a].total_cmp(&spec.time[b]));
        let t_len = obs_indices.len();
        if require_t_ge_2 && t_len < 2 {
            if spec.drop_singletons {
                n_singletons_dropped += 1;
                continue;
            }
            return Err(SfError::InvalidInput(format!(
                "panel {id} has only {t_len} observation(s); fixed-effects SFA requires T_i >= 2"
            )));
        }
        if t_len > max_t {
            max_t = t_len;
        }
        for &obs_i in &obs_indices {
            kept_obs_mask[obs_i] = true;
        }
        let mut y_g = Vec::with_capacity(t_len);
        let mut t_g = Vec::with_capacity(t_len);
        let mut x_g = DenseMatrix::zeros(t_len, k_x);
        let mut t_max = f64::NEG_INFINITY;
        let mut y_sum = 0.0;
        let mut x_sum = vec![0.0; k_x];

        for (r, &obs_i) in obs_indices.iter().enumerate() {
            let yi = spec.y[obs_i];
            let ti = spec.time[obs_i];
            y_g.push(yi);
            t_g.push(ti);
            y_sum += yi;
            if ti > t_max {
                t_max = ti;
            }
            for (c, xs) in x_sum.iter_mut().enumerate() {
                let xij = spec.x.get(obs_i, c);
                x_g.set(r, c, xij);
                *xs += xij;
            }
        }
        let inv_t = 1.0 / (t_len as f64);
        let y_mean = y_sum * inv_t;
        let mut y_within = Vec::with_capacity(t_len);
        let mut x_within = DenseMatrix::zeros(t_len, k_x);
        for (r, &ygr) in y_g.iter().enumerate() {
            y_within.push(ygr - y_mean);
            for (c, &xs) in x_sum.iter().enumerate() {
                x_within.set(r, c, x_g.get(r, c) - xs * inv_t);
            }
        }

        groups.push(PanelGroup {
            obs_indices,
            y: y_g,
            x: x_g,
            time: t_g,
            t_max,
            y_within,
            x_within,
        });
    }

    if groups.is_empty() {
        return Err(SfError::InvalidInput(
            "no valid panels remain after filtering singletons".to_string(),
        ));
    }

    let (n_obs_kept, y_all, x_all, ids_all, time_all) = if n_singletons_dropped == 0 {
        (
            n_obs,
            spec.y.clone(),
            spec.x.clone(),
            spec.ids.clone(),
            spec.time.clone(),
        )
    } else {
        let mut old_to_new = vec![0usize; n_obs];
        let mut new_y = Vec::with_capacity(n_obs);
        let mut new_ids = Vec::with_capacity(n_obs);
        let mut new_time = Vec::with_capacity(n_obs);
        let mut kept_rows = Vec::with_capacity(n_obs);
        for i in 0..n_obs {
            if kept_obs_mask[i] {
                old_to_new[i] = new_y.len();
                new_y.push(spec.y[i]);
                new_ids.push(spec.ids[i]);
                new_time.push(spec.time[i]);
                kept_rows.push(i);
            }
        }
        let n_k = new_y.len();
        let mut new_x = DenseMatrix::zeros(n_k, k_x);
        for (r_new, &r_old) in kept_rows.iter().enumerate() {
            new_x.row_mut(r_new).copy_from_slice(spec.x.row(r_old));
        }
        for g in &mut groups {
            for idx in &mut g.obs_indices {
                *idx = old_to_new[*idx];
            }
        }
        (n_k, new_y, new_x, new_ids, new_time)
    };

    Ok(PreparedPanel {
        n_obs: n_obs_kept,
        n_panels: groups.len(),
        k_x,
        s: spec.frontier.sign(),
        groups,
        y_all,
        x_all,
        ids_all,
        time_all,
        n_singletons_dropped,
        max_t,
    })
}

/// Chunk-level parallel reduction over panels `0..n_panels`.
/// Each worker thread allocates its gradient accumulator and scratch workspace ONCE per call,
/// eliminating per-panel heap allocations.
fn parallel_panel_chunk<F>(
    n_panels: usize,
    d: usize,
    cost_per_panel: usize,
    eval_chunk: F,
) -> Result<(f64, Vec<f64>), SfError>
where
    F: Fn(usize, usize) -> Result<(f64, Vec<f64>), SfError> + Sync,
{
    if n_panels.saturating_mul(cost_per_panel) < 20_000 || n_panels < 16 {
        return eval_chunk(0, n_panels);
    }

    let workers = thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(8)
        .min(n_panels / 8)
        .max(1);
    if workers <= 1 {
        return eval_chunk(0, n_panels);
    }

    let chunk = n_panels.div_ceil(workers);
    let eval_ref = &eval_chunk;
    let mut parts: Vec<Result<(f64, Vec<f64>), SfError>> = Vec::with_capacity(workers);
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let start = w * chunk;
            let end = ((w + 1) * chunk).min(n_panels);
            if start >= end {
                continue;
            }
            handles.push(scope.spawn(move || eval_ref(start, end)));
        }
        for h in handles {
            match h.join() {
                Ok(r) => parts.push(r),
                Err(_) => parts.push(Err(SfError::NumericalError(
                    "panel worker thread panicked".to_string(),
                ))),
            }
        }
    });

    let mut total_ll = 0.0;
    let mut total_g = vec![0.0; d];
    for r in parts {
        let (li, gi) = r?;
        total_ll += li;
        for j in 0..d {
            total_g[j] += gi[j];
        }
    }
    Ok((total_ll, total_g))
}

/// Evaluates panel log-likelihood and analytical gradient for Pitt-Lee (1981) or Battese-Coelli (1992).
/// `theta = [beta (k_x), tau_u, tau_v, (mu if trunc), (eta if bc92)]`.
/// Optionally records per-panel score rows into `panel_scores` (`n_panels x d`) for OPG/Robust/Cluster VCE.
fn eval_bc92_pitt_lee_ll_grad_scores(
    prep: &PreparedPanel,
    theta: &[f64],
    has_mu: bool,
    has_eta: bool,
    mut panel_scores: Option<&mut DenseMatrix>,
) -> Result<(f64, Vec<f64>), SfError> {
    let k_x = prep.k_x;
    let d = k_x + 2 + usize::from(has_mu) + usize::from(has_eta);
    if theta.len() != d {
        return Err(SfError::InvalidInput("theta dimension mismatch".into()));
    }
    let beta = &theta[..k_x];
    let tau_u = theta[k_x];
    let tau_v = theta[k_x + 1];
    if tau_u.abs() > 60.0 || tau_v.abs() > 60.0 {
        return Err(SfError::NumericalError(
            "variance scale out of bounds".into(),
        ));
    }
    let mu = if has_mu { theta[k_x + 2] } else { 0.0 };
    let eta = if has_eta {
        theta[k_x + 2 + usize::from(has_mu)]
    } else {
        0.0
    };
    if eta.abs() > 10.0 {
        return Err(SfError::NumericalError(
            "eta parameter out of bounds".into(),
        ));
    }

    let su2 = tau_u.exp();
    let sv2 = tau_v.exp();
    let inv_sv2 = 1.0 / sv2;
    let su = su2.sqrt();
    let sv = sv2.sqrt();
    let inv_su = 1.0 / su;
    let inv_su2 = 1.0 / su2;
    let b = mu * inv_su;
    let (log_phi_b, lam_b) = if has_mu {
        log_phi_and_mills(b)
    } else {
        (-LN_2, 0.0)
    };
    let ln_2pi = (2.0 * PI).ln();
    let s = prep.s;
    let mu2_over_su2 = (mu * mu) * inv_su2;
    let half_lam_b_b = if has_mu { 0.5 * lam_b * b } else { 0.0 };
    let eta_idx = k_x + 2 + usize::from(has_mu);

    let eval_one_panel = |i: usize,
                          e_buf: &mut [f64],
                          eta_buf: &mut [f64],
                          g_out: &mut [f64]|
     -> Result<f64, SfError> {
        let g = &prep.groups[i];
        let t_len = g.y.len();
        let mut s_ee = 0.0;
        let mut s_eta_e = 0.0;
        let mut s_eta2 = 0.0;
        let mut d_s_eta_e = 0.0;
        let mut d_s_eta2 = 0.0;

        for r in 0..t_len {
            let x_row = g.x.row(r);
            let mut xb = 0.0;
            for j in 0..k_x {
                xb += x_row[j] * beta[j];
            }
            let e = g.y[r] - xb;
            let dt = -(g.time[r] - g.t_max);
            let eta_it = if has_eta {
                (eta * dt).clamp(-30.0, 30.0).exp()
            } else {
                1.0
            };

            s_ee += e * e;
            s_eta_e += eta_it * e;
            s_eta2 += eta_it * eta_it;
            if has_eta {
                d_s_eta_e += dt * eta_it * e;
                d_s_eta2 += 2.0 * dt * eta_it * eta_it;
            }
            e_buf[r] = e;
            eta_buf[r] = eta_it;
        }

        let d_i = sv2 + su2 * s_eta2;
        let inv_di = 1.0 / d_i;
        let sqrt_d = d_i.sqrt();
        let inv_sqrt_d = 1.0 / sqrt_d;
        let a1 = (mu * sv) * inv_su * inv_sqrt_d;
        let a2 = (s * su * s_eta_e) / (sv * sqrt_d);
        let a = a1 - a2;
        let (lp_a, lam_a) = log_phi_and_mills(a);
        let kappa_a = a + lam_a;

        let li = -0.5 * (t_len as f64) * ln_2pi
            - 0.5 * ((t_len - 1) as f64) * tau_v
            - 0.5 * d_i.ln()
            - 0.5 * s_ee * inv_sv2
            - 0.5 * mu2_over_su2
            + 0.5 * a * a
            + lp_a
            - log_phi_b;

        if !li.is_finite() {
            return Err(SfError::NumericalError("non-finite panel ll".into()));
        }

        let kappa_c = kappa_a * (s * su) / (sv * sqrt_d);
        for r in 0..t_len {
            let d_e = -e_buf[r] * inv_sv2 - kappa_c * eta_buf[r];
            let x_row = g.x.row(r);
            for j in 0..k_x {
                g_out[j] -= d_e * x_row[j];
            }
        }

        let su2_seta2_over_di = (su2 * s_eta2) * inv_di;
        let sv2_over_di = sv2 * inv_di;
        let da_dtu = -0.5 * a1 * (1.0 + su2_seta2_over_di) - 0.5 * a2 * sv2_over_di;
        let da_dtv = 0.5 * a1 * su2_seta2_over_di + 0.5 * a2 * (1.0 + sv2_over_di);

        g_out[k_x] +=
            -0.5 * su2_seta2_over_di + 0.5 * mu2_over_su2 + kappa_a * da_dtu + half_lam_b_b;
        g_out[k_x + 1] += -0.5 * ((t_len - 1) as f64) - 0.5 * sv2_over_di
            + 0.5 * s_ee * inv_sv2
            + kappa_a * da_dtv;

        if has_mu {
            g_out[k_x + 2] += -mu * inv_su2 + kappa_a * (sv * inv_su * inv_sqrt_d) - lam_b * inv_su;
        }
        if has_eta {
            let d_di_deta = su2 * d_s_eta2;
            let da_deta = -(s * su / (sv * sqrt_d)) * d_s_eta_e - 0.5 * a * d_di_deta * inv_di;
            g_out[eta_idx] += -0.5 * d_di_deta * inv_di + kappa_a * da_deta;
        }
        Ok(li)
    };

    if let Some(ref mut scores_mat) = panel_scores {
        let mut total_ll = 0.0;
        let mut total_g = vec![0.0; d];
        let mut e_buf = vec![0.0; prep.max_t];
        let mut eta_buf = vec![0.0; prep.max_t];
        for i in 0..prep.n_panels {
            let s_row = scores_mat.row_mut(i);
            s_row.fill(0.0);
            let li = eval_one_panel(i, &mut e_buf, &mut eta_buf, s_row)?;
            total_ll += li;
            for j in 0..d {
                total_g[j] += s_row[j];
            }
        }
        return Ok((total_ll, total_g));
    }

    parallel_panel_chunk(prep.n_panels, d, 25, |start, end| {
        let mut ll = 0.0;
        let mut grad = vec![0.0; d];
        let mut e_buf = vec![0.0; prep.max_t];
        let mut eta_buf = vec![0.0; prep.max_t];
        for i in start..end {
            ll += eval_one_panel(i, &mut e_buf, &mut eta_buf, &mut grad)?;
        }
        Ok((ll, grad))
    })
}

fn eval_bc92_pitt_lee_ll_grad(
    prep: &PreparedPanel,
    theta: &[f64],
    has_mu: bool,
    has_eta: bool,
) -> Result<(f64, Vec<f64>), SfError> {
    eval_bc92_pitt_lee_ll_grad_scores(prep, theta, has_mu, has_eta, None)
}

fn fit_pitt_lee_or_bc92(spec: &PanelSpec) -> Result<PanelFit, SfError> {
    let has_mu = matches!(
        spec.model,
        PanelModel::PittLeeTruncNormal | PanelModel::BatteseCoelli92
    );
    let has_eta = matches!(
        spec.model,
        PanelModel::BatteseCoelli92 | PanelModel::BatteseCoelli92HalfNormal
    );

    let prep = prepare_panel(spec, false)?;
    let ols = ols_fit(&prep.x_all, &prep.y_all)?;
    let skewness = ols_skewness_diagnostics(&ols.residuals, prep.s);

    let d = prep.k_x + 2 + usize::from(has_mu) + usize::from(has_eta);
    let base_var = ols.sigma2.max(1e-4);
    let mut starts = Vec::new();
    for &(share, mu0, eta0) in &[
        (0.55_f64, 0.05, 0.02),
        (0.25, -0.1, -0.02),
        (0.80, 0.2, 0.05),
    ] {
        let mut s = vec![0.0; d];
        s[..prep.k_x].copy_from_slice(&ols.beta);
        s[prep.k_x] = (share * base_var).max(1e-5).ln();
        s[prep.k_x + 1] = ((1.0 - share) * base_var).max(1e-5).ln();
        if has_mu {
            s[prep.k_x + 2] = mu0;
        }
        if has_eta {
            s[prep.k_x + 2 + usize::from(has_mu)] = eta0;
        }
        starts.push(s);
    }

    let mut opts_bounded = spec.optim.clone();
    if opts_bounded.bounds.is_none() {
        let mut b = vec![(-1e6, 1e6); d];
        b[prep.k_x] = (-28.0, 24.0);
        b[prep.k_x + 1] = (-28.0, 24.0);
        if has_eta {
            b[prep.k_x + 2 + usize::from(has_mu)] = (-10.0, 10.0);
        }
        opts_bounded.bounds = Some(b);
    }

    let opt = multi_start_maximize(&starts, &opts_bounded, |th| {
        let (ll, g) = eval_bc92_pitt_lee_ll_grad(&prep, th, has_mu, has_eta)?;
        Ok((-ll, g.into_iter().map(|v| -v).collect()))
    })?;

    let theta = opt.params;
    let (oim_cov, oim_se, oim_repaired) = hessian_covariance(&theta, |th| {
        let (_, g) = eval_bc92_pitt_lee_ll_grad(&prep, th, has_mu, has_eta)?;
        Ok(g.into_iter().map(|v| -v).collect())
    })?;
    let (vcov, se_all, vce_repaired) = if spec.vce == VceType::Oim {
        (oim_cov, oim_se, false)
    } else {
        let mut scores = DenseMatrix::zeros(prep.n_panels, d);
        let _ =
            eval_bc92_pitt_lee_ll_grad_scores(&prep, &theta, has_mu, has_eta, Some(&mut scores))?;
        apply_vce(&oim_cov, &scores, spec.vce, None)?
    };
    let hessian_repaired = oim_repaired || vce_repaired;

    let beta = theta[..prep.k_x].to_vec();
    let beta_se = se_all[..prep.k_x].to_vec();
    let su2 = theta[prep.k_x].exp();
    let sv2 = theta[prep.k_x + 1].exp();
    let sigma_u = su2.sqrt();
    let sigma_v = sv2.sqrt();
    let mu_val = if has_mu {
        Some(theta[prep.k_x + 2])
    } else {
        None
    };
    let eta_val = if has_eta {
        Some(theta[prep.k_x + 2 + usize::from(has_mu)])
    } else {
        None
    };

    let mu = mu_val.unwrap_or(0.0);
    let eta = eta_val.unwrap_or(0.0);

    let mut efficiency = vec![
        EfficiencyScore {
            jlms_u: 0.0,
            jlms_eff: 1.0,
            bc88_eff: 1.0,
            hs_u_lower: 0.0,
            hs_u_upper: 0.0,
            hs_eff_lower: 1.0,
            hs_eff_upper: 1.0,
        };
        prep.n_obs
    ];
    let mut persistent_efficiency = Vec::with_capacity(prep.n_panels);
    let mut firm_effects = Vec::with_capacity(prep.n_panels);

    for g in &prep.groups {
        let mut s_eta_e = 0.0;
        let mut s_eta2 = 0.0;
        let mut eta_vec = Vec::with_capacity(g.y.len());
        for r in 0..g.y.len() {
            let mut xb = 0.0;
            for (j, &bj) in beta.iter().enumerate() {
                xb += g.x.get(r, j) * bj;
            }
            let e = g.y[r] - xb;
            let eta_it = if has_eta {
                (-eta * (g.time[r] - g.t_max)).exp()
            } else {
                1.0
            };
            s_eta_e += eta_it * e;
            s_eta2 += eta_it * eta_it;
            eta_vec.push(eta_it);
        }
        let d_i = sv2 + su2 * s_eta2;
        let mu_star = (sv2 * mu - prep.s * su2 * s_eta_e) / d_i;
        let sig_star = (sigma_u * sigma_v) / d_i.sqrt();

        let firm_score = score_from_cond_trunc_norm(mu_star, sig_star, spec.alpha)?;
        firm_effects.push(-prep.s * firm_score.jlms_u);
        persistent_efficiency.push(firm_score);

        for (r, &obs_idx) in g.obs_indices.iter().enumerate() {
            let sc = score_from_cond_trunc_norm(
                eta_vec[r] * mu_star,
                eta_vec[r] * sig_star,
                spec.alpha,
            )?;
            efficiency[obs_idx] = sc;
        }
    }

    let overall_efficiency: Vec<f64> = efficiency.iter().map(|e| e.bc88_eff).collect();
    let efficiency_summary = summarize_scores(&efficiency);
    let lr_stat_vs_ols = (2.0 * (opt.log_lik - ols.log_lik)).max(0.0);
    let k_p = theta.len() as f64;
    let (wald_chi2, wald_df) = wald_joint_slopes(&prep.x_all, &beta, &vcov)?;
    let wald_p_value = chi2_sf(wald_chi2, wald_df);

    Ok(PanelFit {
        model: spec.model,
        frontier: spec.frontier,
        n_obs: prep.n_obs,
        n_panels: prep.n_panels,
        beta,
        beta_se,
        sigma_u,
        sigma_v,
        lambda: sigma_u / sigma_v.max(1e-15),
        sigma_alpha: None,
        sigma_eta: None,
        mu: mu_val,
        eta: eta_val,
        firm_effects,
        kk_eta_endog: Vec::new(),
        kk_eta_endog_se: Vec::new(),
        kk_endogeneity_wald: None,
        kk_endogeneity_p: None,
        log_lik: opt.log_lik,
        ols_log_lik: ols.log_lik,
        lr_stat_vs_ols,
        lr_p_value: mixed_chi2_p_value(lr_stat_vs_ols),
        aic: -2.0 * opt.log_lik + 2.0 * k_p,
        bic: -2.0 * opt.log_lik + k_p * (prep.n_obs as f64).ln(),
        skewness,
        theta,
        vcov,
        efficiency,
        persistent_efficiency,
        overall_efficiency,
        efficiency_summary,
        converged: opt.converged,
        grad_inf_norm: opt.grad_inf_norm,
        iterations: opt.iterations,
        hessian_repaired,
        vce: spec.vce,
        wald_chi2,
        wald_df,
        wald_p_value,
        n_singletons_dropped: prep.n_singletons_dropped,
    })
}

/// Evaluates Chen-Schmidt-Wang (2014) exact within-transformed CSN log-likelihood & gradient.
fn eval_csw2014_ll_grad_scores(
    prep: &PreparedPanel,
    theta: &[f64],
    gh_nodes: &[f64],
    gh_weights: &[f64],
    mut panel_scores: Option<&mut DenseMatrix>,
) -> Result<(f64, Vec<f64>), SfError> {
    let k_x = prep.k_x;
    let d = k_x + 2;
    if theta.len() != d {
        return Err(SfError::InvalidInput("theta length mismatch".into()));
    }
    let beta = &theta[..k_x];
    let tau_u = theta[k_x];
    let tau_v = theta[k_x + 1];
    if tau_u.abs() > 60.0 || tau_v.abs() > 60.0 {
        return Err(SfError::NumericalError(
            "variance scale out of bounds".into(),
        ));
    }
    let su2 = tau_u.exp();
    let sv2 = tau_v.exp();
    let s2 = su2 + sv2;
    let inv_s2 = 1.0 / s2;
    let inv_s2_sq = inv_s2 * inv_s2;
    let ln_s2 = s2.ln();
    let sig = s2.sqrt();
    let su = su2.sqrt();
    let sv = sv2.sqrt();
    let lam = su / sv;
    let s_lam_over_sig = prep.s * lam / sig;
    let ln_2 = LN_2;
    let ln_2pi = (2.0 * PI).ln();
    let ln_pi = PI.ln();
    let q_len = gh_nodes.len();
    let c_a_tu = 0.5 * sv2 * inv_s2;
    let c_a_tv = -0.5 * (su2 + 2.0 * sv2) * inv_s2;
    let log_gh_w: Vec<f64> = gh_weights
        .iter()
        .zip(gh_nodes.iter())
        .map(|(&w, &x)| w.ln() + x * x)
        .collect();

    let eval_one_panel = |i: usize,
                          e_tilde: &mut [f64],
                          a_base: &mut [f64],
                          log_terms: &mut [f64],
                          z_vals: &mut [f64],
                          weights_q: &mut [f64],
                          g_out: &mut [f64]|
     -> Result<f64, SfError> {
        let g = &prep.groups[i];
        let t_len = g.y_within.len();
        let inv_sqrt_t = 1.0 / (t_len as f64).sqrt();
        let b = lam * inv_sqrt_t;

        let mut sum_e2 = 0.0;
        for r in 0..t_len {
            let x_row = g.x_within.row(r);
            let mut xb = 0.0;
            for j in 0..k_x {
                xb += x_row[j] * beta[j];
            }
            let et = g.y_within[r] - xb;
            sum_e2 += et * et;
            a_base[r] = -s_lam_over_sig * et;
            e_tilde[r] = et;
        }

        // Find unique global mode z* of strictly concave g(z) = -0.5 z^2 + sum_t ln Phi(a_t + b z)
        let mut z_star = 0.0;
        for _ in 0..10 {
            let mut gp = -z_star;
            let mut gpp = -1.0;
            for &at in &a_base[..t_len] {
                let (m, dm, _) = inv_mills_with_derivs(at + b * z_star);
                gp += b * m;
                gpp += b * b * dm;
            }
            let step = gp / (-gpp);
            z_star += step;
            if step.abs() < 1e-11 {
                break;
            }
        }
        let mut h_star = 1.0;
        for &at in &a_base[..t_len] {
            let (_, dm, _) = inv_mills_with_derivs(at + b * z_star);
            h_star -= b * b * dm;
        }
        let sig_agq = 1.0 / h_star.sqrt();
        let scale_q = SQRT_2 * sig_agq;

        let mut max_lt = f64::NEG_INFINITY;
        for q in 0..q_len {
            let zq = z_star + scale_q * gh_nodes[q];
            let mut gz = -0.5 * zq * zq;
            for &at in &a_base[..t_len] {
                gz += log_norm_cdf(at + b * zq);
            }
            let lt = log_gh_w[q] + gz;
            if lt > max_lt {
                max_lt = lt;
            }
            log_terms[q] = lt;
            z_vals[q] = zq;
        }

        let mut sum_exp = 0.0;
        for q in 0..q_len {
            let w = (log_terms[q] - max_lt).exp();
            sum_exp += w;
            weights_q[q] = w;
        }
        let inv_sum = 1.0 / sum_exp;
        for w in &mut weights_q[..q_len] {
            *w *= inv_sum;
        }

        let log_int = -0.5 * ln_pi - 0.5 * h_star.ln() + max_lt + sum_exp.ln();
        let tf = t_len as f64;
        let li = tf * ln_2
            - 0.5 * (tf - 1.0) * ln_2pi
            - 0.5 * (tf - 1.0) * ln_s2
            - 0.5 * sum_e2 * inv_s2
            + log_int;

        if !li.is_finite() {
            return Err(SfError::NumericalError("non-finite CSW2014 ll".into()));
        }

        for (r, &et) in e_tilde[..t_len].iter().enumerate() {
            let coef = et * inv_s2;
            let x_row = g.x_within.row(r);
            for j in 0..k_x {
                g_out[j] += coef * x_row[j];
            }
        }

        let mut d_tu = -0.5 * (tf - 1.0) * (su2 * inv_s2) + 0.5 * sum_e2 * su2 * inv_s2_sq;
        let mut d_tv = -0.5 * (tf - 1.0) * (sv2 * inv_s2) + 0.5 * sum_e2 * sv2 * inv_s2_sq;

        let db_dtu = 0.5 * b;
        let db_dtv = -0.5 * b;

        for q in 0..q_len {
            let wq = weights_q[q];
            if wq <= 1e-18 {
                continue;
            }
            let zq = z_vals[q];
            for (r, &at) in a_base[..t_len].iter().enumerate() {
                let mills = inv_mills(at + b * zq);
                let wm = wq * mills;
                let coef_beta = wm * s_lam_over_sig;
                let x_row = g.x_within.row(r);
                for j in 0..k_x {
                    g_out[j] += coef_beta * x_row[j];
                }
                d_tu += wm * (at * c_a_tu + db_dtu * zq);
                d_tv += wm * (at * c_a_tv + db_dtv * zq);
            }
        }

        g_out[k_x] += d_tu;
        g_out[k_x + 1] += d_tv;
        Ok(li)
    };

    if let Some(ref mut scores_mat) = panel_scores {
        let mut total_ll = 0.0;
        let mut total_g = vec![0.0; d];
        let mut e_tilde = vec![0.0; prep.max_t];
        let mut a_base = vec![0.0; prep.max_t];
        let mut log_terms = vec![0.0; q_len];
        let mut z_vals = vec![0.0; q_len];
        let mut weights_q = vec![0.0; q_len];
        for i in 0..prep.n_panels {
            let s_row = scores_mat.row_mut(i);
            s_row.fill(0.0);
            let li = eval_one_panel(
                i,
                &mut e_tilde,
                &mut a_base,
                &mut log_terms,
                &mut z_vals,
                &mut weights_q,
                s_row,
            )?;
            total_ll += li;
            for j in 0..d {
                total_g[j] += s_row[j];
            }
        }
        return Ok((total_ll, total_g));
    }

    parallel_panel_chunk(prep.n_panels, d, q_len * 8, |start, end| {
        let mut ll = 0.0;
        let mut grad = vec![0.0; d];
        let mut e_tilde = vec![0.0; prep.max_t];
        let mut a_base = vec![0.0; prep.max_t];
        let mut log_terms = vec![0.0; q_len];
        let mut z_vals = vec![0.0; q_len];
        let mut weights_q = vec![0.0; q_len];
        for i in start..end {
            ll += eval_one_panel(
                i,
                &mut e_tilde,
                &mut a_base,
                &mut log_terms,
                &mut z_vals,
                &mut weights_q,
                &mut grad,
            )?;
        }
        Ok((ll, grad))
    })
}

fn eval_csw2014_ll_grad(
    prep: &PreparedPanel,
    theta: &[f64],
    gh_nodes: &[f64],
    gh_weights: &[f64],
) -> Result<(f64, Vec<f64>), SfError> {
    eval_csw2014_ll_grad_scores(prep, theta, gh_nodes, gh_weights, None)
}

fn fit_tfe_csw2014(spec: &PanelSpec) -> Result<PanelFit, SfError> {
    let prep = prepare_panel(spec, true)?;
    let (gh_nodes, gh_weights) = gauss_hermite(25)?;

    // Build stacked within-transformed OLS for warm start & baseline LL
    let mut y_w_all = Vec::with_capacity(prep.n_obs);
    let mut x_w_all = DenseMatrix::zeros(prep.n_obs, prep.k_x);
    let mut row_ptr = 0usize;
    for g in &prep.groups {
        for r in 0..g.y_within.len() {
            y_w_all.push(g.y_within[r]);
            for c in 0..prep.k_x {
                x_w_all.set(row_ptr, c, g.x_within.get(r, c));
            }
            row_ptr += 1;
        }
    }
    let ols_within = ols_fit(&x_w_all, &y_w_all)?;
    let skewness = ols_skewness_diagnostics(&ols_within.residuals, prep.s);

    // Adjust within-OLS variance for degrees of freedom (N_obs - N_panels - K)
    let df_within = prep.n_obs.saturating_sub(prep.n_panels + prep.k_x).max(1) as f64;
    let base_var = (ols_within.rss / df_within).max(1e-4);

    let d = prep.k_x + 2;
    let mut starts = Vec::new();
    for &share in &[0.55_f64, 0.25, 0.80] {
        let mut s = vec![0.0; d];
        s[..prep.k_x].copy_from_slice(&ols_within.beta);
        s[prep.k_x] = (share * base_var).max(1e-5).ln();
        s[prep.k_x + 1] = ((1.0 - share) * base_var).max(1e-5).ln();
        starts.push(s);
    }

    let mut opts_bounded = spec.optim.clone();
    if opts_bounded.bounds.is_none() {
        let mut b = vec![(-1e6, 1e6); d];
        b[prep.k_x] = (-28.0, 24.0);
        b[prep.k_x + 1] = (-28.0, 24.0);
        opts_bounded.bounds = Some(b);
    }

    let opt = multi_start_maximize(&starts, &opts_bounded, |th| {
        let (ll, g) = eval_csw2014_ll_grad(&prep, th, &gh_nodes, &gh_weights)?;
        Ok((-ll, g.into_iter().map(|v| -v).collect()))
    })?;

    let theta = opt.params;
    let (oim_cov, oim_se, oim_repaired) = hessian_covariance(&theta, |th| {
        let (_, g) = eval_csw2014_ll_grad(&prep, th, &gh_nodes, &gh_weights)?;
        Ok(g.into_iter().map(|v| -v).collect())
    })?;
    let (vcov, se_all, vce_repaired) = if spec.vce == VceType::Oim {
        (oim_cov, oim_se, false)
    } else {
        let mut scores = DenseMatrix::zeros(prep.n_panels, d);
        let _ =
            eval_csw2014_ll_grad_scores(&prep, &theta, &gh_nodes, &gh_weights, Some(&mut scores))?;
        apply_vce(&oim_cov, &scores, spec.vce, None)?
    };
    let hessian_repaired = oim_repaired || vce_repaired;

    let beta = theta[..prep.k_x].to_vec();
    let beta_se = se_all[..prep.k_x].to_vec();
    let su2 = theta[prep.k_x].exp();
    let sv2 = theta[prep.k_x + 1].exp();
    let sigma_u = su2.sqrt();
    let sigma_v = sv2.sqrt();
    let s2 = su2 + sv2;
    let sig = s2.sqrt();
    let lam = sigma_u / sigma_v;
    let sig_star = (sigma_u * sigma_v) / sig;

    let mut efficiency = vec![
        EfficiencyScore {
            jlms_u: 0.0,
            jlms_eff: 1.0,
            bc88_eff: 1.0,
            hs_u_lower: 0.0,
            hs_u_upper: 0.0,
            hs_eff_lower: 1.0,
            hs_eff_upper: 1.0,
        };
        prep.n_obs
    ];
    let mut firm_effects = Vec::with_capacity(prep.n_panels);
    let q_len = gh_nodes.len();

    for g in &prep.groups {
        let t_len = g.y_within.len();
        let inv_sqrt_t = 1.0 / (t_len as f64).sqrt();
        let b = lam * inv_sqrt_t;

        let mut y_mean = 0.0;
        let mut xb_mean = 0.0;
        let mut a_base = Vec::with_capacity(t_len);
        for r in 0..t_len {
            let mut xb_raw = 0.0;
            let mut xb_w = 0.0;
            for (j, &bj) in beta.iter().enumerate() {
                xb_raw += g.x.get(r, j) * bj;
                xb_w += g.x_within.get(r, j) * bj;
            }
            y_mean += g.y[r];
            xb_mean += xb_raw;
            let et = g.y_within[r] - xb_w;
            a_base.push(-prep.s * lam * et / sig);
        }
        y_mean /= t_len as f64;
        xb_mean /= t_len as f64;

        let mut z_star = 0.0;
        for _ in 0..10 {
            let mut gp = -z_star;
            let mut gpp = -1.0;
            for &at in &a_base {
                let (m, dm, _) = inv_mills_with_derivs(at + b * z_star);
                gp += b * m;
                gpp += b * b * dm;
            }
            let step = gp / (-gpp);
            z_star += step;
            if step.abs() < 1e-11 {
                break;
            }
        }
        let mut h_star = 1.0;
        for &at in &a_base {
            let (_, dm, _) = inv_mills_with_derivs(at + b * z_star);
            h_star -= b * b * dm;
        }
        let sig_agq = 1.0 / h_star.sqrt();

        let mut log_terms = Vec::with_capacity(q_len);
        let mut z_vals = Vec::with_capacity(q_len);
        let mut max_lt = f64::NEG_INFINITY;
        for q in 0..q_len {
            let xq = gh_nodes[q];
            let zq = z_star + SQRT_2 * sig_agq * xq;
            let mut gz = -0.5 * zq * zq;
            for &at in &a_base {
                gz += log_norm_cdf(at + b * zq);
            }
            let lt = gh_weights[q].ln() + xq * xq + gz;
            if lt > max_lt {
                max_lt = lt;
            }
            log_terms.push(lt);
            z_vals.push(zq);
        }
        let mut sum_exp = 0.0;
        let mut w_q = Vec::with_capacity(q_len);
        for &lt in &log_terms {
            let w = (lt - max_lt).exp();
            sum_exp += w;
            w_q.push(w);
        }
        for w in &mut w_q {
            *w /= sum_exp;
        }

        // Mean-observation estimator for alpha_i (CSW 2014 Section 2.3):
        // alpha_i = ybar_i - xbar_i' beta + s * E[u_i | e_tilde_i]
        let mut sum_u_firm = 0.0;
        for (r, &obs_idx) in g.obs_indices.iter().enumerate() {
            let at = a_base[r];
            let mut jlms_u = 0.0;
            let mut bc88_eff = 0.0;
            let mut mu_stars_q = Vec::with_capacity(q_len);
            for (q, &wq) in w_q.iter().enumerate() {
                let r_q = at + b * z_vals[q];
                let mu_star_q = r_q * sig_star;
                mu_stars_q.push(mu_star_q);
                if wq <= 1e-18 {
                    continue;
                }
                let (ju, bc) = jlms_and_bc88_only(mu_star_q, sig_star);
                jlms_u += wq * ju;
                bc88_eff += wq * bc;
            }
            sum_u_firm += jlms_u;

            // Invert mixture CDF for exact Horrace-Schmidt (1996) CIs
            let mix_cdf = |u: f64| -> f64 {
                if u <= 0.0 {
                    return 0.0;
                }
                let mut p = 0.0;
                for (q, &wq) in w_q.iter().enumerate() {
                    if wq <= 1e-18 {
                        continue;
                    }
                    let ms = mu_stars_q[q];
                    let r0 = ms / sig_star;
                    let r1 = (u - ms) / sig_star;
                    let num = (norm_cdf(r1) - norm_cdf(-r0)).max(0.0);
                    let den = norm_cdf(r0).max(1e-300);
                    p += wq * (num / den).min(1.0);
                }
                p
            };
            let invert_mix = |target: f64| -> f64 {
                let mut lo = 0.0;
                let mut hi = (jlms_u + 8.0 * sig_star).max(1.0);
                while mix_cdf(hi) < target && hi < 100.0 {
                    hi *= 2.0;
                }
                for _ in 0..48 {
                    let mid = 0.5 * (lo + hi);
                    if mix_cdf(mid) < target {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                0.5 * (lo + hi)
            };
            let hs_u_lower = invert_mix(0.5 * spec.alpha);
            let hs_u_upper = invert_mix(1.0 - 0.5 * spec.alpha).max(hs_u_lower);

            efficiency[obs_idx] = EfficiencyScore {
                jlms_u,
                jlms_eff: (-jlms_u).exp(),
                bc88_eff: bc88_eff.clamp(0.0, 1.0),
                hs_u_lower,
                hs_u_upper,
                hs_eff_lower: (-hs_u_upper).exp().clamp(0.0, 1.0),
                hs_eff_upper: (-hs_u_lower).exp().clamp(0.0, 1.0),
            };
        }
        let ubar_i = sum_u_firm / (t_len as f64);
        firm_effects.push(y_mean - xb_mean + prep.s * ubar_i);
    }

    // Marginal within-OLS log-likelihood on (T_i - 1) contrasts
    let df_w = (prep.n_obs - prep.n_panels) as f64;
    let s2_w_mle = (ols_within.rss / df_w).max(1e-16);
    let ols_within_ll = -0.5 * df_w * ((2.0 * PI * s2_w_mle).ln() + 1.0);
    let lr_stat_vs_ols = (2.0 * (opt.log_lik - ols_within_ll)).max(0.0);
    let k_p = theta.len() as f64;

    let overall_efficiency: Vec<f64> = efficiency.iter().map(|e| e.bc88_eff).collect();
    let efficiency_summary = summarize_scores(&efficiency);
    let (wald_chi2, wald_df) = wald_joint_slopes(&prep.x_all, &beta, &vcov)?;
    let wald_p_value = chi2_sf(wald_chi2, wald_df);

    Ok(PanelFit {
        model: spec.model,
        frontier: spec.frontier,
        n_obs: prep.n_obs,
        n_panels: prep.n_panels,
        beta,
        beta_se,
        sigma_u,
        sigma_v,
        lambda: sigma_u / sigma_v.max(1e-15),
        sigma_alpha: None,
        sigma_eta: None,
        mu: None,
        eta: None,
        firm_effects,
        kk_eta_endog: Vec::new(),
        kk_eta_endog_se: Vec::new(),
        kk_endogeneity_wald: None,
        kk_endogeneity_p: None,
        log_lik: opt.log_lik,
        ols_log_lik: ols_within_ll,
        lr_stat_vs_ols,
        lr_p_value: mixed_chi2_p_value(lr_stat_vs_ols),
        aic: -2.0 * opt.log_lik + 2.0 * k_p,
        bic: -2.0 * opt.log_lik + k_p * (prep.n_obs as f64).ln(),
        skewness,
        theta,
        vcov,
        efficiency,
        persistent_efficiency: Vec::new(),
        overall_efficiency,
        efficiency_summary,
        converged: opt.converged,
        grad_inf_norm: opt.grad_inf_norm,
        iterations: opt.iterations,
        hessian_repaired,
        vce: spec.vce,
        wald_chi2,
        wald_df,
        wald_p_value,
        n_singletons_dropped: prep.n_singletons_dropped,
    })
}

/// Evaluates concentrated dummy Greene (2005) TFE log-likelihood & Envelope-Theorem gradient.
fn eval_tfe_dummy_ll_grad_scores(
    prep: &PreparedPanel,
    theta: &[f64],
    mut panel_scores: Option<&mut DenseMatrix>,
) -> Result<(f64, Vec<f64>, Vec<f64>), SfError> {
    let k_x = prep.k_x;
    let d = k_x + 2;
    let beta = &theta[..k_x];
    let tau_u = theta[k_x];
    let tau_v = theta[k_x + 1];
    if tau_u.abs() > 60.0 || tau_v.abs() > 60.0 {
        return Err(SfError::NumericalError(
            "variance scale out of bounds".into(),
        ));
    }
    let su2 = tau_u.exp();
    let sv2 = tau_v.exp();
    let s2 = su2 + sv2;
    let inv_s2 = 1.0 / s2;
    let inv_s2_sq = inv_s2 * inv_s2;
    let ln_s2 = s2.ln();
    let sig = s2.sqrt();
    let su = su2.sqrt();
    let sv = sv2.sqrt();
    let lam = su / sv;
    let c_a = -prep.s * lam / sig;
    let c_de = prep.s * lam / sig;
    let c_const = -0.5 * (0.5 * PI).ln() - 0.5 * ln_s2;
    let c_tu_0 = -0.5 * su2 * inv_s2;
    let c_tu_m = 0.5 * sv2 * inv_s2;
    let c_tu_e2 = 0.5 * su2 * inv_s2_sq;
    let c_tv_0 = -0.5 * sv2 * inv_s2;
    let c_tv_m = -0.5 * (su2 + 2.0 * sv2) * inv_s2;
    let c_tv_e2 = 0.5 * sv2 * inv_s2_sq;
    let s = prep.s;

    let mut alphas = vec![0.0; prep.n_panels];
    let mut total_ll = 0.0;
    let mut total_g = vec![0.0; d];
    let mut r_raw = vec![0.0; prep.max_t];

    for (i, g) in prep.groups.iter().enumerate() {
        let t_len = g.y.len();
        let mut r_sum = 0.0;
        for r in 0..t_len {
            let x_row = g.x.row(r);
            let mut xb = 0.0;
            for j in 0..k_x {
                xb += x_row[j] * beta[j];
            }
            let diff = g.y[r] - xb;
            r_sum += diff;
            r_raw[r] = diff;
        }
        let mut alpha_i = r_sum / (t_len as f64) + s * (2.0 / PI).sqrt() * su;
        for _ in 0..20 {
            let mut gp = 0.0;
            let mut gpp = 0.0;
            for &ri in &r_raw[..t_len] {
                let e = ri - alpha_i;
                let a = c_a * e;
                let (m, dm, _) = inv_mills_with_derivs(a);
                gp += e * inv_s2 + m * c_de;
                gpp += -inv_s2 + dm * c_de * c_de;
            }
            let step = gp / (-gpp).max(1e-12);
            alpha_i += step;
            if step.abs() < 1e-11 {
                break;
            }
        }
        alphas[i] = alpha_i;

        let mut g_i = [0.0_f64; 0];
        let _ = &mut g_i;
        let mut p_grad = if panel_scores.is_some() {
            vec![0.0; d]
        } else {
            Vec::new()
        };
        let target_g: &mut [f64] = if panel_scores.is_some() {
            &mut p_grad
        } else {
            &mut total_g
        };

        for (r, &ri) in r_raw[..t_len].iter().enumerate() {
            let e = ri - alpha_i;
            let a = c_a * e;
            let (lp_a, m_a) = log_phi_and_mills(a);
            let e2 = e * e;
            total_ll += c_const + lp_a - 0.5 * e2 * inv_s2;

            let d_e = -m_a * c_de - e * inv_s2;
            let x_row = g.x.row(r);
            for j in 0..k_x {
                target_g[j] -= d_e * x_row[j];
            }
            let ma_a = m_a * a;
            target_g[k_x] += c_tu_0 + ma_a * c_tu_m + e2 * c_tu_e2;
            target_g[k_x + 1] += c_tv_0 + ma_a * c_tv_m + e2 * c_tv_e2;
        }
        if let Some(ref mut sm) = panel_scores {
            sm.row_mut(i).copy_from_slice(&p_grad);
            for j in 0..d {
                total_g[j] += p_grad[j];
            }
        }
    }

    Ok((total_ll, total_g, alphas))
}

fn eval_tfe_dummy_ll_grad(
    prep: &PreparedPanel,
    theta: &[f64],
) -> Result<(f64, Vec<f64>, Vec<f64>), SfError> {
    eval_tfe_dummy_ll_grad_scores(prep, theta, None)
}

fn fit_tfe_dummy(spec: &PanelSpec) -> Result<PanelFit, SfError> {
    let prep = prepare_panel(spec, true)?;
    let mut y_w_all = Vec::with_capacity(prep.n_obs);
    let mut x_w_all = DenseMatrix::zeros(prep.n_obs, prep.k_x);
    let mut row_ptr = 0usize;
    for g in &prep.groups {
        for r in 0..g.y_within.len() {
            y_w_all.push(g.y_within[r]);
            for c in 0..prep.k_x {
                x_w_all.set(row_ptr, c, g.x_within.get(r, c));
            }
            row_ptr += 1;
        }
    }
    let ols_within = ols_fit(&x_w_all, &y_w_all)?;
    let skewness = ols_skewness_diagnostics(&ols_within.residuals, prep.s);
    let base_var = (ols_within.rss / prep.n_obs as f64).max(1e-4);

    let d = prep.k_x + 2;
    let mut starts = Vec::new();
    for &share in &[0.55_f64, 0.25, 0.80] {
        let mut s = vec![0.0; d];
        s[..prep.k_x].copy_from_slice(&ols_within.beta);
        s[prep.k_x] = (share * base_var).max(1e-5).ln();
        s[prep.k_x + 1] = ((1.0 - share) * base_var).max(1e-5).ln();
        starts.push(s);
    }

    let mut opts_bounded = spec.optim.clone();
    if opts_bounded.bounds.is_none() {
        let mut b = vec![(-1e6, 1e6); d];
        b[prep.k_x] = (-28.0, 24.0);
        b[prep.k_x + 1] = (-28.0, 24.0);
        opts_bounded.bounds = Some(b);
    }

    let opt = multi_start_maximize(&starts, &opts_bounded, |th| {
        let (ll, g, _) = eval_tfe_dummy_ll_grad(&prep, th)?;
        Ok((-ll, g.into_iter().map(|v| -v).collect()))
    })?;

    let theta = opt.params;
    let (_, _, firm_effects) = eval_tfe_dummy_ll_grad(&prep, &theta)?;
    let (oim_cov, oim_se, oim_repaired) = hessian_covariance(&theta, |th| {
        let (_, g, _) = eval_tfe_dummy_ll_grad(&prep, th)?;
        Ok(g.into_iter().map(|v| -v).collect())
    })?;
    let (vcov, se_all, vce_repaired) = if spec.vce == VceType::Oim {
        (oim_cov, oim_se, false)
    } else {
        let mut scores = DenseMatrix::zeros(prep.n_panels, d);
        let _ = eval_tfe_dummy_ll_grad_scores(&prep, &theta, Some(&mut scores))?;
        apply_vce(&oim_cov, &scores, spec.vce, None)?
    };
    let hessian_repaired = oim_repaired || vce_repaired;

    let beta = theta[..prep.k_x].to_vec();
    let beta_se = se_all[..prep.k_x].to_vec();
    let su2 = theta[prep.k_x].exp();
    let sv2 = theta[prep.k_x + 1].exp();
    let sigma_u = su2.sqrt();
    let sigma_v = sv2.sqrt();
    let s2 = su2 + sv2;
    let sig_star = (sigma_u * sigma_v) / s2.sqrt();

    let mut efficiency = vec![
        EfficiencyScore {
            jlms_u: 0.0,
            jlms_eff: 1.0,
            bc88_eff: 1.0,
            hs_u_lower: 0.0,
            hs_u_upper: 0.0,
            hs_eff_lower: 1.0,
            hs_eff_upper: 1.0,
        };
        prep.n_obs
    ];

    for (i, g) in prep.groups.iter().enumerate() {
        let alpha_i = firm_effects[i];
        for (r, &obs_idx) in g.obs_indices.iter().enumerate() {
            let mut xb = 0.0;
            for (j, &bj) in beta.iter().enumerate() {
                xb += g.x.get(r, j) * bj;
            }
            let e = g.y[r] - alpha_i - xb;
            let mu_star = -prep.s * e * su2 / s2;
            efficiency[obs_idx] = score_from_cond_trunc_norm(mu_star, sig_star, spec.alpha)?;
        }
    }

    let overall_efficiency: Vec<f64> = efficiency.iter().map(|e| e.bc88_eff).collect();
    let efficiency_summary = summarize_scores(&efficiency);
    let ols_fe_ll = -0.5 * (prep.n_obs as f64) * ((2.0 * PI * base_var).ln() + 1.0);
    let lr_stat_vs_ols = (2.0 * (opt.log_lik - ols_fe_ll)).max(0.0);
    let k_p = (theta.len() + prep.n_panels) as f64;
    let (wald_chi2, wald_df) = wald_joint_slopes(&prep.x_all, &beta, &vcov)?;
    let wald_p_value = chi2_sf(wald_chi2, wald_df);

    Ok(PanelFit {
        model: spec.model,
        frontier: spec.frontier,
        n_obs: prep.n_obs,
        n_panels: prep.n_panels,
        beta,
        beta_se,
        sigma_u,
        sigma_v,
        lambda: sigma_u / sigma_v.max(1e-15),
        sigma_alpha: None,
        sigma_eta: None,
        mu: None,
        eta: None,
        firm_effects,
        kk_eta_endog: Vec::new(),
        kk_eta_endog_se: Vec::new(),
        kk_endogeneity_wald: None,
        kk_endogeneity_p: None,
        log_lik: opt.log_lik,
        ols_log_lik: ols_fe_ll,
        lr_stat_vs_ols,
        lr_p_value: mixed_chi2_p_value(lr_stat_vs_ols),
        aic: -2.0 * opt.log_lik + 2.0 * k_p,
        bic: -2.0 * opt.log_lik + k_p * (prep.n_obs as f64).ln(),
        skewness,
        theta,
        vcov,
        efficiency,
        persistent_efficiency: Vec::new(),
        overall_efficiency,
        efficiency_summary,
        converged: opt.converged,
        grad_inf_norm: opt.grad_inf_norm,
        iterations: opt.iterations,
        hessian_repaired,
        vce: spec.vce,
        wald_chi2,
        wald_df,
        wald_p_value,
        n_singletons_dropped: prep.n_singletons_dropped,
    })
}

/// Evaluates Greene (2005) True Random Effects Halton QMC simulated log-likelihood & gradient
/// with zero inner-loop heap allocations, flat L1-resident draw buffers, and fused `log_phi_and_mills`.
/// `theta = [beta (k_x), tau_u, tau_v, tau_alpha]`.
fn eval_tre_halton_ll_grad_scores(
    prep: &PreparedPanel,
    theta: &[f64],
    draws: &[f64],
    n_draws: usize,
    mut panel_scores: Option<&mut DenseMatrix>,
) -> Result<(f64, Vec<f64>), SfError> {
    let k_x = prep.k_x;
    let d = k_x + 3;
    let beta = &theta[..k_x];
    let tau_u = theta[k_x];
    let tau_v = theta[k_x + 1];
    let tau_a = theta[k_x + 2];
    if tau_u.abs() > 60.0 || tau_v.abs() > 60.0 || tau_a.abs() > 60.0 {
        return Err(SfError::NumericalError(
            "variance scale out of bounds".into(),
        ));
    }
    let su2 = tau_u.exp();
    let sv2 = tau_v.exp();
    let sa = (0.5 * tau_a).exp();
    let s2 = su2 + sv2;
    let inv_s2 = 1.0 / s2;
    let inv_s2_sq = inv_s2 * inv_s2;
    let sig = s2.sqrt();
    let su = su2.sqrt();
    let sv = sv2.sqrt();
    let lam = su / sv;
    let c_const = -0.5 * (0.5 * PI).ln() - 0.5 * s2.ln();
    let c_a = -prep.s * lam / sig;
    let c_de = prep.s * lam / sig;
    let c_tu_0 = -0.5 * su2 * inv_s2;
    let c_tu_m = 0.5 * sv2 * inv_s2;
    let c_tu_e2 = 0.5 * su2 * inv_s2_sq;
    let c_tv_0 = -0.5 * sv2 * inv_s2;
    let c_tv_m = -0.5 * (su2 + 2.0 * sv2) * inv_s2;
    let c_tv_e2 = 0.5 * sv2 * inv_s2_sq;
    let ln_r = (n_draws as f64).ln();

    let eval_one_panel = |i: usize,
                          base_e: &mut [f64],
                          log_f_r: &mut [f64],
                          g_flat: &mut [f64],
                          g_out: &mut [f64]|
     -> Result<f64, SfError> {
        let g = &prep.groups[i];
        let t_len = g.y.len();
        let draw_base = i * n_draws;

        for r in 0..t_len {
            let x_row = g.x.row(r);
            let mut xb = 0.0;
            for j in 0..k_x {
                xb += x_row[j] * beta[j];
            }
            base_e[r] = g.y[r] - xb;
        }

        let mut max_lf = f64::NEG_INFINITY;
        for r_draw in 0..n_draws {
            let alpha_r = sa * draws[draw_base + r_draw];
            let gr = &mut g_flat[r_draw * d..(r_draw + 1) * d];
            gr.fill(0.0);
            let mut lf = 0.0;
            let mut g_tu = 0.0;
            let mut g_tv = 0.0;
            let mut g_ta = 0.0;

            for (t_idx, &be) in base_e[..t_len].iter().enumerate() {
                let e = be - alpha_r;
                let a = c_a * e;
                let (lp_a, m_a) = log_phi_and_mills(a);
                let e2 = e * e;
                lf += c_const + lp_a - 0.5 * e2 * inv_s2;

                let d_e = -m_a * c_de - e * inv_s2;
                let x_row = g.x.row(t_idx);
                for j in 0..k_x {
                    gr[j] -= d_e * x_row[j];
                }
                let ma_a = m_a * a;
                g_tu += c_tu_0 + ma_a * c_tu_m + e2 * c_tu_e2;
                g_tv += c_tv_0 + ma_a * c_tv_m + e2 * c_tv_e2;
                g_ta -= 0.5 * d_e * alpha_r;
            }
            gr[k_x] = g_tu;
            gr[k_x + 1] = g_tv;
            gr[k_x + 2] = g_ta;

            if lf > max_lf {
                max_lf = lf;
            }
            log_f_r[r_draw] = lf;
        }

        let mut sum_exp = 0.0;
        for lf in &mut log_f_r[..n_draws] {
            let w = (*lf - max_lf).exp();
            sum_exp += w;
            *lf = w;
        }
        let li = max_lf + sum_exp.ln() - ln_r;
        if !li.is_finite() {
            return Err(SfError::NumericalError("non-finite TRE SMLE ll".into()));
        }

        let inv_sum = 1.0 / sum_exp;
        for r_draw in 0..n_draws {
            let wr = log_f_r[r_draw] * inv_sum;
            let gr = &g_flat[r_draw * d..(r_draw + 1) * d];
            for j in 0..d {
                g_out[j] += wr * gr[j];
            }
        }
        Ok(li)
    };

    if let Some(ref mut scores_mat) = panel_scores {
        let mut total_ll = 0.0;
        let mut total_g = vec![0.0; d];
        let mut base_e = vec![0.0; prep.max_t];
        let mut log_f_r = vec![0.0; n_draws];
        let mut g_flat = vec![0.0; n_draws * d];
        for i in 0..prep.n_panels {
            let s_row = scores_mat.row_mut(i);
            s_row.fill(0.0);
            let li = eval_one_panel(i, &mut base_e, &mut log_f_r, &mut g_flat, s_row)?;
            total_ll += li;
            for j in 0..d {
                total_g[j] += s_row[j];
            }
        }
        return Ok((total_ll, total_g));
    }

    parallel_panel_chunk(prep.n_panels, d, n_draws * 6, |start, end| {
        let mut ll = 0.0;
        let mut grad = vec![0.0; d];
        let mut base_e = vec![0.0; prep.max_t];
        let mut log_f_r = vec![0.0; n_draws];
        let mut g_flat = vec![0.0; n_draws * d];
        for i in start..end {
            ll += eval_one_panel(i, &mut base_e, &mut log_f_r, &mut g_flat, &mut grad)?;
        }
        Ok((ll, grad))
    })
}

fn eval_tre_halton_ll_grad(
    prep: &PreparedPanel,
    theta: &[f64],
    draws: &[f64],
    n_draws: usize,
) -> Result<(f64, Vec<f64>), SfError> {
    eval_tre_halton_ll_grad_scores(prep, theta, draws, n_draws, None)
}

fn fit_tre_halton(spec: &PanelSpec) -> Result<PanelFit, SfError> {
    let prep = prepare_panel(spec, false)?;
    let n_draws = spec.n_draws.max(20);
    let draws = halton_normal_draws(prep.n_panels, n_draws, 1, spec.halton_skip)?;

    let ols = ols_fit(&prep.x_all, &prep.y_all)?;
    let skewness = ols_skewness_diagnostics(&ols.residuals, prep.s);
    let base_var = ols.sigma2.max(1e-4);

    let d = prep.k_x + 3;
    let mut starts = Vec::new();
    for &(su_sh, sv_sh, sa_sh) in &[
        (0.35_f64, 0.35, 0.30),
        (0.50, 0.25, 0.25),
        (0.20, 0.40, 0.40),
    ] {
        let mut s = vec![0.0; d];
        s[..prep.k_x].copy_from_slice(&ols.beta);
        s[prep.k_x] = (su_sh * base_var).max(1e-5).ln();
        s[prep.k_x + 1] = (sv_sh * base_var).max(1e-5).ln();
        s[prep.k_x + 2] = (sa_sh * base_var).max(1e-5).ln();
        starts.push(s);
    }

    let mut opts_bounded = spec.optim.clone();
    if opts_bounded.bounds.is_none() {
        let mut b = vec![(-1e6, 1e6); d];
        b[prep.k_x] = (-28.0, 24.0);
        b[prep.k_x + 1] = (-28.0, 24.0);
        b[prep.k_x + 2] = (-28.0, 24.0);
        opts_bounded.bounds = Some(b);
    }

    let opt = multi_start_maximize(&starts, &opts_bounded, |th| {
        let (ll, g) = eval_tre_halton_ll_grad(&prep, th, &draws, n_draws)?;
        Ok((-ll, g.into_iter().map(|v| -v).collect()))
    })?;

    let theta = opt.params;
    let (oim_cov, oim_se, oim_repaired) = hessian_covariance(&theta, |th| {
        let (_, g) = eval_tre_halton_ll_grad(&prep, th, &draws, n_draws)?;
        Ok(g.into_iter().map(|v| -v).collect())
    })?;
    let (vcov, se_all, vce_repaired) = if spec.vce == VceType::Oim {
        (oim_cov, oim_se, false)
    } else {
        let mut scores = DenseMatrix::zeros(prep.n_panels, d);
        let _ = eval_tre_halton_ll_grad_scores(&prep, &theta, &draws, n_draws, Some(&mut scores))?;
        apply_vce(&oim_cov, &scores, spec.vce, None)?
    };
    let hessian_repaired = oim_repaired || vce_repaired;

    let beta = theta[..prep.k_x].to_vec();
    let beta_se = se_all[..prep.k_x].to_vec();
    let su2 = theta[prep.k_x].exp();
    let sv2 = theta[prep.k_x + 1].exp();
    let sa2 = theta[prep.k_x + 2].exp();
    let sigma_u = su2.sqrt();
    let sigma_v = sv2.sqrt();
    let sigma_alpha = sa2.sqrt();
    let s2 = su2 + sv2;
    let sig = s2.sqrt();
    let lam = sigma_u / sigma_v;
    let sig_star = (sigma_u * sigma_v) / sig;
    let ln_pi_over_2 = (0.5 * PI).ln();

    let mut efficiency = vec![
        EfficiencyScore {
            jlms_u: 0.0,
            jlms_eff: 1.0,
            bc88_eff: 1.0,
            hs_u_lower: 0.0,
            hs_u_upper: 0.0,
            hs_eff_lower: 1.0,
            hs_eff_upper: 1.0,
        };
        prep.n_obs
    ];
    let mut firm_effects = Vec::with_capacity(prep.n_panels);

    for (i, g) in prep.groups.iter().enumerate() {
        let t_len = g.y.len();
        let draw_base = i * n_draws;
        let mut base_e = Vec::with_capacity(t_len);
        for r in 0..t_len {
            let mut xb = 0.0;
            for (j, &bj) in beta.iter().enumerate() {
                xb += g.x.get(r, j) * bj;
            }
            base_e.push(g.y[r] - xb);
        }

        let mut lf_r = Vec::with_capacity(n_draws);
        let mut max_lf = f64::NEG_INFINITY;
        for r_draw in 0..n_draws {
            let alpha_r = sigma_alpha * draws[draw_base + r_draw];
            let mut lf = 0.0;
            for &be in &base_e {
                let e = be - alpha_r;
                let a = -prep.s * e * lam / sig;
                lf += -0.5 * ln_pi_over_2 - 0.5 * s2.ln() + log_norm_cdf(a) - 0.5 * e * e / s2;
            }
            if lf > max_lf {
                max_lf = lf;
            }
            lf_r.push(lf);
        }
        let mut sum_w = 0.0;
        let mut post_w = Vec::with_capacity(n_draws);
        for &lf in &lf_r {
            let w = (lf - max_lf).exp();
            sum_w += w;
            post_w.push(w);
        }
        let mut alpha_post = 0.0;
        for (r_draw, w) in post_w.iter_mut().enumerate() {
            *w /= sum_w;
            alpha_post += *w * sigma_alpha * draws[draw_base + r_draw];
        }
        firm_effects.push(alpha_post);

        for (r, &obs_idx) in g.obs_indices.iter().enumerate() {
            let mut jlms_u = 0.0;
            let mut bc88_eff = 0.0;
            for (r_draw, &w) in post_w.iter().enumerate() {
                if w <= 1e-16 {
                    continue;
                }
                let e = base_e[r] - sigma_alpha * draws[draw_base + r_draw];
                let mu_star = -prep.s * e * su2 / s2;
                let (ju, bc) = jlms_and_bc88_only(mu_star, sig_star);
                jlms_u += w * ju;
                bc88_eff += w * bc;
            }
            let e_post = base_e[r] - alpha_post;
            let sc_post =
                score_from_cond_trunc_norm(-prep.s * e_post * su2 / s2, sig_star, spec.alpha)?;
            efficiency[obs_idx] = EfficiencyScore {
                jlms_u,
                jlms_eff: (-jlms_u).exp(),
                bc88_eff: bc88_eff.clamp(0.0, 1.0),
                hs_u_lower: sc_post.hs_u_lower,
                hs_u_upper: sc_post.hs_u_upper,
                hs_eff_lower: sc_post.hs_eff_lower,
                hs_eff_upper: sc_post.hs_eff_upper,
            };
        }
    }

    let overall_efficiency: Vec<f64> = efficiency.iter().map(|e| e.bc88_eff).collect();
    let efficiency_summary = summarize_scores(&efficiency);
    let lr_stat_vs_ols = (2.0 * (opt.log_lik - ols.log_lik)).max(0.0);
    let k_p = theta.len() as f64;
    let (wald_chi2, wald_df) = wald_joint_slopes(&prep.x_all, &beta, &vcov)?;
    let wald_p_value = chi2_sf(wald_chi2, wald_df);

    Ok(PanelFit {
        model: spec.model,
        frontier: spec.frontier,
        n_obs: prep.n_obs,
        n_panels: prep.n_panels,
        beta,
        beta_se,
        sigma_u,
        sigma_v,
        lambda: sigma_u / sigma_v.max(1e-15),
        sigma_alpha: Some(sigma_alpha),
        sigma_eta: None,
        mu: None,
        eta: None,
        firm_effects,
        kk_eta_endog: Vec::new(),
        kk_eta_endog_se: Vec::new(),
        kk_endogeneity_wald: None,
        kk_endogeneity_p: None,
        log_lik: opt.log_lik,
        ols_log_lik: ols.log_lik,
        lr_stat_vs_ols,
        lr_p_value: mixed_chi2_p_value(lr_stat_vs_ols),
        aic: -2.0 * opt.log_lik + 2.0 * k_p,
        bic: -2.0 * opt.log_lik + k_p * (prep.n_obs as f64).ln(),
        skewness,
        theta,
        vcov,
        efficiency,
        persistent_efficiency: Vec::new(),
        overall_efficiency,
        efficiency_summary,
        converged: opt.converged,
        grad_inf_norm: opt.grad_inf_norm,
        iterations: opt.iterations,
        hessian_repaired,
        vce: spec.vce,
        wald_chi2,
        wald_df,
        wald_p_value,
        n_singletons_dropped: prep.n_singletons_dropped,
    })
}

/// Evaluates KLH (2014) 4-component joint 2D Halton QMC simulated log-likelihood & gradient
/// with zero inner-loop heap allocations and fused `log_phi_and_mills`.
/// `theta = [beta (k_x), tau_u, tau_v, tau_mu, tau_eta]`.
fn eval_klh_joint_ll_grad_scores(
    prep: &PreparedPanel,
    theta: &[f64],
    z_mu_draws: &[f64],
    z_eta_half_draws: &[f64],
    n_draws: usize,
    mut panel_scores: Option<&mut DenseMatrix>,
) -> Result<(f64, Vec<f64>), SfError> {
    let k_x = prep.k_x;
    let d = k_x + 4;
    let beta = &theta[..k_x];
    let tau_u = theta[k_x];
    let tau_v = theta[k_x + 1];
    let tau_mu = theta[k_x + 2];
    let tau_eta = theta[k_x + 3];
    if tau_u.abs() > 60.0 || tau_v.abs() > 60.0 || tau_mu.abs() > 60.0 || tau_eta.abs() > 60.0 {
        return Err(SfError::NumericalError(
            "variance scale out of bounds".into(),
        ));
    }
    let su2 = tau_u.exp();
    let sv2 = tau_v.exp();
    let smu = (0.5 * tau_mu).exp();
    let seta = (0.5 * tau_eta).exp();
    let s2 = su2 + sv2;
    let inv_s2 = 1.0 / s2;
    let inv_s2_sq = inv_s2 * inv_s2;
    let sig = s2.sqrt();
    let su = su2.sqrt();
    let sv = sv2.sqrt();
    let lam = su / sv;
    let c_const = -0.5 * (0.5 * PI).ln() - 0.5 * s2.ln();
    let c_a = -prep.s * lam / sig;
    let c_de = prep.s * lam / sig;
    let c_tu_0 = -0.5 * su2 * inv_s2;
    let c_tu_m = 0.5 * sv2 * inv_s2;
    let c_tu_e2 = 0.5 * su2 * inv_s2_sq;
    let c_tv_0 = -0.5 * sv2 * inv_s2;
    let c_tv_m = -0.5 * (su2 + 2.0 * sv2) * inv_s2;
    let c_tv_e2 = 0.5 * sv2 * inv_s2_sq;
    let ln_r = (n_draws as f64).ln();
    let s = prep.s;

    let eval_one_panel = |i: usize,
                          base_e: &mut [f64],
                          log_f_r: &mut [f64],
                          g_flat: &mut [f64],
                          g_out: &mut [f64]|
     -> Result<f64, SfError> {
        let g = &prep.groups[i];
        let t_len = g.y.len();
        let draw_base = i * n_draws;

        for r in 0..t_len {
            let x_row = g.x.row(r);
            let mut xb = 0.0;
            for j in 0..k_x {
                xb += x_row[j] * beta[j];
            }
            base_e[r] = g.y[r] - xb;
        }

        let mut max_lf = f64::NEG_INFINITY;
        for r_draw in 0..n_draws {
            let mu_r = smu * z_mu_draws[draw_base + r_draw];
            let eta_r = seta * z_eta_half_draws[draw_base + r_draw];
            let comp_r = mu_r - s * eta_r;
            let gr = &mut g_flat[r_draw * d..(r_draw + 1) * d];
            gr.fill(0.0);
            let mut lf = 0.0;
            let mut g_tu = 0.0;
            let mut g_tv = 0.0;
            let mut g_tmu = 0.0;
            let mut g_teta = 0.0;

            for (t_idx, &be) in base_e[..t_len].iter().enumerate() {
                let e = be - comp_r;
                let a = c_a * e;
                let (lp_a, m_a) = log_phi_and_mills(a);
                let e2 = e * e;
                lf += c_const + lp_a - 0.5 * e2 * inv_s2;

                let d_e = -m_a * c_de - e * inv_s2;
                let x_row = g.x.row(t_idx);
                for j in 0..k_x {
                    gr[j] -= d_e * x_row[j];
                }
                let ma_a = m_a * a;
                g_tu += c_tu_0 + ma_a * c_tu_m + e2 * c_tu_e2;
                g_tv += c_tv_0 + ma_a * c_tv_m + e2 * c_tv_e2;
                g_tmu -= 0.5 * d_e * mu_r;
                g_teta += 0.5 * d_e * s * eta_r;
            }
            gr[k_x] = g_tu;
            gr[k_x + 1] = g_tv;
            gr[k_x + 2] = g_tmu;
            gr[k_x + 3] = g_teta;
            if lf > max_lf {
                max_lf = lf;
            }
            log_f_r[r_draw] = lf;
        }

        let mut sum_exp = 0.0;
        for lf in &mut log_f_r[..n_draws] {
            let w = (*lf - max_lf).exp();
            sum_exp += w;
            *lf = w;
        }
        let li = max_lf + sum_exp.ln() - ln_r;
        if !li.is_finite() {
            return Err(SfError::NumericalError("non-finite KLH SMLE ll".into()));
        }
        let inv_sum = 1.0 / sum_exp;
        for r_draw in 0..n_draws {
            let wr = log_f_r[r_draw] * inv_sum;
            let gr = &g_flat[r_draw * d..(r_draw + 1) * d];
            for j in 0..d {
                g_out[j] += wr * gr[j];
            }
        }
        Ok(li)
    };

    if let Some(ref mut scores_mat) = panel_scores {
        let mut total_ll = 0.0;
        let mut total_g = vec![0.0; d];
        let mut base_e = vec![0.0; prep.max_t];
        let mut log_f_r = vec![0.0; n_draws];
        let mut g_flat = vec![0.0; n_draws * d];
        for i in 0..prep.n_panels {
            let s_row = scores_mat.row_mut(i);
            s_row.fill(0.0);
            let li = eval_one_panel(i, &mut base_e, &mut log_f_r, &mut g_flat, s_row)?;
            total_ll += li;
            for j in 0..d {
                total_g[j] += s_row[j];
            }
        }
        return Ok((total_ll, total_g));
    }

    parallel_panel_chunk(prep.n_panels, d, n_draws * 7, |start, end| {
        let mut ll = 0.0;
        let mut grad = vec![0.0; d];
        let mut base_e = vec![0.0; prep.max_t];
        let mut log_f_r = vec![0.0; n_draws];
        let mut g_flat = vec![0.0; n_draws * d];
        for i in start..end {
            ll += eval_one_panel(i, &mut base_e, &mut log_f_r, &mut g_flat, &mut grad)?;
        }
        Ok((ll, grad))
    })
}

fn eval_klh_joint_ll_grad(
    prep: &PreparedPanel,
    theta: &[f64],
    z_mu_draws: &[f64],
    z_eta_half_draws: &[f64],
    n_draws: usize,
) -> Result<(f64, Vec<f64>), SfError> {
    eval_klh_joint_ll_grad_scores(prep, theta, z_mu_draws, z_eta_half_draws, n_draws, None)
}

fn fit_klh_four_component(spec: &PanelSpec) -> Result<PanelFit, SfError> {
    let prep = prepare_panel(spec, true)?;

    // Step 1: Within-OLS for slope beta (consistent in 4-component model with intercept)
    let mut y_w_all = Vec::with_capacity(prep.n_obs);
    let mut x_w_all = DenseMatrix::zeros(prep.n_obs, prep.k_x);
    let mut row_ptr = 0usize;
    let mut has_intercept = false;
    for c in 0..prep.k_x {
        if (0..prep.n_obs).all(|r| (prep.x_all.get(r, c) - 1.0).abs() < 1e-12) {
            has_intercept = true;
            break;
        }
    }
    // Exclude constant column(s) from within regression
    let mut active_cols = Vec::new();
    for c in 0..prep.k_x {
        let mut norm_c = 0.0;
        for g in &prep.groups {
            for r in 0..g.x_within.rows {
                let v = g.x_within.get(r, c);
                norm_c += v * v;
            }
        }
        if norm_c > 1e-10 {
            active_cols.push(c);
        }
    }
    let k_act = active_cols.len();
    if k_act == 0 {
        return Err(SfError::InvalidInput(
            "KLH 4-component model requires at least one time-varying covariate".into(),
        ));
    }
    let mut x_w_act = DenseMatrix::zeros(prep.n_obs, k_act);
    for g in &prep.groups {
        for r in 0..g.y_within.len() {
            y_w_all.push(g.y_within[r]);
            for (ac_i, &c) in active_cols.iter().enumerate() {
                x_w_act.set(row_ptr, ac_i, g.x_within.get(r, c));
            }
            for c in 0..prep.k_x {
                x_w_all.set(row_ptr, c, g.x_within.get(r, c));
            }
            row_ptr += 1;
        }
    }

    let ols_within = ols_fit(&x_w_act, &y_w_all)?;
    let skewness = ols_skewness_diagnostics(&ols_within.residuals, prep.s);

    // Map within slopes back to full k_x vector; intercept estimated from firm means
    let mut beta_step1 = vec![0.0; prep.k_x];
    for (ac_i, &c) in active_cols.iter().enumerate() {
        beta_step1[c] = ols_within.beta[ac_i];
    }

    // Step 2: Unbiased within-transformed CSW (2014) on time-varying columns for transient (sigma_u, sigma_v)
    let mut x_act = DenseMatrix::zeros(prep.n_obs, k_act);
    for r in 0..prep.n_obs {
        for (ac_i, &c) in active_cols.iter().enumerate() {
            x_act.set(r, ac_i, prep.x_all.get(r, c));
        }
    }
    let mut step2_spec = PanelSpec::new(
        prep.y_all.clone(),
        x_act,
        prep.ids_all.clone(),
        prep.time_all.clone(),
        spec.frontier,
        PanelModel::TfeChenSchmidtWang2014,
    );
    step2_spec.alpha = spec.alpha;
    let step2_fit = fit_tfe_csw2014(&step2_spec)?;
    for (ac_i, &c) in active_cols.iter().enumerate() {
        beta_step1[c] = step2_fit.beta[ac_i];
    }

    // Recompute firm means using Step 2 unbiased within slopes
    let mut firm_means = Vec::with_capacity(prep.n_panels);
    for g in &prep.groups {
        let mut s_y = 0.0;
        let mut s_xb = 0.0;
        for r in 0..g.y.len() {
            s_y += g.y[r];
            for (c, &bc) in beta_step1.iter().enumerate() {
                if !has_intercept || active_cols.contains(&c) {
                    s_xb += g.x.get(r, c) * bc;
                }
            }
        }
        firm_means.push((s_y - s_xb) / (g.y.len() as f64));
    }

    // Step 3: Cross-sectional Half-Normal SFA on firm intercepts for persistent (sigma_eta, sigma_mu)
    let ones_f = DenseMatrix::from_vec(prep.n_panels, 1, vec![1.0; prep.n_panels])?;
    let mut step3_spec = CrossSectionSpec::new(
        firm_means.clone(),
        ones_f,
        spec.frontier,
        CrossSectionDist::HalfNormal,
    );
    step3_spec.alpha = spec.alpha;
    let step3_fit = fit_cross_section(&step3_spec)?;

    if has_intercept {
        for (c, bs) in beta_step1.iter_mut().enumerate() {
            if !active_cols.contains(&c) {
                *bs = step3_fit.beta[0];
                break;
            }
        }
    }

    if spec.klh_method == KlhMethod::ThreeStep {
        let su = step2_fit.sigma_u;
        let sv = step2_fit.sigma_v;
        let smu = step3_fit.sigma_v;
        let seta = step3_fit.sigma_u;
        let su2 = su * su;
        let sv2 = sv * sv;
        let s2 = su2 + sv2;
        let sig_star_t = (su * sv) / s2.sqrt();

        let mut efficiency = vec![
            EfficiencyScore {
                jlms_u: 0.0,
                jlms_eff: 1.0,
                bc88_eff: 1.0,
                hs_u_lower: 0.0,
                hs_u_upper: 0.0,
                hs_eff_lower: 1.0,
                hs_eff_upper: 1.0,
            };
            prep.n_obs
        ];
        let mut persistent_efficiency = Vec::with_capacity(prep.n_panels);
        let mut overall_efficiency = vec![1.0; prep.n_obs];
        let mut firm_effects = Vec::with_capacity(prep.n_panels);

        for (i, g) in prep.groups.iter().enumerate() {
            let p_sc = step3_fit.efficiency[i].clone();
            let pte = p_sc.bc88_eff;
            persistent_efficiency.push(p_sc);
            let mut s_y_xb = 0.0;
            for r in 0..g.y.len() {
                let mut xb = 0.0;
                for (c, &bc) in beta_step1.iter().enumerate() {
                    xb += g.x.get(r, c) * bc;
                }
                s_y_xb += g.y[r] - xb;
            }
            firm_effects
                .push(s_y_xb / (g.y.len() as f64) + prep.s * persistent_efficiency[i].jlms_u);

            let mean_res_i = s_y_xb / (g.y.len() as f64);
            for (r, &obs_idx) in g.obs_indices.iter().enumerate() {
                let mut xb = 0.0;
                for (c, &bc) in beta_step1.iter().enumerate() {
                    xb += g.x.get(r, c) * bc;
                }
                let e_within = (g.y[r] - xb) - mean_res_i;
                let sc = score_from_cond_trunc_norm(
                    -prep.s * e_within * su2 / s2,
                    sig_star_t,
                    spec.alpha,
                )?;
                overall_efficiency[obs_idx] = pte * sc.bc88_eff;
                efficiency[obs_idx] = sc;
            }
        }

        let d = prep.k_x + 4;
        let mut theta = vec![0.0; d];
        theta[..prep.k_x].copy_from_slice(&beta_step1);
        theta[prep.k_x] = su2.ln();
        theta[prep.k_x + 1] = sv2.ln();
        theta[prep.k_x + 2] = (smu * smu).ln();
        theta[prep.k_x + 3] = (seta * seta).ln();

        let mut beta_se = vec![0.0; prep.k_x];
        for (ac_i, &c) in active_cols.iter().enumerate() {
            beta_se[c] = ols_within.se[ac_i];
        }
        let ll = step2_fit.log_lik + step3_fit.log_lik;
        let k_p = d as f64;
        let ols = ols_fit(&prep.x_all, &prep.y_all)?;
        let lr = (2.0 * (ll - ols.log_lik)).max(0.0);

        let efficiency_summary = summarize_scores(&efficiency);
        let mut vcov_3s = DenseMatrix::identity(d);
        for (ac_i, &c) in active_cols.iter().enumerate() {
            let se_val = ols_within.se[ac_i];
            vcov_3s.set(c, c, se_val * se_val);
        }
        let (wald_chi2, wald_df) = wald_joint_slopes(&prep.x_all, &beta_step1, &vcov_3s)?;
        let wald_p_value = chi2_sf(wald_chi2, wald_df);
        return Ok(PanelFit {
            model: spec.model,
            frontier: spec.frontier,
            n_obs: prep.n_obs,
            n_panels: prep.n_panels,
            beta: beta_step1,
            beta_se,
            sigma_u: su,
            sigma_v: sv,
            lambda: su / sv.max(1e-15),
            sigma_alpha: Some(smu),
            sigma_eta: Some(seta),
            mu: None,
            eta: None,
            firm_effects,
            kk_eta_endog: Vec::new(),
            kk_eta_endog_se: Vec::new(),
            kk_endogeneity_wald: None,
            kk_endogeneity_p: None,
            log_lik: ll,
            ols_log_lik: ols.log_lik,
            lr_stat_vs_ols: lr,
            lr_p_value: mixed_chi2_p_value(lr),
            aic: -2.0 * ll + 2.0 * k_p,
            bic: -2.0 * ll + k_p * (prep.n_obs as f64).ln(),
            skewness,
            theta,
            vcov: vcov_3s,
            efficiency,
            persistent_efficiency,
            overall_efficiency,
            efficiency_summary,
            converged: step2_fit.converged && step3_fit.converged,
            grad_inf_norm: step2_fit.grad_inf_norm.max(step3_fit.grad_inf_norm),
            iterations: step2_fit.iterations + step3_fit.iterations,
            hessian_repaired: false,
            vce: spec.vce,
            wald_chi2,
            wald_df,
            wald_p_value,
            n_singletons_dropped: prep.n_singletons_dropped,
        });
    }

    // Joint 2D Halton QMC SMLE warm-started from 3-step estimates
    let n_draws = spec.n_draws.max(40);
    let u_draws = halton_uniform_draws(prep.n_panels, n_draws, 2, spec.halton_skip)?;
    let mut z_mu_draws = Vec::with_capacity(prep.n_panels * n_draws);
    let mut z_eta_half_draws = Vec::with_capacity(prep.n_panels * n_draws);
    for idx in 0..(prep.n_panels * n_draws) {
        let u1 = u_draws[2 * idx];
        let u2 = u_draws[2 * idx + 1];
        z_mu_draws.push(inv_norm_cdf(u1)?);
        // Half-Normal quantile: Phi^-1((1 + u2) / 2)
        z_eta_half_draws.push(inv_norm_cdf(
            (0.5 + 0.5 * u2).clamp(0.5 + 1e-12, 1.0 - 1e-12),
        )?);
    }

    let ols = ols_fit(&prep.x_all, &prep.y_all)?;
    let d = prep.k_x + 4;
    let mut s0 = vec![0.0; d];
    s0[..prep.k_x].copy_from_slice(&beta_step1);
    s0[prep.k_x] = (step2_fit.sigma_u * step2_fit.sigma_u).max(1e-4).ln();
    s0[prep.k_x + 1] = (step2_fit.sigma_v * step2_fit.sigma_v).max(1e-4).ln();
    s0[prep.k_x + 2] = (step3_fit.sigma_v * step3_fit.sigma_v).max(1e-4).ln();
    s0[prep.k_x + 3] = (step3_fit.sigma_u * step3_fit.sigma_u).max(1e-4).ln();

    let mut s1 = s0.clone();
    s1[prep.k_x + 2] = (0.3 * ols.sigma2).max(1e-4).ln();
    s1[prep.k_x + 3] = (0.3 * ols.sigma2).max(1e-4).ln();

    let mut opts_bounded = spec.optim.clone();
    if opts_bounded.bounds.is_none() {
        let mut b = vec![(-1e6, 1e6); d];
        for bound in b.iter_mut().skip(prep.k_x) {
            *bound = (-28.0, 24.0);
        }
        opts_bounded.bounds = Some(b);
    }

    let starts = vec![s0, s1];
    let opt = multi_start_maximize(&starts, &opts_bounded, |th| {
        let (ll, g) = eval_klh_joint_ll_grad(&prep, th, &z_mu_draws, &z_eta_half_draws, n_draws)?;
        Ok((-ll, g.into_iter().map(|v| -v).collect()))
    })?;

    let theta = opt.params;
    let (oim_cov, oim_se, oim_repaired) = hessian_covariance(&theta, |th| {
        let (_, g) = eval_klh_joint_ll_grad(&prep, th, &z_mu_draws, &z_eta_half_draws, n_draws)?;
        Ok(g.into_iter().map(|v| -v).collect())
    })?;
    let (vcov, se_all, vce_repaired) = if spec.vce == VceType::Oim {
        (oim_cov, oim_se, false)
    } else {
        let mut scores = DenseMatrix::zeros(prep.n_panels, d);
        let _ = eval_klh_joint_ll_grad_scores(
            &prep,
            &theta,
            &z_mu_draws,
            &z_eta_half_draws,
            n_draws,
            Some(&mut scores),
        )?;
        apply_vce(&oim_cov, &scores, spec.vce, None)?
    };
    let hessian_repaired = oim_repaired || vce_repaired;

    let beta = theta[..prep.k_x].to_vec();
    let beta_se = se_all[..prep.k_x].to_vec();
    let su2 = theta[prep.k_x].exp();
    let sv2 = theta[prep.k_x + 1].exp();
    let smu2 = theta[prep.k_x + 2].exp();
    let seta2 = theta[prep.k_x + 3].exp();
    let sigma_u = su2.sqrt();
    let sigma_v = sv2.sqrt();
    let sigma_mu = smu2.sqrt();
    let sigma_eta = seta2.sqrt();
    let s2 = su2 + sv2;
    let sig = s2.sqrt();
    let lam = sigma_u / sigma_v;
    let sig_star = (sigma_u * sigma_v) / sig;
    let ln_pi_over_2 = (0.5 * PI).ln();

    let mut efficiency = vec![
        EfficiencyScore {
            jlms_u: 0.0,
            jlms_eff: 1.0,
            bc88_eff: 1.0,
            hs_u_lower: 0.0,
            hs_u_upper: 0.0,
            hs_eff_lower: 1.0,
            hs_eff_upper: 1.0,
        };
        prep.n_obs
    ];
    let mut persistent_efficiency = Vec::with_capacity(prep.n_panels);
    let mut overall_efficiency = vec![1.0; prep.n_obs];
    let mut firm_effects = Vec::with_capacity(prep.n_panels);

    for (i, g) in prep.groups.iter().enumerate() {
        let t_len = g.y.len();
        let draw_base = i * n_draws;
        let mut base_e = Vec::with_capacity(t_len);
        for r in 0..t_len {
            let mut xb = 0.0;
            for (j, &bj) in beta.iter().enumerate() {
                xb += g.x.get(r, j) * bj;
            }
            base_e.push(g.y[r] - xb);
        }

        let mut lf_r = Vec::with_capacity(n_draws);
        let mut max_lf = f64::NEG_INFINITY;
        for r_draw in 0..n_draws {
            let comp_r = sigma_mu * z_mu_draws[draw_base + r_draw]
                - prep.s * sigma_eta * z_eta_half_draws[draw_base + r_draw];
            let mut lf = 0.0;
            for &be in &base_e {
                let e = be - comp_r;
                let a = -prep.s * e * lam / sig;
                lf += -0.5 * ln_pi_over_2 - 0.5 * s2.ln() + log_norm_cdf(a) - 0.5 * e * e / s2;
            }
            if lf > max_lf {
                max_lf = lf;
            }
            lf_r.push(lf);
        }
        let mut sum_w = 0.0;
        let mut post_w = Vec::with_capacity(n_draws);
        for &lf in &lf_r {
            let w = (lf - max_lf).exp();
            sum_w += w;
            post_w.push(w);
        }
        let mut mu_post = 0.0;
        let mut eta_post = 0.0;
        let mut pte_post = 0.0;
        for (r_draw, w) in post_w.iter_mut().enumerate() {
            *w /= sum_w;
            let mu_r = sigma_mu * z_mu_draws[draw_base + r_draw];
            let eta_r = sigma_eta * z_eta_half_draws[draw_base + r_draw];
            mu_post += *w * mu_r;
            eta_post += *w * eta_r;
            pte_post += *w * (-eta_r).exp();
        }
        firm_effects.push(mu_post);
        persistent_efficiency.push(EfficiencyScore {
            jlms_u: eta_post,
            jlms_eff: (-eta_post).exp(),
            bc88_eff: pte_post.clamp(0.0, 1.0),
            hs_u_lower: step3_fit.efficiency[i].hs_u_lower,
            hs_u_upper: step3_fit.efficiency[i].hs_u_upper,
            hs_eff_lower: step3_fit.efficiency[i].hs_eff_lower,
            hs_eff_upper: step3_fit.efficiency[i].hs_eff_upper,
        });

        for (r, &obs_idx) in g.obs_indices.iter().enumerate() {
            let mut jlms_u = 0.0;
            let mut rte_post = 0.0;
            let mut ote_post = 0.0;
            for (r_draw, &w) in post_w.iter().enumerate() {
                if w <= 1e-16 {
                    continue;
                }
                let mu_r = sigma_mu * z_mu_draws[draw_base + r_draw];
                let eta_r = sigma_eta * z_eta_half_draws[draw_base + r_draw];
                let e = base_e[r] - (mu_r - prep.s * eta_r);
                let (ju, bc) = jlms_and_bc88_only(-prep.s * e * su2 / s2, sig_star);
                jlms_u += w * ju;
                rte_post += w * bc;
                ote_post += w * (-eta_r).exp() * bc;
            }
            let e_post = base_e[r] - (mu_post - prep.s * eta_post);
            let sc_post =
                score_from_cond_trunc_norm(-prep.s * e_post * su2 / s2, sig_star, spec.alpha)?;
            efficiency[obs_idx] = EfficiencyScore {
                jlms_u,
                jlms_eff: (-jlms_u).exp(),
                bc88_eff: rte_post.clamp(0.0, 1.0),
                hs_u_lower: sc_post.hs_u_lower,
                hs_u_upper: sc_post.hs_u_upper,
                hs_eff_lower: sc_post.hs_eff_lower,
                hs_eff_upper: sc_post.hs_eff_upper,
            };
            overall_efficiency[obs_idx] = ote_post.clamp(0.0, 1.0);
        }
    }

    let efficiency_summary = summarize_scores(&efficiency);
    let lr_stat_vs_ols = (2.0 * (opt.log_lik - ols.log_lik)).max(0.0);
    let k_p = theta.len() as f64;
    let (wald_chi2, wald_df) = wald_joint_slopes(&prep.x_all, &beta, &vcov)?;
    let wald_p_value = chi2_sf(wald_chi2, wald_df);

    Ok(PanelFit {
        model: spec.model,
        frontier: spec.frontier,
        n_obs: prep.n_obs,
        n_panels: prep.n_panels,
        beta,
        beta_se,
        sigma_u,
        sigma_v,
        lambda: sigma_u / sigma_v.max(1e-15),
        sigma_alpha: Some(sigma_mu),
        sigma_eta: Some(sigma_eta),
        mu: None,
        eta: None,
        firm_effects,
        kk_eta_endog: Vec::new(),
        kk_eta_endog_se: Vec::new(),
        kk_endogeneity_wald: None,
        kk_endogeneity_p: None,
        log_lik: opt.log_lik,
        ols_log_lik: ols.log_lik,
        lr_stat_vs_ols,
        lr_p_value: mixed_chi2_p_value(lr_stat_vs_ols),
        aic: -2.0 * opt.log_lik + 2.0 * k_p,
        bic: -2.0 * opt.log_lik + k_p * (prep.n_obs as f64).ln(),
        skewness,
        theta,
        vcov,
        efficiency,
        persistent_efficiency,
        overall_efficiency,
        efficiency_summary,
        converged: opt.converged,
        grad_inf_norm: opt.grad_inf_norm,
        iterations: opt.iterations,
        hessian_repaired,
        vce: spec.vce,
        wald_chi2,
        wald_df,
        wald_p_value,
        n_singletons_dropped: prep.n_singletons_dropped,
    })
}

/// Evaluates Karakaplan & Kutlu (2017) Cholesky-factorized control-function joint log-likelihood & gradient.
/// Parameter vector `theta = [beta (k_x), eta (k_end), gamma (p_u), omega (p_v), vec(Pi) (q_iv * k_end), chol_L (k_end*(k_end+1)/2)]`.
struct KkData {
    n: usize,
    k_x: usize,
    k_end: usize,
    q_iv: usize,
    p_u: usize,
    p_v: usize,
    s: f64,
    y: Vec<f64>,
    x: DenseMatrix,
    x_end: DenseMatrix,
    z_iv: DenseMatrix,
    z_u: DenseMatrix,
    w_v: DenseMatrix,
}

fn unpack_chol_lower(params: &[f64], k: usize) -> Result<DenseMatrix, SfError> {
    let mut l = DenseMatrix::zeros(k, k);
    let mut idx = 0usize;
    for r in 0..k {
        for c in 0..=r {
            if r == c {
                if params[idx].abs() > 25.0 {
                    return Err(SfError::NumericalError(
                        "Cholesky log-diagonal out of bounds".into(),
                    ));
                }
                l.set(r, c, params[idx].exp());
            } else {
                l.set(r, c, params[idx]);
            }
            idx += 1;
        }
    }
    Ok(l)
}

fn eval_kk_ll_grad_scores(
    kd: &KkData,
    theta: &[f64],
    mut obs_scores: Option<&mut DenseMatrix>,
) -> Result<(f64, Vec<f64>), SfError> {
    let k_x = kd.k_x;
    let k_end = kd.k_end;
    let q_iv = kd.q_iv;
    let p_u = kd.p_u;
    let p_v = kd.p_v;
    let n_pi = q_iv * k_end;
    let n_chol = k_end * (k_end + 1) / 2;
    let d = k_x + k_end + p_u + p_v + n_pi + n_chol;
    if theta.len() != d {
        return Err(SfError::InvalidInput("KK17 theta length mismatch".into()));
    }

    let beta = &theta[..k_x];
    let eta = &theta[k_x..k_x + k_end];
    let gamma = &theta[k_x + k_end..k_x + k_end + p_u];
    let omega = &theta[k_x + k_end + p_u..k_x + k_end + p_u + p_v];
    let pi_flat = &theta[k_x + k_end + p_u + p_v..k_x + k_end + p_u + p_v + n_pi];
    let chol_params = &theta[k_x + k_end + p_u + p_v + n_pi..];

    let l_mat = unpack_chol_lower(chol_params, k_end)?;
    let mut sum_log_diag = 0.0;
    for r in 0..k_end {
        sum_log_diag += l_mat.get(r, r).ln();
    }

    let ln_pi_over_2 = (0.5 * PI).ln();
    let ln_2pi = (2.0 * PI).ln();
    let s = kd.s;

    let mut total_ll = 0.0;
    let mut grad = vec![0.0; d];
    let off_eta = k_x;
    let off_gamma = k_x + k_end;
    let off_omega = off_gamma + p_u;
    let off_pi = off_omega + p_v;
    let off_chol = off_pi + n_pi;

    let mut eps = vec![0.0; k_end];
    let mut xi = vec![0.0; k_end];
    let mut omega_inv_eps = vec![0.0; k_end];
    let mut row_g = vec![0.0; d];

    for i in 0..kd.n {
        let x_row = kd.x.row(i);
        let ziv_row = kd.z_iv.row(i);
        let xend_row = kd.x_end.row(i);
        let zu_row = kd.z_u.row(i);
        let wv_row = kd.w_v.row(i);

        for m in 0..k_end {
            let mut pred = 0.0;
            for q in 0..q_iv {
                pred += ziv_row[q] * pi_flat[q * k_end + m];
            }
            eps[m] = xend_row[m] - pred;
        }

        let mut xi_sq = 0.0;
        for r in 0..k_end {
            let mut sum = eps[r];
            for (c, &xc) in xi.iter().enumerate().take(r) {
                sum -= l_mat.get(r, c) * xc;
            }
            let val = sum / l_mat.get(r, r);
            xi[r] = val;
            xi_sq += val * val;
        }

        let ll_rf = -0.5 * (k_end as f64) * ln_2pi - sum_log_diag - 0.5 * xi_sq;

        let mut xb = 0.0;
        for j in 0..k_x {
            xb += x_row[j] * beta[j];
        }
        let mut eta_eps = 0.0;
        for m in 0..k_end {
            eta_eps += eta[m] * eps[m];
        }
        let e = kd.y[i] - xb - eta_eps;

        let mut tau_u = 0.0;
        for j in 0..p_u {
            tau_u += zu_row[j] * gamma[j];
        }
        let mut tau_w = 0.0;
        for j in 0..p_v {
            tau_w += wv_row[j] * omega[j];
        }
        if tau_u.abs() > 60.0 || tau_w.abs() > 60.0 {
            return Err(SfError::NumericalError(
                "KK17 variance scale out of bounds".into(),
            ));
        }
        let su2 = tau_u.exp();
        let sw2 = tau_w.exp();
        let s2 = su2 + sw2;
        let inv_s2 = 1.0 / s2;
        let sig = s2.sqrt();
        let su = su2.sqrt();
        let sw = sw2.sqrt();
        let lam = su / sw;
        let a = -s * e * lam / sig;
        let (lp_a, m_a) = log_phi_and_mills(a);
        let e2 = e * e;

        let ll_sfa = -0.5 * ln_pi_over_2 - 0.5 * s2.ln() + lp_a - 0.5 * e2 * inv_s2;
        let li = ll_rf + ll_sfa;
        if !li.is_finite() {
            return Err(SfError::NumericalError("non-finite KK17 ll".into()));
        }
        total_ll += li;

        let d_e = -m_a * (s * lam / sig) - e * inv_s2;
        let d_tu =
            -0.5 * su2 * inv_s2 + m_a * (0.5 * a * sw2 * inv_s2) + 0.5 * e2 * su2 * inv_s2 * inv_s2;
        let d_tw = -0.5 * sw2 * inv_s2 - m_a * (0.5 * a * (su2 + 2.0 * sw2) * inv_s2)
            + 0.5 * e2 * sw2 * inv_s2 * inv_s2;

        for r in (0..k_end).rev() {
            let mut sum = xi[r];
            for (c, &oc) in omega_inv_eps.iter().enumerate().skip(r + 1) {
                sum -= l_mat.get(c, r) * oc;
            }
            omega_inv_eps[r] = sum / l_mat.get(r, r);
        }

        if let Some(ref mut sm) = obs_scores {
            row_g.fill(0.0);
            for j in 0..k_x {
                row_g[j] = -d_e * x_row[j];
            }
            for m in 0..k_end {
                row_g[off_eta + m] = -d_e * eps[m];
            }
            for j in 0..p_u {
                row_g[off_gamma + j] = d_tu * zu_row[j];
            }
            for j in 0..p_v {
                row_g[off_omega + j] = d_tw * wv_row[j];
            }
            for m in 0..k_end {
                let d_li_deps_m = -omega_inv_eps[m] - d_e * eta[m];
                for q in 0..q_iv {
                    row_g[off_pi + q * k_end + m] = -d_li_deps_m * ziv_row[q];
                }
            }
            let mut chol_idx = 0usize;
            for (r, &o_r) in omega_inv_eps.iter().enumerate() {
                for (c, &x_c) in xi.iter().enumerate().take(r + 1) {
                    let d_l = o_r * x_c;
                    if r == c {
                        row_g[off_chol + chol_idx] = -1.0 + l_mat.get(r, r) * d_l;
                    } else {
                        row_g[off_chol + chol_idx] = d_l;
                    }
                    chol_idx += 1;
                }
            }
            sm.row_mut(i).copy_from_slice(&row_g);
            for j in 0..d {
                grad[j] += row_g[j];
            }
        } else {
            for j in 0..k_x {
                grad[j] -= d_e * x_row[j];
            }
            for m in 0..k_end {
                grad[off_eta + m] -= d_e * eps[m];
            }
            for j in 0..p_u {
                grad[off_gamma + j] += d_tu * zu_row[j];
            }
            for j in 0..p_v {
                grad[off_omega + j] += d_tw * wv_row[j];
            }
            for m in 0..k_end {
                let d_li_deps_m = -omega_inv_eps[m] - d_e * eta[m];
                for q in 0..q_iv {
                    grad[off_pi + q * k_end + m] -= d_li_deps_m * ziv_row[q];
                }
            }
            let mut chol_idx = 0usize;
            for (r, &o_r) in omega_inv_eps.iter().enumerate() {
                for (c, &x_c) in xi.iter().enumerate().take(r + 1) {
                    let d_l = o_r * x_c;
                    if r == c {
                        grad[off_chol + chol_idx] += -1.0 + l_mat.get(r, r) * d_l;
                    } else {
                        grad[off_chol + chol_idx] += d_l;
                    }
                    chol_idx += 1;
                }
            }
        }
    }

    Ok((total_ll, grad))
}

fn eval_kk_ll_grad(kd: &KkData, theta: &[f64]) -> Result<(f64, Vec<f64>), SfError> {
    eval_kk_ll_grad_scores(kd, theta, None)
}

fn fit_karakaplan_kutlu(spec: &PanelSpec) -> Result<PanelFit, SfError> {
    let prep = prepare_panel(spec, false)?;
    let n = prep.n_obs;
    let x_end = spec.x_endog.as_ref().ok_or_else(|| {
        SfError::InvalidInput("KarakaplanKutlu2017 requires x_endog matrix".to_string())
    })?;
    let z_iv = spec.z_iv.as_ref().ok_or_else(|| {
        SfError::InvalidInput("KarakaplanKutlu2017 requires z_iv instrument matrix".to_string())
    })?;
    if x_end.rows != n || x_end.cols == 0 || x_end.data.iter().any(|v| !v.is_finite()) {
        return Err(SfError::InvalidInput(format!(
            "x_endog shape {}x{} incompatible with n={n} or contains non-finite values",
            x_end.rows, x_end.cols
        )));
    }
    if z_iv.rows != n || z_iv.cols < x_end.cols || z_iv.data.iter().any(|v| !v.is_finite()) {
        return Err(SfError::InvalidInput(format!(
            "z_iv shape {}x{} incompatible with n={n}, k_end={}, or contains non-finite values",
            z_iv.rows, z_iv.cols, x_end.cols
        )));
    }
    let z_u = match &spec.z_u {
        Some(m) => {
            if m.rows != n || m.cols == 0 || m.data.iter().any(|v| !v.is_finite()) {
                return Err(SfError::InvalidInput("invalid or non-finite z_u".into()));
            }
            m.clone()
        }
        None => DenseMatrix::from_vec(n, 1, vec![1.0; n])?,
    };
    let w_v = match &spec.w_v {
        Some(m) => {
            if m.rows != n || m.cols == 0 || m.data.iter().any(|v| !v.is_finite()) {
                return Err(SfError::InvalidInput("invalid or non-finite w_v".into()));
            }
            m.clone()
        }
        None => DenseMatrix::from_vec(n, 1, vec![1.0; n])?,
    };

    let kd = KkData {
        n,
        k_x: prep.k_x,
        k_end: x_end.cols,
        q_iv: z_iv.cols,
        p_u: z_u.cols,
        p_v: w_v.cols,
        s: prep.s,
        y: prep.y_all.clone(),
        x: prep.x_all.clone(),
        x_end: x_end.clone(),
        z_iv: z_iv.clone(),
        z_u,
        w_v,
    };

    // Two-step control-function warm start:
    // 1. Reduced form X_end = Z_iv * Pi + E
    let (pi0, eps0) = multi_ols_fit(&kd.z_iv, &kd.x_end)?;
    let cov_eps = eps0.transpose_mul(&eps0)?;
    let mut cov_scaled = DenseMatrix::zeros(kd.k_end, kd.k_end);
    for i in 0..kd.k_end * kd.k_end {
        cov_scaled.data[i] = cov_eps.data[i] / (n as f64);
    }
    let (l0, _) = cov_scaled.cholesky_with_ridge(1e-6)?;

    // 2. Augmented OLS y = X beta + eps0 * eta + w
    let mut x_aug = DenseMatrix::zeros(n, kd.k_x + kd.k_end);
    for r in 0..n {
        for c in 0..kd.k_x {
            x_aug.set(r, c, kd.x.get(r, c));
        }
        for c in 0..kd.k_end {
            x_aug.set(r, kd.k_x + c, eps0.get(r, c));
        }
    }
    let cf_ols = ols_fit(&x_aug, &kd.y)?;
    let ols_base = ols_fit(&kd.x, &kd.y)?;
    let skewness = ols_skewness_diagnostics(&cf_ols.residuals, kd.s);

    let n_pi = kd.q_iv * kd.k_end;
    let n_chol = kd.k_end * (kd.k_end + 1) / 2;
    let d = kd.k_x + kd.k_end + kd.p_u + kd.p_v + n_pi + n_chol;

    let mut chol_init = Vec::with_capacity(n_chol);
    for r in 0..kd.k_end {
        for c in 0..=r {
            if r == c {
                chol_init.push(l0.get(r, c).max(1e-4).ln());
            } else {
                chol_init.push(l0.get(r, c));
            }
        }
    }

    let base_var = cf_ols.sigma2.max(1e-4);
    let mut starts = Vec::new();
    for &share in &[0.55_f64, 0.25, 0.80] {
        let mut s_vec = vec![0.0; d];
        s_vec[..kd.k_x].copy_from_slice(&cf_ols.beta[..kd.k_x]);
        s_vec[kd.k_x..kd.k_x + kd.k_end].copy_from_slice(&cf_ols.beta[kd.k_x..]);
        s_vec[kd.k_x + kd.k_end] = (share * base_var).max(1e-5).ln();
        s_vec[kd.k_x + kd.k_end + kd.p_u] = ((1.0 - share) * base_var).max(1e-5).ln();
        let off_pi = kd.k_x + kd.k_end + kd.p_u + kd.p_v;
        s_vec[off_pi..off_pi + n_pi].copy_from_slice(&pi0.data);
        s_vec[off_pi + n_pi..].copy_from_slice(&chol_init);
        starts.push(s_vec);
    }

    let mut opts_bounded = spec.optim.clone();
    if opts_bounded.bounds.is_none() {
        let mut b = vec![(-1e6, 1e6); d];
        for bound in b.iter_mut().skip(kd.k_x + kd.k_end).take(kd.p_u + kd.p_v) {
            *bound = (-28.0, 24.0);
        }
        opts_bounded.bounds = Some(b);
    }

    let opt = multi_start_maximize(&starts, &opts_bounded, |th| {
        let (ll, g) = eval_kk_ll_grad(&kd, th)?;
        Ok((-ll, g.into_iter().map(|v| -v).collect()))
    })?;

    let theta = opt.params;
    let (oim_cov, oim_se, oim_repaired) = hessian_covariance(&theta, |th| {
        let (_, g) = eval_kk_ll_grad(&kd, th)?;
        Ok(g.into_iter().map(|v| -v).collect())
    })?;
    let (vcov, se_all, vce_repaired) = if spec.vce == VceType::Oim {
        (oim_cov, oim_se, false)
    } else {
        let mut scores = DenseMatrix::zeros(n, d);
        let _ = eval_kk_ll_grad_scores(&kd, &theta, Some(&mut scores))?;
        let cl_opt = if spec.vce == VceType::Cluster {
            Some(prep.ids_all.as_slice())
        } else {
            None
        };
        apply_vce(&oim_cov, &scores, spec.vce, cl_opt)?
    };
    let hessian_repaired = oim_repaired || vce_repaired;

    let beta = theta[..kd.k_x].to_vec();
    let beta_se = se_all[..kd.k_x].to_vec();
    let eta_endog = theta[kd.k_x..kd.k_x + kd.k_end].to_vec();
    let eta_endog_se = se_all[kd.k_x..kd.k_x + kd.k_end].to_vec();
    let gamma = &theta[kd.k_x + kd.k_end..kd.k_x + kd.k_end + kd.p_u];
    let omega = &theta[kd.k_x + kd.k_end + kd.p_u..kd.k_x + kd.k_end + kd.p_u + kd.p_v];
    let off_pi = kd.k_x + kd.k_end + kd.p_u + kd.p_v;
    let pi_flat = &theta[off_pi..off_pi + n_pi];

    // Endogeneity Wald test H0: eta_endog = 0
    let mut v_eta = DenseMatrix::zeros(kd.k_end, kd.k_end);
    for r in 0..kd.k_end {
        for c in 0..kd.k_end {
            v_eta.set(r, c, vcov.get(kd.k_x + r, kd.k_x + c));
        }
    }
    let (v_eta_inv, _) = v_eta.robust_spd_inv()?;
    let tmp = v_eta_inv.matvec(&eta_endog)?;
    let wald_stat = eta_endog
        .iter()
        .zip(tmp.iter())
        .map(|(a, b)| a * b)
        .sum::<f64>()
        .max(0.0);
    let wald_p = chi2_sf(wald_stat, kd.k_end);

    let mut efficiency = Vec::with_capacity(n);
    let mut sum_su = 0.0;
    let mut sum_sw = 0.0;
    for i in 0..n {
        let mut eps_eta = 0.0;
        for m in 0..kd.k_end {
            let mut pred = 0.0;
            for q in 0..kd.q_iv {
                pred += kd.z_iv.get(i, q) * pi_flat[q * kd.k_end + m];
            }
            eps_eta += eta_endog[m] * (kd.x_end.get(i, m) - pred);
        }
        let mut xb = 0.0;
        for (j, &bj) in beta.iter().enumerate() {
            xb += kd.x.get(i, j) * bj;
        }
        let e = kd.y[i] - xb - eps_eta;
        let mut tu = 0.0;
        for (j, &gj) in gamma.iter().enumerate() {
            tu += kd.z_u.get(i, j) * gj;
        }
        let mut tw = 0.0;
        for (j, &oj) in omega.iter().enumerate() {
            tw += kd.w_v.get(i, j) * oj;
        }
        let su2 = tu.exp();
        let sw2 = tw.exp();
        let su = su2.sqrt();
        let sw = sw2.sqrt();
        sum_su += su;
        sum_sw += sw;
        let s2 = su2 + sw2;
        efficiency.push(score_from_cond_trunc_norm(
            -kd.s * e * su2 / s2,
            (su * sw) / s2.sqrt(),
            spec.alpha,
        )?);
    }

    let sigma_u = sum_su / (n as f64);
    let sigma_v = sum_sw / (n as f64);
    let overall_efficiency: Vec<f64> = efficiency.iter().map(|e| e.bc88_eff).collect();
    let efficiency_summary = summarize_scores(&efficiency);
    let lr_stat_vs_ols = (2.0 * (opt.log_lik - ols_base.log_lik)).max(0.0);
    let k_p = theta.len() as f64;
    let (wald_chi2, wald_df) = wald_joint_slopes(&kd.x, &beta, &vcov)?;
    let wald_p_value = chi2_sf(wald_chi2, wald_df);

    Ok(PanelFit {
        model: spec.model,
        frontier: spec.frontier,
        n_obs: prep.n_obs,
        n_panels: prep.n_panels,
        beta,
        beta_se,
        sigma_u,
        sigma_v,
        lambda: sigma_u / sigma_v.max(1e-15),
        sigma_alpha: None,
        sigma_eta: None,
        mu: None,
        eta: None,
        firm_effects: Vec::new(),
        kk_eta_endog: eta_endog,
        kk_eta_endog_se: eta_endog_se,
        kk_endogeneity_wald: Some(wald_stat),
        kk_endogeneity_p: Some(wald_p),
        log_lik: opt.log_lik,
        ols_log_lik: ols_base.log_lik,
        lr_stat_vs_ols,
        lr_p_value: mixed_chi2_p_value(lr_stat_vs_ols),
        aic: -2.0 * opt.log_lik + 2.0 * k_p,
        bic: -2.0 * opt.log_lik + k_p * (n as f64).ln(),
        skewness,
        theta,
        vcov,
        efficiency,
        persistent_efficiency: Vec::new(),
        overall_efficiency,
        efficiency_summary,
        converged: opt.converged,
        grad_inf_norm: opt.grad_inf_norm,
        iterations: opt.iterations,
        hessian_repaired,
        vce: spec.vce,
        wald_chi2,
        wald_df,
        wald_p_value,
        n_singletons_dropped: prep.n_singletons_dropped,
    })
}

/// Pre-grouped panel evaluator caching panel offsets, quadrature nodes, and Halton QMC draws
/// for repeated zero-setup log-likelihood and gradient evaluations.
pub struct PanelEvaluator {
    model: PanelModel,
    prep: PreparedPanel,
    gh_nodes: Vec<f64>,
    gh_weights: Vec<f64>,
    draws: Vec<f64>,
    draws2: Vec<f64>,
    n_draws: usize,
}

impl PanelEvaluator {
    /// Prepares panel groups and QMC/quadrature draws once for repeated evaluation.
    pub fn new(spec: &PanelSpec) -> Result<Self, SfError> {
        let require_t2 = matches!(
            spec.model,
            PanelModel::TfeChenSchmidtWang2014
                | PanelModel::TfeDummy
                | PanelModel::KlhFourComponent
        );
        let prep = prepare_panel(spec, require_t2)?;
        let (gh_nodes, gh_weights) = if spec.model == PanelModel::TfeChenSchmidtWang2014 {
            gauss_hermite(25)?
        } else {
            (Vec::new(), Vec::new())
        };
        let (draws, draws2, n_draws) = match spec.model {
            PanelModel::TreHalton => {
                let nd = spec.n_draws.max(20);
                let d1 = halton_normal_draws(prep.n_panels, nd, 1, spec.halton_skip)?;
                (d1, Vec::new(), nd)
            }
            PanelModel::KlhFourComponent => {
                let nd = spec.n_draws.max(40);
                let u = halton_uniform_draws(prep.n_panels, nd, 2, spec.halton_skip)?;
                let mut z1 = Vec::with_capacity(prep.n_panels * nd);
                let mut z2 = Vec::with_capacity(prep.n_panels * nd);
                for idx in 0..(prep.n_panels * nd) {
                    z1.push(inv_norm_cdf(u[2 * idx])?);
                    z2.push(inv_norm_cdf(
                        (0.5 + 0.5 * u[2 * idx + 1]).clamp(0.5 + 1e-12, 1.0 - 1e-12),
                    )?);
                }
                (z1, z2, nd)
            }
            _ => (Vec::new(), Vec::new(), 0),
        };
        Ok(Self {
            model: spec.model,
            prep,
            gh_nodes,
            gh_weights,
            draws,
            draws2,
            n_draws,
        })
    }

    /// Evaluates `(log_lik, grad)` at `theta` reusing cached panel structures and draws.
    pub fn eval_ll_grad(&self, theta: &[f64]) -> Result<(f64, Vec<f64>), SfError> {
        if theta.iter().any(|v| !v.is_finite()) {
            return Err(SfError::InvalidInput(
                "theta contains non-finite values".into(),
            ));
        }
        match self.model {
            PanelModel::PittLeeHalfNormal => {
                eval_bc92_pitt_lee_ll_grad(&self.prep, theta, false, false)
            }
            PanelModel::PittLeeTruncNormal => {
                eval_bc92_pitt_lee_ll_grad(&self.prep, theta, true, false)
            }
            PanelModel::BatteseCoelli92 => {
                eval_bc92_pitt_lee_ll_grad(&self.prep, theta, true, true)
            }
            PanelModel::BatteseCoelli92HalfNormal => {
                eval_bc92_pitt_lee_ll_grad(&self.prep, theta, false, true)
            }
            PanelModel::TfeChenSchmidtWang2014 => {
                eval_csw2014_ll_grad(&self.prep, theta, &self.gh_nodes, &self.gh_weights)
            }
            PanelModel::TfeDummy => {
                let (ll, g, _) = eval_tfe_dummy_ll_grad(&self.prep, theta)?;
                Ok((ll, g))
            }
            PanelModel::TreHalton => {
                eval_tre_halton_ll_grad(&self.prep, theta, &self.draws, self.n_draws)
            }
            PanelModel::KlhFourComponent => {
                eval_klh_joint_ll_grad(&self.prep, theta, &self.draws, &self.draws2, self.n_draws)
            }
            PanelModel::KarakaplanKutlu2017 => Err(SfError::InvalidInput(
                "PanelEvaluator does not support KK17; use panel_loglik_and_grad".into(),
            )),
        }
    }
}

/// Evaluates panel log-likelihood and analytical gradient at an arbitrary parameter vector `theta`
/// (useful for external verification against Python/SciPy numerical derivatives).
pub fn panel_loglik_and_grad(spec: &PanelSpec, theta: &[f64]) -> Result<(f64, Vec<f64>), SfError> {
    if theta.iter().any(|v| !v.is_finite()) {
        return Err(SfError::InvalidInput(
            "theta contains non-finite values".into(),
        ));
    }
    match spec.model {
        PanelModel::PittLeeHalfNormal => {
            let prep = prepare_panel(spec, false)?;
            eval_bc92_pitt_lee_ll_grad(&prep, theta, false, false)
        }
        PanelModel::PittLeeTruncNormal => {
            let prep = prepare_panel(spec, false)?;
            eval_bc92_pitt_lee_ll_grad(&prep, theta, true, false)
        }
        PanelModel::BatteseCoelli92 => {
            let prep = prepare_panel(spec, false)?;
            eval_bc92_pitt_lee_ll_grad(&prep, theta, true, true)
        }
        PanelModel::BatteseCoelli92HalfNormal => {
            let prep = prepare_panel(spec, false)?;
            eval_bc92_pitt_lee_ll_grad(&prep, theta, false, true)
        }
        PanelModel::TfeChenSchmidtWang2014 => {
            let prep = prepare_panel(spec, true)?;
            let (gh_nodes, gh_weights) = gauss_hermite(25)?;
            eval_csw2014_ll_grad(&prep, theta, &gh_nodes, &gh_weights)
        }
        PanelModel::TfeDummy => {
            let prep = prepare_panel(spec, true)?;
            let (ll, g, _) = eval_tfe_dummy_ll_grad(&prep, theta)?;
            Ok((ll, g))
        }
        PanelModel::TreHalton => {
            let prep = prepare_panel(spec, false)?;
            let n_draws = spec.n_draws.max(20);
            let draws = halton_normal_draws(prep.n_panels, n_draws, 1, spec.halton_skip)?;
            eval_tre_halton_ll_grad(&prep, theta, &draws, n_draws)
        }
        PanelModel::KlhFourComponent => {
            let prep = prepare_panel(spec, true)?;
            let n_draws = spec.n_draws.max(40);
            let u_draws = halton_uniform_draws(prep.n_panels, n_draws, 2, spec.halton_skip)?;
            let mut z_mu = Vec::with_capacity(prep.n_panels * n_draws);
            let mut z_eta = Vec::with_capacity(prep.n_panels * n_draws);
            for idx in 0..(prep.n_panels * n_draws) {
                z_mu.push(inv_norm_cdf(u_draws[2 * idx])?);
                z_eta.push(inv_norm_cdf(
                    (0.5 + 0.5 * u_draws[2 * idx + 1]).clamp(0.5 + 1e-12, 1.0 - 1e-12),
                )?);
            }
            eval_klh_joint_ll_grad(&prep, theta, &z_mu, &z_eta, n_draws)
        }
        PanelModel::KarakaplanKutlu2017 => {
            let prep = prepare_panel(spec, false)?;
            let n = prep.n_obs;
            let x_end = spec.x_endog.as_ref().ok_or_else(|| {
                SfError::InvalidInput("KarakaplanKutlu2017 requires x_endog".into())
            })?;
            let z_iv = spec
                .z_iv
                .as_ref()
                .ok_or_else(|| SfError::InvalidInput("KarakaplanKutlu2017 requires z_iv".into()))?;
            if x_end.rows != n || x_end.cols == 0 || x_end.data.iter().any(|v| !v.is_finite()) {
                return Err(SfError::InvalidInput(
                    "invalid or non-finite x_endog".into(),
                ));
            }
            if z_iv.rows != n || z_iv.cols < x_end.cols || z_iv.data.iter().any(|v| !v.is_finite())
            {
                return Err(SfError::InvalidInput("invalid or non-finite z_iv".into()));
            }
            let z_u = match &spec.z_u {
                Some(m) => {
                    if m.rows != n || m.cols == 0 || m.data.iter().any(|v| !v.is_finite()) {
                        return Err(SfError::InvalidInput("invalid or non-finite z_u".into()));
                    }
                    m.clone()
                }
                None => DenseMatrix::from_vec(n, 1, vec![1.0; n])?,
            };
            let w_v = match &spec.w_v {
                Some(m) => {
                    if m.rows != n || m.cols == 0 || m.data.iter().any(|v| !v.is_finite()) {
                        return Err(SfError::InvalidInput("invalid or non-finite w_v".into()));
                    }
                    m.clone()
                }
                None => DenseMatrix::from_vec(n, 1, vec![1.0; n])?,
            };
            let kd = KkData {
                n,
                k_x: prep.k_x,
                k_end: x_end.cols,
                q_iv: z_iv.cols,
                p_u: z_u.cols,
                p_v: w_v.cols,
                s: prep.s,
                y: prep.y_all,
                x: prep.x_all,
                x_end: x_end.clone(),
                z_iv: z_iv.clone(),
                z_u,
                w_v,
            };
            eval_kk_ll_grad(&kd, theta)
        }
    }
}

/// Estimates a panel Stochastic Frontier model.
pub fn fit_panel(spec: &PanelSpec) -> Result<PanelFit, SfError> {
    match spec.model {
        PanelModel::PittLeeHalfNormal
        | PanelModel::PittLeeTruncNormal
        | PanelModel::BatteseCoelli92
        | PanelModel::BatteseCoelli92HalfNormal => fit_pitt_lee_or_bc92(spec),
        PanelModel::TfeChenSchmidtWang2014 => fit_tfe_csw2014(spec),
        PanelModel::TfeDummy => fit_tfe_dummy(spec),
        PanelModel::TreHalton => fit_tre_halton(spec),
        PanelModel::KlhFourComponent => fit_klh_four_component(spec),
        PanelModel::KarakaplanKutlu2017 => fit_karakaplan_kutlu(spec),
    }
}
