use std::f64::consts::PI;
use std::thread;

use crate::dist::{
    chi2_sf, inv_mills_with_derivs, log_phi_and_mills, mixed_chi2_p_value,
    ols_skewness_diagnostics, two_sided_norm_p, SkewnessDiagnostics,
};
use crate::efficiency::{
    score_from_cond_trunc_norm, summarize_scores, EfficiencyScore, EfficiencySummary,
};
use crate::error::SfError;
use crate::linalg::{ols_fit, pivoted_qr_reduce, wald_joint_slopes, DenseMatrix};
use crate::optim::{apply_vce, hessian_covariance, multi_start_maximize, OptimOptions, VceType};

/// Production (`y = x'b + v - u`) vs Cost (`y = x'b + v + u`) frontier specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrontierType {
    /// Production frontier: `y = x'b + v - u`, `u >= 0`.
    Production,
    /// Cost frontier: `y = x'b + v + u`, `u >= 0`.
    Cost,
}

impl FrontierType {
    /// Sign multiplier `s`: `+1.0` for production, `-1.0` for cost.
    #[inline]
    pub fn sign(self) -> f64 {
        match self {
            Self::Production => 1.0,
            Self::Cost => -1.0,
        }
    }

    /// Canonical lowercase label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Production => "production",
            Self::Cost => "cost",
        }
    }
}

/// Inefficiency distribution for cross-sectional SFA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrossSectionDist {
    /// Half-normal `u ~ N+(0, sigma_u^2)` (Aigner-Lovell-Schmidt 1977; heteroskedastic Caudill-Ford-Gropper 1995).
    HalfNormal,
    /// Exponential `u ~ Exp(sigma_u)` (Meeusen-van den Broeck 1977).
    Exponential,
    /// Truncated-normal `u ~ N+(mu_i, sigma_{u,i}^2)` (Stevenson 1980, Battese-Coelli 1995, Wang 2002).
    TruncatedNormal,
}

impl CrossSectionDist {
    /// Canonical lowercase label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HalfNormal => "half_normal",
            Self::Exponential => "exponential",
            Self::TruncatedNormal => "truncated_normal",
        }
    }
}

/// Specification for a cross-sectional Stochastic Frontier model.
#[derive(Debug, Clone)]
pub struct CrossSectionSpec {
    /// Outcome vector `y` of length `N`.
    pub y: Vec<f64>,
    /// Frontier design matrix `X` (`N x K`).
    pub x: DenseMatrix,
    /// Optional design matrix `Z_mu` (`N x P_mu`) for truncated-normal mean `mu_i = z_{mu,i}' delta`.
    /// If `None` for `TruncatedNormal`, uses a constant intercept column `[1, ..., 1]` (Stevenson 1980).
    pub z_mu: Option<DenseMatrix>,
    /// Optional design matrix `Z_u` (`N x P_u`) for log-variance `ln(sigma_{u,i}^2) = z_{u,i}' gamma`.
    /// If `None`, uses a constant intercept column `[1, ..., 1]`.
    pub z_u: Option<DenseMatrix>,
    /// Optional design matrix `W_v` (`N x P_v`) for noise log-variance `ln(sigma_{v,i}^2) = w_i' omega`.
    /// If `None`, uses a constant intercept column `[1, ..., 1]`.
    pub w_v: Option<DenseMatrix>,
    /// Production or Cost frontier.
    pub frontier: FrontierType,
    /// Inefficiency distribution.
    pub dist: CrossSectionDist,
    /// Confidence level alpha for Horrace-Schmidt (1996) CIs (default `0.05` -> 95% CI).
    pub alpha: f64,
    /// Optional covariate names for frontier `X`.
    pub x_names: Option<Vec<String>>,
    /// Optional covariate names for `Z_mu`.
    pub z_mu_names: Option<Vec<String>>,
    /// Optional covariate names for `Z_u`.
    pub z_u_names: Option<Vec<String>>,
    /// Optional covariate names for `W_v`.
    pub w_v_names: Option<Vec<String>>,
    /// Variance-covariance estimator (`Oim`, `Opg`, `Robust`, or `Cluster`).
    pub vce: VceType,
    /// Optional cluster identifiers (length `N`) when `vce == VceType::Cluster`.
    pub clusters: Option<Vec<usize>>,
    /// If `true`, automatically drops rank-deficient columns of `X` via pivoted QR before fitting.
    pub drop_collinear: bool,
    /// Optional optimizer overrides.
    pub optim: OptimOptions,
}

impl CrossSectionSpec {
    /// Creates a minimal homoskedastic specification.
    pub fn new(
        y: Vec<f64>,
        x: DenseMatrix,
        frontier: FrontierType,
        dist: CrossSectionDist,
    ) -> Self {
        Self {
            y,
            x,
            z_mu: None,
            z_u: None,
            w_v: None,
            frontier,
            dist,
            alpha: 0.05,
            x_names: None,
            z_mu_names: None,
            z_u_names: None,
            w_v_names: None,
            vce: VceType::Oim,
            clusters: None,
            drop_collinear: false,
            optim: OptimOptions::default(),
        }
    }
}

/// Wang (2002) non-monotonic marginal effect for one inefficiency determinant `z_k`.
#[derive(Debug, Clone, PartialEq)]
pub struct WangMarginalEffect {
    /// Covariate name.
    pub name: String,
    /// Observation-level marginal effects `d E[u_i] / d z_{ik}`.
    pub obs_mean_effects: Vec<f64>,
    /// Observation-level variance marginal effects `d V[u_i] / d z_{ik}`.
    pub obs_var_effects: Vec<f64>,
    /// Average Marginal Effect (AME) on `E[u]`.
    pub ame_mean: f64,
    /// Delta-method standard error of `ame_mean`.
    pub ame_mean_se: f64,
    /// z-statistic `ame_mean / ame_mean_se`.
    pub ame_mean_z: f64,
    /// Two-sided p-value for `ame_mean`.
    pub ame_mean_p: f64,
    /// Average Marginal Effect (AME) on `V[u]`.
    pub ame_var: f64,
    /// Delta-method standard error of `ame_var`.
    pub ame_var_se: f64,
    /// Marginal Effect evaluated at sample means (MEM) on `E[u]`.
    pub mem_mean: f64,
    /// Delta-method standard error of `mem_mean`.
    pub mem_mean_se: f64,
    /// `true` if `obs_mean_effects` changes sign across sample observations (non-monotonicity).
    pub is_non_monotonic: bool,
}

/// Full estimation output for a cross-sectional SFA model.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossSectionFit {
    /// Frontier type (`Production` or `Cost`).
    pub frontier: FrontierType,
    /// Inefficiency distribution.
    pub dist: CrossSectionDist,
    /// Number of observations.
    pub n_obs: usize,
    /// Frontier slope coefficients `beta`.
    pub beta: Vec<f64>,
    /// Standard errors for `beta`.
    pub beta_se: Vec<f64>,
    /// Truncated-normal mean equation coefficients `delta` (empty unless `TruncatedNormal`).
    pub delta: Vec<f64>,
    /// Standard errors for `delta`.
    pub delta_se: Vec<f64>,
    /// Inefficiency log-variance coefficients `gamma` (`ln(sigma_u^2) = z_u' gamma`).
    pub gamma: Vec<f64>,
    /// Standard errors for `gamma`.
    pub gamma_se: Vec<f64>,
    /// Noise log-variance coefficients `omega` (`ln(sigma_v^2) = w_v' omega`).
    pub omega: Vec<f64>,
    /// Standard errors for `omega`.
    pub omega_se: Vec<f64>,
    /// Full parameter vector `theta = [beta, delta, gamma, omega]`.
    pub theta: Vec<f64>,
    /// Asymptotic covariance matrix `V(theta)`.
    pub vcov: DenseMatrix,
    /// Average or scalar `sigma_u`.
    pub sigma_u: f64,
    /// Average or scalar `sigma_v`.
    pub sigma_v: f64,
    /// Average or scalar `lambda = sigma_u / sigma_v`.
    pub lambda: f64,
    /// Total variance `sigma^2 = sigma_u^2 + sigma_v^2`.
    pub sigma2: f64,
    /// Variance share `gamma_share = sigma_u^2 / sigma^2`.
    pub gamma_share: f64,
    /// Maximized SFA log-likelihood.
    pub log_lik: f64,
    /// OLS Gaussian log-likelihood (under `H0: sigma_u = 0`).
    pub ols_log_lik: f64,
    /// Likelihood-ratio test statistic `2 * (ll_sfa - ll_ols)`.
    pub lr_stat_vs_ols: f64,
    /// Mixed chi-squared (`0.5 * chi2(1)`) p-value for `lr_stat_vs_ols`.
    pub lr_p_value: f64,
    /// AIC (`-2 * ll + 2 * k_params`).
    pub aic: f64,
    /// BIC (`-2 * ll + k_params * ln(N)`).
    pub bic: f64,
    /// OLS residual skewness diagnostics.
    pub skewness: SkewnessDiagnostics,
    /// Per-observation JLMS, BC88, and Horrace-Schmidt (1996) efficiency scores.
    pub efficiency: Vec<EfficiencyScore>,
    /// Summary of efficiency scores.
    pub efficiency_summary: EfficiencySummary,
    /// Wang (2002) marginal effects for `TruncatedNormal` (and heteroskedastic `HalfNormal`/`Exponential` determinants).
    pub marginal_effects: Vec<WangMarginalEffect>,
    /// Optimizer convergence flag.
    pub converged: bool,
    /// Gradient infinity norm at optimum.
    pub grad_inf_norm: f64,
    /// Total optimizer iterations across multi-start runs.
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
    /// Original 0-based `X` column indices dropped for rank deficiency (empty if full rank).
    pub dropped_x_cols: Vec<usize>,
}

#[derive(Debug, Clone)]
struct PreparedCrossSection {
    n: usize,
    k_x: usize,
    p_mu: usize,
    p_u: usize,
    p_v: usize,
    homosk_u: bool,
    homosk_v: bool,
    s: f64,
    dist: CrossSectionDist,
    y: Vec<f64>,
    x: DenseMatrix,
    z_mu: DenseMatrix,
    z_u: DenseMatrix,
    w_v: DenseMatrix,
    dropped_x_cols: Vec<usize>,
}

fn validate_design(
    mat_opt: Option<&DenseMatrix>,
    n: usize,
    label: &str,
) -> Result<DenseMatrix, SfError> {
    match mat_opt {
        Some(m) => {
            if m.rows != n || m.cols == 0 {
                return Err(SfError::InvalidInput(format!(
                    "{label} shape {}x{} incompatible with n={n}",
                    m.rows, m.cols
                )));
            }
            if m.data.iter().any(|v| !v.is_finite()) {
                return Err(SfError::InvalidInput(format!(
                    "{label} contains non-finite values"
                )));
            }
            Ok(m.clone())
        }
        None => Ok(DenseMatrix::from_vec(n, 1, vec![1.0; n])?),
    }
}

/// Pre-validated cross-sectional evaluator holding prepared matrices for repeated
/// zero-allocation log-likelihood and gradient evaluations.
pub struct CrossSectionEvaluator {
    prep: PreparedCrossSection,
}

impl CrossSectionEvaluator {
    /// Prepares a cross-sectional specification once for repeated evaluation.
    pub fn new(spec: &CrossSectionSpec) -> Result<Self, SfError> {
        Ok(Self {
            prep: prepare_cross_section(spec)?,
        })
    }

    /// Evaluates `(log_lik, grad)` at `theta` without re-cloning design matrices.
    pub fn eval_ll_grad(&self, theta: &[f64]) -> Result<(f64, Vec<f64>), SfError> {
        let d = self.prep.k_x + self.prep.p_mu + self.prep.p_u + self.prep.p_v;
        if theta.len() != d || theta.iter().any(|v| !v.is_finite()) {
            return Err(SfError::InvalidInput("invalid theta vector".into()));
        }
        eval_prepared_ll_grad(&self.prep, theta)
    }
}

/// Evaluates cross-sectional log-likelihood and analytical gradient wrt `theta = [beta, delta, gamma, omega]`.
pub fn cross_section_loglik_and_grad(
    spec: &CrossSectionSpec,
    theta: &[f64],
) -> Result<(f64, Vec<f64>), SfError> {
    if theta.iter().any(|v| !v.is_finite()) {
        return Err(SfError::InvalidInput(
            "theta contains non-finite values".into(),
        ));
    }
    let prep = prepare_cross_section(spec)?;
    let d = prep.k_x + prep.p_mu + prep.p_u + prep.p_v;
    if theta.len() != d {
        return Err(SfError::InvalidInput(format!(
            "theta length {} != expected {d}",
            theta.len()
        )));
    }
    eval_prepared_ll_grad(&prep, theta)
}

fn prepare_cross_section(spec: &CrossSectionSpec) -> Result<PreparedCrossSection, SfError> {
    let n = spec.y.len();
    if n < 4 {
        return Err(SfError::InvalidInput(format!(
            "cross-sectional SFA requires at least 4 observations, got {n}"
        )));
    }
    if spec.y.iter().any(|v| !v.is_finite()) {
        return Err(SfError::InvalidInput("y contains non-finite values".into()));
    }
    if spec.x.rows != n || spec.x.cols == 0 {
        return Err(SfError::InvalidInput(format!(
            "X shape {}x{} incompatible with n={n}",
            spec.x.rows, spec.x.cols
        )));
    }
    if spec.x.data.iter().any(|v| !v.is_finite()) {
        return Err(SfError::InvalidInput("X contains non-finite values".into()));
    }
    if !spec.alpha.is_finite() || spec.alpha <= 0.0 || spec.alpha >= 1.0 {
        return Err(SfError::InvalidInput(format!(
            "alpha must be in (0, 1), got {}",
            spec.alpha
        )));
    }
    let (x_mat, dropped_x_cols) = if spec.drop_collinear {
        let (red, _kept, dropped) = pivoted_qr_reduce(&spec.x, 1e-10)?;
        (red, dropped)
    } else {
        (spec.x.clone(), Vec::new())
    };
    let z_mu = match spec.dist {
        CrossSectionDist::TruncatedNormal => validate_design(spec.z_mu.as_ref(), n, "z_mu")?,
        CrossSectionDist::HalfNormal | CrossSectionDist::Exponential => DenseMatrix::zeros(n, 0),
    };
    let z_u = validate_design(spec.z_u.as_ref(), n, "z_u")?;
    let w_v = validate_design(spec.w_v.as_ref(), n, "w_v")?;
    let homosk_u = z_u.cols == 1 && z_u.data.iter().all(|&v| (v - 1.0).abs() < 1e-15);
    let homosk_v = w_v.cols == 1 && w_v.data.iter().all(|&v| (v - 1.0).abs() < 1e-15);
    Ok(PreparedCrossSection {
        n,
        k_x: x_mat.cols,
        p_mu: z_mu.cols,
        p_u: z_u.cols,
        p_v: w_v.cols,
        homosk_u,
        homosk_v,
        s: spec.frontier.sign(),
        dist: spec.dist,
        y: spec.y.clone(),
        x: x_mat,
        z_mu,
        z_u,
        w_v,
        dropped_x_cols,
    })
}

fn eval_slice_ll_grad(
    prep: &PreparedCrossSection,
    theta: &[f64],
    start: usize,
    end: usize,
) -> Result<(f64, Vec<f64>), SfError> {
    let k_x = prep.k_x;
    let p_mu = prep.p_mu;
    let p_u = prep.p_u;
    let p_v = prep.p_v;
    let d = k_x + p_mu + p_u + p_v;

    let beta = &theta[..k_x];
    let delta = &theta[k_x..k_x + p_mu];
    let gamma = &theta[k_x + p_mu..k_x + p_mu + p_u];
    let omega = &theta[k_x + p_mu + p_u..];

    let mut ll = 0.0;
    let mut grad = vec![0.0; d];
    let ln_pi_over_2 = (0.5 * PI).ln();
    let ln_2pi = (2.0 * PI).ln();
    let s = prep.s;

    // Hoist scalar variance terms outside the observation loop when homoskedastic.
    let homosk_both = prep.homosk_u && prep.homosk_v;
    let (h_su2, h_sv2, h_su, h_sv, _h_s2, h_sig, h_lam, h_ln_s2, h_inv_s2, h_inv_s2_sq) =
        if homosk_both {
            let tu = gamma[0];
            let tv = omega[0];
            if tu.abs() > 60.0 || tv.abs() > 60.0 {
                return Err(SfError::NumericalError(
                    "variance log-scale exceeded +-60".to_string(),
                ));
            }
            let su2 = tu.exp();
            let sv2 = tv.exp();
            let su = su2.sqrt();
            let sv = sv2.sqrt();
            let s2 = su2 + sv2;
            let sig = s2.sqrt();
            let inv_s2 = 1.0 / s2;
            (
                su2,
                sv2,
                su,
                sv,
                s2,
                sig,
                su / sv,
                s2.ln(),
                inv_s2,
                inv_s2 * inv_s2,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };

    // Fast path for homoskedastic HalfNormal & Exponential (avoids per-obs exp/sqrt/ln)
    if homosk_both && prep.dist == CrossSectionDist::HalfNormal {
        let c_const = -0.5 * ln_pi_over_2 - 0.5 * h_ln_s2;
        let c_a = -s * h_lam / h_sig;
        let c_de = s * h_lam / h_sig;
        let c_tu_0 = -0.5 * h_su2 * h_inv_s2;
        let c_tu_m = 0.5 * h_sv2 * h_inv_s2;
        let c_tu_e2 = 0.5 * h_su2 * h_inv_s2_sq;
        let c_tv_0 = -0.5 * h_sv2 * h_inv_s2;
        let c_tv_m = -0.5 * (h_su2 + 2.0 * h_sv2) * h_inv_s2;
        let c_tv_e2 = 0.5 * h_sv2 * h_inv_s2_sq;
        let mut g_tu = 0.0;
        let mut g_tv = 0.0;

        for i in start..end {
            let x_row = prep.x.row(i);
            let mut xb = 0.0;
            for j in 0..k_x {
                xb += x_row[j] * beta[j];
            }
            let e = prep.y[i] - xb;
            let a = c_a * e;
            let (lp_a, m_a) = log_phi_and_mills(a);
            let e2 = e * e;
            let li = c_const + lp_a - 0.5 * e2 * h_inv_s2;
            if !li.is_finite() {
                return Err(SfError::NumericalError(
                    "non-finite cross-section log-likelihood contribution".to_string(),
                ));
            }
            ll += li;
            let d_e = -m_a * c_de - e * h_inv_s2;
            for j in 0..k_x {
                grad[j] -= d_e * x_row[j];
            }
            let ma_a = m_a * a;
            g_tu += c_tu_0 + ma_a * c_tu_m + e2 * c_tu_e2;
            g_tv += c_tv_0 + ma_a * c_tv_m + e2 * c_tv_e2;
        }
        grad[k_x] = g_tu;
        grad[k_x + 1] = g_tv;
        return Ok((ll, grad));
    }

    if homosk_both && prep.dist == CrossSectionDist::Exponential {
        let inv_su = 1.0 / h_su;
        let inv_sv = 1.0 / h_sv;
        let sv_over_su = h_sv * inv_su;
        let sv2_over_su2 = h_sv2 / h_su2;
        let c_const = -h_su.ln() + 0.5 * sv2_over_su2;
        let s_inv_su = s * inv_su;
        let s_inv_sv = s * inv_sv;
        let mut g_tu = 0.0;
        let mut g_tv = 0.0;

        for i in start..end {
            let x_row = prep.x.row(i);
            let mut xb = 0.0;
            for j in 0..k_x {
                xb += x_row[j] * beta[j];
            }
            let e = prep.y[i] - xb;
            let se_inv_sv = s_inv_sv * e;
            let se_inv_su = s_inv_su * e;
            let a = -se_inv_sv - sv_over_su;
            let (lp_a, m_a) = log_phi_and_mills(a);
            let li = c_const + se_inv_su + lp_a;
            if !li.is_finite() {
                return Err(SfError::NumericalError(
                    "non-finite cross-section log-likelihood contribution".to_string(),
                ));
            }
            ll += li;
            let d_e = s_inv_su - m_a * s_inv_sv;
            for j in 0..k_x {
                grad[j] -= d_e * x_row[j];
            }
            g_tu += -0.5 - 0.5 * sv2_over_su2 - 0.5 * se_inv_su + 0.5 * m_a * sv_over_su;
            g_tv += 0.5 * sv2_over_su2 + 0.5 * m_a * (se_inv_sv - sv_over_su);
        }
        grad[k_x] = g_tu;
        grad[k_x + 1] = g_tv;
        return Ok((ll, grad));
    }

    // General heteroskedastic / Truncated-Normal path using fused log_phi_and_mills
    let h_sv_only = if prep.homosk_v {
        let tv = omega[0];
        if tv.abs() > 60.0 {
            return Err(SfError::NumericalError(
                "variance log-scale exceeded +-60".to_string(),
            ));
        }
        let sv2 = tv.exp();
        Some((sv2, sv2.sqrt()))
    } else {
        None
    };

    for i in start..end {
        let x_row = prep.x.row(i);
        let mut xb = 0.0;
        for j in 0..k_x {
            xb += x_row[j] * beta[j];
        }
        let e = prep.y[i] - xb;

        let zu_row = prep.z_u.row(i);
        let (su2, su) = if homosk_both {
            (h_su2, h_su)
        } else {
            let mut tau_u = 0.0;
            for j in 0..p_u {
                tau_u += zu_row[j] * gamma[j];
            }
            if tau_u.abs() > 60.0 {
                return Err(SfError::NumericalError(
                    "variance log-scale exceeded +-60".to_string(),
                ));
            }
            let v = tau_u.exp();
            (v, v.sqrt())
        };
        let wv_row = prep.w_v.row(i);
        let (sv2, sv) = if let Some(pair) = h_sv_only {
            pair
        } else {
            let mut tau_v = 0.0;
            for j in 0..p_v {
                tau_v += wv_row[j] * omega[j];
            }
            if tau_v.abs() > 60.0 {
                return Err(SfError::NumericalError(
                    "variance log-scale exceeded +-60".to_string(),
                ));
            }
            let v = tau_v.exp();
            (v, v.sqrt())
        };

        let (li, d_e, d_mu, d_tu, d_tv) = match prep.dist {
            CrossSectionDist::HalfNormal => {
                let s2 = su2 + sv2;
                let inv_s2 = 1.0 / s2;
                let sig = s2.sqrt();
                let lam = su / sv;
                let a = -s * e * lam / sig;
                let (lp_a, m_a) = log_phi_and_mills(a);
                let e2 = e * e;
                let li = -0.5 * ln_pi_over_2 - 0.5 * s2.ln() + lp_a - 0.5 * e2 * inv_s2;
                let d_e = -m_a * (s * lam / sig) - e * inv_s2;
                let d_tu = -0.5 * su2 * inv_s2
                    + m_a * (0.5 * a * sv2 * inv_s2)
                    + 0.5 * e2 * su2 * inv_s2 * inv_s2;
                let d_tv = -0.5 * sv2 * inv_s2 - m_a * (0.5 * a * (su2 + 2.0 * sv2) * inv_s2)
                    + 0.5 * e2 * sv2 * inv_s2 * inv_s2;
                (li, d_e, 0.0, d_tu, d_tv)
            }
            CrossSectionDist::Exponential => {
                let inv_su = 1.0 / su;
                let inv_sv = 1.0 / sv;
                let sv_over_su = sv * inv_su;
                let sv2_over_su2 = sv2 / su2;
                let a = -s * e * inv_sv - sv_over_su;
                let (lp_a, m_a) = log_phi_and_mills(a);
                let li = -su.ln() + 0.5 * sv2_over_su2 + s * e * inv_su + lp_a;
                let d_e = s * inv_su - m_a * (s * inv_sv);
                let d_tu =
                    -0.5 - 0.5 * sv2_over_su2 - 0.5 * s * e * inv_su + 0.5 * m_a * sv_over_su;
                let d_tv = 0.5 * sv2_over_su2 + m_a * (0.5 * s * e * inv_sv - 0.5 * sv_over_su);
                (li, d_e, 0.0, d_tu, d_tv)
            }
            CrossSectionDist::TruncatedNormal => {
                let zmu_row = prep.z_mu.row(i);
                let mut mu = 0.0;
                for j in 0..p_mu {
                    mu += zmu_row[j] * delta[j];
                }
                let s2 = su2 + sv2;
                let inv_s2 = 1.0 / s2;
                let sig = s2.sqrt();
                let a1 = mu * sv / (su * sig);
                let a2 = s * e * su / (sv * sig);
                let a = a1 - a2;
                let b = mu / su;
                let (lp_a, m_a) = log_phi_and_mills(a);
                let (lp_b, m_b) = log_phi_and_mills(b);
                let d_comp = s * e + mu;
                let d_comp2 = d_comp * d_comp;

                let li = -0.5 * ln_2pi - 0.5 * s2.ln() - 0.5 * d_comp2 * inv_s2 + lp_a - lp_b;
                let d_e = -s * d_comp * inv_s2 - m_a * (s * su / (sv * sig));
                let d_mu = -d_comp * inv_s2 + m_a * (sv / (su * sig)) - m_b / su;

                let da_dtu = -0.5 * (a1 * (s2 + su2) + a2 * sv2) * inv_s2;
                let da_dtv = 0.5 * (a1 * su2 + a2 * (s2 + sv2)) * inv_s2;
                let d_tu = -0.5 * su2 * inv_s2
                    + 0.5 * d_comp2 * su2 * inv_s2 * inv_s2
                    + m_a * da_dtu
                    + 0.5 * m_b * b;
                let d_tv =
                    -0.5 * sv2 * inv_s2 + 0.5 * d_comp2 * sv2 * inv_s2 * inv_s2 + m_a * da_dtv;
                (li, d_e, d_mu, d_tu, d_tv)
            }
        };

        if !li.is_finite() {
            return Err(SfError::NumericalError(
                "non-finite cross-section log-likelihood contribution".to_string(),
            ));
        }
        ll += li;

        for j in 0..k_x {
            grad[j] -= d_e * x_row[j];
        }
        if p_mu > 0 {
            let zmu_row = prep.z_mu.row(i);
            for j in 0..p_mu {
                grad[k_x + j] += d_mu * zmu_row[j];
            }
        }
        for j in 0..p_u {
            grad[k_x + p_mu + j] += d_tu * zu_row[j];
        }
        for j in 0..p_v {
            grad[k_x + p_mu + p_u + j] += d_tv * wv_row[j];
        }
    }

    Ok((ll, grad))
}

/// Evaluates observation-level score matrix `S` (`N x d`), where row `i` is `d(ll_i)/d(theta)`.
fn eval_cross_section_obs_scores(
    prep: &PreparedCrossSection,
    theta: &[f64],
) -> Result<DenseMatrix, SfError> {
    let k_x = prep.k_x;
    let p_mu = prep.p_mu;
    let p_u = prep.p_u;
    let p_v = prep.p_v;
    let d = k_x + p_mu + p_u + p_v;
    let beta = &theta[..k_x];
    let delta = &theta[k_x..k_x + p_mu];
    let gamma = &theta[k_x + p_mu..k_x + p_mu + p_u];
    let omega = &theta[k_x + p_mu + p_u..];
    let s = prep.s;

    let mut scores = DenseMatrix::zeros(prep.n, d);
    for i in 0..prep.n {
        let x_row = prep.x.row(i);
        let mut xb = 0.0;
        for j in 0..k_x {
            xb += x_row[j] * beta[j];
        }
        let e = prep.y[i] - xb;

        let zu_row = prep.z_u.row(i);
        let mut tau_u = 0.0;
        for j in 0..p_u {
            tau_u += zu_row[j] * gamma[j];
        }
        let wv_row = prep.w_v.row(i);
        let mut tau_v = 0.0;
        for j in 0..p_v {
            tau_v += wv_row[j] * omega[j];
        }
        let su2 = tau_u.exp();
        let sv2 = tau_v.exp();
        let su = su2.sqrt();
        let sv = sv2.sqrt();

        let (d_e, d_mu, d_tu, d_tv) = match prep.dist {
            CrossSectionDist::HalfNormal => {
                let s2 = su2 + sv2;
                let inv_s2 = 1.0 / s2;
                let sig = s2.sqrt();
                let lam = su / sv;
                let a = -s * e * lam / sig;
                let (_, m_a) = log_phi_and_mills(a);
                let e2 = e * e;
                let d_e = -m_a * (s * lam / sig) - e * inv_s2;
                let d_tu = -0.5 * su2 * inv_s2
                    + m_a * (0.5 * a * sv2 * inv_s2)
                    + 0.5 * e2 * su2 * inv_s2 * inv_s2;
                let d_tv = -0.5 * sv2 * inv_s2 - m_a * (0.5 * a * (su2 + 2.0 * sv2) * inv_s2)
                    + 0.5 * e2 * sv2 * inv_s2 * inv_s2;
                (d_e, 0.0, d_tu, d_tv)
            }
            CrossSectionDist::Exponential => {
                let inv_su = 1.0 / su;
                let inv_sv = 1.0 / sv;
                let sv_over_su = sv * inv_su;
                let sv2_over_su2 = sv2 / su2;
                let a = -s * e * inv_sv - sv_over_su;
                let (_, m_a) = log_phi_and_mills(a);
                let d_e = s * inv_su - m_a * (s * inv_sv);
                let d_tu =
                    -0.5 - 0.5 * sv2_over_su2 - 0.5 * s * e * inv_su + 0.5 * m_a * sv_over_su;
                let d_tv = 0.5 * sv2_over_su2 + m_a * (0.5 * s * e * inv_sv - 0.5 * sv_over_su);
                (d_e, 0.0, d_tu, d_tv)
            }
            CrossSectionDist::TruncatedNormal => {
                let zmu_row = prep.z_mu.row(i);
                let mut mu = 0.0;
                for j in 0..p_mu {
                    mu += zmu_row[j] * delta[j];
                }
                let s2 = su2 + sv2;
                let inv_s2 = 1.0 / s2;
                let sig = s2.sqrt();
                let a1 = mu * sv / (su * sig);
                let a2 = s * e * su / (sv * sig);
                let a = a1 - a2;
                let b = mu / su;
                let (_, m_a) = log_phi_and_mills(a);
                let (_, m_b) = log_phi_and_mills(b);
                let d_comp = s * e + mu;
                let d_comp2 = d_comp * d_comp;
                let d_e = -s * d_comp * inv_s2 - m_a * (s * su / (sv * sig));
                let d_mu = -d_comp * inv_s2 + m_a * (sv / (su * sig)) - m_b / su;
                let da_dtu = -0.5 * (a1 * (s2 + su2) + a2 * sv2) * inv_s2;
                let da_dtv = 0.5 * (a1 * su2 + a2 * (s2 + sv2)) * inv_s2;
                let d_tu = -0.5 * su2 * inv_s2
                    + 0.5 * d_comp2 * su2 * inv_s2 * inv_s2
                    + m_a * da_dtu
                    + 0.5 * m_b * b;
                let d_tv =
                    -0.5 * sv2 * inv_s2 + 0.5 * d_comp2 * sv2 * inv_s2 * inv_s2 + m_a * da_dtv;
                (d_e, d_mu, d_tu, d_tv)
            }
        };

        let s_row = scores.row_mut(i);
        for j in 0..k_x {
            s_row[j] = -d_e * x_row[j];
        }
        if p_mu > 0 {
            let zmu_row = prep.z_mu.row(i);
            for j in 0..p_mu {
                s_row[k_x + j] = d_mu * zmu_row[j];
            }
        }
        for j in 0..p_u {
            s_row[k_x + p_mu + j] = d_tu * zu_row[j];
        }
        for j in 0..p_v {
            s_row[k_x + p_mu + p_u + j] = d_tv * wv_row[j];
        }
    }
    Ok(scores)
}

fn eval_prepared_ll_grad(
    prep: &PreparedCrossSection,
    theta: &[f64],
) -> Result<(f64, Vec<f64>), SfError> {
    let n = prep.n;
    let d = theta.len();
    if n < 4096 {
        return eval_slice_ll_grad(prep, theta, 0, n);
    }
    let workers = thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(8)
        .min(n / 2048)
        .max(1);
    if workers <= 1 {
        return eval_slice_ll_grad(prep, theta, 0, n);
    }
    let chunk = n.div_ceil(workers);
    let mut results: Vec<Result<(f64, Vec<f64>), SfError>> = Vec::with_capacity(workers);
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let start = w * chunk;
            let end = ((w + 1) * chunk).min(n);
            if start >= end {
                continue;
            }
            handles.push(scope.spawn(move || eval_slice_ll_grad(prep, theta, start, end)));
        }
        for h in handles {
            match h.join() {
                Ok(r) => results.push(r),
                Err(_) => results.push(Err(SfError::NumericalError(
                    "worker thread panicked".to_string(),
                ))),
            }
        }
    });
    let mut total_ll = 0.0;
    let mut total_grad = vec![0.0; d];
    for r in results {
        let (ll_part, g_part) = r?;
        total_ll += ll_part;
        for j in 0..d {
            total_grad[j] += g_part[j];
        }
    }
    Ok((total_ll, total_grad))
}

fn build_starts(
    prep: &PreparedCrossSection,
    beta_ols: &[f64],
    sigma2_ols: f64,
    skewness: &SkewnessDiagnostics,
) -> Vec<Vec<f64>> {
    let d = prep.k_x + prep.p_mu + prep.p_u + prep.p_v;
    let base_var = sigma2_ols.max(1e-4);

    // Method-of-moments estimate when skewness has expected sign (Coelli 1995 / Olson et al. 1980)
    let mut mom_candidates: Vec<(f64, f64)> = Vec::new();
    let m3_signed = -prep.s * skewness.skewness * base_var.powf(1.5);
    if prep.dist != CrossSectionDist::Exponential && m3_signed > 1e-6 {
        let pi_const = (2.0 / PI).sqrt() * (1.0 - 4.0 / PI);
        let su_cube = (m3_signed / pi_const.abs()).max(1e-9);
        let su2_mom = su_cube.powf(2.0 / 3.0).min(3.0 * base_var);
        let sv2_mom = (base_var - (1.0 - 2.0 / PI) * su2_mom).max(0.05 * base_var);
        mom_candidates.push((su2_mom, sv2_mom));
    }

    // Standard multi-start grid over variance shares gamma_share in {0.25, 0.55, 0.80}
    for &share in &[0.55_f64, 0.25, 0.82] {
        let su2 = (share * base_var).max(1e-5);
        let sv2 = ((1.0 - share) * base_var).max(1e-5);
        mom_candidates.push((su2, sv2));
    }

    let mut starts = Vec::new();
    for (idx, &(su2, sv2)) in mom_candidates.iter().enumerate() {
        let mut s_vec = vec![0.0; d];
        s_vec[..prep.k_x].copy_from_slice(beta_ols);
        // Shift intercept slightly by s * E[u] for HalfNormal/Exponential warm start
        let eu_shift = match prep.dist {
            CrossSectionDist::HalfNormal | CrossSectionDist::TruncatedNormal => {
                (2.0 / PI).sqrt() * su2.sqrt()
            }
            CrossSectionDist::Exponential => su2.sqrt(),
        };
        // Adjust column 0 if it looks like an intercept (near-constant 1s)
        let col0_is_intercept = (0..prep.n).all(|i| (prep.x.get(i, 0) - 1.0).abs() < 1e-12);
        if col0_is_intercept {
            s_vec[0] += prep.s * eu_shift;
        }
        if prep.dist == CrossSectionDist::TruncatedNormal && prep.p_mu > 0 {
            s_vec[prep.k_x] = if idx % 2 == 0 { 0.05 } else { -0.1 };
        }
        s_vec[prep.k_x + prep.p_mu] = su2.ln();
        s_vec[prep.k_x + prep.p_mu + prep.p_u] = sv2.ln();
        starts.push(s_vec);
    }
    starts
}

fn eval_wang_single(mu: f64, tau_u: f64, delta_k: f64, gamma_k: f64) -> (f64, f64) {
    let su = (0.5 * tau_u).exp();
    let su2 = su * su;
    let big_lam = mu / su;
    let (lam, d1, d2) = inv_mills_with_derivs(big_lam);
    // d E[u] / d z_k = delta_k * (1 + d1) + 0.5 * gamma_k * su * (lam - big_lam * d1)
    let mean_eff = delta_k * (1.0 + d1) + 0.5 * gamma_k * su * (lam - big_lam * d1);
    // d V[u] / d z_k = delta_k * su * d2 + gamma_k * su2 * (1 + d1 - 0.5 * big_lam * d2)
    let var_eff = delta_k * su * d2 + gamma_k * su2 * (1.0 + d1 - 0.5 * big_lam * d2);
    (mean_eff, var_eff)
}

fn compute_wang_marginal_effects(
    prep: &PreparedCrossSection,
    spec: &CrossSectionSpec,
    theta: &[f64],
    vcov: &DenseMatrix,
) -> Vec<WangMarginalEffect> {
    // Only defined for TruncatedNormal (Wang 2002) or heteroskedastic HalfNormal/Exponential Z_u
    let mut effects = Vec::new();
    let k_x = prep.k_x;
    let p_mu = prep.p_mu;
    let p_u = prep.p_u;

    let z_mu_names: Vec<String> = match &spec.z_mu_names {
        Some(n) if n.len() == p_mu => n.clone(),
        _ => (0..p_mu).map(|j| format!("z_mu_{j}")).collect(),
    };
    let z_u_names: Vec<String> = match &spec.z_u_names {
        Some(n) if n.len() == p_u => n.clone(),
        _ => (0..p_u).map(|j| format!("z_u_{j}")).collect(),
    };

    // Build unified covariate list matching by name (skipping pure constant columns)
    struct CovLink {
        name: String,
        mu_idx: Option<usize>,
        u_idx: Option<usize>,
    }
    let mut links: Vec<CovLink> = Vec::new();

    let is_constant = |mat: &DenseMatrix, col: usize| -> bool {
        let first = mat.get(0, col);
        (1..mat.rows).all(|r| (mat.get(r, col) - first).abs() < 1e-12)
    };

    for (j, name) in z_mu_names.iter().enumerate() {
        if is_constant(&prep.z_mu, j) {
            continue;
        }
        let u_match = z_u_names.iter().position(|un| un == name);
        links.push(CovLink {
            name: name.clone(),
            mu_idx: Some(j),
            u_idx: u_match,
        });
    }
    for (j, name) in z_u_names.iter().enumerate() {
        if is_constant(&prep.z_u, j) {
            continue;
        }
        if !links.iter().any(|l| l.u_idx == Some(j)) {
            links.push(CovLink {
                name: name.clone(),
                mu_idx: None,
                u_idx: Some(j),
            });
        }
    }

    if links.is_empty() {
        return effects;
    }

    // Sample means of Z_mu and Z_u for MEM
    let mut mean_zmu = vec![0.0; p_mu];
    for i in 0..prep.n {
        for (j, m_val) in mean_zmu.iter_mut().enumerate() {
            *m_val += prep.z_mu.get(i, j);
        }
    }
    for v in &mut mean_zmu {
        *v /= prep.n as f64;
    }
    let mut mean_zu = vec![0.0; p_u];
    for i in 0..prep.n {
        for (j, u_val) in mean_zu.iter_mut().enumerate() {
            *u_val += prep.z_u.get(i, j);
        }
    }
    for v in &mut mean_zu {
        *v /= prep.n as f64;
    }

    let delta = &theta[k_x..k_x + p_mu];
    let gamma = &theta[k_x + p_mu..k_x + p_mu + p_u];

    let eval_ame_and_mem = |th: &[f64], link: &CovLink| -> (f64, f64, f64) {
        let dl = &th[k_x..k_x + p_mu];
        let gm = &th[k_x + p_mu..k_x + p_mu + p_u];
        let dk = link.mu_idx.map(|j| dl[j]).unwrap_or(0.0);
        let gk = link.u_idx.map(|j| gm[j]).unwrap_or(0.0);

        let mut sum_m = 0.0;
        let mut sum_v = 0.0;
        for i in 0..prep.n {
            let mut mu = 0.0;
            for (j, &dlj) in dl.iter().enumerate() {
                mu += prep.z_mu.get(i, j) * dlj;
            }
            let mut tu = 0.0;
            for (j, &gmj) in gm.iter().enumerate() {
                tu += prep.z_u.get(i, j) * gmj;
            }
            let (m_i, v_i) = match prep.dist {
                CrossSectionDist::TruncatedNormal => eval_wang_single(mu, tu, dk, gk),
                CrossSectionDist::HalfNormal => {
                    let su = (0.5 * tu).exp();
                    let m_eu = 0.5 * gk * (2.0 / PI).sqrt() * su;
                    let v_eu = gk * (1.0 - 2.0 / PI) * su * su;
                    (m_eu, v_eu)
                }
                CrossSectionDist::Exponential => {
                    let su = (0.5 * tu).exp();
                    (0.5 * gk * su, gk * su * su)
                }
            };
            sum_m += m_i;
            sum_v += v_i;
        }
        let inv_n = 1.0 / (prep.n as f64);

        let mut mu_bar = 0.0;
        for j in 0..p_mu {
            mu_bar += mean_zmu[j] * dl[j];
        }
        let mut tu_bar = 0.0;
        for j in 0..p_u {
            tu_bar += mean_zu[j] * gm[j];
        }
        let (mem_m, _) = match prep.dist {
            CrossSectionDist::TruncatedNormal => eval_wang_single(mu_bar, tu_bar, dk, gk),
            CrossSectionDist::HalfNormal => {
                let su = (0.5 * tu_bar).exp();
                (0.5 * gk * (2.0 / PI).sqrt() * su, 0.0)
            }
            CrossSectionDist::Exponential => {
                let su = (0.5 * tu_bar).exp();
                (0.5 * gk * su, 0.0)
            }
        };

        (sum_m * inv_n, sum_v * inv_n, mem_m)
    };

    for link in &links {
        let dk = link.mu_idx.map(|j| delta[j]).unwrap_or(0.0);
        let gk = link.u_idx.map(|j| gamma[j]).unwrap_or(0.0);

        let mut obs_mean = Vec::with_capacity(prep.n);
        let mut obs_var = Vec::with_capacity(prep.n);
        let mut has_pos = false;
        let mut has_neg = false;

        for i in 0..prep.n {
            let mut mu = 0.0;
            for (j, &dj) in delta.iter().enumerate() {
                mu += prep.z_mu.get(i, j) * dj;
            }
            let mut tu = 0.0;
            for (j, &gj) in gamma.iter().enumerate() {
                tu += prep.z_u.get(i, j) * gj;
            }
            let (m_i, v_i) = match prep.dist {
                CrossSectionDist::TruncatedNormal => eval_wang_single(mu, tu, dk, gk),
                CrossSectionDist::HalfNormal => {
                    let su = (0.5 * tu).exp();
                    (
                        0.5 * gk * (2.0 / PI).sqrt() * su,
                        gk * (1.0 - 2.0 / PI) * su * su,
                    )
                }
                CrossSectionDist::Exponential => {
                    let su = (0.5 * tu).exp();
                    (0.5 * gk * su, gk * su * su)
                }
            };
            if m_i > 1e-12 {
                has_pos = true;
            } else if m_i < -1e-12 {
                has_neg = true;
            }
            obs_mean.push(m_i);
            obs_var.push(v_i);
        }

        let (ame_mean, ame_var, mem_mean) = eval_ame_and_mem(theta, link);

        // Delta-method SE via central FD over active (delta, gamma) indices
        let d_tot = theta.len();
        let mut g_ame_m = vec![0.0; d_tot];
        let mut g_ame_v = vec![0.0; d_tot];
        let mut g_mem_m = vec![0.0; d_tot];
        let mut th_tmp = theta.to_vec();
        for idx in k_x..(k_x + p_mu + p_u) {
            let h = 1e-6 * (1.0 + theta[idx].abs());
            th_tmp[idx] = theta[idx] + h;
            let (mp, vp, mem_p) = eval_ame_and_mem(&th_tmp, link);
            th_tmp[idx] = theta[idx] - h;
            let (mm, vm, mem_m) = eval_ame_and_mem(&th_tmp, link);
            th_tmp[idx] = theta[idx];
            let inv_2h = 0.5 / h;
            g_ame_m[idx] = (mp - mm) * inv_2h;
            g_ame_v[idx] = (vp - vm) * inv_2h;
            g_mem_m[idx] = (mem_p - mem_m) * inv_2h;
        }

        let quad_form = |g: &[f64]| -> f64 {
            let mut sum = 0.0;
            for r in k_x..(k_x + p_mu + p_u) {
                for c in k_x..(k_x + p_mu + p_u) {
                    sum += g[r] * vcov.get(r, c) * g[c];
                }
            }
            sum.max(0.0).sqrt()
        };

        let ame_mean_se = quad_form(&g_ame_m);
        let ame_var_se = quad_form(&g_ame_v);
        let mem_mean_se = quad_form(&g_mem_m);
        let ame_mean_z = if ame_mean_se > 1e-15 {
            ame_mean / ame_mean_se
        } else {
            0.0
        };
        let ame_mean_p = two_sided_norm_p(ame_mean_z);

        effects.push(WangMarginalEffect {
            name: link.name.clone(),
            obs_mean_effects: obs_mean,
            obs_var_effects: obs_var,
            ame_mean,
            ame_mean_se,
            ame_mean_z,
            ame_mean_p,
            ame_var,
            ame_var_se,
            mem_mean,
            mem_mean_se,
            is_non_monotonic: has_pos && has_neg,
        });
    }
    effects
}

/// Estimates a cross-sectional Stochastic Frontier model (`HalfNormal`, `Exponential`, or
/// `TruncatedNormal` with Battese-Coelli 1995 heteroskedastic determinants and Wang 2002
/// non-monotonic marginal effects).
pub fn fit_cross_section(spec: &CrossSectionSpec) -> Result<CrossSectionFit, SfError> {
    let prep = prepare_cross_section(spec)?;
    let ols = ols_fit(&prep.x, &prep.y)?;
    let skewness = ols_skewness_diagnostics(&ols.residuals, prep.s);
    let starts = build_starts(&prep, &ols.beta, ols.sigma2, &skewness);

    let mut opts_bounded = spec.optim.clone();
    let d = prep.k_x + prep.p_mu + prep.p_u + prep.p_v;
    if opts_bounded.bounds.is_none() {
        let mut b = vec![(-1e6, 1e6); d];
        for bound in b.iter_mut().skip(prep.k_x + prep.p_mu) {
            *bound = (-28.0, 24.0);
        }
        opts_bounded.bounds = Some(b);
    }

    // Homoskedastic HalfNormal & Exponential have globally well-behaved likelihoods;
    // try the primary start first and only launch fallback starts if needed.
    let homosk_simple = prep.homosk_u
        && prep.homosk_v
        && matches!(
            prep.dist,
            CrossSectionDist::HalfNormal | CrossSectionDist::Exponential
        );
    let opt = if homosk_simple && !starts.is_empty() {
        let primary = multi_start_maximize(&starts[..1], &opts_bounded, |th| {
            let (ll, g) = eval_prepared_ll_grad(&prep, th)?;
            let neg_g: Vec<f64> = g.into_iter().map(|v| -v).collect();
            Ok((-ll, neg_g))
        })?;
        if primary.converged && primary.grad_inf_norm <= 1e-5 {
            primary
        } else {
            multi_start_maximize(&starts, &opts_bounded, |th| {
                let (ll, g) = eval_prepared_ll_grad(&prep, th)?;
                let neg_g: Vec<f64> = g.into_iter().map(|v| -v).collect();
                Ok((-ll, neg_g))
            })?
        }
    } else {
        multi_start_maximize(&starts, &opts_bounded, |th| {
            let (ll, g) = eval_prepared_ll_grad(&prep, th)?;
            let neg_g: Vec<f64> = g.into_iter().map(|v| -v).collect();
            Ok((-ll, neg_g))
        })?
    };

    let theta = opt.params;
    let (oim_cov, oim_se, oim_repaired) = hessian_covariance(&theta, |th| {
        let (_, g) = eval_prepared_ll_grad(&prep, th)?;
        Ok(g.into_iter().map(|v| -v).collect())
    })?;
    let (vcov, se_all, vce_repaired) = if spec.vce == VceType::Oim {
        (oim_cov, oim_se, false)
    } else {
        let scores = eval_cross_section_obs_scores(&prep, &theta)?;
        apply_vce(&oim_cov, &scores, spec.vce, spec.clusters.as_deref())?
    };
    let hessian_repaired = oim_repaired || vce_repaired;

    let k_x = prep.k_x;
    let p_mu = prep.p_mu;
    let p_u = prep.p_u;
    let _p_v = prep.p_v;

    let beta = theta[..k_x].to_vec();
    let delta = theta[k_x..k_x + p_mu].to_vec();
    let gamma = theta[k_x + p_mu..k_x + p_mu + p_u].to_vec();
    let omega = theta[k_x + p_mu + p_u..].to_vec();

    let beta_se = se_all[..k_x].to_vec();
    let delta_se = se_all[k_x..k_x + p_mu].to_vec();
    let gamma_se = se_all[k_x + p_mu..k_x + p_mu + p_u].to_vec();
    let omega_se = se_all[k_x + p_mu + p_u..].to_vec();

    let score_range =
        |start: usize, end: usize| -> Result<(Vec<EfficiencyScore>, f64, f64), SfError> {
            let mut out = Vec::with_capacity(end - start);
            let mut s_su = 0.0;
            let mut s_sv = 0.0;
            let h_su2 = if prep.homosk_u { gamma[0].exp() } else { 0.0 };
            let h_sv2 = if prep.homosk_v { omega[0].exp() } else { 0.0 };
            let h_su = h_su2.sqrt();
            let h_sv = h_sv2.sqrt();
            for i in start..end {
                let x_row = prep.x.row(i);
                let mut xb = 0.0;
                for j in 0..k_x {
                    xb += x_row[j] * beta[j];
                }
                let e = prep.y[i] - xb;
                let (su2, su) = if prep.homosk_u {
                    (h_su2, h_su)
                } else {
                    let mut tu = 0.0;
                    for (j, &gj) in gamma.iter().enumerate() {
                        tu += prep.z_u.get(i, j) * gj;
                    }
                    let v = tu.exp();
                    (v, v.sqrt())
                };
                let (sv2, sv) = if prep.homosk_v {
                    (h_sv2, h_sv)
                } else {
                    let mut tw = 0.0;
                    for (j, &oj) in omega.iter().enumerate() {
                        tw += prep.w_v.get(i, j) * oj;
                    }
                    let v = tw.exp();
                    (v, v.sqrt())
                };
                s_su += su;
                s_sv += sv;

                let (mu_star, sig_star) = match prep.dist {
                    CrossSectionDist::HalfNormal => {
                        let s2 = su2 + sv2;
                        (-prep.s * e * su2 / s2, (su * sv) / s2.sqrt())
                    }
                    CrossSectionDist::Exponential => (-prep.s * e - sv2 / su, sv),
                    CrossSectionDist::TruncatedNormal => {
                        let mut mu = 0.0;
                        for (j, &dj) in delta.iter().enumerate() {
                            mu += prep.z_mu.get(i, j) * dj;
                        }
                        let s2 = su2 + sv2;
                        ((sv2 * mu - prep.s * e * su2) / s2, (su * sv) / s2.sqrt())
                    }
                };
                out.push(score_from_cond_trunc_norm(mu_star, sig_star, spec.alpha)?);
            }
            Ok((out, s_su, s_sv))
        };

    let (efficiency, sum_su, sum_sv) = if prep.n < 4096 {
        score_range(0, prep.n)?
    } else {
        let workers = thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1)
            .min(8)
            .min(prep.n / 2048)
            .max(1);
        let chunk = prep.n.div_ceil(workers);
        type ScoreChunkResult = Result<(Vec<EfficiencyScore>, f64, f64), SfError>;
        let mut parts: Vec<ScoreChunkResult> = Vec::with_capacity(workers);
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for w in 0..workers {
                let s0 = w * chunk;
                let e0 = ((w + 1) * chunk).min(prep.n);
                if s0 >= e0 {
                    continue;
                }
                let f_ref = &score_range;
                handles.push(scope.spawn(move || f_ref(s0, e0)));
            }
            for h in handles {
                match h.join() {
                    Ok(r) => parts.push(r),
                    Err(_) => parts.push(Err(SfError::NumericalError(
                        "efficiency worker thread panicked".to_string(),
                    ))),
                }
            }
        });
        let mut eff = Vec::with_capacity(prep.n);
        let mut tot_su = 0.0;
        let mut tot_sv = 0.0;
        for part in parts {
            let (mut v, su_p, sv_p) = part?;
            eff.append(&mut v);
            tot_su += su_p;
            tot_sv += sv_p;
        }
        (eff, tot_su, tot_sv)
    };

    let inv_n = 1.0 / (prep.n as f64);
    let sigma_u = sum_su * inv_n;
    let sigma_v = sum_sv * inv_n;
    let lambda = sigma_u / sigma_v.max(1e-15);
    let sigma2 = sigma_u * sigma_u + sigma_v * sigma_v;
    let gamma_share = (sigma_u * sigma_u) / sigma2.max(1e-15);

    let lr_stat_vs_ols = (2.0 * (opt.log_lik - ols.log_lik)).max(0.0);
    let lr_p_value = mixed_chi2_p_value(lr_stat_vs_ols);
    let k_params = theta.len() as f64;
    let aic = -2.0 * opt.log_lik + 2.0 * k_params;
    let bic = -2.0 * opt.log_lik + k_params * (prep.n as f64).ln();

    let efficiency_summary = summarize_scores(&efficiency);
    let marginal_effects = compute_wang_marginal_effects(&prep, spec, &theta, &vcov);
    let (wald_chi2, wald_df) = wald_joint_slopes(&prep.x, &beta, &vcov)?;
    let wald_p_value = chi2_sf(wald_chi2, wald_df);

    Ok(CrossSectionFit {
        frontier: spec.frontier,
        dist: spec.dist,
        n_obs: prep.n,
        beta,
        beta_se,
        delta,
        delta_se,
        gamma,
        gamma_se,
        omega,
        omega_se,
        theta,
        vcov,
        sigma_u,
        sigma_v,
        lambda,
        sigma2,
        gamma_share,
        log_lik: opt.log_lik,
        ols_log_lik: ols.log_lik,
        lr_stat_vs_ols,
        lr_p_value,
        aic,
        bic,
        skewness,
        efficiency,
        efficiency_summary,
        marginal_effects,
        converged: opt.converged,
        grad_inf_norm: opt.grad_inf_norm,
        iterations: opt.iterations,
        hessian_repaired,
        vce: spec.vce,
        wald_chi2,
        wald_df,
        wald_p_value,
        dropped_x_cols: prep.dropped_x_cols,
    })
}
