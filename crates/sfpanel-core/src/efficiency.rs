use crate::dist::{inv_mills, inv_norm_cdf_log_upper, log_norm_cdf};
use crate::error::SfError;

/// Per-observation (or per-firm) inefficiency and efficiency estimates with
/// Horrace & Schmidt (1996) conditional confidence intervals.
#[derive(Debug, Clone, PartialEq)]
pub struct EfficiencyScore {
    /// Jondrow-Lovell-Materov-Schmidt (1982) conditional expected inefficiency `E[u | e]`.
    pub jlms_u: f64,
    /// Point efficiency `exp(-E[u | e])`.
    pub jlms_eff: f64,
    /// Battese & Coelli (1988) conditional expected efficiency `E[exp(-u) | e]`.
    pub bc88_eff: f64,
    /// Horrace & Schmidt (1996) lower CI bound for inefficiency `u`.
    pub hs_u_lower: f64,
    /// Horrace & Schmidt (1996) upper CI bound for inefficiency `u`.
    pub hs_u_upper: f64,
    /// Horrace & Schmidt (1996) lower CI bound for efficiency `exp(-u)`.
    pub hs_eff_lower: f64,
    /// Horrace & Schmidt (1996) upper CI bound for efficiency `exp(-u)`.
    pub hs_eff_upper: f64,
}

/// Fast evaluation of `(jlms_u, bc88_eff)` without computing Horrace-Schmidt CIs.
/// Used inside QMC / quadrature posterior loops where CIs are computed once per observation.
#[inline]
pub fn jlms_and_bc88_only(mu_star: f64, sigma_star: f64) -> (f64, f64) {
    let r = mu_star / sigma_star;
    let (log_phi_r, mills_r) = crate::dist::log_phi_and_mills(r);
    let jlms_u = if r >= -25.0 {
        (mu_star + sigma_star * mills_r).max(0.0)
    } else {
        let inv_r2 = 1.0 / (r * r);
        let rem = inv_r2 * (1.0 - inv_r2 * (3.0 - inv_r2 * (15.0 - inv_r2 * 105.0)));
        (sigma_star * (-r * rem / (1.0 - rem))).max(0.0)
    };
    let log_phi_r_minus_s = log_norm_cdf(r - sigma_star);
    let log_bc88 =
        (-mu_star + 0.5 * sigma_star * sigma_star + log_phi_r_minus_s - log_phi_r).min(0.0);
    (jlms_u, log_bc88.exp().clamp(0.0, 1.0))
}

/// Computes JLMS `E[u|e]`, BC88 `E[exp(-u)|e]`, and Horrace & Schmidt (1996) `(1 - alpha)`
/// conditional confidence intervals given truncated-normal conditional parameters
/// `u | e ~ N+(mu_star, sigma_star^2)`.
pub fn score_from_cond_trunc_norm(
    mu_star: f64,
    sigma_star: f64,
    alpha: f64,
) -> Result<EfficiencyScore, SfError> {
    if !mu_star.is_finite() || !sigma_star.is_finite() || sigma_star <= 0.0 {
        return Err(SfError::NumericalError(format!(
            "invalid conditional truncated-normal params: mu_star={mu_star}, sigma_star={sigma_star}"
        )));
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(SfError::InvalidInput(format!(
            "confidence level alpha must be in (0, 1), got {alpha}"
        )));
    }

    let r = mu_star / sigma_star;
    // Asymptotically cancellation-free E[u|e] = sigma_* * (r + lambda(r))
    let jlms_u = if r >= -25.0 {
        (mu_star + sigma_star * inv_mills(r)).max(0.0)
    } else {
        let inv_r2 = 1.0 / (r * r);
        let rem = inv_r2 * (1.0 - inv_r2 * (3.0 - inv_r2 * (15.0 - inv_r2 * 105.0)));
        (sigma_star * (-r * rem / (1.0 - rem))).max(0.0)
    };
    let jlms_eff = (-jlms_u).exp();

    let log_phi_r = log_norm_cdf(r);
    let log_phi_r_minus_s = log_norm_cdf(r - sigma_star);
    let log_bc88 =
        (-mu_star + 0.5 * sigma_star * sigma_star + log_phi_r_minus_s - log_phi_r).min(0.0);
    let bc88_eff = log_bc88.exp().clamp(0.0, 1.0);

    // Horrace & Schmidt (1996): P(U <= u_q) = q => 1 - Phi((u_q - mu_*)/sigma_*) = (1 - q) * Phi(r)
    let q_lo = 0.5 * alpha;
    let q_hi = 1.0 - 0.5 * alpha;
    let z_lo = inv_norm_cdf_log_upper((1.0 - q_lo).ln() + log_phi_r)?;
    let z_hi = inv_norm_cdf_log_upper((1.0 - q_hi).ln() + log_phi_r)?;

    let hs_u_lower = (mu_star + sigma_star * z_lo).max(0.0);
    let hs_u_upper = (mu_star + sigma_star * z_hi).max(hs_u_lower);
    let hs_eff_lower = (-hs_u_upper).exp().clamp(0.0, 1.0);
    let hs_eff_upper = (-hs_u_lower).exp().clamp(0.0, 1.0);

    Ok(EfficiencyScore {
        jlms_u,
        jlms_eff,
        bc88_eff,
        hs_u_lower,
        hs_u_upper,
        hs_eff_lower,
        hs_eff_upper,
    })
}

/// Summary statistics over a vector of `EfficiencyScore`s.
#[derive(Debug, Clone, PartialEq)]
pub struct EfficiencySummary {
    /// Mean `bc88_eff`.
    pub mean_bc88_eff: f64,
    /// Minimum `bc88_eff`.
    pub min_bc88_eff: f64,
    /// 10th percentile of `bc88_eff`.
    pub p10_bc88_eff: f64,
    /// 25th percentile of `bc88_eff`.
    pub p25_bc88_eff: f64,
    /// Median (50th percentile) of `bc88_eff`.
    pub median_bc88_eff: f64,
    /// 75th percentile of `bc88_eff`.
    pub p75_bc88_eff: f64,
    /// 90th percentile of `bc88_eff`.
    pub p90_bc88_eff: f64,
    /// Maximum `bc88_eff`.
    pub max_bc88_eff: f64,
    /// Mean `jlms_u`.
    pub mean_jlms_u: f64,
    /// Mean `jlms_eff`.
    pub mean_jlms_eff: f64,
}

fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = (pos.floor() as usize).min(n - 1);
    let hi = (pos.ceil() as usize).min(n - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Computes summary statistics over efficiency scores.
pub fn summarize_scores(scores: &[EfficiencyScore]) -> EfficiencySummary {
    if scores.is_empty() {
        return EfficiencySummary {
            mean_bc88_eff: 0.0,
            min_bc88_eff: 0.0,
            p10_bc88_eff: 0.0,
            p25_bc88_eff: 0.0,
            median_bc88_eff: 0.0,
            p75_bc88_eff: 0.0,
            p90_bc88_eff: 0.0,
            max_bc88_eff: 0.0,
            mean_jlms_u: 0.0,
            mean_jlms_eff: 0.0,
        };
    }
    let n = scores.len() as f64;
    let mut sum_bc = 0.0;
    let mut sum_u = 0.0;
    let mut sum_je = 0.0;
    let mut sorted_bc = Vec::with_capacity(scores.len());
    for s in scores {
        sum_bc += s.bc88_eff;
        sum_u += s.jlms_u;
        sum_je += s.jlms_eff;
        sorted_bc.push(s.bc88_eff);
    }
    sorted_bc.sort_by(f64::total_cmp);
    EfficiencySummary {
        mean_bc88_eff: sum_bc / n,
        min_bc88_eff: sorted_bc[0],
        p10_bc88_eff: sorted_quantile(&sorted_bc, 0.10),
        p25_bc88_eff: sorted_quantile(&sorted_bc, 0.25),
        median_bc88_eff: sorted_quantile(&sorted_bc, 0.50),
        p75_bc88_eff: sorted_quantile(&sorted_bc, 0.75),
        p90_bc88_eff: sorted_quantile(&sorted_bc, 0.90),
        max_bc88_eff: sorted_bc[sorted_bc.len() - 1],
        mean_jlms_u: sum_u / n,
        mean_jlms_eff: sum_je / n,
    }
}
