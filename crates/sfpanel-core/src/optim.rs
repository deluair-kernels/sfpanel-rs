use std::collections::BTreeMap;

use crate::error::SfError;
use crate::linalg::{sandwich_vcov, DenseMatrix};

/// Variance-Covariance Estimator (VCE) type matching Stata `frontier`/`xtfrontier`/`sfpanel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VceType {
    /// Observed Information Matrix (`-H^-1`, default).
    Oim,
    /// Outer Product of Gradients / BHHH (`(S'S)^-1`).
    Opg,
    /// Huber-White sandwich (`(N/(N-1)) * H^-1 * (S'S) * H^-1`, matching Stata `vce(robust)`).
    Robust,
    /// Cluster-robust CRV1 sandwich (`(G/(G-1)) * H^-1 * (sum_g s_g s_g') * H^-1`).
    Cluster,
}

impl VceType {
    /// Canonical lowercase label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Oim => "oim",
            Self::Opg => "opg",
            Self::Robust => "robust",
            Self::Cluster => "cluster",
        }
    }
}

/// Configuration for multi-start likelihood maximization.
#[derive(Debug, Clone, PartialEq)]
pub struct OptimOptions {
    /// Maximum iterations per optimizer run.
    pub max_iter: usize,
    /// Gradient infinity-norm tolerance.
    pub grad_tol: f64,
    /// Relative function value change tolerance.
    pub rel_tol: f64,
    /// L-BFGS history size.
    pub lbfgs_memory: usize,
    /// Optional box bounds `(lower, upper)` per parameter.
    pub bounds: Option<Vec<(f64, f64)>>,
    /// Optional initial inverse-Hessian preconditioner (`d x d`, e.g. OLS covariance block).
    pub init_h_inv: Option<DenseMatrix>,
}

impl Default for OptimOptions {
    fn default() -> Self {
        Self {
            max_iter: 300,
            grad_tol: 1e-7,
            rel_tol: 1e-12,
            lbfgs_memory: 12,
            bounds: None,
            init_h_inv: None,
        }
    }
}

/// Solution returned by the optimizer.
#[derive(Debug, Clone, PartialEq)]
pub struct OptimResult {
    /// Optimal parameter vector.
    pub params: Vec<f64>,
    /// Maximized log-likelihood.
    pub log_lik: f64,
    /// Gradient of log-likelihood at `params` (near zero at optimum).
    pub grad: Vec<f64>,
    /// Infinity norm of gradient at optimum.
    pub grad_inf_norm: f64,
    /// Number of iterations used.
    pub iterations: usize,
    /// Whether convergence criteria were satisfied.
    pub converged: bool,
    /// Number of function evaluations.
    pub evaluations: usize,
}

/// Trait / closure evaluation result for minimizing negative log-likelihood `nll(theta) = -ll(theta)`.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()))
}

/// Minimizes `nll_and_grad(theta) -> Result<(nll, grad), SfError>` using BFGS with
/// safeguarded Wolfe/Armijo backtracking line search.
pub fn minimize_bfgs<F>(
    start: &[f64],
    opts: &OptimOptions,
    mut eval: F,
) -> Result<OptimResult, SfError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SfError>,
{
    let d = start.len();
    if d == 0 {
        return Err(SfError::InvalidInput(
            "optimizer requires at least 1 parameter".to_string(),
        ));
    }
    let bounds = opts.bounds.as_deref();
    let project = |v: &mut [f64]| {
        if let Some(b) = bounds {
            for (vi, &(lo, hi)) in v.iter_mut().zip(b.iter()) {
                *vi = vi.clamp(lo, hi);
            }
        }
    };
    let proj_grad_norm = |xv: &[f64], gv: &[f64]| -> f64 {
        if let Some(b) = bounds {
            xv.iter()
                .zip(gv.iter())
                .zip(b.iter())
                .fold(0.0_f64, |acc, ((&xi, &gi), &(lo, hi))| {
                    let active_lo = xi <= lo + 1e-12 && gi > 0.0;
                    let active_hi = xi >= hi - 1e-12 && gi < 0.0;
                    if active_lo || active_hi {
                        acc
                    } else {
                        acc.max(gi.abs())
                    }
                })
        } else {
            inf_norm(gv)
        }
    };

    let mut x = start.to_vec();
    project(&mut x);
    let (mut f, mut g) = eval(&x)?;
    let mut evals = 1usize;
    if !f.is_finite() || g.len() != d || g.iter().any(|v| !v.is_finite()) {
        return Err(SfError::NumericalError(
            "non-finite initial objective or gradient".to_string(),
        ));
    }

    let mut has_precond = opts
        .init_h_inv
        .as_ref()
        .is_some_and(|h0| h0.rows == d && h0.cols == d);
    let mut h_inv = if let Some(h0) = &opts.init_h_inv {
        if h0.rows == d && h0.cols == d {
            h0.clone()
        } else {
            DenseMatrix::identity(d)
        }
    } else if d <= 20 && opts.max_iter >= 10 {
        // Compute a single forward-FD Hessian at x0 (d gradient evals) and invert with
        // eigenvalue floor clamping so BFGS starts with exact curvature & cross-correlations.
        let mut h0 = DenseMatrix::zeros(d, d);
        let mut x_pert = x.clone();
        let mut fd_ok = true;
        for j in 0..d {
            let h = 1e-5 * (1.0 + x[j].abs());
            x_pert[j] = x[j] + h;
            if let Ok((_, gp)) = eval(&x_pert) {
                evals += 1;
                if gp.len() == d && gp.iter().all(|v| v.is_finite()) {
                    let inv_h = 1.0 / h;
                    for i in 0..d {
                        h0.set(i, j, (gp[i] - g[i]) * inv_h);
                    }
                } else {
                    fd_ok = false;
                    break;
                }
            } else {
                evals += 1;
                fd_ok = false;
                break;
            }
            x_pert[j] = x[j];
        }
        if fd_ok && h0.symmetrize().is_ok() {
            if let Ok(inv) = h0.spd_inv() {
                has_precond = true;
                inv
            } else if let Ok((evals_h, evecs_h)) = h0.sym_eigen() {
                let max_ev = evals_h
                    .iter()
                    .copied()
                    .map(f64::abs)
                    .fold(0.0_f64, f64::max)
                    .max(1.0);
                let floor = 1e-9 * max_ev;
                let mut inv = DenseMatrix::zeros(d, d);
                for (k, &ev_raw) in evals_h.iter().enumerate() {
                    let ev = ev_raw.abs().max(floor);
                    let w = 1.0 / ev;
                    for i in 0..d {
                        let vi = evecs_h.get(i, k);
                        for j in i..d {
                            let add = w * vi * evecs_h.get(j, k);
                            inv.add_assign(i, j, add);
                            if i != j {
                                inv.add_assign(j, i, add);
                            }
                        }
                    }
                }
                has_precond = true;
                inv
            } else {
                DenseMatrix::identity(d)
            }
        } else {
            DenseMatrix::identity(d)
        }
    } else {
        DenseMatrix::identity(d)
    };
    let mut converged = proj_grad_norm(&x, &g) <= opts.grad_tol;
    let mut iters = 0usize;
    let mut x_next = vec![0.0; d];
    let mut p = vec![0.0; d];
    let mut s = vec![0.0; d];
    let mut y = vec![0.0; d];

    for iter in 0..opts.max_iter {
        if converged {
            break;
        }
        iters = iter + 1;

        // Search direction p = -H_inv * g (zeroing active bound components)
        let hg = h_inv.matvec(&g)?;
        for i in 0..d {
            p[i] = -hg[i];
        }
        if let Some(b) = bounds {
            for (i, pi) in p.iter_mut().enumerate() {
                if (x[i] <= b[i].0 + 1e-12 && g[i] > 0.0) || (x[i] >= b[i].1 - 1e-12 && g[i] < 0.0)
                {
                    *pi = 0.0;
                }
            }
        }
        let mut slope = dot(&g, &p);
        if !slope.is_finite() || slope >= -1e-16 * dot(&g, &g).sqrt() {
            h_inv = DenseMatrix::identity(d);
            for i in 0..d {
                p[i] = -g[i];
            }
            if let Some(b) = bounds {
                for (i, pi) in p.iter_mut().enumerate() {
                    if (x[i] <= b[i].0 + 1e-12 && g[i] > 0.0)
                        || (x[i] >= b[i].1 - 1e-12 && g[i] < 0.0)
                    {
                        *pi = 0.0;
                    }
                }
            }
            slope = dot(&g, &p);
            if !slope.is_finite() || slope >= 0.0 {
                break;
            }
        }

        let p_inf = inf_norm(&p);
        let max_step = if has_precond || iter > 0 { 20.0 } else { 4.0 };
        let init_alpha = if p_inf > max_step {
            max_step / p_inf
        } else {
            1.0
        };

        // Safeguarded Wolfe / Armijo cubic-or-bisection line search
        let c1 = 1e-4;
        let c2 = 0.9;
        let mut alpha = init_alpha;
        let mut accepted = false;
        let mut f_next = f;
        let mut g_next = g.clone();
        let mut alpha_lo = 0.0;
        let mut f_lo = f;
        let mut slope_lo = slope;
        let mut best_alpha_seen = 0.0;
        let mut best_f_seen = f;
        let mut best_g_seen: Option<Vec<f64>> = None;

        for ls in 0..24 {
            for i in 0..d {
                x_next[i] = x[i] + alpha * p[i];
            }
            project(&mut x_next);
            let mut dir_step = 0.0;
            for i in 0..d {
                dir_step += g[i] * (x_next[i] - x[i]);
            }
            match eval(&x_next) {
                Ok((fn_val, gn_val))
                    if fn_val.is_finite() && gn_val.iter().all(|v| v.is_finite()) =>
                {
                    evals += 1;
                    if fn_val < best_f_seen {
                        best_f_seen = fn_val;
                        best_alpha_seen = alpha;
                        best_g_seen = Some(gn_val.clone());
                    }
                    let armijo_ok = fn_val <= f + c1 * dir_step;
                    let slope_next = dot(&gn_val, &p);
                    if armijo_ok && (slope_next.abs() <= -c2 * slope || ls >= 6) {
                        f_next = fn_val;
                        g_next = gn_val;
                        accepted = true;
                        break;
                    }
                    if !armijo_ok || (ls > 0 && fn_val >= f_lo) {
                        // Quadratic interpolation inside [alpha_lo, alpha]
                        let denom = 2.0 * (fn_val - f_lo - slope_lo * (alpha - alpha_lo));
                        let cand = if denom > 1e-16 {
                            alpha_lo - (slope_lo * (alpha - alpha_lo) * (alpha - alpha_lo)) / denom
                        } else {
                            0.5 * (alpha_lo + alpha)
                        };
                        let lo_guard = alpha_lo + 0.1 * (alpha - alpha_lo);
                        let hi_guard = alpha_lo + 0.75 * (alpha - alpha_lo);
                        alpha = cand.clamp(lo_guard, hi_guard);
                    } else if slope_next >= 0.0 {
                        // Minimum bracketed; accept since Armijo holds and slope flipped
                        f_next = fn_val;
                        g_next = gn_val;
                        accepted = true;
                        break;
                    } else {
                        // Armijo holds and still decreasing steeply: expand step up to 32x
                        alpha_lo = alpha;
                        f_lo = fn_val;
                        slope_lo = slope_next;
                        if alpha < 32.0 && ls < 6 {
                            alpha = (alpha * 2.0).min(32.0);
                        } else {
                            f_next = fn_val;
                            g_next = gn_val;
                            accepted = true;
                            break;
                        }
                    }
                }
                _ => {
                    evals += 1;
                    alpha = 0.5 * (alpha_lo + alpha);
                }
            }
            if (alpha - alpha_lo).abs() <= 1e-14 * (1.0 + alpha) {
                break;
            }
        }

        if !accepted {
            if let Some(bg) = best_g_seen {
                for i in 0..d {
                    x_next[i] = x[i] + best_alpha_seen * p[i];
                }
                project(&mut x_next);
                f_next = best_f_seen;
                g_next = bg;
                accepted = true;
            }
        }

        if !accepted {
            // Pure steepest descent fallback only if BFGS direction made zero progress
            let g_inf = proj_grad_norm(&x, &g);
            let sd_scale = if g_inf > 1.0 { 1.0 / g_inf } else { 1.0 };
            let mut sd_dir: Vec<f64> = g.iter().map(|&v| -v * sd_scale).collect();
            if let Some(b) = bounds {
                for (i, pi) in sd_dir.iter_mut().enumerate() {
                    if (x[i] <= b[i].0 + 1e-12 && g[i] > 0.0)
                        || (x[i] >= b[i].1 - 1e-12 && g[i] < 0.0)
                    {
                        *pi = 0.0;
                    }
                }
            }
            let mut sd_alpha = 1.0;
            for _ in 0..20 {
                for i in 0..d {
                    x_next[i] = x[i] + sd_alpha * sd_dir[i];
                }
                project(&mut x_next);
                if let Ok((fn_val, gn_val)) = eval(&x_next) {
                    evals += 1;
                    if fn_val.is_finite() && gn_val.iter().all(|v| v.is_finite()) && fn_val < f {
                        f_next = fn_val;
                        g_next = gn_val;
                        h_inv = DenseMatrix::identity(d);
                        accepted = true;
                        break;
                    }
                } else {
                    evals += 1;
                }
                sd_alpha *= 0.5;
            }
            if !accepted {
                break;
            }
        }

        for i in 0..d {
            s[i] = x_next[i] - x[i];
            y[i] = g_next[i] - g[i];
        }
        let sy = dot(&s, &y);

        let f_change = (f - f_next).abs();
        let step_inf = inf_norm(&s);
        x.copy_from_slice(&x_next);
        f = f_next;
        g = g_next;

        let g_inf = proj_grad_norm(&x, &g);
        if g_inf <= opts.grad_tol
            || (f_change <= opts.rel_tol * (1.0 + f.abs()) && g_inf <= 1e-4)
            || (step_inf <= 1e-13 && g_inf <= 1e-4)
        {
            converged = true;
            break;
        }

        if sy > 1e-12 * dot(&s, &s).sqrt() * dot(&y, &y).sqrt() {
            let rho = 1.0 / sy;
            if iter == 0 && !has_precond {
                let yy = dot(&y, &y);
                if yy > 0.0 {
                    let scale = sy / yy;
                    h_inv = DenseMatrix::zeros(d, d);
                    for i in 0..d {
                        h_inv.set(i, i, scale);
                    }
                }
            }
            // BFGS update: H_{k+1} = (I - rho s y^T) H_k (I - rho y s^T) + rho s s^T
            let hy = h_inv.matvec(&y)?;
            let yhy = dot(&y, &hy);
            let coef = rho + rho * rho * yhy;
            for i in 0..d {
                for j in i..d {
                    let upd =
                        h_inv.get(i, j) + coef * s[i] * s[j] - rho * (hy[i] * s[j] + s[i] * hy[j]);
                    h_inv.set(i, j, upd);
                    h_inv.set(j, i, upd);
                }
            }
        }
    }

    let g_neg: Vec<f64> = g.iter().map(|&v| -v).collect();
    let g_inf = proj_grad_norm(&x, &g);
    Ok(OptimResult {
        params: x,
        log_lik: -f,
        grad: g_neg,
        grad_inf_norm: g_inf,
        iterations: iters,
        converged,
        evaluations: evals,
    })
}

/// Minimizes `nll_and_grad` using L-BFGS (for high-dimensional problems like Dummy TFE)
/// followed by optional BFGS polish when `d <= 40`.
pub fn minimize_lbfgs<F>(
    start: &[f64],
    opts: &OptimOptions,
    mut eval: F,
) -> Result<OptimResult, SfError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SfError>,
{
    let d = start.len();
    if d <= 36 {
        return minimize_bfgs(start, opts, eval);
    }
    let bounds = opts.bounds.as_deref();
    let project = |v: &mut [f64]| {
        if let Some(b) = bounds {
            for (vi, &(lo, hi)) in v.iter_mut().zip(b.iter()) {
                *vi = vi.clamp(lo, hi);
            }
        }
    };
    let proj_grad_norm = |xv: &[f64], gv: &[f64]| -> f64 {
        if let Some(b) = bounds {
            xv.iter()
                .zip(gv.iter())
                .zip(b.iter())
                .fold(0.0_f64, |acc, ((&xi, &gi), &(lo, hi))| {
                    let active_lo = xi <= lo + 1e-12 && gi > 0.0;
                    let active_hi = xi >= hi - 1e-12 && gi < 0.0;
                    if active_lo || active_hi {
                        acc
                    } else {
                        acc.max(gi.abs())
                    }
                })
        } else {
            inf_norm(gv)
        }
    };

    let m = opts.lbfgs_memory.max(4);
    let mut x = start.to_vec();
    project(&mut x);
    let (mut f, mut g) = eval(&x)?;
    let mut evals = 1usize;
    if !f.is_finite() || g.len() != d || g.iter().any(|v| !v.is_finite()) {
        return Err(SfError::NumericalError(
            "non-finite initial objective or gradient".to_string(),
        ));
    }

    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(m);
    let mut gamma = 1.0;
    let mut converged = proj_grad_norm(&x, &g) <= opts.grad_tol;
    let mut iters = 0usize;

    for iter in 0..opts.max_iter {
        if converged {
            break;
        }
        iters = iter + 1;

        // L-BFGS two-loop recursion
        let mut q: Vec<f64> = g.clone();
        let k = s_hist.len();
        let mut alpha_hist = vec![0.0; k];
        for i in (0..k).rev() {
            let a = rho_hist[i] * dot(&s_hist[i], &q);
            alpha_hist[i] = a;
            for j in 0..d {
                q[j] -= a * y_hist[i][j];
            }
        }
        let mut r: Vec<f64> = q.iter().map(|&v| gamma * v).collect();
        for i in 0..k {
            let b = rho_hist[i] * dot(&y_hist[i], &r);
            let diff = alpha_hist[i] - b;
            for j in 0..d {
                r[j] += diff * s_hist[i][j];
            }
        }
        let mut p: Vec<f64> = r.iter().map(|&v| -v).collect();
        if let Some(b) = bounds {
            for (i, pi) in p.iter_mut().enumerate() {
                if (x[i] <= b[i].0 + 1e-12 && g[i] > 0.0) || (x[i] >= b[i].1 - 1e-12 && g[i] < 0.0)
                {
                    *pi = 0.0;
                }
            }
        }
        let mut slope = dot(&g, &p);
        if !slope.is_finite() || slope >= 0.0 {
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            gamma = 1.0;
            p = g.iter().map(|&v| -v).collect();
            if let Some(b) = bounds {
                for (i, pi) in p.iter_mut().enumerate() {
                    if (x[i] <= b[i].0 + 1e-12 && g[i] > 0.0)
                        || (x[i] >= b[i].1 - 1e-12 && g[i] < 0.0)
                    {
                        *pi = 0.0;
                    }
                }
            }
            slope = dot(&g, &p);
            if !slope.is_finite() || slope >= 0.0 {
                break;
            }
        }

        let p_inf = inf_norm(&p);
        let mut alpha = if p_inf > 4.0 { 4.0 / p_inf } else { 1.0 };
        let c1 = 1e-4;
        let mut accepted = false;
        let mut x_next = vec![0.0; d];
        let mut f_next = f;
        let mut g_next = g.clone();

        for _ls in 0..30 {
            for i in 0..d {
                x_next[i] = x[i] + alpha * p[i];
            }
            project(&mut x_next);
            let mut dir_step = 0.0;
            for i in 0..d {
                dir_step += g[i] * (x_next[i] - x[i]);
            }
            if let Ok((fn_val, gn_val)) = eval(&x_next) {
                evals += 1;
                if fn_val.is_finite()
                    && gn_val.iter().all(|v| v.is_finite())
                    && (fn_val <= f + c1 * dir_step || fn_val < f)
                {
                    f_next = fn_val;
                    g_next = gn_val;
                    accepted = true;
                    break;
                }
            } else {
                evals += 1;
            }
            alpha *= 0.5;
        }
        if !accepted {
            // Projected steepest descent fallback
            let g_inf = proj_grad_norm(&x, &g);
            let sd_scale = if g_inf > 1.0 { 1.0 / g_inf } else { 1.0 };
            let mut sd_dir: Vec<f64> = g.iter().map(|&v| -v * sd_scale).collect();
            if let Some(b) = bounds {
                for (i, pi) in sd_dir.iter_mut().enumerate() {
                    if (x[i] <= b[i].0 + 1e-12 && g[i] > 0.0)
                        || (x[i] >= b[i].1 - 1e-12 && g[i] < 0.0)
                    {
                        *pi = 0.0;
                    }
                }
            }
            let mut sd_alpha = 1.0;
            for _ in 0..24 {
                for i in 0..d {
                    x_next[i] = x[i] + sd_alpha * sd_dir[i];
                }
                project(&mut x_next);
                if let Ok((fn_val, gn_val)) = eval(&x_next) {
                    evals += 1;
                    if fn_val.is_finite() && gn_val.iter().all(|v| v.is_finite()) && fn_val < f {
                        f_next = fn_val;
                        g_next = gn_val;
                        s_hist.clear();
                        y_hist.clear();
                        rho_hist.clear();
                        gamma = 1.0;
                        accepted = true;
                        break;
                    }
                } else {
                    evals += 1;
                }
                sd_alpha *= 0.5;
            }
            if !accepted {
                break;
            }
        }

        let s: Vec<f64> = x_next.iter().zip(x.iter()).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = g_next.iter().zip(g.iter()).map(|(a, b)| a - b).collect();
        let sy = dot(&s, &y);
        let f_change = (f - f_next).abs();
        let step_inf = inf_norm(&s);
        x = x_next;
        f = f_next;
        g = g_next;

        let g_inf = proj_grad_norm(&x, &g);
        if g_inf <= opts.grad_tol
            || (f_change <= opts.rel_tol * (1.0 + f.abs()) && g_inf <= 1e-4)
            || (step_inf <= 1e-13 && g_inf <= 1e-4)
        {
            converged = true;
            break;
        }
        if sy > 1e-12 * dot(&s, &s).sqrt() * dot(&y, &y).sqrt() {
            let yy = dot(&y, &y);
            if yy > 0.0 {
                gamma = sy / yy;
            }
            if s_hist.len() == m {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s);
            y_hist.push(y);
            rho_hist.push(1.0 / sy);
        }
    }

    let g_neg: Vec<f64> = g.iter().map(|&v| -v).collect();
    let g_inf = proj_grad_norm(&x, &g);
    Ok(OptimResult {
        params: x,
        log_lik: -f,
        grad: g_neg,
        grad_inf_norm: g_inf,
        iterations: iters,
        converged,
        evaluations: evals,
    })
}

/// Builds a block-diagonal initial inverse-Hessian preconditioner placing `ols_vcov` (`k x k`)
/// in the upper-left frontier-slope block and `diag_tail` on the remaining `d - k` variance/shape
/// parameters. Dramatically accelerates BFGS convergence on unscaled real-world regressors.
pub fn precond_from_ols_vcov(ols_vcov: &DenseMatrix, d: usize, diag_tail: f64) -> DenseMatrix {
    let mut h0 = DenseMatrix::zeros(d, d);
    let k = ols_vcov.rows.min(d);
    for r in 0..k {
        for c in 0..k {
            h0.set(r, c, ols_vcov.get(r, c));
        }
    }
    for i in k..d {
        h0.set(i, i, diag_tail);
    }
    h0
}

/// Runs multi-start BFGS/L-BFGS over a list of candidate initializations and returns the best
/// converged (or highest log-likelihood) result.
pub fn multi_start_maximize<F>(
    starts: &[Vec<f64>],
    opts: &OptimOptions,
    mut eval: F,
) -> Result<OptimResult, SfError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), SfError>,
{
    if starts.is_empty() {
        return Err(SfError::InvalidInput(
            "multi_start_maximize requires at least one start vector".to_string(),
        ));
    }
    let mut best: Option<OptimResult> = None;
    let mut total_evals = 0usize;
    let mut last_err: Option<SfError> = None;

    for (idx, s) in starts.iter().enumerate() {
        // Screen secondary starts with a short probe when a converged solution already exists;
        // if a secondary start heads into a distinct or higher-likelihood basin, polish it fully.
        let run_res = if idx > 0 && best.as_ref().is_some_and(|b| b.converged) {
            let mut probe_opts = opts.clone();
            probe_opts.max_iter = opts.max_iter.min(20);
            match minimize_lbfgs(s, &probe_opts, &mut eval) {
                Ok(probe) => {
                    total_evals += probe.evaluations;
                    let same_basin = if let Some(prev) = &best {
                        let dist = probe
                            .params
                            .iter()
                            .zip(prev.params.iter())
                            .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()));
                        dist < 0.05 && probe.log_lik <= prev.log_lik + 1e-7
                    } else {
                        false
                    };
                    if probe.converged || same_basin {
                        Ok(probe)
                    } else {
                        let mut polish_opts = opts.clone();
                        polish_opts.init_h_inv = None;
                        let mut polish = minimize_lbfgs(&probe.params, &polish_opts, &mut eval)?;
                        polish.iterations += probe.iterations;
                        polish.evaluations += probe.evaluations;
                        Ok(polish)
                    }
                }
                Err(e) => Err(e),
            }
        } else {
            minimize_lbfgs(s, opts, &mut eval)
        };

        match run_res {
            Ok(res) => {
                total_evals += res.evaluations;
                let take = match &best {
                    None => true,
                    Some(prev) => {
                        if res.converged && !prev.converged {
                            res.log_lik >= prev.log_lik - 1e-4
                        } else if !res.converged && prev.converged {
                            res.log_lik > prev.log_lik + 1e-2
                        } else {
                            res.log_lik > prev.log_lik
                        }
                    }
                };
                if take {
                    best = Some(res);
                }
            }
            Err(e) => {
                last_err = Some(e);
            }
        }
    }

    match best {
        Some(mut r) => {
            r.evaluations = total_evals;
            Ok(r)
        }
        None => match last_err {
            Some(e) => Err(e),
            None => Err(SfError::ConvergenceFailure(
                "all multi-start runs failed".to_string(),
            )),
        },
    }
}

/// Computes central finite-difference Hessian of negative log-likelihood `-ll(theta)`
/// from analytical gradients `grad_nll(theta)` and returns the asymptotic covariance matrix
/// `H^-1` alongside standard errors.
pub fn hessian_covariance<F>(
    theta: &[f64],
    mut grad_nll: F,
) -> Result<(DenseMatrix, Vec<f64>, bool), SfError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, SfError>,
{
    let d = theta.len();
    let mut hess = DenseMatrix::zeros(d, d);
    let mut x = theta.to_vec();
    for j in 0..d {
        let h = 1e-5 * (1.0 + theta[j].abs());
        x[j] = theta[j] + h;
        let gp = grad_nll(&x)?;
        x[j] = theta[j] - h;
        let gm = grad_nll(&x)?;
        x[j] = theta[j];
        let inv_2h = 0.5 / h;
        for i in 0..d {
            hess.set(i, j, (gp[i] - gm[i]) * inv_2h);
        }
    }
    hess.symmetrize()?;
    let (cov, repaired) = hess.robust_spd_inv()?;
    let mut se = Vec::with_capacity(d);
    for i in 0..d {
        se.push(cov.get(i, i).max(0.0).sqrt());
    }
    Ok((cov, se, repaired))
}

/// Computes the requested VCE covariance matrix (`Oim`, `Opg`, `Robust`, or `Cluster`)
/// from the inverse-Hessian bread `oim_cov` (`d x d`) and unit-level score matrix `scores` (`M x d`).
/// When `vce == VceType::Cluster`, `clusters` maps each score row `0..M` to a cluster identifier;
/// if `clusters` is `None`, each row of `scores` is treated as its own cluster (e.g. panel-level scores).
pub fn apply_vce(
    oim_cov: &DenseMatrix,
    scores: &DenseMatrix,
    vce: VceType,
    clusters: Option<&[usize]>,
) -> Result<(DenseMatrix, Vec<f64>, bool), SfError> {
    let d = oim_cov.rows;
    if scores.cols != d {
        return Err(SfError::InvalidInput(format!(
            "score matrix cols {} != parameter dimension {d}",
            scores.cols
        )));
    }
    let m_rows = scores.rows;
    if m_rows < 2 {
        return Err(SfError::InvalidInput(
            "score-based VCE requires at least 2 score units".to_string(),
        ));
    }

    let (cov, repaired) = match vce {
        VceType::Oim => (oim_cov.clone(), false),
        VceType::Opg => {
            let opg = scores.transpose_mul(scores)?;
            opg.robust_spd_inv()?
        }
        VceType::Robust => {
            let mut meat = scores.transpose_mul(scores)?;
            let scale = (m_rows as f64) / ((m_rows - 1) as f64);
            for v in &mut meat.data {
                *v *= scale;
            }
            (sandwich_vcov(oim_cov, &meat)?, false)
        }
        VceType::Cluster => {
            let mut meat = DenseMatrix::zeros(d, d);
            let n_clusters = if let Some(cl) = clusters {
                if cl.len() != m_rows {
                    return Err(SfError::InvalidInput(format!(
                        "clusters length {} != score rows {m_rows}",
                        cl.len()
                    )));
                }
                let mut grouped: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
                for (r, &cid) in cl.iter().enumerate() {
                    let entry = grouped.entry(cid).or_insert_with(|| vec![0.0; d]);
                    let s_row = scores.row(r);
                    for j in 0..d {
                        entry[j] += s_row[j];
                    }
                }
                let g_cnt = grouped.len();
                if g_cnt < 2 {
                    return Err(SfError::InvalidInput(format!(
                        "cluster VCE requires at least 2 clusters, got {g_cnt}"
                    )));
                }
                for sg in grouped.values() {
                    for (r, &sr) in sg.iter().enumerate().take(d) {
                        for (c, &sc) in sg.iter().enumerate().take(d).skip(r) {
                            let add = sr * sc;
                            meat.add_assign(r, c, add);
                            if r != c {
                                meat.add_assign(c, r, add);
                            }
                        }
                    }
                }
                g_cnt
            } else {
                meat = scores.transpose_mul(scores)?;
                m_rows
            };
            let scale = (n_clusters as f64) / ((n_clusters - 1) as f64);
            for v in &mut meat.data {
                *v *= scale;
            }
            (sandwich_vcov(oim_cov, &meat)?, false)
        }
    };

    let mut se = Vec::with_capacity(d);
    for i in 0..d {
        se.push(cov.get(i, i).max(0.0).sqrt());
    }
    Ok((cov, se, repaired))
}
