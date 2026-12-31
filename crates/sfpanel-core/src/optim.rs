use crate::error::SfError;
use crate::linalg::DenseMatrix;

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
}

impl Default for OptimOptions {
    fn default() -> Self {
        Self {
            max_iter: 300,
            grad_tol: 1e-7,
            rel_tol: 1e-12,
            lbfgs_memory: 12,
            bounds: None,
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

    let mut h_inv = DenseMatrix::identity(d);
    let mut converged = proj_grad_norm(&x, &g) <= opts.grad_tol;
    let mut iters = 0usize;

    for iter in 0..opts.max_iter {
        if converged {
            break;
        }
        iters = iter + 1;

        // Search direction p = -H_inv * g (zeroing active bound components)
        let hg = h_inv.matvec(&g)?;
        let mut p: Vec<f64> = hg.iter().map(|&v| -v).collect();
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
            // Reset Hessian approximation to scaled identity
            h_inv = DenseMatrix::identity(d);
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

        // Clamp step direction norm to prevent extreme parameter leaps in exponential variances
        let p_inf = inf_norm(&p);
        let init_alpha = if p_inf > 4.0 { 4.0 / p_inf } else { 1.0 };

        // Armijo backtracking line search with projection
        let mut alpha = init_alpha;
        let c1 = 1e-4;
        let mut accepted = false;
        let mut x_next = vec![0.0; d];
        let mut f_next = f;
        let mut g_next = g.clone();

        for _ls in 0..32 {
            for i in 0..d {
                x_next[i] = x[i] + alpha * p[i];
            }
            project(&mut x_next);
            let dir_step = dot(
                &g,
                &x_next
                    .iter()
                    .zip(x.iter())
                    .map(|(a, b)| a - b)
                    .collect::<Vec<_>>(),
            );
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
            // Try pure steepest descent step if BFGS direction stalled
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
            let rho = 1.0 / sy;
            if iter == 0 {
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
            let dir_step = dot(
                &g,
                &x_next
                    .iter()
                    .zip(x.iter())
                    .map(|(a, b)| a - b)
                    .collect::<Vec<_>>(),
            );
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

    for s in starts {
        match minimize_lbfgs(s, opts, &mut eval) {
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
