#!/usr/bin/env Rscript
# Same-host R 4.6.2 benchmark for sfpanel-rs using vectorized analytical LL & gradients
# with base R optim(..., method = "BFGS") across:
#   1. cms_exp        : Real CMS FY 2024 Hospital Cost Frontier (Exponential, N = 2,977)
#   2. chilean_pl_tn  : Real Chilean Manufacturing Panel Pitt-Lee TN (N = 2,544, 497 plants)
#   3. chilean_tre    : Real Chilean Manufacturing Panel Greene TRE Halton SMLE (R = 100)
#   4. scale_cms_100k : 100,000-row Hospital Cost Frontier (Exponential)

suppressPackageStartupMessages({
  library(data.table)
})

args <- commandArgs(trailingOnly = TRUE)
scale_csv <- if (length(args) >= 1) args[1] else ""
n_runs <- if (length(args) >= 2) as.integer(args[2]) else 7L
out_json <- if (length(args) >= 3) args[3] else ""

inv_mills <- function(x) {
  lp <- pnorm(x, log.p = TRUE)
  exp(dnorm(x, log = TRUE) - lp)
}

halton_normal_draws <- function(n_panels, n_draws, skip = 20L) {
  total <- n_panels * n_draws
  offset <- max(skip, 15L)
  idx <- offset + seq_len(total)
  res <- numeric(total)
  f <- 0.5
  n <- idx
  while (any(n > 0)) {
    res <- res + (n %% 2L) * f
    n <- n %/% 2L
    f <- f * 0.5
  }
  u <- pmin(pmax(res, 1e-12), 1.0 - 1e-12)
  matrix(qnorm(u), nrow = n_panels, ncol = n_draws, byrow = TRUE)
}

fit_cs_exp <- function(y, X, s = -1.0) {
  kx <- ncol(X)
  ols <- lm.fit(X, y)
  s2 <- sum(ols$residuals^2) / (length(y) - kx)
  th0 <- c(unname(ols$coefficients), log(max(1e-5, 0.55 * s2)), log(max(1e-5, 0.45 * s2)))

  fn <- function(th) {
    beta <- th[1:kx]
    tu <- th[kx + 1]; tv <- th[kx + 2]
    if (abs(tu) > 60 || abs(tv) > 60) return(1e30)
    su2 <- exp(tu); sv2 <- exp(tv)
    su <- sqrt(su2); sv <- sqrt(sv2)
    e <- y - as.vector(X %*% beta)
    a <- -s * e / sv - sv / su
    ll <- sum(-log(su) + 0.5 * sv2 / su2 + s * e / su + pnorm(a, log.p = TRUE))
    if (!is.finite(ll)) 1e30 else -ll
  }
  gr <- function(th) {
    beta <- th[1:kx]
    tu <- th[kx + 1]; tv <- th[kx + 2]
    su2 <- exp(tu); sv2 <- exp(tv)
    su <- sqrt(su2); sv <- sqrt(sv2)
    e <- y - as.vector(X %*% beta)
    a <- -s * e / sv - sv / su
    ma <- inv_mills(a)
    d_e <- s / su - ma * (s / sv)
    d_tu <- -0.5 - 0.5 * sv2 / su2 - 0.5 * s * e / su + 0.5 * ma * (sv / su)
    d_tv <- 0.5 * sv2 / su2 + ma * (0.5 * s * e / sv - 0.5 * sv / su)
    g <- c(-as.vector(crossprod(X, d_e)), sum(d_tu), sum(d_tv))
    -g
  }
  lo <- c(rep(-1e6, kx), -12.0, -12.0)
  hi <- c(rep(1e6, kx), 10.0, 10.0)
  opt <- nlminb(th0, fn, gradient = gr, lower = lo, upper = hi,
                control = list(iter.max = 300, eval.max = 400, rel.tol = 1e-13))
  list(theta = opt$par, log_lik = -opt$objective, converged = (opt$convergence == 0L))
}

fit_pl_tn <- function(y, X, ids, s = 1.0) {
  kx <- ncol(X)
  grp <- as.integer(factor(ids))
  n_panels <- max(grp)
  t_lens <- tabulate(grp, nbins = n_panels)
  ols <- lm.fit(X, y)
  s2 <- sum(ols$residuals^2) / (length(y) - kx)
  th0 <- c(unname(ols$coefficients), log(max(1e-5, 0.55 * s2)), log(max(1e-5, 0.45 * s2)), 0.05)

  fn <- function(th) {
    beta <- th[1:kx]
    tu <- th[kx + 1]; tv <- th[kx + 2]; mu <- th[kx + 3]
    if (abs(tu) > 60 || abs(tv) > 60) return(1e30)
    su2 <- exp(tu); sv2 <- exp(tv)
    su <- sqrt(su2); sv <- sqrt(sv2)
    e <- y - as.vector(X %*% beta)
    s_ee <- rowsum(e * e, grp, reorder = FALSE)[, 1]
    s_e <- rowsum(e, grp, reorder = FALSE)[, 1]
    d_i <- sv2 + su2 * t_lens
    sqrt_d <- sqrt(d_i)
    a1 <- (mu * sv) / (su * sqrt_d)
    a2 <- (s * su * s_e) / (sv * sqrt_d)
    a <- a1 - a2
    b <- mu / su
    ll <- sum(
      -0.5 * t_lens * log(2 * pi)
      - 0.5 * (t_lens - 1) * tv
      - 0.5 * log(d_i)
      - 0.5 * s_ee / sv2
      - 0.5 * (mu * mu) / su2
      + 0.5 * a * a
      + pnorm(a, log.p = TRUE)
      - pnorm(b, log.p = TRUE)
    )
    if (!is.finite(ll)) 1e30 else -ll
  }
  gr <- function(th) {
    beta <- th[1:kx]
    tu <- th[kx + 1]; tv <- th[kx + 2]; mu <- th[kx + 3]
    su2 <- exp(tu); sv2 <- exp(tv)
    su <- sqrt(su2); sv <- sqrt(sv2)
    e <- y - as.vector(X %*% beta)
    s_ee <- rowsum(e * e, grp, reorder = FALSE)[, 1]
    s_e <- rowsum(e, grp, reorder = FALSE)[, 1]
    d_i <- sv2 + su2 * t_lens
    sqrt_d <- sqrt(d_i)
    a1 <- (mu * sv) / (su * sqrt_d)
    a2 <- (s * su * s_e) / (sv * sqrt_d)
    a <- a1 - a2
    b <- mu / su
    lam_a <- inv_mills(a)
    lam_b <- inv_mills(b)
    kappa_a <- a + lam_a
    kappa_c <- (kappa_a * s * su / (sv * sqrt_d))[grp]
    d_e <- -e / sv2 - kappa_c
    da_dtu <- -0.5 * a1 * (1 + su2 * t_lens / d_i) - 0.5 * a2 * (sv2 / d_i)
    da_dtv <- 0.5 * a1 * (su2 * t_lens / d_i) + 0.5 * a2 * (1 + sv2 / d_i)
    g_tu <- sum(-0.5 * (su2 * t_lens) / d_i + 0.5 * (mu * mu) / su2 + kappa_a * da_dtu + 0.5 * lam_b * b)
    g_tv <- sum(-0.5 * (t_lens - 1) - 0.5 * sv2 / d_i + 0.5 * s_ee / sv2 + kappa_a * da_dtv)
    g_mu <- sum(-mu / su2 + kappa_a * (sv / (su * sqrt_d)) - lam_b / su)
    -c(-as.vector(crossprod(X, d_e)), g_tu, g_tv, g_mu)
  }
  opt <- optim(th0, fn, gr, method = "BFGS", control = list(maxit = 300, reltol = 1e-13))
  list(theta = opt$par, log_lik = -opt$value, converged = (opt$convergence == 0L))
}

fit_tre_halton <- function(y, X, ids, n_draws = 100L, s = 1.0) {
  kx <- ncol(X)
  grp <- as.integer(factor(ids))
  n_panels <- max(grp)
  draws <- halton_normal_draws(n_panels, n_draws, skip = 20L)
  draws_obs <- draws[grp, , drop = FALSE]
  ols <- lm.fit(X, y)
  s2 <- sum(ols$residuals^2) / (length(y) - kx)
  th0 <- c(unname(ols$coefficients), log(max(1e-5, 0.35 * s2)), log(max(1e-5, 0.35 * s2)), log(max(1e-5, 0.30 * s2)))

  fn_gr <- function(th, need_grad = FALSE) {
    beta <- th[1:kx]
    tu <- th[kx + 1]; tv <- th[kx + 2]; ta <- th[kx + 3]
    if (abs(tu) > 60 || abs(tv) > 60 || abs(ta) > 60) {
      return(if (need_grad) rep(0, kx + 3) else 1e30)
    }
    su2 <- exp(tu); sv2 <- exp(tv); sa <- exp(0.5 * ta)
    s2 <- su2 + sv2; sig <- sqrt(s2); lam <- sqrt(su2) / sqrt(sv2)
    c_const <- -0.5 * log(0.5 * pi) - 0.5 * log(s2)
    base_e <- y - as.vector(X %*% beta)
    alpha_obs <- sa * draws_obs
    E <- base_e - alpha_obs
    A <- -s * E * (lam / sig)
    lf_obs <- c_const + pnorm(A, log.p = TRUE) - 0.5 * (E * E) / s2
    lf_pr <- rowsum(lf_obs, grp, reorder = FALSE)
    max_lf <- apply(lf_pr, 1L, max)
    w_pr <- exp(lf_pr - max_lf)
    sum_w <- rowSums(w_pr)
    ll <- sum(max_lf + log(sum_w) - log(n_draws))
    if (!need_grad) return(if (!is.finite(ll)) 1e30 else -ll)
    post_w <- w_pr / sum_w
    pw_obs <- post_w[grp, , drop = FALSE]
    ma <- inv_mills(A)
    d_e <- -ma * (s * lam / sig) - E / s2
    w_de <- rowSums(pw_obs * d_e)
    d_tu <- -0.5 * su2 / s2 + ma * (0.5 * A * sv2 / s2) + 0.5 * (E * E) * su2 / (s2 * s2)
    d_tv <- -0.5 * sv2 / s2 - ma * (0.5 * A * (su2 + 2 * sv2) / s2) + 0.5 * (E * E) * sv2 / (s2 * s2)
    d_ta <- -0.5 * d_e * alpha_obs
    -c(-as.vector(crossprod(X, w_de)), sum(pw_obs * d_tu), sum(pw_obs * d_tv), sum(pw_obs * d_ta))
  }
  opt <- optim(th0, function(th) fn_gr(th, FALSE), function(th) fn_gr(th, TRUE),
               method = "BFGS", control = list(maxit = 250, reltol = 1e-12))
  list(theta = opt$par, log_lik = -opt$value, converged = (opt$convergence == 0L))
}

time_fn <- function(f, runs) {
  invisible(f()) # warmup
  ts <- numeric(runs)
  res <- NULL
  for (i in seq_len(runs)) {
    t0 <- proc.time()[["elapsed"]]
    res <- f()
    ts[i] <- (proc.time()[["elapsed"]] - t0) * 1000.0
  }
  list(median_ms = median(ts), min_ms = min(ts), max_ms = max(ts),
       log_lik = res$log_lik, theta = res$theta, converged = res$converged)
}

results <- list()

# 1. CMS FY 2024 Hospital Cost Frontier (Exponential)
cms <- fread("data/cms_hcris_fy2024_sth.csv")
y_cms <- log(cms$total_costs)
X_cms <- cbind(1.0, log(cms$discharges), log(cms$outpatient_charges), log(cms$beds), log(cms$wage_fte))
results$cms_exp <- time_fn(function() fit_cs_exp(y_cms, X_cms, s = -1.0), n_runs)

# 2. Chilean Panel Pitt-Lee TN
chil <- fread("data/chilean.csv")
y_ch <- chil$Y
X_ch <- cbind(1.0, chil$sX, chil$fX1, chil$fX2, chil$pX)
results$chilean_pl_tn <- time_fn(function() fit_pl_tn(y_ch, X_ch, chil$idvar, s = 1.0), n_runs)

# 3. Chilean Panel TRE Halton SMLE (R = 100; 3 runs if slow, else n_runs)
results$chilean_tre <- time_fn(function() fit_tre_halton(y_ch, X_ch, chil$idvar, n_draws = 100L, s = 1.0), min(n_runs, 5L))

# 4. Large-Scale 100,000-row Hospital Cost Frontier
if (nzchar(scale_csv) && file.exists(scale_csv)) {
  sc <- fread(scale_csv)
  y_sc <- sc$ln_cost
  X_sc <- cbind(1.0, sc$ln_disch, sc$ln_op, sc$ln_beds, sc$ln_wage)
  results$scale_cms_100k <- time_fn(function() fit_cs_exp(y_sc, X_sc, s = -1.0), n_runs)
}

# Manual JSON serialization (zero external package dependency)
fmt_num <- function(x) sprintf("%.15g", x)
to_json_item <- function(name, r) {
  th <- paste(vapply(r$theta, fmt_num, ""), collapse = ",")
  sprintf('"%s":{"median_ms":%.4f,"min_ms":%.4f,"max_ms":%.4f,"log_lik":%.15f,"converged":%s,"theta":[%s]}',
          name, r$median_ms, r$min_ms, r$max_ms, r$log_lik, ifelse(r$converged, "true", "false"), th)
}
body <- paste(mapply(to_json_item, names(results), results), collapse = ",\n  ")
txt <- sprintf("{\n  \"r_version\": \"%s\",\n  \"workloads\": {\n  %s\n  }\n}\n", R.version.string, body)
if (nzchar(out_json)) {
  writeLines(txt, out_json)
} else {
  cat(txt)
}
