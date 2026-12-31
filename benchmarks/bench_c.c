/*
 * Symmetric C11 multi-threaded benchmark harness for sfpanel-rs.
 * Compiled with: clang -O3 -mcpu=native -pthread benchmarks/bench_c.c -lm -o benchmarks/bench_c
 *
 * Implements the exact same analytical log-likelihood, analytical gradient,
 * BFGS optimizer, and multi-threaded pthreads evaluation as sfpanel-core for:
 *   1. cs_exp   : Cross-sectional Exponential Cost/Production Frontier
 *   2. pl_tn    : Unbalanced Panel Pitt-Lee (1981) Truncated-Normal Frontier
 *   3. tre      : Panel Greene (2005) True Random Effects Halton QMC SMLE
 *
 * Reads a compact binary workload file written by run_benchmarks.py, runs warmup +
 * timed in-process runs via clock_gettime(CLOCK_MONOTONIC), and prints JSON.
 */

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#define INV_SQRT_2PI 0.39894228040143267794
#define LN_SQRT_2PI 0.91893853320467274178
#define INV_SQRT_2 0.70710678118654752440

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline double asymp_rem(double x) {
    double inv_x2 = 1.0 / (x * x);
    return inv_x2 * (1.0 - inv_x2 * (3.0 - inv_x2 * (15.0 - inv_x2 * (105.0 - inv_x2 * 945.0))));
}

static inline void log_phi_and_mills(double x, double *lp_out, double *m_out) {
    if (x > 8.5) {
        double tail = 0.5 * erfc(x * INV_SQRT_2);
        *lp_out = log1p(-tail);
        *m_out = (INV_SQRT_2PI * exp(-0.5 * x * x)) / (1.0 - tail);
    } else if (x >= -25.0) {
        double p = 0.5 * erfc(-x * INV_SQRT_2);
        if (p > 0.0) {
            *lp_out = log(p);
            *m_out = (INV_SQRT_2PI * exp(-0.5 * x * x)) / p;
            return;
        }
        double r = asymp_rem(x);
        *lp_out = -0.5 * x * x - LN_SQRT_2PI - log(-x) + log1p(-r);
        *m_out = -x / (1.0 - r);
    } else {
        double r = asymp_rem(x);
        *lp_out = -0.5 * x * x - LN_SQRT_2PI - log(-x) + log1p(-r);
        *m_out = -x / (1.0 - r);
    }
}

typedef struct {
    int mode; /* 0 = cs_exp, 1 = pl_tn, 2 = tre */
    int n_obs;
    int k_x;
    int n_panels;
    int n_draws;
    int n_threads;
    double s; /* +1.0 production, -1.0 cost */
    double *y;
    double *x;        /* n_obs x k_x row-major */
    int32_t *offsets; /* n_panels + 1 */
    double *draws;    /* n_panels * n_draws */
} Workload;

/* ---------- Parallel Cross-Section Exponential ---------- */
typedef struct {
    const Workload *w;
    const double *theta;
    int start;
    int end;
    double ll;
    double grad[32];
} CsExpTask;

static void *cs_exp_worker(void *arg) {
    CsExpTask *t = (CsExpTask *)arg;
    const Workload *w = t->w;
    const int k_x = w->k_x;
    const double *beta = t->theta;
    const double tau_u = t->theta[k_x];
    const double tau_v = t->theta[k_x + 1];
    const double su2 = exp(tau_u);
    const double sv2 = exp(tau_v);
    const double su = sqrt(su2);
    const double sv = sqrt(sv2);
    const double inv_su = 1.0 / su;
    const double inv_sv = 1.0 / sv;
    const double sv_over_su = sv * inv_su;
    const double sv2_over_su2 = sv2 / su2;
    const double c_const = -log(su) + 0.5 * sv2_over_su2;
    const double s_inv_su = w->s * inv_su;
    const double s_inv_sv = w->s * inv_sv;

    double ll = 0.0;
    double g[32];
    memset(g, 0, sizeof(double) * (size_t)(k_x + 2));
    double g_tu = 0.0, g_tv = 0.0;

    for (int i = t->start; i < t->end; ++i) {
        const double *xr = w->x + (size_t)i * (size_t)k_x;
        double xb = 0.0;
        for (int j = 0; j < k_x; ++j) xb += xr[j] * beta[j];
        double e = w->y[i] - xb;
        double se_sv = s_inv_sv * e;
        double se_su = s_inv_su * e;
        double a = -se_sv - sv_over_su;
        double lp_a, m_a;
        log_phi_and_mills(a, &lp_a, &m_a);
        ll += c_const + se_su + lp_a;
        double d_e = s_inv_su - m_a * s_inv_sv;
        for (int j = 0; j < k_x; ++j) g[j] -= d_e * xr[j];
        g_tu += -0.5 - 0.5 * sv2_over_su2 - 0.5 * se_su + 0.5 * m_a * sv_over_su;
        g_tv += 0.5 * sv2_over_su2 + 0.5 * m_a * (se_sv - sv_over_su);
    }
    g[k_x] = g_tu;
    g[k_x + 1] = g_tv;
    t->ll = ll;
    memcpy(t->grad, g, sizeof(double) * (size_t)(k_x + 2));
    return NULL;
}

static int eval_cs_exp(const Workload *w, const double *theta, double *ll_out, double *grad_out) {
    int d = w->k_x + 2;
    if (fabs(theta[w->k_x]) > 60.0 || fabs(theta[w->k_x + 1]) > 60.0) return -1;
    int nt = (w->n_obs >= 4096 && w->n_threads > 1) ? w->n_threads : 1;
    if (nt > 8) nt = 8;
    if (nt == 1) {
        CsExpTask t;
        t.w = w;
        t.theta = theta;
        t.start = 0;
        t.end = w->n_obs;
        cs_exp_worker(&t);
        *ll_out = t.ll;
        memcpy(grad_out, t.grad, sizeof(double) * (size_t)d);
        return isfinite(t.ll) ? 0 : -1;
    }
    CsExpTask tasks[8];
    pthread_t th[8];
    int chunk = (w->n_obs + nt - 1) / nt;
    int launched = 0;
    for (int p = 0; p < nt; ++p) {
        int s = p * chunk;
        int e = s + chunk;
        if (e > w->n_obs) e = w->n_obs;
        if (s >= e) continue;
        tasks[launched].w = w;
        tasks[launched].theta = theta;
        tasks[launched].start = s;
        tasks[launched].end = e;
        pthread_create(&th[launched], NULL, cs_exp_worker, &tasks[launched]);
        launched++;
    }
    double ll = 0.0;
    memset(grad_out, 0, sizeof(double) * (size_t)d);
    for (int p = 0; p < launched; ++p) {
        pthread_join(th[p], NULL);
        ll += tasks[p].ll;
        for (int j = 0; j < d; ++j) grad_out[j] += tasks[p].grad[j];
    }
    *ll_out = ll;
    return isfinite(ll) ? 0 : -1;
}

/* ---------- Panel Pitt-Lee Truncated-Normal ---------- */
static int eval_pl_tn(const Workload *w, const double *theta, double *ll_out, double *grad_out) {
    int k_x = w->k_x;
    int d = k_x + 3;
    const double *beta = theta;
    double tau_u = theta[k_x];
    double tau_v = theta[k_x + 1];
    double mu = theta[k_x + 2];
    if (fabs(tau_u) > 60.0 || fabs(tau_v) > 60.0) return -1;

    double su2 = exp(tau_u);
    double sv2 = exp(tau_v);
    double inv_sv2 = 1.0 / sv2;
    double su = sqrt(su2);
    double sv = sqrt(sv2);
    double inv_su = 1.0 / su;
    double inv_su2 = 1.0 / su2;
    double b = mu * inv_su;
    double log_phi_b, lam_b;
    log_phi_and_mills(b, &log_phi_b, &lam_b);
    double ln_2pi = log(2.0 * M_PI);
    double s = w->s;
    double mu2_over_su2 = (mu * mu) * inv_su2;
    double half_lam_b_b = 0.5 * lam_b * b;

    double ll = 0.0;
    memset(grad_out, 0, sizeof(double) * (size_t)d);
    double e_buf[64];

    for (int p = 0; p < w->n_panels; ++p) {
        int r0 = w->offsets[p];
        int r1 = w->offsets[p + 1];
        int t_len = r1 - r0;
        double s_ee = 0.0, s_e = 0.0;
        for (int r = 0; r < t_len; ++r) {
            const double *xr = w->x + (size_t)(r0 + r) * (size_t)k_x;
            double xb = 0.0;
            for (int j = 0; j < k_x; ++j) xb += xr[j] * beta[j];
            double e = w->y[r0 + r] - xb;
            s_ee += e * e;
            s_e += e;
            e_buf[r] = e;
        }
        double d_i = sv2 + su2 * (double)t_len;
        double inv_di = 1.0 / d_i;
        double sqrt_d = sqrt(d_i);
        double inv_sqrt_d = 1.0 / sqrt_d;
        double a1 = (mu * sv) * inv_su * inv_sqrt_d;
        double a2 = (s * su * s_e) / (sv * sqrt_d);
        double a = a1 - a2;
        double lp_a, lam_a;
        log_phi_and_mills(a, &lp_a, &lam_a);
        double kappa_a = a + lam_a;

        double li = -0.5 * (double)t_len * ln_2pi - 0.5 * (double)(t_len - 1) * tau_v
                    - 0.5 * log(d_i) - 0.5 * s_ee * inv_sv2 - 0.5 * mu2_over_su2 + 0.5 * a * a
                    + lp_a - log_phi_b;
        if (!isfinite(li)) return -1;
        ll += li;

        double kappa_c = kappa_a * (s * su) / (sv * sqrt_d);
        for (int r = 0; r < t_len; ++r) {
            double d_e = -e_buf[r] * inv_sv2 - kappa_c;
            const double *xr = w->x + (size_t)(r0 + r) * (size_t)k_x;
            for (int j = 0; j < k_x; ++j) grad_out[j] -= d_e * xr[j];
        }
        double su2_t_over_di = (su2 * (double)t_len) * inv_di;
        double sv2_over_di = sv2 * inv_di;
        double da_dtu = -0.5 * a1 * (1.0 + su2_t_over_di) - 0.5 * a2 * sv2_over_di;
        double da_dtv = 0.5 * a1 * su2_t_over_di + 0.5 * a2 * (1.0 + sv2_over_di);

        grad_out[k_x] += -0.5 * su2_t_over_di + 0.5 * mu2_over_su2 + kappa_a * da_dtu + half_lam_b_b;
        grad_out[k_x + 1] += -0.5 * (double)(t_len - 1) - 0.5 * sv2_over_di + 0.5 * s_ee * inv_sv2 + kappa_a * da_dtv;
        grad_out[k_x + 2] += -mu * inv_su2 + kappa_a * (sv * inv_su * inv_sqrt_d) - lam_b * inv_su;
    }
    *ll_out = ll;
    return isfinite(ll) ? 0 : -1;
}

/* ---------- Parallel Panel TRE Halton SMLE ---------- */
typedef struct {
    const Workload *w;
    const double *theta;
    int start;
    int end;
    double ll;
    double grad[32];
    int err;
} TreTask;

static void *tre_worker(void *arg) {
    TreTask *t = (TreTask *)arg;
    const Workload *w = t->w;
    const int k_x = w->k_x;
    const int d = k_x + 3;
    const int R = w->n_draws;
    const double *beta = t->theta;
    const double tau_u = t->theta[k_x];
    const double tau_v = t->theta[k_x + 1];
    const double tau_a = t->theta[k_x + 2];
    const double su2 = exp(tau_u);
    const double sv2 = exp(tau_v);
    const double sa = exp(0.5 * tau_a);
    const double s2 = su2 + sv2;
    const double inv_s2 = 1.0 / s2;
    const double inv_s2_sq = inv_s2 * inv_s2;
    const double sig = sqrt(s2);
    const double lam = sqrt(su2) / sqrt(sv2);
    const double c_const = -0.5 * log(0.5 * M_PI) - 0.5 * log(s2);
    const double c_a = -w->s * lam / sig;
    const double c_de = w->s * lam / sig;
    const double c_tu_0 = -0.5 * su2 * inv_s2;
    const double c_tu_m = 0.5 * sv2 * inv_s2;
    const double c_tu_e2 = 0.5 * su2 * inv_s2_sq;
    const double c_tv_0 = -0.5 * sv2 * inv_s2;
    const double c_tv_m = -0.5 * (su2 + 2.0 * sv2) * inv_s2;
    const double c_tv_e2 = 0.5 * sv2 * inv_s2_sq;
    const double ln_r = log((double)R);

    double *lf_buf = (double *)malloc(sizeof(double) * (size_t)R);
    double *g_flat = (double *)malloc(sizeof(double) * (size_t)(R * d));
    double base_e[64];
    double ll = 0.0;
    double g_tot[32];
    memset(g_tot, 0, sizeof(double) * (size_t)d);
    t->err = 0;

    for (int p = t->start; p < t->end; ++p) {
        int r0 = w->offsets[p];
        int r1 = w->offsets[p + 1];
        int t_len = r1 - r0;
        const double *dr = w->draws + (size_t)p * (size_t)R;

        for (int r = 0; r < t_len; ++r) {
            const double *xr = w->x + (size_t)(r0 + r) * (size_t)k_x;
            double xb = 0.0;
            for (int j = 0; j < k_x; ++j) xb += xr[j] * beta[j];
            base_e[r] = w->y[r0 + r] - xb;
        }

        double max_lf = -1e300;
        for (int rd = 0; rd < R; ++rd) {
            double alpha_r = sa * dr[rd];
            double *gr = g_flat + (size_t)rd * (size_t)d;
            memset(gr, 0, sizeof(double) * (size_t)d);
            double lf = 0.0, g_tu = 0.0, g_tv = 0.0, g_ta = 0.0;
            for (int ti = 0; ti < t_len; ++ti) {
                double e = base_e[ti] - alpha_r;
                double a = c_a * e;
                double lp_a, m_a;
                log_phi_and_mills(a, &lp_a, &m_a);
                double e2 = e * e;
                lf += c_const + lp_a - 0.5 * e2 * inv_s2;
                double d_e = -m_a * c_de - e * inv_s2;
                const double *xr = w->x + (size_t)(r0 + ti) * (size_t)k_x;
                for (int j = 0; j < k_x; ++j) gr[j] -= d_e * xr[j];
                double ma_a = m_a * a;
                g_tu += c_tu_0 + ma_a * c_tu_m + e2 * c_tu_e2;
                g_tv += c_tv_0 + ma_a * c_tv_m + e2 * c_tv_e2;
                g_ta -= 0.5 * d_e * alpha_r;
            }
            gr[k_x] = g_tu;
            gr[k_x + 1] = g_tv;
            gr[k_x + 2] = g_ta;
            if (lf > max_lf) max_lf = lf;
            lf_buf[rd] = lf;
        }
        double sum_exp = 0.0;
        for (int rd = 0; rd < R; ++rd) {
            double wt = exp(lf_buf[rd] - max_lf);
            sum_exp += wt;
            lf_buf[rd] = wt;
        }
        double li = max_lf + log(sum_exp) - ln_r;
        if (!isfinite(li)) {
            t->err = -1;
            break;
        }
        ll += li;
        double inv_sum = 1.0 / sum_exp;
        for (int rd = 0; rd < R; ++rd) {
            double wr = lf_buf[rd] * inv_sum;
            const double *gr = g_flat + (size_t)rd * (size_t)d;
            for (int j = 0; j < d; ++j) g_tot[j] += wr * gr[j];
        }
    }
    free(lf_buf);
    free(g_flat);
    t->ll = ll;
    memcpy(t->grad, g_tot, sizeof(double) * (size_t)d);
    return NULL;
}

static int eval_tre(const Workload *w, const double *theta, double *ll_out, double *grad_out) {
    int d = w->k_x + 3;
    if (fabs(theta[w->k_x]) > 60.0 || fabs(theta[w->k_x + 1]) > 60.0 || fabs(theta[w->k_x + 2]) > 60.0)
        return -1;
    int nt = (w->n_panels * w->n_draws >= 20000 && w->n_threads > 1) ? w->n_threads : 1;
    if (nt > 8) nt = 8;
    if (nt == 1) {
        TreTask t;
        t.w = w;
        t.theta = theta;
        t.start = 0;
        t.end = w->n_panels;
        tre_worker(&t);
        *ll_out = t.ll;
        memcpy(grad_out, t.grad, sizeof(double) * (size_t)d);
        return t.err;
    }
    TreTask tasks[8];
    pthread_t th[8];
    int chunk = (w->n_panels + nt - 1) / nt;
    int launched = 0;
    for (int p = 0; p < nt; ++p) {
        int s = p * chunk;
        int e = s + chunk;
        if (e > w->n_panels) e = w->n_panels;
        if (s >= e) continue;
        tasks[launched].w = w;
        tasks[launched].theta = theta;
        tasks[launched].start = s;
        tasks[launched].end = e;
        pthread_create(&th[launched], NULL, tre_worker, &tasks[launched]);
        launched++;
    }
    double ll = 0.0;
    int err = 0;
    memset(grad_out, 0, sizeof(double) * (size_t)d);
    for (int p = 0; p < launched; ++p) {
        pthread_join(th[p], NULL);
        if (tasks[p].err != 0) err = -1;
        ll += tasks[p].ll;
        for (int j = 0; j < d; ++j) grad_out[j] += tasks[p].grad[j];
    }
    *ll_out = ll;
    return err;
}

static int eval_nll_grad(const Workload *w, const double *theta, double *nll, double *ng) {
    double ll = 0.0;
    int d = (w->mode == 0) ? (w->k_x + 2) : (w->k_x + 3);
    int rc = 0;
    if (w->mode == 0) rc = eval_cs_exp(w, theta, &ll, ng);
    else if (w->mode == 1) rc = eval_pl_tn(w, theta, &ll, ng);
    else rc = eval_tre(w, theta, &ll, ng);
    if (rc != 0) return -1;
    *nll = -ll;
    for (int j = 0; j < d; ++j) ng[j] = -ng[j];
    return 0;
}

static int bfgs_solve(const Workload *w, int d, const double *start, double *x_out, double *ll_out) {
    double x[32], x_next[32], g[32], g_next[32], p[32], s[32], y[32], hy[32];
    double H[32 * 32];
    memcpy(x, start, sizeof(double) * (size_t)d);
    double f = 0.0;
    if (eval_nll_grad(w, x, &f, g) != 0) return -1;
    memset(H, 0, sizeof(double) * (size_t)(d * d));
    for (int i = 0; i < d; ++i) H[i * d + i] = 1.0;

    for (int iter = 0; iter < 300; ++iter) {
        double g_inf = 0.0;
        for (int i = 0; i < d; ++i) if (fabs(g[i]) > g_inf) g_inf = fabs(g[i]);
        if (g_inf <= 1e-7) break;

        double slope = 0.0, g_norm2 = 0.0;
        for (int i = 0; i < d; ++i) {
            double sum = 0.0;
            for (int j = 0; j < d; ++j) sum += H[i * d + j] * g[j];
            p[i] = -sum;
            slope += g[i] * p[i];
            g_norm2 += g[i] * g[i];
        }
        if (!isfinite(slope) || slope >= -1e-16 * sqrt(g_norm2)) {
            memset(H, 0, sizeof(double) * (size_t)(d * d));
            for (int i = 0; i < d; ++i) {
                H[i * d + i] = 1.0;
                p[i] = -g[i];
            }
            slope = -g_norm2;
            if (slope >= 0.0) break;
        }
        double p_inf = 0.0;
        for (int i = 0; i < d; ++i) if (fabs(p[i]) > p_inf) p_inf = fabs(p[i]);
        double alpha = (p_inf > 4.0) ? (4.0 / p_inf) : 1.0;
        int accepted = 0;
        double f_next = f;
        for (int ls = 0; ls < 32; ++ls) {
            for (int i = 0; i < d; ++i) x_next[i] = x[i] + alpha * p[i];
            if (eval_nll_grad(w, x_next, &f_next, g_next) == 0 &&
                (f_next <= f + 1e-4 * alpha * slope || f_next < f)) {
                accepted = 1;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) break;

        double sy = 0.0, ss = 0.0, yy = 0.0;
        for (int i = 0; i < d; ++i) {
            s[i] = x_next[i] - x[i];
            y[i] = g_next[i] - g[i];
            sy += s[i] * y[i];
            ss += s[i] * s[i];
            yy += y[i] * y[i];
        }
        double f_chg = fabs(f - f_next);
        memcpy(x, x_next, sizeof(double) * (size_t)d);
        memcpy(g, g_next, sizeof(double) * (size_t)d);
        f = f_next;

        double g_inf2 = 0.0;
        for (int i = 0; i < d; ++i) if (fabs(g[i]) > g_inf2) g_inf2 = fabs(g[i]);
        if (g_inf2 <= 1e-7 || (f_chg <= 1e-12 * (1.0 + fabs(f)) && g_inf2 <= 1e-4)) break;

        if (sy > 1e-12 * sqrt(ss) * sqrt(yy)) {
            double rho = 1.0 / sy;
            if (iter == 0 && yy > 0.0) {
                double sc = sy / yy;
                memset(H, 0, sizeof(double) * (size_t)(d * d));
                for (int i = 0; i < d; ++i) H[i * d + i] = sc;
            }
            double yhy = 0.0;
            for (int i = 0; i < d; ++i) {
                double sum = 0.0;
                for (int j = 0; j < d; ++j) sum += H[i * d + j] * y[j];
                hy[i] = sum;
                yhy += y[i] * sum;
            }
            double coef = rho + rho * rho * yhy;
            for (int i = 0; i < d; ++i) {
                for (int j = i; j < d; ++j) {
                    double upd = H[i * d + j] + coef * s[i] * s[j] - rho * (hy[i] * s[j] + s[i] * hy[j]);
                    H[i * d + j] = upd;
                    H[j * d + i] = upd;
                }
            }
        }
    }
    memcpy(x_out, x, sizeof(double) * (size_t)d);
    *ll_out = -f;
    return 0;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: bench_c <workload.bin> [runs=9] [threads=8] [eval_only=0]\n");
        return 1;
    }
    int runs = (argc >= 3) ? atoi(argv[2]) : 9;
    int threads = (argc >= 4) ? atoi(argv[3]) : 8;
    int eval_only = (argc >= 5) ? atoi(argv[4]) : 0;

    FILE *fp = fopen(argv[1], "rb");
    if (!fp) {
        perror("fopen");
        return 1;
    }
    int32_t hdr[6]; /* mode, n_obs, k_x, n_panels, n_draws, n_starts */
    if (fread(hdr, sizeof(int32_t), 6, fp) != 6) return 2;
    double s_sign = 1.0;
    if (fread(&s_sign, sizeof(double), 1, fp) != 1) return 2;

    Workload w;
    w.mode = hdr[0];
    w.n_obs = hdr[1];
    w.k_x = hdr[2];
    w.n_panels = hdr[3];
    w.n_draws = hdr[4];
    w.n_threads = threads;
    w.s = s_sign;
    int n_starts = hdr[5];
    int d = (w.mode == 0) ? (w.k_x + 2) : (w.k_x + 3);

    w.y = (double *)malloc(sizeof(double) * (size_t)w.n_obs);
    w.x = (double *)malloc(sizeof(double) * (size_t)(w.n_obs * w.k_x));
    w.offsets = NULL;
    w.draws = NULL;
    double *starts = (double *)malloc(sizeof(double) * (size_t)(n_starts * d));

    if (fread(w.y, sizeof(double), (size_t)w.n_obs, fp) != (size_t)w.n_obs) return 3;
    if (fread(w.x, sizeof(double), (size_t)(w.n_obs * w.k_x), fp) != (size_t)(w.n_obs * w.k_x)) return 3;
    if (w.mode >= 1) {
        w.offsets = (int32_t *)malloc(sizeof(int32_t) * (size_t)(w.n_panels + 1));
        if (fread(w.offsets, sizeof(int32_t), (size_t)(w.n_panels + 1), fp) != (size_t)(w.n_panels + 1)) return 3;
    }
    if (w.mode == 2) {
        w.draws = (double *)malloc(sizeof(double) * (size_t)(w.n_panels * w.n_draws));
        if (fread(w.draws, sizeof(double), (size_t)(w.n_panels * w.n_draws), fp) != (size_t)(w.n_panels * w.n_draws)) return 3;
    }
    if (fread(starts, sizeof(double), (size_t)(n_starts * d), fp) != (size_t)(n_starts * d)) return 3;
    fclose(fp);

    double best_x[32];
    double best_ll = -1e300;
    double *times = (double *)malloc(sizeof(double) * (size_t)runs);

    /* Warmup */
    if (eval_only > 0) {
        double nll = 0.0, ng[32];
        eval_nll_grad(&w, starts, &nll, ng);
        for (int r = 0; r < runs; ++r) {
            double t0 = now_ms();
            for (int rep = 0; rep < eval_only; ++rep) {
                eval_nll_grad(&w, starts, &nll, ng);
            }
            times[r] = (now_ms() - t0) / (double)eval_only;
            best_ll = -nll;
            memcpy(best_x, ng, sizeof(double) * (size_t)d);
        }
    } else {
        for (int run = -1; run < runs; ++run) {
            double t0 = now_ms();
            double run_best_ll = -1e300;
            double run_best_x[32];
            for (int st = 0; st < n_starts; ++st) {
                double cx[32], cll = -1e300;
                if (bfgs_solve(&w, d, starts + (size_t)st * (size_t)d, cx, &cll) == 0 && cll > run_best_ll) {
                    run_best_ll = cll;
                    memcpy(run_best_x, cx, sizeof(double) * (size_t)d);
                }
            }
            /* Compute central FD Hessian (2*d gradient evals, matching sfpanel-core) */
            double x_tmp[32], nll_tmp = 0.0, gp[32], gm[32];
            memcpy(x_tmp, run_best_x, sizeof(double) * (size_t)d);
            for (int j = 0; j < d; ++j) {
                double h = 1e-5 * (1.0 + fabs(run_best_x[j]));
                x_tmp[j] = run_best_x[j] + h;
                eval_nll_grad(&w, x_tmp, &nll_tmp, gp);
                x_tmp[j] = run_best_x[j] - h;
                eval_nll_grad(&w, x_tmp, &nll_tmp, gm);
                x_tmp[j] = run_best_x[j];
            }
            double dt = now_ms() - t0;
            if (run >= 0) times[run] = dt;
            best_ll = run_best_ll;
            memcpy(best_x, run_best_x, sizeof(double) * (size_t)d);
        }
    }

    qsort(times, (size_t)runs, sizeof(double), cmp_double);
    double med = (runs % 2 == 1) ? times[runs / 2] : 0.5 * (times[runs / 2 - 1] + times[runs / 2]);
    printf("{\"runs\":%d,\"threads\":%d,\"median_ms\":%.6f,\"min_ms\":%.6f,\"max_ms\":%.6f,\"log_lik\":%.15f,\"theta\":[",
           runs, threads, med, times[0], times[runs - 1], best_ll);
    for (int j = 0; j < d; ++j) printf("%s%.15g", (j > 0 ? "," : ""), best_x[j]);
    printf("]}\n");

    free(times);
    free(starts);
    free(w.y);
    free(w.x);
    free(w.offsets);
    free(w.draws);
    return 0;
}
