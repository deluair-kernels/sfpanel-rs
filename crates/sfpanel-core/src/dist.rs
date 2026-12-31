use std::f64::consts::{LN_2, PI, SQRT_2};

use crate::error::SfError;
use crate::linalg::DenseMatrix;

const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Standard normal probability density function `phi(x)`.
#[inline]
pub fn norm_pdf(x: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Complementary error function `erfc(x)` using rational Chebyshev approximation (Cody 1969, ~1e-15).
pub fn erfc_approx(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_nan() {
            f64::NAN
        } else if x.is_sign_positive() {
            0.0
        } else {
            2.0
        };
    }
    let ax = x.abs();
    let res = if ax < 0.46875 {
        const A: [f64; 5] = [
            3.161_123_743_870_565_5,
            1.138_641_541_510_501_6e2,
            3.774_852_376_853_02e2,
            3.209_377_589_138_469_5e3,
            1.857_777_061_846_031_5e-1,
        ];
        const B: [f64; 4] = [
            2.360_129_095_234_412_1e1,
            2.440_246_379_344_441_7e2,
            1.282_616_526_077_372_3e3,
            2.844_236_833_439_171e3,
        ];
        let z = ax * ax;
        let num = (((A[4] * z + A[0]) * z + A[1]) * z + A[2]) * z + A[3];
        let den = (((z + B[0]) * z + B[1]) * z + B[2]) * z + B[3];
        1.0 - ax * (num / den)
    } else if ax < 4.0 {
        const C: [f64; 9] = [
            5.641_884_969_886_701e-1,
            8.883_149_794_388_375,
            6.611_919_063_714_163e1,
            2.986_351_381_974_001e2,
            8.819_522_212_417_69e2,
            1.712_047_612_634_070_6e3,
            2.051_078_377_826_071_5e3,
            1.230_339_354_797_997_2e3,
            2.153_115_354_744_038_5e-8,
        ];
        const D: [f64; 8] = [
            1.574_492_611_070_983_5e1,
            1.176_939_508_913_125e2,
            5.371_811_018_620_099e2,
            1.621_389_574_566_690_2e3,
            3.290_799_235_733_459_6e3,
            4.362_619_090_143_247e3,
            3.439_367_674_143_721_6e3,
            1.230_339_354_803_749_4e3,
        ];
        let mut num = C[8];
        for &c in &C[..8] {
            num = num * ax + c;
        }
        let mut den = 1.0;
        for &d in &D {
            den = den * ax + d;
        }
        let ysq = (ax * 16.0).floor() / 16.0;
        let del = (ax - ysq) * (ax + ysq);
        (-ysq * ysq).exp() * (-del).exp() * (num / den)
    } else if ax < 26.6 {
        const P: [f64; 6] = [
            3.053_266_349_612_323_4e-1,
            3.603_448_999_498_044_4e-1,
            1.257_817_261_112_292_5e-1,
            1.608_378_514_874_228e-2,
            6.587_491_615_298_378e-4,
            1.631_538_713_730_209_8e-2,
        ];
        const Q: [f64; 5] = [
            2.568_520_192_289_822,
            1.872_952_849_923_460_5,
            5.279_051_029_514_285e-1,
            6.051_834_131_244_132e-2,
            2.335_204_976_268_691_9e-3,
        ];
        let z = 1.0 / (ax * ax);
        let mut num = P[5];
        for &p in &P[..5] {
            num = num * z + p;
        }
        let mut den = 1.0;
        for &q in &Q {
            den = den * z + q;
        }
        let rat = z * num / den;
        let base = (INV_SQRT_2PI * SQRT_2 - rat) / ax;
        let ysq = (ax * 16.0).floor() / 16.0;
        let del = (ax - ysq) * (ax + ysq);
        (-ysq * ysq).exp() * (-del).exp() * base
    } else {
        0.0
    };
    if x < 0.0 {
        2.0 - res
    } else {
        res
    }
}

/// Standard normal cumulative distribution function `Phi(x)`.
#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * erfc_approx(-x / SQRT_2)
}

/// Asymptotic tail series `r(x)` such that `Phi(x) = -phi(x)/x * (1 - r(x))` for `x <= -20`.
#[inline]
fn asymptotic_mills_rem(x: f64) -> f64 {
    let inv_x2 = 1.0 / (x * x);
    inv_x2 * (1.0 - inv_x2 * (3.0 - inv_x2 * (15.0 - inv_x2 * (105.0 - inv_x2 * 945.0))))
}

/// Log of standard normal CDF `ln(Phi(x))` without underflow in extreme left tails.
#[inline]
pub fn log_norm_cdf(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_nan() {
            f64::NAN
        } else if x.is_sign_positive() {
            0.0
        } else {
            f64::NEG_INFINITY
        };
    }
    log_phi_and_mills(x).0
}

/// Inverse Mills ratio `lambda(x) = phi(x) / Phi(x)` and its first two derivatives
/// `(lambda(x), lambda'(x), lambda''(x))`, numerically stable across `(-inf, +inf)`.
#[inline]
pub fn inv_mills_with_derivs(x: f64) -> (f64, f64, f64) {
    let lam = if x >= -25.0 {
        let p = norm_cdf(x);
        if p > 0.0 {
            norm_pdf(x) / p
        } else {
            -x
        }
    } else {
        let r = asymptotic_mills_rem(x);
        -x / (1.0 - r)
    };
    let x_plus_lam = if x >= -25.0 {
        x + lam
    } else {
        let r = asymptotic_mills_rem(x);
        (-x * r) / (1.0 - r)
    };
    let d1 = -lam * x_plus_lam;
    // lambda''(x) = -(x + 2 * lambda(x)) * lambda'(x) - lambda(x)
    //Wait: d/dx [-lam * (x + lam)] = -d1 * (x + lam) - lam * (1 + d1)
    let d2 = -d1 * x_plus_lam - lam * (1.0 + d1);
    (lam, d1, d2)
}

/// Scaled complementary error function `erfcx(t) = exp(t^2) * erfc(t)` for `t >= 0.46875`
/// using Cody (1969) rational Chebyshev approximations (~1e-15 relative accuracy, ZERO `exp` calls).
#[inline(always)]
fn erfcx_pos_ge(t: f64) -> f64 {
    if t < 4.0 {
        const C: [f64; 9] = [
            5.641_884_969_886_701e-1,
            8.883_149_794_388_375,
            6.611_919_063_714_163e1,
            2.986_351_381_974_001e2,
            8.819_522_212_417_69e2,
            1.712_047_612_634_070_6e3,
            2.051_078_377_826_071_5e3,
            1.230_339_354_797_997_2e3,
            2.153_115_354_744_038_5e-8,
        ];
        const D: [f64; 8] = [
            1.574_492_611_070_983_5e1,
            1.176_939_508_913_125e2,
            5.371_811_018_620_099e2,
            1.621_389_574_566_690_2e3,
            3.290_799_235_733_459_6e3,
            4.362_619_090_143_247e3,
            3.439_367_674_143_721_6e3,
            1.230_339_354_803_749_4e3,
        ];
        let num = (((((((C[8] * t + C[0]) * t + C[1]) * t + C[2]) * t + C[3]) * t + C[4]) * t
            + C[5])
            * t
            + C[6])
            * t
            + C[7];
        let den = (((((((t + D[0]) * t + D[1]) * t + D[2]) * t + D[3]) * t + D[4]) * t + D[5]) * t
            + D[6])
            * t
            + D[7];
        num / den
    } else {
        const P: [f64; 6] = [
            3.053_266_349_612_323_4e-1,
            3.603_448_999_498_044_4e-1,
            1.257_817_261_112_292_5e-1,
            1.608_378_514_874_228e-2,
            6.587_491_615_298_378e-4,
            1.631_538_713_730_209_8e-2,
        ];
        const Q: [f64; 5] = [
            2.568_520_192_289_822,
            1.872_952_849_923_460_5,
            5.279_051_029_514_285e-1,
            6.051_834_131_244_132e-2,
            2.335_204_976_268_691_9e-3,
        ];
        let z = 1.0 / (t * t);
        let num = ((((P[5] * z + P[0]) * z + P[1]) * z + P[2]) * z + P[3]) * z + P[4];
        let den = ((((z + Q[0]) * z + Q[1]) * z + Q[2]) * z + Q[3]) * z + Q[4];
        (INV_SQRT_2PI * SQRT_2 - z * num / den) / t
    }
}

/// Fused computation of `(ln(Phi(x)), phi(x) / Phi(x))` using scaled `erfcx` cancellation:
/// - Left tail (`x <= -0.663`): ZERO `exp()` calls (`exp(-x^2/2)` cancels analytically).
/// - Center & right tail: at most ONE `exp()` call.
#[inline(always)]
pub fn log_phi_and_mills(x: f64) -> (f64, f64) {
    let t = x.abs() * INV_SQRT_2;
    if t >= 0.46875 {
        let ex = erfcx_pos_ge(t);
        if x < 0.0 {
            let lp = -LN_2 - 0.5 * x * x + ex.ln();
            let mills = SQRT_2_OVER_PI / ex;
            (lp, mills)
        } else {
            let e_neg = (-0.5 * x * x).exp();
            let tail = 0.5 * e_neg * ex;
            let lp = (-tail).ln_1p();
            let mills = (INV_SQRT_2PI * e_neg) / (1.0 - tail);
            (lp, mills)
        }
    } else {
        const A: [f64; 5] = [
            3.161_123_743_870_565_5,
            1.138_641_541_510_501_6e2,
            3.774_852_376_853_02e2,
            3.209_377_589_138_469_5e3,
            1.857_777_061_846_031_5e-1,
        ];
        const B: [f64; 4] = [
            2.360_129_095_234_412_1e1,
            2.440_246_379_344_441_7e2,
            1.282_616_526_077_372_3e3,
            2.844_236_833_439_171e3,
        ];
        let z = t * t;
        let num = (((A[4] * z + A[0]) * z + A[1]) * z + A[2]) * z + A[3];
        let den = (((z + B[0]) * z + B[1]) * z + B[2]) * z + B[3];
        let erf_val = t * (num / den);
        let p = if x >= 0.0 {
            0.5 + 0.5 * erf_val
        } else {
            0.5 - 0.5 * erf_val
        };
        let mills = (INV_SQRT_2PI * (-0.5 * x * x).exp()) / p;
        (p.ln(), mills)
    }
}

/// Inverse Mills ratio `phi(x) / Phi(x)`.
#[inline]
pub fn inv_mills(x: f64) -> f64 {
    log_phi_and_mills(x).1
}

/// Standard normal quantile `Phi^-1(p)` for `0 < p < 1` (Acklam + Halley refinement).
pub fn inv_norm_cdf(p: f64) -> Result<f64, SfError> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(SfError::InvalidInput(format!(
            "inv_norm_cdf requires 0 < p < 1, got {p}"
        )));
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Two Halley refinement steps
    for _ in 0..2 {
        let err = norm_cdf(x) - p;
        let pdf = norm_pdf(x);
        if pdf > 0.0 {
            let u = err / pdf;
            x -= u / (1.0 + 0.5 * x * u);
        }
    }
    Ok(x)
}

/// Computes `Phi^-1(1 - exp(log_upper))` without cancellation when `log_upper << 0`.
pub fn inv_norm_cdf_log_upper(log_upper: f64) -> Result<f64, SfError> {
    if !log_upper.is_finite() || log_upper >= 0.0 {
        return Err(SfError::InvalidInput(format!(
            "inv_norm_cdf_log_upper requires finite log_upper < 0, got {log_upper}"
        )));
    }
    if log_upper > -LN_2 {
        let p_lower = -log_upper.exp_m1();
        return inv_norm_cdf(p_lower.clamp(1e-300, 1.0 - 1e-16));
    }
    if log_upper >= -650.0 {
        let q = log_upper.exp();
        return Ok(-inv_norm_cdf(q)?);
    }
    // Extreme upper tail: solve log_norm_cdf(-z) = log_upper via Newton
    let neg_2l = -2.0 * log_upper;
    let mut z = (neg_2l - (2.0 * PI * neg_2l).ln()).max(1.0).sqrt();
    for _ in 0..6 {
        let f = log_norm_cdf(-z) - log_upper;
        let lam = inv_mills(-z);
        z += f / lam;
    }
    Ok(z)
}

/// Log-gamma function via Lanczos approximation (`g = 7`, 9 coefficients).
pub fn lgamma(x: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        let sin_pi_x = (PI * x).sin();
        return PI.ln() - sin_pi_x.abs().ln() - lgamma(1.0 - x);
    }
    let z = x - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + sum.ln()
}

/// Upper regularized incomplete gamma `Q(a, x)` for `a > 0, x >= 0`.
pub fn gamma_q(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if x < a + 1.0 {
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..300 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-15 {
                break;
            }
        }
        let p = sum * (-x + a * x.ln() - lgamma(a)).exp();
        (1.0 - p).clamp(0.0, 1.0)
    } else {
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / 1e-30;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=300 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < 1e-30 {
                d = 1e-30;
            }
            c = b + an / c;
            if c.abs() < 1e-30 {
                c = 1e-30;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-15 {
                break;
            }
        }
        ((-x + a * x.ln() - lgamma(a)).exp() * h).clamp(0.0, 1.0)
    }
}

/// Chi-squared survival function `P(chi2_df >= x)`.
pub fn chi2_sf(x: f64, df: usize) -> f64 {
    if x <= 0.0 || df == 0 {
        return 1.0;
    }
    if df == 1 {
        return erfc_approx((0.5 * x).sqrt()).clamp(0.0, 1.0);
    }
    gamma_q(0.5 * df as f64, 0.5 * x)
}

/// Mixed chi-squared LR test p-value `0.5 * P(chi2_1 >= lr)` (Kodde & Palm 1986 boundary test).
pub fn mixed_chi2_p_value(lr: f64) -> f64 {
    if !lr.is_finite() || lr <= 0.0 {
        1.0
    } else {
        0.5 * chi2_sf(lr, 1)
    }
}

/// Two-sided standard normal p-value `P(|Z| >= |z|)`.
#[inline]
pub fn two_sided_norm_p(z: f64) -> f64 {
    if !z.is_finite() {
        return 1.0;
    }
    erfc_approx(z.abs() / SQRT_2).clamp(0.0, 1.0)
}

/// Computes `n`-point Gauss-Hermite nodes and weights for `int exp(-x^2) f(x) dx`.
pub fn gauss_hermite(n: usize) -> Result<(Vec<f64>, Vec<f64>), SfError> {
    if n == 0 {
        return Err(SfError::InvalidInput(
            "gauss_hermite requires n >= 1".to_string(),
        ));
    }
    let mut jac = DenseMatrix::zeros(n, n);
    for i in 0..(n - 1) {
        let off = (0.5 * (i + 1) as f64).sqrt();
        jac.set(i, i + 1, off);
        jac.set(i + 1, i, off);
    }
    let (evals, evecs) = jac.sym_eigen()?;
    let sqrt_pi = PI.sqrt();
    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(n);
    for (i, &x) in evals.iter().enumerate() {
        let v0 = evecs.get(0, i);
        let w = sqrt_pi * v0 * v0;
        pairs.push((x, w));
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let nodes = pairs.iter().map(|p| p.0).collect();
    let weights = pairs.iter().map(|p| p.1).collect();
    Ok((nodes, weights))
}

const PRIMES: [u64; 16] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53];

/// Computes the scalar radical inverse of `index` in prime `base`.
#[inline]
fn radical_inverse(mut index: u64, base: u64) -> f64 {
    let mut inv_base = 1.0 / (base as f64);
    let mut f = inv_base;
    let mut res = 0.0;
    while index > 0 {
        let digit = index % base;
        res += (digit as f64) * f;
        index /= base;
        f *= inv_base;
        inv_base *= 1.0;
    }
    res
}

/// Generates `n_panels * n_draws` standard normal Halton QMC draws for `dim` independent dimensions.
/// Uses prime bases starting at `PRIMES[dim_idx]`, skipping the first `skip` sequence entries (default >= 15)
/// to avoid initial collinearity across primes.
pub fn halton_normal_draws(
    n_panels: usize,
    n_draws: usize,
    dim: usize,
    skip: usize,
) -> Result<Vec<f64>, SfError> {
    if dim == 0 || dim > PRIMES.len() {
        return Err(SfError::InvalidInput(format!(
            "halton_normal_draws supports 1..={} dimensions, got {dim}",
            PRIMES.len()
        )));
    }
    let total_per_dim = n_panels
        .checked_mul(n_draws)
        .ok_or_else(|| SfError::InvalidInput("draw count overflow".to_string()))?;
    let mut out = Vec::with_capacity(total_per_dim * dim);
    let offset = skip.max(15) as u64;
    for i in 0..total_per_dim {
        let idx = offset + (i as u64) + 1;
        for &base in PRIMES.iter().take(dim) {
            let u = radical_inverse(idx, base).clamp(1e-12, 1.0 - 1e-12);
            out.push(inv_norm_cdf(u)?);
        }
    }
    Ok(out)
}

/// Generates `n_panels * n_draws` uniform `(0, 1)` Halton QMC draws for `dim` dimensions.
pub fn halton_uniform_draws(
    n_panels: usize,
    n_draws: usize,
    dim: usize,
    skip: usize,
) -> Result<Vec<f64>, SfError> {
    if dim == 0 || dim > PRIMES.len() {
        return Err(SfError::InvalidInput(format!(
            "halton_uniform_draws supports 1..={} dimensions, got {dim}",
            PRIMES.len()
        )));
    }
    let total_per_dim = n_panels
        .checked_mul(n_draws)
        .ok_or_else(|| SfError::InvalidInput("draw count overflow".to_string()))?;
    let mut out = Vec::with_capacity(total_per_dim * dim);
    let offset = skip.max(15) as u64;
    for i in 0..total_per_dim {
        let idx = offset + (i as u64) + 1;
        for &base in PRIMES.iter().take(dim) {
            let u = radical_inverse(idx, base).clamp(1e-12, 1.0 - 1e-12);
            out.push(u);
        }
    }
    Ok(out)
}

/// OLS residual skewness diagnostics (Schmidt & Lin 1984 / Coelli 1995 M3T).
#[derive(Debug, Clone, PartialEq)]
pub struct SkewnessDiagnostics {
    /// Sample skewness `m3 / m2^(3/2)`.
    pub skewness: f64,
    /// Coelli (1995) `M3T` statistic (`N(0, 1)` under no inefficiency `H0: sigma_u = 0`).
    pub m3t_stat: f64,
    /// Two-sided p-value for `M3T`.
    pub m3t_p_value: f64,
    /// `true` if residual skewness has the wrong sign for the chosen frontier (`+` for production, `-` for cost).
    pub wrong_skewness: bool,
}

/// Computes OLS residual skewness diagnostics.
/// `frontier_sign = +1.0` for production (`e = v - u`, expected negative skew),
/// `frontier_sign = -1.0` for cost (`e = v + u`, expected positive skew).
pub fn ols_skewness_diagnostics(residuals: &[f64], frontier_sign: f64) -> SkewnessDiagnostics {
    let n = residuals.len() as f64;
    if residuals.is_empty() {
        return SkewnessDiagnostics {
            skewness: 0.0,
            m3t_stat: 0.0,
            m3t_p_value: 1.0,
            wrong_skewness: false,
        };
    }
    let mean = residuals.iter().sum::<f64>() / n;
    let mut m2 = 0.0;
    let mut m3 = 0.0;
    for &r in residuals {
        let d = r - mean;
        let d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
    }
    m2 /= n;
    m3 /= n;
    let sd = m2.max(1e-30).sqrt();
    let skewness = m3 / (sd * sd * sd);
    // Coelli (1995): M3T = m3 / sqrt(6 * m2^3 / N) = sqrt(N/6) * skewness
    let m3t_stat = (n / 6.0).sqrt() * skewness;
    let m3t_p_value = two_sided_norm_p(m3t_stat);
    let wrong_skewness = (frontier_sign * skewness) > 0.0;
    SkewnessDiagnostics {
        skewness,
        m3t_stat,
        m3t_p_value,
        wrong_skewness,
    }
}
