use sfpanel_core::{
    cross_section_loglik_and_grad, fit_cross_section, fit_panel, ols_skewness_diagnostics,
    optim::{minimize_lbfgs, OptimOptions},
    panel_loglik_and_grad, summarize_scores, CrossSectionDist, CrossSectionSpec, DenseMatrix,
    FrontierType, KlhMethod, PanelModel, PanelSpec, SfError,
};

struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().clamp(1e-12, 1.0 - 1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn assert_grad_matches_fd<F>(theta: &[f64], anal_grad: &[f64], tol: f64, mut f: F)
where
    F: FnMut(&[f64]) -> f64,
{
    let mut x = theta.to_vec();
    for (j, &ag) in anal_grad.iter().enumerate() {
        // 4th-order Richardson extrapolation eliminates O(h^2) truncation and minimizes roundoff
        let h = 1e-4 * (1.0 + theta[j].abs());
        x[j] = theta[j] + h;
        let fp1 = f(&x);
        x[j] = theta[j] - h;
        let fm1 = f(&x);
        x[j] = theta[j] + 0.5 * h;
        let fp2 = f(&x);
        x[j] = theta[j] - 0.5 * h;
        let fm2 = f(&x);
        x[j] = theta[j];
        let d1 = (fp1 - fm1) / (2.0 * h);
        let d2 = (fp2 - fm2) / h;
        let fd = (4.0 * d2 - d1) / 3.0;
        let diff = (ag - fd).abs();
        assert!(
            diff <= tol,
            "gradient mismatch at idx {j}: analytical={ag}, fd={fd}, diff={diff}"
        );
    }
}

#[test]
fn test_cross_section_analytical_gradients() {
    let mut rng = SplitMix64(101);
    let n = 40;
    let mut x = DenseMatrix::zeros(n, 3);
    let mut z_mu = DenseMatrix::zeros(n, 2);
    let mut z_u = DenseMatrix::zeros(n, 2);
    let mut w_v = DenseMatrix::zeros(n, 2);
    let mut y = Vec::with_capacity(n);

    for i in 0..n {
        let x1 = rng.normal();
        let x2 = rng.normal();
        let z1 = rng.normal();
        let w1 = 0.5 * rng.normal();
        x.set(i, 0, 1.0);
        x.set(i, 1, x1);
        x.set(i, 2, x2);
        z_mu.set(i, 0, 1.0);
        z_mu.set(i, 1, z1);
        z_u.set(i, 0, 1.0);
        z_u.set(i, 1, z1);
        w_v.set(i, 0, 1.0);
        w_v.set(i, 1, w1);
        let v = 0.25 * rng.normal();
        let u = 0.4 * rng.normal().abs();
        y.push(1.2 + 0.6 * x1 - 0.3 * x2 + v - u);
    }

    for &frontier in &[FrontierType::Production, FrontierType::Cost] {
        // Half-Normal heteroskedastic
        let mut spec_hn =
            CrossSectionSpec::new(y.clone(), x.clone(), frontier, CrossSectionDist::HalfNormal);
        spec_hn.z_u = Some(z_u.clone());
        spec_hn.w_v = Some(w_v.clone());
        let th_hn = vec![1.0, 0.5, -0.2, -1.2, 0.3, -2.0, 0.15];
        let (_ll, g_hn) = cross_section_loglik_and_grad(&spec_hn, &th_hn).expect("hn grad");
        assert_grad_matches_fd(&th_hn, &g_hn, 1e-7, |t| {
            cross_section_loglik_and_grad(&spec_hn, t).expect("ll").0
        });

        // Exponential heteroskedastic
        let mut spec_exp = CrossSectionSpec::new(
            y.clone(),
            x.clone(),
            frontier,
            CrossSectionDist::Exponential,
        );
        spec_exp.z_u = Some(z_u.clone());
        spec_exp.w_v = Some(w_v.clone());
        let th_exp = vec![1.0, 0.5, -0.2, -1.4, 0.25, -2.2, -0.1];
        let (_ll, g_exp) = cross_section_loglik_and_grad(&spec_exp, &th_exp).expect("exp grad");
        assert_grad_matches_fd(&th_exp, &g_exp, 1e-7, |t| {
            cross_section_loglik_and_grad(&spec_exp, t).expect("ll").0
        });

        // Truncated-Normal BC95 / Wang 2002
        let mut spec_tn = CrossSectionSpec::new(
            y.clone(),
            x.clone(),
            frontier,
            CrossSectionDist::TruncatedNormal,
        );
        spec_tn.z_mu = Some(z_mu.clone());
        spec_tn.z_u = Some(z_u.clone());
        spec_tn.w_v = Some(w_v.clone());
        let th_tn = vec![1.0, 0.5, -0.2, 0.2, -0.35, -1.3, 0.4, -2.1, 0.1];
        let (_ll, g_tn) = cross_section_loglik_and_grad(&spec_tn, &th_tn).expect("tn grad");
        assert_grad_matches_fd(&th_tn, &g_tn, 1e-7, |t| {
            cross_section_loglik_and_grad(&spec_tn, t).expect("ll").0
        });
    }
}

#[test]
fn test_production_vs_cost_symmetry_and_hs96_bounds() {
    let mut rng = SplitMix64(202);
    let n = 300;
    let mut x = DenseMatrix::zeros(n, 3);
    let mut y_prod = Vec::with_capacity(n);
    for i in 0..n {
        let x1 = rng.normal();
        let x2 = rng.normal();
        x.set(i, 0, 1.0);
        x.set(i, 1, x1);
        x.set(i, 2, x2);
        let v = 0.2 * rng.normal();
        let u = 0.45 * rng.normal().abs();
        y_prod.push(2.0 + 0.7 * x1 + 0.3 * x2 + v - u);
    }
    let y_cost: Vec<f64> = y_prod.iter().map(|&v| -v).collect();

    let fit_prod = fit_cross_section(&CrossSectionSpec::new(
        y_prod,
        x.clone(),
        FrontierType::Production,
        CrossSectionDist::HalfNormal,
    ))
    .expect("prod fit");
    let fit_cost = fit_cross_section(&CrossSectionSpec::new(
        y_cost,
        x,
        FrontierType::Cost,
        CrossSectionDist::HalfNormal,
    ))
    .expect("cost fit");

    assert!(fit_prod.converged && fit_cost.converged);
    assert!((fit_prod.log_lik - fit_cost.log_lik).abs() < 1e-8);
    assert!((fit_prod.sigma_u - fit_cost.sigma_u).abs() < 1e-6);
    assert!((fit_prod.sigma_v - fit_cost.sigma_v).abs() < 1e-6);
    for j in 0..3 {
        assert!((fit_prod.beta[j] + fit_cost.beta[j]).abs() < 1e-6);
    }
    for (sp, sc) in fit_prod.efficiency.iter().zip(fit_cost.efficiency.iter()) {
        assert!((sp.bc88_eff - sc.bc88_eff).abs() < 1e-6);
        assert!(sp.hs_u_lower >= 0.0);
        assert!(sp.hs_u_lower <= sp.hs_u_upper);
        assert!(sp.hs_eff_lower <= sp.hs_eff_upper);
        assert!(sp.hs_eff_upper <= 1.0);
        assert!(sp.hs_eff_lower <= sp.jlms_eff && sp.jlms_eff <= sp.hs_eff_upper);
    }
}

#[test]
fn test_wang_2002_non_monotonic_marginal_effects() {
    let mut rng = SplitMix64(303);
    let n = 800;
    let mut x = DenseMatrix::zeros(n, 3);
    let mut z_mat = DenseMatrix::zeros(n, 2);
    let mut y = Vec::with_capacity(n);

    // DGP where z1 increases mean mu (delta1 > 0) for negative z, OR decreases mu (delta1 < 0)
    // while increasing variance (gamma1 > 0) -> classic Wang (2002) U-shaped/non-monotonic effect!
    let delta_true = [-0.4, -1.2];
    let gamma_true = [-1.8, 1.5];
    for i in 0..n {
        let x1 = rng.normal();
        let x2 = rng.normal();
        let z1 = -2.0 + 4.0 * rng.uniform(); // spans [-2, 2]
        x.set(i, 0, 1.0);
        x.set(i, 1, x1);
        x.set(i, 2, x2);
        z_mat.set(i, 0, 1.0);
        z_mat.set(i, 1, z1);

        let mu_i = delta_true[0] + delta_true[1] * z1;
        let su_i = (0.5 * (gamma_true[0] + gamma_true[1] * z1)).exp();
        // Rejection sample u_i ~ N+(mu_i, su_i^2)
        let u_i = loop {
            let cand = mu_i + su_i * rng.normal();
            if cand >= 0.0 {
                break cand;
            }
        };
        let v_i = 0.15 * rng.normal();
        y.push(1.5 + 0.5 * x1 + 0.4 * x2 + v_i - u_i);
    }

    let mut spec = CrossSectionSpec::new(
        y,
        x,
        FrontierType::Production,
        CrossSectionDist::TruncatedNormal,
    );
    spec.z_mu = Some(z_mat.clone());
    spec.z_u = Some(z_mat);
    spec.z_mu_names = Some(vec!["_cons".into(), "z1".into()]);
    spec.z_u_names = Some(vec!["_cons".into(), "z1".into()]);

    let fit = fit_cross_section(&spec).expect("wang2002 fit");
    assert!(fit.converged);
    assert_eq!(fit.marginal_effects.len(), 1);
    let me = &fit.marginal_effects[0];
    assert_eq!(me.name, "z1");
    assert!(
        me.is_non_monotonic,
        "expected non-monotonic sign reversal in Wang (2002) marginal effects"
    );
    assert!(me.ame_mean_se.is_finite() && me.ame_mean_se > 0.0);

    // Verify analytical Wang (2002) derivative at every observation matches FD of E[u(z)]
    let d0 = fit.delta[0];
    let d1 = fit.delta[1];
    let g0 = fit.gamma[0];
    let g1 = fit.gamma[1];
    let expected_eu = |z: f64| -> f64 {
        let mu = d0 + d1 * z;
        let su = (0.5 * (g0 + g1 * z)).exp();
        let lam = sfpanel_core::inv_mills(mu / su);
        mu + su * lam
    };
    let h = 1e-6;
    for i in (0..n).step_by(25) {
        let z1 = spec.z_mu.as_ref().expect("z").get(i, 1);
        let fd = (expected_eu(z1 + h) - expected_eu(z1 - h)) / (2.0 * h);
        assert!(
            (me.obs_mean_effects[i] - fd).abs() < 1e-8,
            "Wang ME mismatch at obs {i}: {} vs {fd}",
            me.obs_mean_effects[i]
        );
    }
}

#[test]
fn test_panel_analytical_gradients() {
    let mut rng = SplitMix64(404);
    let n_firms = 12;
    let t_per = 4;
    let n = n_firms * t_per;
    let mut x = DenseMatrix::zeros(n, 2);
    let mut y = Vec::with_capacity(n);
    let mut ids = Vec::with_capacity(n);
    let mut time = Vec::with_capacity(n);

    for f in 0..n_firms {
        let alpha_i = 0.5 * rng.normal();
        for t in 0..t_per {
            let x1 = rng.normal();
            let x2 = rng.normal();
            x.set(f * t_per + t, 0, x1);
            x.set(f * t_per + t, 1, x2);
            ids.push(f);
            time.push(t as f64);
            y.push(alpha_i + 0.8 * x1 - 0.4 * x2 + 0.2 * rng.normal() - 0.3 * rng.normal().abs());
        }
    }

    // Pitt-Lee HN
    let sp_pl = PanelSpec::new(
        y.clone(),
        x.clone(),
        ids.clone(),
        time.clone(),
        FrontierType::Production,
        PanelModel::PittLeeHalfNormal,
    );
    let th_pl = vec![0.7, -0.3, -1.5, -2.0];
    let (_ll, g_pl) = panel_loglik_and_grad(&sp_pl, &th_pl).expect("pl grad");
    assert_grad_matches_fd(&th_pl, &g_pl, 1e-8, |t| {
        panel_loglik_and_grad(&sp_pl, t).expect("ll").0
    });

    // Pitt-Lee TN
    let sp_pl_tn = PanelSpec::new(
        y.clone(),
        x.clone(),
        ids.clone(),
        time.clone(),
        FrontierType::Production,
        PanelModel::PittLeeTruncNormal,
    );
    let th_pl_tn = vec![0.7, -0.3, -1.5, -2.0, 0.25];
    let (_ll, g_pl_tn) = panel_loglik_and_grad(&sp_pl_tn, &th_pl_tn).expect("pl_tn grad");
    assert_grad_matches_fd(&th_pl_tn, &g_pl_tn, 1e-8, |t| {
        panel_loglik_and_grad(&sp_pl_tn, t).expect("ll").0
    });

    // Battese-Coelli 92
    let sp_bc = PanelSpec::new(
        y.clone(),
        x.clone(),
        ids.clone(),
        time.clone(),
        FrontierType::Production,
        PanelModel::BatteseCoelli92,
    );
    let th_bc = vec![0.7, -0.3, -1.5, -2.0, 0.2, 0.08];
    let (_ll, g_bc) = panel_loglik_and_grad(&sp_bc, &th_bc).expect("bc92 grad");
    assert_grad_matches_fd(&th_bc, &g_bc, 1e-8, |t| {
        panel_loglik_and_grad(&sp_bc, t).expect("ll").0
    });

    // Karakaplan-Kutlu 2017 with k_end = 2 and k_end = 3 (testing off-diagonal L^-T * xi)
    for k_end in [2usize, 3] {
        let q_iv = k_end + 1;
        let mut x_end = DenseMatrix::zeros(n, k_end);
        let mut z_iv = DenseMatrix::zeros(n, q_iv);
        for r in 0..n {
            z_iv.set(r, 0, 1.0);
            for q in 1..q_iv {
                z_iv.set(r, q, rng.normal());
            }
            for m in 0..k_end {
                x_end.set(r, m, 0.3 * z_iv.get(r, m + 1) + 0.5 * rng.normal());
            }
        }
        let mut sp_kk = PanelSpec::new(
            y.clone(),
            x.clone(),
            ids.clone(),
            time.clone(),
            FrontierType::Production,
            PanelModel::KarakaplanKutlu2017,
        );
        sp_kk.x_endog = Some(x_end);
        sp_kk.z_iv = Some(z_iv);
        let n_pi = q_iv * k_end;
        let n_chol = k_end * (k_end + 1) / 2;
        let mut th_kk = vec![0.6, -0.3];
        for m in 0..k_end {
            th_kk.push(0.25 - 0.1 * (m as f64));
        }
        th_kk.push(-1.4); // gamma
        th_kk.push(-1.8); // omega
        for q in 0..n_pi {
            th_kk.push(0.15 * ((q % 3) as f64 - 1.0));
        }
        for r in 0..k_end {
            for c in 0..=r {
                th_kk.push(if r == c {
                    -0.4 + 0.1 * (r as f64)
                } else {
                    0.35
                });
            }
        }
        assert_eq!(th_kk.len(), 2 + k_end + 2 + n_pi + n_chol);
        let (_ll, g_kk) = panel_loglik_and_grad(&sp_kk, &th_kk).expect("kk grad");
        assert_grad_matches_fd(&th_kk, &g_kk, 1e-8, |t| {
            panel_loglik_and_grad(&sp_kk, t).expect("ll").0
        });
    }

    // TFE CSW 2014
    let sp_csw = PanelSpec::new(
        y.clone(),
        x.clone(),
        ids.clone(),
        time.clone(),
        FrontierType::Production,
        PanelModel::TfeChenSchmidtWang2014,
    );
    let th_csw = vec![0.75, -0.35, -1.6, -2.2];
    let (_ll, g_csw) = panel_loglik_and_grad(&sp_csw, &th_csw).expect("csw grad");
    assert_grad_matches_fd(&th_csw, &g_csw, 1e-7, |t| {
        panel_loglik_and_grad(&sp_csw, t).expect("ll").0
    });

    // TFE Dummy
    let sp_dum = PanelSpec::new(
        y.clone(),
        x.clone(),
        ids.clone(),
        time.clone(),
        FrontierType::Production,
        PanelModel::TfeDummy,
    );
    let (_ll, g_dum) = panel_loglik_and_grad(&sp_dum, &th_csw).expect("dummy grad");
    assert_grad_matches_fd(&th_csw, &g_dum, 1e-6, |t| {
        panel_loglik_and_grad(&sp_dum, t).expect("ll").0
    });

    // TRE Halton
    let mut sp_tre = PanelSpec::new(
        y.clone(),
        x.clone(),
        ids.clone(),
        time.clone(),
        FrontierType::Production,
        PanelModel::TreHalton,
    );
    sp_tre.n_draws = 50;
    let th_tre = vec![0.75, -0.35, -1.6, -2.2, -1.2];
    let (_ll, g_tre) = panel_loglik_and_grad(&sp_tre, &th_tre).expect("tre grad");
    assert_grad_matches_fd(&th_tre, &g_tre, 1e-7, |t| {
        panel_loglik_and_grad(&sp_tre, t).expect("ll").0
    });

    // KLH 2014 Joint SMLE
    let mut sp_klh = PanelSpec::new(
        y,
        x,
        ids,
        time,
        FrontierType::Production,
        PanelModel::KlhFourComponent,
    );
    sp_klh.n_draws = 50;
    let th_klh = vec![0.75, -0.35, -1.6, -2.2, -1.4, -1.5];
    let (_ll, g_klh) = panel_loglik_and_grad(&sp_klh, &th_klh).expect("klh grad");
    assert_grad_matches_fd(&th_klh, &g_klh, 1e-7, |t| {
        panel_loglik_and_grad(&sp_klh, t).expect("ll").0
    });
}

#[test]
fn test_csw2014_unbiased_vs_dummy_incidental_parameter_bias() {
    let mut rng = SplitMix64(505);
    let n_firms = 180;
    let t_per = 3; // Small T where Greene Dummy TFE suffers severe incidental parameter bias on sigma_v/sigma_u
    let n = n_firms * t_per;
    let mut x = DenseMatrix::zeros(n, 2);
    let mut y = Vec::with_capacity(n);
    let mut ids = Vec::with_capacity(n);
    let mut time = Vec::with_capacity(n);

    let true_su = 0.50;
    let true_sv = 0.30;
    for f in 0..n_firms {
        let alpha_i = 1.5 * rng.normal();
        for t in 0..t_per {
            let x1 = 0.5 * alpha_i + rng.normal(); // Correlated with alpha_i (fixed effects needed!)
            let x2 = rng.normal();
            let row = f * t_per + t;
            x.set(row, 0, x1);
            x.set(row, 1, x2);
            ids.push(f);
            time.push(t as f64);
            let v = true_sv * rng.normal();
            let u = true_su * rng.normal().abs();
            y.push(alpha_i + 1.2 * x1 - 0.7 * x2 + v - u);
        }
    }

    let fit_csw = fit_panel(&PanelSpec::new(
        y.clone(),
        x.clone(),
        ids.clone(),
        time.clone(),
        FrontierType::Production,
        PanelModel::TfeChenSchmidtWang2014,
    ))
    .expect("csw fit");

    let fit_dum = fit_panel(&PanelSpec::new(
        y,
        x,
        ids,
        time,
        FrontierType::Production,
        PanelModel::TfeDummy,
    ))
    .expect("dummy fit");

    assert!(fit_csw.converged);
    assert!((fit_csw.beta[0] - 1.2).abs() < 0.08);
    assert!((fit_csw.beta[1] + 0.7).abs() < 0.08);

    // CSW 2014 recovers sigma_v without sqrt((T-1)/T) downward incidental-parameter bias
    let csw_sv_err = (fit_csw.sigma_v - true_sv).abs();
    let dum_sv_err = (fit_dum.sigma_v - true_sv).abs();
    assert!(
        csw_sv_err < 0.08 && csw_sv_err < dum_sv_err,
        "expected CSW2014 sigma_v ({:.4}) closer to {true_sv} than Dummy TFE ({:.4})",
        fit_csw.sigma_v,
        fit_dum.sigma_v
    );
}

#[test]
fn test_karakaplan_kutlu_endogeneity_correction_and_klh_decomposition() {
    let mut rng = SplitMix64(606);
    let n = 450;
    let mut x = DenseMatrix::zeros(n, 3);
    let mut x_end = DenseMatrix::zeros(n, 1);
    let mut z_iv = DenseMatrix::zeros(n, 3);
    let mut y = Vec::with_capacity(n);
    let mut ids = Vec::with_capacity(n);
    let mut time = Vec::with_capacity(n);

    // Endogenous DGP: x1 = 0.5 + 0.9*iv1 + 0.4*x2 + eps, where v = 0.65*eps + w
    let true_beta = [1.0, 1.5, -0.5];
    for i in 0..n {
        let iv1 = rng.normal();
        let x2 = rng.normal();
        let eps = 0.7 * rng.normal();
        let x1 = 0.5 + 0.9 * iv1 + 0.4 * x2 + eps;
        let w = 0.25 * rng.normal();
        let v = 0.65 * eps + w;
        let u = 0.4 * rng.normal().abs();

        x.set(i, 0, 1.0);
        x.set(i, 1, x1);
        x.set(i, 2, x2);
        x_end.set(i, 0, x1);
        z_iv.set(i, 0, 1.0);
        z_iv.set(i, 1, x2);
        z_iv.set(i, 2, iv1);
        ids.push(i / 5);
        time.push((i % 5) as f64);
        y.push(true_beta[0] + true_beta[1] * x1 + true_beta[2] * x2 + v - u);
    }

    // Naive exogenous SFA suffers severe upward endogeneity bias on beta[1]
    let fit_exog = fit_cross_section(&CrossSectionSpec::new(
        y.clone(),
        x.clone(),
        FrontierType::Production,
        CrossSectionDist::HalfNormal,
    ))
    .expect("exog fit");

    let mut sp_kk = PanelSpec::new(
        y,
        x,
        ids,
        time,
        FrontierType::Production,
        PanelModel::KarakaplanKutlu2017,
    );
    sp_kk.x_endog = Some(x_end);
    sp_kk.z_iv = Some(z_iv);
    let fit_kk = fit_panel(&sp_kk).expect("kk17 fit");

    assert!(fit_kk.converged);
    let kk_err = (fit_kk.beta[1] - true_beta[1]).abs();
    let exog_err = (fit_exog.beta[1] - true_beta[1]).abs();
    assert!(
        kk_err < 0.08 && kk_err < exog_err * 0.25,
        "KK17 beta1={:.4} should remove endogeneity bias vs exog beta1={:.4} (true={})",
        fit_kk.beta[1],
        fit_exog.beta[1],
        true_beta[1]
    );
    assert!(
        fit_kk.kk_endogeneity_p.expect("wald p") < 1e-6,
        "endogeneity Wald test should strongly reject H0: eta = 0"
    );

    // Also test KLH 4-component 3-step and Joint SMLE on a 4-component panel
    let mut rng2 = SplitMix64(707);
    let nf = 120;
    let tp = 6;
    let np = nf * tp;
    let mut xp = DenseMatrix::zeros(np, 3);
    let mut yp = Vec::with_capacity(np);
    let mut idp = Vec::with_capacity(np);
    let mut timp = Vec::with_capacity(np);

    for f in 0..nf {
        let mu_i = 0.25 * rng2.normal();
        let eta_i = 0.45 * rng2.normal().abs();
        for t in 0..tp {
            let x1 = rng2.normal();
            let x2 = rng2.normal();
            let row = f * tp + t;
            xp.set(row, 0, 1.0);
            xp.set(row, 1, x1);
            xp.set(row, 2, x2);
            idp.push(f);
            timp.push(t as f64);
            let v = 0.20 * rng2.normal();
            let u = 0.40 * rng2.normal().abs();
            yp.push(2.0 + 0.8 * x1 + 0.5 * x2 + mu_i - eta_i + v - u);
        }
    }

    let mut sp_klh3 = PanelSpec::new(
        yp.clone(),
        xp.clone(),
        idp.clone(),
        timp.clone(),
        FrontierType::Production,
        PanelModel::KlhFourComponent,
    );
    sp_klh3.klh_method = KlhMethod::ThreeStep;
    let fit_3s = fit_panel(&sp_klh3).expect("klh 3-step");
    assert_eq!(fit_3s.persistent_efficiency.len(), nf);
    assert_eq!(fit_3s.overall_efficiency.len(), np);
    assert!(fit_3s.sigma_eta.expect("sigma_eta") > 0.15);
    assert!(fit_3s.sigma_u > 0.15);
    let expected_sum = summarize_scores(&fit_3s.efficiency);
    assert!(
        (fit_3s.efficiency_summary.mean_bc88_eff - expected_sum.mean_bc88_eff).abs() < 1e-12
            && fit_3s.efficiency_summary.mean_bc88_eff > 0.0
    );

    let mut sp_klhj = PanelSpec::new(
        yp,
        xp,
        idp,
        timp,
        FrontierType::Production,
        PanelModel::KlhFourComponent,
    );
    sp_klhj.klh_method = KlhMethod::JointSmle;
    sp_klhj.n_draws = 120;
    let fit_joint = fit_panel(&sp_klhj).expect("klh joint");
    assert!(fit_joint.converged);
    assert!((fit_joint.beta[1] - 0.8).abs() < 0.08);
    assert!(fit_joint.sigma_eta.expect("sigma_eta") > 0.20);
    assert!(fit_joint.sigma_u > 0.20);
}

#[test]
fn test_error_guards() {
    let bad_x = DenseMatrix::zeros(2, 2);
    let err = fit_cross_section(&CrossSectionSpec::new(
        vec![1.0, 2.0],
        bad_x,
        FrontierType::Production,
        CrossSectionDist::HalfNormal,
    ));
    assert!(err.is_err());

    // T_i = 1 panel rejected by TFE
    let sp_t1 = PanelSpec::new(
        vec![1.0, 2.0, 3.0, 4.0],
        DenseMatrix::from_rows(&[vec![1.0], vec![2.0], vec![3.0], vec![4.0]]).expect("mat"),
        vec![0, 1, 2, 3],
        vec![0.0, 0.0, 0.0, 0.0],
        FrontierType::Production,
        PanelModel::TfeChenSchmidtWang2014,
    );
    assert!(fit_panel(&sp_t1).is_err());

    // NaN / Inf in KK17 matrices and theta
    let ok_x = DenseMatrix::from_rows(&[
        vec![1.0, 0.5],
        vec![1.0, 1.0],
        vec![1.0, 1.5],
        vec![1.0, 2.0],
        vec![1.0, 2.5],
        vec![1.0, 3.0],
    ])
    .expect("ok_x");
    let bad_nan =
        DenseMatrix::from_vec(6, 1, vec![1.0, f64::NAN, 1.5, 2.0, 2.5, 3.0]).expect("bad_nan");
    let good_iv = DenseMatrix::from_rows(&[
        vec![1.0, 0.1],
        vec![1.0, 0.2],
        vec![1.0, 0.3],
        vec![1.0, 0.4],
        vec![1.0, 0.5],
        vec![1.0, 0.6],
    ])
    .expect("good_iv");
    let mut sp_nan = PanelSpec::new(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ok_x.clone(),
        vec![0, 0, 1, 1, 2, 2],
        vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        FrontierType::Production,
        PanelModel::KarakaplanKutlu2017,
    );
    sp_nan.x_endog = Some(bad_nan);
    sp_nan.z_iv = Some(good_iv.clone());
    assert!(matches!(fit_panel(&sp_nan), Err(SfError::InvalidInput(_))));

    sp_nan.x_endog = Some(
        DenseMatrix::from_rows(&[
            vec![0.5],
            vec![1.0],
            vec![1.5],
            vec![2.0],
            vec![2.5],
            vec![3.0],
        ])
        .expect("ok_end"),
    );
    sp_nan.z_u = Some(
        DenseMatrix::from_vec(6, 1, vec![1.0, f64::INFINITY, 1.0, 1.0, 1.0, 1.0]).expect("bad_zu"),
    );
    assert!(matches!(fit_panel(&sp_nan), Err(SfError::InvalidInput(_))));
    assert!(matches!(
        panel_loglik_and_grad(&sp_nan, &[0.0, 1.0, f64::NAN]),
        Err(SfError::InvalidInput(_))
    ));
}

#[test]
fn test_prod_cost_symmetry_across_cs_and_panel_models() {
    let mut rng = SplitMix64(808);
    let n_firms = 40;
    let t_per = 4;
    let n = n_firms * t_per;
    let mut x_cs = DenseMatrix::zeros(n, 3);
    let mut x_no_int = DenseMatrix::zeros(n, 2);
    let mut y_prod = Vec::with_capacity(n);
    let mut ids = Vec::with_capacity(n);
    let mut time = Vec::with_capacity(n);

    for f in 0..n_firms {
        let a_i = 0.25 * rng.normal();
        for t in 0..t_per {
            let x1 = rng.normal();
            let x2 = rng.normal();
            let r = f * t_per + t;
            x_cs.set(r, 0, 1.0);
            x_cs.set(r, 1, x1);
            x_cs.set(r, 2, x2);
            x_no_int.set(r, 0, x1);
            x_no_int.set(r, 1, x2);
            ids.push(f);
            time.push(t as f64);
            let v = 0.2 * rng.normal();
            let u = 0.45 * rng.normal().abs();
            y_prod.push(1.5 + 0.8 * x1 - 0.35 * x2 + a_i + v - u);
        }
    }
    let y_cost: Vec<f64> = y_prod.iter().map(|&v| -v).collect();

    // Cross-section Exponential & TruncatedNormal symmetry
    for dist in [
        CrossSectionDist::Exponential,
        CrossSectionDist::TruncatedNormal,
    ] {
        let fp = fit_cross_section(&CrossSectionSpec::new(
            y_prod.clone(),
            x_cs.clone(),
            FrontierType::Production,
            dist,
        ))
        .expect("cs prod");
        let fc = fit_cross_section(&CrossSectionSpec::new(
            y_cost.clone(),
            x_cs.clone(),
            FrontierType::Cost,
            dist,
        ))
        .expect("cs cost");
        assert!((fp.log_lik - fc.log_lik).abs() < 1e-6);
        for j in 0..3 {
            assert!((fp.beta[j] + fc.beta[j]).abs() < 1e-4);
        }
    }

    // Panel PittLee, BC92, CSW2014 exact symmetry; KLH2014 QMC symmetry
    for (model, x_mat) in [
        (PanelModel::PittLeeHalfNormal, &x_cs),
        (PanelModel::BatteseCoelli92, &x_cs),
        (PanelModel::TfeChenSchmidtWang2014, &x_no_int),
    ] {
        let sp_p = PanelSpec::new(
            y_prod.clone(),
            x_mat.clone(),
            ids.clone(),
            time.clone(),
            FrontierType::Production,
            model,
        );
        let mut sp_c = sp_p.clone();
        sp_c.y = y_cost.clone();
        sp_c.frontier = FrontierType::Cost;
        let fp = fit_panel(&sp_p).expect("panel prod");
        let fc = fit_panel(&sp_c).expect("panel cost");
        assert!(
            (fp.log_lik - fc.log_lik).abs() < 1e-5,
            "model {:?} ll mismatch: {} vs {}",
            model,
            fp.log_lik,
            fc.log_lik
        );
        for j in 0..fp.beta.len() {
            assert!(
                (fp.beta[j] + fc.beta[j]).abs() < 1e-4,
                "model {:?} beta[{j}] mismatch: {} vs -{}",
                model,
                fp.beta[j],
                fc.beta[j]
            );
        }
    }

    let mut sp_klh_p = PanelSpec::new(
        y_prod,
        x_cs.clone(),
        ids.clone(),
        time.clone(),
        FrontierType::Production,
        PanelModel::KlhFourComponent,
    );
    sp_klh_p.n_draws = 120;
    let mut sp_klh_c = sp_klh_p.clone();
    sp_klh_c.y = y_cost;
    sp_klh_c.frontier = FrontierType::Cost;
    let fkp = fit_panel(&sp_klh_p).expect("klh prod");
    let fkc = fit_panel(&sp_klh_c).expect("klh cost");
    // Slope coefficients (j >= 1) and log-likelihood agree cleanly under Production <-> Cost flip
    assert!((fkp.log_lik - fkc.log_lik).abs() < 0.25);
    for j in 1..fkp.beta.len() {
        assert!(
            (fkp.beta[j] + fkc.beta[j]).abs() < 0.02,
            "KLH slope beta[{j}] symmetry mismatch: {} vs -{}",
            fkp.beta[j],
            fkc.beta[j]
        );
    }
}

#[test]
fn test_wrong_skewness_boundary_and_unbalanced_panels() {
    let mut rng = SplitMix64(909);
    // 1. Skewness diagnostics + wrong-skewness boundary (sigma_u -> 0)
    let n = 120;
    let mut x = DenseMatrix::zeros(n, 2);
    let mut y_wrong = Vec::with_capacity(n);
    let mut e_vec = Vec::with_capacity(n);
    for i in 0..n {
        let x1 = rng.normal();
        x.set(i, 0, 1.0);
        x.set(i, 1, x1);
        // Strongly positively skewed error (wrong skew for production)
        let e = 0.05 * rng.normal() + 0.8 * rng.normal().abs();
        e_vec.push(e);
        y_wrong.push(1.0 + 0.8 * x1 + e);
    }
    let diag_prod = ols_skewness_diagnostics(&e_vec, 1.0);
    assert!(diag_prod.wrong_skewness);
    let diag_cost = ols_skewness_diagnostics(&e_vec, -1.0);
    assert!(!diag_cost.wrong_skewness);

    let fit_bd = fit_cross_section(&CrossSectionSpec::new(
        y_wrong,
        x,
        FrontierType::Production,
        CrossSectionDist::HalfNormal,
    ))
    .expect("wrong-skewness boundary fit should succeed cleanly");
    assert!(fit_bd.skewness.wrong_skewness);
    assert!(fit_bd.sigma_u < 1e-3);
    assert!(fit_bd.efficiency_summary.mean_bc88_eff > 0.99);

    // 2. Unbalanced panels (T_i in {2, 3, 5, 7}) in CSW2014, BC92, and KLH2014
    let t_lengths = [2usize, 3, 5, 7];
    let mut yu = Vec::new();
    let mut xu_rows = Vec::new();
    let mut xu_noint_rows = Vec::new();
    let mut idu = Vec::new();
    let mut timeu = Vec::new();
    for f in 0..80 {
        let t_len = t_lengths[f % t_lengths.len()];
        let mu_i = 0.3 * rng.normal();
        let eta_i = 0.35 * rng.normal().abs();
        for t in 0..t_len {
            let x1 = rng.normal();
            let x2 = rng.normal();
            xu_rows.push(vec![1.0, x1, x2]);
            xu_noint_rows.push(vec![x1, x2]);
            idu.push(f);
            timeu.push((t + (f % 3)) as f64);
            let v = 0.2 * rng.normal();
            let u = 0.4 * rng.normal().abs();
            yu.push(1.2 + 0.7 * x1 - 0.3 * x2 + mu_i - eta_i + v - u);
        }
    }
    let xu = DenseMatrix::from_rows(&xu_rows).expect("xu");
    let xu_ni = DenseMatrix::from_rows(&xu_noint_rows).expect("xu_ni");

    let fit_csw_u = fit_panel(&PanelSpec::new(
        yu.clone(),
        xu_ni,
        idu.clone(),
        timeu.clone(),
        FrontierType::Production,
        PanelModel::TfeChenSchmidtWang2014,
    ))
    .expect("unbalanced csw");
    assert!(fit_csw_u.converged);
    assert!((fit_csw_u.beta[0] - 0.7).abs() < 0.08);

    let fit_bc_u = fit_panel(&PanelSpec::new(
        yu.clone(),
        xu.clone(),
        idu.clone(),
        timeu.clone(),
        FrontierType::Production,
        PanelModel::BatteseCoelli92,
    ))
    .expect("unbalanced bc92");
    assert!(fit_bc_u.converged);

    let mut sp_klh_u = PanelSpec::new(
        yu,
        xu,
        idu,
        timeu,
        FrontierType::Production,
        PanelModel::KlhFourComponent,
    );
    sp_klh_u.n_draws = 60;
    let fit_klh_u = fit_panel(&sp_klh_u).expect("unbalanced klh");
    assert!(fit_klh_u.converged);
    assert_eq!(fit_klh_u.persistent_efficiency.len(), 80);
}

#[test]
fn test_bounded_minimize_lbfgs_d40() {
    let d = 40;
    let mut target = vec![0.0; d];
    let mut bounds = vec![(-2.0, 2.0); d];
    for i in 0..d {
        // Put true unconstrained optimum outside [-2, 2] on first 10 and last 10 coords
        target[i] = if i < 10 {
            -5.0
        } else if i >= 30 {
            5.0
        } else {
            0.05 * ((i as f64) - 20.0)
        };
        bounds[i] = (-2.0, 2.0);
    }
    let opts = OptimOptions {
        max_iter: 200,
        grad_tol: 1e-8,
        bounds: Some(bounds),
        ..OptimOptions::default()
    };
    let start = vec![0.0; d];
    let res = minimize_lbfgs(&start, &opts, |x| {
        let mut f = 0.0;
        let mut g = vec![0.0; d];
        for i in 0..d {
            let diff = x[i] - target[i];
            f += 0.5 * diff * diff;
            g[i] = diff;
        }
        Ok((f, g))
    })
    .expect("bounded lbfgs d=40");
    assert!(res.converged, "grad_inf={}", res.grad_inf_norm);
    for (i, &ti) in target.iter().enumerate() {
        let expected = ti.clamp(-2.0, 2.0);
        assert!(
            (res.params[i] - expected).abs() < 1e-6,
            "coord {i}: got {}, expected {expected}",
            res.params[i]
        );
    }
}

#[test]
fn test_csv_real_world_missing_collinear_vce_and_real_empirical_data() {
    use sfpanel_core::{
        log_phi_and_mills, matrix_from_columns, CsvMissingPolicy, CsvTable, VceType,
    };

    // 1. Fused log_phi_and_mills matches separate log_norm_cdf & inv_mills across extreme tails
    for &x in &[-40.0, -25.1, -24.9, -10.0, -1.5, 0.0, 2.5, 8.6, 20.0] {
        let (lp, m) = log_phi_and_mills(x);
        assert!((lp - sfpanel_core::log_norm_cdf(x)).abs() < 1e-13);
        assert!((m - sfpanel_core::inv_mills(x)).abs() < 1e-13);
    }

    // 2. Quoted CSV with string labels, missing values, ln() transform, and rank deficiency
    let raw_csv = "name,state,y,x1,x2\n\
        \"Alpha, Inc\",NY,100.0,2.0,4.0\n\
        \"Beta Corp\",NY,150.0,3.0,6.0\n\
        \"Missing Row\",CA,NA,4.0,8.0\n\
        \"Gamma LLC\",CA,210.0,5.0,10.0\n\
        \"Delta Co\",TX,270.0,6.0,12.0\n\
        \"Epsilon\",TX,330.0,7.0,14.0\n\
        \"Zeta\",WA,410.0,8.0,16.0\n\
        \"Eta\",WA,500.0,9.0,18.0\n";
    let tbl = CsvTable::parse_str(raw_csv).expect("parse quoted csv");
    let ext = tbl
        .extract_numeric(
            &["ln(y)".into(), "x1".into(), "x2".into()],
            CsvMissingPolicy::DropRow,
        )
        .expect("extract numeric");
    assert_eq!(ext.n_dropped_missing, 1);
    assert_eq!(ext.kept_rows.len(), 7);
    let state_ids = tbl
        .extract_ids("state", &ext.kept_rows)
        .expect("extract string cluster ids");
    assert_eq!(state_ids.len(), 7);

    // x2 = 2 * x1 -> collinear! drop_collinear should drop column 2 cleanly.
    let x_collinear = matrix_from_columns(&[&ext.columns[1], &ext.columns[2]], true).expect("mat");
    let mut spec_col = CrossSectionSpec::new(
        ext.columns[0].clone(),
        x_collinear,
        FrontierType::Production,
        CrossSectionDist::HalfNormal,
    );
    spec_col.drop_collinear = true;
    spec_col.vce = VceType::Cluster;
    spec_col.clusters = Some(state_ids);
    let fit_col = fit_cross_section(&spec_col).expect("fit with collinear drop");
    assert_eq!(fit_col.dropped_x_cols.len(), 1);
    assert_eq!(fit_col.beta.len(), 2);

    // 3. Real CMS HCRIS FY 2024 Hospital Cost Frontier (Exponential, OIM/OPG/Robust/Cluster)
    let repo_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root")
        .to_path_buf();
    let cms_path = repo_root.join("data/cms_hcris_fy2024_sth.csv");
    let cms = CsvTable::from_path(&cms_path).expect("load cms csv");
    let cols: Vec<String> = vec![
        "ln(total_costs)".into(),
        "ln(discharges)".into(),
        "ln(outpatient_charges)".into(),
        "ln(beds)".into(),
        "ln(wage_fte)".into(),
    ];
    let cms_ext = cms
        .extract_numeric(&cols, CsvMissingPolicy::Error)
        .expect("cms extract");
    assert_eq!(cms_ext.kept_rows.len(), 2977);
    let x_cms = matrix_from_columns(
        &[
            &cms_ext.columns[1],
            &cms_ext.columns[2],
            &cms_ext.columns[3],
            &cms_ext.columns[4],
        ],
        true,
    )
    .expect("x_cms");
    let clusters_cms = cms
        .extract_ids("cluster_id", &cms_ext.kept_rows)
        .expect("cluster_id");

    // Exact StataNow 19.5 SE (set type double) reference values:
    // LL = -1391.030102761238595, beta_disch = 0.3764459, se_oim = 0.0169585, se_robust = 0.0239269
    for (vce, expected_se_disch) in [
        (VceType::Oim, 0.0169585),
        (VceType::Opg, 0.0127368),
        (VceType::Robust, 0.0239269),
        (VceType::Cluster, 0.0446189),
    ] {
        let mut sp = CrossSectionSpec::new(
            cms_ext.columns[0].clone(),
            x_cms.clone(),
            FrontierType::Cost,
            CrossSectionDist::Exponential,
        );
        sp.vce = vce;
        if vce == VceType::Cluster {
            sp.clusters = Some(clusters_cms.clone());
        }
        let fit = fit_cross_section(&sp).expect("cms fit");
        assert!(fit.converged);
        assert!(
            (fit.log_lik - (-1_391.030_102_761_238_6)).abs() < 1e-9,
            "LL mismatch: {}",
            fit.log_lik
        );
        assert!((fit.beta[1] - 0.3764459).abs() < 1e-6);
        assert!(
            (fit.beta_se[1] - expected_se_disch).abs() < 1e-5,
            "VCE {:?} SE mismatch: {} vs {expected_se_disch}",
            vce,
            fit.beta_se[1]
        );
        assert!(fit.efficiency_summary.p10_bc88_eff <= fit.efficiency_summary.median_bc88_eff);
        assert!(fit.efficiency_summary.median_bc88_eff <= fit.efficiency_summary.p90_bc88_eff);
    }

    // 4. Real Chilean Manufacturing Panel (Pitt-Lee TN exact Stata xtfrontier,ti parity + CSW2014 drop_singletons + BC92 HN)
    let chil_path = repo_root.join("data/chilean.csv");
    let chil = CsvTable::from_path(&chil_path).expect("load chilean csv");
    let c_ext = chil
        .extract_numeric(
            &[
                "timevar".into(),
                "Y".into(),
                "sX".into(),
                "fX1".into(),
                "fX2".into(),
                "pX".into(),
            ],
            CsvMissingPolicy::Error,
        )
        .expect("chilean extract");
    let c_ids = chil
        .extract_ids("idvar", &c_ext.kept_rows)
        .expect("chilean ids");
    let x_chil_const = matrix_from_columns(
        &[
            &c_ext.columns[2],
            &c_ext.columns[3],
            &c_ext.columns[4],
            &c_ext.columns[5],
        ],
        true,
    )
    .expect("x_chil_const");
    let x_chil_no_const = matrix_from_columns(
        &[
            &c_ext.columns[2],
            &c_ext.columns[3],
            &c_ext.columns[4],
            &c_ext.columns[5],
        ],
        false,
    )
    .expect("x_chil_no_const");

    let mut sp_pl = PanelSpec::new(
        c_ext.columns[1].clone(),
        x_chil_const.clone(),
        c_ids.clone(),
        c_ext.columns[0].clone(),
        FrontierType::Production,
        PanelModel::PittLeeTruncNormal,
    );
    sp_pl.vce = VceType::Robust;
    let fit_pl = fit_panel(&sp_pl).expect("chilean pitt_lee_tn");
    assert!(fit_pl.converged);
    assert!(
        (fit_pl.log_lik - (-1_253.487_534_506_178_5)).abs() < 1e-6,
        "Chilean PL-TN LL mismatch: {}",
        fit_pl.log_lik
    );

    let sp_bc_hn = PanelSpec::new(
        c_ext.columns[1].clone(),
        x_chil_const,
        c_ids.clone(),
        c_ext.columns[0].clone(),
        FrontierType::Production,
        PanelModel::BatteseCoelli92HalfNormal,
    );
    let fit_bc_hn = fit_panel(&sp_bc_hn).expect("chilean bc92_hn");
    assert!(fit_bc_hn.converged);
    assert!(fit_bc_hn.eta.is_some());

    let mut sp_csw = PanelSpec::new(
        c_ext.columns[1].clone(),
        x_chil_no_const,
        c_ids,
        c_ext.columns[0].clone(),
        FrontierType::Production,
        PanelModel::TfeChenSchmidtWang2014,
    );
    sp_csw.drop_singletons = true;
    let fit_csw = fit_panel(&sp_csw).expect("chilean csw2014");
    assert!(fit_csw.converged);
    assert_eq!(fit_csw.n_singletons_dropped, 91);
    assert_eq!(fit_csw.n_panels, 406);
    assert_eq!(fit_csw.n_obs, 2453);
}
