//! Command-line interface for `sfpanel-core` cross-sectional and panel Stochastic Frontier Analysis.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::process;
use std::time::Instant;

use sfpanel_core::{
    cross_section_loglik_and_grad, fit_cross_section, fit_panel, matrix_from_columns,
    panel_loglik_and_grad, CrossSectionDist, CrossSectionEvaluator, CrossSectionFit,
    CrossSectionSpec, CsvMissingPolicy, CsvTable, DenseMatrix, EfficiencyScore, FrontierType,
    JsonValue, KlhMethod, OptimOptions, PanelEvaluator, PanelFit, PanelModel, PanelSpec, SfError,
    VceType,
};

fn main() {
    if let Err(err) = run() {
        eprintln!("sfpanel error: {err}");
        process::exit(1);
    }
}

fn run() -> Result<(), SfError> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return Ok(());
    }
    let cmd = args[0].as_str();
    match cmd {
        "cross-section" => cmd_cross_section(&args[1..]),
        "panel" => cmd_panel(&args[1..]),
        "eval-ll" => cmd_eval_ll(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        other => Err(SfError::InvalidInput(format!(
            "unknown subcommand '{other}'; expected cross-section, panel, eval-ll, or bench"
        ))),
    }
}

fn print_usage() {
    println!(
        "sfpanel - General-purpose Cross-Sectional and Panel Stochastic Frontier Analysis\n\
         \n\
         USAGE:\n\
         \tsfpanel cross-section --input <request.json> [--out <output.json>]\n\
         \tsfpanel cross-section --csv <data.csv> --y <col|ln(col)> --x <c1,c2,...> [--frontier production|cost] [--dist half_normal|exponential|truncated_normal] [--z-mu <c1,...>] [--z-u <c1,...>] [--w-v <c1,...>] [--vce oim|opg|robust|cluster] [--cluster <col>] [--drop-missing] [--drop-collinear] [--out <output.json>]\n\
         \tsfpanel panel --input <request.json> [--out <output.json>]\n\
         \tsfpanel panel --csv <data.csv> --id <col> --time <col> --y <col|ln(col)> --x <c1,c2,...> --model <pitt_lee_hn|pitt_lee_tn|bc92|bc92_hn|tfe_csw2014|tfe_dummy|tre_halton|klh_2014|kk17> [--frontier production|cost] [--n-draws 200] [--vce oim|opg|robust|cluster] [--drop-missing] [--drop-singletons] [--out <output.json>]\n\
         \tsfpanel eval-ll --input <request.json>\n\
         \tsfpanel bench --input <request.json> [--runs 9] [--warmup 1] [--out <output.json>]"
    );
}

fn find_flag(args: &[String], flag: &str) -> Option<String> {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return Some(args[i + 1].clone());
        }
    }
    None
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn parse_frontier(s: &str) -> Result<FrontierType, SfError> {
    match s.to_ascii_lowercase().as_str() {
        "production" | "prod" => Ok(FrontierType::Production),
        "cost" => Ok(FrontierType::Cost),
        other => Err(SfError::InvalidInput(format!(
            "invalid frontier '{other}'; expected production or cost"
        ))),
    }
}

fn parse_cs_dist(s: &str) -> Result<CrossSectionDist, SfError> {
    match s.to_ascii_lowercase().as_str() {
        "half_normal" | "half-normal" | "hn" => Ok(CrossSectionDist::HalfNormal),
        "exponential" | "exp" => Ok(CrossSectionDist::Exponential),
        "truncated_normal" | "truncated-normal" | "tn" => Ok(CrossSectionDist::TruncatedNormal),
        other => Err(SfError::InvalidInput(format!(
            "invalid dist '{other}'; expected half_normal, exponential, or truncated_normal"
        ))),
    }
}

fn parse_vce(s: &str) -> Result<VceType, SfError> {
    match s.to_ascii_lowercase().as_str() {
        "oim" | "hessian" => Ok(VceType::Oim),
        "opg" | "bhhh" => Ok(VceType::Opg),
        "robust" | "hc0" | "hc1" | "sandwich" => Ok(VceType::Robust),
        "cluster" | "crv1" => Ok(VceType::Cluster),
        other => Err(SfError::InvalidInput(format!(
            "invalid vce '{other}'; expected oim, opg, robust, or cluster"
        ))),
    }
}

fn parse_panel_model(s: &str) -> Result<PanelModel, SfError> {
    match s.to_ascii_lowercase().as_str() {
        "pitt_lee_hn" | "pitt-lee-hn" | "pl_hn" => Ok(PanelModel::PittLeeHalfNormal),
        "pitt_lee_tn" | "pitt-lee-tn" | "pl_tn" | "ti" => Ok(PanelModel::PittLeeTruncNormal),
        "battese_coelli_92" | "bc92" | "tvd" => Ok(PanelModel::BatteseCoelli92),
        "battese_coelli_92_hn" | "bc92_hn" => Ok(PanelModel::BatteseCoelli92HalfNormal),
        "tfe_csw2014" | "csw2014" | "tfe" => Ok(PanelModel::TfeChenSchmidtWang2014),
        "tfe_dummy" | "dummy_tfe" => Ok(PanelModel::TfeDummy),
        "tre_halton" | "tre" => Ok(PanelModel::TreHalton),
        "klh_2014" | "klh" | "klh2014" => Ok(PanelModel::KlhFourComponent),
        "karakaplan_kutlu_2017" | "kk17" | "xtsfkk" => Ok(PanelModel::KarakaplanKutlu2017),
        other => Err(SfError::InvalidInput(format!(
            "invalid panel model '{other}'"
        ))),
    }
}

fn parse_f64_vec(val: &JsonValue, name: &str) -> Result<Vec<f64>, SfError> {
    let arr = val
        .as_array()
        .ok_or_else(|| SfError::ParseError(format!("'{name}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let v = item
            .as_f64()
            .ok_or_else(|| SfError::ParseError(format!("'{name}[{i}]' must be a number")))?;
        out.push(v);
    }
    Ok(out)
}

fn parse_usize_vec(val: &JsonValue, name: &str) -> Result<Vec<usize>, SfError> {
    let arr = val
        .as_array()
        .ok_or_else(|| SfError::ParseError(format!("'{name}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let v = item.as_usize().ok_or_else(|| {
            SfError::ParseError(format!("'{name}[{i}]' must be a non-negative integer"))
        })?;
        out.push(v);
    }
    Ok(out)
}

fn parse_str_vec(val: &JsonValue, name: &str) -> Result<Vec<String>, SfError> {
    let arr = val
        .as_array()
        .ok_or_else(|| SfError::ParseError(format!("'{name}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let s = item
            .as_str()
            .ok_or_else(|| SfError::ParseError(format!("'{name}[{i}]' must be a string")))?;
        out.push(s.to_string());
    }
    Ok(out)
}

fn parse_matrix(val: &JsonValue, name: &str) -> Result<DenseMatrix, SfError> {
    let arr = val
        .as_array()
        .ok_or_else(|| SfError::ParseError(format!("'{name}' must be a 2D array")))?;
    let mut rows = Vec::with_capacity(arr.len());
    for (i, row_val) in arr.iter().enumerate() {
        rows.push(parse_f64_vec(row_val, &format!("{name}[{i}]"))?);
    }
    DenseMatrix::from_rows(&rows)
}

fn split_cols(arg: &str) -> Vec<String> {
    arg.split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse_cs_spec_from_json(root: &JsonValue) -> Result<CrossSectionSpec, SfError> {
    let y = parse_f64_vec(
        root.get("y")
            .ok_or_else(|| SfError::InvalidInput("missing 'y'".into()))?,
        "y",
    )?;
    let x = parse_matrix(
        root.get("x")
            .ok_or_else(|| SfError::InvalidInput("missing 'x'".into()))?,
        "x",
    )?;
    let frontier = match root.get("frontier").and_then(|v| v.as_str()) {
        Some(s) => parse_frontier(s)?,
        None => FrontierType::Production,
    };
    let dist = match root.get("dist").and_then(|v| v.as_str()) {
        Some(s) => parse_cs_dist(s)?,
        None => CrossSectionDist::HalfNormal,
    };
    let mut spec = CrossSectionSpec::new(y, x, frontier, dist);
    if let Some(v) = root.get("z_mu") {
        if !matches!(v, JsonValue::Null) {
            spec.z_mu = Some(parse_matrix(v, "z_mu")?);
        }
    }
    if let Some(v) = root.get("z_u") {
        if !matches!(v, JsonValue::Null) {
            spec.z_u = Some(parse_matrix(v, "z_u")?);
        }
    }
    if let Some(v) = root.get("w_v") {
        if !matches!(v, JsonValue::Null) {
            spec.w_v = Some(parse_matrix(v, "w_v")?);
        }
    }
    if let Some(a) = root.get("alpha").and_then(|v| v.as_f64()) {
        spec.alpha = a;
    }
    if let Some(v) = root.get("x_names") {
        spec.x_names = Some(parse_str_vec(v, "x_names")?);
    }
    if let Some(v) = root.get("z_mu_names") {
        spec.z_mu_names = Some(parse_str_vec(v, "z_mu_names")?);
    }
    if let Some(v) = root.get("z_u_names") {
        spec.z_u_names = Some(parse_str_vec(v, "z_u_names")?);
    }
    if let Some(v) = root.get("w_v_names") {
        spec.w_v_names = Some(parse_str_vec(v, "w_v_names")?);
    }
    if let Some(s) = root.get("vce").and_then(|v| v.as_str()) {
        spec.vce = parse_vce(s)?;
    }
    if let Some(v) = root.get("clusters") {
        if !matches!(v, JsonValue::Null) {
            spec.clusters = Some(parse_usize_vec(v, "clusters")?);
        }
    }
    if let Some(dc) = root.get("drop_collinear").and_then(|v| match v {
        JsonValue::Bool(b) => Some(*b),
        _ => None,
    }) {
        spec.drop_collinear = dc;
    }
    spec.optim = parse_optim(root);
    Ok(spec)
}

fn parse_panel_spec_from_json(root: &JsonValue) -> Result<PanelSpec, SfError> {
    let y = parse_f64_vec(
        root.get("y")
            .ok_or_else(|| SfError::InvalidInput("missing 'y'".into()))?,
        "y",
    )?;
    let x = parse_matrix(
        root.get("x")
            .ok_or_else(|| SfError::InvalidInput("missing 'x'".into()))?,
        "x",
    )?;
    let ids = parse_usize_vec(
        root.get("ids")
            .ok_or_else(|| SfError::InvalidInput("missing 'ids'".into()))?,
        "ids",
    )?;
    let time = parse_f64_vec(
        root.get("time")
            .ok_or_else(|| SfError::InvalidInput("missing 'time'".into()))?,
        "time",
    )?;
    let frontier = match root.get("frontier").and_then(|v| v.as_str()) {
        Some(s) => parse_frontier(s)?,
        None => FrontierType::Production,
    };
    let model = match root.get("model").and_then(|v| v.as_str()) {
        Some(s) => parse_panel_model(s)?,
        None => PanelModel::TfeChenSchmidtWang2014,
    };
    let mut spec = PanelSpec::new(y, x, ids, time, frontier, model);
    if let Some(nd) = root.get("n_draws").and_then(|v| v.as_usize()) {
        spec.n_draws = nd;
    }
    if let Some(hs) = root.get("halton_skip").and_then(|v| v.as_usize()) {
        spec.halton_skip = hs;
    }
    if let Some(km) = root.get("klh_method").and_then(|v| v.as_str()) {
        spec.klh_method = match km.to_ascii_lowercase().as_str() {
            "three_step" | "3step" => KlhMethod::ThreeStep,
            _ => KlhMethod::JointSmle,
        };
    }
    if let Some(a) = root.get("alpha").and_then(|v| v.as_f64()) {
        spec.alpha = a;
    }
    if let Some(v) = root.get("x_endog") {
        if !matches!(v, JsonValue::Null) {
            spec.x_endog = Some(parse_matrix(v, "x_endog")?);
        }
    }
    if let Some(v) = root.get("z_iv") {
        if !matches!(v, JsonValue::Null) {
            spec.z_iv = Some(parse_matrix(v, "z_iv")?);
        }
    }
    if let Some(v) = root.get("z_u") {
        if !matches!(v, JsonValue::Null) {
            spec.z_u = Some(parse_matrix(v, "z_u")?);
        }
    }
    if let Some(v) = root.get("w_v") {
        if !matches!(v, JsonValue::Null) {
            spec.w_v = Some(parse_matrix(v, "w_v")?);
        }
    }
    if let Some(s) = root.get("vce").and_then(|v| v.as_str()) {
        spec.vce = parse_vce(s)?;
    }
    if let Some(ds) = root.get("drop_singletons").and_then(|v| match v {
        JsonValue::Bool(b) => Some(*b),
        _ => None,
    }) {
        spec.drop_singletons = ds;
    }
    spec.optim = parse_optim(root);
    Ok(spec)
}

fn parse_optim(root: &JsonValue) -> OptimOptions {
    let mut opts = OptimOptions::default();
    if let Some(mi) = root.get("max_iter").and_then(|v| v.as_usize()) {
        opts.max_iter = mi;
    }
    if let Some(gt) = root.get("grad_tol").and_then(|v| v.as_f64()) {
        opts.grad_tol = gt;
    }
    opts
}

fn f64_vec_to_json(v: &[f64]) -> JsonValue {
    JsonValue::Array(v.iter().map(|&x| JsonValue::Number(x)).collect())
}

fn usize_vec_to_json(v: &[usize]) -> JsonValue {
    JsonValue::Array(v.iter().map(|&x| JsonValue::Number(x as f64)).collect())
}

fn eff_vec_to_json(scores: &[EfficiencyScore]) -> JsonValue {
    JsonValue::Array(
        scores
            .iter()
            .map(|s| {
                let mut m = BTreeMap::new();
                m.insert("jlms_u".into(), JsonValue::Number(s.jlms_u));
                m.insert("jlms_eff".into(), JsonValue::Number(s.jlms_eff));
                m.insert("bc88_eff".into(), JsonValue::Number(s.bc88_eff));
                m.insert("hs_u_lower".into(), JsonValue::Number(s.hs_u_lower));
                m.insert("hs_u_upper".into(), JsonValue::Number(s.hs_u_upper));
                m.insert("hs_eff_lower".into(), JsonValue::Number(s.hs_eff_lower));
                m.insert("hs_eff_upper".into(), JsonValue::Number(s.hs_eff_upper));
                JsonValue::Object(m)
            })
            .collect(),
    )
}

fn eff_summary_to_json(es: &sfpanel_core::EfficiencySummary) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("mean_bc88_eff".into(), JsonValue::Number(es.mean_bc88_eff));
    m.insert("min_bc88_eff".into(), JsonValue::Number(es.min_bc88_eff));
    m.insert("p10_bc88_eff".into(), JsonValue::Number(es.p10_bc88_eff));
    m.insert("p25_bc88_eff".into(), JsonValue::Number(es.p25_bc88_eff));
    m.insert(
        "median_bc88_eff".into(),
        JsonValue::Number(es.median_bc88_eff),
    );
    m.insert("p75_bc88_eff".into(), JsonValue::Number(es.p75_bc88_eff));
    m.insert("p90_bc88_eff".into(), JsonValue::Number(es.p90_bc88_eff));
    m.insert("max_bc88_eff".into(), JsonValue::Number(es.max_bc88_eff));
    m.insert("mean_jlms_u".into(), JsonValue::Number(es.mean_jlms_u));
    m.insert("mean_jlms_eff".into(), JsonValue::Number(es.mean_jlms_eff));
    JsonValue::Object(m)
}

fn cs_fit_to_json(fit: &CrossSectionFit, n_dropped_missing: usize) -> JsonValue {
    let mut map = BTreeMap::new();
    map.insert(
        "frontier".into(),
        JsonValue::String(fit.frontier.as_str().into()),
    );
    map.insert("dist".into(), JsonValue::String(fit.dist.as_str().into()));
    map.insert("vce".into(), JsonValue::String(fit.vce.as_str().into()));
    map.insert("n_obs".into(), JsonValue::Number(fit.n_obs as f64));
    map.insert(
        "n_dropped_missing".into(),
        JsonValue::Number(n_dropped_missing as f64),
    );
    map.insert(
        "dropped_x_cols".into(),
        usize_vec_to_json(&fit.dropped_x_cols),
    );
    map.insert("beta".into(), f64_vec_to_json(&fit.beta));
    map.insert("beta_se".into(), f64_vec_to_json(&fit.beta_se));
    map.insert("delta".into(), f64_vec_to_json(&fit.delta));
    map.insert("delta_se".into(), f64_vec_to_json(&fit.delta_se));
    map.insert("gamma".into(), f64_vec_to_json(&fit.gamma));
    map.insert("gamma_se".into(), f64_vec_to_json(&fit.gamma_se));
    map.insert("omega".into(), f64_vec_to_json(&fit.omega));
    map.insert("omega_se".into(), f64_vec_to_json(&fit.omega_se));
    map.insert("theta".into(), f64_vec_to_json(&fit.theta));
    map.insert("sigma_u".into(), JsonValue::Number(fit.sigma_u));
    map.insert("sigma_v".into(), JsonValue::Number(fit.sigma_v));
    map.insert("lambda".into(), JsonValue::Number(fit.lambda));
    map.insert("sigma2".into(), JsonValue::Number(fit.sigma2));
    map.insert("gamma_share".into(), JsonValue::Number(fit.gamma_share));
    map.insert("log_lik".into(), JsonValue::Number(fit.log_lik));
    map.insert("ols_log_lik".into(), JsonValue::Number(fit.ols_log_lik));
    map.insert(
        "lr_stat_vs_ols".into(),
        JsonValue::Number(fit.lr_stat_vs_ols),
    );
    map.insert("lr_p_value".into(), JsonValue::Number(fit.lr_p_value));
    map.insert("wald_chi2".into(), JsonValue::Number(fit.wald_chi2));
    map.insert("wald_df".into(), JsonValue::Number(fit.wald_df as f64));
    map.insert("wald_p_value".into(), JsonValue::Number(fit.wald_p_value));
    map.insert("aic".into(), JsonValue::Number(fit.aic));
    map.insert("bic".into(), JsonValue::Number(fit.bic));

    let mut sk = BTreeMap::new();
    sk.insert("skewness".into(), JsonValue::Number(fit.skewness.skewness));
    sk.insert("m3t_stat".into(), JsonValue::Number(fit.skewness.m3t_stat));
    sk.insert(
        "m3t_p_value".into(),
        JsonValue::Number(fit.skewness.m3t_p_value),
    );
    sk.insert(
        "wrong_skewness".into(),
        JsonValue::Bool(fit.skewness.wrong_skewness),
    );
    map.insert("skewness".into(), JsonValue::Object(sk));

    map.insert(
        "efficiency_summary".into(),
        eff_summary_to_json(&fit.efficiency_summary),
    );
    map.insert("efficiency".into(), eff_vec_to_json(&fit.efficiency));

    let mes = JsonValue::Array(
        fit.marginal_effects
            .iter()
            .map(|me| {
                let mut mm = BTreeMap::new();
                mm.insert("name".into(), JsonValue::String(me.name.clone()));
                mm.insert("ame_mean".into(), JsonValue::Number(me.ame_mean));
                mm.insert("ame_mean_se".into(), JsonValue::Number(me.ame_mean_se));
                mm.insert("ame_mean_z".into(), JsonValue::Number(me.ame_mean_z));
                mm.insert("ame_mean_p".into(), JsonValue::Number(me.ame_mean_p));
                mm.insert("ame_var".into(), JsonValue::Number(me.ame_var));
                mm.insert("ame_var_se".into(), JsonValue::Number(me.ame_var_se));
                mm.insert("mem_mean".into(), JsonValue::Number(me.mem_mean));
                mm.insert("mem_mean_se".into(), JsonValue::Number(me.mem_mean_se));
                mm.insert(
                    "is_non_monotonic".into(),
                    JsonValue::Bool(me.is_non_monotonic),
                );
                mm.insert(
                    "obs_mean_effects".into(),
                    f64_vec_to_json(&me.obs_mean_effects),
                );
                mm.insert(
                    "obs_var_effects".into(),
                    f64_vec_to_json(&me.obs_var_effects),
                );
                JsonValue::Object(mm)
            })
            .collect(),
    );
    map.insert("marginal_effects".into(), mes);
    map.insert("converged".into(), JsonValue::Bool(fit.converged));
    map.insert("grad_inf_norm".into(), JsonValue::Number(fit.grad_inf_norm));
    map.insert(
        "iterations".into(),
        JsonValue::Number(fit.iterations as f64),
    );
    JsonValue::Object(map)
}

fn panel_fit_to_json(fit: &PanelFit, n_dropped_missing: usize) -> JsonValue {
    let mut map = BTreeMap::new();
    map.insert("model".into(), JsonValue::String(fit.model.as_str().into()));
    map.insert(
        "frontier".into(),
        JsonValue::String(fit.frontier.as_str().into()),
    );
    map.insert("vce".into(), JsonValue::String(fit.vce.as_str().into()));
    map.insert("n_obs".into(), JsonValue::Number(fit.n_obs as f64));
    map.insert("n_panels".into(), JsonValue::Number(fit.n_panels as f64));
    map.insert(
        "n_dropped_missing".into(),
        JsonValue::Number(n_dropped_missing as f64),
    );
    map.insert(
        "n_singletons_dropped".into(),
        JsonValue::Number(fit.n_singletons_dropped as f64),
    );
    map.insert("beta".into(), f64_vec_to_json(&fit.beta));
    map.insert("beta_se".into(), f64_vec_to_json(&fit.beta_se));
    map.insert("sigma_u".into(), JsonValue::Number(fit.sigma_u));
    map.insert("sigma_v".into(), JsonValue::Number(fit.sigma_v));
    map.insert("lambda".into(), JsonValue::Number(fit.lambda));
    map.insert(
        "sigma_alpha".into(),
        fit.sigma_alpha
            .map(JsonValue::Number)
            .unwrap_or(JsonValue::Null),
    );
    map.insert(
        "sigma_eta".into(),
        fit.sigma_eta
            .map(JsonValue::Number)
            .unwrap_or(JsonValue::Null),
    );
    map.insert(
        "mu".into(),
        fit.mu.map(JsonValue::Number).unwrap_or(JsonValue::Null),
    );
    map.insert(
        "eta".into(),
        fit.eta.map(JsonValue::Number).unwrap_or(JsonValue::Null),
    );
    map.insert("firm_effects".into(), f64_vec_to_json(&fit.firm_effects));
    map.insert("kk_eta_endog".into(), f64_vec_to_json(&fit.kk_eta_endog));
    map.insert(
        "kk_eta_endog_se".into(),
        f64_vec_to_json(&fit.kk_eta_endog_se),
    );
    map.insert(
        "kk_endogeneity_wald".into(),
        fit.kk_endogeneity_wald
            .map(JsonValue::Number)
            .unwrap_or(JsonValue::Null),
    );
    map.insert(
        "kk_endogeneity_p".into(),
        fit.kk_endogeneity_p
            .map(JsonValue::Number)
            .unwrap_or(JsonValue::Null),
    );
    map.insert("log_lik".into(), JsonValue::Number(fit.log_lik));
    map.insert("ols_log_lik".into(), JsonValue::Number(fit.ols_log_lik));
    map.insert(
        "lr_stat_vs_ols".into(),
        JsonValue::Number(fit.lr_stat_vs_ols),
    );
    map.insert("lr_p_value".into(), JsonValue::Number(fit.lr_p_value));
    map.insert("wald_chi2".into(), JsonValue::Number(fit.wald_chi2));
    map.insert("wald_df".into(), JsonValue::Number(fit.wald_df as f64));
    map.insert("wald_p_value".into(), JsonValue::Number(fit.wald_p_value));
    map.insert("aic".into(), JsonValue::Number(fit.aic));
    map.insert("bic".into(), JsonValue::Number(fit.bic));

    let mut sk = BTreeMap::new();
    sk.insert("skewness".into(), JsonValue::Number(fit.skewness.skewness));
    sk.insert("m3t_stat".into(), JsonValue::Number(fit.skewness.m3t_stat));
    sk.insert(
        "m3t_p_value".into(),
        JsonValue::Number(fit.skewness.m3t_p_value),
    );
    sk.insert(
        "wrong_skewness".into(),
        JsonValue::Bool(fit.skewness.wrong_skewness),
    );
    map.insert("skewness".into(), JsonValue::Object(sk));

    map.insert("theta".into(), f64_vec_to_json(&fit.theta));
    map.insert(
        "efficiency_summary".into(),
        eff_summary_to_json(&fit.efficiency_summary),
    );
    map.insert("efficiency".into(), eff_vec_to_json(&fit.efficiency));
    map.insert(
        "persistent_efficiency".into(),
        eff_vec_to_json(&fit.persistent_efficiency),
    );
    map.insert(
        "overall_efficiency".into(),
        f64_vec_to_json(&fit.overall_efficiency),
    );
    map.insert("converged".into(), JsonValue::Bool(fit.converged));
    map.insert("grad_inf_norm".into(), JsonValue::Number(fit.grad_inf_norm));
    map.insert(
        "iterations".into(),
        JsonValue::Number(fit.iterations as f64),
    );
    JsonValue::Object(map)
}

fn write_output(json: &JsonValue, out_path: Option<String>) -> Result<(), SfError> {
    let text = json.to_json_string();
    match out_path {
        Some(p) => fs::write(&p, format!("{text}\n"))
            .map_err(|e| SfError::ParseError(format!("failed to write '{p}': {e}"))),
        None => {
            println!("{text}");
            Ok(())
        }
    }
}

fn cmd_cross_section(args: &[String]) -> Result<(), SfError> {
    let out_path = find_flag(args, "--out");
    let mut n_dropped_missing = 0usize;
    let spec = if let Some(in_path) = find_flag(args, "--input") {
        let raw = fs::read_to_string(&in_path)
            .map_err(|e| SfError::ParseError(format!("failed to read '{in_path}': {e}")))?;
        let root = JsonValue::parse(&raw)?;
        parse_cs_spec_from_json(&root)?
    } else if let Some(csv_path) = find_flag(args, "--csv") {
        let tbl = CsvTable::from_path(&csv_path)?;
        let y_col = find_flag(args, "--y")
            .ok_or_else(|| SfError::InvalidInput("--csv requires --y <col>".into()))?;
        let x_arg = find_flag(args, "--x")
            .ok_or_else(|| SfError::InvalidInput("--csv requires --x <c1,c2,...>".into()))?;
        let x_cols = split_cols(&x_arg);
        let zmu_cols = find_flag(args, "--z-mu")
            .map(|s| split_cols(&s))
            .unwrap_or_default();
        let zu_cols = find_flag(args, "--z-u")
            .map(|s| split_cols(&s))
            .unwrap_or_default();
        let wv_cols = find_flag(args, "--w-v")
            .map(|s| split_cols(&s))
            .unwrap_or_default();

        let mut all_cols =
            Vec::with_capacity(1 + x_cols.len() + zmu_cols.len() + zu_cols.len() + wv_cols.len());
        all_cols.push(y_col);
        all_cols.extend(x_cols.iter().cloned());
        all_cols.extend(zmu_cols.iter().cloned());
        all_cols.extend(zu_cols.iter().cloned());
        all_cols.extend(wv_cols.iter().cloned());

        let policy = if has_flag(args, "--drop-missing") {
            CsvMissingPolicy::DropRow
        } else {
            CsvMissingPolicy::Error
        };
        let ext = tbl.extract_numeric(&all_cols, policy)?;
        n_dropped_missing = ext.n_dropped_missing;

        let mut off = 1usize;
        let y = ext.columns[0].clone();
        let x_slices: Vec<&[f64]> = ext.columns[off..off + x_cols.len()]
            .iter()
            .map(|v| v.as_slice())
            .collect();
        off += x_cols.len();
        let x = matrix_from_columns(&x_slices, true)?;

        let frontier = match find_flag(args, "--frontier") {
            Some(s) => parse_frontier(&s)?,
            None => FrontierType::Production,
        };
        let dist = match find_flag(args, "--dist") {
            Some(s) => parse_cs_dist(&s)?,
            None => CrossSectionDist::HalfNormal,
        };
        let mut spec = CrossSectionSpec::new(y, x, frontier, dist);
        if !zmu_cols.is_empty() {
            let sl: Vec<&[f64]> = ext.columns[off..off + zmu_cols.len()]
                .iter()
                .map(|v| v.as_slice())
                .collect();
            off += zmu_cols.len();
            spec.z_mu = Some(matrix_from_columns(&sl, true)?);
            let mut names = vec!["_cons".to_string()];
            names.extend(zmu_cols);
            spec.z_mu_names = Some(names);
        }
        if !zu_cols.is_empty() {
            let sl: Vec<&[f64]> = ext.columns[off..off + zu_cols.len()]
                .iter()
                .map(|v| v.as_slice())
                .collect();
            off += zu_cols.len();
            spec.z_u = Some(matrix_from_columns(&sl, true)?);
            let mut names = vec!["_cons".to_string()];
            names.extend(zu_cols);
            spec.z_u_names = Some(names);
        }
        if !wv_cols.is_empty() {
            let sl: Vec<&[f64]> = ext.columns[off..off + wv_cols.len()]
                .iter()
                .map(|v| v.as_slice())
                .collect();
            spec.w_v = Some(matrix_from_columns(&sl, true)?);
        }
        if let Some(v) = find_flag(args, "--vce") {
            spec.vce = parse_vce(&v)?;
        }
        if let Some(cl_col) = find_flag(args, "--cluster") {
            spec.clusters = Some(tbl.extract_ids(&cl_col, &ext.kept_rows)?);
            if find_flag(args, "--vce").is_none() {
                spec.vce = VceType::Cluster;
            }
        }
        spec.drop_collinear = has_flag(args, "--drop-collinear");
        spec
    } else {
        return Err(SfError::InvalidInput(
            "cross-section requires --input <json> or --csv <csv>".into(),
        ));
    };

    let fit = fit_cross_section(&spec)?;
    write_output(&cs_fit_to_json(&fit, n_dropped_missing), out_path)
}

fn cmd_panel(args: &[String]) -> Result<(), SfError> {
    let out_path = find_flag(args, "--out");
    let mut n_dropped_missing = 0usize;
    let spec = if let Some(in_path) = find_flag(args, "--input") {
        let raw = fs::read_to_string(&in_path)
            .map_err(|e| SfError::ParseError(format!("failed to read '{in_path}': {e}")))?;
        let root = JsonValue::parse(&raw)?;
        parse_panel_spec_from_json(&root)?
    } else if let Some(csv_path) = find_flag(args, "--csv") {
        let tbl = CsvTable::from_path(&csv_path)?;
        let id_col = find_flag(args, "--id")
            .ok_or_else(|| SfError::InvalidInput("--csv requires --id <col>".into()))?;
        let time_col = find_flag(args, "--time")
            .ok_or_else(|| SfError::InvalidInput("--csv requires --time <col>".into()))?;
        let y_col = find_flag(args, "--y")
            .ok_or_else(|| SfError::InvalidInput("--csv requires --y <col>".into()))?;
        let x_arg = find_flag(args, "--x")
            .ok_or_else(|| SfError::InvalidInput("--csv requires --x <c1,c2,...>".into()))?;
        let x_cols = split_cols(&x_arg);

        let mut all_cols = Vec::with_capacity(2 + x_cols.len());
        all_cols.push(time_col);
        all_cols.push(y_col);
        all_cols.extend(x_cols.iter().cloned());

        let policy = if has_flag(args, "--drop-missing") {
            CsvMissingPolicy::DropRow
        } else {
            CsvMissingPolicy::Error
        };
        let ext = tbl.extract_numeric(&all_cols, policy)?;
        n_dropped_missing = ext.n_dropped_missing;

        let ids = tbl.extract_ids(&id_col, &ext.kept_rows)?;
        let time = ext.columns[0].clone();
        let y = ext.columns[1].clone();
        let model = match find_flag(args, "--model") {
            Some(s) => parse_panel_model(&s)?,
            None => PanelModel::TfeChenSchmidtWang2014,
        };
        let add_const = !matches!(
            model,
            PanelModel::TfeChenSchmidtWang2014 | PanelModel::TfeDummy
        );
        let x_slices: Vec<&[f64]> = ext.columns[2..].iter().map(|v| v.as_slice()).collect();
        let x = matrix_from_columns(&x_slices, add_const)?;
        let frontier = match find_flag(args, "--frontier") {
            Some(s) => parse_frontier(&s)?,
            None => FrontierType::Production,
        };
        let mut spec = PanelSpec::new(y, x, ids, time, frontier, model);
        if let Some(nd) = find_flag(args, "--n-draws") {
            spec.n_draws = nd
                .parse::<usize>()
                .map_err(|_| SfError::InvalidInput("invalid --n-draws".into()))?;
        }
        if let Some(v) = find_flag(args, "--vce") {
            spec.vce = parse_vce(&v)?;
        }
        spec.drop_singletons = has_flag(args, "--drop-singletons");
        spec
    } else {
        return Err(SfError::InvalidInput(
            "panel requires --input <json> or --csv <csv>".into(),
        ));
    };

    let fit = fit_panel(&spec)?;
    write_output(&panel_fit_to_json(&fit, n_dropped_missing), out_path)
}

fn cmd_eval_ll(args: &[String]) -> Result<(), SfError> {
    let in_path = find_flag(args, "--input")
        .ok_or_else(|| SfError::InvalidInput("eval-ll requires --input <request.json>".into()))?;
    let raw = fs::read_to_string(&in_path)
        .map_err(|e| SfError::ParseError(format!("failed to read '{in_path}': {e}")))?;
    let root = JsonValue::parse(&raw)?;
    let theta = parse_f64_vec(
        root.get("theta")
            .ok_or_else(|| SfError::InvalidInput("eval-ll requires 'theta'".into()))?,
        "theta",
    )?;
    let (ll, grad) = if root.get("ids").is_some() {
        let spec = parse_panel_spec_from_json(&root)?;
        panel_loglik_and_grad(&spec, &theta)?
    } else {
        let spec = parse_cs_spec_from_json(&root)?;
        cross_section_loglik_and_grad(&spec, &theta)?
    };
    let mut map = BTreeMap::new();
    map.insert("log_lik".into(), JsonValue::Number(ll));
    map.insert("grad".into(), f64_vec_to_json(&grad));
    write_output(&JsonValue::Object(map), None)
}

fn cmd_bench(args: &[String]) -> Result<(), SfError> {
    let in_path = find_flag(args, "--input")
        .ok_or_else(|| SfError::InvalidInput("bench requires --input <request.json>".into()))?;
    let out_path = find_flag(args, "--out");
    let runs = find_flag(args, "--runs")
        .map(|s| {
            s.parse::<usize>()
                .map_err(|_| SfError::InvalidInput("invalid --runs".into()))
        })
        .transpose()?
        .unwrap_or(9)
        .max(1);
    let warmup = find_flag(args, "--warmup")
        .map(|s| {
            s.parse::<usize>()
                .map_err(|_| SfError::InvalidInput("invalid --warmup".into()))
        })
        .transpose()?
        .unwrap_or(1);
    let eval_only = find_flag(args, "--eval-only")
        .map(|s| {
            s.parse::<usize>()
                .map_err(|_| SfError::InvalidInput("invalid --eval-only".into()))
        })
        .transpose()?
        .unwrap_or(0);

    let raw = fs::read_to_string(&in_path)
        .map_err(|e| SfError::ParseError(format!("failed to read '{in_path}': {e}")))?;
    let root = JsonValue::parse(&raw)?;

    if eval_only > 0 {
        let theta = parse_f64_vec(
            root.get("theta").ok_or_else(|| {
                SfError::InvalidInput("bench --eval-only requires 'theta'".into())
            })?,
            "theta",
        )?;
        let mut times_ms = Vec::with_capacity(runs);
        let mut last_ll = 0.0;
        let mut last_grad = Vec::new();
        if root.get("ids").is_some() {
            let spec = parse_panel_spec_from_json(&root)?;
            let evaluator = PanelEvaluator::new(&spec)?;
            for _ in 0..warmup {
                let _ = evaluator.eval_ll_grad(&theta)?;
            }
            for _ in 0..runs {
                let t0 = Instant::now();
                for _ in 0..eval_only {
                    let (ll, g) = evaluator.eval_ll_grad(&theta)?;
                    last_ll = ll;
                    last_grad = g;
                }
                times_ms.push(t0.elapsed().as_secs_f64() * 1000.0 / (eval_only as f64));
            }
        } else {
            let spec = parse_cs_spec_from_json(&root)?;
            let evaluator = CrossSectionEvaluator::new(&spec)?;
            for _ in 0..warmup {
                let _ = evaluator.eval_ll_grad(&theta)?;
            }
            for _ in 0..runs {
                let t0 = Instant::now();
                for _ in 0..eval_only {
                    let (ll, g) = evaluator.eval_ll_grad(&theta)?;
                    last_ll = ll;
                    last_grad = g;
                }
                times_ms.push(t0.elapsed().as_secs_f64() * 1000.0 / (eval_only as f64));
            }
        }
        let mut sorted = times_ms.clone();
        sorted.sort_by(f64::total_cmp);
        let median_ms = if sorted.len() % 2 == 1 {
            sorted[sorted.len() / 2]
        } else {
            0.5 * (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2])
        };
        let mut map = BTreeMap::new();
        map.insert("runs".into(), JsonValue::Number(runs as f64));
        map.insert("eval_only_reps".into(), JsonValue::Number(eval_only as f64));
        map.insert("median_ms".into(), JsonValue::Number(median_ms));
        map.insert("min_ms".into(), JsonValue::Number(sorted[0]));
        map.insert("max_ms".into(), JsonValue::Number(sorted[sorted.len() - 1]));
        map.insert("log_lik".into(), JsonValue::Number(last_ll));
        map.insert("grad".into(), f64_vec_to_json(&last_grad));
        return write_output(&JsonValue::Object(map), out_path);
    }

    let mut times_ms = Vec::with_capacity(runs);
    let (log_lik, theta, se, converged, n_obs, summary) = if root.get("ids").is_some() {
        let spec = parse_panel_spec_from_json(&root)?;
        for _ in 0..warmup {
            let _ = fit_panel(&spec)?;
        }
        let mut last_fit = None;
        for _ in 0..runs {
            let t0 = Instant::now();
            let fit = fit_panel(&spec)?;
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            last_fit = Some(fit);
        }
        let fit = last_fit.ok_or_else(|| SfError::NumericalError("no benchmark runs".into()))?;
        let mut se_vec = Vec::with_capacity(fit.theta.len());
        for i in 0..fit.theta.len() {
            se_vec.push(fit.vcov.get(i, i).max(0.0).sqrt());
        }
        (
            fit.log_lik,
            fit.theta,
            se_vec,
            fit.converged,
            fit.n_obs,
            eff_summary_to_json(&fit.efficiency_summary),
        )
    } else {
        let spec = parse_cs_spec_from_json(&root)?;
        for _ in 0..warmup {
            let _ = fit_cross_section(&spec)?;
        }
        let mut last_fit = None;
        for _ in 0..runs {
            let t0 = Instant::now();
            let fit = fit_cross_section(&spec)?;
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            last_fit = Some(fit);
        }
        let fit = last_fit.ok_or_else(|| SfError::NumericalError("no benchmark runs".into()))?;
        let mut se_vec = Vec::with_capacity(fit.theta.len());
        for i in 0..fit.theta.len() {
            se_vec.push(fit.vcov.get(i, i).max(0.0).sqrt());
        }
        (
            fit.log_lik,
            fit.theta,
            se_vec,
            fit.converged,
            fit.n_obs,
            eff_summary_to_json(&fit.efficiency_summary),
        )
    };

    let mut sorted = times_ms.clone();
    sorted.sort_by(f64::total_cmp);
    let median_ms = if sorted.len() % 2 == 1 {
        sorted[sorted.len() / 2]
    } else {
        0.5 * (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2])
    };
    let min_ms = sorted[0];
    let max_ms = sorted[sorted.len() - 1];

    let mut map = BTreeMap::new();
    map.insert("runs".into(), JsonValue::Number(runs as f64));
    map.insert("n_obs".into(), JsonValue::Number(n_obs as f64));
    map.insert("median_ms".into(), JsonValue::Number(median_ms));
    map.insert("min_ms".into(), JsonValue::Number(min_ms));
    map.insert("max_ms".into(), JsonValue::Number(max_ms));
    map.insert("times_ms".into(), f64_vec_to_json(&times_ms));
    map.insert("log_lik".into(), JsonValue::Number(log_lik));
    map.insert("theta".into(), f64_vec_to_json(&theta));
    map.insert("se".into(), f64_vec_to_json(&se));
    map.insert("converged".into(), JsonValue::Bool(converged));
    map.insert("efficiency_summary".into(), summary);
    write_output(&JsonValue::Object(map), out_path)
}
