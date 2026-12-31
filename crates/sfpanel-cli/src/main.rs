//! Command-line interface for `sfpanel-core` cross-sectional and panel Stochastic Frontier Analysis.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::process;

use sfpanel_core::{
    cross_section_loglik_and_grad, fit_cross_section, fit_panel, panel_loglik_and_grad,
    CrossSectionDist, CrossSectionFit, CrossSectionSpec, DenseMatrix, EfficiencyScore,
    FrontierType, JsonValue, KlhMethod, OptimOptions, PanelFit, PanelModel, PanelSpec, SfError,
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
        other => Err(SfError::InvalidInput(format!(
            "unknown subcommand '{other}'; expected cross-section, panel, or eval-ll"
        ))),
    }
}

fn print_usage() {
    println!(
        "sfpanel - General-purpose Cross-Sectional and Panel Stochastic Frontier Analysis\n\
         \n\
         USAGE:\n\
         \tsfpanel cross-section --input <request.json> [--out <output.json>]\n\
         \tsfpanel cross-section --csv <data.csv> --y <col> --x <c1,c2,...> [--frontier production|cost] [--dist half_normal|exponential|truncated_normal] [--z-mu <c1,...>] [--z-u <c1,...>] [--w-v <c1,...>] [--out <output.json>]\n\
         \tsfpanel panel --input <request.json> [--out <output.json>]\n\
         \tsfpanel panel --csv <data.csv> --id <col> --time <col> --y <col> --x <c1,c2,...> --model <pitt_lee_hn|pitt_lee_tn|bc92|tfe_csw2014|tfe_dummy|tre_halton|klh_2014|kk17> [--frontier production|cost] [--n-draws 200] [--out <output.json>]\n\
         \tsfpanel eval-ll --input <request.json>"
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

fn parse_panel_model(s: &str) -> Result<PanelModel, SfError> {
    match s.to_ascii_lowercase().as_str() {
        "pitt_lee_hn" | "pitt-lee-hn" | "pl_hn" => Ok(PanelModel::PittLeeHalfNormal),
        "pitt_lee_tn" | "pitt-lee-tn" | "pl_tn" => Ok(PanelModel::PittLeeTruncNormal),
        "battese_coelli_92" | "bc92" => Ok(PanelModel::BatteseCoelli92),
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

struct CsvTable {
    headers: Vec<String>,
    cols: Vec<Vec<f64>>,
    n_rows: usize,
}

fn load_csv(path: &str) -> Result<CsvTable, SfError> {
    let content = fs::read_to_string(path)
        .map_err(|e| SfError::ParseError(format!("failed to read CSV '{path}': {e}")))?;
    let mut lines = content.lines().filter(|l| !l.trim().is_empty());
    let header_line = lines
        .next()
        .ok_or_else(|| SfError::ParseError("CSV file is empty".to_string()))?;
    let headers: Vec<String> = header_line
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();
    if headers.is_empty() {
        return Err(SfError::ParseError("CSV has no columns".to_string()));
    }
    let mut cols: Vec<Vec<f64>> = vec![Vec::new(); headers.len()];
    let mut n_rows = 0usize;
    for (line_idx, line) in lines.enumerate() {
        let fields: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if fields.len() != headers.len() {
            return Err(SfError::ParseError(format!(
                "CSV row {} has {} fields, expected {}",
                line_idx + 2,
                fields.len(),
                headers.len()
            )));
        }
        for (c, field) in fields.iter().enumerate() {
            let v = field.parse::<f64>().map_err(|_| {
                SfError::ParseError(format!(
                    "CSV row {} col '{}' invalid float '{}'",
                    line_idx + 2,
                    headers[c],
                    field
                ))
            })?;
            if !v.is_finite() {
                return Err(SfError::ParseError(format!(
                    "CSV row {} col '{}' non-finite float '{}'",
                    line_idx + 2,
                    headers[c],
                    field
                )));
            }
            cols[c].push(v);
        }
        n_rows += 1;
    }
    Ok(CsvTable {
        headers,
        cols,
        n_rows,
    })
}

fn csv_col<'a>(tbl: &'a CsvTable, name: &str) -> Result<&'a [f64], SfError> {
    let idx = tbl
        .headers
        .iter()
        .position(|h| h == name)
        .ok_or_else(|| SfError::InvalidInput(format!("column '{name}' not found in CSV")))?;
    Ok(&tbl.cols[idx])
}

fn csv_matrix(
    tbl: &CsvTable,
    col_names: &[String],
    add_const: bool,
) -> Result<DenseMatrix, SfError> {
    let ncols = col_names.len() + usize::from(add_const);
    let mut mat = DenseMatrix::zeros(tbl.n_rows, ncols);
    let mut c_offset = 0usize;
    if add_const {
        for r in 0..tbl.n_rows {
            mat.set(r, 0, 1.0);
        }
        c_offset = 1;
    }
    for (j, name) in col_names.iter().enumerate() {
        let col = csv_col(tbl, name)?;
        for (r, &v) in col.iter().enumerate() {
            mat.set(r, c_offset + j, v);
        }
    }
    Ok(mat)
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

fn cs_fit_to_json(fit: &CrossSectionFit) -> JsonValue {
    let mut map = BTreeMap::new();
    map.insert(
        "frontier".into(),
        JsonValue::String(fit.frontier.as_str().into()),
    );
    map.insert("dist".into(), JsonValue::String(fit.dist.as_str().into()));
    map.insert("n_obs".into(), JsonValue::Number(fit.n_obs as f64));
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

    let mut es = BTreeMap::new();
    es.insert(
        "mean_bc88_eff".into(),
        JsonValue::Number(fit.efficiency_summary.mean_bc88_eff),
    );
    es.insert(
        "min_bc88_eff".into(),
        JsonValue::Number(fit.efficiency_summary.min_bc88_eff),
    );
    es.insert(
        "max_bc88_eff".into(),
        JsonValue::Number(fit.efficiency_summary.max_bc88_eff),
    );
    es.insert(
        "mean_jlms_u".into(),
        JsonValue::Number(fit.efficiency_summary.mean_jlms_u),
    );
    es.insert(
        "mean_jlms_eff".into(),
        JsonValue::Number(fit.efficiency_summary.mean_jlms_eff),
    );
    map.insert("efficiency_summary".into(), JsonValue::Object(es));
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

fn panel_fit_to_json(fit: &PanelFit) -> JsonValue {
    let mut map = BTreeMap::new();
    map.insert("model".into(), JsonValue::String(fit.model.as_str().into()));
    map.insert(
        "frontier".into(),
        JsonValue::String(fit.frontier.as_str().into()),
    );
    map.insert("n_obs".into(), JsonValue::Number(fit.n_obs as f64));
    map.insert("n_panels".into(), JsonValue::Number(fit.n_panels as f64));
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

    let mut es = BTreeMap::new();
    es.insert(
        "mean_bc88_eff".into(),
        JsonValue::Number(fit.efficiency_summary.mean_bc88_eff),
    );
    es.insert(
        "min_bc88_eff".into(),
        JsonValue::Number(fit.efficiency_summary.min_bc88_eff),
    );
    es.insert(
        "max_bc88_eff".into(),
        JsonValue::Number(fit.efficiency_summary.max_bc88_eff),
    );
    es.insert(
        "mean_jlms_u".into(),
        JsonValue::Number(fit.efficiency_summary.mean_jlms_u),
    );
    es.insert(
        "mean_jlms_eff".into(),
        JsonValue::Number(fit.efficiency_summary.mean_jlms_eff),
    );
    map.insert("efficiency_summary".into(), JsonValue::Object(es));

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
    let spec = if let Some(in_path) = find_flag(args, "--input") {
        let raw = fs::read_to_string(&in_path)
            .map_err(|e| SfError::ParseError(format!("failed to read '{in_path}': {e}")))?;
        let root = JsonValue::parse(&raw)?;
        parse_cs_spec_from_json(&root)?
    } else if let Some(csv_path) = find_flag(args, "--csv") {
        let tbl = load_csv(&csv_path)?;
        let y_col = find_flag(args, "--y")
            .ok_or_else(|| SfError::InvalidInput("--csv requires --y <col>".into()))?;
        let x_arg = find_flag(args, "--x")
            .ok_or_else(|| SfError::InvalidInput("--csv requires --x <c1,c2,...>".into()))?;
        let x_cols: Vec<String> = x_arg.split(',').map(|s| s.trim().to_string()).collect();
        let y = csv_col(&tbl, &y_col)?.to_vec();
        let x = csv_matrix(&tbl, &x_cols, true)?;
        let frontier = match find_flag(args, "--frontier") {
            Some(s) => parse_frontier(&s)?,
            None => FrontierType::Production,
        };
        let dist = match find_flag(args, "--dist") {
            Some(s) => parse_cs_dist(&s)?,
            None => CrossSectionDist::HalfNormal,
        };
        let mut spec = CrossSectionSpec::new(y, x, frontier, dist);
        if let Some(zmu_arg) = find_flag(args, "--z-mu") {
            let cols: Vec<String> = zmu_arg.split(',').map(|s| s.trim().to_string()).collect();
            spec.z_mu = Some(csv_matrix(&tbl, &cols, true)?);
            let mut names = vec!["_cons".to_string()];
            names.extend(cols);
            spec.z_mu_names = Some(names);
        }
        if let Some(zu_arg) = find_flag(args, "--z-u") {
            let cols: Vec<String> = zu_arg.split(',').map(|s| s.trim().to_string()).collect();
            spec.z_u = Some(csv_matrix(&tbl, &cols, true)?);
            let mut names = vec!["_cons".to_string()];
            names.extend(cols);
            spec.z_u_names = Some(names);
        }
        if let Some(wv_arg) = find_flag(args, "--w-v") {
            let cols: Vec<String> = wv_arg.split(',').map(|s| s.trim().to_string()).collect();
            spec.w_v = Some(csv_matrix(&tbl, &cols, true)?);
        }
        spec
    } else {
        return Err(SfError::InvalidInput(
            "cross-section requires --input <json> or --csv <csv>".into(),
        ));
    };

    let fit = fit_cross_section(&spec)?;
    write_output(&cs_fit_to_json(&fit), out_path)
}

fn cmd_panel(args: &[String]) -> Result<(), SfError> {
    let out_path = find_flag(args, "--out");
    let spec = if let Some(in_path) = find_flag(args, "--input") {
        let raw = fs::read_to_string(&in_path)
            .map_err(|e| SfError::ParseError(format!("failed to read '{in_path}': {e}")))?;
        let root = JsonValue::parse(&raw)?;
        parse_panel_spec_from_json(&root)?
    } else if let Some(csv_path) = find_flag(args, "--csv") {
        let tbl = load_csv(&csv_path)?;
        let id_col = find_flag(args, "--id")
            .ok_or_else(|| SfError::InvalidInput("--csv requires --id <col>".into()))?;
        let time_col = find_flag(args, "--time")
            .ok_or_else(|| SfError::InvalidInput("--csv requires --time <col>".into()))?;
        let y_col = find_flag(args, "--y")
            .ok_or_else(|| SfError::InvalidInput("--csv requires --y <col>".into()))?;
        let x_arg = find_flag(args, "--x")
            .ok_or_else(|| SfError::InvalidInput("--csv requires --x <c1,c2,...>".into()))?;
        let x_cols: Vec<String> = x_arg.split(',').map(|s| s.trim().to_string()).collect();
        let id_vals = csv_col(&tbl, &id_col)?;
        let mut ids = Vec::with_capacity(id_vals.len());
        for (row_idx, &v) in id_vals.iter().enumerate() {
            if !v.is_finite() || v < 0.0 || (v - v.round()).abs() > 1e-9 {
                return Err(SfError::InvalidInput(format!(
                    "invalid panel id '{v}' at row {row_idx}; expected non-negative integer"
                )));
            }
            ids.push(v.round() as usize);
        }
        let time = csv_col(&tbl, &time_col)?.to_vec();
        let y = csv_col(&tbl, &y_col)?.to_vec();
        let model = match find_flag(args, "--model") {
            Some(s) => parse_panel_model(&s)?,
            None => PanelModel::TfeChenSchmidtWang2014,
        };
        let add_const = !matches!(
            model,
            PanelModel::TfeChenSchmidtWang2014 | PanelModel::TfeDummy
        );
        let x = csv_matrix(&tbl, &x_cols, add_const)?;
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
        spec
    } else {
        return Err(SfError::InvalidInput(
            "panel requires --input <json> or --csv <csv>".into(),
        ));
    };

    let fit = fit_panel(&spec)?;
    write_output(&panel_fit_to_json(&fit), out_path)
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
