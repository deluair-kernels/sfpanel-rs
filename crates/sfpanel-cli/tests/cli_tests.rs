use std::fs;
use std::path::PathBuf;
use std::process::Command;

use sfpanel_core::JsonValue;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_sfpanel")
}

fn temp_file(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("sfpanel_cli_test_{}_{name}", std::process::id()));
    p
}

#[test]
fn test_cli_cross_section_json_and_csv() {
    let json_req = r#"{
        "frontier": "production",
        "dist": "half_normal",
        "y": [2.1, 2.9, 3.2, 4.0, 4.1, 4.9, 5.1, 5.8, 6.2, 6.9, 7.2, 7.9],
        "x": [
            [1.0, 0.0], [1.0, 1.0], [1.0, 1.5], [1.0, 2.2],
            [1.0, 2.5], [1.0, 3.1], [1.0, 3.4], [1.0, 4.0],
            [1.0, 4.5], [1.0, 5.1], [1.0, 5.5], [1.0, 6.0]
        ]
    }"#;
    let in_path = temp_file("cs.json");
    fs::write(&in_path, json_req).expect("write json");

    let out = Command::new(bin_path())
        .args(["cross-section", "--input", in_path.to_str().expect("utf8")])
        .output()
        .expect("run sfpanel");
    fs::remove_file(&in_path).ok();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed = JsonValue::parse(&String::from_utf8_lossy(&out.stdout)).expect("valid json");
    assert!(parsed.get("log_lik").and_then(|v| v.as_f64()).is_some());

    let csv_data = "y,x1,x2\n\
        2.1,0.5,1.0\n2.9,1.2,0.8\n3.4,1.8,1.2\n4.0,2.3,1.1\n\
        4.3,2.7,0.9\n5.0,3.3,1.4\n5.2,3.6,1.0\n5.9,4.1,1.3\n\
        6.1,4.4,0.8\n6.8,5.0,1.2\n7.3,5.4,1.5\n7.8,5.9,1.1\n";
    let csv_path = temp_file("cs.csv");
    fs::write(&csv_path, csv_data).expect("write csv");

    let out_csv = Command::new(bin_path())
        .args([
            "cross-section",
            "--csv",
            csv_path.to_str().expect("utf8"),
            "--y",
            "y",
            "--x",
            "x1,x2",
            "--dist",
            "exponential",
        ])
        .output()
        .expect("run csv");
    fs::remove_file(&csv_path).ok();
    assert!(
        out_csv.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_csv.stderr)
    );
    let parsed_csv =
        JsonValue::parse(&String::from_utf8_lossy(&out_csv.stdout)).expect("valid json");
    assert_eq!(
        parsed_csv.get("dist").and_then(|v| v.as_str()),
        Some("exponential")
    );
}

#[test]
fn test_cli_panel_csv_and_error_exit() {
    let csv_data = "id,time,y,x1,x2\n\
        1,1,2.2,0.5,1.0\n1,2,2.8,1.0,1.1\n1,3,3.3,1.4,0.9\n\
        2,1,1.9,0.4,0.8\n2,2,2.6,0.9,1.2\n2,3,3.1,1.3,1.0\n\
        3,1,2.5,0.6,1.1\n3,2,3.2,1.2,1.3\n3,3,3.7,1.6,1.2\n\
        4,1,2.0,0.3,0.9\n4,2,2.7,0.8,1.0\n4,3,3.2,1.2,1.1\n";
    let csv_path = temp_file("panel.csv");
    fs::write(&csv_path, csv_data).expect("write csv");

    let out = Command::new(bin_path())
        .args([
            "panel",
            "--csv",
            csv_path.to_str().expect("utf8"),
            "--id",
            "id",
            "--time",
            "time",
            "--y",
            "y",
            "--x",
            "x1,x2",
            "--model",
            "tfe_csw2014",
        ])
        .output()
        .expect("run panel csv");
    fs::remove_file(&csv_path).ok();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed = JsonValue::parse(&String::from_utf8_lossy(&out.stdout)).expect("valid json");
    assert_eq!(
        parsed.get("model").and_then(|v| v.as_str()),
        Some("tfe_csw2014")
    );
    assert!(
        parsed
            .get("skewness")
            .and_then(|v| v.get("skewness"))
            .and_then(|v| v.as_f64())
            .is_some(),
        "panel JSON output must include skewness diagnostics"
    );

    // Reject negative / fractional / NaN CSV IDs
    for bad_id in ["-1", "1.5", "NaN"] {
        let bad_csv = format!("id,time,y,x1\n{bad_id},1,2.0,1.0\n2,1,2.5,1.2\n2,2,3.0,1.5\n3,1,2.1,0.9\n3,2,2.7,1.4\n");
        let bad_csv_path = temp_file(&format!("bad_id_{bad_id}.csv"));
        fs::write(&bad_csv_path, bad_csv).expect("write bad csv");
        let bad_res = Command::new(bin_path())
            .args([
                "panel",
                "--csv",
                bad_csv_path.to_str().expect("utf8"),
                "--id",
                "id",
                "--time",
                "time",
                "--y",
                "y",
                "--x",
                "x1",
                "--model",
                "pitt_lee_hn",
            ])
            .output()
            .expect("run bad id csv");
        fs::remove_file(&bad_csv_path).ok();
        assert!(
            !bad_res.status.success(),
            "expected failure for id={bad_id}"
        );
    }

    // Reject malformed JSON input
    let bad_json_path = temp_file("bad.json");
    fs::write(&bad_json_path, "{not valid json").expect("write bad json");
    let bad_j = Command::new(bin_path())
        .args([
            "cross-section",
            "--input",
            bad_json_path.to_str().expect("utf8"),
        ])
        .output()
        .expect("run bad json");
    fs::remove_file(&bad_json_path).ok();
    assert!(!bad_j.status.success());

    let bad = Command::new(bin_path())
        .args(["unknown-cmd"])
        .output()
        .expect("run bad");
    assert!(!bad.status.success());
}

#[test]
fn test_cli_real_csv_vce_and_bench_subcommand() {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root")
        .to_path_buf();
    let cms_csv = repo_root.join("data/cms_hcris_fy2024_sth.csv");

    let out = Command::new(bin_path())
        .args([
            "cross-section",
            "--csv",
            cms_csv.to_str().expect("utf8"),
            "--y",
            "ln(total_costs)",
            "--x",
            "ln(discharges),ln(outpatient_charges),ln(beds),ln(wage_fte)",
            "--frontier",
            "cost",
            "--dist",
            "exponential",
            "--vce",
            "cluster",
            "--cluster",
            "state",
        ])
        .output()
        .expect("run cms csv");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed = JsonValue::parse(&String::from_utf8_lossy(&out.stdout)).expect("valid json");
    assert_eq!(parsed.get("vce").and_then(|v| v.as_str()), Some("cluster"));
    assert_eq!(parsed.get("n_obs").and_then(|v| v.as_usize()), Some(2977));

    // Also test in-process bench subcommand
    let json_req = r#"{
        "frontier": "production",
        "dist": "half_normal",
        "y": [2.1, 2.9, 3.2, 4.0, 4.1, 4.9, 5.1, 5.8, 6.2, 6.9, 7.2, 7.9],
        "x": [
            [1.0, 0.0], [1.0, 1.0], [1.0, 1.5], [1.0, 2.2],
            [1.0, 2.5], [1.0, 3.1], [1.0, 3.4], [1.0, 4.0],
            [1.0, 4.5], [1.0, 5.1], [1.0, 5.5], [1.0, 6.0]
        ]
    }"#;
    let in_path = temp_file("bench.json");
    fs::write(&in_path, json_req).expect("write bench json");
    let bench_out = Command::new(bin_path())
        .args([
            "bench",
            "--input",
            in_path.to_str().expect("utf8"),
            "--runs",
            "3",
            "--warmup",
            "1",
        ])
        .output()
        .expect("run bench");
    fs::remove_file(&in_path).ok();
    assert!(
        bench_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&bench_out.stderr)
    );
    let bjson = JsonValue::parse(&String::from_utf8_lossy(&bench_out.stdout)).expect("bench json");
    assert!(bjson.get("median_ms").and_then(|v| v.as_f64()).is_some());
}
