use std::fs;
use std::io::Write;
use std::process::Command;

use serde_json::Value;
use tempfile::tempdir;

fn cli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_durer-cli")
}

#[test]
fn cli_runs_gate_power_splits_audit_arch_and_report() {
    let dir = tempdir().unwrap();

    // 1. gate subcommand
    let base_p = dir.path().join("base.jsonl");
    let cand_p = dir.path().join("cand.jsonl");
    let mut bf = fs::File::create(&base_p).unwrap();
    let mut cf = fs::File::create(&cand_p).unwrap();
    for idx in 0..40 {
        let b_ok = idx >= 12;
        writeln!(bf, "{{\"idx\":{idx},\"correct\":{b_ok}}}").unwrap();
        writeln!(cf, "{{\"idx\":{idx},\"correct\":true}}").unwrap();
    }
    let gate_out = Command::new(cli_bin())
        .args([
            "gate",
            "--base",
            base_p.to_str().unwrap(),
            "--cand",
            cand_p.to_str().unwrap(),
            "--anchor-kl",
            "0.0012",
        ])
        .output()
        .unwrap();
    assert!(
        gate_out.status.success(),
        "gate failed: {}",
        String::from_utf8_lossy(&gate_out.stderr)
    );
    let gate_json: Value = serde_json::from_slice(&gate_out.stdout).unwrap();
    assert_eq!(gate_json["promote"], true);

    // 2. power subcommand
    let pow_out = Command::new(cli_bin())
        .args(["power", "--p0", "0.55", "--n", "500"])
        .output()
        .unwrap();
    assert!(pow_out.status.success());
    let pow_json: Value = serde_json::from_slice(&pow_out.stdout).unwrap();
    assert!(pow_json["required_n"]["+3pp"].as_u64().unwrap() > 100);

    // 3. splits subcommand
    let split_path = dir.path().join("split.json");
    let sp_out = Command::new(cli_bin())
        .args([
            "splits",
            "--task",
            "text2sql",
            "--n-train",
            "200",
            "--n-test",
            "50",
            "--dev-size",
            "30",
            "--anchor-size",
            "10",
            "--out",
            split_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(sp_out.status.success());
    assert!(split_path.is_file());

    // 4. audit-lean pass + fail
    let clean_lean = dir.path().join("clean.lean");
    fs::write(&clean_lean, "theorem ok : (2 : Int) + 2 = 4 := by decide\n").unwrap();
    let ok_lean = Command::new(cli_bin())
        .args(["audit-lean", "--file", clean_lean.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(ok_lean.status.success());

    let bad_lean = dir.path().join("bad.lean");
    fs::write(&bad_lean, "theorem bad : True := by sorry\n").unwrap();
    let fail_lean = Command::new(cli_bin())
        .args(["audit-lean", "--file", bad_lean.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!fail_lean.status.success());

    // 5. arch subcommand
    let arch_out = Command::new(cli_bin())
        .args(["arch", "--model", "Qwen/Qwen3-0.6B"])
        .output()
        .unwrap();
    assert!(arch_out.status.success());
    let arch_json: Value = serde_json::from_slice(&arch_out.stdout).unwrap();
    assert_eq!(arch_json["license"], "Apache-2.0");

    // 6. report subcommand
    let loop_dir = dir.path().join("run");
    fs::create_dir_all(loop_dir.join("round_01/cand_test")).unwrap();
    fs::write(
        loop_dir.join("loop_summary.json"),
        r#"{"run_id":"cli-run","model":"Qwen/Qwen3-0.6B","task":"text2sql","rounds":[{"round":1,"promoted":true}]}"#,
    )
    .unwrap();
    fs::write(
        loop_dir.join("round_01/cand_test/promotion.json"),
        gate_out.stdout,
    )
    .unwrap();
    let rep_out = Command::new(cli_bin())
        .args(["report", "--run-dir", loop_dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(rep_out.status.success());
    assert!(loop_dir.join("report.html").is_file());
}
