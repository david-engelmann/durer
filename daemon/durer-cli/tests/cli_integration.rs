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

    // 2. power & evalue subcommands
    let pow_out = Command::new(cli_bin())
        .args(["power", "--p0", "0.55", "--n", "500"])
        .output()
        .unwrap();
    assert!(pow_out.status.success());
    let pow_json: Value = serde_json::from_slice(&pow_out.stdout).unwrap();
    assert!(pow_json["required_n"]["+3pp"].as_u64().unwrap() > 100);

    let eval_out = Command::new(cli_bin())
        .args(["evalue", "--wins", "39", "--losses", "6", "--alpha", "0.01"])
        .output()
        .unwrap();
    assert!(eval_out.status.success());
    let eval_json: Value = serde_json::from_slice(&eval_out.stdout).unwrap();
    assert_eq!(eval_json["reject_null"], true);
    assert!(eval_json["e_value"].as_f64().unwrap() > 100.0);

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

    // 7. select-checkpoint subcommand
    let ckpt_dir = dir.path().join("train_ckpt");
    fs::create_dir_all(ckpt_dir.join("step_0010")).unwrap();
    fs::write(
        ckpt_dir.join("metrics.jsonl"),
        "{\"step\":10,\"anchor_kl\":0.001}\n",
    )
    .unwrap();
    fs::write(
        ckpt_dir.join("summary.json"),
        "{\"last_anchor_kl\":0.001}\n",
    )
    .unwrap();
    let sel_out = Command::new(cli_bin())
        .args(["select-checkpoint", "--run-dir", ckpt_dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(sel_out.status.success());
    let sel_json: Value = serde_json::from_slice(&sel_out.stdout).unwrap();
    assert_eq!(sel_json["selected"]["step"], 10);

    // 8. generate-solution-lean + audit-lean roundtrip
    let metrics_path = dir.path().join("cert_metrics.json");
    fs::write(
        &metrics_path,
        r#"{
            "measured_spectral_bound": 0.005,
            "eta_spectral_max": 0.05,
            "measured_anchor_kl": 0.0012,
            "kl_budget": 0.003362,
            "null_space_residual": 0.0,
            "eps_null_max": 1e-5,
            "max_logit_shift": 0.04
        }"#,
    )
    .unwrap();
    let sol_path = dir.path().join("Solution.lean");
    let sol_out = Command::new(cli_bin())
        .args([
            "generate-solution-lean",
            "--metrics",
            metrics_path.to_str().unwrap(),
            "--out",
            sol_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(sol_out.status.success());
    let sol_audit = Command::new(cli_bin())
        .args(["audit-lean", "--file", sol_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(sol_audit.status.success());

    // 9. score-gsm8k + export-skill
    let gsm_out = Command::new(cli_bin())
        .args([
            "score-gsm8k",
            "--completion",
            "<think>work</think>\n#### $1,234.00",
            "--reference",
            "reasoning\n#### 1234",
        ])
        .output()
        .unwrap();
    assert!(gsm_out.status.success());
    let body_file = dir.path().join("body.md");
    fs::write(&body_file, "Verify Lean certificates.").unwrap();
    let skill_out = Command::new(cli_bin())
        .args([
            "export-skill",
            "--name",
            "durer-gate",
            "--description",
            "Verify gate",
            "--body-file",
            body_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(skill_out.status.success());
    assert!(String::from_utf8_lossy(&skill_out.stdout).contains("disable-model-invocation: true"));

    // 10. sparse-diff subcommand
    let base_raw = dir.path().join("base.bin");
    let upd_raw = dir.path().join("upd.bin");
    let bundle_p = dir.path().join("sparse_bundle.json");
    let mut b_buf = vec![0u8; 32];
    b_buf[0..4].copy_from_slice(&1.0f32.to_le_bytes());
    let mut u_buf = b_buf.clone();
    u_buf[12..16].copy_from_slice(&4.5f32.to_le_bytes());
    fs::write(&base_raw, &b_buf).unwrap();
    fs::write(&upd_raw, &u_buf).unwrap();
    let sd_out = Command::new(cli_bin())
        .args([
            "sparse-diff",
            "--base",
            base_raw.to_str().unwrap(),
            "--updated",
            upd_raw.to_str().unwrap(),
            "--shard-id",
            "layer.0",
            "--out",
            bundle_p.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(sd_out.status.success());
    let sd_json: Value = serde_json::from_slice(&sd_out.stdout).unwrap();
    assert_eq!(sd_json["total_changed_bytes"], 4);
    assert!(bundle_p.is_file());

    // 11. route-memory + verify-paranoid subcommands
    let rm_out = Command::new(cli_bin())
        .args(["route-memory", "--kind", "exact_fact"])
        .output()
        .unwrap();
    assert!(rm_out.status.success());
    let rm_json: Value = serde_json::from_slice(&rm_out.stdout).unwrap();
    assert_eq!(rm_json["route"], "cas_retrieval");
    assert_eq!(rm_json["allow_parametric_bake"], false);

    let lean_sk = durer::generate_ed25519_signing_key().unwrap();
    let lean_pk_hex = hex::encode(lean_sk.verifying_key().to_bytes());
    let all_five: Vec<String> = durer::REQUIRED_PARANOID_KERNELS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let lean_att = durer::sign_external_lean_attestation(
        &lean_sk,
        "paraproof-cli-test",
        "leanprover/lean4:v4.36.0",
        &"a".repeat(64),
        &"b".repeat(64),
        &all_five,
        &["propext".to_string()],
        true,
        true,
    )
    .unwrap();
    let lean_att_path = dir.path().join("lean_paranoid.json");
    fs::write(
        &lean_att_path,
        serde_json::to_string_pretty(&lean_att).unwrap(),
    )
    .unwrap();
    // Fails closed without --trusted-pubkey (#25).
    let vp_fail = Command::new(cli_bin())
        .args([
            "verify-paranoid",
            "--attestation",
            lean_att_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!vp_fail.status.success());

    let vp_out = Command::new(cli_bin())
        .args([
            "verify-paranoid",
            "--attestation",
            lean_att_path.to_str().unwrap(),
            "--trusted-pubkey",
            &lean_pk_hex,
        ])
        .output()
        .unwrap();
    assert!(
        vp_out.status.success(),
        "verify-paranoid failed: {}",
        String::from_utf8_lossy(&vp_out.stderr)
    );
    let vp_json: Value = serde_json::from_slice(&vp_out.stdout).unwrap();
    assert_eq!(vp_json["overall_pass"], true);

    // 12. spec-governor + sleep-check subcommands
    let sg_out = Command::new(cli_bin())
        .args([
            "spec-governor",
            "--model",
            "Qwen/Qwen3-8B",
            "--batch-size",
            "48",
            "--acceptance-rate",
            "0.75",
        ])
        .output()
        .unwrap();
    assert!(sg_out.status.success());
    let sg_json: Value = serde_json::from_slice(&sg_out.stdout).unwrap();
    assert_eq!(sg_json["enabled"], false);
    assert_eq!(sg_json["draft_depth"], 0);

    let sc_out = Command::new(cli_bin())
        .args([
            "sleep-check",
            "--protected-rank",
            "7400",
            "--total-ffn-dim",
            "12288",
            "--steps-since-sleep",
            "50",
        ])
        .output()
        .unwrap();
    assert!(sc_out.status.success());
    let sc_json: Value = serde_json::from_slice(&sc_out.stdout).unwrap();
    assert_eq!(sc_json["should_trigger_sleep"], true);
}
