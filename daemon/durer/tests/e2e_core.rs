use std::fs;

use durer::{
    CommitEnvelopeCert, MatrixF32, PersistentLedger, audit_solution_source,
    build_adapter_attestation, build_split_manifest, compute_shard_delta_raw,
    default_candidate_patches, evaluate_certificate_envelope, exact_mcnemar_pvalue,
    generate_html_report, generate_solution_lean, handle_mcp_jsonrpc_value, is_gsm8k_correct,
    paired_z_score, promotion_decision_from_pairs, ratify_harness_promotion,
    verify_commit_envelope_numerics, verify_merkle_inclusion_hex,
};
use serde_json::json;
use tempfile::tempdir;

#[test]
fn rust_end_to_end_control_plane_pipeline() {
    let dir = tempdir().unwrap();

    // 1. Leakage-free split manifest
    let manifest = build_split_manifest("gsm8k", 120, 40, 0, 30, 8, 0).unwrap();
    assert_eq!(manifest.task, "gsm8k");
    assert_eq!(manifest.splits_ids["train"].len(), 82);
    assert_eq!(manifest.splits_ids["test"].len(), 40);

    // 2. GSM8K scoring + paired 2-sigma + exact McNemar promotion gate
    assert!(is_gsm8k_correct("</think>\n#### $18.50", "w\n#### 18.5").unwrap());
    let base_ok = vec![false; 20]
        .into_iter()
        .chain(vec![true; 20])
        .collect::<Vec<_>>();
    let cand_ok = vec![false; 4]
        .into_iter()
        .chain(vec![true; 36])
        .collect::<Vec<_>>();
    let dec = promotion_decision_from_pairs(
        &base_ok,
        &cand_ok,
        Some(0.0012),
        Some(0.04),
        "anchor",
        2.0,
        0.003362,
        30,
    )
    .unwrap();
    assert!(dec.promote);
    assert!(dec.z >= 2.0);
    assert!(exact_mcnemar_pvalue(0, 16) < 0.01);
    assert!(paired_z_score(&[1.0, 0.0, 1.0, 1.0]).unwrap() > 1.0);

    // 3. Adapter dir + promotion artifact + certificate + Solution.lean + static gate
    let ad_dir = dir.path().join("adapter");
    fs::create_dir_all(&ad_dir).unwrap();
    fs::write(ad_dir.join("tinylora.json"), r#"{"u":13,"v":[0.001]}"#).unwrap();

    let promo_path = dir.path().join("promotion.json");
    fs::write(&promo_path, serde_json::to_string_pretty(&dec).unwrap()).unwrap();

    let cert_metrics = evaluate_certificate_envelope(
        &ad_dir,
        0.004,
        &durer::collect_certificate_file_hashes(&ad_dir).unwrap(),
        Some(0.0012),
        Some(0.04),
        Some(0.003362),
        0.05,
        0.0,
        1e-5,
    );
    let cert_path = dir.path().join("certificate.json");
    fs::write(
        &cert_path,
        serde_json::to_string_pretty(&cert_metrics).unwrap(),
    )
    .unwrap();

    let sol_path = dir.path().join("Solution.lean");
    let sol_src = generate_solution_lean(&cert_metrics, Some(&sol_path)).unwrap();
    let audit = audit_solution_source(&sol_src, 5_000_000, false);
    assert!(audit.passed, "violations: {:?}", audit.violations);

    // 4. CommitEnvelope FP32 numeric verification + negative canary
    let cert = CommitEnvelopeCert::default();
    let w = MatrixF32::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    let delta = MatrixF32::new(2, 2, vec![0.0, 0.001, 0.0, 0.001]).unwrap();
    let k = MatrixF32::new(2, 2, vec![1.0, 0.0, 0.0, 0.0]).unwrap();
    let canary = MatrixF32::new(2, 2, vec![1.0, 0.0, 1.0, 0.0]).unwrap();
    let env_res =
        verify_commit_envelope_numerics(&cert, &w, &delta, &k, &canary, 0.04, None, None).unwrap();
    assert!(env_res.passed, "env violations: {:?}", env_res.violations);

    // 5. Adapter attestation + persistent Merkle ledger
    let (_, digest, _) = build_adapter_attestation(
        &ad_dir,
        "tiny-r1",
        "tinylora",
        "Qwen/Qwen3-0.6B",
        "main",
        "gsm8k",
        None,
        &promo_path,
        Some(&cert_path),
        "lean",
    )
    .unwrap();
    let mut ledger = PersistentLedger::open(dir.path().join("commits.ledger.ndjson")).unwrap();
    let (idx, root, proof) = ledger.append_and_sync(digest.as_bytes().to_vec()).unwrap();
    let proof_hex: Vec<String> = proof.iter().map(hex::encode).collect();
    assert!(verify_merkle_inclusion_hex(
        digest.as_bytes(),
        idx,
        ledger.tree().len(),
        &proof_hex,
        &hex::encode(root)
    ));

    // 6. Sparse delta, Self-HPO, HTML report, and Edge MCP check
    let delta =
        compute_shard_delta_raw("w0", &[2, 2], "float32", 4, &[0u8; 16], &[1u8; 16]).unwrap();
    assert_eq!(delta.changed_elements, 4);

    let patches = default_candidate_patches(0.7, 256, &["syntax".to_string()]);
    assert!(!patches.is_empty());
    let (ok_hpo, z_hpo) = ratify_harness_promotion(&[0.2, 0.25, 0.18], 2.0, 2);
    assert!(ok_hpo && z_hpo >= 2.0);

    let run_dir = dir.path().join("run");
    fs::create_dir_all(run_dir.join("round_01/cand_test")).unwrap();
    fs::write(
        run_dir.join("loop_summary.json"),
        r#"{"run_id":"e2e","model":"Qwen/Qwen3-0.6B","task":"gsm8k","rounds":[{"round":1,"promoted":true}]}"#,
    )
    .unwrap();
    fs::copy(
        &promo_path,
        run_dir.join("round_01/cand_test/promotion.json"),
    )
    .unwrap();
    assert!(generate_html_report(&run_dir, None).unwrap().is_file());

    let mcp_resp = handle_mcp_jsonrpc_value(
        &json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"durer.head"}}),
        "0.4.0",
        1,
        false,
        &["gsm8k".to_string()],
    );
    assert_eq!(mcp_resp["result"]["content"][0]["text"], "weight_version=1");
}
