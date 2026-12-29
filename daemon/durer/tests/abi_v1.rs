use durer::{
    ATTESTATION_SCHEMA, DEFAULT_EVALUE_ALPHA, DEFAULT_KL_BUDGET, DEFAULT_MIN_CIRCUIT_CPR,
    DEFAULT_MIN_N, DaemonRequest, EPISODIC_PAYLOAD_KINDS, LEAN_ATTESTATION_SCHEMA, MAX_FRAME_BYTES,
    MAX_SPEC_BATCH_CONCURRENCY, MAX_SPEC_DRAFT_DEPTH, MECH_ATTESTATION_SCHEMA,
    MIN_HUMAN_ANCHOR_FRACTION, PERMITTED_AXIOMS, REQUIRED_PARANOID_KERNELS,
    SLEEP_DEFLATION_TRIGGER, SPARSE_DELTA_BUNDLE_SCHEMA, compute_shard_delta_raw,
    generate_ed25519_signing_key, read_and_verify_sparse_delta_bundle, route_memory_payload,
    sign_external_lean_attestation, sign_external_mech_attestation,
    verify_external_lean_attestation, verify_external_lean_attestation_with_trusted_keys,
    verify_external_mech_attestation, verify_external_mech_attestation_with_trusted_keys,
    write_sparse_delta_bundle,
};
use tempfile::tempdir;

#[test]
fn v1_frozen_constants_and_schemas_match_spec() {
    assert_eq!(ATTESTATION_SCHEMA, "durer-adapter-attestation-v1");
    assert_eq!(SPARSE_DELTA_BUNDLE_SCHEMA, "durer-sparse-delta-bundle-v1");
    assert_eq!(MECH_ATTESTATION_SCHEMA, "durer-mech-eval-v1");
    assert_eq!(LEAN_ATTESTATION_SCHEMA, "durer-lean-paranoid-v1");

    assert_eq!(MAX_FRAME_BYTES, 1_048_576);
    assert!((DEFAULT_KL_BUDGET - 0.003362).abs() < 1e-12);
    assert_eq!(DEFAULT_MIN_N, 30);
    assert!((DEFAULT_EVALUE_ALPHA - 0.01).abs() < 1e-12);
    assert!((MIN_HUMAN_ANCHOR_FRACTION - 0.25).abs() < 1e-12);
    assert_eq!(MAX_SPEC_BATCH_CONCURRENCY, 32);
    assert_eq!(MAX_SPEC_DRAFT_DEPTH, 3);
    assert!((DEFAULT_MIN_CIRCUIT_CPR - 0.98).abs() < 1e-12);
    assert!((SLEEP_DEFLATION_TRIGGER - 0.60).abs() < 1e-12);
    assert_eq!(
        PERMITTED_AXIOMS,
        ["Classical.choice", "Quot.sound", "propext"]
    );
    for kind in EPISODIC_PAYLOAD_KINDS {
        let dec = route_memory_payload(kind).unwrap();
        assert_eq!(dec.route, "cas_retrieval");
        assert!(!dec.allow_parametric_bake);
    }
}

#[test]
fn v1_daemon_request_rejects_unknown_fields() {
    let valid = r#"{"op":"GetHead"}"#;
    assert!(serde_json::from_str::<DaemonRequest>(valid).is_ok());

    let invalid = r#"{"op":"GetHead","unexpected_field":123}"#;
    assert!(serde_json::from_str::<DaemonRequest>(invalid).is_err());
}

#[test]
fn v1_interoperable_schemas_and_bundles_roundtrip() {
    let dir = tempdir().unwrap();
    let sk = generate_ed25519_signing_key().unwrap();
    let art_digest = "a".repeat(64);
    let sol_digest = "b".repeat(64);

    let mech_att = sign_external_mech_attestation(
        &sk,
        "schlieren-v1",
        "Qwen/Qwen3-8B",
        &art_digest,
        0.01,
        0.99,
        0.35,
        0,
        true,
    )
    .unwrap();
    let pk_hex = hex::encode(sk.verifying_key().to_bytes());
    let mech_json = serde_json::to_string(&mech_att).unwrap();
    assert!(verify_external_mech_attestation(&mech_json).is_err());
    assert_eq!(
        verify_external_mech_attestation_with_trusted_keys(
            &mech_json,
            std::slice::from_ref(&pk_hex),
        )
        .unwrap()
        .artifact_digest_hex,
        art_digest
    );

    let all_five: Vec<String> = REQUIRED_PARANOID_KERNELS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let lean_att = sign_external_lean_attestation(
        &sk,
        "paraproof-v1",
        "leanprover/lean4:v4.36.0",
        &art_digest,
        &sol_digest,
        &all_five,
        &["propext".into(), "Classical.choice".into()],
        true,
        true,
    )
    .unwrap();
    let lean_json = serde_json::to_string(&lean_att).unwrap();
    assert!(verify_external_lean_attestation(&lean_json).is_err());
    assert_eq!(
        verify_external_lean_attestation_with_trusted_keys(&lean_json, &[pk_hex])
            .unwrap()
            .solution_blake3_hex,
        sol_digest
    );

    let bundle_path = dir.path().join("delta.bundle.json");
    let base_bytes = vec![0u8; 16];
    let mut updated_bytes = base_bytes.clone();
    updated_bytes[8..12].copy_from_slice(&3.25_f32.to_le_bytes());
    let shard = compute_shard_delta_raw("shard_0", &[4], "float32", 4, &base_bytes, &updated_bytes)
        .unwrap();
    let written = write_sparse_delta_bundle(&[shard], 1024, &bundle_path).unwrap();
    let loaded = read_and_verify_sparse_delta_bundle(&bundle_path).unwrap();
    assert_eq!(written.bundle_digest_hex, loaded.bundle_digest_hex);
}
