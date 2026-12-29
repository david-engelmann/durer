use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;

use durer::{
    CommitRequest, DaemonRequest, DaemonResponse, Keyring, PersistentLedger, SyncPayload,
    Timescale, WitnessAttestation, WitnessRole, build_adapter_attestation,
    canonical_commit_message, generate_ed25519_signing_key, read_frame, sign_hex,
    verify_inclusion_proof, verify_ring0_receipt_signature, write_frame,
};
use durer_commitd::mock_vllm::{FaultMode, spawn_mock_vllm};
use durer_commitd::peercred::PeerAuthPolicy;
use durer_commitd::server::{CommitdServer, serve_unix_socket};
use durer_commitd::vllm_tx::VllmTxCoordinator;
use ed25519_dalek::SigningKey;
use tokio::net::{UnixListener, UnixStream};

fn current_euid() -> u32 {
    unsafe { libc::geteuid() }
}

fn sign_commit_request(req: &mut CommitRequest, lean_sk: &SigningKey, mech_sk: &SigningKey) {
    let msg = canonical_commit_message(
        req.timescale,
        &req.target_model,
        req.base_weight_version,
        &req.artifact_digest_hex,
    );
    req.witnesses = vec![
        WitnessAttestation {
            witness_id: "lean_witness_1".to_string(),
            role: WitnessRole::LeanParanoid,
            signature_hex: sign_hex(lean_sk, &msg),
        },
        WitnessAttestation {
            witness_id: "mech_witness_1".to_string(),
            role: WitnessRole::MechEval,
            signature_hex: sign_hex(mech_sk, &msg),
        },
    ];
}

async fn send_rpc(stream: &mut UnixStream, req: &DaemonRequest) -> DaemonResponse {
    let bytes = serde_json::to_vec(req).unwrap();
    write_frame(stream, &bytes).await.unwrap();
    let resp_bytes = read_frame(stream).await.unwrap();
    serde_json::from_slice(&resp_bytes).unwrap()
}

// TST-005: 1,000 fault-injected sync cycles with zero corrupted serving events
#[tokio::test]
async fn thousand_fault_injected_sync_cycles_zero_corruption() {
    let tmp = tempfile::tempdir().unwrap();
    let cas_dir = tmp.path().join("cas");
    let src_dir = tmp.path().join("src");
    std::fs::create_dir_all(&cas_dir).unwrap();
    std::fs::create_dir_all(&src_dir).unwrap();

    let ring0_sk = generate_ed25519_signing_key().unwrap();
    let ring0_vk = ring0_sk.verifying_key();
    let lean_sk = generate_ed25519_signing_key().unwrap();
    let mech_sk = generate_ed25519_signing_key().unwrap();

    let mut lean_map = HashMap::new();
    lean_map.insert("lean_witness_1".to_string(), lean_sk.verifying_key());
    let mut mech_map = HashMap::new();
    mech_map.insert("mech_witness_1".to_string(), mech_sk.verifying_key());

    let keyring = Keyring::new(lean_map, mech_map, ring0_sk);
    let ledger = PersistentLedger::open(tmp.path().join("commits.ledger.ndjson")).unwrap();
    let initial_digest = "0".repeat(64);
    let bind_addr: SocketAddr = "127.0.0.1:0".parse().unwrap();
    let (vllm_addr, vllm_state, _vllm_handle) = spawn_mock_vllm(bind_addr, initial_digest.clone())
        .await
        .unwrap();
    let vllm_url = format!("http://{vllm_addr}");

    let vllm_tx = VllmTxCoordinator::new(&vllm_url, initial_digest);
    let server = Arc::new(CommitdServer::new(
        keyring,
        PeerAuthPolicy::with_uids([current_euid()]),
        cas_dir.clone(),
        ledger,
        vllm_tx,
    ));

    let sock_path = tmp.path().join("commitd.sock");
    let listener = UnixListener::bind(&sock_path).unwrap();
    tokio::spawn(async move {
        let _ = serve_unix_socket(listener, server).await;
    });

    let lora_payload = b"safetensors-tau1-tiny-lora-weights";
    let lora_path = src_dir.join("adapter_model.safetensors");
    std::fs::write(&lora_path, lora_payload).unwrap();
    let promo_path = src_dir.join("promotion.json");
    std::fs::write(
        &promo_path,
        r#"{"promote":true,"anchor_kl":0.001,"max_logit_shift":0.04,"anchor_kl_source":"measured"}"#,
    )
    .unwrap();
    let cert_path = src_dir.join("certificate.json");
    std::fs::write(&cert_path, r#"{"envelope_pass":true}"#).unwrap();
    let (att_path, lora_digest, _) = build_adapter_attestation(
        &src_dir,
        "lora-fixture",
        "lora",
        "Qwen/Qwen3-8B",
        "main",
        "text2sql",
        None,
        &promo_path,
        Some(&cert_path),
        "lean",
    )
    .unwrap();
    let lora_path = att_path;

    let mut stream = UnixStream::connect(&sock_path).await.unwrap();
    let mut expected_version = 0u64;
    let mut tau1_latencies_ms = Vec::new();
    let mut tau2_latencies_ms = Vec::new();
    let mut faulted_cycles = 0u64;
    let mut committed_leaves: Vec<(u64, Vec<u8>)> = Vec::new();

    for cycle in 0..1000u64 {
        let is_lora = cycle % 2 == 0;

        // Deterministically inject faults across every phase on ~25% of cycles.
        let injected = if cycle % 11 == 1 {
            Some(FaultMode::FailPause)
        } else if is_lora && cycle % 13 == 2 {
            Some(FaultMode::FailLoraLoad)
        } else if !is_lora && cycle % 17 == 3 {
            Some(FaultMode::FailStartUpdate)
        } else if !is_lora && cycle % 19 == 5 {
            Some(FaultMode::FailUpdateMidStream)
        } else if !is_lora && cycle % 23 == 7 {
            Some(FaultMode::CorruptChecksum)
        } else if !is_lora && cycle % 29 == 9 {
            Some(FaultMode::FailFinishUpdate)
        } else {
            None
        };

        if let Some(fault) = injected {
            vllm_state.lock().await.injected_fault = fault;
        }

        let mut req = if is_lora {
            CommitRequest {
                request_id: format!("req-{cycle}"),
                timescale: Timescale::Tau1,
                target_model: "Qwen/Qwen3-8B".to_string(),
                base_weight_version: expected_version,
                artifact_digest_hex: lora_digest.clone(),
                payload: SyncPayload::LoraAdapter {
                    adapter_id: format!("lora-{cycle}"),
                    source_path: lora_path.to_string_lossy().to_string(),
                },
                witnesses: vec![],
            }
        } else {
            let shard_digest = blake3::hash(format!("shard-{cycle}").as_bytes())
                .to_hex()
                .to_string();
            let full_digest = blake3::hash(format!("delta-{cycle}").as_bytes())
                .to_hex()
                .to_string();
            CommitRequest {
                request_id: format!("req-{cycle}"),
                timescale: Timescale::Tau2,
                target_model: "Qwen/Qwen3-8B".to_string(),
                base_weight_version: expected_version,
                artifact_digest_hex: full_digest,
                payload: SyncPayload::SparseDelta {
                    shard_digests: vec![shard_digest],
                    total_changed_bytes: 4096,
                    delta_path: src_dir.join("delta.bin").to_string_lossy().to_string(),
                },
                witnesses: vec![],
            }
        };
        sign_commit_request(&mut req, &lean_sk, &mech_sk);
        let leaf_bytes = serde_json::to_vec(&req).unwrap();

        let t0 = Instant::now();
        let resp = send_rpc(&mut stream, &DaemonRequest::Commit(req)).await;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        if injected.is_some() {
            faulted_cycles += 1;
            match resp {
                DaemonResponse::Error { code, .. } => {
                    assert_eq!(code, "SYNC_FAILED_ROLLED_BACK");
                }
                other => panic!("expected SYNC_FAILED_ROLLED_BACK on cycle {cycle}, got {other:?}"),
            }
            // Server must be unpaused cleanly with zero partial updates left behind.
            let snap = vllm_state.lock().await.snapshot();
            assert!(!snap.paused, "vLLM should resume after clean rollback");
            assert!(!snap.has_in_progress_update);
        } else {
            match resp {
                DaemonResponse::Committed(receipt) => {
                    expected_version += 1;
                    assert_eq!(receipt.committed_version, expected_version);
                    verify_ring0_receipt_signature(
                        &ring0_vk,
                        receipt.committed_version,
                        &receipt.artifact_digest_hex,
                        &receipt.merkle_root_hex,
                        receipt.leaf_index,
                        &receipt.ring0_signature_hex,
                    )
                    .unwrap();
                    let root_bytes: [u8; 32] = hex::decode(&receipt.merkle_root_hex)
                        .unwrap()
                        .try_into()
                        .unwrap();
                    let path_bytes: Vec<[u8; 32]> = receipt
                        .inclusion_proof
                        .iter()
                        .map(|h| hex::decode(h).unwrap().try_into().unwrap())
                        .collect();
                    assert!(verify_inclusion_proof(
                        &leaf_bytes,
                        receipt.leaf_index,
                        receipt.committed_version,
                        &path_bytes,
                        &root_bytes
                    ));
                    committed_leaves.push((receipt.leaf_index, leaf_bytes));
                    if is_lora {
                        tau1_latencies_ms.push(elapsed_ms);
                    } else {
                        tau2_latencies_ms.push(elapsed_ms);
                    }
                }
                other => panic!("expected Committed on clean cycle {cycle}, got {other:?}"),
            }
        }
    }

    assert!(
        faulted_cycles >= 150,
        "expected >=150 faulted cycles, got {faulted_cycles}"
    );
    let final_snap = vllm_state.lock().await.snapshot();
    assert_eq!(final_snap.corrupted_serving_events, 0);

    let head = send_rpc(&mut stream, &DaemonRequest::GetHead {}).await;
    match head {
        DaemonResponse::Head {
            weight_version,
            tree_size,
            ..
        } => {
            assert_eq!(weight_version, expected_version);
            assert_eq!(tree_size, expected_version);
        }
        other => panic!("unexpected GetHead response: {other:?}"),
    }

    let tau1_mean = tau1_latencies_ms.iter().sum::<f64>() / tau1_latencies_ms.len() as f64;
    let tau2_mean = tau2_latencies_ms.iter().sum::<f64>() / tau2_latencies_ms.len() as f64;
    assert!(
        tau1_mean < 250.0,
        "Tau1 mean latency {tau1_mean:.2}ms >= 250ms"
    );
    assert!(
        tau2_mean < 3500.0,
        "Tau2 mean latency {tau2_mean:.2}ms >= 3500ms"
    );

    // Reopen persistent ledger and confirm full RFC-6962 BLAKE3 replay succeeds.
    let reopened = PersistentLedger::open(tmp.path().join("commits.ledger.ndjson")).unwrap();
    assert_eq!(reopened.tree().len(), expected_version);
    assert!(!committed_leaves.is_empty());
}

#[tokio::test]
async fn fail_rollback_leaves_vllm_paused_fail_closed() {
    let tmp = tempfile::tempdir().unwrap();
    let ring0_sk = generate_ed25519_signing_key().unwrap();
    let lean_sk = generate_ed25519_signing_key().unwrap();
    let mech_sk = generate_ed25519_signing_key().unwrap();

    let mut lean_map = HashMap::new();
    lean_map.insert("lean_witness_1".to_string(), lean_sk.verifying_key());
    let mut mech_map = HashMap::new();
    mech_map.insert("mech_witness_1".to_string(), mech_sk.verifying_key());

    let keyring = Keyring::new(lean_map, mech_map, ring0_sk);
    let ledger = PersistentLedger::open(tmp.path().join("commits.ledger.ndjson")).unwrap();
    let bind_addr: SocketAddr = "127.0.0.1:0".parse().unwrap();
    let (vllm_addr, vllm_state, _) = spawn_mock_vllm(bind_addr, "0".repeat(64)).await.unwrap();

    let vllm_tx = VllmTxCoordinator::new(format!("http://{vllm_addr}"), "0".repeat(64));
    let server = Arc::new(CommitdServer::new(
        keyring,
        PeerAuthPolicy::with_uids([current_euid()]),
        tmp.path().join("cas"),
        ledger,
        vllm_tx,
    ));

    // Force LoRA sync to fail because source file doesn't exist, AND inject FailRollback.
    vllm_state.lock().await.injected_fault = FaultMode::FailRollback;

    let mut req = CommitRequest {
        request_id: "req-fail-rb".to_string(),
        timescale: Timescale::Tau1,
        target_model: "Qwen/Qwen3-8B".to_string(),
        base_weight_version: 0,
        artifact_digest_hex: "1".repeat(64),
        payload: SyncPayload::LoraAdapter {
            adapter_id: "missing".to_string(),
            source_path: tmp
                .path()
                .join("does-not-exist.safetensors")
                .to_string_lossy()
                .to_string(),
        },
        witnesses: vec![],
    };
    sign_commit_request(&mut req, &lean_sk, &mech_sk);

    let resp = server.handle_request(DaemonRequest::Commit(req)).await;
    match resp {
        DaemonResponse::Error { code, .. } => {
            assert_eq!(code, "SYNC_ROLLBACK_FAILED_PAUSED");
        }
        other => panic!("expected SYNC_ROLLBACK_FAILED_PAUSED, got {other:?}"),
    }

    let snap = vllm_state.lock().await.snapshot();
    assert!(snap.paused, "vLLM MUST stay paused when rollback fails");
    assert_eq!(snap.corrupted_serving_events, 0);
}
