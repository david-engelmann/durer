use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;

use durer::{
    CommitRequest, DaemonRequest, DaemonResponse, DurerError, Keyring, MAX_FRAME_BYTES,
    PersistentLedger, SyncPayload, Timescale, WitnessAttestation, WitnessRole,
    canonical_commit_message, enforce_keyfile_permissions, generate_ed25519_signing_key,
    read_frame, sign_hex, verify_hex, write_frame,
};
use durer_commitd::mock_vllm::spawn_mock_vllm;
use durer_commitd::peercred::{PeerAuthPolicy, PeerIdentity};
use durer_commitd::server::{CommitdServer, serve_unix_socket};
use durer_commitd::vllm_tx::VllmTxCoordinator;
use tokio::io::AsyncWriteExt;
use tokio::net::{UnixListener, UnixStream};

fn make_test_keyring() -> (
    Keyring,
    ed25519_dalek::SigningKey,
    ed25519_dalek::SigningKey,
) {
    let ring0_sk = generate_ed25519_signing_key().unwrap();
    let lean_sk = generate_ed25519_signing_key().unwrap();
    let mech_sk = generate_ed25519_signing_key().unwrap();

    let mut lean_map = HashMap::new();
    lean_map.insert("lean_witness_1".to_string(), lean_sk.verifying_key());
    let mut mech_map = HashMap::new();
    mech_map.insert("mech_witness_1".to_string(), mech_sk.verifying_key());

    (Keyring::new(lean_map, mech_map, ring0_sk), lean_sk, mech_sk)
}

// TST-001: Unauthorized Unix peer rejected by SO_PEERCRED / SPIFFE policy
#[test]
fn peer_auth_policy_rejects_unauthorized_uids_and_spiffe_ids() {
    let policy = PeerAuthPolicy::with_uids([10010, 10020])
        .with_spiffe_ids(["spiffe://durer.local/ns/durer-ring1/sa/verifier".to_string()]);

    assert!(
        policy
            .authorize(&PeerIdentity::UnixPeer {
                uid: 10010,
                gid: 10010,
                pid: Some(42),
            })
            .is_ok()
    );

    assert!(matches!(
        policy.authorize(&PeerIdentity::UnixPeer {
            uid: 10030, // Ring 3 must be rejected!
            gid: 10030,
            pid: Some(99),
        }),
        Err(DurerError::UnauthorizedPeer(_))
    ));

    assert!(matches!(
        policy.authorize(&PeerIdentity::MtlsSpiffe {
            spiffe_id: "spiffe://durer.local/ns/durer-ring3/sa/harness".to_string(),
            subject_fingerprint: "deadbeef".to_string(),
        }),
        Err(DurerError::UnauthorizedPeer(_))
    ));
}

// TST-003: Single, duplicate, or forged witnesses rejected & key permissions checked
#[test]
fn rejects_single_duplicate_and_forged_witnesses() {
    let (keyring, lean_sk, mech_sk) = make_test_keyring();
    let digest = "a".repeat(64);
    let msg = canonical_commit_message(Timescale::Tau1, "Qwen/Qwen3-8B", 0, &digest);

    let lean_att = WitnessAttestation {
        witness_id: "lean_witness_1".to_string(),
        role: WitnessRole::LeanParanoid,
        signature_hex: sign_hex(&lean_sk, &msg),
    };
    let mech_att = WitnessAttestation {
        witness_id: "mech_witness_1".to_string(),
        role: WitnessRole::MechEval,
        signature_hex: sign_hex(&mech_sk, &msg),
    };

    let base_req = CommitRequest {
        request_id: "r1".to_string(),
        timescale: Timescale::Tau1,
        target_model: "Qwen/Qwen3-8B".to_string(),
        base_weight_version: 0,
        artifact_digest_hex: digest.clone(),
        payload: SyncPayload::SparseDelta {
            shard_digests: vec![digest.clone()],
            total_changed_bytes: 128,
            delta_path: "/tmp/delta".to_string(),
        },
        witnesses: vec![lean_att.clone()],
    };

    // Single witness rejected.
    assert!(matches!(
        keyring.verify_dual_witnesses(&base_req),
        Err(DurerError::InsufficientWitnesses(_))
    ));

    // Duplicate witness ID rejected.
    let mut dup_req = base_req.clone();
    dup_req.witnesses = vec![lean_att.clone(), lean_att.clone()];
    assert!(matches!(
        keyring.verify_dual_witnesses(&dup_req),
        Err(DurerError::DuplicateWitness(_))
    ));

    // Forged signature rejected.
    let mut forged_req = base_req.clone();
    let wrong_sk = generate_ed25519_signing_key().unwrap();
    forged_req.witnesses = vec![
        lean_att,
        WitnessAttestation {
            witness_id: "mech_witness_1".to_string(),
            role: WitnessRole::MechEval,
            signature_hex: sign_hex(&wrong_sk, &msg),
        },
    ];
    assert!(matches!(
        keyring.verify_dual_witnesses(&forged_req),
        Err(DurerError::InvalidSignature(_))
    ));

    // Valid dual witnesses accepted.
    let mut valid_req = base_req;
    valid_req.witnesses.push(mech_att);
    assert!(keyring.verify_dual_witnesses(&valid_req).is_ok());
}

#[cfg(unix)]
#[test]
fn rejects_insecure_keyfile_permissions() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = tempfile::tempdir().unwrap();
    let key_path = tmp.path().join("ring0.sk");
    std::fs::write(&key_path, "00".repeat(32)).unwrap();

    std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o644)).unwrap();
    assert!(matches!(
        enforce_keyfile_permissions(&key_path),
        Err(DurerError::InsecureKeyPermissions { .. })
    ));

    std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600)).unwrap();
    assert!(enforce_keyfile_permissions(&key_path).is_ok());
}

#[tokio::test]
// TST-002: Oversized & unknown-field wire frames rejected over socket
async fn socket_rejects_oversized_frames_unknown_fields_and_unauthorized_uid() {
    let tmp = tempfile::tempdir().unwrap();
    let (keyring, lean_sk, mech_sk) = make_test_keyring();
    let ledger = PersistentLedger::open(tmp.path().join("commits.ledger.ndjson")).unwrap();
    let bind_addr: SocketAddr = "127.0.0.1:0".parse().unwrap();
    let (vllm_addr, _, _) = spawn_mock_vllm(bind_addr, "0".repeat(64)).await.unwrap();

    // 1. Server rejecting current UID via SO_PEERCRED:
    let denied_sock = tmp.path().join("denied.sock");
    let denied_srv = Arc::new(CommitdServer::new(
        keyring.clone(),
        PeerAuthPolicy::with_uids([99999]),
        tmp.path().join("cas"),
        ledger,
        VllmTxCoordinator::new(format!("http://{vllm_addr}"), "0".repeat(64)),
    ));
    let denied_listener = UnixListener::bind(&denied_sock).unwrap();
    tokio::spawn(async move {
        let _ = serve_unix_socket(denied_listener, denied_srv).await;
    });

    let mut denied_stream = UnixStream::connect(&denied_sock).await.unwrap();
    let err_bytes = read_frame(&mut denied_stream).await.unwrap();
    let err_resp: DaemonResponse = serde_json::from_slice(&err_bytes).unwrap();
    assert!(matches!(
        err_resp,
        DaemonResponse::Error { ref code, .. } if code == "UNAUTHORIZED_PEER"
    ));

    // 2. Authorized server rejecting oversized frame & unknown JSON fields & stale version:
    let allowed_sock = tmp.path().join("allowed.sock");
    let euid = unsafe { libc::geteuid() };
    let allowed_ledger = PersistentLedger::open(tmp.path().join("allowed.ledger.ndjson")).unwrap();
    let allowed_srv = Arc::new(CommitdServer::new(
        keyring,
        PeerAuthPolicy::with_uids([euid]),
        tmp.path().join("cas2"),
        allowed_ledger,
        VllmTxCoordinator::new(format!("http://{vllm_addr}"), "0".repeat(64)),
    ));
    let allowed_listener = UnixListener::bind(&allowed_sock).unwrap();
    tokio::spawn(async move {
        let _ = serve_unix_socket(allowed_listener, allowed_srv).await;
    });

    // Oversized frame header
    let mut s1 = UnixStream::connect(&allowed_sock).await.unwrap();
    let too_big = ((MAX_FRAME_BYTES as u32) + 1).to_be_bytes();
    s1.write_all(&too_big).await.unwrap();
    s1.flush().await.unwrap();
    let resp1: DaemonResponse =
        serde_json::from_slice(&read_frame(&mut s1).await.unwrap()).unwrap();
    assert!(matches!(resp1, DaemonResponse::Error { ref code, .. } if code == "FRAME_TOO_LARGE"));

    // Unknown JSON field on strict struct variant AND unit-like GetHead{} variant
    let mut s2 = UnixStream::connect(&allowed_sock).await.unwrap();
    write_frame(&mut s2, br#"{"op":"GetHead","unexpected":true}"#)
        .await
        .unwrap();
    let resp_gethead: DaemonResponse =
        serde_json::from_slice(&read_frame(&mut s2).await.unwrap()).unwrap();
    assert!(
        matches!(resp_gethead, DaemonResponse::Error { ref code, .. } if code == "INVALID_JSON")
    );

    write_frame(
        &mut s2,
        br#"{"op":"VerifyInclusion","leaf_index":0,"unexpected":true}"#,
    )
    .await
    .unwrap();
    let resp2: DaemonResponse =
        serde_json::from_slice(&read_frame(&mut s2).await.unwrap()).unwrap();
    assert!(matches!(resp2, DaemonResponse::Error { ref code, .. } if code == "INVALID_JSON"));

    // Stale base_weight_version
    let digest = "b".repeat(64);
    let msg = canonical_commit_message(Timescale::Tau1, "Qwen/Qwen3-8B", 7, &digest);
    let stale_req = DaemonRequest::Commit(CommitRequest {
        request_id: "stale".to_string(),
        timescale: Timescale::Tau1,
        target_model: "Qwen/Qwen3-8B".to_string(),
        base_weight_version: 7,
        artifact_digest_hex: digest.clone(),
        payload: SyncPayload::SparseDelta {
            shard_digests: vec![digest],
            total_changed_bytes: 64,
            delta_path: "/tmp/d".to_string(),
        },
        witnesses: vec![
            WitnessAttestation {
                witness_id: "lean_witness_1".to_string(),
                role: WitnessRole::LeanParanoid,
                signature_hex: sign_hex(&lean_sk, &msg),
            },
            WitnessAttestation {
                witness_id: "mech_witness_1".to_string(),
                role: WitnessRole::MechEval,
                signature_hex: sign_hex(&mech_sk, &msg),
            },
        ],
    });
    write_frame(&mut s2, &serde_json::to_vec(&stale_req).unwrap())
        .await
        .unwrap();
    let resp3: DaemonResponse =
        serde_json::from_slice(&read_frame(&mut s2).await.unwrap()).unwrap();
    assert!(matches!(resp3, DaemonResponse::Error { ref code, .. } if code == "VERSION_CONFLICT"));
}

#[test]
fn verify_hex_rejects_small_order_and_non_canonical_ed25519() {
    use ed25519_dalek::{Signature, Signer, Verifier, VerifyingKey};

    let msg = b"DURER-STRICT-CHECK";
    // Identity point E = [1, 0, ..., 0] (small order 1): R=E, S=0 satisfies [S]B = R + [k]A.
    let mut id_point = [0u8; 32];
    id_point[0] = 1;
    let vk_small = VerifyingKey::from_bytes(&id_point).unwrap();

    let mut small_sig_bytes = [0u8; 64];
    small_sig_bytes[..32].copy_from_slice(&id_point);
    let small_sig = Signature::from_bytes(&small_sig_bytes);

    // Non-strict `verify` accepts the small-order identity key + signature; `verify_hex` rejects it.
    assert!(vk_small.verify(msg, &small_sig).is_ok());
    assert!(matches!(
        verify_hex(&vk_small, msg, &hex::encode(small_sig_bytes)),
        Err(DurerError::InvalidSignature(_))
    ));

    // Non-canonical scalar S (>= group order L) is rejected by `verify_strict`.
    let sk = generate_ed25519_signing_key().unwrap();
    let vk = sk.verifying_key();
    let sig = sk.sign(msg);
    let valid_hex = sign_hex(&sk, msg);
    assert!(verify_hex(&vk, msg, &valid_hex).is_ok());

    let mut non_canon_bytes = sig.to_bytes();
    non_canon_bytes[32..].fill(0xff);
    assert!(matches!(
        verify_hex(&vk, msg, &hex::encode(non_canon_bytes)),
        Err(DurerError::InvalidSignature(_))
    ));
}
