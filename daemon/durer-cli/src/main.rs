#![forbid(unsafe_code)]

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand};
use durer::{
    ATTESTATION_FILENAME, AdapterAttestation, AdapterReceiptRecord, CommitRequest,
    DEFAULT_EVALUE_ALPHA, DEFAULT_KL_BUDGET, DEFAULT_MIN_ACCEPTANCE_RATE,
    DEFAULT_SLEEP_CYCLE_STEPS, DIR_RECEIPT_FILENAME, DaemonRequest, DaemonResponse, DurerError,
    MAX_LEAN_TOKENS, PromotionDecision, SLEEP_DEFLATION_TRIGGER, SyncPayload, Timescale,
    WitnessRole, all_model_specs, audit_comparator_config, audit_solution_source, blake3_hex,
    build_adapter_attestation, build_selection_report, build_split_manifest,
    combine_multiseed_decisions, compute_shard_delta_raw, enforce_keyfile_permissions,
    evaluate_sleep_trigger, evaluate_speculative_governor, export_portable_skill_md,
    generate_html_report, generate_solution_lean, get_model_spec, is_gsm8k_correct, paired_e_value,
    power_report, promotion_decision_from_jsonl, read_frame, route_memory_payload,
    sign_adapter_witness, verify_adapter_directory_receipt,
    verify_external_lean_attestation_with_trusted_keys, verify_merkle_inclusion_hex, write_frame,
    write_sparse_delta_bundle, write_split_manifest,
};
use durer_edge::{EdgeConfig, EdgeState, query_commitd_head, run_mcp_stdio, serve_http};
use ed25519_dalek::SigningKey;
use tokio::net::UnixStream;

#[derive(Debug, Parser)]
#[command(
    name = "durer-cli",
    version,
    about = "Native Rust control-plane CLI for Durer RSI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Ask pinned Jev typed questions from a JSONL file (`{"id", "state", "questions"}` per line).
    ///
    /// Reads the key from TYPESAFE_API_KEY. Without it, only cached answers are returned.
    #[cfg(feature = "jev")]
    JevAsk {
        #[arg(long)]
        requests: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        cache_dir: PathBuf,
        /// The most API calls this command may make, retries included.
        #[arg(long)]
        max_live_calls: u64,
        #[arg(long, default_value_t = 16)]
        concurrency: usize,
        #[arg(long, default_value_t = 20.0)]
        max_rps: f64,
    },
    /// Evaluate paired 2-sigma + min-n + McNemar + KL promotion gate on two eval.jsonl files.
    Gate {
        #[arg(long)]
        base: PathBuf,
        #[arg(long)]
        cand: PathBuf,
        #[arg(long)]
        anchor_kl: Option<f64>,
        #[arg(long)]
        max_logit_shift: Option<f64>,
        #[arg(long, default_value = "caller")]
        anchor_kl_source: String,
        #[arg(long, default_value_t = 2.0)]
        z_threshold: f64,
        #[arg(long, default_value_t = 0.003362)]
        kl_budget: f64,
        #[arg(long, default_value_t = 30)]
        min_n: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Compute Connor (1987) paired McNemar power and MDE table.
    Power {
        #[arg(long, default_value_t = 0.60)]
        p0: f64,
        #[arg(long, default_value_t = 500)]
        n: usize,
        #[arg(long)]
        discordant_rate: Option<f64>,
        #[arg(long, default_value_t = 0.015)]
        regression_rate: f64,
        #[arg(long, default_value_t = 2.0)]
        z_alpha: f64,
        #[arg(long, default_value_t = 0.80)]
        power: f64,
    },
    /// Compute anytime-valid mixture-betting martingale e-value over paired wins/losses.
    Evalue {
        #[arg(long)]
        wins: u64,
        #[arg(long)]
        losses: u64,
        #[arg(long, default_value_t = DEFAULT_EVALUE_ALPHA)]
        alpha: f64,
    },
    /// Aggregate per-seed promotion.json files via Stouffer z and pooled exact McNemar test.
    Multiseed {
        #[arg(long, required = true, num_args = 1..)]
        inputs: Vec<PathBuf>,
        #[arg(long, default_value_t = 3)]
        min_seeds: usize,
        #[arg(long, default_value_t = 2.0)]
        z_threshold: f64,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Build a deterministic zero-leakage train/dev/anchor/test split manifest.
    Splits {
        #[arg(long)]
        task: String,
        #[arg(long)]
        n_train: usize,
        #[arg(long)]
        n_test: usize,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, default_value_t = 500)]
        dev_size: usize,
        #[arg(long, default_value_t = 32)]
        anchor_size: usize,
        #[arg(long, default_value_t = 0)]
        exclude_tail: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Create canonical BLAKE3 attestation.json for a promoted adapter directory.
    AttestAdapter {
        #[arg(long)]
        adapter_dir: PathBuf,
        #[arg(long)]
        adapter_id: String,
        #[arg(long, default_value = "lora")]
        adapter_type: String,
        #[arg(long)]
        base_model: String,
        #[arg(long, default_value = "main")]
        base_revision: String,
        #[arg(long)]
        task: String,
        #[arg(long)]
        promotion: PathBuf,
        #[arg(long)]
        certificate: Option<PathBuf>,
        #[arg(long, default_value = "none")]
        certificate_mode: String,
        #[arg(long)]
        eval_manifest_sha256: Option<String>,
    },
    /// Fail-closed verification of Ring-0 Ed25519 receipt and all attested adapter file digests.
    VerifyReceipt {
        #[arg(long)]
        adapter_dir: PathBuf,
        #[arg(long)]
        ring0_pubkey_hex: String,
        #[arg(long)]
        promotion: Option<PathBuf>,
        #[arg(long)]
        certificate: Option<PathBuf>,
    },
    /// Out-of-process static AST & token security audit of a Lean 4 file.
    AuditLean {
        #[arg(long)]
        file: PathBuf,
        #[arg(long, default_value_t = MAX_LEAN_TOKENS)]
        max_tokens: usize,
        #[arg(long)]
        allow_axioms: bool,
    },
    /// Verify comparator.json pins the 3 permitted axioms and paranoid kernel checks.
    AuditComparator {
        #[arg(long)]
        file: PathBuf,
    },
    /// Generate a standalone HTML5/SVG evaluation & KL-envelope report.
    Report {
        #[arg(long)]
        run_dir: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Inspect Apache-2.0 foundation model architecture specs.
    Arch {
        #[arg(long)]
        model: Option<String>,
    },
    /// Dual-witness an attested adapter directory and submit a Ring-0 commit to durer-commitd.
    Commit {
        #[arg(long)]
        socket: PathBuf,
        #[arg(long)]
        adapter_dir: PathBuf,
        #[arg(long)]
        adapter_id: String,
        #[arg(long)]
        target_model: String,
        #[arg(long)]
        lean_key: PathBuf,
        #[arg(long)]
        mech_key: PathBuf,
        #[arg(long, default_value = "Tau1")]
        timescale: String,
        #[arg(long)]
        ring0_pubkey_hex: Option<String>,
        #[arg(long)]
        certificate: Option<PathBuf>,
        #[arg(long)]
        solution: Option<PathBuf>,
        #[arg(long)]
        lean_project_dir: Option<PathBuf>,
    },
    /// Launch native Rust Edge HTTP/MCP gateway or stdio MCP server.
    Serve {
        #[arg(long)]
        stdio: bool,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8420)]
        port: u16,
        #[arg(long)]
        allow_non_loopback: bool,
        #[arg(long)]
        upstream_url: Option<String>,
        #[arg(long)]
        upstream_api_key: Option<String>,
        #[arg(long)]
        commitd_socket: Option<PathBuf>,
        #[arg(long)]
        pinned_model: Option<String>,
    },
    /// Select latest KL-budgeted checkpoint from metrics.jsonl and write selection.json.
    SelectCheckpoint {
        #[arg(long)]
        run_dir: PathBuf,
        #[arg(long, default_value_t = DEFAULT_KL_BUDGET)]
        kl_budget: f64,
        #[arg(long)]
        no_write: bool,
    },
    /// Generate a static-gate-compliant Solution.lean certificate from certificate_metrics.json.
    GenerateSolutionLean {
        #[arg(long)]
        metrics: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Export a one-way portable SKILL.md shim with disable-model-invocation guard.
    ExportSkill {
        #[arg(long)]
        name: String,
        #[arg(long)]
        description: String,
        #[arg(long)]
        body_file: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Deterministic pure-Rust GSM8K completion scoring against a reference answer.
    ScoreGsm8k {
        #[arg(long)]
        completion: String,
        #[arg(long)]
        reference: String,
    },
    /// Verify an RFC-6962 BLAKE3 Merkle inclusion proof offline.
    VerifyMerkle {
        #[arg(long)]
        leaf_file: PathBuf,
        #[arg(long)]
        leaf_index: u64,
        #[arg(long)]
        tree_size: u64,
        #[arg(long)]
        expected_root_hex: String,
        #[arg(long, value_delimiter = ',')]
        audit_path_hex: Vec<String>,
    },
    /// Verify an external `durer-lean-paranoid-v1` attestation fail-closed (`paraproof` interop).
    VerifyParanoid {
        #[arg(long)]
        attestation: PathBuf,
        #[arg(long = "trusted-pubkey")]
        trusted_pubkeys: Vec<String>,
    },
    /// Enforce ADR-0005 parametric-vs-CAS-retrieval routing for a memory payload kind.
    RouteMemory {
        #[arg(long)]
        kind: String,
    },
    /// Evaluate `τ₅` speculative decoding concurrency shutoff & co-evolution governor.
    SpecGovernor {
        #[arg(long)]
        model: String,
        #[arg(long, default_value_t = 16)]
        batch_size: usize,
        #[arg(long, default_value_t = 0.75)]
        acceptance_rate: f64,
        #[arg(long, default_value_t = DEFAULT_MIN_ACCEPTANCE_RATE)]
        min_acceptance_rate: f64,
    },
    /// Evaluate `τ₄` sleep consolidation trigger thresholds (null-space deflation, WISE shards, cycle cap).
    SleepCheck {
        #[arg(long)]
        protected_rank: usize,
        #[arg(long)]
        total_ffn_dim: usize,
        #[arg(long, default_value_t = 0)]
        wise_shards_used: usize,
        #[arg(long, default_value_t = 6)]
        max_wise_shards: usize,
        #[arg(long, default_value_t = 0)]
        steps_since_sleep: usize,
        #[arg(long, default_value_t = DEFAULT_SLEEP_CYCLE_STEPS)]
        max_cycle_steps: usize,
        #[arg(long, default_value_t = SLEEP_DEFLATION_TRIGGER)]
        deflation_threshold: f64,
    },
    /// Compute and package a bit-exact SparseDeltaBundle over two raw tensor shard files.
    SparseDiff {
        #[arg(long)]
        base: PathBuf,
        #[arg(long)]
        updated: PathBuf,
        #[arg(long, default_value = "shard_0")]
        shard_id: String,
        #[arg(long, default_value = "float32")]
        dtype: String,
        #[arg(long, default_value_t = 4)]
        itemsize: usize,
        #[arg(long, default_value_t = 67_108_864)]
        max_bucket_bytes: usize,
        #[arg(long)]
        out: PathBuf,
    },
}

fn load_ed25519_signing_key(path: &Path) -> Result<SigningKey, DurerError> {
    if !path.is_file() {
        return Err(DurerError::NotFound(format!(
            "Ed25519 keyfile not found: {}",
            path.display()
        )));
    }
    enforce_keyfile_permissions(path)?;
    let raw = fs::read(path)?;
    if raw.len() == 32 {
        let arr: [u8; 32] = raw.try_into().expect("checked 32 bytes");
        return Ok(SigningKey::from_bytes(&arr));
    }
    let text = String::from_utf8(raw)
        .map_err(|e| DurerError::InvalidSignature(format!("invalid UTF-8 keyfile: {e}")))?;
    let bytes = hex::decode(text.trim())
        .map_err(|e| DurerError::InvalidSignature(format!("invalid Ed25519 key hex: {e}")))?;
    let arr: [u8; 32] = bytes
        .try_into()
        .map_err(|_| DurerError::InvalidSignature("expected 32-byte Ed25519 seed".to_string()))?;
    Ok(SigningKey::from_bytes(&arr))
}

fn parse_timescale(raw: &str) -> Result<Timescale, DurerError> {
    match raw {
        "Tau0" | "tau0" => Ok(Timescale::Tau0),
        "Tau1" | "tau1" => Ok(Timescale::Tau1),
        "Tau2" | "tau2" => Ok(Timescale::Tau2),
        "Tau3" | "tau3" => Ok(Timescale::Tau3),
        "Tau4" | "tau4" => Ok(Timescale::Tau4),
        "Tau5" | "tau5" => Ok(Timescale::Tau5),
        other => Err(DurerError::InvalidInput(format!(
            "unknown timescale '{other}' (expected Tau0..Tau5)"
        ))),
    }
}

async fn run_command(cmd: Commands) -> Result<(), DurerError> {
    match cmd {
        Commands::Gate {
            base,
            cand,
            anchor_kl,
            max_logit_shift,
            anchor_kl_source,
            z_threshold,
            kl_budget,
            min_n,
            out,
        } => {
            let dec = promotion_decision_from_jsonl(
                &base,
                &cand,
                anchor_kl,
                max_logit_shift,
                &anchor_kl_source,
                z_threshold,
                kl_budget,
                min_n,
            )?;
            let text = serde_json::to_string_pretty(&dec)? + "\n";
            if let Some(out_path) = out {
                if let Some(parent) = out_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&out_path, text.as_bytes())?;
            }
            print!("{text}");
        }
        Commands::Power {
            p0,
            n,
            discordant_rate,
            regression_rate,
            z_alpha,
            power,
        } => {
            let rep = power_report(p0, n, discordant_rate, regression_rate, z_alpha, power)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
        }
        Commands::Evalue {
            wins,
            losses,
            alpha,
        } => {
            let rep = paired_e_value(wins, losses, alpha)?;
            println!("{}", serde_json::to_string_pretty(&rep)?);
        }
        Commands::Multiseed {
            inputs,
            min_seeds,
            z_threshold,
            out,
        } => {
            let mut decisions = Vec::with_capacity(inputs.len());
            for path in inputs {
                let bytes = fs::read(&path)?;
                let dec: PromotionDecision = serde_json::from_slice(&bytes)?;
                decisions.push(dec);
            }
            let summary = combine_multiseed_decisions(&decisions, min_seeds, z_threshold)?;
            let text = serde_json::to_string_pretty(&summary)? + "\n";
            if let Some(out_path) = out {
                if let Some(parent) = out_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&out_path, text.as_bytes())?;
            }
            print!("{text}");
        }
        Commands::Splits {
            task,
            n_train,
            n_test,
            seed,
            dev_size,
            anchor_size,
            exclude_tail,
            out,
        } => {
            let manifest = build_split_manifest(
                &task,
                n_train,
                n_test,
                seed,
                dev_size,
                anchor_size,
                exclude_tail,
            )?;
            if let Some(out_path) = &out {
                write_split_manifest(&manifest, out_path)?;
            }
            println!("{}", serde_json::to_string_pretty(&manifest)?);
        }
        Commands::AttestAdapter {
            adapter_dir,
            adapter_id,
            adapter_type,
            base_model,
            base_revision,
            task,
            promotion,
            certificate,
            certificate_mode,
            eval_manifest_sha256,
        } => {
            let (att_path, digest, att) = build_adapter_attestation(
                &adapter_dir,
                &adapter_id,
                &adapter_type,
                &base_model,
                &base_revision,
                &task,
                eval_manifest_sha256.as_deref(),
                &promotion,
                certificate.as_deref(),
                &certificate_mode,
            )?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "attestation_path": att_path,
                    "artifact_digest_hex": digest,
                    "schema": att.schema,
                    "adapter_id": att.adapter_id,
                }))?
            );
        }
        Commands::VerifyReceipt {
            adapter_dir,
            ring0_pubkey_hex,
            promotion,
            certificate,
        } => {
            let verified = verify_adapter_directory_receipt(
                &ring0_pubkey_hex,
                &adapter_dir,
                promotion.as_deref(),
                certificate.as_deref(),
            )?;
            println!("{}", serde_json::to_string_pretty(&verified)?);
        }
        Commands::AuditLean {
            file,
            max_tokens,
            allow_axioms,
        } => {
            if !file.is_file() {
                return Err(DurerError::NotFound(format!(
                    "Lean file not found: {}",
                    file.display()
                )));
            }
            let src = fs::read_to_string(&file)?;
            let res = audit_solution_source(&src, max_tokens, allow_axioms);
            println!("{}", serde_json::to_string_pretty(&res)?);
            if !res.passed {
                return Err(DurerError::StaticGate(res.violations.join(", ")));
            }
        }
        Commands::AuditComparator { file } => {
            let res = audit_comparator_config(&file)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            if !res.passed {
                return Err(DurerError::StaticGate(res.violations.join(", ")));
            }
        }
        Commands::Report { run_dir, out } => {
            let rendered = generate_html_report(&run_dir, out.as_deref())?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "report_path": rendered,
                }))?
            );
        }
        Commands::Arch { model } => {
            if let Some(m) = model {
                let spec = get_model_spec(&m)?;
                println!("{}", serde_json::to_string_pretty(spec)?);
            } else {
                println!("{}", serde_json::to_string_pretty(all_model_specs())?);
            }
        }
        Commands::Commit {
            socket,
            adapter_dir,
            adapter_id,
            target_model,
            lean_key,
            mech_key,
            timescale,
            ring0_pubkey_hex,
            certificate,
            solution,
            lean_project_dir,
        } => {
            let att_path = adapter_dir.join(ATTESTATION_FILENAME);
            if !att_path.is_file() {
                return Err(DurerError::NotFound(format!(
                    "missing attestation file: {}",
                    att_path.display()
                )));
            }
            let att_bytes = fs::read(&att_path)?;
            let digest = blake3_hex(&att_bytes);
            let att: AdapterAttestation = serde_json::from_slice(&att_bytes).map_err(|e| {
                DurerError::InvalidInput(format!("invalid attestation JSON: {e}"))
            })?;
            // Issue #27: refuse to sign as LeanParanoid without a verified passing Lean certificate
            // and kernel-compiled Solution.lean.
            if att.certificate_mode != "lean" {
                return Err(DurerError::InvalidInput(format!(
                    "commit refused: attestation certificate_mode is '{}', expected 'lean'",
                    att.certificate_mode
                )));
            }
            let expected_cert_blake3 = att.certificate_blake3.as_deref().ok_or_else(|| {
                DurerError::InvalidInput(
                    "commit refused: attestation missing certificate_blake3".to_string(),
                )
            })?;
            let cert_path = certificate.unwrap_or_else(|| adapter_dir.join("certificate.json"));
            if !cert_path.is_file() {
                return Err(DurerError::NotFound(format!(
                    "commit refused: missing certificate.json at {}",
                    cert_path.display()
                )));
            }
            let cert_bytes = fs::read(&cert_path)?;
            let actual_cert_digest = blake3_hex(&cert_bytes);
            if actual_cert_digest != expected_cert_blake3 {
                return Err(DurerError::InvalidDigest(format!(
                    "commit refused: certificate.json BLAKE3 mismatch (expected {expected_cert_blake3}, got {actual_cert_digest})"
                )));
            }
            let cert_val: serde_json::Value = serde_json::from_slice(&cert_bytes).map_err(|e| {
                DurerError::InvalidInput(format!(
                    "commit refused: invalid certificate JSON {}: {e}",
                    cert_path.display()
                ))
            })?;
            if cert_val.get("envelope_pass").and_then(|v| v.as_bool()) != Some(true) {
                return Err(DurerError::InvalidInput(format!(
                    "commit refused: {} does not have envelope_pass=true",
                    cert_path.display()
                )));
            }
            let sol_path = solution.unwrap_or_else(|| adapter_dir.join("Solution.lean"));
            if !sol_path.is_file() {
                return Err(DurerError::NotFound(format!(
                    "commit refused: missing Solution.lean at {}",
                    sol_path.display()
                )));
            }
            let sol_src = fs::read_to_string(&sol_path)?;
            let static_res = audit_solution_source(&sol_src, MAX_LEAN_TOKENS, false);
            if !static_res.passed {
                return Err(DurerError::StaticGate(format!(
                    "commit refused: Solution.lean failed static gate: {}",
                    static_res.violations.join(", ")
                )));
            }
            let abs_sol_path = fs::canonicalize(&sol_path)?;
            let lean_dir = lean_project_dir.unwrap_or_else(|| PathBuf::from("formal_lean"));
            if !lean_dir.is_dir() {
                return Err(DurerError::NotFound(format!(
                    "commit refused: Lean project directory not found: {}",
                    lean_dir.display()
                )));
            }
            let lake_bin = std::env::var_os("HOME")
                .map(|h| PathBuf::from(h).join(".elan").join("bin").join("lake"))
                .filter(|p| p.is_file())
                .unwrap_or_else(|| PathBuf::from("lake"));
            let output = std::process::Command::new(&lake_bin)
                .args(["env", "lean"])
                .arg(&abs_sol_path)
                .current_dir(&lean_dir)
                .output()
                .map_err(|e| {
                    DurerError::StaticGate(format!(
                        "commit refused: failed to run {} env lean: {e}",
                        lake_bin.display()
                    ))
                })?;
            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                let stdout = String::from_utf8_lossy(&output.stdout);
                return Err(DurerError::StaticGate(format!(
                    "commit refused: Solution.lean failed Lean compilation: {stderr}{stdout}"
                )));
            }

            let ts = parse_timescale(&timescale)?;
            let head = query_commitd_head(&socket).await?;
            let lean_sk = load_ed25519_signing_key(&lean_key)?;
            let mech_sk = load_ed25519_signing_key(&mech_key)?;

            let witnesses = vec![
                sign_adapter_witness(
                    "lean_witness_1",
                    WitnessRole::LeanParanoid,
                    &lean_sk,
                    ts,
                    &target_model,
                    head.weight_version,
                    &digest,
                ),
                sign_adapter_witness(
                    "mech_witness_1",
                    WitnessRole::MechEval,
                    &mech_sk,
                    ts,
                    &target_model,
                    head.weight_version,
                    &digest,
                ),
            ];
            let req = DaemonRequest::Commit(CommitRequest {
                request_id: format!("cli-{}-v{}", adapter_id, head.weight_version),
                timescale: ts,
                target_model,
                base_weight_version: head.weight_version,
                artifact_digest_hex: digest,
                payload: SyncPayload::LoraAdapter {
                    adapter_id: adapter_id.clone(),
                    source_path: att_path.display().to_string(),
                },
                witnesses,
            });
            let mut stream = UnixStream::connect(&socket).await?;
            let raw_req = serde_json::to_vec(&req)?;
            write_frame(&mut stream, &raw_req).await?;
            let resp_bytes = read_frame(&mut stream).await?;
            let receipt = match serde_json::from_slice::<DaemonResponse>(&resp_bytes)? {
                DaemonResponse::Committed(c) => c,
                DaemonResponse::Error { code, message } => {
                    return Err(DurerError::InvalidInput(format!(
                        "commitd rejected commit ({code}): {message}"
                    )));
                }
                other => {
                    return Err(DurerError::InvalidInput(format!(
                        "unexpected commitd response: {other:?}"
                    )));
                }
            };
            let record = AdapterReceiptRecord {
                adapter_id,
                artifact_digest_hex: receipt.artifact_digest_hex,
                committed_version: receipt.committed_version,
                base_weight_version: receipt.base_weight_version,
                timescale: receipt.timescale.as_str().to_string(),
                target_model: receipt.target_model,
                merkle_root_hex: receipt.merkle_root_hex,
                leaf_index: receipt.leaf_index,
                inclusion_proof: receipt.inclusion_proof,
                ring0_signature_hex: receipt.ring0_signature_hex,
                sync_mode: receipt.sync_mode,
                elapsed_ms: receipt.elapsed_ms,
                ring0_pubkey_hex,
            };
            let out_json = serde_json::to_string_pretty(&record)? + "\n";
            let rcpt_path = adapter_dir.join(DIR_RECEIPT_FILENAME);
            fs::write(&rcpt_path, out_json.as_bytes())?;
            print!("{out_json}");
        }
        #[cfg(feature = "jev")]
        Commands::JevAsk {
            requests,
            out,
            cache_dir,
            max_live_calls,
            concurrency,
            max_rps,
        } => {
            use durer_edge::jev::{JevConfig, PinnedJevClient};
            let key = std::env::var("TYPESAFE_API_KEY").ok();
            let mut config = JevConfig::new(cache_dir, key, max_live_calls);
            config.min_interval = std::time::Duration::from_secs_f64(1.0 / max_rps.max(0.01));
            let client = std::sync::Arc::new(PinnedJevClient::new(config)?);
            let input = std::fs::read_to_string(&requests)?;
            let rows = input
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(serde_json::from_str)
                .collect::<Result<Vec<serde_json::Value>, _>>()?;
            let started = std::time::Instant::now();
            let slots = std::sync::Arc::new(tokio::sync::Semaphore::new(concurrency.max(1)));
            let mut tasks = Vec::with_capacity(rows.len());
            for req in rows {
                let (client, slots) = (client.clone(), slots.clone());
                tasks.push(tokio::spawn(async move {
                    let _slot = slots.acquire_owned().await.expect("semaphore stays open");
                    let answer = client.ask(&req["state"], &req["questions"]).await;
                    answer.map(|a| {
                        serde_json::json!({
                            "id": req["id"],
                            "answers": a.answers,
                            "input_tokens": a.input_tokens,
                            "request_blake3": a.request_blake3,
                            "cached": a.cached,
                        })
                    })
                }));
            }
            // Answers already received stay in the cache if a later request fails.
            let mut output = String::new();
            let mut tokens = 0;
            for task in tasks {
                let row = task.await.expect("a request task does not panic")?;
                tokens += row["input_tokens"].as_u64().unwrap_or(0);
                output.push_str(&format!("{row}\n"));
            }
            std::fs::write(&out, output)?;
            println!(
                "JEV_OK live_calls={} input_tokens={tokens} wall_s={:.1}",
                client.live_calls(),
                started.elapsed().as_secs_f64()
            );
        }
        Commands::Serve {
            stdio,
            host,
            port,
            allow_non_loopback,
            upstream_url,
            upstream_api_key,
            commitd_socket,
            pinned_model,
        } => {
            let cfg = EdgeConfig {
                host,
                port,
                allow_non_loopback,
                upstream_url,
                upstream_api_key,
                commitd_socket,
                pinned_model,
                ..EdgeConfig::default()
            };
            if stdio {
                let state = EdgeState::new(cfg)?;
                let stdin = io::stdin();
                let stdout = io::stdout();
                run_mcp_stdio(stdin.lock(), stdout.lock(), &state)?;
            } else {
                serve_http(cfg).await?;
            }
        }
        Commands::SelectCheckpoint {
            run_dir,
            kl_budget,
            no_write,
        } => {
            let report = build_selection_report(&run_dir, kl_budget, !no_write)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::GenerateSolutionLean { metrics, out } => {
            let raw = fs::read_to_string(&metrics)?;
            let metrics_val: serde_json::Value = serde_json::from_str(&raw)?;
            let src = generate_solution_lean(&metrics_val, out.as_deref())?;
            print!("{src}");
        }
        Commands::ExportSkill {
            name,
            description,
            body_file,
            out,
        } => {
            let body = fs::read_to_string(&body_file)?;
            let skill = export_portable_skill_md(&name, &description, &body);
            if let Some(dest) = out {
                if let Some(parent) = dest.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(dest, skill.as_bytes())?;
            }
            print!("{skill}");
        }
        Commands::ScoreGsm8k {
            completion,
            reference,
        } => {
            let ok = is_gsm8k_correct(&completion, &reference)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "correct": ok,
                    "predicted": durer::extract_completion_answer(&completion),
                    "reference": durer::extract_reference_answer(&reference)?,
                }))?
            );
            if !ok {
                return Err(DurerError::InvalidInput(
                    "GSM8K answer mismatch".to_string(),
                ));
            }
        }
        Commands::VerifyMerkle {
            leaf_file,
            leaf_index,
            tree_size,
            expected_root_hex,
            audit_path_hex,
        } => {
            let leaf_bytes = fs::read(&leaf_file)?;
            let verified = verify_merkle_inclusion_hex(
                &leaf_bytes,
                leaf_index,
                tree_size,
                &audit_path_hex,
                &expected_root_hex,
            );
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "verified": verified,
                    "leaf_index": leaf_index,
                    "tree_size": tree_size,
                    "expected_root_hex": expected_root_hex,
                }))?
            );
            if !verified {
                return Err(DurerError::LedgerCorrupted(
                    "Merkle inclusion proof verification failed".to_string(),
                ));
            }
        }
        Commands::VerifyParanoid {
            attestation,
            trusted_pubkeys,
        } => {
            let att = verify_external_lean_attestation_with_trusted_keys(
                &attestation.to_string_lossy(),
                &trusted_pubkeys,
            )?;
            println!("{}", serde_json::to_string_pretty(&att)?);
        }
        Commands::RouteMemory { kind } => {
            let dec = route_memory_payload(&kind)?;
            println!("{}", serde_json::to_string_pretty(&dec)?);
        }
        Commands::SpecGovernor {
            model,
            batch_size,
            acceptance_rate,
            min_acceptance_rate,
        } => {
            let dec = evaluate_speculative_governor(
                &model,
                batch_size,
                acceptance_rate,
                min_acceptance_rate,
            )?;
            println!("{}", serde_json::to_string_pretty(&dec)?);
        }
        Commands::SleepCheck {
            protected_rank,
            total_ffn_dim,
            wise_shards_used,
            max_wise_shards,
            steps_since_sleep,
            max_cycle_steps,
            deflation_threshold,
        } => {
            let dec = evaluate_sleep_trigger(
                protected_rank,
                total_ffn_dim,
                wise_shards_used,
                max_wise_shards,
                steps_since_sleep,
                max_cycle_steps,
                deflation_threshold,
            )?;
            println!("{}", serde_json::to_string_pretty(&dec)?);
        }
        Commands::SparseDiff {
            base,
            updated,
            shard_id,
            dtype,
            itemsize,
            max_bucket_bytes,
            out,
        } => {
            let base_bytes = fs::read(&base)?;
            let updated_bytes = fs::read(&updated)?;
            if base_bytes.len() != updated_bytes.len() || base_bytes.len() % itemsize != 0 {
                return Err(DurerError::InvalidInput(format!(
                    "Incompatible shard byte sizes {} vs {} for itemsize={itemsize}",
                    base_bytes.len(),
                    updated_bytes.len()
                )));
            }
            let elems = base_bytes.len() / itemsize;
            let delta = compute_shard_delta_raw(
                &shard_id,
                &[elems],
                &dtype,
                itemsize,
                &base_bytes,
                &updated_bytes,
            )?;
            let bundle = write_sparse_delta_bundle(&[delta], max_bucket_bytes, &out)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "schema": bundle.schema,
                    "bundle_path": out,
                    "bundle_digest_hex": bundle.bundle_digest_hex,
                    "shard_digests": bundle.shard_digests,
                    "total_changed_bytes": bundle.total_changed_bytes,
                    "bucket_indices": bundle.bucket_indices,
                }))?
            );
        }
    }
    Ok(())
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    if let Err(err) = run_command(cli.command).await {
        eprintln!("durer-cli error ({}): {err}", err.code());
        std::process::exit(1);
    }
}
