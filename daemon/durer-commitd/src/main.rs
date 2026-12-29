use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::{Parser, Subcommand};
use durer::{
    DurerError, Keyring, PersistentLedger, enforce_keyfile_permissions,
    generate_ed25519_signing_key,
};
use durer_commitd::mock_vllm::spawn_mock_vllm;
use durer_commitd::peercred::PeerAuthPolicy;
use durer_commitd::server::{CommitdServer, serve_unix_socket};
use durer_commitd::vllm_tx::VllmTxCoordinator;
use ed25519_dalek::{SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use tokio::net::UnixListener;

#[derive(Parser)]
#[command(
    name = "durer-commitd",
    version,
    about = "Immutable Ring-0 commit supervisor and transactional vLLM weight-sync daemon"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Generate Ring-0, LeanParanoid, and MechEval Ed25519 keys with mode 0600 permissions.
    Keygen {
        #[arg(long)]
        out_dir: PathBuf,
    },
    /// Run the Ring-0 Unix domain socket commit supervisor.
    Serve {
        #[arg(long)]
        socket: PathBuf,
        #[arg(long)]
        vllm_url: String,
        #[arg(long)]
        cas_dir: PathBuf,
        #[arg(long)]
        ledger: PathBuf,
        #[arg(long)]
        keyring_dir: PathBuf,
        #[arg(long, value_delimiter = ',')]
        allowed_uids: Vec<u32>,
    },
    /// Run the fault-injectable mock vLLM weight-sync server for testing and local dev.
    MockVllm {
        #[arg(long, default_value = "127.0.0.1:8001")]
        listen: SocketAddr,
    },
    /// Replay and verify every entry in a persistent BLAKE3 Merkle ledger.
    VerifyLedger {
        #[arg(long)]
        ledger: PathBuf,
    },
}

#[derive(Serialize, Deserialize)]
struct KeyringPublicManifest {
    ring0_pubkey_hex: String,
    lean_witnesses: HashMap<String, String>,
    mech_witnesses: HashMap<String, String>,
    #[serde(default)]
    trusted_external_lean_pubkeys: Vec<String>,
    #[serde(default)]
    trusted_external_mech_pubkeys: Vec<String>,
}

fn write_secret_hex(path: &Path, secret_bytes: &[u8; 32]) -> Result<(), DurerError> {
    std::fs::write(path, hex::encode(secret_bytes))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

fn read_signing_key_hex(path: &Path) -> Result<SigningKey, DurerError> {
    enforce_keyfile_permissions(path)?;
    let raw = std::fs::read_to_string(path)?;
    let bytes = hex::decode(raw.trim())
        .map_err(|e| DurerError::InvalidSignature(format!("invalid key hex: {e}")))?;
    let arr: [u8; 32] = bytes
        .try_into()
        .map_err(|_| DurerError::InvalidSignature("expected 32-byte Ed25519 seed".to_string()))?;
    Ok(SigningKey::from_bytes(&arr))
}

fn parse_verifying_key_hex(hex_str: &str) -> Result<VerifyingKey, DurerError> {
    let bytes = hex::decode(hex_str.trim())
        .map_err(|e| DurerError::InvalidSignature(format!("invalid pubkey hex: {e}")))?;
    let arr: [u8; 32] = bytes
        .try_into()
        .map_err(|_| DurerError::InvalidSignature("expected 32-byte Ed25519 pubkey".to_string()))?;
    VerifyingKey::from_bytes(&arr)
        .map_err(|e| DurerError::InvalidSignature(format!("invalid Ed25519 pubkey: {e}")))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Keygen { out_dir } => {
            std::fs::create_dir_all(&out_dir)?;
            let ring0_sk = generate_ed25519_signing_key()?;
            let lean_sk = generate_ed25519_signing_key()?;
            let mech_sk = generate_ed25519_signing_key()?;

            write_secret_hex(&out_dir.join("ring0.sk"), &ring0_sk.to_bytes())?;
            write_secret_hex(&out_dir.join("lean_witness_1.sk"), &lean_sk.to_bytes())?;
            write_secret_hex(&out_dir.join("mech_witness_1.sk"), &mech_sk.to_bytes())?;

            let mut lean_map = HashMap::new();
            lean_map.insert(
                "lean_witness_1".to_string(),
                hex::encode(lean_sk.verifying_key().to_bytes()),
            );
            let mut mech_map = HashMap::new();
            mech_map.insert(
                "mech_witness_1".to_string(),
                hex::encode(mech_sk.verifying_key().to_bytes()),
            );
            let manifest = KeyringPublicManifest {
                ring0_pubkey_hex: hex::encode(ring0_sk.verifying_key().to_bytes()),
                lean_witnesses: lean_map,
                mech_witnesses: mech_map,
                trusted_external_lean_pubkeys: Vec::new(),
                trusted_external_mech_pubkeys: Vec::new(),
            };
            std::fs::write(
                out_dir.join("keyring.pub.json"),
                serde_json::to_vec_pretty(&manifest)?,
            )?;
            println!(
                "generated mode-0600 Ed25519 keyring in {}",
                out_dir.display()
            );
        }
        Commands::Serve {
            socket,
            vllm_url,
            cas_dir,
            ledger,
            keyring_dir,
            allowed_uids,
        } => {
            let ring0_sk = read_signing_key_hex(&keyring_dir.join("ring0.sk"))?;
            let pub_json = std::fs::read_to_string(keyring_dir.join("keyring.pub.json"))?;
            let manifest: KeyringPublicManifest = serde_json::from_str(&pub_json)?;

            let mut lean_keys = HashMap::new();
            for (id, pk_hex) in manifest.lean_witnesses {
                lean_keys.insert(id, parse_verifying_key_hex(&pk_hex)?);
            }
            let mut mech_keys = HashMap::new();
            for (id, pk_hex) in manifest.mech_witnesses {
                mech_keys.insert(id, parse_verifying_key_hex(&pk_hex)?);
            }

            let keyring = Keyring::new(lean_keys, mech_keys, ring0_sk)
                .with_trusted_external_pubkeys(
                    manifest.trusted_external_lean_pubkeys,
                    manifest.trusted_external_mech_pubkeys,
                );
            let persistent_ledger = PersistentLedger::open(&ledger)?;
            std::fs::create_dir_all(&cas_dir)?;
            if let Some(parent) = socket.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            if socket.exists() {
                std::fs::remove_file(&socket)?;
            }

            let uids = if allowed_uids.is_empty() {
                #[cfg(unix)]
                {
                    vec![unsafe { libc::geteuid() }]
                }
                #[cfg(not(unix))]
                {
                    Vec::new()
                }
            } else {
                allowed_uids
            };
            let policy = PeerAuthPolicy::with_uids(uids);
            let vllm_tx = VllmTxCoordinator::new(vllm_url, "0".repeat(64));
            let srv = Arc::new(CommitdServer::new(
                keyring,
                policy,
                cas_dir,
                persistent_ledger,
                vllm_tx,
            ));

            #[cfg(target_os = "linux")]
            {
                let nnp = unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) };
                if nnp != 0 {
                    return Err(std::io::Error::last_os_error().into());
                }
            }

            let listener = UnixListener::bind(&socket)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&socket, std::fs::Permissions::from_mode(0o660))?;
            }
            tracing::info!("durer-commitd listening on {}", socket.display());
            tokio::select! {
                res = serve_unix_socket(listener, srv) => {
                    res?;
                }
                _ = tokio::signal::ctrl_c() => {
                    tracing::info!("received ctrl-c, shutting down durer-commitd cleanly");
                    let _ = std::fs::remove_file(&socket);
                }
            }
        }
        Commands::MockVllm { listen } => {
            let (addr, _state, handle) = spawn_mock_vllm(listen, "0".repeat(64)).await?;
            tracing::info!("durer mock-vllm listening on {}", addr);
            handle.await?;
        }
        Commands::VerifyLedger { ledger } => {
            let opened = PersistentLedger::open(&ledger)?;
            println!(
                "verified {} ledger entries; root={}",
                opened.tree().len(),
                hex::encode(opened.tree().root())
            );
        }
    }
    Ok(())
}
