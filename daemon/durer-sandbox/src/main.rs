use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use durer_sandbox::cgroup::CgroupLimits;
use durer_sandbox::error::SandboxError;
use durer_sandbox::landlock::{
    MIN_LANDLOCK_ABI, query_kernel_landlock_abi, run_preflight_eacces_canary, validate_abi_version,
};
use durer_sandbox::runner::{BwrapCommandSpec, FirecrackerConfig};
use durer_sandbox::seccomp::{TargetArch, build_ring3_seccomp_filter};

#[derive(Parser)]
#[command(
    name = "durer-sandbox",
    version,
    about = "Fail-closed Ring-0 confinement runner (Landlock ABI >= 4, seccomp-bpf, cgroups v2)"
)]
struct Cli {
    /// Explicitly banned flag (ADR-0007): passing --best-effort exits with code 2.
    #[arg(long = "best-effort", hide = true, global = true)]
    best_effort: bool,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Verify Landlock ABI >= 4 and EACCES canary enforcement before running workloads.
    SelfCheck {
        #[arg(long)]
        canary_path: PathBuf,
    },
    /// Print bwrap, cgroups v2, seccomp, and Firecracker policy JSON.
    PrintPolicy {
        #[arg(long, default_value = "/workspace")]
        workdir: PathBuf,
    },
    /// Execute a command inside fail-closed confinement.
    Exec {
        #[arg(long = "ro")]
        ro_paths: Vec<PathBuf>,
        #[arg(long = "rw")]
        rw_paths: Vec<PathBuf>,
        #[arg(long)]
        canary_path: PathBuf,
        #[arg(long)]
        dev_macos_dry_run: bool,
        #[arg(last = true, required = true)]
        cmd: Vec<String>,
    },
}

fn run(cli: Cli) -> Result<(), SandboxError> {
    if cli.best_effort {
        return Err(SandboxError::BestEffortForbidden);
    }
    let Some(cmd) = cli.command else {
        return Err(SandboxError::ExecFailed("missing subcommand".to_string()));
    };

    match cmd {
        Commands::SelfCheck { canary_path } => {
            let abi = validate_abi_version(query_kernel_landlock_abi())?;
            run_preflight_eacces_canary(&canary_path)?;
            println!("landlock_abi={abi} min_required={MIN_LANDLOCK_ABI} canary=EACCES_OK");
            Ok(())
        }
        Commands::PrintPolicy { workdir } => {
            let cgroup = CgroupLimits::default();
            let cgroup_files = cgroup.render_cgroup_files()?;
            let bwrap = BwrapCommandSpec {
                ro_binds: vec![(PathBuf::from("/usr"), PathBuf::from("/usr"))],
                rw_binds: vec![(workdir.clone(), workdir.clone())],
                chdir: workdir,
                command: vec!["/bin/true".to_string()],
            };
            let fc = FirecrackerConfig {
                vcpu_count: 2,
                mem_size_mib: 2048,
                kernel_image_path: PathBuf::from("/var/lib/durer/vmlinux"),
                rootfs_path: PathBuf::from("/var/lib/durer/rootfs.ext4"),
                network_enabled: false,
            };
            let x86_insns = build_ring3_seccomp_filter(TargetArch::X86_64).len();
            let arm_insns = build_ring3_seccomp_filter(TargetArch::Aarch64).len();
            let summary = serde_json::json!({
                "min_landlock_abi": MIN_LANDLOCK_ABI,
                "best_effort_allowed": false,
                "bwrap_args": bwrap.build_args(),
                "cgroup_v2": cgroup_files,
                "seccomp_bpf_insns": { "x86_64": x86_insns, "aarch64": arm_insns },
                "firecracker": serde_json::from_str::<serde_json::Value>(&fc.render_json().unwrap_or_default()).unwrap_or_default(),
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&summary).unwrap_or_default()
            );
            Ok(())
        }
        Commands::Exec {
            ro_paths,
            rw_paths,
            canary_path,
            dev_macos_dry_run,
            cmd,
        } => {
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (ro_paths, rw_paths, canary_path, cmd);
                if dev_macos_dry_run {
                    println!(
                        "macos_dry_run=true (linux confinement enforced via deploy/docker or deploy/k8s)"
                    );
                    return Ok(());
                }
                Err(SandboxError::UnsupportedPlatform)
            }
            #[cfg(target_os = "linux")]
            {
                let _ = dev_macos_dry_run;
                durer_sandbox::landlock::apply_landlock_ruleset(&ro_paths, &rw_paths)?;
                run_preflight_eacces_canary(&canary_path)?;
                durer_sandbox::seccomp::install_ring3_seccomp()?;
                let mut child = std::process::Command::new(&cmd[0]);
                child.args(&cmd[1..]);
                let status = child.status()?;
                if !status.success() {
                    return Err(SandboxError::ExecFailed(format!("exit status {status}")));
                }
                Ok(())
            }
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(SandboxError::BestEffortForbidden) => {
            eprintln!("error: {}", SandboxError::BestEffortForbidden);
            ExitCode::from(2)
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
