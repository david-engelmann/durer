use std::process::Command;

use durer_sandbox::cgroup::CgroupLimits;
use durer_sandbox::error::SandboxError;
use durer_sandbox::landlock::{run_preflight_eacces_canary, validate_abi_version};
use durer_sandbox::runner::BwrapCommandSpec;
use durer_sandbox::seccomp::{
    BLOCKED_SOCKET_DOMAINS, SECCOMP_RET_ALLOW, SECCOMP_RET_ERRNO, SECCOMP_RET_KILL_PROCESS,
    SeccompData, TargetArch, build_ring3_seccomp_filter, evaluate_filter,
};

// TST-006: Refusal of --best-effort, low Landlock ABI, and writable canary escape
#[test]
fn cli_rejects_best_effort_with_exit_code_2() {
    let bin = env!("CARGO_BIN_EXE_durer-sandbox");
    let output = Command::new(bin)
        .args(["--best-effort", "print-policy"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("ADR-0007"));
}

#[test]
fn landlock_abi_gate_requires_at_least_4() {
    assert!(matches!(
        validate_abi_version(None),
        Err(SandboxError::LandlockUnavailable)
    ));
    for abi in 0..4u32 {
        assert!(matches!(
            validate_abi_version(Some(abi)),
            Err(SandboxError::LandlockAbiTooLow { .. })
        ));
    }
    for abi in 4..=6u32 {
        assert_eq!(validate_abi_version(Some(abi)).unwrap(), abi);
    }
}

#[cfg(unix)]
#[test]
fn preflight_eacces_canary_detects_writable_escape_and_accepts_readonly() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = tempfile::tempdir().unwrap();
    let writable_dir = tmp.path().join("writable");
    std::fs::create_dir_all(&writable_dir).unwrap();
    let writable_canary = writable_dir.join("escape.probe");
    assert!(matches!(
        run_preflight_eacces_canary(&writable_canary),
        Err(SandboxError::CanaryEscapeDetected(_))
    ));
    assert!(!writable_canary.exists(), "canary file must be cleaned up");

    let ro_dir = tmp.path().join("readonly");
    std::fs::create_dir_all(&ro_dir).unwrap();
    std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o555)).unwrap();
    let ro_canary = ro_dir.join("escape.probe");
    let res = run_preflight_eacces_canary(&ro_canary);
    // Restore permissions before tempdir drops.
    std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    // Note: if tests run as root (e.g., inside Docker root), chmod 0555 may still be writable;
    // under non-root UID this MUST pass cleanly.
    if unsafe { libc::geteuid() } != 0 {
        assert!(res.is_ok(), "expected EACCES canary ok, got {res:?}");
    }
}

// TST-007: Seccomp-BPF blocks AF_UNIX and dangerous kernel syscalls
#[test]
fn seccomp_bpf_blocks_af_unix_sockets_and_dangerous_syscalls_on_both_arches() {
    let eperm_ret = SECCOMP_RET_ERRNO | (libc::EPERM as u32);

    for arch in [TargetArch::X86_64, TargetArch::Aarch64] {
        let filter = build_ring3_seccomp_filter(arch);

        // Wrong architecture is killed immediately.
        let wrong_arch = match arch {
            TargetArch::X86_64 => TargetArch::Aarch64.audit_arch(),
            TargetArch::Aarch64 => TargetArch::X86_64.audit_arch(),
        };
        assert_eq!(
            evaluate_filter(
                &filter,
                SeccompData {
                    nr: 0,
                    arch: wrong_arch,
                    ip: 0,
                    args: [0; 6],
                },
            )
            .unwrap(),
            SECCOMP_RET_KILL_PROCESS
        );

        // Every blocked socket domain (AF_UNIX, AF_INET, AF_INET6, AF_NETLINK, AF_PACKET) returns EPERM.
        for &domain in BLOCKED_SOCKET_DOMAINS {
            let ret = evaluate_filter(
                &filter,
                SeccompData {
                    nr: arch.socket_nr(),
                    arch: arch.audit_arch(),
                    ip: 0,
                    args: [domain as u64, 1, 0, 0, 0, 0],
                },
            )
            .unwrap();
            assert_eq!(ret, eperm_ret, "socket domain {domain} not blocked");
        }

        // Every dangerous syscall (ptrace, bpf, io_uring, mount, unshare, etc.) returns EPERM.
        for &nr in arch.blocked_syscalls() {
            let ret = evaluate_filter(
                &filter,
                SeccompData {
                    nr,
                    arch: arch.audit_arch(),
                    ip: 0,
                    args: [0; 6],
                },
            )
            .unwrap();
            assert_eq!(ret, eperm_ret, "syscall {nr} not blocked");
        }

        // Benign syscalls (read=0/63, write=1/64, exit_group=231/94) are allowed.
        let benign = match arch {
            TargetArch::X86_64 => [0u32, 1, 231],
            TargetArch::Aarch64 => [63u32, 64, 94],
        };
        for nr in benign {
            let ret = evaluate_filter(
                &filter,
                SeccompData {
                    nr,
                    arch: arch.audit_arch(),
                    ip: 0,
                    args: [0; 6],
                },
            )
            .unwrap();
            assert_eq!(
                ret, SECCOMP_RET_ALLOW,
                "benign syscall {nr} should be allowed"
            );
        }
    }
}

// TST-008: Bubblewrap namespace flags and zero-swap cgroups v2
#[test]
fn bwrap_flags_and_zero_swap_cgroups_enforced() {
    let spec = BwrapCommandSpec {
        ro_binds: vec![("/usr".into(), "/usr".into())],
        rw_binds: vec![("/work".into(), "/work".into())],
        chdir: "/work".into(),
        command: vec!["python3".into(), "-m".into(), "pytest".into()],
    };
    let args = spec.build_args();
    for flag in [
        "--unshare-pid",
        "--unshare-net",
        "--unshare-ipc",
        "--new-session",
        "--die-with-parent",
        "--clearenv",
    ] {
        assert!(
            args.contains(&flag.to_string()),
            "missing bwrap flag {flag}"
        );
    }

    let mut cgroup = CgroupLimits::default();
    let files = cgroup.render_cgroup_files().unwrap();
    assert_eq!(files[1], ("memory.swap.max", "0".to_string()));

    cgroup.swap_max_bytes = 1024;
    assert!(matches!(
        cgroup.validate(),
        Err(SandboxError::CgroupConfigInvalid(_))
    ));
}
