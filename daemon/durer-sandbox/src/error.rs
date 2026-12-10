use thiserror::Error;

/// Fail-closed confinement errors for `durer-sandbox`.
#[derive(Debug, Error)]
pub enum SandboxError {
    #[error("--best-effort confinement downgrade is strictly forbidden by ADR-0007")]
    BestEffortForbidden,

    #[error("Landlock ABI {detected} is below required minimum {required}")]
    LandlockAbiTooLow { detected: u32, required: u32 },

    #[error("Landlock LSM is unavailable on this kernel")]
    LandlockUnavailable,

    #[error("pre-flight EACCES canary succeeded in writing {0}; sandbox escape detected")]
    CanaryEscapeDetected(String),

    #[error("seccomp-bpf installation failed: {0}")]
    SeccompInstallFailed(String),

    #[error("invalid cgroups v2 configuration: {0}")]
    CgroupConfigInvalid(String),

    #[error(
        "confinement execution requires Linux Landlock/seccomp/namespaces (use --dev-macos-dry-run on macOS)"
    )]
    UnsupportedPlatform,

    #[error("sandbox child execution failed: {0}")]
    ExecFailed(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
