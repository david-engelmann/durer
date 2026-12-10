//! Fail-closed Ring-0 confinement runner (`durer-sandbox`) enforcing Landlock ABI ≥4,
//! pre-flight `EACCES` canary verification, allowlist `seccomp-bpf`, and zero-swap `cgroups v2`.

pub mod cgroup;
pub mod error;
pub mod landlock;
pub mod runner;
pub mod seccomp;
