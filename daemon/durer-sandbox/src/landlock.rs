use std::fs::OpenOptions;
use std::io::ErrorKind;
use std::path::Path;

use crate::error::SandboxError;

/// Minimum required Linux Landlock ABI version (ABI >= 4 adds IoctlDev & TCP/IPC scoping).
pub const MIN_LANDLOCK_ABI: u32 = 4;

/// Validate detected Landlock ABI version strictly without any best-effort fallback.
pub fn validate_abi_version(detected: Option<u32>) -> Result<u32, SandboxError> {
    match detected {
        None => Err(SandboxError::LandlockUnavailable),
        Some(abi) if abi < MIN_LANDLOCK_ABI => Err(SandboxError::LandlockAbiTooLow {
            detected: abi,
            required: MIN_LANDLOCK_ABI,
        }),
        Some(abi) => Ok(abi),
    }
}

/// Pre-flight canary: attempt to create a file outside `--rw` bounds and require EACCES/EROFS.
/// If file creation succeeds, remove the file immediately and fail closed.
pub fn run_preflight_eacces_canary(denied_path: &Path) -> Result<(), SandboxError> {
    match OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(denied_path)
    {
        Ok(_) => {
            let _ = std::fs::remove_file(denied_path);
            Err(SandboxError::CanaryEscapeDetected(
                denied_path.display().to_string(),
            ))
        }
        Err(err)
            if err.kind() == ErrorKind::PermissionDenied
                || err.raw_os_error() == Some(libc::EACCES)
                || err.raw_os_error() == Some(libc::EROFS)
                || err.raw_os_error() == Some(libc::EPERM) =>
        {
            Ok(())
        }
        Err(err) => Err(SandboxError::Io(err)),
    }
}

#[cfg(target_os = "linux")]
pub fn query_kernel_landlock_abi() -> Option<u32> {
    const SYS_LANDLOCK_CREATE_RULESET: libc::c_long = 444;
    const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1 << 0;
    let rc = unsafe {
        libc::syscall(
            SYS_LANDLOCK_CREATE_RULESET,
            std::ptr::null::<libc::c_void>(),
            0usize,
            LANDLOCK_CREATE_RULESET_VERSION,
        )
    };
    if rc < 0 { None } else { Some(rc as u32) }
}

#[cfg(not(target_os = "linux"))]
pub fn query_kernel_landlock_abi() -> Option<u32> {
    None
}

#[cfg(target_os = "linux")]
pub fn apply_landlock_ruleset(
    ro_paths: &[std::path::PathBuf],
    rw_paths: &[std::path::PathBuf],
) -> Result<u32, SandboxError> {
    use std::os::fd::AsRawFd;
    use std::os::unix::ffi::OsStrExt;

    const SYS_LANDLOCK_CREATE_RULESET: libc::c_long = 444;
    const SYS_LANDLOCK_ADD_RULE: libc::c_long = 445;
    const SYS_LANDLOCK_RESTRICT_SELF: libc::c_long = 446;
    const LANDLOCK_RULE_PATH_BENEATH: u32 = 1;

    // Access FS flags up to ABI v4.
    const ACCESS_FS_READ: u64 = (1 << 2) | (1 << 3) | (1 << 13); // READ_FILE | READ_DIR | REFER
    const ACCESS_FS_EXEC: u64 = 1 << 0; // EXECUTE
    const ACCESS_FS_WRITE: u64 = (1 << 1)
        | (1 << 4)
        | (1 << 5)
        | (1 << 6)
        | (1 << 7)
        | (1 << 8)
        | (1 << 9)
        | (1 << 10)
        | (1 << 11)
        | (1 << 12);

    #[repr(C)]
    struct RulesetAttr {
        handled_access_fs: u64,
        handled_access_net: u64,
        scoped: u64,
    }

    #[repr(C, packed)]
    struct PathBeneathAttr {
        allowed_access: u64,
        parent_fd: i32,
    }

    let abi = validate_abi_version(query_kernel_landlock_abi())?;

    let attr = RulesetAttr {
        handled_access_fs: ACCESS_FS_EXEC | ACCESS_FS_READ | ACCESS_FS_WRITE,
        handled_access_net: (1 << 0) | (1 << 1), // BIND_TCP | CONNECT_TCP
        scoped: 0,
    };

    let ruleset_fd = unsafe {
        libc::syscall(
            SYS_LANDLOCK_CREATE_RULESET,
            &attr as *const RulesetAttr,
            std::mem::size_of::<RulesetAttr>(),
            0u32,
        )
    };
    if ruleset_fd < 0 {
        return Err(SandboxError::Io(std::io::Error::last_os_error()));
    }
    let ruleset_fd = ruleset_fd as i32;

    let add_path_rule = |path: &Path, access: u64| -> Result<(), SandboxError> {
        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes())
            .map_err(|_| SandboxError::ExecFailed("interior NUL in path".to_string()))?;
        let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_PATH | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(SandboxError::Io(std::io::Error::last_os_error()));
        }
        let rule = PathBeneathAttr {
            allowed_access: access,
            parent_fd: fd,
        };
        let rc = unsafe {
            libc::syscall(
                SYS_LANDLOCK_ADD_RULE,
                ruleset_fd,
                LANDLOCK_RULE_PATH_BENEATH,
                &rule as *const PathBeneathAttr,
                0u32,
            )
        };
        unsafe { libc::close(fd) };
        if rc < 0 {
            return Err(SandboxError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    };

    for p in ro_paths {
        if p.exists() {
            add_path_rule(p, ACCESS_FS_READ | ACCESS_FS_EXEC)?;
        }
    }
    for p in rw_paths {
        if p.exists() {
            add_path_rule(p, ACCESS_FS_READ | ACCESS_FS_EXEC | ACCESS_FS_WRITE)?;
        }
    }

    let nnp = unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) };
    if nnp != 0 {
        unsafe { libc::close(ruleset_fd) };
        return Err(SandboxError::Io(std::io::Error::last_os_error()));
    }

    let restrict = unsafe { libc::syscall(SYS_LANDLOCK_RESTRICT_SELF, ruleset_fd, 0u32) };
    let _ = ruleset_fd.as_raw_fd();
    unsafe { libc::close(ruleset_fd) };
    if restrict < 0 {
        return Err(SandboxError::Io(std::io::Error::last_os_error()));
    }
    Ok(abi)
}
