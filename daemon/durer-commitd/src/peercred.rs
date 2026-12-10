use std::collections::HashSet;
use std::os::fd::AsRawFd;

use durer::DurerError;
use tokio::net::UnixStream;

/// Transport-agnostic peer identity authenticated by Ring 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PeerIdentity {
    UnixPeer {
        uid: u32,
        gid: u32,
        pid: Option<i32>,
    },
    MtlsSpiffe {
        spiffe_id: String,
        subject_fingerprint: String,
    },
}

/// Policy authorizing Ring-1/Ring-2 callers on `AF_UNIX` or cross-node mTLS.
#[derive(Debug, Clone, Default)]
pub struct PeerAuthPolicy {
    pub allowed_uids: HashSet<u32>,
    pub allowed_spiffe_ids: HashSet<String>,
}

impl PeerAuthPolicy {
    pub fn with_uids(uids: impl IntoIterator<Item = u32>) -> Self {
        Self {
            allowed_uids: uids.into_iter().collect(),
            allowed_spiffe_ids: HashSet::new(),
        }
    }

    pub fn with_spiffe_ids(mut self, ids: impl IntoIterator<Item = String>) -> Self {
        self.allowed_spiffe_ids = ids.into_iter().collect();
        self
    }

    /// Enforce fail-closed peer authorization. Empty allowlist rejects all peers.
    pub fn authorize(&self, peer: &PeerIdentity) -> Result<(), DurerError> {
        match peer {
            PeerIdentity::UnixPeer { uid, .. } => {
                if self.allowed_uids.contains(uid) {
                    Ok(())
                } else {
                    Err(DurerError::UnauthorizedPeer(format!(
                        "unix uid {uid} is not in Ring-0 allowlist"
                    )))
                }
            }
            PeerIdentity::MtlsSpiffe { spiffe_id, .. } => {
                if self.allowed_spiffe_ids.contains(spiffe_id) {
                    Ok(())
                } else {
                    Err(DurerError::UnauthorizedPeer(format!(
                        "SPIFFE ID '{spiffe_id}' is not in Ring-0 allowlist"
                    )))
                }
            }
        }
    }
}

/// Extract OS-authenticated peer credentials from a connected Unix domain stream.
pub fn extract_peer_credentials(stream: &UnixStream) -> Result<PeerIdentity, DurerError> {
    extract_unix_fd_credentials(stream.as_raw_fd())
}

#[cfg(target_os = "linux")]
fn extract_unix_fd_credentials(fd: std::os::fd::RawFd) -> Result<PeerIdentity, DurerError> {
    let mut ucred = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            &mut ucred as *mut libc::ucred as *mut libc::c_void,
            &mut len,
        )
    };
    if rc != 0 {
        return Err(DurerError::Io(std::io::Error::last_os_error()));
    }
    Ok(PeerIdentity::UnixPeer {
        uid: ucred.uid,
        gid: ucred.gid,
        pid: Some(ucred.pid),
    })
}

#[cfg(target_os = "macos")]
fn extract_unix_fd_credentials(fd: std::os::fd::RawFd) -> Result<PeerIdentity, DurerError> {
    const SOL_LOCAL: libc::c_int = 0;
    const LOCAL_PEERPID: libc::c_int = 0x002;

    let mut uid: libc::uid_t = 0;
    let mut gid: libc::gid_t = 0;
    let rc = unsafe { libc::getpeereid(fd, &mut uid, &mut gid) };
    if rc != 0 {
        return Err(DurerError::Io(std::io::Error::last_os_error()));
    }

    let mut pid: libc::pid_t = 0;
    let mut len = std::mem::size_of::<libc::pid_t>() as libc::socklen_t;
    let pid_rc = unsafe {
        libc::getsockopt(
            fd,
            SOL_LOCAL,
            LOCAL_PEERPID,
            &mut pid as *mut libc::pid_t as *mut libc::c_void,
            &mut len,
        )
    };
    let pid_opt = if pid_rc == 0 { Some(pid) } else { None };
    Ok(PeerIdentity::UnixPeer {
        uid,
        gid,
        pid: pid_opt,
    })
}

#[cfg(all(not(target_os = "linux"), not(target_os = "macos")))]
fn extract_unix_fd_credentials(_fd: std::os::fd::RawFd) -> Result<PeerIdentity, DurerError> {
    Err(DurerError::UnauthorizedPeer(
        "SO_PEERCRED unsupported on this OS".to_string(),
    ))
}
