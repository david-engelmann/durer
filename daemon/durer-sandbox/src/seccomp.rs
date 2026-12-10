use crate::error::SandboxError;

pub const BPF_LD: u16 = 0x00;
pub const BPF_W: u16 = 0x00;
pub const BPF_ABS: u16 = 0x20;
pub const BPF_JMP: u16 = 0x05;
pub const BPF_JEQ: u16 = 0x10;
pub const BPF_K: u16 = 0x00;
pub const BPF_RET: u16 = 0x06;

pub const SECCOMP_RET_KILL_PROCESS: u32 = 0x8000_0000;
pub const SECCOMP_RET_ERRNO: u32 = 0x0005_0000;
pub const SECCOMP_RET_ALLOW: u32 = 0x7fff_0000;

pub const AUDIT_ARCH_X86_64: u32 = 0xC000_003E;
pub const AUDIT_ARCH_AARCH64: u32 = 0xC000_00B7;

/// Classic Linux cBPF `sock_filter` instruction.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BpfInsn {
    pub code: u16,
    pub jt: u8,
    pub jf: u8,
    pub k: u32,
}

impl BpfInsn {
    pub const fn stmt(code: u16, k: u32) -> Self {
        Self {
            code,
            jt: 0,
            jf: 0,
            k,
        }
    }

    pub const fn jump(code: u16, k: u32, jt: u8, jf: u8) -> Self {
        Self { code, jt, jf, k }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetArch {
    X86_64,
    Aarch64,
}

impl TargetArch {
    pub const fn audit_arch(self) -> u32 {
        match self {
            Self::X86_64 => AUDIT_ARCH_X86_64,
            Self::Aarch64 => AUDIT_ARCH_AARCH64,
        }
    }

    pub const fn socket_nr(self) -> u32 {
        match self {
            Self::X86_64 => 41,
            Self::Aarch64 => 198,
        }
    }

    pub const fn blocked_syscalls(self) -> &'static [u32] {
        match self {
            Self::X86_64 => &[
                101, // ptrace
                165, // mount
                166, // umount2
                246, // kexec_load
                272, // unshare
                310, // process_vm_readv
                311, // process_vm_writev
                321, // bpf
                425, // io_uring_setup
                426, // io_uring_enter
                427, // io_uring_register
            ],
            Self::Aarch64 => &[
                39,  // umount2
                40,  // mount
                97,  // unshare
                104, // kexec_load
                117, // ptrace
                270, // process_vm_readv
                271, // process_vm_writev
                280, // bpf
                425, // io_uring_setup
                426, // io_uring_enter
                427, // io_uring_register
            ],
        }
    }
}

/// Blocked socket domains (Zouuup/landrun#43 AF_UNIX + network escape mitigation).
pub const BLOCKED_SOCKET_DOMAINS: &[u32] = &[
    1,  // AF_UNIX
    2,  // AF_INET
    10, // AF_INET6
    16, // AF_NETLINK
    17, // AF_PACKET
];

/// Input layout matching Linux `struct seccomp_data`.
#[derive(Debug, Clone, Copy)]
pub struct SeccompData {
    pub nr: u32,
    pub arch: u32,
    pub ip: u64,
    pub args: [u64; 6],
}

/// Build the Ring-3 seccomp-bpf program blocking kernel surfaces and AF_UNIX/network sockets.
pub fn build_ring3_seccomp_filter(arch: TargetArch) -> Vec<BpfInsn> {
    let blocked = arch.blocked_syscalls();
    let mut insns = Vec::with_capacity(16 + blocked.len() + BLOCKED_SOCKET_DOMAINS.len() * 2);

    // 1. Validate architecture at offset 4 (`seccomp_data.arch`).
    insns.push(BpfInsn::stmt(BPF_LD | BPF_W | BPF_ABS, 4));
    insns.push(BpfInsn::jump(
        BPF_JMP | BPF_JEQ | BPF_K,
        arch.audit_arch(),
        1,
        0,
    ));
    insns.push(BpfInsn::stmt(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS));

    // 2. Load syscall number at offset 0 (`seccomp_data.nr`).
    insns.push(BpfInsn::stmt(BPF_LD | BPF_W | BPF_ABS, 0));

    // 3. Check `socket(domain, type, protocol)` first; if matched, inspect `args[0]` (offset 16).
    let socket_jump_idx = insns.len();
    insns.push(BpfInsn::jump(
        BPF_JMP | BPF_JEQ | BPF_K,
        arch.socket_nr(),
        0,
        0,
    ));

    // 4. Reject dangerous syscalls -> jump to shared EPERM return.
    let mut deny_jumps = Vec::with_capacity(blocked.len());
    for &nr in blocked {
        deny_jumps.push(insns.len());
        insns.push(BpfInsn::jump(BPF_JMP | BPF_JEQ | BPF_K, nr, 0, 0));
    }

    // Allow path when none of the blocked syscalls matched.
    insns.push(BpfInsn::stmt(BPF_RET | BPF_K, SECCOMP_RET_ALLOW));

    // Socket domain inspection block:
    let socket_block_idx = insns.len();
    insns.push(BpfInsn::stmt(BPF_LD | BPF_W | BPF_ABS, 16));
    let mut socket_deny_jumps = Vec::with_capacity(BLOCKED_SOCKET_DOMAINS.len());
    for &domain in BLOCKED_SOCKET_DOMAINS {
        socket_deny_jumps.push(insns.len());
        insns.push(BpfInsn::jump(BPF_JMP | BPF_JEQ | BPF_K, domain, 0, 0));
    }
    insns.push(BpfInsn::stmt(BPF_RET | BPF_K, SECCOMP_RET_ALLOW));

    // Shared EPERM return:
    let deny_idx = insns.len();
    insns.push(BpfInsn::stmt(
        BPF_RET | BPF_K,
        SECCOMP_RET_ERRNO | (libc::EPERM as u32),
    ));

    // Patch relative jump offsets.
    insns[socket_jump_idx].jt = (socket_block_idx - socket_jump_idx - 1) as u8;
    for idx in deny_jumps {
        insns[idx].jt = (deny_idx - idx - 1) as u8;
    }
    for idx in socket_deny_jumps {
        insns[idx].jt = (deny_idx - idx - 1) as u8;
    }

    insns
}

/// Pure-Rust cBPF evaluator for deterministic cross-platform policy verification.
pub fn evaluate_filter(insns: &[BpfInsn], data: SeccompData) -> Result<u32, SandboxError> {
    let mut pc: usize = 0;
    let mut acc: u32 = 0;

    for _step in 0..1024 {
        let insn = insns.get(pc).ok_or_else(|| {
            SandboxError::SeccompInstallFailed("BPF program counter out of bounds".to_string())
        })?;
        match insn.code {
            c if c == (BPF_LD | BPF_W | BPF_ABS) => {
                acc = match insn.k {
                    0 => data.nr,
                    4 => data.arch,
                    16 => data.args[0] as u32,
                    other => {
                        return Err(SandboxError::SeccompInstallFailed(format!(
                            "unsupported BPF offset {other}"
                        )));
                    }
                };
                pc += 1;
            }
            c if c == (BPF_JMP | BPF_JEQ | BPF_K) => {
                let offset = if acc == insn.k { insn.jt } else { insn.jf } as usize;
                pc += 1 + offset;
            }
            c if c == (BPF_RET | BPF_K) => {
                return Ok(insn.k);
            }
            other => {
                return Err(SandboxError::SeccompInstallFailed(format!(
                    "unsupported BPF opcode {other:#x}"
                )));
            }
        }
    }
    Err(SandboxError::SeccompInstallFailed(
        "BPF evaluation exceeded step cap".to_string(),
    ))
}

#[cfg(target_os = "linux")]
pub fn install_ring3_seccomp() -> Result<(), SandboxError> {
    #[repr(C)]
    struct SockFprog {
        len: u16,
        filter: *const BpfInsn,
    }

    #[cfg(target_arch = "x86_64")]
    let arch = TargetArch::X86_64;
    #[cfg(target_arch = "aarch64")]
    let arch = TargetArch::Aarch64;

    let filter = build_ring3_seccomp_filter(arch);
    let prog = SockFprog {
        len: filter.len() as u16,
        filter: filter.as_ptr(),
    };

    let nnp = unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) };
    if nnp != 0 {
        return Err(SandboxError::SeccompInstallFailed(
            std::io::Error::last_os_error().to_string(),
        ));
    }
    let rc = unsafe {
        libc::prctl(
            libc::PR_SET_SECCOMP,
            libc::SECCOMP_MODE_FILTER,
            &prog as *const SockFprog,
        )
    };
    if rc != 0 {
        return Err(SandboxError::SeccompInstallFailed(
            std::io::Error::last_os_error().to_string(),
        ));
    }
    Ok(())
}
