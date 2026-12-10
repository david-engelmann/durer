use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Bubblewrap invocation spec enforcing unshared PID/net/IPC namespaces and parent death signal.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BwrapCommandSpec {
    pub ro_binds: Vec<(PathBuf, PathBuf)>,
    pub rw_binds: Vec<(PathBuf, PathBuf)>,
    pub chdir: PathBuf,
    pub command: Vec<String>,
}

impl BwrapCommandSpec {
    pub fn build_args(&self) -> Vec<String> {
        let mut args = vec![
            "--unshare-pid".to_string(),
            "--unshare-net".to_string(),
            "--unshare-ipc".to_string(),
            "--new-session".to_string(),
            "--die-with-parent".to_string(),
            "--clearenv".to_string(),
            "--proc".to_string(),
            "/proc".to_string(),
            "--dev".to_string(),
            "/dev".to_string(),
            "--tmpfs".to_string(),
            "/tmp".to_string(),
        ];

        for (src, dst) in &self.ro_binds {
            args.push("--ro-bind".to_string());
            args.push(src.display().to_string());
            args.push(dst.display().to_string());
        }
        for (src, dst) in &self.rw_binds {
            args.push("--bind".to_string());
            args.push(src.display().to_string());
            args.push(dst.display().to_string());
        }

        args.push("--chdir".to_string());
        args.push(self.chdir.display().to_string());
        args.push("--".to_string());
        args.extend(self.command.iter().cloned());
        args
    }
}

/// Firecracker microVM config emitted for untrusted native C++/CUDA compilation tasks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FirecrackerConfig {
    pub vcpu_count: u8,
    pub mem_size_mib: u32,
    pub kernel_image_path: PathBuf,
    pub rootfs_path: PathBuf,
    pub network_enabled: bool,
}

impl FirecrackerConfig {
    pub fn render_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(&serde_json::json!({
            "machine-config": {
                "vcpu_count": self.vcpu_count,
                "mem_size_mib": self.mem_size_mib,
                "smt": false
            },
            "boot-source": {
                "kernel_image_path": self.kernel_image_path,
                "boot_args": "console=ttyS0 reboot=k panic=1 pci=off"
            },
            "drives": [
                {
                    "drive_id": "rootfs",
                    "path_on_host": self.rootfs_path,
                    "is_root_device": true,
                    "is_read_only": true
                }
            ],
            "network-interfaces": if self.network_enabled {
                serde_json::json!([{"iface_id": "eth0"}])
            } else {
                serde_json::json!([])
            }
        }))
    }
}
