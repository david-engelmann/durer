use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::SandboxError;

/// Resource caps enforced via cgroups v2 (zero swap required for Ring 1 / Ring 3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CgroupLimits {
    pub memory_max_bytes: u64,
    pub swap_max_bytes: u64,
    pub cpu_quota_us: u64,
    pub cpu_period_us: u64,
    pub pids_max: u32,
}

impl Default for CgroupLimits {
    fn default() -> Self {
        Self {
            memory_max_bytes: 4 * 1024 * 1024 * 1024, // 4 GiB
            swap_max_bytes: 0,
            cpu_quota_us: 200_000,
            cpu_period_us: 100_000,
            pids_max: 128,
        }
    }
}

impl CgroupLimits {
    pub fn validate(&self) -> Result<(), SandboxError> {
        if self.swap_max_bytes != 0 {
            return Err(SandboxError::CgroupConfigInvalid(
                "memory.swap.max MUST be 0 for Ring-1/Ring-3 confinement".to_string(),
            ));
        }
        if self.memory_max_bytes == 0
            || self.pids_max == 0
            || self.cpu_quota_us == 0
            || self.cpu_period_us == 0
        {
            return Err(SandboxError::CgroupConfigInvalid(
                "memory, pids, and cpu quota limits must be strictly positive".to_string(),
            ));
        }
        Ok(())
    }

    /// Render `(filename, content)` pairs for cgroups v2 control files.
    pub fn render_cgroup_files(&self) -> Result<[(&'static str, String); 4], SandboxError> {
        self.validate()?;
        Ok([
            ("memory.max", self.memory_max_bytes.to_string()),
            ("memory.swap.max", self.swap_max_bytes.to_string()),
            (
                "cpu.max",
                format!("{} {}", self.cpu_quota_us, self.cpu_period_us),
            ),
            ("pids.max", self.pids_max.to_string()),
        ])
    }

    /// Write cgroups v2 control files into `cgroup_dir` (Linux cgroup v2 hierarchy).
    pub fn apply_to_dir(&self, cgroup_dir: &Path) -> Result<(), SandboxError> {
        let files = self.render_cgroup_files()?;
        std::fs::create_dir_all(cgroup_dir)?;
        for (name, val) in files {
            std::fs::write(cgroup_dir.join(name), format!("{val}\n"))?;
        }
        Ok(())
    }
}
