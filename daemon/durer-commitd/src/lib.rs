//! Ring-0 commit supervisor daemon (`durer-commitd`) enforcing `SO_PEERCRED` / mTLS peer auth,
//! dual-witness verification, and transactional `vLLM` `/pause` → sync / rollback → `/resume`.

pub mod mock_vllm;
pub mod peercred;
pub mod server;
pub mod vllm_tx;
