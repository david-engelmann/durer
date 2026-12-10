"""Phase 2: Lean 4.36.0 paranoid static gate, Loogle premise index, and Pantograph MCTS."""

from durer.prover_agent.lsp_mcp_loogle import LooglePremiseIndex, PremiseEntry
from durer.prover_agent.pantograph_mcts import (
    LeanTacticEnv,
    PantographMCTS,
    ProofSearchResult,
    ProverBackend,
)
from durer.prover_agent.static_gate import (
    BINARY32_UNIT_ROUNDOFF,
    MAX_LEAN_TOKENS,
    PERMITTED_AXIOMS,
    REQUIRED_KERNELS,
    CommitEnvelopeCert,
    StaticAuditResult,
    audit_comparator_config,
    audit_solution_source,
    verify_commit_envelope_numerics,
    verify_lossless_rejection_sampling,
)

__all__ = [
    "BINARY32_UNIT_ROUNDOFF",
    "CommitEnvelopeCert",
    "LeanTacticEnv",
    "LooglePremiseIndex",
    "MAX_LEAN_TOKENS",
    "PERMITTED_AXIOMS",
    "PantographMCTS",
    "PremiseEntry",
    "ProofSearchResult",
    "ProverBackend",
    "REQUIRED_KERNELS",
    "StaticAuditResult",
    "audit_comparator_config",
    "audit_solution_source",
    "verify_commit_envelope_numerics",
    "verify_lossless_rejection_sampling",
]
