"""Phase 4: White-box mechanistic weight and circuit diffing."""

from durer.meta_eval.mech_diff.auditor import (
    DeltaCrosscoderResult,
    MechEvalWitnessSigner,
    batch_topk_delta_crosscoder,
    clt_qk_attribution,
    eap_ig_circuit_check,
    fisher_rao_igs_norm,
    svd_contrastive_audit,
)

__all__ = [
    "DeltaCrosscoderResult",
    "MechEvalWitnessSigner",
    "batch_topk_delta_crosscoder",
    "clt_qk_attribution",
    "eap_ig_circuit_check",
    "fisher_rao_igs_norm",
    "svd_contrastive_audit",
]
