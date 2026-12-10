"""Phase 4: Stackelberg PVG, AZR/STP self-play, anchored Meta-Rewarding, and MechEval."""

from durer.meta_eval.azr_stp_selfplay import (
    MIN_ANCHOR_RATIO,
    AnchorFloorViolation,
    AnchorMixBuffer,
    ProvenanceSample,
    azr_proposer_reward,
    stp_wasserstein_select,
    trr_plus_plus_advantage,
)
from durer.meta_eval.mech_diff import (
    DeltaCrosscoderResult,
    MechEvalWitnessSigner,
    batch_topk_delta_crosscoder,
    clt_qk_attribution,
    eap_ig_circuit_check,
    fisher_rao_igs_norm,
    svd_contrastive_audit,
)
from durer.meta_eval.meta_rewarding import (
    CalibrationCheckResult,
    DebiasedBattleMatrix,
    check_calibration_and_saturation,
)
from durer.meta_eval.pvg_stackelberg import (
    PVGRoundMetrics,
    bradley_terry_verifier_loss,
    goodhart_adversary_reward,
    signed_relative_convincingness,
    summarize_pvg_round,
)

__all__ = [
    "AnchorFloorViolation",
    "AnchorMixBuffer",
    "CalibrationCheckResult",
    "DebiasedBattleMatrix",
    "DeltaCrosscoderResult",
    "MIN_ANCHOR_RATIO",
    "MechEvalWitnessSigner",
    "PVGRoundMetrics",
    "ProvenanceSample",
    "azr_proposer_reward",
    "batch_topk_delta_crosscoder",
    "bradley_terry_verifier_loss",
    "check_calibration_and_saturation",
    "clt_qk_attribution",
    "eap_ig_circuit_check",
    "fisher_rao_igs_norm",
    "goodhart_adversary_reward",
    "signed_relative_convincingness",
    "stp_wasserstein_select",
    "summarize_pvg_round",
    "svd_contrastive_audit",
    "trr_plus_plus_advantage",
]
