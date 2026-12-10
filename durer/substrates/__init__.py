"""Phase 3 & 5: Multi-timescale weight modification substrates (tau_0 through tau_5)."""

from durer.substrates.codelora_wise import ArrowExpert, ArrowRouter, CoDeLoRAMemory, WISEShardStore
from durer.substrates.evoedit_fp32 import (
    EvoEditFP32Branch,
    SurgicalEditStats,
    simulate_bf16_inplace_merge,
)
from durer.substrates.perceiver_d2l import (
    GeneratedLoRA,
    PerceiverD2LHypernetwork,
    SRWMFastWeight,
)
from durer.substrates.sleep_consolidate import (
    BANNED_PARAMETRIC_KINDS,
    CartridgeArtifact,
    CartridgeStore,
    EpisodicBakingError,
    EpisodicRetrievalIndex,
    RetrievalRecord,
    ipo_preference_loss,
    prompt_pursuit_kl,
    select_best_scol_edit,
)
from durer.substrates.spec_coeval import (
    SpeculativeGovernor,
    eagle3_feature_fuse,
    layerskip_dropout_prob,
    layerskip_train_scale,
)
from durer.substrates.tinylora_svf import (
    MAX_TINYLORA_U,
    SubstrateRoutingError,
    SVFAdapter,
    TinyLoRAAdapter,
    validate_tinylora_regime,
)

__all__ = [
    "ArrowExpert",
    "ArrowRouter",
    "BANNED_PARAMETRIC_KINDS",
    "CartridgeArtifact",
    "CartridgeStore",
    "CoDeLoRAMemory",
    "EpisodicBakingError",
    "EpisodicRetrievalIndex",
    "EvoEditFP32Branch",
    "GeneratedLoRA",
    "MAX_TINYLORA_U",
    "PerceiverD2LHypernetwork",
    "RetrievalRecord",
    "SRWMFastWeight",
    "SVFAdapter",
    "SpeculativeGovernor",
    "SubstrateRoutingError",
    "SurgicalEditStats",
    "TinyLoRAAdapter",
    "WISEShardStore",
    "eagle3_feature_fuse",
    "ipo_preference_loss",
    "layerskip_dropout_prob",
    "layerskip_train_scale",
    "prompt_pursuit_kl",
    "select_best_scol_edit",
    "simulate_bf16_inplace_merge",
    "validate_tinylora_regime",
]
