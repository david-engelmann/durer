"""Local Lean v4.36.0 Loogle premise retrieval and Lean 4.9 -> v4.36.0 drift remapping."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PremiseEntry:
    """Indexed declaration from Mathlib v4.36.0, FloatLib, LeanCert, or TorchLean."""

    name: str
    module: str
    signature: str
    tags: tuple[str, ...]


_DEFAULT_PREMISES: tuple[PremiseEntry, ...] = (
    PremiseEntry(
        name="LipschitzWith.list_prod",
        module="Mathlib.Topology.MetricSpace.Lipschitz",
        signature="Composite Lipschitz constant over sequential transformer residual blocks",
        tags=("lipschitz", "composition", "residual", "bound"),
    ),
    PremiseEntry(
        name="MeasureTheory.Supermartingale.ae_tendsto",
        module="Mathlib.Probability.Martingale.Convergence",
        signature="Almost-sure convergence of L1-bounded non-negative supermartingales",
        tags=("lyapunov", "supermartingale", "convergence"),
    ),
    PremiseEntry(
        name="FloatLib.Floats.float_decide",
        module="FloatLib",
        signature="Certified packed-integer Binary32/Binary64 kernel decision tactic",
        tags=("float", "binary32", "fp32", "nullspace", "frobenius"),
    ),
    PremiseEntry(
        name="FloatLib.Floats.roundoff",
        module="FloatLib",
        signature="Symbolic forward/backward IEEE-754 dot-product error bound",
        tags=("roundoff", "dot", "binary32", "error"),
    ),
    PremiseEntry(
        name="LeanCert.Tactic.leancert",
        module="LeanCert.Tactic",
        signature="Dyadic/affine interval enclosure for exp/log/tanh/softmax inequalities",
        tags=("softmax", "kl", "exp", "log", "leancert"),
    ),
    PremiseEntry(
        name="TorchLean.Verify.frobeniusDiffIEEE32",
        module="TorchLean.Verify",
        signature="Executable Binary32 linear layer anchor perturbation norm",
        tags=("torchlean", "frobenius", "ieee32", "nullspace"),
    ),
    PremiseEntry(
        name="DurerVerify.SleepConsolidation.sleep_reset_restores_cycle_budget",
        module="DurerVerify.SleepConsolidation",
        signature="Sleep reset <= 0.002 preserves 0.082 asymptotic logit ceiling",
        tags=("sleep", "soap", "lyapunov", "cycle", "budget"),
    ),
    PremiseEntry(
        name="DurerVerify.SleepConsolidation.episodic_never_baked_parametrically",
        module="DurerVerify.SleepConsolidation",
        signature="ADR-0005 episodic payloads route strictly to CAS retrieval",
        tags=("adr0005", "episodic", "cas", "retrieval", "sleep"),
    ),
)

_LEAN49_TO_436_RENAMES: dict[str, str] = {
    "Real.exp_le_one_of_nonpos": "Real.exp_le_one_iff.mpr",
    "norm_num_eval": "norm_num",
    "Nat.sub_eq_zero_iff_le": "Nat.sub_eq_zero_iff_le",
    "MeasureTheory.Submartingale.ae_tendsto_limitProcess": (
        "MeasureTheory.Supermartingale.ae_tendsto"
    ),
}


class LooglePremiseIndex:
    """Premise retriever and Lean 4.9 -> v4.36.0 lemma drift resolver for Goedel-Prover-V2."""

    def __init__(self, entries: tuple[PremiseEntry, ...] = _DEFAULT_PREMISES) -> None:
        self._entries = entries

    def lookup(self, query: str, limit: int = 5) -> list[PremiseEntry]:
        """Rank indexed declarations matching whitespace-tokenized query terms."""
        terms = [t.lower() for t in query.split() if t.strip()]
        if not terms:
            return list(self._entries[:limit])

        scored: list[tuple[int, PremiseEntry]] = []
        for entry in self._entries:
            haystack = " ".join(
                (entry.name.lower(), entry.module.lower(), entry.signature.lower(), *entry.tags)
            )
            score = sum(1 for term in terms if term in haystack)
            if score > 0:
                scored.append((score, entry))
        scored.sort(key=lambda pair: (-pair[0], pair[1].name))
        return [entry for _, entry in scored[:limit]]

    @property
    def legacy_renames(self) -> dict[str, str]:
        """Return a copy of the Lean 4.9 -> v4.36.0 identifier drift table."""
        return dict(_LEAN49_TO_436_RENAMES)

    def remap_legacy_lemma(self, name: str) -> str:
        """Translate Lean 4.9.0-rc1 Mathlib identifiers emitted by Goedel-Prover-V2 to v4.36.0."""
        return _LEAN49_TO_436_RENAMES.get(name, name)
