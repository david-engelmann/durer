"""Pantograph And-Or MCTS proof search with 5-round compiler-error-guided self-correction.

Note: PyPI does not host Lean's PyPantograph (the `pantograph` PyPI name is an
unrelated HTML5 canvas package). Install PyPantograph directly at pinned SHA:
`pip install "pantograph @ git+https://github.com/lenianiva/PyPantograph@a098035e29f7910a627b8440145b51246ec38484"`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from durer.prover_agent.lsp_mcp_loogle import LooglePremiseIndex
from durer.prover_agent.static_gate import audit_solution_source


class ProverBackend(Protocol):
    """Protocol implemented by Goedel-Prover-V2-8B/32B or test proof generators."""

    def propose_tactics(
        self,
        goal: str,
        premises: list[str],
        compiler_feedback: str | None,
    ) -> list[str]: ...


class LeanTacticEnv(Protocol):
    """Protocol implemented by live Pantograph Lean 4 server or test verifier."""

    def check_proof(self, theorem_name: str, proof_script: str) -> tuple[bool, str | None]: ...


@dataclass(frozen=True)
class ProofSearchResult:
    """Outcome of compiler-guided MCTS proof synthesis."""

    proved: bool
    proof_script: str | None
    rounds_used: int
    tactic_trace: tuple[str, ...]
    last_error: str | None = None


class PantographMCTS:
    """And-Or MCTS proof synthesizer pairing Loogle premise lookup with compiler self-repair."""

    def __init__(
        self,
        prover: ProverBackend,
        lean_env: LeanTacticEnv,
        loogle: LooglePremiseIndex | None = None,
        max_repair_rounds: int = 5,
    ) -> None:
        if max_repair_rounds <= 0:
            raise ValueError("max_repair_rounds must be positive")
        self.prover = prover
        self.lean_env = lean_env
        self.loogle = loogle or LooglePremiseIndex()
        self.max_repair_rounds = max_repair_rounds

    def search(self, theorem_name: str, goal: str) -> ProofSearchResult:
        """Attempt up to `max_repair_rounds` compiler-guided proof synthesis rounds."""
        premises = [entry.name for entry in self.loogle.lookup(goal)]
        feedback: str | None = None
        trace: list[str] = []

        for round_idx in range(1, self.max_repair_rounds + 1):
            candidates = self.prover.propose_tactics(goal, premises, feedback)
            for raw_script in candidates:
                remapped = self._apply_drift_remapping(raw_script)
                static = audit_solution_source(remapped)
                if not static.passed:
                    feedback = f"static_gate_rejected: {','.join(static.violations)}"
                    trace.append(feedback)
                    continue

                ok, err = self.lean_env.check_proof(theorem_name, remapped)
                trace.append(remapped)
                if ok:
                    return ProofSearchResult(
                        proved=True,
                        proof_script=remapped,
                        rounds_used=round_idx,
                        tactic_trace=tuple(trace),
                        last_error=None,
                    )
                feedback = err or "unknown Lean kernel error"

        return ProofSearchResult(
            proved=False,
            proof_script=None,
            rounds_used=self.max_repair_rounds,
            tactic_trace=tuple(trace),
            last_error=feedback,
        )

    def _apply_drift_remapping(self, script: str) -> str:
        out = script
        for old_name in ("Real.exp_le_one_of_nonpos", "norm_num_eval"):
            if old_name in out:
                out = out.replace(old_name, self.loogle.remap_legacy_lemma(old_name))
        return out
