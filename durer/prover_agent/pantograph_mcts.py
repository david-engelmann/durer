"""Pantograph And-Or MCTS proof search with 5-round compiler-error-guided self-correction.

Note: PyPI does not host Lean's PyPantograph (the `pantograph` PyPI name is an
unrelated HTML5 canvas package). Install PyPantograph directly at pinned SHA:
`pip install "pantograph @ git+https://github.com/lenianiva/PyPantograph@a098035e29f7910a627b8440145b51246ec38484"`.
"""

from __future__ import annotations

import json
import re
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from durer.prover_agent.lsp_mcp_loogle import LooglePremiseIndex
from durer.prover_agent.static_gate import audit_solution_source

_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_LEAN_FENCE_RE = re.compile(r"```(?:lean4?|lean)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def strip_think_tags(text: str) -> str:
    """Remove Qwen3 / Goedel-Prover-V2 `<think>...</think>` reasoning preamble."""
    matches = list(_THINK_CLOSE_RE.finditer(text))
    if matches:
        return text[matches[-1].end() :].strip()
    return text.strip()


def extract_lean_code_block(text: str) -> str:
    """Extract the Lean proof body from a fenced code block after stripping think tags."""
    cleaned = strip_think_tags(text)
    match = _LEAN_FENCE_RE.search(cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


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
        for old_name, new_name in self.loogle.legacy_renames.items():
            if old_name != new_name and old_name in out:
                out = out.replace(old_name, new_name)
        return out


class GoedelProverV2OpenAIBackend:
    """ProverBackend querying a Goedel-Prover-V2-8B/32B OpenAI-compatible HTTP endpoint."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "Goedel-LM/Goedel-Prover-V2-8B",
        api_key: str | None = None,
        timeout_s: float = 30.0,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        post_fn: Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]
        | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = float(timeout_s)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self._post_fn = post_fn

    def _default_post(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: float,
    ) -> dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def propose_tactics(
        self,
        goal: str,
        premises: list[str],
        compiler_feedback: str | None,
    ) -> list[str]:
        """Request candidate Lean 4 proof scripts and strip reasoning preambles."""
        premise_lines = "\n".join(f"- {p}" for p in premises) if premises else "- (none)"
        feedback_block = f"\nCompiler feedback:\n{compiler_feedback}\n" if compiler_feedback else ""
        prompt = (
            "Synthesize a Lean v4.36.0 proof tactic sequence using only propext, "
            "Quot.sound, and Classical.choice (no sorry, no native_decide, no Nat.sub).\n"
            f"Goal:\n{goal}\n"
            f"Available Loogle premises:\n{premise_lines}\n"
            f"{feedback_block}"
            "Return the Lean code inside a ```lean code fence."
        )
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        post = self._post_fn or self._default_post
        response = post(
            f"{self.base_url}/chat/completions",
            payload,
            headers,
            self.timeout_s,
        )
        choices = response.get("choices") or []
        scripts: list[str] = []
        for choice in choices:
            msg = choice.get("message") or {}
            content = str(msg.get("content") or choice.get("text") or "")
            extracted = extract_lean_code_block(content)
            if extracted:
                scripts.append(extracted)
        return scripts
