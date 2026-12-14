"""Live `Self-HPO` + `GSME` H-step/P-step controller backed by Rust `durer._native`."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from durer import _native

ALL_EDIT_SURFACE_NAMES: frozenset[str] = frozenset(
    {
        "system_prompt_template",
        "task_wrapper_prompt",
        "judge_prompt",
        "tool_description",
        "skill",
        "memory",
        "hook_new",
        "hook_modify",
        "tool_new",
        "loop_override",
        "context_override",
        "tool_override",
        "config",
    }
)

DRAFTING_ARMS: tuple[str, ...] = (
    "conservative",
    "aggressive_rewrite",
    "ensemble",
    "tuned_specialist",
    "robust_simple",
)


@dataclass(frozen=True)
class HarnessPatch:
    """Typed harness patch targeting a validated edit surface, pathology, and bandit arm."""

    patch_id: str
    surface: str
    pathology: str
    arm: str
    prompt_suffix: str = ""
    temperature: float | None = None
    max_new_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.surface not in ALL_EDIT_SURFACE_NAMES:
            raise ValueError(f"Unsupported edit surface: {self.surface!r}")
        if self.arm not in DRAFTING_ARMS:
            raise ValueError(f"Unsupported drafting arm: {self.arm!r}")


def default_candidate_patches(
    *,
    base_temperature: float = 1.0,
    base_max_new_tokens: int = 256,
    failure_signatures: list[str] | None = None,
) -> list[HarnessPatch]:
    """Generate deterministic candidate harness patches across `(where x why)` via Rust."""
    raw = _native.default_candidate_patches_json(
        float(base_temperature),
        int(base_max_new_tokens),
        list(failure_signatures or []),
    )
    return [HarnessPatch(**item) for item in json.loads(raw)]


class SelfHPOController:
    """Alternating `Self-HPO` H-step controller backed by compiled Rust bandit & GSME archive."""

    def __init__(
        self,
        *,
        seed: int = 0,
        z_threshold: float = 2.0,
        failure_threshold: float = 0.15,
    ) -> None:
        self.bandit = _native.PyAIDE85Bandit(seed=int(seed))
        self.failure_gate = _native.PyFailureMemoryGate(threshold=float(failure_threshold))
        self.archive = _native.PyGSMEArchive()
        self.z_threshold = float(z_threshold)
        self.incumbent: HarnessPatch | None = None

    def run_h_step(
        self,
        *,
        base_scores: np.ndarray,
        evaluator: Callable[[HarnessPatch], np.ndarray],
        candidates: list[HarnessPatch],
        error_signatures: list[str] | None = None,
        holdout_base_scores: np.ndarray | None = None,
        holdout_evaluator: Callable[[HarnessPatch], np.ndarray] | None = None,
        out_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Evaluate candidate patches, populate `PyGSMEArchive`, and ratify at `z >= 2.0`."""
        base_arr = np.asarray(base_scores, dtype=np.float64)
        if base_arr.ndim != 1 or len(base_arr) < 2:
            raise ValueError("base_scores must be 1D with at least 2 observations")
        if not candidates:
            raise ValueError("candidates must contain at least one HarnessPatch")

        for idx, score in enumerate(base_arr):
            sig = (
                error_signatures[idx]
                if error_signatures is not None and idx < len(error_signatures)
                else f"err_bucket_{idx % 3}"
            )
            self.failure_gate.record_outcome(bool(score >= 0.5), sig)

        active_sigs = list(self.failure_gate.active_signatures())
        failure_memory_active = bool(active_sigs)

        selected_arm, fork_best = self.bandit.select_arm()
        scored_records: list[tuple[float, HarnessPatch, np.ndarray]] = []
        cell_scores: dict[str, float] = {}

        for patch in candidates:
            cand_arr = np.asarray(evaluator(patch), dtype=np.float64)
            if cand_arr.shape != base_arr.shape:
                raise ValueError(
                    f"Patch {patch.patch_id!r} returned shape {cand_arr.shape}, "
                    f"expected {base_arr.shape}"
                )
            mean_gain = float(np.mean(cand_arr - base_arr))
            self.bandit.record(patch.arm, mean_gain)
            self.archive.submit(
                patch.surface,
                patch.pathology,
                patch.patch_id,
                mean_gain,
                {"prompt_suffix": patch.prompt_suffix},
            )
            cell_scores[f"{patch.surface}::{patch.pathology}"] = round(mean_gain, 6)
            scored_records.append((mean_gain, patch, cand_arr))

        best_gain, best_patch, best_cand_arr = max(scored_records, key=lambda rec: rec[0])

        if holdout_evaluator is not None and holdout_base_scores is not None:
            h_base = np.asarray(holdout_base_scores, dtype=np.float64)
            h_cand = np.asarray(holdout_evaluator(best_patch), dtype=np.float64)
            paired_diffs = h_cand - h_base
        else:
            paired_diffs = best_cand_arr - base_arr

        ratified, z_score = _native.ratify_harness_promotion(
            paired_diffs.tolist(),
            self.z_threshold,
            2,
        )
        if ratified:
            self.incumbent = best_patch

        summary: dict[str, Any] = {
            "schema": "durer-self-hpo-v1",
            "selected_arm": selected_arm,
            "fork_global_best": bool(fork_best),
            "ratified": bool(ratified),
            "z_score": round(float(z_score), 6),
            "z_threshold": self.z_threshold,
            "best_mean_gain": round(float(best_gain), 6),
            "best_patch": asdict(best_patch),
            "gsme_cells": len(self.archive),
            "cell_scores": cell_scores,
            "rolling_bug_rate": round(float(self.failure_gate.rolling_bug_rate), 6),
            "failure_memory_active": failure_memory_active,
            "active_signatures": active_sigs,
        }
        if out_path is not None:
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
