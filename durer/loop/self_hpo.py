"""Live `Self-HPO` + `GSME` H-step/P-step harness co-evolution controller (`PR-029`)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from durer.harness.micro_harness import (
    ALL_EDIT_SURFACE_NAMES,
    DRAFTING_ARMS,
    AIDE85Bandit,
    FailureMemoryGate,
    GSMEArchive,
    GSMECell,
    ratify_harness_promotion,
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
    """Generate deterministic candidate harness patches across `(where x why)` cells."""
    sig_note = ""
    if failure_signatures:
        top_sigs = "; ".join(s.strip() for s in failure_signatures[:3] if s.strip())
        if top_sigs:
            sig_note = f" Avoid recurring failure modes: {top_sigs}."

    return [
        HarnessPatch(
            patch_id="patch_verify_wrapper",
            surface="task_wrapper_prompt",
            pathology="careless-verification",
            arm="conservative",
            prompt_suffix=(
                "Double-check constraints, edge cases, and exact output formatting." + sig_note
            ),
            temperature=max(0.2, round(base_temperature * 0.9, 3)),
            max_new_tokens=base_max_new_tokens,
        ),
        HarnessPatch(
            patch_id="patch_concise_budget",
            surface="config",
            pathology="thinking-runaway",
            arm="robust_simple",
            prompt_suffix="Keep reasoning concise and emit the final block cleanly." + sig_note,
            temperature=max(0.2, round(base_temperature * 0.8, 3)),
            max_new_tokens=max(128, min(base_max_new_tokens, 320)),
        ),
        HarnessPatch(
            patch_id="patch_direct_engage",
            surface="system_prompt_template",
            pathology="empty-engagement",
            arm="tuned_specialist",
            prompt_suffix=(
                "Always attempt a concrete solution and verify final answer syntax." + sig_note
            ),
            temperature=min(1.3, round(base_temperature * 1.05, 3)),
            max_new_tokens=base_max_new_tokens,
        ),
    ]


class SelfHPOController:
    """Alternating `Self-HPO` H-step controller backed by `AIDE85Bandit` and `GSMEArchive`."""

    def __init__(
        self,
        *,
        seed: int = 0,
        z_threshold: float = 2.0,
        failure_threshold: float = 0.15,
    ) -> None:
        self.bandit = AIDE85Bandit(seed=seed)
        self.failure_gate = FailureMemoryGate(threshold=failure_threshold)
        self.archive = GSMEArchive()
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
        """Evaluate candidate patches, populate `GSMEArchive`, and ratify at `z >= 2.0`."""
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
            self.failure_gate.record_outcome(passed=bool(score >= 0.5), error_signature=sig)

        active_sigs = self.failure_gate.active_signatures()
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
            cell = GSMECell(
                where_surface=patch.surface,
                why_pathology=patch.pathology,
                patch_id=patch.patch_id,
                private_score=mean_gain,
                payload={"prompt_suffix": patch.prompt_suffix},
            )
            self.archive.submit(cell)
            cell_scores[f"{patch.surface}::{patch.pathology}"] = round(mean_gain, 6)
            scored_records.append((mean_gain, patch, cand_arr))

        best_gain, best_patch, best_cand_arr = max(scored_records, key=lambda rec: rec[0])

        if holdout_evaluator is not None and holdout_base_scores is not None:
            h_base = np.asarray(holdout_base_scores, dtype=np.float64)
            h_cand = np.asarray(holdout_evaluator(best_patch), dtype=np.float64)
            paired_diffs = h_cand - h_base
        else:
            paired_diffs = best_cand_arr - base_arr

        ratified, z_score = ratify_harness_promotion(
            paired_diffs,
            z_threshold=self.z_threshold,
            min_n=2,
        )
        if ratified:
            self.incumbent = best_patch

        summary: dict[str, Any] = {
            "schema": "durer-self-hpo-v1",
            "selected_arm": selected_arm,
            "fork_global_best": fork_best,
            "ratified": bool(ratified),
            "z_score": round(float(z_score), 6),
            "z_threshold": self.z_threshold,
            "best_mean_gain": round(float(best_gain), 6),
            "best_patch": asdict(best_patch),
            "gsme_cells": len(self.archive),
            "cell_scores": cell_scores,
            "rolling_bug_rate": round(self.failure_gate.rolling_bug_rate, 6),
            "failure_memory_active": failure_memory_active,
            "active_signatures": active_sigs,
        }
        if out_path is not None:
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
