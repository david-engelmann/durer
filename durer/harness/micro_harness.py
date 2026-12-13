"""Ring-3 self-modifiable micro-harness: AIDE_85 UCB1/softmax, failure gate, GSME 2-sigma."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

# 4 levers across 13 operational edit surfaces (OpenEvolve EVOLVE-BLOCK standard).
EDIT_SURFACES: dict[str, tuple[str, ...]] = {
    "Prompt": (
        "system_prompt_template",
        "task_wrapper_prompt",
        "judge_prompt",
        "tool_description",
    ),
    "Knowledge": ("skill", "memory"),
    "Runtime": (
        "hook_new",
        "hook_modify",
        "tool_new",
        "loop_override",
        "context_override",
        "tool_override",
    ),
    "Config": ("config",),
}

ALL_EDIT_SURFACE_NAMES: frozenset[str] = frozenset(
    surface for surfaces in EDIT_SURFACES.values() for surface in surfaces
)

DRAFTING_ARMS: tuple[str, ...] = (
    "conservative",
    "aggressive_rewrite",
    "ensemble",
    "tuned_specialist",
    "robust_simple",
)


def validate_evolve_blocks(source: str) -> tuple[bool, int]:
    """Verify balanced EVOLVE-BLOCK-START / EVOLVE-BLOCK-END markers in harness code."""
    starts = len(re.findall(r"EVOLVE-BLOCK-START", source))
    ends = len(re.findall(r"EVOLVE-BLOCK-END", source))
    return (starts > 0 and starts == ends), starts


class AIDE85Bandit:
    """5-arm strategy bandit: 70% UCB1 / 30% softmax selection with 5-step global-best fork."""

    def __init__(self, *, ucb_prob: float = 0.70, c_ucb: float = 1.4, seed: int = 0) -> None:
        self.ucb_prob = ucb_prob
        self.c_ucb = c_ucb
        self._rng = np.random.default_rng(seed)
        self.counts: dict[str, int] = {arm: 0 for arm in DRAFTING_ARMS}
        self.best_scores: dict[str, float] = {arm: 0.0 for arm in DRAFTING_ARMS}
        self.step_count = 0

    def record(self, arm: str, score: float) -> None:
        if arm not in self.counts:
            raise KeyError(f"Unknown drafting arm: {arm!r}")
        self.counts[arm] += 1
        self.best_scores[arm] = max(self.best_scores[arm], float(score))
        self.step_count += 1

    def select_arm(self) -> tuple[str, bool]:
        """Return `(selected_arm, should_fork_global_best)`."""
        fork_best = self.step_count > 0 and (self.step_count % 5 == 0)
        for arm in DRAFTING_ARMS:
            if self.counts[arm] == 0:
                return arm, fork_best

        total = sum(self.counts.values())
        if float(self._rng.random()) < self.ucb_prob:
            ucb_vals = {
                arm: self.best_scores[arm]
                + self.c_ucb * math.sqrt(math.log(float(total)) / float(self.counts[arm]))
                for arm in DRAFTING_ARMS
            }
            chosen = max(DRAFTING_ARMS, key=lambda a: ucb_vals[a])
            return chosen, fork_best

        scores = np.array([self.best_scores[a] for a in DRAFTING_ARMS], dtype=np.float64)
        shifted = scores - np.max(scores)
        probs = np.exp(shifted)
        probs = probs / float(np.sum(probs))
        idx = int(self._rng.choice(len(DRAFTING_ARMS), p=probs))
        return DRAFTING_ARMS[idx], fork_best


class FailureMemoryGate:
    """Conditional failure memory: dormant below 15% rolling bug rate; caps at 3 signatures."""

    def __init__(self, *, threshold: float = 0.15, max_signatures: int = 3) -> None:
        self.threshold = threshold
        self.max_signatures = max_signatures
        self._outcomes: list[bool] = []
        self._signatures: list[str] = []

    def record_outcome(self, *, passed: bool, error_signature: str | None = None) -> None:
        self._outcomes.append(passed)
        if not passed and error_signature:
            norm = error_signature.strip()
            if norm and norm not in self._signatures:
                self._signatures.append(norm)

    @property
    def rolling_bug_rate(self) -> float:
        if not self._outcomes:
            return 0.0
        failures = sum(1 for ok in self._outcomes if not ok)
        return failures / len(self._outcomes)

    def active_signatures(self) -> list[str]:
        """Return up to 3 deduplicated trailing error signatures iff bug rate >= 15%."""
        if self.rolling_bug_rate < self.threshold:
            return []
        return list(self._signatures[-self.max_signatures :])


@dataclass(frozen=True)
class GSMECell:
    """Elite candidate patch indexed by `(where_surface, why_pathology)`."""

    where_surface: str
    why_pathology: str
    patch_id: str
    private_score: float
    payload: dict[str, str] = field(default_factory=dict)


class ZeroVarianceError(ValueError):
    """Raised when all paired differences are equal and nonzero (std == 0)."""


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value under Binomial(b + c, 0.5)."""
    if b < 0 or c < 0:
        raise ValueError("Discordant counts b and c must be non-negative")
    n = b + c
    if n == 0 or b == c:
        return 1.0
    k = min(b, c)
    if n <= 1000:
        tail = math.ldexp(float(sum(math.comb(n, i) for i in range(k + 1))), -n)
    else:
        log_half_n = -float(n) * math.log(2.0)
        lgamma_n1 = math.lgamma(n + 1)
        tail = sum(
            math.exp(lgamma_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n)
            for i in range(k + 1)
        )
    return min(1.0, max(0.0, 2.0 * tail))


def paired_z_score(diffs: np.ndarray) -> float:
    """Compute paired z-statistic mean(Delta) / (s_Delta / sqrt(T))."""
    d = np.asarray(diffs, dtype=np.float64)
    if d.ndim != 1 or len(d) < 2:
        raise ValueError("diffs must be 1D with at least 2 paired task observations")
    std = float(np.std(d, ddof=1))
    mean = float(np.mean(d))
    if std < 1e-12:
        if abs(mean) < 1e-12:
            return 0.0
        raise ZeroVarianceError(
            "All paired differences are identical and nonzero; standard error is zero"
        )
    return mean / (std / math.sqrt(float(len(d))))


def ratify_harness_promotion(
    paired_private_diffs: np.ndarray,
    *,
    z_threshold: float = 2.0,
    min_n: int = 2,
) -> tuple[bool, float]:
    """Ratify Ring-1 harness incumbent promotion only when paired z >= 2.0 (2-sigma gate)."""
    d = np.asarray(paired_private_diffs, dtype=np.float64)
    if d.ndim != 1 or len(d) < min_n:
        return False, 0.0
    try:
        z = paired_z_score(d)
    except ZeroVarianceError:
        return False, 0.0
    return math.isfinite(z) and z >= z_threshold, z


def ratify_meta_editor_ignition(
    seed_paired_diffs: np.ndarray,
    *,
    min_seeds: int = 5,
    z_threshold: float = 2.5,
) -> tuple[bool, float]:
    """Gate self-promotion into the outer meta-editor role at 5-seed paired 2.5-sigma."""
    d = np.asarray(seed_paired_diffs, dtype=np.float64)
    if d.shape[0] < min_seeds:
        return False, 0.0
    z = paired_z_score(d)
    return z >= z_threshold, z


class GSMEArchive:
    """2D `(where x why)` Quality-Diversity Archive supporting cross-cell recombination."""

    def __init__(self) -> None:
        self._cells: dict[tuple[str, str], GSMECell] = {}

    def submit(self, cell: GSMECell) -> bool:
        if cell.where_surface not in ALL_EDIT_SURFACE_NAMES:
            raise ValueError(f"Invalid edit surface: {cell.where_surface!r}")
        key = (cell.where_surface, cell.why_pathology)
        existing = self._cells.get(key)
        if existing is None or cell.private_score > existing.private_score:
            self._cells[key] = cell
            return True
        return False

    def recombine(
        self,
        key_a: tuple[str, str],
        key_b: tuple[str, str],
    ) -> dict[str, str]:
        """Merge orthogonal payloads across two archive cells."""
        cell_a = self._cells[key_a]
        cell_b = self._cells[key_b]
        merged = dict(cell_a.payload)
        merged.update(cell_b.payload)
        return merged

    def __len__(self) -> int:
        return len(self._cells)
