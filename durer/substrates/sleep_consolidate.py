"""Timescale 4 (`tau_4`): SCoL IPO sleep consolidation, Prompt Pursuit, and Cartridges split."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from durer.sync_plugins._blake3 import blake3_hex

BANNED_PARAMETRIC_KINDS = frozenset(
    {"episodic", "biographical", "commit_hash", "timestamp", "exact_fact"}
)


class EpisodicBakingError(ValueError):
    """Raised when episodic/biographical data is routed to parametric KV Cartridges (ADR-0005)."""


def ipo_preference_loss(
    logp_win: float,
    logp_lose: float,
    ref_logp_win: float,
    ref_logp_lose: float,
    *,
    beta: float = 0.1,
) -> float:
    """Identity Preference Optimization (`L_IPO`) objective for `SCoL` self-edit selection."""
    margin = (logp_win - ref_logp_win) - (logp_lose - ref_logp_lose)
    target = 1.0 / (2.0 * beta)
    return float((margin - target) ** 2)


def select_best_scol_edit(
    task_utilities: np.ndarray,
    forgetting_penalties: np.ndarray,
    *,
    lambda_forget: float = 1.0,
) -> tuple[int, np.ndarray]:
    """Select k* = argmax_k (u_k - lambda_forget * f_k) across K sampled self-edit directives."""
    u = np.asarray(task_utilities, dtype=np.float64)
    f = np.asarray(forgetting_penalties, dtype=np.float64)
    if u.shape != f.shape or u.ndim != 1 or len(u) == 0:
        raise ValueError("task_utilities and forgetting_penalties must be matching 1D arrays")
    rewards = u - lambda_forget * f
    return int(np.argmax(rewards)), rewards.astype(np.float32)


def prompt_pursuit_kl(logits_teacher: np.ndarray, logits_student: np.ndarray) -> float:
    """Compute exact KL(P_teacher || P_student) for Prompt Pursuit baking."""
    lt = np.asarray(logits_teacher, dtype=np.float64)
    ls = np.asarray(logits_student, dtype=np.float64)
    lt = lt - np.max(lt, axis=-1, keepdims=True)
    ls = ls - np.max(ls, axis=-1, keepdims=True)
    log_pt = lt - np.log(np.sum(np.exp(lt), axis=-1, keepdims=True))
    log_ps = ls - np.log(np.sum(np.exp(ls), axis=-1, keepdims=True))
    pt = np.exp(log_pt)
    return float(np.mean(np.sum(pt * (log_pt - log_ps), axis=-1)))


@dataclass(frozen=True)
class CartridgeArtifact:
    """Compact synthetic KV prefix compiled strictly from procedural/schema corpora."""

    corpus_id: str
    content_kind: str
    kv_cache: np.ndarray
    blake3_digest: str


class CartridgeStore:
    """Parametric KV Cartridge store enforcing ADR-0005 ban on episodic/biographical baking."""

    def __init__(self) -> None:
        self._cartridges: dict[str, CartridgeArtifact] = {}

    def compile_cartridge(
        self,
        corpus_id: str,
        *,
        content_kind: str,
        kv_cache: np.ndarray,
    ) -> CartridgeArtifact:
        if content_kind in BANNED_PARAMETRIC_KINDS:
            raise EpisodicBakingError(
                f"Content kind {content_kind!r} MUST use EpisodicRetrievalIndex, "
                "not parametric Cartridge/LoRA baking (ADR-0005)."
            )
        arr = np.asarray(kv_cache, dtype=np.float32)
        digest = blake3_hex(arr.tobytes(order="C"))
        artifact = CartridgeArtifact(
            corpus_id=corpus_id,
            content_kind=content_kind,
            kv_cache=arr,
            blake3_digest=digest,
        )
        self._cartridges[corpus_id] = artifact
        return artifact


@dataclass(frozen=True)
class RetrievalRecord:
    """Exact non-parametric content-addressed episodic/biographical record."""

    record_id: str
    content_kind: str
    text: str
    blake3_digest: str


class EpisodicRetrievalIndex:
    """Content-addressed non-parametric store for exact facts, timestamps, and commit hashes."""

    def __init__(self) -> None:
        self._records: dict[str, RetrievalRecord] = {}

    def put(self, record_id: str, *, content_kind: str, text: str) -> RetrievalRecord:
        digest = blake3_hex(text.encode("utf-8"))
        rec = RetrievalRecord(
            record_id=record_id,
            content_kind=content_kind,
            text=text,
            blake3_digest=digest,
        )
        self._records[record_id] = rec
        return rec

    def query(self, keyword: str) -> list[RetrievalRecord]:
        q = keyword.lower()
        return [rec for rec in self._records.values() if q in rec.text.lower()]
