"""`trialproof-run-v1` benchmark record builder (`durer trialproof-export`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

TRIALPROOF_SCHEMA = "trialproof-run-v1"
VALID_TRIALPROOF_REGIMES: tuple[str, ...] = ("rlvr", "sft", "hybrid")
VALID_TRIALPROOF_TRACKS: tuple[str, ...] = ("open-v1", "standard-v1")


def default_grader_version(task_name: str) -> str | None:
    """Return canonical grader_version identifier for exported trialproof records (#28)."""
    t = task_name.strip().lower()
    if t == "tpl1_novel_dsl":
        return "tpl1-strict-v2"
    if t == "tpl1_novel_dsl_v2":
        return "tpl1-v2"
    if t.startswith("text2sql") or "spider" in t:
        return "text2sql-sqlite-v1"
    return None


def build_trialproof_record(
    *,
    base_summary: dict[str, Any],
    cand_summary: dict[str, Any],
    promotion: dict[str, Any] | None = None,
    drift: dict[str, Any] | None = None,
    retention: dict[str, dict[str, Any]] | None = None,
    receipt: dict[str, Any] | None = None,
    ref_summary: dict[str, Any] | None = None,
    suite: str = "suite-v1",
    run_id: str | None = None,
    framework: str | None = "durer",
    model_variant: str | None = None,
    params_b: float | None = None,
    license_id: str | None = None,
    region: str | None = None,
    lab: str | None = None,
    tier_class: str | None = None,
    regime: str | None = None,
    track: str | None = None,
    grader_version: str | None = None,
    pre_rl_headroom: dict[str, Any] | None = None,
    lr_bandwidth: dict[str, Any] | None = None,
    compounding_curve: list[dict[str, Any]] | None = None,
    schlieren_diff: dict[str, Any] | None = None,
    quantization_fidelity: dict[str, Any] | None = None,
    provenance_url: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Compute all `trialproof-run-v1` malleability and refinability axes deterministically."""
    if regime is not None and regime not in VALID_TRIALPROOF_REGIMES:
        expected = ", ".join(VALID_TRIALPROOF_REGIMES)
        raise ValueError(f"Invalid trialproof regime {regime!r}; expected one of {expected}")
    if track is not None and track not in VALID_TRIALPROOF_TRACKS:
        expected = ", ".join(VALID_TRIALPROOF_TRACKS)
        raise ValueError(f"Invalid trialproof track {track!r}; expected one of {expected}")
    base_acc = float(base_summary["accuracy"])
    cand_acc = float(cand_summary["accuracy"])
    delta_pts = (cand_acc - base_acc) * 100.0
    headroom = max(1.0 - base_acc, 1e-9)
    err_ratio = (cand_acc - base_acc) / headroom

    tv_vs_base = (
        float(drift["tv_vs_base"]) if drift and drift.get("tv_vs_base") is not None else None
    )
    kl_vs_base = (
        float(drift["kl_vs_base"]) if drift and drift.get("kl_vs_base") is not None else None
    )
    pinsker = math.sqrt(max(kl_vs_base, 0.0) / 2.0) if kl_vs_base is not None else None
    malleability = (delta_pts / tv_vs_base) if (tv_vs_base and tv_vs_base > 0.0) else None
    pinsker_looseness = (
        (pinsker / tv_vs_base)
        if (pinsker is not None and tv_vs_base and tv_vs_base > 0.0)
        else None
    )

    task_name = str(cand_summary.get("task") or base_summary.get("task") or "unknown")
    resolved_grader = (
        grader_version
        or default_grader_version(task_name)
        or cand_summary.get("grader_version")
        or base_summary.get("grader_version")
    )
    record: dict[str, Any] = {
        "schema": TRIALPROOF_SCHEMA,
        "suite": suite,
        "model": str(cand_summary.get("model") or base_summary.get("model") or "unknown"),
        "task": task_name,
        "split": str(cand_summary.get("split") or "test"),
        "n": int(cand_summary.get("n") or base_summary.get("n") or 0),
        "manifest_sha256": cand_summary.get("manifest_sha256")
        or base_summary.get("manifest_sha256"),
        "base_accuracy": round(base_acc, 6),
        "cand_accuracy": round(cand_acc, 6),
        "delta_pts": round(delta_pts, 4),
        "error_reduction_ratio": round(err_ratio, 6),
        "tv_vs_base": round(tv_vs_base, 6) if tv_vs_base is not None else None,
        "kl_vs_base": round(kl_vs_base, 6) if kl_vs_base is not None else None,
        "malleability_per_tv": round(malleability, 4) if malleability is not None else None,
        "pinsker_looseness_x": (
            round(pinsker_looseness, 3) if pinsker_looseness is not None else None
        ),
        "base_tokens_per_s": base_summary.get("tokens_per_s"),
        "cand_tokens_per_s": cand_summary.get("tokens_per_s"),
        "repair_turns": int(cand_summary.get("repair_turns") or 0),
        "vote_n": int(cand_summary.get("vote_n") or 1),
    }
    if cand_summary.get("truncated_frac") is not None:
        record["truncated_frac"] = round(float(cand_summary["truncated_frac"]), 6)
    if resolved_grader is not None:
        record["grader_version"] = str(resolved_grader)

    if promotion is not None:
        record["paired_stats"] = {
            "z": promotion.get("z"),
            "mcnemar_p": promotion.get("mcnemar_p"),
            "e_value": promotion.get("e_value"),
            "discordant_gain": promotion.get("discordant_gain"),
            "discordant_loss": promotion.get("discordant_loss"),
            "promote": bool(promotion.get("promote", False)),
        }
    if ref_summary is not None:
        ref_acc = float(ref_summary["accuracy"])
        gap = max(ref_acc - base_acc, 1e-9)
        record["reference_model"] = {
            "model": str(ref_summary.get("model", "unknown")),
            "accuracy": round(ref_acc, 6),
            "tokens_per_s": ref_summary.get("tokens_per_s"),
            "gap_closed_frac": round((cand_acc - base_acc) / gap, 4),
        }
    if retention:
        record["retention"] = retention
    if receipt is not None:
        record["receipt"] = {
            "adapter_id": receipt.get("adapter_id"),
            "artifact_digest_hex": receipt.get("artifact_digest_hex"),
            "merkle_root_hex": receipt.get("merkle_root_hex"),
            "ring0_pubkey_hex": receipt.get("ring0_pubkey_hex"),
            "ring0_signature_hex": receipt.get("ring0_signature_hex"),
        }

    for key, val in [
        ("run_id", run_id),
        ("framework", framework),
        ("model_variant", model_variant),
        ("params_b", params_b),
        ("license", license_id),
        ("region", region),
        ("lab", lab),
        ("tier_class", tier_class),
        ("regime", regime),
        ("track", track),
        ("pre_rl_headroom", pre_rl_headroom),
        ("lr_bandwidth", lr_bandwidth),
        ("compounding_curve", compounding_curve),
        ("schlieren_diff", schlieren_diff),
        ("quantization_fidelity", quantization_fidelity),
        ("provenance_url", provenance_url),
        ("notes", notes),
    ]:
        if val is not None:
            record[key] = val
    return record


def export_trialproof_record(
    *,
    base_summary_path: str | Path,
    cand_summary_path: str | Path,
    out_path: str | Path,
    promotion_path: str | Path | None = None,
    drift_path: str | Path | None = None,
    receipt_path: str | Path | None = None,
    ref_summary_path: str | Path | None = None,
    retention_path: str | Path | None = None,
    headroom_path: str | Path | None = None,
    lr_bandwidth_path: str | Path | None = None,
    suite: str = "suite-v1",
    run_id: str | None = None,
    region: str | None = None,
    lab: str | None = None,
    tier_class: str | None = None,
    regime: str | None = None,
    track: str | None = None,
    grader_version: str | None = None,
    model_variant: str | None = None,
    params_b: float | None = None,
    license_id: str | None = None,
) -> dict[str, Any]:
    """Load Durer JSON artifacts and write a canonical `trialproof-run-v1` record."""

    def _load(p: str | Path | None) -> dict[str, Any] | None:
        if p is None:
            return None
        return dict(json.loads(Path(p).read_text(encoding="utf-8")))

    rec = build_trialproof_record(
        base_summary=_load(base_summary_path) or {},
        cand_summary=_load(cand_summary_path) or {},
        promotion=_load(promotion_path),
        drift=_load(drift_path),
        receipt=_load(receipt_path),
        ref_summary=_load(ref_summary_path),
        retention=_load(retention_path),
        pre_rl_headroom=_load(headroom_path),
        lr_bandwidth=_load(lr_bandwidth_path),
        suite=suite,
        run_id=run_id,
        region=region,
        lab=lab,
        tier_class=tier_class,
        regime=regime,
        track=track,
        grader_version=grader_version,
        model_variant=model_variant,
        params_b=params_b,
        license_id=license_id,
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return rec
