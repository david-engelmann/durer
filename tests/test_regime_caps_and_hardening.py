"""Tests for regime-scoped drift envelopes, trialproof exporter validation, and Spider manifests."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from durer.loop.runner import run_loop
from durer.tasks.spider import SpiderText2SQLTask
from durer.train.gate import (
    DEFAULT_ETA_SPECTRAL_MAX,
    DEFAULT_KL_BUDGET,
    DEFAULT_TOTAL_DRIFT_TV_CAP,
    DRIFT_REGIME_PRESETS,
    promotion_decision,
    resolve_regime_drift_caps,
)
from durer.trialproof import build_trialproof_record


def _write_eval_jsonl(path: Path, rows: list[bool]) -> None:
    lines = [json.dumps({"idx": i, "correct": ok}) for i, ok in enumerate(rows)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_resolve_regime_drift_caps_defaults_presets_and_overrides() -> None:
    legacy = resolve_regime_drift_caps(None)
    assert legacy == {
        "regime": None,
        "kl_budget": DEFAULT_KL_BUDGET,
        "per_round_tv_cap": None,
        "total_drift_tv_cap": DEFAULT_TOTAL_DRIFT_TV_CAP,
        "eta_spectral_max": DEFAULT_ETA_SPECTRAL_MAX,
        "preset_applied": False,
    }

    for name, expected in DRIFT_REGIME_PRESETS.items():
        got = resolve_regime_drift_caps(name)
        assert got["regime"] == name
        assert got["preset_applied"] is True
        assert got["kl_budget"] == pytest.approx(expected["kl_budget"])
        assert got["per_round_tv_cap"] == pytest.approx(expected["per_round_tv_cap"])
        assert got["total_drift_tv_cap"] == pytest.approx(expected["total_drift_tv_cap"])
        assert got["eta_spectral_max"] == pytest.approx(expected["eta_spectral_max"])

    override = resolve_regime_drift_caps(
        "sft",
        kl_budget=3.5,
        per_round_tv_cap=0.25,
        total_drift_tv_cap=0.50,
        eta_spectral_max=0.8,
    )
    assert override["kl_budget"] == pytest.approx(3.5)
    assert override["per_round_tv_cap"] == pytest.approx(0.25)
    assert override["total_drift_tv_cap"] == pytest.approx(0.50)
    assert override["eta_spectral_max"] == pytest.approx(0.8)

    with pytest.raises(ValueError, match="Unsupported drift regime"):
        resolve_regime_drift_caps("sft_rlvr")


def test_promotion_decision_provenance_and_archived_tpl1_sft_regime_split(tmp_path: Path) -> None:
    base_j = tmp_path / "base.jsonl"
    cand_j = tmp_path / "cand.jsonl"
    base_rows = [True] * 5 + [False] * 45
    cand_rows = [True] * 50
    _write_eval_jsonl(base_j, base_rows)
    _write_eval_jsonl(cand_j, cand_rows)

    default_res = promotion_decision(
        base_j,
        cand_j,
        anchor_kl=0.001,
        max_logit_shift=0.02,
        anchor_kl_source="measured",
        kl_budget=DEFAULT_KL_BUDGET,
        min_n=30,
    )
    assert default_res["kl_budget"] == pytest.approx(DEFAULT_KL_BUDGET)
    assert "0.003362" in default_res["kl_budget_source"]

    # Archived tpl1_sft measured drift: KL=1.547518, TV=0.132936
    sft_kl = 1.547518
    sft_tv = 0.132936
    rlvr_caps = resolve_regime_drift_caps("rlvr")
    sft_caps = resolve_regime_drift_caps("sft")

    rlvr_res = promotion_decision(
        base_j,
        cand_j,
        anchor_kl=sft_kl,
        max_logit_shift=36.9375,
        anchor_kl_source="measured",
        kl_budget=float(rlvr_caps["kl_budget"]),
        min_n=30,
    )
    assert rlvr_res["kl_pass"] is False
    assert rlvr_res["promote"] is False
    assert sft_tv > float(rlvr_caps["per_round_tv_cap"])
    assert "0.003362" not in rlvr_res["kl_budget_source"]
    assert str(rlvr_caps["kl_budget"]) in rlvr_res["kl_budget_source"]

    sft_res = promotion_decision(
        base_j,
        cand_j,
        anchor_kl=sft_kl,
        max_logit_shift=36.9375,
        anchor_kl_source="measured",
        kl_budget=float(sft_caps["kl_budget"]),
        min_n=30,
    )
    assert sft_res["kl_pass"] is True
    assert sft_res["promote"] is True
    assert sft_tv <= float(sft_caps["per_round_tv_cap"])
    assert str(sft_caps["kl_budget"]) in sft_res["kl_budget_source"]


def test_loop_tpl1_sft_hybrid_config_dry_run_records_drift_regime(tmp_path: Path) -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "loop_tpl1_1_7b_sft_hybrid.yaml"
    summary = run_loop(cfg_path, out_root_override=tmp_path / "loop_out", dry_run=True)
    assert summary["drift_regime"] == "sft"
    assert summary["rounds_completed"] == 1
    assert summary["final_test_cert"]["drift_regime"] == "sft"
    assert summary["final_test_cert"]["promote"] is True


def test_trialproof_build_record_validates_regime_and_track() -> None:
    base_s: dict[str, Any] = {"model": "Qwen/Qwen3-1.7B", "task": "tpl1_novel_dsl", "accuracy": 0.1}
    cand_s: dict[str, Any] = {
        "model": "Qwen/Qwen3-1.7B",
        "task": "tpl1_novel_dsl",
        "split": "test",
        "n": 500,
        "accuracy": 1.0,
    }
    rec = build_trialproof_record(
        base_summary=base_s,
        cand_summary=cand_s,
        regime="hybrid",
        track="open-v1",
    )
    assert rec["regime"] == "hybrid"
    assert rec["track"] == "open-v1"

    with pytest.raises(ValueError, match="Invalid trialproof regime"):
        build_trialproof_record(base_summary=base_s, cand_summary=cand_s, regime="sft_rlvr")

    with pytest.raises(ValueError, match="Invalid trialproof track"):
        build_trialproof_record(base_summary=base_s, cand_summary=cand_s, track="invalid-v9")


def test_spider_test_only_manifest_sha256_is_deterministic_64_hex() -> None:
    rows = [
        {
            "question": "How many heads of the departments are older than 56 ?",
            "context": "CREATE TABLE head (age INTEGER)",
            "answer": "SELECT COUNT(*) FROM head WHERE age > 56",
        }
    ]
    task_a = SpiderText2SQLTask.from_rows(train_rows=[], test_rows=rows, worlds=8)
    task_b = SpiderText2SQLTask.from_rows(train_rows=[], test_rows=rows, worlds=8)
    sha_a = task_a.split_manifest(seed=0)["manifest_sha256"]
    sha_b = task_b.split_manifest(seed=0)["manifest_sha256"]
    assert isinstance(sha_a, str)
    assert re.fullmatch(r"[0-9a-f]{64}", sha_a) is not None
    assert sha_a == sha_b

    empty_task = SpiderText2SQLTask.from_rows(train_rows=[], test_rows=[], worlds=0)
    assert empty_task.split_manifest(seed=0)["manifest_sha256"] is None
