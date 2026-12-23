"""Tests for `tpl1_novel_dsl` zero-contamination task, `headroom`, and `trialproof` export."""

from __future__ import annotations

import json
from pathlib import Path

from durer.tasks import get_task, list_tasks
from durer.tasks.tpl1_dsl import (
    TrialproofDSLTask,
    eval_tpl1_program,
    generate_tpl1_examples,
)
from durer.train.headroom import compute_pre_rl_headroom, estimate_pass_at_k
from durer.trialproof import export_trialproof_record


def test_tpl1_task_registered_and_deterministic() -> None:
    assert "tpl1_novel_dsl" in list_tasks()
    task = get_task("tpl1_novel_dsl")
    assert isinstance(task, TrialproofDSLTask)

    exs1, sha1 = generate_tpl1_examples(42, 20)
    exs2, sha2 = generate_tpl1_examples(42, 20)
    assert sha1 == sha2
    assert len(exs1) == 20

    for ex in exs1:
        assert task.score(ex["reference_program"], ex)
        assert task.execution_error(ex["reference_program"], ex) is None
        assert task.feedback(ex["reference_program"], ex) is None

    bad = "WHEN score >= 50 => SET 1"
    assert not task.score(bad, exs1[0])
    err = task.execution_error(bad, exs1[0])
    assert err is not None and "ELSE" in err
    fb = task.feedback(bad, exs1[0])
    assert fb is not None and "ELSE" in fb

    rec = {
        "score": 85,
        "age": 30,
        "amount": 100,
        "tier": "gold",
        "region": "eu",
        "flagged": False,
    }
    assert (
        eval_tpl1_program(
            "WHEN flagged == true => SET 0; "
            "WHEN score >= 80 AND tier == gold => MUL 3; "
            "ELSE => CLAMP 10 200",
            rec,
        )
        == 300
    )


def test_pre_rl_headroom_unbiased_pass_at_k() -> None:
    assert estimate_pass_at_k(8, 0, 8) == 0.0
    assert estimate_pass_at_k(8, 1, 8) == 1.0
    assert abs(estimate_pass_at_k(4, 2, 2) - (1.0 - 1.0 / 6.0)) < 1e-9

    report = compute_pre_rl_headroom(
        [
            [True, False, False, False, False, False, False, False],
            [False, False, False, False, False, False, False, False],
            [True, True, True, True, True, True, True, True],
            [False, True, False, True, False, False, False, False],
        ],
        k=8,
        mean_token_entropy=0.41,
    )
    assert report["k"] == 8
    assert report["n"] == 4
    assert abs(report["pass_at_1"] - (11 / 32)) < 1e-5
    assert abs(report["pass_at_k"] - 0.75) < 1e-5
    assert report["mean_token_entropy"] == 0.41


def test_trialproof_export_includes_v1_launch_fields(tmp_path: Path) -> None:
    base_s = tmp_path / "base.json"
    cand_s = tmp_path / "cand.json"
    promo = tmp_path / "promo.json"
    drift = tmp_path / "drift.json"
    head = tmp_path / "head.json"
    out = tmp_path / "record.json"

    base_s.write_text(
        json.dumps(
            {
                "model": "Qwen/Qwen3-1.7B",
                "task": "tpl1_novel_dsl",
                "split": "test",
                "n": 100,
                "accuracy": 0.40,
                "manifest_sha256": "ab" * 32,
            }
        ),
        encoding="utf-8",
    )
    cand_s.write_text(
        json.dumps(
            {
                "model": "Qwen/Qwen3-1.7B",
                "task": "tpl1_novel_dsl",
                "split": "test",
                "n": 100,
                "accuracy": 0.60,
                "manifest_sha256": "ab" * 32,
            }
        ),
        encoding="utf-8",
    )
    promo.write_text(
        json.dumps(
            {
                "z": 4.2,
                "mcnemar_p": 1e-4,
                "e_value": 500.0,
                "discordant_gain": 25,
                "discordant_loss": 5,
                "promote": True,
            }
        ),
        encoding="utf-8",
    )
    drift.write_text(json.dumps({"tv_vs_base": 0.05, "kl_vs_base": 0.25}), encoding="utf-8")
    head.write_text(
        json.dumps(
            {
                "pass_at_1": 0.4,
                "pass_at_k": 0.72,
                "k": 8,
                "headroom_gap_pts": 32.0,
                "mean_token_entropy": 0.55,
                "n": 100,
            }
        ),
        encoding="utf-8",
    )

    rec = export_trialproof_record(
        base_summary_path=base_s,
        cand_summary_path=cand_s,
        promotion_path=promo,
        drift_path=drift,
        headroom_path=head,
        out_path=out,
        region="CN",
        lab="Alibaba Qwen",
        tier_class="tier1_edge_1_4b",
        regime="rlvr",
        track="standard-v1",
        params_b=1.7,
        license_id="Apache-2.0",
    )
    assert rec["region"] == "CN"
    assert rec["regime"] == "rlvr"
    assert rec["pre_rl_headroom"]["headroom_gap_pts"] == 32.0
    assert out.is_file()
