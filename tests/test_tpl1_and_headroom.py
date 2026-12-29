"""Tests for `tpl1_novel_dsl` zero-contamination task, `headroom`, and `trialproof` export."""

from __future__ import annotations

import json
from pathlib import Path

from durer.tasks import get_task, list_tasks
from durer.tasks.base import Task
from durer.tasks.eval_cone import build_eval_cone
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


def test_tpl1_task_protocol_parity_and_eval_cone() -> None:
    class _DummyTok:
        def apply_chat_template(self, msgs, *, tokenize=False, add_generation_prompt=True, **_kw):
            _ = tokenize, add_generation_prompt
            return "\n".join(f"{m['role']}: {m['content']}" for m in msgs)

    _, sha25 = generate_tpl1_examples(42, 25)
    assert sha25 == "d94c736e03ead754d64f4d9240972cf1fbca3a0f44015a7cebcf422d25c52e82"

    task = TrialproofDSLTask(train_size=12, dev_size=4, anchor_size=4, test_size=5)
    assert isinstance(task, Task)
    manifest, splits = task.split_manifest_and_splits(seed=0)
    assert set(splits) == {"train", "dev", "anchor", "test"}
    assert len(splits["train"]) == 12
    assert len(splits["dev"]) == 4
    assert len(splits["anchor"]) == 4
    assert len(splits["test"]) == 5

    ex = splits["test"][0]
    prompt = task.render_prompt(ex, _DummyTok())
    assert task.SYSTEM_INSTRUCTION in prompt
    assert ex["question"] in prompt
    ref = task.extract_reference(ex)
    assert task.extract_prediction(f"```tpl1\n{ref}\n```") == ref
    assert task.is_correct(ex, ref)
    assert task.reward(ex, ref) == 1.0
    assert task.reward(ex, "WHEN score >= 0 => SET 1; ELSE => SET 0") in {0.15, 1.0}
    assert task.reward(ex, "invalid syntax") == 0.0
    assert task.reward(ex, "WHEN score >= 0 => SET 1", truncated=True) == 0.0
    assert task.execution_error(ex, "bad") is not None
    assert task.feedback(ex, "bad") is not None
    assert task.execution_error("bad", ex) is not None
    assert task.feedback("bad", ex) is not None

    cone = build_eval_cone(
        task,
        manifest_sha256=manifest["manifest_sha256"],
        test_rows=splits["test"],
        eval_config={"split": "test", "limit": 5, "seed": 0},
    )
    assert len(cone["blake3"]) == 64


def test_tpl1_v2_parity_and_zero_missing_rule_passes() -> None:
    from durer.tasks.tpl1_dsl import TrialproofDSLV2Task, generate_tpl1_v2_examples
    from durer.trialproof import build_trialproof_record

    assert "tpl1_novel_dsl_v2" in list_tasks()
    task = get_task("tpl1_novel_dsl_v2")
    assert isinstance(task, TrialproofDSLV2Task)

    rows, sha = generate_tpl1_v2_examples(3003, 500)
    assert sha == "87b6f4ea5c7c6d9d712f11fd96e5b22bc79171cbc77d54509c203cffcf16c255"

    questions = passed = tried = 0
    for row in rows:
        parts = [p.strip() for p in row["reference_program"].split(";")]
        hits = [task.is_correct(row, "; ".join(parts[:i] + parts[i + 1 :])) for i in range(3)]
        questions += any(hits)
        passed += sum(hits)
        tried += 3
    assert questions == 0
    assert passed == 0
    assert tried == 1500

    # Issue #28: trialproof-export emits canonical grader_version
    rec_v1 = build_trialproof_record(
        base_summary={"model": "m", "task": "tpl1_novel_dsl", "accuracy": 0.1, "n": 10},
        cand_summary={"model": "m", "task": "tpl1_novel_dsl", "accuracy": 0.5, "n": 10},
    )
    assert rec_v1["grader_version"] == "tpl1-strict-v2"
    rec_v2 = build_trialproof_record(
        base_summary={"model": "m", "task": "tpl1_novel_dsl_v2", "accuracy": 0.1, "n": 10},
        cand_summary={"model": "m", "task": "tpl1_novel_dsl_v2", "accuracy": 0.5, "n": 10},
    )
    assert rec_v2["grader_version"] == "tpl1-v2"
    rec_sql = build_trialproof_record(
        base_summary={"model": "m", "task": "text2sql_final_exam", "accuracy": 0.5, "n": 10},
        cand_summary={"model": "m", "task": "text2sql_final_exam", "accuracy": 0.6, "n": 10},
    )
    assert rec_sql["grader_version"] == "text2sql-sqlite-v1"
