"""Pure-Python unit tests for Harmony/reasoning TPL-1 extraction & KL/TV early-stop guards."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from durer.tasks.tpl1_dsl import TrialproofDSLTask, eval_tpl1_program
from durer.train import grpo


def _sample_task_and_example() -> tuple[TrialproofDSLTask, dict]:
    task = TrialproofDSLTask()
    ref = "WHEN score >= 80 AND tier == gold => MUL 3; ELSE => CLAMP 10 200"
    test_cases = [
        {
            "input": {
                "score": 85,
                "age": 30,
                "amount": 100,
                "tier": "gold",
                "region": "eu",
                "flagged": False,
            },
            "expected": eval_tpl1_program(
                ref,
                {
                    "score": 85,
                    "age": 30,
                    "amount": 100,
                    "tier": "gold",
                    "region": "eu",
                    "flagged": False,
                },
            ),
        },
        {
            "input": {
                "score": 40,
                "age": 22,
                "amount": 5,
                "tier": "silver",
                "region": "us",
                "flagged": False,
            },
            "expected": eval_tpl1_program(
                ref,
                {
                    "score": 40,
                    "age": 22,
                    "amount": 5,
                    "tier": "silver",
                    "region": "us",
                    "flagged": False,
                },
            ),
        },
    ]
    return task, {"reference_program": ref, "test_cases": test_cases}


def test_tpl1_extract_clean_and_reasoning_tags() -> None:
    task, ex = _sample_task_and_example()
    ref = ex["reference_program"]

    assert task._extract_program(ref) == ref
    assert task.is_correct(ex, ref)

    think_wrapped = f"<think>Let me analyze the policy rules carefully.</think>\n{ref}"
    assert task._extract_program(think_wrapped) == ref
    assert task.is_correct(ex, think_wrapped)

    thought_wrapped = f"<thought>Checking CLAMP order and predicates.</thought>\n{ref}"
    assert task._extract_program(thought_wrapped) == ref
    assert task.is_correct(ex, thought_wrapped)

    delim_wrapped = f"<|thought|>scratch<|/thought|>\n{ref}<|eot_id|>"
    assert task._extract_program(delim_wrapped) == ref
    assert task.is_correct(ex, delim_wrapped)


def test_tpl1_extract_harmony_final_channel() -> None:
    task, ex = _sample_task_and_example()
    ref = ex["reference_program"]

    harmony = (
        "<|channel|>analysis<|message|>Drafting rules... "
        "WHEN score >= 1 => SET 0; ELSE => SET 0<|end|>"
        "<|start|>assistant<|channel|>final<|message|>"
        f"{ref}<|return|>"
    )
    assert task._extract_program(harmony) == ref
    assert task.is_correct(ex, harmony)
    assert task.reward(ex, harmony) == 1.0


def test_tpl1_extract_fenced_block_and_trailing_prose() -> None:
    task, ex = _sample_task_and_example()
    ref = ex["reference_program"]

    fenced = f"Here is the policy:\n```tpl1\n{ref}\n```\nThis satisfies all cases."
    assert task._extract_program(fenced) == ref
    assert task.is_correct(ex, fenced)

    noisy_line = f"Answer:\n{ref}\nExplanation: gold scores multiply by 3."
    assert task._extract_program(noisy_line) == ref
    assert task.is_correct(ex, noisy_line)

    inline_noise = f"Policy is {ref} because of tier priority."
    assert task._extract_program(inline_noise) == ref
    assert task.is_correct(ex, inline_noise)


def test_tpl1_extract_rejects_malformed_completions() -> None:
    task, ex = _sample_task_and_example()
    for bad in (
        "",
        "Sorry, I cannot write a TPL-1 program.",
        "WHEN score >= 80 => SET 1",  # missing mandatory ELSE
        "<|channel|>final<|message|>WHEN badfield == 1 => SET 2; ELSE => SET 0<|return|>",
    ):
        assert not task.is_correct(ex, bad)
        assert task.reward(ex, bad) == 0.0


def test_should_stop_on_drift_caps() -> None:
    # Neither cap set
    assert grpo.should_stop_on_drift_caps(0.9, 0.5, None, None) == (True, False, False)
    # Within both KL and TV caps
    assert grpo.should_stop_on_drift_caps(0.35, 0.055, 0.430336, 0.068) == (True, False, False)
    # Exceeding KL cap only (gemma-4-E4B-it case: 0.4861 > 0.430336)
    assert grpo.should_stop_on_drift_caps(0.4861, 0.0548, 0.430336, 0.068) == (False, False, True)
    # Exceeding TV cap only
    assert grpo.should_stop_on_drift_caps(0.30, 0.082, 0.430336, 0.068) == (False, True, False)
    # Exceeding both caps
    assert grpo.should_stop_on_drift_caps(0.464, 0.1087, 0.430336, 0.068) == (False, True, True)
    # Missing measurements never falsely trigger
    assert grpo.should_stop_on_drift_caps(None, None, 0.430336, 0.068) == (True, False, False)


def test_grpo_exposes_stop_on_kl_cap_parameter_and_flag() -> None:
    sig = inspect.signature(grpo.run_grpo)
    assert "stop_on_kl_cap" in sig.parameters
    assert sig.parameters["stop_on_kl_cap"].default is None

    # Exercise argparse registration without running training
    captured: dict = {}

    def _fake_run_grpo(**kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(grpo, "run_grpo", _fake_run_grpo)
        rc = grpo.main(["--stop-on-kl-cap", "0.430336"])
    finally:
        monkeypatch.undo()
    assert rc == 0
    assert captured["stop_on_kl_cap"] == pytest.approx(0.430336)


def test_open_v1_campaign_script_and_notebook_are_wired() -> None:
    import json
    import subprocess

    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "colab" / "campaign_trialproof_open_v1.sh"
    run_job = root / "scripts" / "colab" / "run_job.sh"
    nb_path = root / "scripts" / "colab" / "durer_campaign_open_v1.ipynb"

    assert script.is_file()
    assert nb_path.is_file()
    subprocess.run(["bash", "-n", str(script)], check=True)
    subprocess.run(["bash", "-n", str(run_job)], check=True)

    script_txt = script.read_text(encoding="utf-8")
    for needle in ("best_in_budget", "--stop-on-kl-cap", "OPEN_V1_FINISHED", "--track open-v1"):
        assert needle in script_txt, f"missing {needle!r} in campaign_trialproof_open_v1.sh"

    run_job_txt = run_job.read_text(encoding="utf-8")
    assert "campaign-trialproof-open-v1)" in run_job_txt
    assert "campaign-open-v1 trialproof-open-v1" in run_job_txt

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 4
    joined_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "campaign-trialproof-open-v1" in joined_src
    assert "campaign_trialproof_open_v1.sh" in joined_src


def test_decode_final_completion_channels_and_truncation() -> None:
    from durer.tasks.base import decode_final_completion

    class _MockTok:
        all_special_tokens = ("<|return|>", "<|end|>", "<|eot_id|>", "<|endoftext|>", "<|thought|>")

        def __init__(self, raw: str, stripped: str) -> None:
            self._raw = raw
            self._stripped = stripped

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            _ = ids
            return self._stripped if skip_special_tokens else self._raw

    p = "WHEN flagged == true => SET 0; ELSE => SET 1"

    # Harmony final channel slices after last marker and strips trailing end tokens
    tok_h = _MockTok(
        f"<|channel|>analysis<|message|>draft WRONG<|end|>"
        f"<|start|>assistant<|channel|>final<|message|>{p}<|return|>",
        f"analysisdraft WRONGassistantfinal{p}",
    )
    assert decode_final_completion(tok_h, [1, 2]) == p

    # Truncated Harmony analysis without final returns empty string
    tok_h_trunc = _MockTok(
        f"<|channel|>analysis<|message|>draft {p}",
        f"analysisdraft {p}",
    )
    assert decode_final_completion(tok_h_trunc, [1, 2]) == ""

    # Inkling <|content_text|> slices after last marker and strips specials
    tok_ink = _MockTok(
        f"<|thought|>reasoning {p}<|/thought|><|content_text|>{p}<|endoftext|>",
        f"reasoning {p}{p}",
    )
    assert decode_final_completion(tok_ink, [1, 2]) == p

    # Unclosed <|thought|> or <|thinking|> returns empty string
    tok_unclosed = _MockTok(f"<|thought|>draft {p}", f"draft {p}")
    assert decode_final_completion(tok_unclosed, [1, 2]) == ""
    tok_unclosed2 = _MockTok(f"<|thinking|>draft {p}", f"draft {p}")
    assert decode_final_completion(tok_unclosed2, [1, 2]) == ""

    # Closed <|thought|>...<|/thought|> slices after close tag
    tok_closed = _MockTok(
        f"<|thought|>draft WRONG<|/thought|>{p}<|im_end|>",
        f"draft WRONG{p}",
    )
    assert decode_final_completion(tok_closed, [1, 2]) == p

    # Plain fallback delegates to skip_special_tokens=True
    tok_plain = _MockTok(f"{p}</s>", p)
    assert decode_final_completion(tok_plain, [1, 2]) == p


def test_tpl1_issue24_and_issue22_500_row_reproductions() -> None:
    task = TrialproofDSLTask(test_size=500)
    exs = task.load_split("test", seed=0)
    assert len(exs) == 500
    wrong = "WHEN score >= 999 => SET 999; ELSE => SET 999"

    def _score_all(fn) -> int:
        return sum(int(task.is_correct(ex, fn(ex["reference_program"]))) for ex in exs)

    # Issue #24 5-case reproduction
    assert _score_all(lambda p: f"<think>Draft:\n{p}") == 0
    assert _score_all(lambda p: f"analysisDraft:\n{p}\nNo.assistantfinal{wrong}") == 0
    assert (
        _score_all(
            lambda p: (
                "WHEN flagged is true => SET 0;\n" + p.split("; ", 1)[1]
                if "; " in p
                else "WHEN flagged is true => SET 0;\n" + p
            )
        )
        == 0
    )
    assert _score_all(lambda p: f"`{p}`") == 500
    assert _score_all(lambda p: f"This returns 0 when flagged is true: {p}") == 500

    # Issue #22 decoded-answer cases
    assert _score_all(lambda p: p) == 500
    assert _score_all(lambda p: "final" + p) == 500
    assert (
        _score_all(
            lambda p: "analysisWe need one line. Start with WHEN flagged == true.assistantfinal" + p
        )
        == 500
    )
    assert _score_all(lambda p: f"{p}\nThis follows the rules.") == 500


def test_eval_resume_auto_regrades_on_grader_version_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import sys
    import types

    from durer.train import eval_gsm8k

    task = TrialproofDSLTask(train_size=4, dev_size=2, anchor_size=2, test_size=4)
    exs = task.load_split("test", seed=0)
    p0 = exs[0]["reference_program"]
    out_dir = tmp_path / "eval_regrade"
    out_dir.mkdir()

    # Stored stale v1 row that previously counted an unclosed <think> draft as correct
    rows = []
    for i, ex in enumerate(exs):
        comp = f"<think>Draft:\n{p0}" if i == 0 else ex["reference_program"]
        rows.append(
            {
                "idx": i,
                "id": f"test:{i}",
                "question": ex["prompt"],
                "reference": ex["reference_program"],
                "completion": comp,
                "pred": comp,
                "correct": True,  # stale incorrect grade from tpl1-v1
                "n_tokens": 12,
                "truncated": False,
                "grader_version": "tpl1-v1",
            }
        )
    (out_dir / "eval.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "task": task.name,
                "model": "dummy-model",
                "n": len(exs),
                "accuracy": 1.0,
                "wall_s": 0.1,
                "split": "test",
                "limit": len(exs),
                "seed": 0,
                "manifest_sha256": None,
                "grader_version": "tpl1-v1",
            }
        ),
        encoding="utf-8",
    )

    class _DummyModel:
        def eval(self):
            return self

        def generate(self, **_kw):
            raise AssertionError("generate() must not run when all rows exist")

    class _DummyTok:
        eos_token_id = 0
        pad_token_id = 0

    fake_torch = types.SimpleNamespace(manual_seed=lambda _s: None)
    fake_tf = types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda _m: _DummyTok())
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setattr(eval_gsm8k, "get_task", lambda _n: task)
    monkeypatch.setattr(eval_gsm8k, "pick_device_and_dtype", lambda: ("cpu", "float32"))
    monkeypatch.setattr(eval_gsm8k, "load_causal_lm", lambda *_a, **_k: _DummyModel())
    monkeypatch.setattr(eval_gsm8k, "configure_pad_token", lambda *_a, **_k: 0)
    monkeypatch.setattr(eval_gsm8k, "sync_and_free", lambda *_a, **_k: None)
    monkeypatch.setattr(eval_gsm8k, "runtime_versions", lambda: {})
    monkeypatch.setattr(
        task,
        "split_manifest_and_splits",
        lambda seed=0: (
            {
                "task": task.name,
                "seed": seed,
                "manifest_sha256": "0" * 64,
                "splits_indices": {"train": [], "dev": [], "anchor": [], "test": [0, 1, 2, 3]},
            },
            {
                "train": [],
                "dev": [],
                "anchor": [],
                "test": [{**ex, "idx": i, "question": ex["prompt"]} for i, ex in enumerate(exs)],
            },
        ),
    )

    summary = eval_gsm8k.evaluate_task(
        model_id="dummy-model",
        task_name=task.name,
        split="test",
        limit=len(exs),
        seed=0,
        out_dir=out_dir,
        resume=True,
    )
    assert summary["grader_version"] == "tpl1-v2"
    assert summary["accuracy"] == pytest.approx(0.75)

    regraded = [
        json.loads(line)
        for line in (out_dir / "eval.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(regraded) == 4
    assert all(r["grader_version"] == "tpl1-v2" for r in regraded)
    assert regraded[0]["correct"] is False
    assert all(r["correct"] is True for r in regraded[1:])


def test_promotion_decision_enforces_tv_cap_and_cli_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from durer.train import gate
    from durer.trialproof import build_trialproof_record

    base_p = tmp_path / "base.jsonl"
    cand_p = tmp_path / "cand.jsonl"
    base_p.write_text(
        "\n".join(json.dumps({"idx": i, "correct": i >= 20}) for i in range(40)) + "\n",
        encoding="utf-8",
    )
    cand_p.write_text(
        "\n".join(json.dumps({"idx": i, "correct": True}) for i in range(40)) + "\n",
        encoding="utf-8",
    )

    ok = gate.promotion_decision(
        base_p,
        cand_p,
        anchor_kl=0.25,
        kl_budget=0.430336,
        tv_vs_base=0.055,
        tv_cap=0.068,
    )
    assert ok["tv_checked"] is True
    assert ok["tv_pass"] is True
    assert ok["promote"] is True

    vetoed = gate.promotion_decision(
        base_p,
        cand_p,
        anchor_kl=0.25,
        kl_budget=0.430336,
        tv_vs_base=0.07144,
        tv_cap=0.068,
    )
    assert vetoed["tv_checked"] is True
    assert vetoed["tv_pass"] is False
    assert vetoed["promote"] is False

    # CLI flags --tv / --tv-cap
    monkeypatch.setattr(gate, "measure_adapter_anchor_kl", lambda **_k: {})
    rc = gate.main(
        [
            "--base",
            str(base_p),
            "--cand",
            str(cand_p),
            "--anchor-kl",
            "0.25",
            "--regime",
            "rlvr",
            "--tv",
            "0.0755",
            "--tv-cap",
            "0.068",
        ]
    )
    assert rc == 0
    written = json.loads((tmp_path / "promotion.json").read_text(encoding="utf-8"))
    assert written["tv_checked"] is True
    assert written["tv_pass"] is False
    assert written["promote"] is False

    # Optional truncated_frac in trialproof export
    rec = build_trialproof_record(
        base_summary={"accuracy": 0.1, "model": "m", "task": "tpl1_novel_dsl", "n": 10},
        cand_summary={
            "accuracy": 0.5,
            "model": "m",
            "task": "tpl1_novel_dsl",
            "n": 10,
            "truncated_frac": 0.1234567,
        },
    )
    assert rec["truncated_frac"] == pytest.approx(0.123457)
    rec_no_trunc = build_trialproof_record(
        base_summary={"accuracy": 0.1, "model": "m", "task": "tpl1_novel_dsl", "n": 10},
        cand_summary={"accuracy": 0.5, "model": "m", "task": "tpl1_novel_dsl", "n": 10},
    )
    assert "truncated_frac" not in rec_no_trunc


def test_colab_scripts_and_notebooks_tv_cap_and_sha_refs() -> None:
    import json
    import re
    import subprocess

    root = Path(__file__).resolve().parents[1]
    c16 = root / "scripts" / "colab" / "campaign_trialproof_16.sh"
    copen = root / "scripts" / "colab" / "campaign_trialproof_open_v1.sh"
    subprocess.run(["bash", "-n", str(c16)], check=True)
    subprocess.run(["bash", "-n", str(copen)], check=True)

    c16_txt = c16.read_text(encoding="utf-8")
    for needle in ("--stop-on-kl-cap", "best_in_budget", "tv_vs_base=", "tv_cap="):
        assert needle in c16_txt, f"missing {needle!r} in campaign_trialproof_16.sh"

    copen_txt = copen.read_text(encoding="utf-8")
    for needle in ("tv_vs_base=", "tv_cap="):
        assert needle in copen_txt, f"missing {needle!r} in campaign_trialproof_open_v1.sh"

    for nb_name in ("durer_campaign_trialproof_16.ipynb", "durer_campaign_open_v1.ipynb"):
        nb = json.loads((root / "scripts" / "colab" / nb_name).read_text(encoding="utf-8"))
        src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        assert "archive/{REF}.tar.gz" in src, f"missing SHA URL in {nb_name}"
        assert "archive/refs/heads/{REF}.tar.gz" in src, f"missing branch URL in {nb_name}"
        assert re.search(r"\[0-9a-fA-F\]\{40\}\|\[0-9a-fA-F\]\{64\}", src)
