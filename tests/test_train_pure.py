"""Pure-Python unit tests for GSM8K extraction, GRPO math, and promotion gating."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from durer.train import (
    build_messages,
    extract_completion_answer,
    extract_reference_answer,
    filter_zero_signal_groups,
    group_advantages,
    is_correct,
    k3_kl,
    normalize_number,
    promotion_decision,
    token_level_pg_loss_weights,
)
from durer.train.device import runtime_versions
from durer.train.multiseed import combine_multiseed_decisions
from durer.train.power import discordant_rate_from_regression, min_detectable_effect, required_n
from durer.train.select_checkpoint import final_info, select_checkpoint
from durer.train.splits import (
    assert_no_split_leakage,
    build_split_manifest,
    load_split_manifest,
    write_split_manifest,
)


def test_normalize_and_extract_gsm8k_answers() -> None:
    assert normalize_number("1,234") == "1234"
    assert normalize_number("$18.50") == "18.5"
    assert normalize_number("72.0") == "72"
    assert normalize_number("-3.00") == "-3"
    assert normalize_number("not-a-number") is None

    assert extract_reference_answer("Step 1\n#### $1,234.00") == "1234"

    # </think> stripping + #### precedence
    comp_think = "<think>maybe 999</think>Compute 48 + 24 = 72.\n#### $72.00\nignore 100"
    assert extract_completion_answer(comp_think) == "72"

    # Last-number fallback when #### is omitted
    comp_fallback = "</think> First we get 12, then 12 * 3 = 36."
    assert extract_completion_answer(comp_fallback) == "36"

    # None when no number exists after </think>
    assert extract_completion_answer("123 </think> No answer given.") is None

    assert is_correct("The result is\n#### 1,234.0", "work\n#### 1234") is True
    assert is_correct("No number here", "work\n#### 10") is False

    msgs = build_messages("What is 2+2?")
    assert msgs[0]["role"] == "system"
    assert msgs[1] == {"role": "user", "content": "What is 2+2?"}


def test_grpo_math_advantages_filter_and_token_weights() -> None:
    equal_rewards = np.array([1.0, 1.0, 1.0, 1.0])
    assert np.all(group_advantages(equal_rewards) == 0.0)

    mixed_rewards = np.array([1.0, 0.0, 1.0, 0.0])
    adv = group_advantages(mixed_rewards)
    assert abs(float(np.mean(adv))) < 1e-12
    assert adv[0] > 0.0 and adv[1] < 0.0

    kept = filter_zero_signal_groups(
        [
            np.array([0.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([1.0, 1.0, 1.0]),
            np.array([1.0, 0.0, 1.0]),
        ]
    )
    assert kept == [1, 3]

    lengths = np.array([10, 20, 30, 40])
    weights = token_level_pg_loss_weights(adv, lengths)
    assert np.isclose(np.sum(np.abs(weights)), np.sum(np.abs(adv)) / float(np.sum(lengths)))


def _write_eval_jsonl(path: Path, pairs: list[tuple[int, bool]]) -> None:
    lines = [json.dumps({"idx": idx, "correct": ok}) for idx, ok in pairs]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_promotion_gate_requires_significance_kl_and_matching_ids(tmp_path: Path) -> None:
    base_path = tmp_path / "base.jsonl"
    cand_path = tmp_path / "cand.jsonl"
    n = 40
    # Candidate fixes 12 examples without regressing any baseline-correct ones -> z > 2.
    _write_eval_jsonl(base_path, [(i, i < 10) for i in range(n)])
    _write_eval_jsonl(cand_path, [(i, i < 22) for i in range(n)])

    ok = promotion_decision(base_path, cand_path, anchor_kl=0.001)
    assert ok["z_pass"] is True
    assert ok["kl_pass"] is True
    assert ok["promote"] is True
    assert ok["delta"] == pytest.approx(12 / n)

    kl_fail = promotion_decision(base_path, cand_path, anchor_kl=0.01)
    assert kl_fail["z_pass"] is True
    assert kl_fail["kl_pass"] is False
    assert kl_fail["promote"] is False

    kl_none = promotion_decision(base_path, cand_path, anchor_kl=None)
    assert kl_none["kl_pass"] is False
    assert kl_none["promote"] is False

    bad_cand = tmp_path / "bad_cand.jsonl"
    _write_eval_jsonl(bad_cand, [(i + 1, i < 22) for i in range(n)])
    with pytest.raises(ValueError, match="mismatched idx"):
        promotion_decision(base_path, bad_cand, anchor_kl=0.001)


def test_promotion_gate_rejects_small_n_and_avoids_inf_on_equal_diffs(tmp_path: Path) -> None:
    for n in (2, 10):
        b_path = tmp_path / f"base_{n}.jsonl"
        c_path = tmp_path / f"cand_{n}.jsonl"
        _write_eval_jsonl(b_path, [(i, False) for i in range(n)])
        _write_eval_jsonl(c_path, [(i, True) for i in range(n)])
        res = promotion_decision(b_path, c_path, anchor_kl=0.0)
        assert math.isfinite(res["z"])
        assert res["n_pass"] is False
        assert res["z_pass"] is False
        assert res["promote"] is False
        assert res["discordant_gain"] == n
        assert res["discordant_loss"] == 0
        assert res["mcnemar_p"] == pytest.approx(min(1.0, 2.0 * (0.5**n)))

    # Even when n=40 and all diffs are +1, z must stay finite and mcnemar_p must be exact.
    b40 = tmp_path / "base_40_all.jsonl"
    c40 = tmp_path / "cand_40_all.jsonl"
    _write_eval_jsonl(b40, [(i, False) for i in range(40)])
    _write_eval_jsonl(c40, [(i, True) for i in range(40)])
    res40 = promotion_decision(b40, c40, anchor_kl=0.0)
    assert math.isfinite(res40["z"])
    assert res40["z"] == pytest.approx(math.sqrt(40.0))
    assert res40["n_pass"] is True
    assert res40["z_pass"] is True
    assert res40["promote"] is True


def test_k3_kl_properties() -> None:
    same = np.array([-1.2, -0.5, -2.7])
    assert np.allclose(k3_kl(same, same), 0.0, atol=1e-12)

    lp_pol = np.array([-1.0, -2.5, -0.4])
    lp_ref = np.array([-1.5, -1.8, -0.9])
    r = lp_ref - lp_pol
    expected = np.exp(r) - r - 1.0
    got = k3_kl(lp_pol, lp_ref)
    assert np.allclose(got, expected, atol=1e-12)
    assert np.all(got > 0.0)


def test_select_checkpoint_and_final_info(tmp_path: Path) -> None:
    run_dir = tmp_path / "grpo_run"
    run_dir.mkdir()
    (run_dir / "step_0010").mkdir()
    (run_dir / "step_0020").mkdir()
    (run_dir / "step_0030").mkdir()
    # step_0025 is intentionally missing its checkpoint directory.
    rows = [
        {"step": 10, "anchor_kl": 0.0012},
        {"step": 20, "anchor_kl": 0.0029},
        {"step": 25, "anchor_kl": 0.0031},
        {"step": 30, "anchor_kl": 0.0095},
    ]
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(
        json.dumps({"last_anchor_kl": 0.0095}),
        encoding="utf-8",
    )

    picked = select_checkpoint(run_dir)
    assert picked == {
        "step": 20,
        "adapter_dir": str(run_dir / "step_0020"),
        "anchor_kl": 0.0029,
    }

    assert select_checkpoint(run_dir, kl_budget=0.0005) is None
    assert final_info(run_dir) == {
        "adapter_dir": str(run_dir / "final"),
        "anchor_kl": 0.0095,
    }


def test_split_manifest_determinism_and_zero_leakage(tmp_path: Path) -> None:
    train_pool = [{"question": f"q{i}", "answer": f"#### {i}"} for i in range(120)]
    test_pool = [{"question": f"tq{i}", "answer": f"#### {i}"} for i in range(50)]
    m1 = build_split_manifest("demo", train_pool, test_pool, seed=7, dev_size=30, anchor_size=12)
    m2 = build_split_manifest("demo", train_pool, test_pool, seed=7, dev_size=30, anchor_size=12)
    assert m1["manifest_sha256"] == m2["manifest_sha256"]
    assert m1["counts"] == {"train": 78, "dev": 30, "anchor": 12, "test": 50}

    sets = {k: set(v) for k, v in m1["splits_ids"].items()}
    assert not (sets["train"] & sets["dev"])
    assert not (sets["train"] & sets["anchor"])
    assert not (sets["dev"] & sets["anchor"])
    assert not (sets["anchor"] & sets["test"])
    assert not (sets["dev"] & sets["test"])
    assert not (sets["train"] & sets["test"])

    manifest_path = write_split_manifest(m1, tmp_path / "split_manifest.json")
    loaded = load_split_manifest(manifest_path)
    assert loaded["manifest_sha256"] == m1["manifest_sha256"]

    leaked = dict(m1["splits_ids"])
    leaked["test"] = list(leaked["test"]) + [m1["splits_ids"]["anchor"][0]]
    with pytest.raises(ValueError, match="Split leakage detected"):
        assert_no_split_leakage(leaked)


def test_power_calculator_and_multiseed_aggregation() -> None:
    p_disc = discordant_rate_from_regression(0.03, regression_rate=0.015)
    n_req = required_n(0.03, p_disc, z_alpha=2.0, power=0.80)
    assert 500 < n_req < 700
    mde_exact = min_detectable_effect(n_req, discordant_rate=p_disc, z_alpha=2.0, power=0.80)
    assert mde_exact == pytest.approx(0.03, abs=0.001)

    mde_500 = min_detectable_effect(500, regression_rate=0.015, z_alpha=2.0, power=0.80)
    assert 0.025 <= mde_500 <= 0.04

    ok = combine_multiseed_decisions(
        [
            {"delta": 0.04, "z": 2.1, "discordant_gain": 28, "discordant_loss": 8, "kl_pass": True},
            {"delta": 0.05, "z": 2.4, "discordant_gain": 32, "discordant_loss": 7, "kl_pass": True},
            {"delta": 0.03, "z": 1.8, "discordant_gain": 22, "discordant_loss": 7, "kl_pass": True},
        ]
    )
    assert ok["all_positive_direction"] is True
    assert ok["promote"] is True
    assert ok["pooled_z"] >= 2.0
    assert ok["pooled_mcnemar_p"] < 0.001

    mixed = combine_multiseed_decisions(
        [
            {"delta": 0.04, "z": 2.1, "discordant_gain": 28, "discordant_loss": 8, "kl_pass": True},
            {
                "delta": -0.01,
                "z": -0.5,
                "discordant_gain": 5,
                "discordant_loss": 10,
                "kl_pass": True,
            },
            {"delta": 0.05, "z": 2.4, "discordant_gain": 32, "discordant_loss": 7, "kl_pass": True},
        ]
    )
    assert mixed["all_positive_direction"] is False
    assert mixed["promote"] is False


def test_runtime_versions_reports_python_and_training_stack() -> None:
    versions = runtime_versions()
    assert isinstance(versions["python"], str) and versions["python"].startswith("3.")
    for key in ("torch", "transformers", "peft", "datasets", "safetensors"):
        assert key in versions
