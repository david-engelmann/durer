"""Experiment rails: rollout weighting, curriculum, distillation, voting, soups, arm tools."""

from __future__ import annotations

import inspect
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
from safetensors.torch import load_file, save_file  # noqa: E402

from durer.loop import run_loop  # noqa: E402
from durer.loop.runner import load_loop_config  # noqa: E402
from durer.tasks import TASK_REGISTRY, SyntheticArithmeticTask, get_task  # noqa: E402
from durer.tasks.text2sql import Text2SQLTask  # noqa: E402
from durer.train.arms import compare_runs, confirm, paired_delta, pick_schedule  # noqa: E402
from durer.train.eval_gsm8k import evaluate_task, execution_vote  # noqa: E402
from durer.train.frontier import FrontierSampler  # noqa: E402
from durer.train.grpo import rft_weights, run_grpo  # noqa: E402
from durer.train.grpo_math import pass_at_k_weights  # noqa: E402
from durer.train.kl import _upper_bound_95  # noqa: E402
from durer.train.merge import (  # noqa: E402
    gain_retention,
    load_lora_factors,
    round_interference,
    soup_lora_adapters,
)
from durer.train.splits import claim_test_slice  # noqa: E402

VOCAB = 64


class _Tok:
    """Character-level tokenizer over a tiny vocabulary."""

    eos_token_id, pad_token_id = 2, 0
    eos_token, pad_token, padding_side = "~", "_", "left"

    def get_vocab(self) -> dict[str, int]:
        return {str(i): i for i in range(VOCAB)}

    def apply_chat_template(self, messages: list[dict[str, str]], **_: Any) -> str:
        return messages[-1]["content"]

    def __call__(self, text: str | list[str], **_: Any) -> Any:
        if isinstance(text, str):
            return transformers.BatchEncoding({"input_ids": [3 + ord(c) % 60 for c in text]})
        rows = [[3 + ord(c) % 60 for c in t][-12:] for t in text]
        width = max(map(len, rows))
        return transformers.BatchEncoding(
            {
                "input_ids": torch.tensor([[0] * (width - len(r)) + r for r in rows]),
                "attention_mask": torch.tensor(
                    [[0] * (width - len(r)) + [1] * len(r) for r in rows]
                ),
            }
        )

    def decode(self, ids: list[int], **_: Any) -> str:
        return " ".join(map(str, ids))


def _model(seed: int = 0) -> Any:
    torch.manual_seed(seed)
    return transformers.LlamaForCausalLM(
        transformers.LlamaConfig(
            vocab_size=VOCAB,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            pad_token_id=0,
            eos_token_id=2,
        )
    )


class _ParityTask(SyntheticArithmeticTask):
    """Passes when the first sampled token is even; `mode` can force every rollout to fail."""

    name = "unit_parity"
    mode = "parity"

    def reward(self, example: dict[str, Any], completion: str, *, truncated: bool = False) -> float:
        first = int(completion.split()[0]) if completion else 1
        return float(self.mode == "parity" and first % 2 == 0)


@pytest.fixture
def train(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    task = _ParityTask(train_size=12, dev_size=4, anchor_size=4, test_size=4)
    monkeypatch.setitem(TASK_REGISTRY, "unit_parity", task)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: _Tok())
    monkeypatch.setattr(
        "transformers.AutoModelForCausalLM.from_pretrained",
        lambda name, **k: _model(1 if name == "teacher" else 0),
    )
    cpu = (torch.device("cpu"), torch.float32)
    monkeypatch.setattr("durer.train.grpo.pick_device_and_dtype", lambda: cpu)

    def run(name: str, *, mode: str = "parity", **kwargs: Any) -> tuple[list[dict], dict]:
        monkeypatch.setattr(task, "mode", mode, raising=False)
        settings: dict[str, Any] = dict(
            model_id="student",
            task_name="unit_parity",
            adapter_type="lora",
            objective="rft",
            rank=2,
            lr=1e-2,
            steps=2,
            prompts_per_step=2,
            group_size=4,
            max_new_tokens=4,
            micro_batch=2,
            kl_beta=0.1,
            kl_every=1,
            save_every=2,
            seed=0,
        )
        run_grpo(**{**settings, **kwargs}, out_dir=tmp_path / name)
        lines = (tmp_path / name / "metrics.jsonl").read_text().splitlines()
        weights = load_file(str(tmp_path / name / "final" / "adapter_model.safetensors"))
        return [json.loads(line) for line in lines], weights

    return run


def _moved(weights: dict[str, Any]) -> bool:
    return any(bool(t.abs().sum() > 0) for k, t in weights.items() if "lora_B" in k)


def test_pass_at_k_weights() -> None:
    passed = [True, False, False, True]
    assert pass_at_k_weights(passed, 1).tolist() == [1.0, 0.0, 0.0, 1.0]
    # Other 3 draws hold 2 failures: C(2,1)/C(3,1).
    assert pass_at_k_weights(passed, 2).tolist() == pytest.approx([2 / 3, 0, 0, 2 / 3])
    # A lone success is always needed; a solved prompt adds nothing.
    assert pass_at_k_weights([True, False, False, False], 3)[0] == 1.0
    assert pass_at_k_weights([True] * 4, 2).sum() == 0.0
    with pytest.raises(ValueError):
        pass_at_k_weights(passed, 5)


def test_soft_reward_keeps_only_nearly_right_rollouts() -> None:
    rewards = np.array([1.0, 0.8, 0.5, 0.0])
    assert rft_weights(rewards, pass_at_k=1, soft_reward=False).tolist() == [1, 0, 0, 0]
    assert rft_weights(rewards, pass_at_k=1, soft_reward=True) == pytest.approx([1, 0.64, 0, 0])


def test_frontier_sampler_prefers_uncertain_prompts(tmp_path: Path) -> None:
    rows = [{"id": str(i), "meta": {"complexity": "easy" if i < 50 else "mid"}} for i in range(100)]
    sampler = FrontierSampler(rows)
    for i in range(50):
        sampler.record(rows[i], passed=8, total=8)
        sampler.record(rows[50 + i], passed=4, total=8)
    sampler.save(tmp_path / "s.json")
    restored = FrontierSampler(rows)
    restored.load(tmp_path / "s.json")
    drawn = [ex for _ in range(40) for ex in restored.sample(random.Random(_), 10)]
    share_mid = sum(int(ex["id"]) >= 50 for ex in drawn) / len(drawn)
    assert 0.65 < share_mid < 1.0
    batch = restored.sample(random.Random(0), 10)
    assert len({ex["id"] for ex in batch}) == 10


def test_default_switches_leave_rft_unchanged(train: Any) -> None:
    _, plain = train("plain")
    _, explicit = train("explicit", pass_at_k=1, soft_reward=False, rescue_weight=0.0)
    assert _moved(plain)
    assert all(torch.equal(plain[k], explicit[k]) for k in plain)


def test_rescue_never_counts_as_on_policy_signal(train: Any) -> None:
    rows, weights = train("dead", mode="fail", rescue_weight=0.5)
    assert all(r["n_groups_used"] == 0 and r["rescued"] > 0 for r in rows)
    assert not _moved(weights)
    rows, weights = train("alive", rescue_weight=0.5, frontier_sampling=True, pass_at_k=2)
    assert _moved(weights)


def test_teacher_updates_even_when_every_rollout_fails(train: Any, tmp_path: Path) -> None:
    rows, weights = train(
        "kd", mode="fail", teacher_model="teacher", distill_lambda=1.0, distill_steps=1
    )
    assert rows[0]["distill_kl"] > 0.0
    assert rows[1]["distill_kl"] == 0.0  # annealed away after `distill_steps`
    assert _moved(weights)
    with pytest.raises(ValueError, match="distill_lambda"):
        train("bad", teacher_model="teacher")


def test_execution_vote_and_abstain() -> None:
    task = Text2SQLTask.from_rows([], [])
    ex = {"sql_context": "CREATE TABLE t(a INT); INSERT INTO t VALUES (1),(2),(3);"}
    good, same = "```sql\nSELECT a FROM t WHERE a>1\n```", "```sql\nSELECT a FROM t WHERE a>=2\n```"
    other, broken = "```sql\nSELECT a FROM t\n```", "```sql\nSELECT nope FROM t\n```"
    assert execution_vote(task, ex, [other, good, broken, same]) == (1, 0.5)
    assert execution_vote(task, ex, [broken, broken]) == (0, 0.0)
    with pytest.raises(ValueError, match="execution_key"):
        evaluate_task(model_id="x", task_name="arithmetic", vote_n=4)


def _adapter(path: Path, deltas: list[tuple[Any, Any]], *, alpha: int = 4) -> Path:
    path.mkdir(parents=True)
    rank = deltas[0][0].shape[1]
    tensors = {}
    for i, (b, a) in enumerate(deltas):
        tensors[f"base.l{i}.q_proj.lora_A.weight"] = a.float().contiguous()
        tensors[f"base.l{i}.q_proj.lora_B.weight"] = b.float().contiguous()
    save_file(tensors, str(path / "adapter_model.safetensors"))
    cfg = {"r": rank, "lora_alpha": alpha, "base_model_name_or_path": "m", "peft_type": "LORA"}
    (path / "adapter_config.json").write_text(json.dumps(cfg))
    return path


def _dense(path: Path) -> list[Any]:
    return [b @ a for b, a in load_lora_factors(path).values()]


def test_soups(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(0)
    dirs = [
        _adapter(
            tmp_path / f"s{i}",
            [(torch.randn(10, 2, generator=gen), torch.randn(2, 8, generator=gen))],
        )
        for i in range(3)
    ]
    report = soup_lora_adapters(dirs, tmp_path / "exact")
    mean = sum(_dense(d)[0] for d in dirs) / 3
    assert report["rank"] == 6 and report["energy_kept"] == pytest.approx(1.0)
    assert torch.allclose(_dense(tmp_path / "exact")[0], mean, atol=1e-5)
    cut = soup_lora_adapters(dirs, tmp_path / "cut", rank=2)
    u, s, vt = torch.linalg.svd(mean, full_matrices=False)
    assert torch.allclose(_dense(tmp_path / "cut")[0], u[:, :2] * s[:2] @ vt[:2], atol=1e-5)
    assert cut["energy_kept"] == pytest.approx(float((s[:2] ** 2).sum() / (s**2).sum()), abs=1e-5)
    for method in ("ties", "dare"):
        assert 0.0 < soup_lora_adapters(dirs, tmp_path / method, method=method)["energy_kept"] <= 1
    # Identical inputs: TIES keeps only their largest entries, at the original size.
    same = [_adapter(tmp_path / f"i{i}", [(torch.eye(4), torch.eye(4))]) for i in range(2)]
    soup_lora_adapters(same, tmp_path / "same", method="ties", rank=4)
    assert torch.allclose(_dense(tmp_path / "same")[0], torch.eye(4).double(), atol=1e-5)


def test_round_interference(tmp_path: Path) -> None:
    b, a = torch.zeros(8, 2), torch.zeros(2, 8)
    b[0, 0] = a[0, 0] = 1.0
    parent = _adapter(tmp_path / "p", [(b, a)], alpha=2)
    undo = _adapter(tmp_path / "undo", [(b * 0.25, a)], alpha=2)
    res = round_interference(parent, undo)
    assert res["cosine"] == pytest.approx(-1.0) and res["undone_share"] == pytest.approx(0.75)
    assert res["output_overlap"] == pytest.approx(1.0)
    b2, a2 = b.clone(), a.clone()
    b2[1, 1] = a2[1, 1] = 1.0
    res = round_interference(parent, _adapter(tmp_path / "orth", [(b2, a2)], alpha=2))
    assert (res["cosine"], res["undone_share"], res["output_overlap"]) == (0.0, 0.0, 0.0)
    kept = gain_retention(
        {1: False, 2: False, 3: True},
        {1: True, 2: True, 3: True, 4: True},  # row 4 was not in the other evals
        {1: True, 2: False, 3: True},
    )
    assert kept["gain_kept_share"] == 0.5


def test_claimed_slices_cannot_be_reused(tmp_path: Path) -> None:
    ledger = tmp_path / "x" / "slices.json"
    claim_test_slice(ledger, task="t", slice_index=1, slice_size=100, owner="a")
    claim_test_slice(ledger, task="t", slice_index=1, slice_size=100, owner="a")
    claim_test_slice(ledger, task="t", slice_index=2, slice_size=100, owner="b")
    claim_test_slice(ledger, task="other", slice_index=1, slice_size=100, owner="b")
    with pytest.raises(ValueError, match="already used by a"):
        claim_test_slice(ledger, task="t", slice_index=3, slice_size=50, owner="c")
    assert len(json.loads(ledger.read_text())) == 3


def test_paired_delta_clusters_repeated_rows() -> None:
    control = {str(i): i % 2 == 0 for i in range(100)}
    arm = {**control, "1": True, "3": True, "5": True, "0": False}
    once = paired_delta([(control, arm)])
    twice = paired_delta([(control, arm)] * 2)
    assert (once["wins"], once["losses"], once["delta_pts"]) == (3, 1, 2.0)
    assert twice["z"] == pytest.approx(once["z"])  # a repeat is not new evidence
    with pytest.raises(ValueError, match="different rows"):
        paired_delta([(control, {"1": True})])


def test_dev_only_arms_compare_without_touching_test(tmp_path: Path) -> None:
    def arm(name: str, gain: float) -> Path:
        cfg = {
            "run_id": name,
            "model": "Qwen/Qwen3-0.6B",
            "task": "arithmetic",
            "adapter_type": "lora",
            "rounds": 1,
            "dev_limit": 30,
            "test_limit": 40,
            "dev_only": True,
            "split_seed": 0,
            "certificate": "none",
            "train": {"steps": 2, "rank": 4},
            "gate": {"drift_policy": "per_round"},
            "dry_run_base_acc": 0.3,
            "dry_run_dev_gain": gain,
            "dry_run_kl": 0.002,
        }
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg))
        for seed in (0, 1):
            out = tmp_path / "runs" / name / f"seed_{seed}"
            summary = run_loop(path, dry_run=True, seed_override=seed, out_root_override=out)
            assert summary["rounds"][0]["test_evaluated"] is False
            assert not (out / "round_01" / "base_test").exists()
        return tmp_path / "runs" / name

    report = compare_runs(arm("control", 0.1), arm("better", 0.5))
    assert report["seeds"] == ["seed_0", "seed_1"]
    assert report["control"]["anchor_kl"] == pytest.approx(0.002)
    assert report["paired"]["delta_pts"] > 0 and report["advance_to_test"] is True


def test_confirm_reads_one_fresh_slice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake_eval(**kw: Any) -> dict[str, Any]:
        calls.append(kw)
        good = kw["adapter_path"] == "new"
        kw["out_dir"].mkdir(parents=True, exist_ok=True)
        rows = [{"id": str(i), "correct": good or i % 4 > 0} for i in range(100)]
        (kw["out_dir"] / "eval.jsonl").write_text("\n".join(map(json.dumps, rows)))
        return {}

    monkeypatch.setattr("durer.train.eval_gsm8k.evaluate_task", fake_eval)
    args: dict[str, Any] = dict(root=tmp_path, slice_index=6, arm_adapters=["new"])
    report = confirm(name="soup", control_adapters=["c0", "c1"], **args)
    assert report["beats_control"] is True and len(calls) == 3
    assert report["besides_columns"] is None  # only SQL rows can be regraded
    assert {c["test_slice"] for c in calls} == {6}
    with pytest.raises(ValueError, match="already used"):
        confirm(name="other", control_adapters=["none"], **args)


def test_package_adapter(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from durer import cli

    adapter = _adapter(tmp_path / "a", [(torch.eye(4), torch.eye(4))])
    runs = Path(__file__).parents[1] / "docs/fleet/artifacts"
    evidence = runs / "d1_rft_kl_v2_qwen3_0_6b_text2sql_lora_r8/seed_0"
    args = ["package-adapter", "--adapter-dir", str(adapter), "--name", "demo", "--out"]
    assert cli.main([*args, str(tmp_path / "p"), "--evidence-dir", str(evidence)]) == 0
    card = (tmp_path / "p" / "README.md").read_text()
    assert yaml.safe_load(card.split("---")[1])["base_model"] == "m"
    assert "| Accuracy after | 0.5760 |" in card and "no signed receipt" in card
    assert (tmp_path / "p/evidence/Solution.lean").is_file()
    vllm_meta = json.loads((tmp_path / "p/serving/vllm_multilora.json").read_text())
    assert vllm_meta["schema"] == "durer-vllm-multilora-v1"
    assert vllm_meta["model_ref"] == "m:demo"
    assert (tmp_path / "p/serving/ray_serve_llm.yaml").is_file()
    # Refused: not empty, no receipt to verify, not promoted.
    assert cli.main([*args, str(tmp_path / "p"), "--evidence-dir", str(evidence)]) == 1
    signed = [*args, str(tmp_path / "q"), "--evidence-dir", str(evidence), "--pubkey", "00" * 32]
    assert cli.main(signed) == 1
    promo = json.loads((evidence / "promotion.json").read_text())
    (tmp_path / "e").mkdir()
    (tmp_path / "e/promotion.json").write_text(json.dumps({**promo, "promote": False}))
    assert cli.main([*args, str(tmp_path / "q"), "--evidence-dir", str(tmp_path / "e")]) == 1
    assert "did not promote" in capsys.readouterr().err


CONFIGS = Path(__file__).parents[1] / "configs"


@pytest.mark.parametrize(
    "path", sorted((CONFIGS / "experiments").glob("*.yaml")), ids=lambda p: p.stem
)
def test_experiment_configs_differ_from_control_only_where_declared(path: Path) -> None:
    control = load_loop_config(CONFIGS / "loop_text2sql_compound_0_6b.yaml")
    arm = load_loop_config(path)
    declared = yaml.safe_load(path.read_text())
    assert arm["dev_only"] is True and arm["rounds"] == 1 and arm["split_seed"] == 0
    assert arm["run_id"] == f"exp_{path.stem}"
    for key in control.keys() - {"train"}:
        expected = declared.get(key, control[key])
        if isinstance(expected, dict) and isinstance(control[key], dict):
            expected = {**control[key], **expected}  # nested sections merge key by key
        assert arm[key] == expected
    changed = {k for k in arm["train"] if arm["train"][k] != control["train"].get(k)}
    assert changed == set(declared.get("train", {}))
    assert changed <= set(inspect.signature(run_grpo).parameters)


def test_text2sql_heldout_registry_settings() -> None:
    task = get_task("text2sql_heldout")
    assert (task.worlds, task.heldout_size, task.drop_vacuous) == (8, 35_000, True)
    assert task.reference_audit != "none"
    config = load_loop_config(CONFIGS / "loop_text2sql_compound_0_6b.yaml")
    assert config["anchor_size"] == task.anchor_size == config["gate"]["anchor_limit"]


def test_anchor_kl_upper_bound_uses_spread_between_anchors() -> None:
    assert _upper_bound_95([0.2] * 50, [100.0] * 50) == pytest.approx(0.002)
    assert _upper_bound_95([0.0, 0.4] * 25, [100.0] * 50) > 0.0024
    assert _upper_bound_95([0.1], [10.0]) == float("inf")


def test_pick_schedule_follows_the_preregistered_rule(tmp_path: Path) -> None:
    """ADR-0011 Amendment 1: x32 must pass its test read; a hotter schedule must earn its place."""

    def put(rel: str, payload: Any) -> None:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if rel.endswith(".jsonl"):
            path.write_text("".join(json.dumps(r) + "\n" for r in payload), encoding="utf-8")
        else:
            path.write_text(json.dumps(payload), encoding="utf-8")

    def evals(n_right: int) -> list[dict[str, Any]]:
        return [{"id": str(i), "question": f"q{i}", "correct": i < n_right} for i in range(100)]

    def comparison(delta: float, z: float) -> dict[str, Any]:
        return {"paired": {"delta_pts": delta, "z": z}, "advance_to_test": delta > 0 and z >= 1.5}

    assert pick_schedule(tmp_path, tv_cap=0.068)["schedule"] is None  # no confirm yet
    put("loop/confirm/drift_x32/confirm.json", {"beats_control": True})
    for seed in (0, 1):
        put(f"drift/drift_x32-s{seed}.json", {"tv_vs_base": 0.04})
    assert pick_schedule(tmp_path, tv_cap=0.068)["schedule"] == "x32"
    assert pick_schedule(tmp_path, tv_cap=0.03)["schedule"] is None  # x32 over the TV cap

    for task in ("gsm8k", "code_pytest"):
        put(f"retention/base/{task}/eval.jsonl", evals(60))
        put(f"retention/drift_x64-s1/{task}/eval.jsonl", evals(60))
        put(f"retention/drift_hot-s1/{task}/eval.jsonl", evals(60))
    put("loop/exp_drift_x64/comparison_vs_drift_x32.json", comparison(1.0, 2.0))
    put("loop/exp_drift_hot/comparison_vs_drift_x32.json", comparison(2.0, 3.0))
    put("drift/drift_x64-s1.json", {"tv_vs_base": 0.05})
    put("drift/drift_hot-s1.json", {"tv_vs_base": 0.09})
    picked = pick_schedule(tmp_path, tv_cap=0.068)
    assert picked["schedule"] == "x64"  # hot gained more but moved too far
    assert not picked["candidates"]["drift_hot"]["eligible"]

    put("retention/drift_x64-s1/gsm8k/eval.jsonl", evals(40))  # 20-point significant loss
    assert pick_schedule(tmp_path, tv_cap=0.068)["schedule"] == "x32"
