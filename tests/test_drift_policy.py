"""Per-round drift policy (ADR-0011): re-anchored KL, total-variation cap, chain bound."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import yaml

from durer.loop import LoopLedger, run_loop
from durer.train.gate import (
    DEFAULT_KL_BUDGET,
    DEFAULT_TOTAL_DRIFT_TV_CAP,
    pinsker_tv_chain_bound,
)


def _cfg(tmp_path: Path, **overrides: object) -> Path:
    cfg: dict[str, object] = {
        "run_id": "drift_run",
        "out_root": str(tmp_path / "loop_runs"),
        "model": "Qwen/Qwen3-0.6B",
        "task": "arithmetic",
        "adapter_type": "lora",
        "rounds": 3,
        "seed": 0,
        "dev_limit": 30,
        "test_limit": 40,
        "anchor_size": 8,
        "certificate": "none",
        "train": {"steps": 2, "rank": 4},
        "gate": {"z_threshold": 2.0, "min_n": 30, "drift_policy": "per_round"},
        "dry_run_base_acc": 0.40,
        "dry_run_dev_gain": 0.25,
        "dry_run_test_gain": 0.35,
        "dry_run_kl": 0.003,
    }
    cfg.update(overrides)
    path = tmp_path / "loop.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def _promotion(summary: dict, round_idx: int) -> dict:
    root = Path(summary["ledger_path"]).parent
    return json.loads(
        (root / f"round_{round_idx:02d}" / "cand_test" / "promotion.json").read_text()
    )


def test_default_cap_is_five_full_budget_rounds() -> None:
    assert math.sqrt(DEFAULT_KL_BUDGET / 2) == pytest.approx(0.041)
    assert pinsker_tv_chain_bound([DEFAULT_KL_BUDGET] * 5) == pytest.approx(
        DEFAULT_TOTAL_DRIFT_TV_CAP
    )
    assert pinsker_tv_chain_bound([]) == 0.0


def test_per_round_requires_lora(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires adapter_type='lora'"):
        run_loop(_cfg(tmp_path, adapter_type="tinylora"), dry_run=True)


def test_unknown_drift_policy_rejected(tmp_path: Path) -> None:
    gate = {"drift_policy": "sometimes"}
    with pytest.raises(ValueError, match="drift_policy"):
        run_loop(_cfg(tmp_path, gate=gate), dry_run=True)


def test_per_round_chains_rounds_and_records_drift(tmp_path: Path) -> None:
    summary = run_loop(_cfg(tmp_path), dry_run=True)
    assert [r["promoted"] for r in summary["rounds"]] == [True, True, True]

    third = _promotion(summary, 3)
    assert third["drift_policy"] == "per_round"
    assert third["drift_chain_kls"] == pytest.approx([0.003, 0.003, 0.003])
    assert third["drift_tv_chain_bound"] == pytest.approx(3 * math.sqrt(0.0015))
    assert third["total_drift_tv_cap"] == DEFAULT_TOTAL_DRIFT_TV_CAP
    assert third["total_drift_pass"] is True

    entries = LoopLedger(summary["ledger_path"]).load_entries()
    kls = [e["metrics"]["drift_round_kl"] for e in entries if e["stage"] == "promote_base"]
    assert kls == pytest.approx([0.003, 0.003, 0.003])


@pytest.mark.parametrize(("policy", "n_partitions"), [("per_round", 1), ("cumulative", 3)])
def test_re_anchored_rounds_share_one_split_partition(
    tmp_path: Path, policy: str, n_partitions: int
) -> None:
    summary = run_loop(_cfg(tmp_path, gate={"drift_policy": policy}), dry_run=True)
    root = Path(summary["ledger_path"]).parent
    manifests = {(root / f"round_{r:02d}" / "split_manifest.json").read_text() for r in (1, 2, 3)}
    assert len(manifests) == n_partitions


def test_total_drift_cap_blocks_promotion(tmp_path: Path) -> None:
    gate = {"drift_policy": "per_round", "total_drift_tv_cap": 0.06}
    summary = run_loop(_cfg(tmp_path, gate=gate, rounds=2), dry_run=True)
    assert [r["promoted"] for r in summary["rounds"]] == [True, False]
    second = _promotion(summary, 2)
    assert second["kl_pass"] is True
    assert second["total_drift_pass"] is False


def test_cumulative_policy_is_unchanged(tmp_path: Path) -> None:
    gate = {"z_threshold": 2.0, "min_n": 30}
    summary = run_loop(_cfg(tmp_path, gate=gate, rounds=1), dry_run=True)
    first = _promotion(summary, 1)
    assert first["drift_policy"] == "cumulative"
    assert "total_drift_pass" not in first


def test_parent_reference_measurement_on_tiny_peft_model(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    from peft import LoraConfig, get_peft_model

    from durer.train.grpo import _save_adapter
    from durer.train.kl import (
        PARENT_ADAPTER_NAME,
        load_parent_adapter,
        measure_anchor_kl,
        reference_policy,
    )

    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    lora = LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"])
    model = get_peft_model(transformers.LlamaForCausalLM(config), lora)

    def set_lora_b(value: float) -> None:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "lora_B.default" in name:
                    p.fill_(value)

    set_lora_b(0.3)
    parent_dir = tmp_path / "parent"
    model.save_pretrained(parent_dir)

    ids = torch.randint(0, 64, (3, 10))
    batches = [
        {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "prompt_len": 4,
            "comp_mask": torch.ones((3, 6), dtype=torch.float32),
        }
    ]
    device = torch.device("cpu")

    def measure(parent: str | None) -> dict[str, float]:
        return measure_anchor_kl(
            model=model,
            adapter=model,
            adapter_type="lora",
            device=device,
            anchor_batches=batches,
            parent_adapter_name=parent,
        )

    parent_vs_base = measure(None)
    assert load_parent_adapter(model, parent_dir) == PARENT_ADAPTER_NAME
    assert model.active_adapter == "default"

    same = measure(PARENT_ADAPTER_NAME)
    assert same["kl_vs_parent"] == pytest.approx(0.0, abs=1e-6)
    assert same["anchor_kl"] == same["kl_vs_parent"]
    assert same["kl_vs_base"] == pytest.approx(parent_vs_base["kl_vs_base"], rel=1e-5)

    set_lora_b(-0.5)
    cand = measure(PARENT_ADAPTER_NAME)
    assert cand["kl_vs_parent"] > 0.0
    assert cand["tv_vs_parent"] <= math.sqrt(cand["kl_vs_parent"] / 2) + 1e-7
    assert cand["tv_vs_base"] <= parent_vs_base["tv_vs_base"] + cand["tv_vs_parent"] + 1e-7
    assert model.active_adapter == "default"
    # Training order: build the loss graph, read the parent policy, then backpropagate.
    loss = model(input_ids=ids).logits.pow(2).mean()
    with reference_policy(model, model, "lora", PARENT_ADAPTER_NAME), torch.no_grad():
        model(input_ids=ids)
    loss.backward()
    for name, p in model.named_parameters():
        has_grad = p.grad is not None and bool(p.grad.abs().sum() > 0)
        assert has_grad == ("lora_" in name and ".default." in name), name
    # Switching to the parent and back must leave only the candidate trainable.
    grads = {n: p.requires_grad for n, p in model.named_parameters() if "lora_" in n}
    assert all(v for n, v in grads.items() if ".default." in n)
    assert not any(v for n, v in grads.items() if f".{PARENT_ADAPTER_NAME}." in n)

    out = tmp_path / "saved"
    _save_adapter(adapter=model, model=model, adapter_type="lora", save_dir=out)
    assert (out / "adapter_config.json").exists()
    assert not (out / PARENT_ADAPTER_NAME).exists()


def test_test_slices_are_disjoint_stable_and_bounded() -> None:
    from durer.train.splits import select_split_slice

    rows = [{"id": f"test:{i}"} for i in range(100)]
    slices = [select_split_slice(rows, slice_index=k, slice_size=25) for k in range(4)]
    ids = [r["id"] for sl in slices for r in sl]
    assert len(ids) == len(set(ids)) == 100
    assert select_split_slice(rows, slice_index=2, slice_size=25) == slices[2]
    with pytest.raises(ValueError, match="pool has 100"):
        select_split_slice(rows, slice_index=4, slice_size=25)


def test_loop_reads_a_fresh_slice_every_round(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, seed=1, test_slicing={"enabled": True, "offset": 2})
    summary = run_loop(cfg, dry_run=True)
    assert [_promotion(summary, r)["test_slice_index"] for r in (1, 2, 3)] == [5, 6, 7]


def test_text2sql_heldout_pool_is_disjoint_from_training_rows() -> None:
    from durer.tasks.text2sql import Text2SQLTask

    ctx = "CREATE TABLE t (x INTEGER); INSERT INTO t VALUES (1), (2);"

    def row(i: int, prompt: str) -> dict[str, object]:
        return {"id": i, "sql_context": ctx, "sql": "SELECT x FROM t", "sql_prompt": prompt}

    train_rows = [row(i, f"question {i}") for i in range(30)]
    # The first pool candidate repeats a training question and must be dropped.
    train_rows += [row(30, "question 0")] + [row(i, f"question {i}") for i in range(31, 60)]
    task = Text2SQLTask(
        name="text2sql_unit",
        train_size=20,
        dev_size=6,
        anchor_size=4,
        heldout_size=20,
        rows_loader=lambda split: train_rows if split == "train" else [],
    )
    splits = task.splits(seed=0)
    seen = {r["question"] for name in ("train", "dev", "anchor") for r in splits[name]}
    pool = splits["test"]
    assert len(pool) == 20
    assert {r["question"].rsplit("Request: ", 1)[1] for r in pool} == {
        f"question {i}" for i in range(31, 51)
    }
    assert not seen & {r["question"] for r in pool}
    assert all(r["id"].startswith("test:") for r in pool)


def test_per_round_tv_cap_checks_drift_before_any_test_row_is_read(tmp_path: Path) -> None:
    """ADR-0011 Amendment 1: a round over its TV cap is stopped before it reads a slice."""
    # dry_run_kl 0.003 -> round TV sqrt(0.003 / 2) = 0.0387.
    gate = {"z_threshold": 2.0, "min_n": 30, "drift_policy": "per_round"}
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    blocked = run_loop(
        _cfg(tmp_path / "a", rounds=1, gate={**gate, "per_round_tv_cap": 0.03}), dry_run=True
    )
    root = Path(blocked["ledger_path"]).parent
    entries = [json.loads(line) for line in (root / "ledger.jsonl").read_text().splitlines()]
    stages = {e["stage"]: e for e in entries}
    assert stages["drift_precheck"]["status"] == "failed"
    assert stages["round_complete"]["status"] == "rejected_by_drift_precheck"
    assert "base_test_eval" not in stages and not (root / "round_01" / "cand_test").exists()

    passed = run_loop(
        _cfg(tmp_path / "b", rounds=1, gate={**gate, "per_round_tv_cap": 0.041}), dry_run=True
    )
    promo = _promotion(passed, 1)
    assert promo["per_round_tv"] == pytest.approx(math.sqrt(0.003 / 2))
    assert promo["per_round_tv_pass"] and promo["promote"]
    assert promo["drift_envelope"] == "total_tv_le_measured_chain"

    # Three rounds at 0.1 each could drift 0.3 > 0.205: the envelope theorem would not apply.
    (tmp_path / "c").mkdir()
    with pytest.raises(ValueError, match="per_round_tv_cap"):
        run_loop(_cfg(tmp_path / "c", gate={**gate, "per_round_tv_cap": 0.1}), dry_run=True)


def test_init_adapter_expands_out_root_and_must_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Experiments that continue a finished run name its adapter as ${OUT_ROOT}/loop/..."""
    monkeypatch.setenv("OUT_ROOT", str(tmp_path / "drive"))
    cfg = {
        "run_id": "r4",
        "model": "Qwen/Qwen3-0.6B",
        "task": "arithmetic",
        "adapter_type": "lora",
        "rounds": 1,
        "dev_only": True,
        "init_adapter": "${OUT_ROOT}/loop/run/seed_0/round_03/train/step_0060",
    }
    path = tmp_path / "r4.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(FileNotFoundError, match=str(tmp_path / "drive" / "loop" / "run")):
        run_loop(path, dry_run=False, out_root_override=tmp_path / "out")


def test_select_checkpoint_by_tv_and_loop_select_by_tv(tmp_path: Path) -> None:
    """PR-080: select checkpoints by measured round TV rather than KL budget."""
    from durer.train.select_checkpoint import select_checkpoint_by_tv

    run_dir = tmp_path / "train"
    for step in (10, 20, 30):
        (run_dir / f"step_{step:04d}").mkdir(parents=True)
    rows = [
        {"step": 10, "anchor_kl": 0.12, "round_tv": 0.025},
        {"step": 20, "anchor_kl": 0.30, "tv_vs_parent": 0.055},
        {"step": 30, "anchor_kl": 0.50, "round_tv": 0.090},
    ]
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    sel = select_checkpoint_by_tv(run_dir, tv_cap=0.068)
    assert sel is not None
    assert sel["step"] == 20
    assert sel["round_tv"] == pytest.approx(0.055)
    assert select_checkpoint_by_tv(run_dir, tv_cap=0.01) is None

    # select_by='tv' requires per_round_tv_cap.
    (tmp_path / "bad").mkdir()
    with pytest.raises(ValueError, match="per_round_tv_cap"):
        run_loop(_cfg(tmp_path / "bad", gate={"select_by": "tv"}), dry_run=True)

    # Full dry run with select_by='tv' records selection mode and TV.
    (tmp_path / "ok").mkdir()
    summary = run_loop(
        _cfg(
            tmp_path / "ok",
            rounds=2,
            gate={
                "drift_policy": "per_round",
                "per_round_tv_cap": 0.068,
                "select_by": "tv",
            },
        ),
        dry_run=True,
    )
    assert summary["select_by"] == "tv"
    entries = LoopLedger(summary["ledger_path"]).load_entries()
    sels = [e for e in entries if e["stage"] == "select_checkpoint"]
    assert sels and sels[0]["metrics"]["select_by"] == "tv"
    assert sels[0]["metrics"]["train_round_tv"] == pytest.approx(math.sqrt(0.003 / 2))
