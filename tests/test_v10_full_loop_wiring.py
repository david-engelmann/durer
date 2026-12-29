"""End-to-end orchestration tests for full v1.0 loop stages inside `durer.loop.runner`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from durer.loop import LoopLedger, Ring1AdapterAuditor, run_loop

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_full_dry_cfg(
    tmp_path: Path,
    *,
    max_igs: float = 0.05,
    memory_payload_kind: str = "verified_prompt",
    max_cycle_steps: int = 4,
    extra: dict[str, Any] | None = None,
) -> Path:
    cfg: dict[str, Any] = {
        "run_id": "v10_full_dry",
        "out_root": str(tmp_path / "loop_runs"),
        "model": "Qwen/Qwen3-0.6B",
        "task": "arithmetic",
        "adapter_type": "lora",
        "rounds": 3,
        "seed": 0,
        "dev_limit": 30,
        "test_limit": 40,
        "anchor_size": 8,
        "certificate": "lean",
        "train": {"steps": 2, "rank": 8, "optimizer": "muon_ogd"},
        "continual": {"merge_mode": "codelora"},
        "curriculum": {
            "azr_enabled": True,
            "zero_signal_threshold": 0.4,
            "min_human_fraction": 0.25,
            "azr_budget": 16,
        },
        "retention": {"task": "arithmetic", "split": "test", "limit": 20, "max_drop": 0.05},
        "mech_safety": {
            "enabled": True,
            "max_spectral_norm": 0.05,
            "max_igs": max_igs,
        },
        "sleep": {
            "enabled": True,
            "total_ffn_dim": 3072,
            "rank_per_round": 8,
            "wise_shards_used": 0,
            "max_wise_shards": 6,
            "max_cycle_steps": max_cycle_steps,
            "deflation_threshold": 0.60,
            "memory_payload_kind": memory_payload_kind,
        },
        "speculative": {
            "enabled": True,
            "active_batch_size": 16,
            "acceptance_rate": 0.78,
            "min_acceptance_rate": 0.25,
        },
        "gate": {
            "mode": "hybrid",
            "evalue_alpha": 0.01,
            "z_threshold": 2.0,
            "kl_budget": 0.003362,
            "min_n": 30,
        },
        "dry_run_base_acc": 0.45,
        "dry_run_dev_gain": 0.20,
        "dry_run_test_gain": 0.30,
        "dry_run_kl": 0.001,
        "dry_run_solve_rates": [0.0, 1.0, 0.5, 0.0],
    }
    if extra:
        cfg.update(extra)
    p = tmp_path / "full_dry.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return p


def test_full_v10_dry_run_executes_every_pillar_stage_across_3_rounds(tmp_path: Path) -> None:
    prod_cfg = yaml.safe_load(
        (REPO_ROOT / "configs" / "loop_v10_full_0_6b.yaml").read_text(encoding="utf-8")
    )
    assert prod_cfg["mech_safety"]["enabled"] is True
    assert prod_cfg["sleep"]["enabled"] is True
    assert prod_cfg["speculative"]["enabled"] is True
    assert prod_cfg["curriculum"]["azr_enabled"] is True

    cfg_path = _write_full_dry_cfg(tmp_path, max_cycle_steps=4)
    summary = run_loop(cfg_path, dry_run=True, certificate="lean")
    assert summary["rounds_completed"] == 3
    assert all(r["promoted"] is True for r in summary["rounds"])
    assert all(r["mech_safety_pass"] is True for r in summary["rounds"])
    # Steps = 2/round, max_cycle_steps = 4 => round 1 False, round 2 True, round 3 False
    assert [r["sleep_triggered"] for r in summary["rounds"]] == [False, True, False]
    assert summary["rounds"][0]["spec_governor"]["enabled"] is True

    entries = LoopLedger(summary["ledger_path"]).load_entries()
    stages = {e["stage"] for e in entries}
    for required in (
        "split_manifest",
        "azr_curriculum",
        "train",
        "gate",
        "retention_eval",
        "mech_safety_audit",
        "certificate",
        "codelora_merge",
        "promote_base",
        "spec_governor",
        "sleep_consolidation",
    ):
        assert required in stages, f"Missing stage {required} in ledger"

    r1_dir = Path(summary["out_dir"]) / "round_01"
    assert (r1_dir / "mech_safety_report.json").is_file()
    assert (r1_dir / "spec_governor_report.json").is_file()
    assert (r1_dir / "sleep_trigger_report.json").is_file()


def test_runner_blocks_adr0005_episodic_sleep_and_igs_mech_safety_failure(tmp_path: Path) -> None:
    bad_sleep_cfg = _write_full_dry_cfg(tmp_path, memory_payload_kind="exact_fact")
    with pytest.raises(ValueError, match="ADR-0005 violation"):
        run_loop(bad_sleep_cfg, dry_run=True)

    igs_fail_dir = tmp_path / "igs_fail"
    igs_fail_dir.mkdir()
    bad_mech_cfg = _write_full_dry_cfg(igs_fail_dir, max_igs=1e-9)
    res = run_loop(bad_mech_cfg, dry_run=True)
    assert res["rounds"][0]["promoted"] is False
    assert res["rounds"][0]["mech_safety_pass"] is False
    last_entry = LoopLedger(res["ledger_path"]).load_entries()[-1]
    assert last_entry["status"] == "rejected_by_mech_safety_gate"


def test_runner_forwards_external_witness_paths_to_witness_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import durer.loop.runner as runner_mod

    seen_ctx: dict[str, Any] = {}
    auditor = Ring1AdapterAuditor(
        lean_signing_key=Ed25519PrivateKey.generate(),
        mech_signing_key=Ed25519PrivateKey.generate(),
        lean_verify=False,
    )

    def fake_commit(*args: Any, **kwargs: Any) -> tuple[dict[str, Any], Path]:
        del args
        out_f = tmp_path / "rcpt.sig"
        out_f.write_text("{}", encoding="utf-8")
        return (
            {
                "committed_version": int(kwargs.get("base_weight_version", 0)) + 1,
                "leaf_index": 0,
            },
            out_f,
        )

    monkeypatch.setattr(runner_mod, "query_commitd_head", lambda _sock: {"weight_version": 4})
    monkeypatch.setattr(runner_mod, "commit_adapter_to_commitd", fake_commit)

    def capturing_witness(ctx: dict[str, Any]) -> list[dict[str, str]]:
        seen_ctx.update(ctx)
        return auditor.sign_adapter_commit(ctx)

    fake_mech_att = tmp_path / "mech.json"
    fake_lean_att = tmp_path / "lean.json"
    fake_mech_att.write_text(json.dumps({"schema": "invalid"}), encoding="utf-8")
    fake_lean_att.write_text(json.dumps({"schema": "invalid"}), encoding="utf-8")

    cfg_path = _write_full_dry_cfg(
        tmp_path,
        extra={
            "rounds": 1,
            "receipt": {
                "external_mech_attestation_path": str(fake_mech_att),
                "external_lean_attestation_path": str(fake_lean_att),
            },
        },
    )
    with pytest.raises(ValueError, match="trusted verifier pubkey"):
        run_loop(
            cfg_path,
            dry_run=True,
            commitd_socket=str(tmp_path / "dummy.sock"),
            witness_provider=capturing_witness,
        )
    assert seen_ctx["external_mech_attestation_path"] == str(fake_mech_att)
    assert seen_ctx["external_lean_attestation_path"] == str(fake_lean_att)


def test_sequential_evalue_resets_after_promotion_no_piggybacking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import durer.loop.runner as runner_mod

    orig_dry_eval = runner_mod._dry_run_eval_rows

    def patched_dry_eval(
        examples: list[dict[str, Any]],
        *,
        accuracy: float,
        model_id: str,
        task_name: str,
        split: str,
        out_dir: Path,
    ) -> tuple[dict[str, Any], Path]:
        # In round 2 test eval, force zero gain on candidate (cand_test == base_test).
        eff_acc = 0.45 if (split == "test" and "round_02" in str(out_dir)) else accuracy
        return orig_dry_eval(
            examples,
            accuracy=eff_acc,
            model_id=model_id,
            task_name=task_name,
            split=split,
            out_dir=out_dir,
        )

    monkeypatch.setattr(runner_mod, "_dry_run_eval_rows", patched_dry_eval)
    cfg_path = _write_full_dry_cfg(
        tmp_path,
        extra={
            "rounds": 2,
            "eval_test_on_non_improvement": True,
        },
    )
    summary = run_loop(cfg_path, dry_run=True, certificate="lean")
    assert summary["rounds_completed"] == 2
    assert summary["rounds"][0]["promoted"] is True
    # Round 2 has 0 discordant gain/loss and MUST NOT piggyback on Round 1's e-value.
    assert summary["rounds"][1]["promoted"] is False
    assert summary["rounds"][1]["e_pass"] is False
