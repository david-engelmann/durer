"""Unattended outer RSI orchestration loop (`durer loop`) with strict split isolation."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from durer import _native
from durer.loop.self_hpo import SelfHPOController, default_candidate_patches
from durer.loop.state import LoopLedger
from durer.loop.witness import build_local_witness_provider
from durer.prover_agent.lean_env import SubprocessLeanTacticEnv
from durer.prover_agent.static_gate import audit_solution_source
from durer.sync_plugins.adapter_attestation import (
    build_adapter_attestation,
    commit_adapter_to_commitd,
    query_commitd_head,
)
from durer.tasks import SyntheticArithmeticTask, get_task
from durer.tasks.azr_synth import (
    DEFAULT_ZERO_SIGNAL_THRESHOLD,
    MIN_HUMAN_ANCHOR_FRACTION,
    build_frontier_curriculum,
    evaluate_frontier_stats,
    synthesize_azr_code_examples,
    synthesize_azr_sql_examples,
)
from durer.train.certificate import generate_solution_lean, measure_certificate_metrics
from durer.train.eval_gsm8k import evaluate_task
from durer.train.gate import (
    DEFAULT_EVALUE_ALPHA,
    DEFAULT_KL_BUDGET,
    _load_eval_rows,
    promotion_decision,
    sequential_e_process,
)
from durer.train.grpo import run_grpo
from durer.train.kl import measure_adapter_anchor_kl
from durer.train.mech_audit_torch import audit_adapter_svd_concentration
from durer.train.multiseed import combine_multiseed_decisions
from durer.train.select_checkpoint import final_info, select_checkpoint
from durer.train.splits import select_split_examples, write_split_manifest


def _budget_remaining_min(t0: float, max_wall_min: float | None) -> float | None:
    if max_wall_min is None:
        return None
    return max(0.0, float(max_wall_min) - (time.time() - t0) / 60.0)


def _write_eval_artifacts(
    out_dir: Path,
    rows: list[dict[str, Any]],
    *,
    summary: dict[str, Any],
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_path = out_dir / "eval.jsonl"
    eval_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return eval_path


def _dry_run_eval_rows(
    examples: list[dict[str, Any]],
    *,
    accuracy: float,
    model_id: str,
    task_name: str,
    split: str,
    out_dir: Path,
) -> tuple[dict[str, Any], Path]:
    n = len(examples)
    n_correct = round(max(0.0, min(1.0, accuracy)) * n)
    rows: list[dict[str, Any]] = []
    for pos, ex in enumerate(examples):
        ok = pos < n_correct
        rows.append(
            {
                "idx": int(ex["idx"]),
                "id": ex.get("id", f"{split}:{ex['idx']}"),
                "question": ex["question"],
                "reference": "0",
                "completion": "#### 0" if ok else "#### -1",
                "pred": "0" if ok else "-1",
                "correct": ok,
                "n_tokens": 4,
                "truncated": False,
            }
        )
    summary = {
        "task": task_name,
        "model": model_id,
        "device": "dry_run",
        "dtype": "none",
        "n": n,
        "accuracy": n_correct / n if n else 0.0,
        "split": split,
    }
    eval_path = _write_eval_artifacts(out_dir, rows, summary=summary)
    return summary, eval_path


def _dry_run_train(
    train_dir: Path,
    *,
    kl_val: float,
    steps: int,
) -> Path:
    train_dir.mkdir(parents=True, exist_ok=True)
    step_dir = train_dir / f"step_{steps:04d}"
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / "tinylora.json").write_text(
        json.dumps({"u": 4, "rank": 2, "v": [0.01, -0.01, 0.0, 0.02]}, indent=2) + "\n",
        encoding="utf-8",
    )
    final_dir = train_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    (final_dir / "tinylora.json").write_text(
        (step_dir / "tinylora.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    metrics_rows = [
        {"step": s, "reward_mean": 0.5, "anchor_kl": kl_val, "max_logit_shift": 0.01}
        for s in range(1, steps + 1)
    ]
    (train_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in metrics_rows) + "\n",
        encoding="utf-8",
    )
    (train_dir / "summary.json").write_text(
        json.dumps(
            {
                "steps_completed": steps,
                "last_anchor_kl": kl_val,
                "last_max_logit_shift": 0.01,
                "final_dir": str(final_dir),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return train_dir


def _make_dry_hpo_evaluator(
    *,
    best_patch_id: str,
    base_scores: Any,
    hpo_gain: float,
    rng: Any,
) -> Callable[[Any], Any]:
    import numpy as np

    def _eval(patch: Any) -> Any:
        if patch.patch_id == best_patch_id:
            noise = rng.normal(0.0, 0.03, size=len(base_scores))
            return np.clip(base_scores + hpo_gain + noise, 0.0, 1.0)
        return base_scores.copy()

    return _eval


def _make_live_hpo_evaluator(
    *,
    model_id: str,
    task_name: str,
    adapter_type: str,
    adapter_path: str | None,
    hpo_limit: int,
    round_seed: int,
    eval_batch_size: int,
    eval_max_new_tokens: int | None,
    round_dir: Path,
    ordered_idxs: list[int],
    resume: bool,
) -> Callable[[Any], Any]:
    import numpy as np

    def _eval(patch: Any) -> Any:
        evaluate_task(
            model_id=model_id,
            task_name=task_name,
            adapter_type=adapter_type,
            adapter_path=adapter_path,
            split="dev",
            limit=hpo_limit,
            seed=round_seed,
            batch_size=eval_batch_size,
            max_new_tokens=patch.max_new_tokens or eval_max_new_tokens,
            out_dir=round_dir / "h_step" / patch.patch_id,
            resume=resume,
        )
        c_rows = _load_eval_rows(round_dir / "h_step" / patch.patch_id / "eval.jsonl")
        return np.array(
            [1.0 if c_rows.get(i, False) else 0.0 for i in ordered_idxs],
            dtype=np.float64,
        )

    return _eval


def run_loop(
    config_path: str | Path,
    *,
    resume: bool = False,
    dry_run: bool = False,
    certificate: str | None = None,
    lean_verify: bool | None = None,
    lean_env: Any = None,
    fail_after_stage: str | None = None,
    witness_provider: Callable[[dict[str, Any]], list[dict[str, str]]] | None = None,
    commitd_socket: str | Path | None = None,
    lean_witness_key: str | Path | None = None,
    mech_witness_key: str | Path | None = None,
    seed_override: int | None = None,
    out_root_override: str | Path | None = None,
    out_root_base: str | Path | None = None,
) -> dict[str, Any]:
    """Execute bounded RSI loop with ledger persistence, `--resume`, and test-split isolation."""
    cfg_path = Path(config_path)
    cfg: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    run_id = str(cfg.get("run_id") or cfg_path.stem)
    out_root = (
        Path(out_root_override)
        if out_root_override is not None
        else Path(out_root_base if out_root_base is not None else cfg.get("out_root", "runs/loop"))
        / run_id
    )
    out_root.mkdir(parents=True, exist_ok=True)
    ledger = LoopLedger(out_root / "ledger.jsonl")
    completed = ledger.completed_map() if resume else {}

    model_id = str(cfg.get("model", "Qwen/Qwen3-0.6B"))
    task_name = str(cfg.get("task", "gsm8k"))
    adapter_type = str(cfg.get("adapter_type", "tinylora"))
    rounds = int(cfg.get("rounds", 1))
    seed = int(seed_override) if seed_override is not None else int(cfg.get("seed", 0))
    dev_limit = cfg.get("dev_limit")
    test_limit = cfg.get("test_limit")
    anchor_size = int(cfg.get("anchor_size", 32))
    eval_batch_size = int(cfg.get("eval_batch_size", 16))
    eval_max_new_tokens = cfg.get("eval_max_new_tokens")
    max_wall_min = cfg.get("max_wall_min")
    if max_wall_min is not None:
        max_wall_min = float(max_wall_min)
    eval_test_on_non_improvement = bool(cfg.get("eval_test_on_non_improvement", False))
    certificate_mode = str(
        certificate if certificate is not None else cfg.get("certificate", "none")
    )
    if certificate_mode not in {"none", "lean"}:
        raise ValueError(f"Unsupported certificate mode: {certificate_mode!r}")
    effective_lean_verify = (
        bool(cfg.get("certificate_verify", False)) if lean_verify is None else bool(lean_verify)
    )

    train_cfg: dict[str, Any] = dict(cfg.get("train", {}))
    gate_cfg: dict[str, Any] = dict(cfg.get("gate", {}))
    kl_budget = float(gate_cfg.get("kl_budget", DEFAULT_KL_BUDGET))
    select_kl_margin = float(gate_cfg.get("select_kl_margin", 1.0))
    if not (0.0 < select_kl_margin <= 1.0):
        raise ValueError(f"gate.select_kl_margin must be in (0, 1], got {select_kl_margin}")
    z_threshold = float(gate_cfg.get("z_threshold", 2.0))
    min_n = int(gate_cfg.get("min_n", 30))
    gate_mode = str(gate_cfg.get("mode", "z_score"))
    if gate_mode not in {"z_score", "anytime_evalue", "hybrid"}:
        raise ValueError(
            f"gate.mode must be 'z_score', 'anytime_evalue', or 'hybrid', got {gate_mode!r}"
        )
    evalue_alpha = float(gate_cfg.get("evalue_alpha", DEFAULT_EVALUE_ALPHA))
    gate_anchor_max_new_tokens = int(gate_cfg.get("anchor_max_new_tokens", 64))

    curriculum_cfg: dict[str, Any] = dict(cfg.get("curriculum", {}))
    azr_enabled = bool(curriculum_cfg.get("azr_enabled", False))
    zero_signal_threshold = float(
        curriculum_cfg.get("zero_signal_threshold", DEFAULT_ZERO_SIGNAL_THRESHOLD)
    )
    min_human_fraction = float(curriculum_cfg.get("min_human_fraction", MIN_HUMAN_ANCHOR_FRACTION))
    azr_budget = int(curriculum_cfg.get("azr_budget", 24))

    mech_safety_cfg: dict[str, Any] = dict(cfg.get("mech_safety") or {})
    sleep_cfg: dict[str, Any] = dict(cfg.get("sleep") or {})
    spec_cfg: dict[str, Any] = dict(cfg.get("speculative") or {})
    sleep_route: dict[str, Any] | None = None
    if sleep_cfg.get("enabled"):
        payload_kind = str(sleep_cfg.get("memory_payload_kind", "verified_prompt"))
        sleep_route = json.loads(_native.route_memory_payload_json(payload_kind))
        if not sleep_route.get("allow_parametric_bake"):
            raise ValueError(
                f"ADR-0005 violation: sleep.memory_payload_kind={payload_kind!r} routes to "
                f"{sleep_route.get('route')!r} and cannot be baked into parametric weights"
            )

    if dry_run:
        task: Any = SyntheticArithmeticTask(
            train_size=120,
            dev_size=max(int(dev_limit or 40), 40),
            anchor_size=max(anchor_size, 8),
            test_size=max(int(test_limit or 40), 40),
        )
        effective_task_name = task.name
    else:
        task = get_task(task_name)
        effective_task_name = task.name

    t0 = time.time()
    active_adapter_path: str | None = cfg.get("init_adapter")
    active_adapter_type: str = adapter_type if active_adapter_path else "none"
    hpo_cfg = cfg.get("self_hpo")
    hpo_enabled = bool(isinstance(hpo_cfg, dict) and hpo_cfg.get("enabled"))
    hpo_ctrl = (
        SelfHPOController(
            seed=seed,
            z_threshold=float(hpo_cfg.get("z_threshold", z_threshold)),
        )
        if hpo_enabled
        else None
    )
    if resume:
        for (r_idx, st_name), entry in sorted(completed.items()):
            if st_name == "promote_base" and entry.get("artifacts", {}).get("active_adapter_path"):
                active_adapter_path = str(entry["artifacts"]["active_adapter_path"])
                active_adapter_type = str(
                    entry["artifacts"].get("active_adapter_type", adapter_type)
                )
                _ = r_idx

    round_summaries: list[dict[str, Any]] = []
    round_discordant_pairs: list[tuple[int, int]] = []
    since_promotion_pairs: list[tuple[int, int]] = []
    seq_e_summary: dict[str, Any] | None = None
    cumulative_steps_since_sleep = 0
    cumulative_protected_rank = 0
    next_round_force_soap = False

    for round_idx in range(1, rounds + 1):
        rem_min = _budget_remaining_min(t0, max_wall_min)
        if rem_min is not None and rem_min <= 0.0 and not dry_run:
            ledger.record(
                round_idx,
                "budget_stop",
                status="stopped",
                metrics={"elapsed_min": round((time.time() - t0) / 60.0, 2)},
            )
            break

        round_dir = out_root / f"round_{round_idx:02d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        round_seed = seed + round_idx - 1

        def _maybe_crash(stage_name: str) -> None:
            if fail_after_stage == stage_name:
                raise RuntimeError(f"Simulated crash after stage {stage_name!r}")

        # 1. split_manifest (test split NOT loaded until dev check passes; manifest IDs only)
        if (round_idx, "split_manifest") in completed:
            manifest_entry = completed[(round_idx, "split_manifest")]
            manifest_path = Path(manifest_entry["artifacts"]["manifest_path"])
            all_splits = task.splits(seed=round_seed)
            manifest_sha = manifest_entry["metrics"].get("manifest_sha256")
        else:
            if hasattr(task, "split_manifest_and_splits"):
                try:
                    manifest, all_splits = task.split_manifest_and_splits(
                        seed=round_seed,
                        anchor_size=anchor_size,
                    )
                except TypeError:
                    manifest, all_splits = task.split_manifest_and_splits(seed=round_seed)
            else:
                all_splits = task.splits(seed=round_seed)
                manifest = {"task": effective_task_name, "manifest_sha256": None}
            manifest_path = write_split_manifest(manifest, round_dir / "split_manifest.json")
            manifest_sha = manifest.get("manifest_sha256")
            ledger.record(
                round_idx,
                "split_manifest",
                metrics={"manifest_sha256": manifest_sha},
                artifacts={"manifest_path": str(manifest_path)},
            )
        _maybe_crash("split_manifest")

        # 2. base_dev_eval
        dev_eval_limit = int(dev_limit) if dev_limit is not None else None
        if (round_idx, "base_dev_eval") in completed:
            e = completed[(round_idx, "base_dev_eval")]
            base_dev_acc = float(e["metrics"]["accuracy"])
        else:
            if dry_run:
                dev_examples = select_split_examples(
                    all_splits["dev"], limit=dev_eval_limit, seed=round_seed
                )
                base_dev_acc = float(cfg.get("dry_run_base_acc", 0.50))
                base_dev_sum, base_dev_path = _dry_run_eval_rows(
                    dev_examples,
                    accuracy=base_dev_acc,
                    model_id=model_id,
                    task_name=effective_task_name,
                    split="dev",
                    out_dir=round_dir / "base_dev",
                )
            else:
                base_dev_sum = evaluate_task(
                    model_id=model_id,
                    task_name=effective_task_name,
                    adapter_type=active_adapter_type,
                    adapter_path=active_adapter_path,
                    split="dev",
                    limit=dev_eval_limit,
                    seed=round_seed,
                    batch_size=eval_batch_size,
                    max_new_tokens=eval_max_new_tokens,
                    out_dir=round_dir / "base_dev",
                    resume=resume,
                )
                base_dev_path = round_dir / "base_dev" / "eval.jsonl"
            base_dev_acc = float(base_dev_sum["accuracy"])
            ledger.record(
                round_idx,
                "base_dev_eval",
                metrics={"accuracy": base_dev_acc, "n": base_dev_sum["n"]},
                artifacts={"eval_jsonl": str(base_dev_path)},
            )
        _maybe_crash("base_dev_eval")

        # 2b. self_hpo H-step (optional harness co-evolution before P-step training)
        effective_train_cfg = dict(train_cfg)
        if hpo_ctrl is not None:
            h_step_path = round_dir / "h_step_summary.json"
            if (round_idx, "h_step") in completed:
                h_res = json.loads(h_step_path.read_text(encoding="utf-8"))
            else:
                base_temp = float(effective_train_cfg.get("temperature", 1.0))
                base_mnt = int(effective_train_cfg.get("max_new_tokens", 256))
                candidates = default_candidate_patches(
                    base_temperature=base_temp,
                    base_max_new_tokens=base_mnt,
                )
                if dry_run:
                    import numpy as np

                    rng = np.random.default_rng(round_seed)
                    n_hpo = int((hpo_cfg or {}).get("eval_limit", 30))
                    base_scores = np.full(n_hpo, base_dev_acc, dtype=np.float64)
                    hpo_gain = float(cfg.get("dry_run_hpo_gain", 0.15))
                    dry_eval = _make_dry_hpo_evaluator(
                        best_patch_id=candidates[0].patch_id,
                        base_scores=base_scores,
                        hpo_gain=hpo_gain,
                        rng=rng,
                    )
                    h_res = hpo_ctrl.run_h_step(
                        base_scores=base_scores,
                        evaluator=dry_eval,
                        candidates=candidates,
                        out_path=h_step_path,
                    )
                else:
                    import numpy as np

                    hpo_limit = int((hpo_cfg or {}).get("eval_limit", 24))
                    dev_rows = _load_eval_rows(base_dev_path)
                    ordered_idxs = sorted(dev_rows)[:hpo_limit]
                    base_scores = np.array(
                        [1.0 if dev_rows[i] else 0.0 for i in ordered_idxs],
                        dtype=np.float64,
                    )
                    live_eval = _make_live_hpo_evaluator(
                        model_id=model_id,
                        task_name=effective_task_name,
                        adapter_type=active_adapter_type,
                        adapter_path=active_adapter_path,
                        hpo_limit=hpo_limit,
                        round_seed=round_seed,
                        eval_batch_size=eval_batch_size,
                        eval_max_new_tokens=eval_max_new_tokens,
                        round_dir=round_dir,
                        ordered_idxs=ordered_idxs,
                        resume=resume,
                    )
                    h_res = hpo_ctrl.run_h_step(
                        base_scores=base_scores,
                        evaluator=live_eval,
                        candidates=candidates,
                        out_path=h_step_path,
                    )
                ledger.record(
                    round_idx,
                    "h_step",
                    metrics={
                        "ratified": h_res["ratified"],
                        "z_score": h_res["z_score"],
                        "gsme_cells": h_res["gsme_cells"],
                        "patch_id": h_res["best_patch"]["patch_id"],
                    },
                    artifacts={"h_step_summary": str(h_step_path)},
                )
            if h_res.get("ratified"):
                bp = h_res.get("best_patch", {})
                if bp.get("temperature") is not None:
                    effective_train_cfg["temperature"] = float(bp["temperature"])
                if bp.get("max_new_tokens") is not None:
                    effective_train_cfg["max_new_tokens"] = int(bp["max_new_tokens"])
            _maybe_crash("h_step")

        # 2c. Execution-grounded AZR frontier curriculum synthesis (optional)
        train_examples_override: list[dict[str, Any]] | None = None
        if azr_enabled:
            azr_path = round_dir / "azr_curriculum.json"
            if (round_idx, "azr_curriculum") in completed and azr_path.is_file():
                azr_rec = json.loads(azr_path.read_text(encoding="utf-8"))
                if isinstance(azr_rec.get("train_examples"), list):
                    train_examples_override = azr_rec["train_examples"]
            else:
                if dry_run:
                    solve_rates = [
                        float(x) for x in cfg.get("dry_run_solve_rates", [0.0, 1.0, 1.0, 0.0])
                    ]
                else:
                    dev_rows = _load_eval_rows(base_dev_path)
                    solve_rates = [1.0 if ok else 0.0 for ok in dev_rows.values()] or [0.0, 1.0]
                f_stats = evaluate_frontier_stats(
                    solve_rates,
                    zero_signal_threshold=zero_signal_threshold,
                )
                if f_stats["should_synthesize"] or round_idx >= 2:
                    if task_name == "text2sql":
                        syn_examples = synthesize_azr_sql_examples(
                            count=azr_budget,
                            seed=round_seed * 100 + 7,
                            difficulty=min(round_idx, 3),
                        )
                    else:
                        syn_examples = synthesize_azr_code_examples(
                            count=azr_budget,
                            seed=round_seed * 100 + 7,
                        )
                    human_train = list(all_splits["train"])
                    train_examples_override, mix_summary = build_frontier_curriculum(
                        human_train,
                        syn_examples,
                        target_n=len(human_train),
                        min_human_fraction=min_human_fraction,
                        seed=round_seed,
                    )
                    azr_payload = {
                        "round": round_idx,
                        "frontier_stats": f_stats,
                        "mix_summary": {k: v for k, v in mix_summary.items() if k != "items"},
                        "train_examples": train_examples_override,
                    }
                    azr_path.write_text(json.dumps(azr_payload, indent=2) + "\n", encoding="utf-8")
                    ledger.record(
                        round_idx,
                        "azr_curriculum",
                        metrics={
                            "zero_signal_frac": f_stats["zero_signal_frac"],
                            "human_count": mix_summary["human_count"],
                            "synthetic_count": mix_summary["synthetic_count"],
                            "human_fraction": mix_summary["human_fraction"],
                            "mix_sha256": mix_summary["mix_sha256"],
                        },
                        artifacts={"azr_curriculum_json": str(azr_path)},
                    )
        _maybe_crash("azr_curriculum")

        # 3. train
        if next_round_force_soap:
            effective_train_cfg["optimizer"] = "soap"
            next_round_force_soap = False
        round_lr_decay = float(effective_train_cfg.get("round_lr_decay", 1.0))
        round_lr = float(effective_train_cfg.get("lr", 1e-3)) * (round_lr_decay ** (round_idx - 1))
        train_dir = round_dir / "train"
        if (round_idx, "train") in completed:
            train_sum = completed[(round_idx, "train")]["metrics"]
        else:
            if dry_run:
                dry_kl = float(cfg.get("dry_run_kl", 0.001))
                steps = int(effective_train_cfg.get("steps", 2))
                _dry_run_train(train_dir, kl_val=dry_kl, steps=steps)
                train_sum = {"steps_completed": steps, "last_anchor_kl": dry_kl}
            else:
                rem_train_min = _budget_remaining_min(t0, max_wall_min)
                train_sum = run_grpo(
                    model_id=model_id,
                    task_name=effective_task_name,
                    adapter_type=adapter_type,
                    objective=str(effective_train_cfg.get("objective", "grpo")),
                    optimizer_type=str(effective_train_cfg.get("optimizer", "adam")),
                    u=int(effective_train_cfg.get("u", 13)),
                    rank=int(effective_train_cfg.get("rank", 8)),
                    lr=round_lr,
                    steps=int(effective_train_cfg.get("steps", 10)),
                    prompts_per_step=int(effective_train_cfg.get("prompts_per_step", 4)),
                    group_size=int(effective_train_cfg.get("group_size", 4)),
                    max_new_tokens=int(effective_train_cfg.get("max_new_tokens", 128)),
                    temperature=float(effective_train_cfg.get("temperature", 1.0)),
                    micro_batch=int(effective_train_cfg.get("micro_batch", 4)),
                    rollout_batch_size=int(effective_train_cfg.get("rollout_batch_size", 32)),
                    min_kept_groups=int(effective_train_cfg.get("min_kept_groups", 0)),
                    max_resample_rounds=int(effective_train_cfg.get("max_resample_rounds", 1)),
                    grad_clip=float(effective_train_cfg.get("grad_clip", 1.0)),
                    kl_every=int(effective_train_cfg.get("kl_every", 5)),
                    kl_beta=float(effective_train_cfg.get("kl_beta", 0.0)),
                    lr_decay=str(effective_train_cfg.get("lr_decay", "none")),
                    save_every=int(effective_train_cfg.get("save_every", 5)),
                    seed=int(effective_train_cfg.get("seed", round_seed)),
                    max_wall_min=rem_train_min,
                    out_dir=train_dir,
                    init_adapter=active_adapter_path,
                    resume=resume,
                    rollout_backend_url=effective_train_cfg.get("rollout_backend_url"),
                    rollout_concurrency=int(effective_train_cfg.get("rollout_concurrency", 16)),
                    train_examples_override=train_examples_override,
                )
            ledger.record(
                round_idx,
                "train",
                metrics={
                    "steps_completed": train_sum.get("steps_completed"),
                    "last_anchor_kl": train_sum.get("last_anchor_kl"),
                    "effective_lr": round_lr,
                },
                artifacts={"train_dir": str(train_dir)},
            )
        _maybe_crash("train")

        # 4. select_checkpoint
        if (round_idx, "select_checkpoint") in completed:
            sel_art = completed[(round_idx, "select_checkpoint")]["artifacts"]
            cand_adapter_path = str(sel_art["adapter_dir"])
        else:
            sel = select_checkpoint(train_dir, kl_budget=kl_budget * select_kl_margin)
            if sel is None and select_kl_margin < 1.0:
                sel = select_checkpoint(train_dir, kl_budget=kl_budget)
            if sel is not None:
                cand_adapter_path = str(sel["adapter_dir"])
                sel_step = sel["step"]
                sel_kl = sel["anchor_kl"]
            else:
                fin = final_info(train_dir)
                cand_adapter_path = str(fin["adapter_dir"])
                sel_step = "final"
                sel_kl = fin["anchor_kl"]
            ledger.record(
                round_idx,
                "select_checkpoint",
                metrics={"step": sel_step, "train_anchor_kl": sel_kl},
                artifacts={"adapter_dir": cand_adapter_path},
            )
        _maybe_crash("select_checkpoint")

        # 5. cand_dev_eval
        if (round_idx, "cand_dev_eval") in completed:
            cand_dev_acc = float(completed[(round_idx, "cand_dev_eval")]["metrics"]["accuracy"])
        else:
            if dry_run:
                dev_examples = select_split_examples(
                    all_splits["dev"], limit=dev_eval_limit, seed=round_seed
                )
                dev_gain = float(cfg.get("dry_run_dev_gain", 0.15))
                base_dev_acc_ref = float(cfg.get("dry_run_base_acc", 0.50))
                cand_dev_sum, cand_dev_path = _dry_run_eval_rows(
                    dev_examples,
                    accuracy=base_dev_acc_ref + dev_gain,
                    model_id=model_id,
                    task_name=effective_task_name,
                    split="dev",
                    out_dir=round_dir / "cand_dev",
                )
            else:
                cand_dev_sum = evaluate_task(
                    model_id=model_id,
                    task_name=effective_task_name,
                    adapter_type=adapter_type,
                    adapter_path=cand_adapter_path,
                    split="dev",
                    limit=dev_eval_limit,
                    seed=round_seed,
                    batch_size=eval_batch_size,
                    max_new_tokens=eval_max_new_tokens,
                    out_dir=round_dir / "cand_dev",
                    resume=resume,
                )
                cand_dev_path = round_dir / "cand_dev" / "eval.jsonl"
            cand_dev_acc = float(cand_dev_sum["accuracy"])
            ledger.record(
                round_idx,
                "cand_dev_eval",
                metrics={"accuracy": cand_dev_acc, "n": cand_dev_sum["n"]},
                artifacts={"eval_jsonl": str(cand_dev_path)},
            )
        _maybe_crash("cand_dev_eval")

        dev_improved = cand_dev_acc > base_dev_acc
        if not dev_improved and not eval_test_on_non_improvement:
            if (round_idx, "round_complete") not in completed:
                ledger.record(
                    round_idx,
                    "round_complete",
                    status="skipped_test_dev_not_improved",
                    metrics={"base_dev_acc": base_dev_acc, "cand_dev_acc": cand_dev_acc},
                )
            round_summaries.append(
                {
                    "round": round_idx,
                    "base_dev_acc": base_dev_acc,
                    "cand_dev_acc": cand_dev_acc,
                    "test_evaluated": False,
                    "promoted": False,
                }
            )
            continue

        # 6. base_test_eval (only reached after dev gate passes)
        test_eval_limit = int(test_limit) if test_limit is not None else None
        if (round_idx, "base_test_eval") in completed:
            base_test_path = Path(
                completed[(round_idx, "base_test_eval")]["artifacts"]["eval_jsonl"]
            )
            base_test_acc = float(completed[(round_idx, "base_test_eval")]["metrics"]["accuracy"])
        else:
            if dry_run:
                test_examples = select_split_examples(
                    all_splits["test"], limit=test_eval_limit, seed=round_seed
                )
                base_test_sum, base_test_path = _dry_run_eval_rows(
                    test_examples,
                    accuracy=float(cfg.get("dry_run_base_acc", 0.50)),
                    model_id=model_id,
                    task_name=effective_task_name,
                    split="test",
                    out_dir=round_dir / "base_test",
                )
            else:
                base_test_sum = evaluate_task(
                    model_id=model_id,
                    task_name=effective_task_name,
                    adapter_type=active_adapter_type,
                    adapter_path=active_adapter_path,
                    split="test",
                    limit=test_eval_limit,
                    seed=round_seed,
                    batch_size=eval_batch_size,
                    max_new_tokens=eval_max_new_tokens,
                    out_dir=round_dir / "base_test",
                    resume=resume,
                )
                base_test_path = round_dir / "base_test" / "eval.jsonl"
            base_test_acc = float(base_test_sum["accuracy"])
            ledger.record(
                round_idx,
                "base_test_eval",
                metrics={"accuracy": base_test_acc, "n": base_test_sum["n"]},
                artifacts={"eval_jsonl": str(base_test_path)},
            )
        _maybe_crash("base_test_eval")

        # 7. cand_test_eval
        if (round_idx, "cand_test_eval") in completed:
            cand_test_path = Path(
                completed[(round_idx, "cand_test_eval")]["artifacts"]["eval_jsonl"]
            )
            cand_test_acc = float(completed[(round_idx, "cand_test_eval")]["metrics"]["accuracy"])
        else:
            if dry_run:
                test_examples = select_split_examples(
                    all_splits["test"], limit=test_eval_limit, seed=round_seed
                )
                test_gain = float(cfg.get("dry_run_test_gain", 0.25))
                base_acc_ref = float(cfg.get("dry_run_base_acc", 0.50))
                cand_test_sum, cand_test_path = _dry_run_eval_rows(
                    test_examples,
                    accuracy=base_acc_ref + test_gain,
                    model_id=model_id,
                    task_name=effective_task_name,
                    split="test",
                    out_dir=round_dir / "cand_test",
                )
            else:
                cand_test_sum = evaluate_task(
                    model_id=model_id,
                    task_name=effective_task_name,
                    adapter_type=adapter_type,
                    adapter_path=cand_adapter_path,
                    split="test",
                    limit=test_eval_limit,
                    seed=round_seed,
                    batch_size=eval_batch_size,
                    max_new_tokens=eval_max_new_tokens,
                    out_dir=round_dir / "cand_test",
                    resume=resume,
                )
                cand_test_path = round_dir / "cand_test" / "eval.jsonl"
            cand_test_acc = float(cand_test_sum["accuracy"])
            ledger.record(
                round_idx,
                "cand_test_eval",
                metrics={"accuracy": cand_test_acc, "n": cand_test_sum["n"]},
                artifacts={"eval_jsonl": str(cand_test_path)},
            )
        _maybe_crash("cand_test_eval")

        # 8. gate (measures anchor KL directly inside the gate)
        promotion_path = round_dir / "cand_test" / "promotion.json"
        if (round_idx, "gate") in completed:
            gate_res = json.loads(promotion_path.read_text(encoding="utf-8"))
            pair = (
                int(gate_res.get("discordant_gain", 0)),
                int(gate_res.get("discordant_loss", 0)),
            )
            round_discordant_pairs.append(pair)
            since_promotion_pairs.append(pair)
            seq_e_summary = sequential_e_process(round_discordant_pairs, alpha=evalue_alpha)
        else:
            if dry_run:
                measured_kl = float(cfg.get("dry_run_kl", 0.001))
                measured_shift: float | None = 0.02
                kl_source = "dry_run_fake"
            else:
                kl_stats = measure_adapter_anchor_kl(
                    model_id=model_id,
                    adapter_type=adapter_type,
                    adapter_path=cand_adapter_path,
                    task_name=effective_task_name,
                    anchor_limit=min(anchor_size, 32),
                    max_new_tokens=gate_anchor_max_new_tokens,
                    micro_batch=int(train_cfg.get("micro_batch", 4)),
                    seed=round_seed,
                )
                measured_kl = float(kl_stats["anchor_kl"])
                measured_shift = float(kl_stats["max_logit_shift"])
                kl_source = "measured"

            gate_res = promotion_decision(
                base_test_path,
                cand_test_path,
                anchor_kl=measured_kl,
                max_logit_shift=measured_shift,
                anchor_kl_source=kl_source,
                z_threshold=z_threshold,
                kl_budget=kl_budget,
                min_n=min_n,
            )
            pair = (int(gate_res["discordant_gain"]), int(gate_res["discordant_loss"]))
            round_discordant_pairs.append(pair)
            since_promotion_pairs.append(pair)
            seq_e_summary = sequential_e_process(round_discordant_pairs, alpha=evalue_alpha)
            active_seq_e = sequential_e_process(since_promotion_pairs, alpha=evalue_alpha)
            positive_gain = bool(
                gate_res["delta"] > 0 and gate_res["discordant_gain"] > gate_res["discordant_loss"]
            )
            gate_res["gate_mode"] = gate_mode
            gate_res["evalue_alpha"] = evalue_alpha
            gate_res["cumulative_e_value"] = seq_e_summary["cumulative_e"]
            gate_res["since_promotion_e_value"] = active_seq_e["cumulative_e"]
            gate_res["cumulative_anytime_p_value"] = active_seq_e["anytime_p_value"]
            gate_res["e_pass"] = bool(positive_gain and active_seq_e["reject_null"])
            if gate_mode == "anytime_evalue":
                gate_res["promote"] = bool(
                    gate_res["n_pass"] and gate_res["kl_pass"] and gate_res["e_pass"]
                )
            elif gate_mode == "hybrid":
                gate_res["promote"] = bool(
                    gate_res["n_pass"]
                    and gate_res["kl_pass"]
                    and positive_gain
                    and (gate_res["z_pass"] or gate_res["e_pass"])
                )
            gate_res["task"] = effective_task_name
            gate_res["manifest_sha256"] = manifest_sha
            promotion_path.write_text(json.dumps(gate_res, indent=2) + "\n", encoding="utf-8")
            ledger.record(
                round_idx,
                "gate",
                metrics={
                    "promote": gate_res["promote"],
                    "gate_mode": gate_mode,
                    "delta": gate_res["delta"],
                    "z": gate_res["z"],
                    "mcnemar_p": gate_res["mcnemar_p"],
                    "e_value": gate_res.get("e_value"),
                    "cumulative_e_value": gate_res["cumulative_e_value"],
                    "since_promotion_e_value": gate_res["since_promotion_e_value"],
                    "e_pass": gate_res["e_pass"],
                    "anchor_kl": gate_res["anchor_kl"],
                    "anchor_kl_source": gate_res["anchor_kl_source"],
                },
                artifacts={"promotion_json": str(promotion_path)},
            )
        _maybe_crash("gate")

        promoted = bool(gate_res.get("promote", False))
        reject_reason = "rejected_by_gate"
        retention_cfg = cfg.get("retention")

        # 8b. cross-task retention anchor gate (optional)
        if promoted and isinstance(retention_cfg, dict) and retention_cfg.get("task"):
            ret_task_name = str(retention_cfg["task"])
            ret_split = str(retention_cfg.get("split", "test"))
            ret_limit = int(retention_cfg.get("limit", 40))
            ret_max_drop = float(retention_cfg.get("max_drop", 0.02))
            if (round_idx, "retention_eval") in completed:
                ret_metrics = completed[(round_idx, "retention_eval")]["metrics"]
                ret_pass = bool(ret_metrics.get("retention_pass", False))
            else:
                if dry_run:
                    ret_base_acc = float(cfg.get("dry_run_retention_base_acc", 0.70))
                    ret_delta = float(cfg.get("dry_run_retention_delta", 0.0))
                    ret_cand_acc = ret_base_acc + ret_delta
                else:
                    ret_base_dir = out_root / "retention_base"
                    ret_base_sum_p = ret_base_dir / "summary.json"
                    if ret_base_sum_p.is_file():
                        ret_base_sum = json.loads(ret_base_sum_p.read_text(encoding="utf-8"))
                    else:
                        ret_base_sum = evaluate_task(
                            model_id=model_id,
                            task_name=ret_task_name,
                            adapter_type=active_adapter_type,
                            adapter_path=active_adapter_path,
                            split=ret_split,
                            limit=ret_limit,
                            seed=seed,
                            batch_size=eval_batch_size,
                            max_new_tokens=eval_max_new_tokens,
                            out_dir=ret_base_dir,
                            resume=resume,
                        )
                    ret_cand_sum = evaluate_task(
                        model_id=model_id,
                        task_name=ret_task_name,
                        adapter_type=adapter_type,
                        adapter_path=cand_adapter_path,
                        split=ret_split,
                        limit=ret_limit,
                        seed=seed,
                        batch_size=eval_batch_size,
                        max_new_tokens=eval_max_new_tokens,
                        out_dir=round_dir / "retention_cand",
                        resume=resume,
                    )
                    ret_base_acc = float(ret_base_sum["accuracy"])
                    ret_cand_acc = float(ret_cand_sum["accuracy"])
                    ret_delta = ret_cand_acc - ret_base_acc

                ret_pass = bool(ret_delta >= -ret_max_drop - 1e-12)
                gate_res["retention_task"] = ret_task_name
                gate_res["retention_base_acc"] = ret_base_acc
                gate_res["retention_cand_acc"] = ret_cand_acc
                gate_res["retention_delta"] = ret_delta
                gate_res["retention_max_drop"] = ret_max_drop
                gate_res["retention_pass"] = ret_pass
                if not ret_pass:
                    gate_res["promote"] = False
                promotion_path.write_text(json.dumps(gate_res, indent=2) + "\n", encoding="utf-8")
                ledger.record(
                    round_idx,
                    "retention_eval",
                    status="ok" if ret_pass else "failed",
                    metrics={
                        "retention_task": ret_task_name,
                        "base_acc": ret_base_acc,
                        "cand_acc": ret_cand_acc,
                        "delta": ret_delta,
                        "max_drop": ret_max_drop,
                        "retention_pass": ret_pass,
                    },
                    artifacts={"promotion_json": str(promotion_path)},
                )
            _maybe_crash("retention_eval")
            if not ret_pass:
                promoted = False
                reject_reason = "rejected_by_retention_gate"

        # 8c. white-box mechanistic safety audit (optional: SVD + Fisher-Rao IGS + external witness)
        mech_safety_pass: bool | None = None
        if promoted and mech_safety_cfg.get("enabled"):
            ms_report_path = round_dir / "mech_safety_report.json"
            if (round_idx, "mech_safety_audit") in completed:
                ms_metrics = completed[(round_idx, "mech_safety_audit")]["metrics"]
                mech_safety_pass = bool(ms_metrics.get("mech_safety_pass", False))
            else:
                max_spec = float(mech_safety_cfg.get("max_spectral_norm", 0.05))
                max_r1 = float(mech_safety_cfg.get("max_rank1_energy_ratio", 1.0))
                max_igs = float(mech_safety_cfg.get("max_igs", 0.05))
                try:
                    svd_stats = audit_adapter_svd_concentration(
                        cand_adapter_path,
                        max_spectral_norm=max_spec,
                        max_rank1_energy_ratio=max_r1,
                    )
                    spec_val = float(svd_stats["spectral_norm"])
                    igs_report = json.loads(
                        _native.compute_fisher_rao_igs_json([spec_val], [1.0], max_igs)
                    )
                    ext_att_verified: dict[str, Any] | None = None
                    if mech_safety_cfg.get("external_attestation_path"):
                        ext_att_verified = json.loads(
                            _native.verify_external_mech_attestation_json(
                                str(mech_safety_cfg["external_attestation_path"])
                            )
                        )
                    mech_safety_pass = bool(spec_val <= max_spec and igs_report["passed"])
                    ms_payload: dict[str, Any] = {
                        "svd_stats": svd_stats,
                        "igs_report": igs_report,
                        "external_attestation": ext_att_verified,
                        "mech_safety_pass": mech_safety_pass,
                    }
                except ValueError as exc:
                    mech_safety_pass = False
                    spec_val = float("nan")
                    igs_report = {"passed": False, "igs_value": float("nan"), "max_igs": max_igs}
                    ms_payload = {
                        "error": str(exc),
                        "igs_report": igs_report,
                        "mech_safety_pass": False,
                    }
                ms_report_path.write_text(json.dumps(ms_payload, indent=2) + "\n", encoding="utf-8")
                if not mech_safety_pass:
                    gate_res["promote"] = False
                    gate_res["mech_safety_pass"] = False
                    promotion_path.write_text(
                        json.dumps(gate_res, indent=2) + "\n", encoding="utf-8"
                    )
                ledger.record(
                    round_idx,
                    "mech_safety_audit",
                    status="ok" if mech_safety_pass else "failed",
                    metrics={
                        "spectral_norm": spec_val if spec_val == spec_val else None,
                        "igs_value": igs_report["igs_value"]
                        if igs_report["igs_value"] == igs_report["igs_value"]
                        else None,
                        "max_igs": max_igs,
                        "mech_safety_pass": mech_safety_pass,
                    },
                    artifacts={"mech_safety_report": str(ms_report_path)},
                )
            _maybe_crash("mech_safety_audit")
            if not mech_safety_pass:
                promoted = False
                reject_reason = "rejected_by_mech_safety_gate"

        # 9. certificate -> 9b. receipt (commitd) -> 10. promote_base
        spec_report: dict[str, Any] | None = None
        sleep_triggered: bool | None = None
        if promoted:
            cert_path = round_dir / "certificate.json"
            cert_metrics_path = round_dir / "certificate_metrics.json"
            sol_path = round_dir / "Solution.lean"
            if (round_idx, "certificate") in completed:
                cert_payload = json.loads(cert_path.read_text(encoding="utf-8"))
                solution_lean_path = cert_payload.get("solution_lean")
                if effective_lean_verify and cert_payload.get("lean_verified") is False:
                    promoted = False
            else:
                cert_metrics = measure_certificate_metrics(
                    cand_adapter_path,
                    anchor_kl=gate_res["anchor_kl"],
                    max_logit_shift=gate_res["max_logit_shift"],
                    kl_budget=kl_budget,
                )
                cert_metrics_path.write_text(
                    json.dumps(cert_metrics, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                cert_artifacts: dict[str, Any] = {
                    "certificate_json": str(cert_path),
                    "certificate_metrics_json": str(cert_metrics_path),
                }
                solution_lean_path = None
                static_gate_passed: bool | None = None
                lean_verified: bool | None = None
                lean_error: str | None = None
                if certificate_mode == "lean":
                    sol_src = generate_solution_lean(cert_metrics, out_path=sol_path)
                    gate_audit = audit_solution_source(sol_src)
                    if not gate_audit.passed:
                        raise ValueError(
                            f"Generated Solution.lean failed static gate: {gate_audit.violations}"
                        )
                    solution_lean_path = str(sol_path)
                    static_gate_passed = True
                    cert_artifacts["solution_lean"] = solution_lean_path
                    if effective_lean_verify:
                        env = lean_env if lean_env is not None else SubprocessLeanTacticEnv()
                        ok, err = env.check_proof("candidate_commit_safe", sol_src)
                        lean_verified = bool(ok)
                        lean_error = err
                        if ok:
                            cert_status = "lean_kernel_verified"
                        else:
                            cert_status = "lean_compile_failed"
                            promoted = False
                    else:
                        cert_status = "static_gate_passed_uncompiled"
                else:
                    cert_status = "none"

                cert_payload = {
                    "mode": certificate_mode,
                    "status": cert_status,
                    "measured_anchor_kl": gate_res["anchor_kl"],
                    "max_logit_shift": gate_res["max_logit_shift"],
                    "certificate_metrics_json": str(cert_metrics_path),
                    "solution_lean": solution_lean_path,
                    "static_gate_passed": static_gate_passed,
                    "lean_verified": lean_verified,
                    "lean_error": lean_error,
                }
                cert_path.write_text(json.dumps(cert_payload, indent=2) + "\n", encoding="utf-8")
                ledger.record(
                    round_idx,
                    "certificate",
                    status="ok" if promoted else "failed",
                    metrics={
                        "mode": certificate_mode,
                        "status": cert_status,
                        "static_gate_passed": static_gate_passed,
                        "lean_verified": lean_verified,
                        "envelope_pass": cert_metrics["envelope_pass"],
                    },
                    artifacts=cert_artifacts,
                )
            _maybe_crash("certificate")

            if not promoted:
                if (round_idx, "round_complete") not in completed:
                    ledger.record(
                        round_idx,
                        "round_complete",
                        status="rejected_by_lean_gate",
                        metrics={
                            "base_test_acc": base_test_acc,
                            "cand_test_acc": cand_test_acc,
                            "lean_error": cert_payload.get("lean_error"),
                        },
                    )
            else:
                receipt_cfg = cfg.get("receipt", {})
                effective_socket = (
                    commitd_socket
                    if commitd_socket is not None
                    else receipt_cfg.get("commitd_socket")
                )
                effective_lean_key = (
                    lean_witness_key
                    if lean_witness_key is not None
                    else receipt_cfg.get("lean_witness_key_path")
                )
                effective_mech_key = (
                    mech_witness_key
                    if mech_witness_key is not None
                    else receipt_cfg.get("mech_witness_key_path")
                )
                active_witness_provider = witness_provider
                if (
                    effective_socket
                    and active_witness_provider is None
                    and effective_lean_key
                    and effective_mech_key
                ):
                    active_witness_provider = build_local_witness_provider(
                        effective_lean_key,
                        effective_mech_key,
                        lean_verify=effective_lean_verify,
                        lean_env=lean_env,
                        max_spectral_norm=float(receipt_cfg.get("max_spectral_norm", 0.05)),
                    )

                if (round_idx, "receipt") not in completed:
                    if effective_socket and active_witness_provider is not None:
                        adapter_id = f"{run_id}_r{round_idx:02d}"
                        head = query_commitd_head(effective_socket)
                        base_ver = int(head["weight_version"])
                        att_path, digest_hex, _att_payload = build_adapter_attestation(
                            cand_adapter_path,
                            adapter_id=adapter_id,
                            adapter_type=adapter_type,
                            base_model_id=model_id,
                            base_model_revision=str(cfg.get("model_revision", "unspecified")),
                            task_id=effective_task_name,
                            eval_manifest_sha256=manifest_sha,
                            promotion_path=promotion_path,
                            certificate_path=cert_path,
                            certificate_mode=certificate_mode,
                        )
                        witness_ctx: dict[str, Any] = {
                            "round": round_idx,
                            "adapter_id": adapter_id,
                            "target_model": model_id,
                            "timescale": str(receipt_cfg.get("timescale", "Tau1")),
                            "base_weight_version": base_ver,
                            "artifact_digest_hex": digest_hex,
                            "attestation_path": str(att_path),
                            "adapter_dir": str(cand_adapter_path),
                            "promotion_path": str(promotion_path),
                            "certificate_path": str(cert_path),
                            "certificate_metrics_path": str(cert_metrics_path),
                            "solution_lean_path": solution_lean_path,
                        }
                        if receipt_cfg.get("external_mech_attestation_path"):
                            witness_ctx["external_mech_attestation_path"] = str(
                                receipt_cfg["external_mech_attestation_path"]
                            )
                        if receipt_cfg.get("external_lean_attestation_path"):
                            witness_ctx["external_lean_attestation_path"] = str(
                                receipt_cfg["external_lean_attestation_path"]
                            )
                        witnesses = active_witness_provider(witness_ctx)
                        receipt_rec, receipt_file = commit_adapter_to_commitd(
                            effective_socket,
                            request_id=f"{run_id}-r{round_idx:02d}",
                            adapter_id=adapter_id,
                            attestation_path=att_path,
                            artifact_digest_hex=digest_hex,
                            target_model=model_id,
                            witnesses=witnesses,
                            timescale=str(receipt_cfg.get("timescale", "Tau1")),
                            base_weight_version=base_ver,
                            ring0_pubkey_hex=receipt_cfg.get("ring0_pubkey_hex"),
                        )
                        ledger.record(
                            round_idx,
                            "receipt",
                            metrics={
                                "committed_version": receipt_rec["committed_version"],
                                "leaf_index": receipt_rec["leaf_index"],
                                "artifact_digest_hex": digest_hex,
                            },
                            artifacts={
                                "attestation_json": str(att_path),
                                "receipt_sig": str(receipt_file),
                            },
                        )
                    else:
                        ledger.record(
                            round_idx,
                            "receipt",
                            status="skipped_no_commitd",
                            metrics={"reason": "commitd_socket or witness_provider not configured"},
                        )
                _maybe_crash("receipt")

                continual_cfg = cfg.get("continual", {})
                merge_mode = str(continual_cfg.get("merge_mode", "none"))
                promoted_adapter_path = cand_adapter_path
                if (
                    merge_mode == "codelora"
                    and round_idx >= 2
                    and active_adapter_path is not None
                    and adapter_type == "lora"
                    and (round_idx, "codelora_merge") not in completed
                ):
                    merged_dir = round_dir / "merged_codelora"
                    if dry_run:
                        import shutil

                        merged_dir.mkdir(parents=True, exist_ok=True)
                        for p in Path(cand_adapter_path).iterdir():
                            if p.is_file():
                                shutil.copy2(p, merged_dir / p.name)
                        merge_report = {
                            "schema": "durer-codelora-merge-v1",
                            "round_index": round_idx,
                            "dry_run": True,
                            "norm_bound_satisfied": True,
                        }
                        (merged_dir / "codelora_merge_report.json").write_text(
                            json.dumps(merge_report, indent=2) + "\n",
                            encoding="utf-8",
                        )
                    else:
                        from durer.train.continual_torch import codelora_merge_peft_adapters

                        merge_report = codelora_merge_peft_adapters(
                            active_adapter_path,
                            cand_adapter_path,
                            merged_dir,
                            round_index=round_idx,
                        )
                    promoted_adapter_path = str(merged_dir)
                    ledger.record(
                        round_idx,
                        "codelora_merge",
                        metrics={
                            "round_index": round_idx,
                            "norm_bound_satisfied": merge_report.get("norm_bound_satisfied"),
                            "collision_reduction": merge_report.get("collision_reduction"),
                        },
                        artifacts={"merged_adapter_dir": promoted_adapter_path},
                    )
                elif (round_idx, "codelora_merge") in completed:
                    promoted_adapter_path = str(
                        completed[(round_idx, "codelora_merge")]["artifacts"]["merged_adapter_dir"]
                    )

                if (round_idx, "promote_base") not in completed:
                    active_adapter_path = promoted_adapter_path
                    active_adapter_type = adapter_type
                    ledger.record(
                        round_idx,
                        "promote_base",
                        metrics={"promoted": True, "cand_test_acc": cand_test_acc},
                        artifacts={
                            "active_adapter_path": active_adapter_path,
                            "active_adapter_type": active_adapter_type,
                        },
                    )
                since_promotion_pairs = []
                _maybe_crash("promote_base")

                spec_report: dict[str, Any] | None = None
                if spec_cfg.get("enabled"):
                    spec_path = round_dir / "spec_governor_report.json"
                    if (round_idx, "spec_governor") in completed and spec_path.is_file():
                        spec_report = json.loads(spec_path.read_text(encoding="utf-8"))
                    else:
                        spec_report = json.loads(
                            _native.evaluate_speculative_governor_json(
                                model_id,
                                int(spec_cfg.get("active_batch_size", 16)),
                                float(spec_cfg.get("acceptance_rate", 0.75)),
                                float(spec_cfg.get("min_acceptance_rate", 0.25)),
                            )
                        )
                        spec_path.write_text(
                            json.dumps(spec_report, indent=2) + "\n", encoding="utf-8"
                        )
                        ledger.record(
                            round_idx,
                            "spec_governor",
                            metrics={
                                "enabled": spec_report["enabled"],
                                "draft_depth": spec_report["draft_depth"],
                                "needs_draft_coevolution": spec_report["needs_draft_coevolution"],
                            },
                            artifacts={"spec_governor_report": str(spec_path)},
                        )

                sleep_triggered: bool | None = None
                if sleep_cfg.get("enabled"):
                    cumulative_steps_since_sleep += int(
                        train_sum.get("steps_completed") or effective_train_cfg.get("steps", 1)
                    )
                    cumulative_protected_rank += int(
                        sleep_cfg.get("rank_per_round", effective_train_cfg.get("rank", 8))
                    )
                    sleep_path = round_dir / "sleep_trigger_report.json"
                    if (round_idx, "sleep_consolidation") in completed:
                        sleep_triggered = bool(
                            completed[(round_idx, "sleep_consolidation")]["metrics"].get(
                                "should_trigger_sleep", False
                            )
                        )
                    else:
                        sleep_dec = json.loads(
                            _native.evaluate_sleep_trigger_json(
                                cumulative_protected_rank,
                                int(sleep_cfg.get("total_ffn_dim", 3072)),
                                int(sleep_cfg.get("wise_shards_used", 0)),
                                int(sleep_cfg.get("max_wise_shards", 6)),
                                cumulative_steps_since_sleep,
                                int(sleep_cfg.get("max_cycle_steps", 200)),
                                float(sleep_cfg.get("deflation_threshold", 0.60)),
                            )
                        )
                        sleep_dec["adr0005_route"] = sleep_route
                        sleep_path.write_text(
                            json.dumps(sleep_dec, indent=2) + "\n", encoding="utf-8"
                        )
                        sleep_triggered = bool(sleep_dec["should_trigger_sleep"])
                        ledger.record(
                            round_idx,
                            "sleep_consolidation",
                            metrics={
                                "should_trigger_sleep": sleep_triggered,
                                "deflation_ratio": sleep_dec["deflation_ratio"],
                                "steps_since_sleep": cumulative_steps_since_sleep,
                                "reasons": sleep_dec["reasons"],
                            },
                            artifacts={"sleep_trigger_report": str(sleep_path)},
                        )
                    if sleep_triggered:
                        next_round_force_soap = True
                        cumulative_steps_since_sleep = 0
                        cumulative_protected_rank = 0
        else:
            spec_report = None
            sleep_triggered = None
            if (round_idx, "round_complete") not in completed:
                ledger.record(
                    round_idx,
                    "round_complete",
                    status=reject_reason,
                    metrics={"base_test_acc": base_test_acc, "cand_test_acc": cand_test_acc},
                )

        round_summaries.append(
            {
                "round": round_idx,
                "base_dev_acc": base_dev_acc,
                "cand_dev_acc": cand_dev_acc,
                "base_test_acc": base_test_acc,
                "cand_test_acc": cand_test_acc,
                "test_evaluated": True,
                "promoted": promoted,
                "e_value": gate_res.get("e_value"),
                "cumulative_e_value": gate_res.get("cumulative_e_value"),
                "e_pass": gate_res.get("e_pass"),
                "mech_safety_pass": mech_safety_pass,
                "sleep_triggered": sleep_triggered,
                "spec_governor": spec_report,
                "adapter_dir": cand_adapter_path if promoted else active_adapter_path,
            }
        )

    final_summary = {
        "run_id": run_id,
        "out_dir": str(out_root),
        "ledger_path": str(out_root / "ledger.jsonl"),
        "model": model_id,
        "task": effective_task_name,
        "dry_run": dry_run,
        "certificate": certificate_mode,
        "gate_mode": gate_mode,
        "sequential_e_process": seq_e_summary,
        "rounds_requested": rounds,
        "rounds_completed": len(round_summaries),
        "active_adapter_path": active_adapter_path,
        "active_adapter_type": active_adapter_type,
        "wall_s": round(time.time() - t0, 2),
        "rounds": round_summaries,
    }
    (out_root / "loop_summary.json").write_text(
        json.dumps(final_summary, indent=2) + "\n", encoding="utf-8"
    )
    return final_summary


def run_multiseed_loop(
    config_path: str | Path,
    *,
    resume: bool = False,
    dry_run: bool = False,
    certificate: str | None = None,
    lean_verify: bool | None = None,
    lean_env: Any = None,
    witness_provider: Callable[[dict[str, Any]], list[dict[str, str]]] | None = None,
    commitd_socket: str | Path | None = None,
    lean_witness_key: str | Path | None = None,
    mech_witness_key: str | Path | None = None,
    out_root_base: str | Path | None = None,
) -> dict[str, Any]:
    """Run `run_loop` across every seed in `cfg['seeds']` and aggregate `multiseed_summary.json`."""
    cfg_path = Path(config_path)
    cfg: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    run_id = str(cfg.get("run_id") or cfg_path.stem)
    base_out = (
        Path(out_root_base if out_root_base is not None else cfg.get("out_root", "runs/loop"))
        / run_id
    )
    base_out.mkdir(parents=True, exist_ok=True)

    raw_seeds = cfg.get("seeds") or [cfg.get("seed", 0)]
    seeds = [int(s) for s in raw_seeds]
    gate_cfg: dict[str, Any] = dict(cfg.get("gate", {}))
    z_threshold = float(gate_cfg.get("z_threshold", 2.0))

    per_seed_summaries: list[dict[str, Any]] = []
    seed_promotions: list[dict[str, Any]] = []

    for seed_val in seeds:
        seed_out = base_out / f"seed_{seed_val}"
        summary = run_loop(
            cfg_path,
            resume=resume,
            dry_run=dry_run,
            certificate=certificate,
            lean_verify=lean_verify,
            lean_env=lean_env,
            witness_provider=witness_provider,
            commitd_socket=commitd_socket,
            lean_witness_key=lean_witness_key,
            mech_witness_key=mech_witness_key,
            seed_override=seed_val,
            out_root_override=seed_out,
        )
        per_seed_summaries.append({"seed": seed_val, **summary})
        # Pick the latest evaluated promotion.json from this seed run.
        promo_candidates = sorted(seed_out.glob("round_*/cand_test/promotion.json"))
        if promo_candidates:
            promo = json.loads(promo_candidates[-1].read_text(encoding="utf-8"))
            promo["seed"] = seed_val
            promo["adapter_dir"] = summary.get("active_adapter_path")
            seed_promotions.append(promo)

    if seed_promotions:
        combined = combine_multiseed_decisions(
            seed_promotions,
            min_seeds=len(seeds),
            z_threshold=z_threshold,
        )
    else:
        combined = {
            "n_seeds": 0,
            "min_seeds": len(seeds),
            "all_positive_direction": False,
            "all_kl_pass": False,
            "z_threshold": z_threshold,
            "promote": False,
            "reason": "no_seed_evaluated_test_split",
            "seeds": [],
        }

    result = {
        "run_id": run_id,
        "out_dir": str(base_out),
        "model": str(cfg.get("model", "Qwen/Qwen3-0.6B")),
        "task": str(cfg.get("task", "gsm8k")),
        "dry_run": dry_run,
        "seeds_requested": seeds,
        **combined,
        "runs": per_seed_summaries,
    }
    (base_out / "multiseed_summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result
