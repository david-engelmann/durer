"""Multi-seed GRPO/LoRA training, evaluation, and Stouffer + McNemar aggregation."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from durer.harness.micro_harness import exact_mcnemar_pvalue
from durer.train.eval_gsm8k import evaluate_task
from durer.train.gate import DEFAULT_KL_BUDGET, promotion_decision
from durer.train.grpo import run_grpo
from durer.train.select_checkpoint import final_info, select_checkpoint


def combine_multiseed_decisions(
    seed_results: Sequence[dict[str, Any]],
    *,
    min_seeds: int = 3,
    z_threshold: float = 2.0,
) -> dict[str, Any]:
    """Aggregate per-seed gate decisions into spread, Stouffer z, and pooled McNemar test."""
    if not seed_results:
        raise ValueError("seed_results must be non-empty")

    deltas = np.array([float(r["delta"]) for r in seed_results], dtype=np.float64)
    z_vals = [float(r["z"]) for r in seed_results]
    total_gain = sum(int(r["discordant_gain"]) for r in seed_results)
    total_loss = sum(int(r["discordant_loss"]) for r in seed_results)
    pooled_mcnemar_p = exact_mcnemar_pvalue(total_gain, total_loss)
    disc_sum = total_gain + total_loss
    pooled_z = float(total_gain - total_loss) / math.sqrt(float(disc_sum)) if disc_sum > 0 else 0.0
    stouffer_z = sum(z_vals) / math.sqrt(float(len(z_vals)))
    all_positive = bool(all(d > 0.0 for d in deltas))
    all_kl_pass = bool(all(bool(r.get("kl_pass", False)) for r in seed_results))
    n_seeds = len(seed_results)
    promote = bool(
        n_seeds >= min_seeds and all_positive and all_kl_pass and pooled_z >= z_threshold
    )

    return {
        "n_seeds": n_seeds,
        "min_seeds": min_seeds,
        "mean_delta": float(np.mean(deltas)),
        "std_delta": float(np.std(deltas, ddof=1)) if n_seeds > 1 else 0.0,
        "min_delta": float(np.min(deltas)),
        "max_delta": float(np.max(deltas)),
        "all_positive_direction": all_positive,
        "all_kl_pass": all_kl_pass,
        "stouffer_z": stouffer_z,
        "pooled_discordant_gain": total_gain,
        "pooled_discordant_loss": total_loss,
        "pooled_z": pooled_z,
        "pooled_mcnemar_p": pooled_mcnemar_p,
        "z_threshold": z_threshold,
        "promote": promote,
        "seeds": list(seed_results),
    }


def run_multiseed(
    *,
    model_id: str = "Qwen/Qwen3-0.6B",
    task_name: str = "gsm8k",
    adapter_type: str = "tinylora",
    u: int = 13,
    rank: int = 8,
    lr: float = 5e-4,
    steps: int = 80,
    prompts_per_step: int = 8,
    group_size: int = 8,
    max_new_tokens: int = 320,
    kl_beta: float = 0.1,
    lr_decay: str = "cosine",
    kl_budget: float = DEFAULT_KL_BUDGET,
    seeds: Sequence[int] = (0, 1, 2),
    eval_limit: int | None = None,
    min_n: int = 30,
    out_dir: str | Path = Path("runs/multiseed/default"),
) -> dict[str, Any]:
    """Run baseline once + GRPO/LoRA training, eval, and gating across multiple seeds."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    base_dir = root / "base_test"
    base_eval_jsonl = base_dir / "eval.jsonl"
    if not base_eval_jsonl.exists():
        evaluate_task(
            model_id=model_id,
            task_name=task_name,
            adapter_type="none",
            split="test",
            limit=eval_limit,
            seed=0,
            out_dir=base_dir,
        )

    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        seed_dir = root / f"seed_{seed}"
        train_dir = seed_dir / "grpo"
        run_grpo(
            model_id=model_id,
            task_name=task_name,
            adapter_type=adapter_type,
            u=u,
            rank=rank,
            lr=lr,
            steps=steps,
            prompts_per_step=prompts_per_step,
            group_size=group_size,
            max_new_tokens=max_new_tokens,
            kl_beta=kl_beta,
            lr_decay=lr_decay,
            seed=seed,
            out_dir=train_dir,
        )
        sel = select_checkpoint(train_dir, kl_budget=kl_budget)
        if sel is not None:
            cand_adapter = str(sel["adapter_dir"])
            cand_kl = sel["anchor_kl"]
        else:
            fin = final_info(train_dir)
            cand_adapter = str(fin["adapter_dir"])
            cand_kl = fin["anchor_kl"]

        eval_dir = seed_dir / "eval_test"
        evaluate_task(
            model_id=model_id,
            task_name=task_name,
            adapter_type=adapter_type,
            adapter_path=cand_adapter,
            split="test",
            limit=eval_limit,
            seed=0,
            out_dir=eval_dir,
        )
        gate = promotion_decision(
            base_eval_jsonl,
            eval_dir / "eval.jsonl",
            anchor_kl=cand_kl,
            kl_budget=kl_budget,
            min_n=min_n,
        )
        gate["seed"] = seed
        gate["adapter_dir"] = cand_adapter
        per_seed.append(gate)

    combined = combine_multiseed_decisions(per_seed, min_seeds=len(seeds))
    (root / "multiseed_summary.json").write_text(
        json.dumps(combined, indent=2) + "\n", encoding="utf-8"
    )
    return combined


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run multi-seed training and combined gating")
    parser.add_argument("--task", default="gsm8k")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter-type", choices=("tinylora", "lora"), default="tinylora")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--min-n", type=int, default=30)
    parser.add_argument("--out", default="runs/multiseed/default")
    args = parser.parse_args(argv)

    summary = run_multiseed(
        model_id=args.model,
        task_name=args.task,
        adapter_type=args.adapter_type,
        rank=args.rank,
        lr=args.lr,
        steps=args.steps,
        seeds=args.seeds,
        eval_limit=args.eval_limit,
        min_n=args.min_n,
        out_dir=args.out,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
