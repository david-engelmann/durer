"""Paired significance (2-sigma) and KL-budget promotion gate for GSM8K evaluations."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from durer.harness.micro_harness import ZeroVarianceError, exact_mcnemar_pvalue, paired_z_score
from durer.train.kl import measure_adapter_anchor_kl

KL_BUDGET_SOURCE = (
    "empirical anchor-KL threshold (0.003362 nats; derived from 0.5*0.082^2 "
    "logit-shift envelope; Lean gate not executed)"
)
DEFAULT_KL_BUDGET = 0.003362
DEFAULT_MIN_N = 30


def _load_eval_rows(path: Path) -> dict[int, bool]:
    rows: dict[int, bool] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            rows[int(item["idx"])] = bool(item["correct"])
    return rows


def promotion_decision(
    base_jsonl: str | Path,
    cand_jsonl: str | Path,
    *,
    anchor_kl: float | None,
    max_logit_shift: float | None = None,
    anchor_kl_source: str = "caller",
    z_threshold: float = 2.0,
    kl_budget: float = DEFAULT_KL_BUDGET,
    min_n: int = DEFAULT_MIN_N,
) -> dict[str, Any]:
    """Evaluate paired 2-sigma accuracy gain, min-n guard, McNemar test, and anchor KL budget."""
    base_rows = _load_eval_rows(Path(base_jsonl))
    cand_rows = _load_eval_rows(Path(cand_jsonl))
    if set(base_rows.keys()) != set(cand_rows.keys()):
        raise ValueError(
            "Baseline and candidate eval JSONL files have mismatched idx sets "
            f"({len(base_rows)} vs {len(cand_rows)})"
        )
    if len(base_rows) < 2:
        raise ValueError("Need at least 2 paired eval examples for promotion gate")
    if min_n < 2:
        raise ValueError("min_n must be >= 2")

    ordered = sorted(base_rows.keys())
    base_arr = np.array([1.0 if base_rows[i] else 0.0 for i in ordered], dtype=np.float64)
    cand_arr = np.array([1.0 if cand_rows[i] else 0.0 for i in ordered], dtype=np.float64)
    diffs = cand_arr - base_arr

    b = int(np.sum((base_arr == 0.0) & (cand_arr == 1.0)))
    c = int(np.sum((base_arr == 1.0) & (cand_arr == 0.0)))
    mcnemar_p = exact_mcnemar_pvalue(b, c)

    try:
        z_val = float(paired_z_score(diffs))
    except ZeroVarianceError:
        z_val = math.copysign(math.sqrt(float(b + c)), float(np.mean(diffs)))

    base_acc = float(np.mean(base_arr))
    cand_acc = float(np.mean(cand_arr))
    n_obs = len(ordered)
    n_pass = bool(n_obs >= min_n)
    z_pass = bool(n_pass and math.isfinite(z_val) and z_val >= z_threshold)
    kl_pass = bool(anchor_kl is not None and math.isfinite(anchor_kl) and anchor_kl <= kl_budget)
    resolved_source = "missing" if anchor_kl is None else anchor_kl_source
    kl_upper = (
        0.5 * (float(max_logit_shift) ** 2)
        if max_logit_shift is not None and math.isfinite(max_logit_shift)
        else None
    )

    return {
        "base_acc": base_acc,
        "cand_acc": cand_acc,
        "delta": cand_acc - base_acc,
        "n": n_obs,
        "min_n": min_n,
        "n_pass": n_pass,
        "discordant_gain": b,
        "discordant_loss": c,
        "mcnemar_p": mcnemar_p,
        "z": z_val,
        "z_pass": z_pass,
        "anchor_kl": anchor_kl,
        "anchor_kl_source": resolved_source,
        "max_logit_shift": max_logit_shift,
        "kl_upper_from_logit_shift": kl_upper,
        "kl_pass": kl_pass,
        "promote": bool(n_pass and z_pass and kl_pass),
        "kl_budget_source": KL_BUDGET_SOURCE,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run paired 2-sigma + KL promotion gate")
    parser.add_argument("--task", default="gsm8k")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--base", required=True, help="Baseline eval.jsonl path")
    parser.add_argument("--cand", required=True, help="Candidate eval.jsonl path")
    parser.add_argument("--adapter", default=None, help="Candidate adapter directory for live KL")
    parser.add_argument("--adapter-type", choices=("tinylora", "lora"), default="tinylora")
    parser.add_argument(
        "--anchor-kl",
        type=float,
        default=None,
        help="Optional explicit override for anchor KL (recorded as source='caller')",
    )
    parser.add_argument("--anchor-limit", type=int, default=32)
    parser.add_argument("--anchor-max-new-tokens", type=int, default=64)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--z-threshold", type=float, default=2.0)
    parser.add_argument("--kl-budget", type=float, default=DEFAULT_KL_BUDGET)
    parser.add_argument("--min-n", type=int, default=DEFAULT_MIN_N)
    args = parser.parse_args(argv)

    anchor_kl = args.anchor_kl
    max_logit_shift: float | None = None
    anchor_kl_source = "missing"
    if anchor_kl is not None:
        anchor_kl_source = "caller"
    elif args.adapter is not None:
        measured = measure_adapter_anchor_kl(
            model_id=args.model,
            adapter_type=args.adapter_type,
            adapter_path=args.adapter,
            task_name=args.task,
            anchor_limit=args.anchor_limit,
            max_new_tokens=args.anchor_max_new_tokens,
            micro_batch=args.micro_batch,
            seed=args.seed,
        )
        anchor_kl = float(measured["anchor_kl"])
        max_logit_shift = float(measured["max_logit_shift"])
        anchor_kl_source = "measured"

    result = promotion_decision(
        args.base,
        args.cand,
        anchor_kl=anchor_kl,
        max_logit_shift=max_logit_shift,
        anchor_kl_source=anchor_kl_source,
        z_threshold=args.z_threshold,
        kl_budget=args.kl_budget,
        min_n=args.min_n,
    )
    result["task"] = args.task
    cand_path = Path(args.cand)
    out_path = cand_path.parent / "promotion.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
