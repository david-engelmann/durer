"""Paired significance (2-sigma) and KL-budget promotion gate backed by Rust `durer._native`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from durer import _native
from durer.train.kl import measure_adapter_anchor_kl

ZeroVarianceError = _native.ZeroVarianceError
exact_mcnemar_pvalue = _native.exact_mcnemar_pvalue
paired_z_score = _native.paired_z_score

KL_BUDGET_SOURCE = (
    "empirical anchor-KL threshold (0.003362 nats; derived from 0.5*0.082^2 "
    "logit-shift envelope; Lean gate not executed)"
)
DEFAULT_KL_BUDGET = 0.003362
DEFAULT_MIN_N = 30
DEFAULT_EVALUE_ALPHA = 0.01


def paired_e_value(
    discordant_gain: int,
    discordant_loss: int,
    *,
    alpha: float = DEFAULT_EVALUE_ALPHA,
) -> dict[str, Any]:
    """Compute anytime-valid mixture-betting martingale e-value via Rust `durer._native`."""
    return json.loads(_native.paired_e_value_json(discordant_gain, discordant_loss, alpha))


def sequential_e_process(
    rounds: list[tuple[int, int]],
    *,
    alpha: float = DEFAULT_EVALUE_ALPHA,
) -> dict[str, Any]:
    """Accumulate sequential martingale e-values across ordered rounds via Rust `durer._native`."""
    return json.loads(_native.sequential_e_process_json(rounds, alpha))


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
    """Evaluate paired 2-sigma accuracy gain, min-n guard, McNemar test, and KL via Rust."""
    raw = _native.promotion_decision_from_jsonl_json(
        str(base_jsonl),
        str(cand_jsonl),
        anchor_kl,
        max_logit_shift,
        anchor_kl_source,
        z_threshold,
        kl_budget,
        min_n,
    )
    return json.loads(raw)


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
