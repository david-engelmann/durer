"""Paired significance (2-sigma) and KL-budget promotion gate backed by Rust `durer._native`."""

from __future__ import annotations

import argparse
import json
import math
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
# Five full-budget rounds under the per-round drift policy (ADR-0011):
# 5 * sqrt(0.003362 / 2) = 5 * 0.041 = 0.205 mean total variation from the base.
DEFAULT_TOTAL_DRIFT_TV_CAP = 0.205
DEFAULT_ETA_SPECTRAL_MAX = 0.05

VALID_DRIFT_REGIMES: tuple[str, ...] = ("rlvr", "sft", "hybrid")
DRIFT_REGIME_PRESETS: dict[str, dict[str, float]] = {
    "rlvr": {
        "kl_budget": 0.430336,
        "per_round_tv_cap": 0.068,
        "total_drift_tv_cap": 0.205,
        "eta_spectral_max": 1.0,
    },
    "sft": {
        "kl_budget": 2.0,
        "per_round_tv_cap": 0.20,
        "total_drift_tv_cap": 0.35,
        "eta_spectral_max": 1.0,
    },
    "hybrid": {
        "kl_budget": 2.0,
        "per_round_tv_cap": 0.20,
        "total_drift_tv_cap": 0.40,
        "eta_spectral_max": 1.0,
    },
}


def resolve_regime_drift_caps(
    regime: str | None = None,
    *,
    kl_budget: float | None = None,
    per_round_tv_cap: float | None = None,
    total_drift_tv_cap: float | None = None,
    eta_spectral_max: float | None = None,
) -> dict[str, Any]:
    """Resolve regime-scoped drift caps with explicit overrides taking precedence.

    When `regime` is `None`, legacy v1 defaults are returned so existing configs and
    tests remain unchanged.
    """
    if regime is not None and regime not in DRIFT_REGIME_PRESETS:
        expected = ", ".join(VALID_DRIFT_REGIMES)
        raise ValueError(f"Unsupported drift regime {regime!r}; expected one of {expected}")

    if regime is None:
        base_kl = DEFAULT_KL_BUDGET
        base_round_tv: float | None = None
        base_total_tv = DEFAULT_TOTAL_DRIFT_TV_CAP
        base_eta = DEFAULT_ETA_SPECTRAL_MAX
    else:
        preset = DRIFT_REGIME_PRESETS[regime]
        base_kl = preset["kl_budget"]
        base_round_tv = preset["per_round_tv_cap"]
        base_total_tv = preset["total_drift_tv_cap"]
        base_eta = preset["eta_spectral_max"]

    resolved_round_tv = float(per_round_tv_cap) if per_round_tv_cap is not None else base_round_tv
    return {
        "regime": regime,
        "kl_budget": float(kl_budget) if kl_budget is not None else float(base_kl),
        "per_round_tv_cap": resolved_round_tv,
        "total_drift_tv_cap": (
            float(total_drift_tv_cap) if total_drift_tv_cap is not None else float(base_total_tv)
        ),
        "eta_spectral_max": (
            float(eta_spectral_max) if eta_spectral_max is not None else float(base_eta)
        ),
        "preset_applied": regime is not None,
    }


def pinsker_tv_chain_bound(round_kls: list[float]) -> float:
    """Upper bound on mean TV drift from the base after a chain of re-anchored rounds.

    Pinsker per round plus the triangle inequality over shared anchor contexts:
    TV(base, round_n) <= sum_r sqrt(KL_r / 2). Proven in `MultiRoundEnvelope.lean`.
    """
    return float(sum(math.sqrt(max(k, 0.0) / 2.0) for k in round_kls))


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


def retention_decision(
    base_eval_jsonl: str | Path,
    cand_eval_jsonl: str | Path,
    *,
    max_drop: float,
    z_loss: float = 1.645,
) -> dict[str, Any]:
    """Paired retention check on an unrelated task (PR-078).

    Rows pair by question text, and a question that appears more than once counts once:
    `code_pytest`'s 40 test rows hold 27 distinct problems, so one flipped answer used to
    count up to three times. The candidate fails only if its loss is larger than
    `max_drop` *and* significant, so a small set cannot veto on noise and a large one still
    catches a real loss. Significance is an exact one-sided sign test on the changed
    questions at the level `z_loss` stands for (0.05 for 1.645). The normal approximation
    used before 2026-12-20 vetoed 3 losses and no wins out of 27 problems (`z = -1.73`),
    which happens by chance one time in eight.
    """

    def rows(path: str | Path) -> dict[str, bool]:
        out: dict[str, bool] = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out.setdefault(str(row.get("question", row.get("id"))), bool(row["correct"]))
        return out

    base, cand = rows(base_eval_jsonl), rows(cand_eval_jsonl)
    keys = sorted(base.keys() & cand.keys())
    if not keys:
        raise ValueError("retention evals share no questions")
    wins = sum(cand[k] and not base[k] for k in keys)
    losses = sum(base[k] and not cand[k] for k in keys)
    n = len(keys)
    delta = (wins - losses) / n
    z = (wins - losses) / math.sqrt(wins + losses) if wins + losses else 0.0
    p_loss = sign_test_p_loss(wins, losses)
    alpha = 0.5 * math.erfc(z_loss / math.sqrt(2.0))
    return {
        "n_unique": n,
        "base_acc": sum(base[k] for k in keys) / n,
        "cand_acc": sum(cand[k] for k in keys) / n,
        "delta": delta,
        "wins": wins,
        "losses": losses,
        "z": z,
        "max_drop": max_drop,
        "z_loss": z_loss,
        "p_loss": p_loss,
        "alpha": alpha,
        "pass": not (delta < -max_drop - 1e-12 and p_loss <= alpha),
    }


def sign_test_p_loss(wins: int, losses: int) -> float:
    """Exact one-sided sign-test p-value for "the candidate loses more questions than it wins"."""
    n = wins + losses
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(losses, n + 1)) / 2**n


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
    tv_vs_base: float | None = None,
    tv_cap: float | None = None,
) -> dict[str, Any]:
    """Evaluate paired 2-sigma accuracy gain, min-n guard, McNemar test, KL, and TV via Rust."""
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
    result = dict(json.loads(raw))
    result["kl_budget"] = float(kl_budget)
    if abs(float(kl_budget) - DEFAULT_KL_BUDGET) > 1e-12:
        result["kl_budget_source"] = f"explicit anchor-KL budget ({kl_budget} nats)"
    result["tv_vs_base"] = float(tv_vs_base) if tv_vs_base is not None else None
    result["tv_cap"] = float(tv_cap) if tv_cap is not None else None
    if tv_vs_base is not None and tv_cap is not None:
        tv_pass = float(tv_vs_base) <= float(tv_cap)
        result["tv_checked"] = True
        result["tv_pass"] = tv_pass
        if not tv_pass:
            result["promote"] = False
    else:
        result["tv_checked"] = False
        result["tv_pass"] = None
    return result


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
    parser.add_argument("--regime", choices=VALID_DRIFT_REGIMES, default=None)
    parser.add_argument("--kl-budget", type=float, default=None)
    parser.add_argument("--tv", type=float, default=None, help="Measured TV drift vs base")
    parser.add_argument("--tv-cap", type=float, default=None, help="Per-round TV drift cap")
    parser.add_argument("--min-n", type=int, default=DEFAULT_MIN_N)
    args = parser.parse_args(argv)

    resolved_caps = resolve_regime_drift_caps(
        args.regime, kl_budget=args.kl_budget, per_round_tv_cap=args.tv_cap
    )
    kl_budget = float(resolved_caps["kl_budget"])
    tv_cap = resolved_caps["per_round_tv_cap"]

    anchor_kl = args.anchor_kl
    tv_vs_base: float | None = args.tv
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
        if tv_vs_base is None and measured.get("tv_vs_base") is not None:
            tv_vs_base = float(measured["tv_vs_base"])
        anchor_kl_source = "measured"

    result = promotion_decision(
        args.base,
        args.cand,
        anchor_kl=anchor_kl,
        max_logit_shift=max_logit_shift,
        anchor_kl_source=anchor_kl_source,
        z_threshold=args.z_threshold,
        kl_budget=kl_budget,
        min_n=args.min_n,
        tv_vs_base=tv_vs_base,
        tv_cap=tv_cap,
    )
    if args.regime is not None:
        result["drift_regime"] = args.regime
        if args.kl_budget is None:
            result["kl_budget_source"] = f"regime '{args.regime}' preset ({kl_budget} nats)"
    result["task"] = args.task
    cand_path = Path(args.cand)
    out_path = cand_path.parent / "promotion.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
