"""Select the latest checkpoint within the Challenge.lean KL budget for promotion gating."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from typing import Any

from durer.train.gate import DEFAULT_KL_BUDGET


def select_checkpoint(
    run_dir: str | Path,
    kl_budget: float = DEFAULT_KL_BUDGET,
) -> dict[str, Any] | None:
    """Return the latest checkpoint step whose measured `anchor_kl <= kl_budget` and dir exists."""
    root = Path(run_dir)
    metrics_path = root / "metrics.jsonl"
    if not metrics_path.exists():
        return None

    best: dict[str, Any] | None = None
    with metrics_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            anchor_kl = row.get("anchor_kl")
            if anchor_kl is None:
                continue
            kl_val = float(anchor_kl)
            step = int(row["step"])
            ckpt_dir = root / f"step_{step:04d}"
            if kl_val <= kl_budget and ckpt_dir.is_dir():
                if best is None or step > int(best["step"]):
                    best = {
                        "step": step,
                        "adapter_dir": str(ckpt_dir),
                        "anchor_kl": kl_val,
                    }
    return best


def final_info(run_dir: str | Path) -> dict[str, Any]:
    """Return final checkpoint path and `last_anchor_kl` from `summary.json`."""
    root = Path(run_dir)
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "adapter_dir": str(root / "final"),
        "anchor_kl": summary.get("last_anchor_kl"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Select KL-budgeted GRPO checkpoint")
    parser.add_argument("--run-dir", required=True, help="GRPO output run directory")
    parser.add_argument("--kl-budget", type=float, default=DEFAULT_KL_BUDGET)
    parser.add_argument("--shell", action="store_true", help="Emit shell variable assignments")
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    selected = select_checkpoint(run_dir, kl_budget=args.kl_budget)
    final = final_info(run_dir)
    payload = {
        "kl_budget": args.kl_budget,
        "selected": selected,
        "final": final,
    }
    (run_dir / "selection.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.shell:
        if selected is not None:
            print(f"SEL_STEP={shlex.quote(str(selected['step']))}")
            print(f"SEL_ADAPTER={shlex.quote(str(selected['adapter_dir']))}")
            print(f"SEL_ANCHOR_KL={shlex.quote(str(selected['anchor_kl']))}")
        else:
            print("SEL_STEP=none")
        print(f"FINAL_ADAPTER={shlex.quote(str(final['adapter_dir']))}")
        final_kl = "" if final["anchor_kl"] is None else str(final["anchor_kl"])
        print(f"FINAL_ANCHOR_KL={shlex.quote(final_kl)}")
    else:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
