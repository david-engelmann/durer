"""Select the latest checkpoint within the Challenge.lean KL budget via compiled Rust."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from typing import Any

from durer import _native
from durer.train.gate import DEFAULT_KL_BUDGET


def select_checkpoint(
    run_dir: str | Path,
    kl_budget: float = DEFAULT_KL_BUDGET,
) -> dict[str, Any] | None:
    """Return the latest checkpoint step whose measured `anchor_kl <= kl_budget` and dir exists."""
    raw = _native.select_checkpoint_json(str(run_dir), float(kl_budget))
    return dict(json.loads(raw)) if raw is not None else None


def select_checkpoint_by_tv(
    run_dir: str | Path,
    tv_cap: float,
) -> dict[str, Any] | None:
    """Return the latest checkpoint step whose measured `round_tv <= tv_cap` and dir exists."""
    raw = _native.select_checkpoint_by_tv_json(str(run_dir), float(tv_cap))
    return dict(json.loads(raw)) if raw is not None else None


def final_info(run_dir: str | Path) -> dict[str, Any]:
    """Return final checkpoint path and `last_anchor_kl` from `summary.json`."""
    return dict(json.loads(_native.final_info_json(str(run_dir))))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Select KL-budgeted GRPO checkpoint")
    parser.add_argument("--run-dir", required=True, help="GRPO output run directory")
    parser.add_argument("--kl-budget", type=float, default=DEFAULT_KL_BUDGET)
    parser.add_argument(
        "--tv-cap",
        type=float,
        default=None,
        help="Optional measured round TV cap; selects checkpoint by TV instead of KL (PR-080)",
    )
    parser.add_argument("--shell", action="store_true", help="Emit shell variable assignments")
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    if args.tv_cap is not None:
        selected = select_checkpoint_by_tv(run_dir, tv_cap=args.tv_cap)
    else:
        selected = select_checkpoint(run_dir, kl_budget=args.kl_budget)
    final = final_info(run_dir)
    payload = {
        "kl_budget": args.kl_budget,
        "tv_cap": args.tv_cap,
        "select_by": "tv" if args.tv_cap is not None else "kl",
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
