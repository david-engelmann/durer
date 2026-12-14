"""Paired McNemar sample-size and MDE calculator backed by Rust `durer._native`."""

from __future__ import annotations

import argparse
import json
from typing import Any

from durer import _native


def discordant_rate_from_regression(delta: float, regression_rate: float = 0.015) -> float:
    """Compute total paired discordant rate `p_disc = delta + 2 * regression_rate`."""
    return float(_native.discordant_rate_from_regression(float(delta), float(regression_rate)))


def required_n(
    delta: float,
    discordant_rate: float,
    *,
    z_alpha: float = 2.0,
    power: float = 0.80,
) -> int:
    """Connor (1987) paired McNemar required sample size via compiled Rust."""
    return int(
        _native.required_n(float(delta), float(discordant_rate), float(z_alpha), float(power))
    )


def min_detectable_effect(
    n: int,
    *,
    discordant_rate: float | None = None,
    regression_rate: float = 0.015,
    z_alpha: float = 2.0,
    power: float = 0.80,
) -> float:
    """Smallest positive gain `delta` detectable with >= `power` at sample size `n`."""
    return float(
        _native.min_detectable_effect(
            int(n),
            float(discordant_rate) if discordant_rate is not None else None,
            float(regression_rate),
            float(z_alpha),
            float(power),
        )
    )


def power_report(
    *,
    p0: float,
    n: int,
    discordant_rate: float | None = None,
    regression_rate: float = 0.015,
    z_alpha: float = 2.0,
    power: float = 0.80,
) -> dict[str, Any]:
    """Compute MDE at `n` and `n=1287`, plus required `n` across +2..+5pp targets."""
    raw = _native.power_report_json(
        float(p0),
        int(n),
        float(discordant_rate) if discordant_rate is not None else None,
        float(regression_rate),
        float(z_alpha),
        float(power),
    )
    return json.loads(raw)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired McNemar power and MDE calculator")
    parser.add_argument("--p0", type=float, default=0.60, help="Baseline accuracy in [0, 1]")
    parser.add_argument("--n", type=int, default=500, help="Paired evaluation sample size")
    parser.add_argument(
        "--discordant-rate",
        type=float,
        default=None,
        help="Explicit discordant-pair rate (overrides --regression-rate)",
    )
    parser.add_argument(
        "--regression-rate",
        type=float,
        default=0.015,
        help="Assumed base=1, cand=0 regression rate for MDE sweep (default: 0.015)",
    )
    parser.add_argument("--z-alpha", type=float, default=2.0)
    parser.add_argument("--power", type=float, default=0.80)
    args = parser.parse_args(argv)

    rep = power_report(
        p0=args.p0,
        n=args.n,
        discordant_rate=args.discordant_rate,
        regression_rate=args.regression_rate,
        z_alpha=args.z_alpha,
        power=args.power,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
