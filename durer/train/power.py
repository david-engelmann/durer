"""Paired McNemar sample-size and minimum-detectable-effect (MDE) calculator."""

from __future__ import annotations

import argparse
import json
import math
from statistics import NormalDist
from typing import Any


def discordant_rate_from_regression(delta: float, regression_rate: float = 0.015) -> float:
    """Compute total paired discordant rate `p_disc = delta + 2 * regression_rate`."""
    if regression_rate < 0.0:
        raise ValueError("regression_rate must be non-negative")
    return min(1.0, max(0.0, float(delta) + 2.0 * float(regression_rate)))


def required_n(
    delta: float,
    discordant_rate: float,
    *,
    z_alpha: float = 2.0,
    power: float = 0.80,
) -> int:
    """Connor (1987) paired McNemar required sample size for improvement `delta`."""
    if delta <= 0.0 or delta >= 1.0:
        raise ValueError("delta must lie in (0, 1)")
    if discordant_rate < delta or discordant_rate > 1.0:
        raise ValueError("discordant_rate must satisfy delta <= discordant_rate <= 1.0")
    if not (0.0 < power < 1.0):
        raise ValueError("power must lie in (0, 1)")

    z_beta = NormalDist().inv_cdf(power)
    var_h1 = max(discordant_rate - delta * delta, 1e-12)
    num = z_alpha * math.sqrt(discordant_rate) + z_beta * math.sqrt(var_h1)
    return math.ceil((num / delta) ** 2)


def min_detectable_effect(
    n: int,
    *,
    discordant_rate: float | None = None,
    regression_rate: float = 0.015,
    z_alpha: float = 2.0,
    power: float = 0.80,
) -> float:
    """Smallest positive gain `delta` detectable with >= `power` at sample size `n`."""
    if n < 2:
        raise ValueError("n must be >= 2")
    if not (0.0 < power < 1.0):
        raise ValueError("power must lie in (0, 1)")

    lo = 1e-6
    hi = discordant_rate if discordant_rate is not None else 0.999
    if discordant_rate is not None:
        if not (0.0 < discordant_rate <= 1.0):
            raise ValueError("discordant_rate must lie in (0, 1]")
        hi_probe = min(discordant_rate, 0.999999)
        if required_n(hi_probe, discordant_rate, z_alpha=z_alpha, power=power) > n:
            return discordant_rate

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        p_disc = (
            discordant_rate
            if discordant_rate is not None
            else discordant_rate_from_regression(mid, regression_rate=regression_rate)
        )
        if p_disc < mid:
            lo = mid
            continue
        req = required_n(mid, p_disc, z_alpha=z_alpha, power=power)
        if req > n:
            lo = mid
        else:
            hi = mid
    return hi


def power_report(
    *,
    p0: float,
    n: int,
    discordant_rate: float | None = None,
    regression_rate: float = 0.015,
    z_alpha: float = 2.0,
    power: float = 0.80,
) -> dict[str, Any]:
    """Compute MDE at `n` and `n=1287`, plus required `n` across standard target gains."""
    mde_n = min_detectable_effect(
        n,
        discordant_rate=discordant_rate,
        regression_rate=regression_rate,
        z_alpha=z_alpha,
        power=power,
    )
    mde_1287 = min_detectable_effect(
        1287,
        discordant_rate=discordant_rate,
        regression_rate=regression_rate,
        z_alpha=z_alpha,
        power=power,
    )
    required_by_delta: dict[str, int] = {}
    for target_pct in (2.0, 3.0, 4.0, 5.0):
        d = target_pct / 100.0
        p_disc = (
            discordant_rate
            if discordant_rate is not None
            else discordant_rate_from_regression(d, regression_rate=regression_rate)
        )
        if p_disc >= d:
            required_by_delta[f"+{target_pct:.0f}pp"] = required_n(
                d, p_disc, z_alpha=z_alpha, power=power
            )

    return {
        "p0": p0,
        "n": n,
        "z_alpha": z_alpha,
        "power": power,
        "regression_rate": regression_rate if discordant_rate is None else None,
        "discordant_rate": discordant_rate,
        "mde_pct_pts": round(mde_n * 100.0, 2),
        "mde_1287_pct_pts": round(mde_1287 * 100.0, 2),
        "required_n": required_by_delta,
    }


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
