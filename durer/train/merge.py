"""Seed soups (PR-058) and the round-interference diagnostic (PR-067) for PEFT LoRA adapters.

Both work on weight deltas `scale * B @ A`, on CPU, from saved adapter folders:

    python -m durer.train.merge soup --adapters A B C --method plain --rank 8 --out DIR
    python -m durer.train.merge interference --parent ROUND_1 --candidate ROUND_2
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from durer.train.certificate import _lora_scale

Factors = dict[str, tuple[torch.Tensor, torch.Tensor]]

MERGE_METHODS = ("plain", "ties", "dare")


def load_lora_factors(adapter_dir: str | Path) -> Factors:
    """Return `{module key: (B * scale, A)}` so that each weight delta is `B @ A`."""
    from safetensors.torch import load_file

    path = Path(adapter_dir)
    cfg = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    unsupported = [
        k for k in ("rank_pattern", "alpha_pattern", "use_rslora", "use_dora") if cfg.get(k)
    ]
    if unsupported:
        raise ValueError(f"{path}: unsupported LoRA options {unsupported}")
    tensors = load_file(str(path / "adapter_model.safetensors"))
    scale = _lora_scale(path)
    factors: Factors = {}
    for key, a in tensors.items():
        if ".lora_A." in key:
            b = tensors[key.replace(".lora_A.", ".lora_B.")]
            factors[key] = (b.double() * scale, a.double())
    if 2 * len(factors) != len(tensors):
        raise ValueError(f"{path}: expected only paired lora_A/lora_B tensors")
    return factors


def _ties(deltas: Sequence[torch.Tensor], weights: Sequence[float], keep: float) -> torch.Tensor:
    """TIES: keep each delta's largest entries, then average those that agree with the majority."""
    stack = []
    for delta in deltas:
        k = max(1, int(round(keep * delta.numel())))
        floor = delta.abs().flatten().kthvalue(delta.numel() - k + 1).values
        stack.append(torch.where(delta.abs() >= floor, delta, 0.0))
    trimmed = torch.stack(stack)
    w = torch.tensor(weights, dtype=trimmed.dtype).view(-1, 1, 1)
    sign = torch.sign((trimmed * w).sum(dim=0))
    agree = (torch.sign(trimmed) == sign) & (trimmed != 0)
    return (trimmed * w * agree).sum(dim=0) / (w * agree).sum(dim=0).clamp_min(1e-12)


def soup_lora_adapters(
    adapter_dirs: Sequence[str | Path],
    out_dir: str | Path,
    *,
    weights: Sequence[float] | None = None,
    method: str = "plain",
    rank: int | None = None,
    ties_keep: float = 0.2,
    dare_drop: float = 0.5,
    seed: int = 0,
) -> dict[str, Any]:
    """Merge LoRA adapters of one base model into a single PEFT adapter folder.

    `plain` averages the weight deltas exactly. `ties` and `dare` edit the dense deltas
    first. The result is cut to `rank` by SVD (default: the sum of the input ranks, which
    loses nothing for `plain`). `energy_kept` is the share of the merged delta's squared
    norm that survives the cut.
    """
    from safetensors.torch import save_file

    if method not in MERGE_METHODS:
        raise ValueError(f"method must be one of {MERGE_METHODS}, got {method!r}")
    if len(adapter_dirs) < 2:
        raise ValueError("A soup needs at least two adapters")
    mix = [1.0 / len(adapter_dirs)] * len(adapter_dirs) if weights is None else list(weights)
    if len(mix) != len(adapter_dirs):
        raise ValueError("weights must have one entry per adapter")
    inputs = [load_lora_factors(d) for d in adapter_dirs]
    if any(f.keys() != inputs[0].keys() for f in inputs):
        raise ValueError("Adapters target different modules")
    configs = [json.loads((Path(d) / "adapter_config.json").read_text()) for d in adapter_dirs]
    bases = {c.get("base_model_name_or_path") for c in configs}
    if len(bases) != 1:
        raise ValueError(f"Adapters come from different base models: {sorted(map(str, bases))}")

    gen = torch.Generator().manual_seed(seed)
    out_rank = rank if rank is not None else sum(int(c["r"]) for c in configs)
    merged: dict[str, torch.Tensor] = {}
    kept_sq = total_sq = 0.0
    for key in inputs[0]:
        pairs = [f[key] for f in inputs]
        if method == "plain":
            # SVD of the stacked low-rank factors, without forming the dense delta.
            q_b, r_b = torch.linalg.qr(
                torch.cat([b * w for (b, _), w in zip(pairs, mix, strict=True)], dim=1)
            )
            q_a, r_a = torch.linalg.qr(torch.cat([a for _, a in pairs], dim=0).T)
            u, s, vt = torch.linalg.svd(r_b @ r_a.T, full_matrices=False)
            u, vt = q_b @ u, vt @ q_a.T
        else:
            deltas = [b @ a for b, a in pairs]
            if method == "ties":
                dense = _ties(deltas, mix, ties_keep)
            else:
                dense = torch.zeros_like(deltas[0])
                for delta, w in zip(deltas, mix, strict=True):
                    keep = torch.rand(delta.shape, generator=gen) >= dare_drop
                    dense += w * delta * keep / (1.0 - dare_drop)
            u, s, vt = torch.linalg.svd(dense, full_matrices=False)
        n = min(out_rank, s.numel())
        root = s[:n].sqrt()
        b_out = torch.zeros(u.shape[0], out_rank)
        a_out = torch.zeros(out_rank, vt.shape[1])
        b_out[:, :n] = (u[:, :n] * root).float()
        a_out[:n] = (root.unsqueeze(1) * vt[:n]).float()
        merged[key] = a_out.contiguous()
        merged[key.replace(".lora_A.", ".lora_B.")] = b_out.contiguous()
        kept_sq += float((s[:n] ** 2).sum())
        total_sq += float((s**2).sum())

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
    config = {**configs[0], "r": out_rank, "lora_alpha": out_rank}
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    report = {
        "method": method,
        "adapters": [str(d) for d in adapter_dirs],
        "weights": mix,
        "rank": out_rank,
        "energy_kept": round(kept_sq / total_sq, 6) if total_sq > 0.0 else 1.0,
        "seed": seed,
    }
    (out / "soup.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def round_interference(parent_dir: str | Path, candidate_dir: str | Path) -> dict[str, Any]:
    """Compare a later round's own update with the parent update it was trained on top of.

    For parent delta `P` and round update `U = C - P`, per module and overall:
    - `cosine`: alignment of `U` with `P`. Negative means the round undoes its parent.
    - `undone_share`: how much of `P` was removed along its own direction (0 if none).
    - `output_overlap`: share of `U`'s energy inside the parent's output subspace.
      `chance_overlap` is what a random update would score.
    """
    parent, cand = load_lora_factors(parent_dir), load_lora_factors(candidate_dir)
    if parent.keys() != cand.keys():
        raise ValueError("Parent and candidate target different modules")
    modules: dict[str, dict[str, float]] = {}
    sums = dict.fromkeys(("dot", "p_sq", "u_sq", "in_sq", "chance_sq"), 0.0)
    for key, (b_p, a_p) in parent.items():
        delta_p = b_p @ a_p
        b_c, a_c = cand[key]
        update = b_c @ a_c - delta_p
        left, sing, _ = torch.linalg.svd(delta_p, full_matrices=False)
        basis = left[:, sing > 1e-9 * max(float(sing[0]), 1e-30)][:, : b_p.shape[1]]
        dot = float((update * delta_p).sum())
        p_sq, u_sq = float((delta_p**2).sum()), float((update**2).sum())
        in_sq = float(((basis.T @ update) ** 2).sum())
        chance = basis.shape[1] / delta_p.shape[0]
        modules[key.split(".lora_A.")[0]] = {
            "cosine": round(dot / max((p_sq * u_sq) ** 0.5, 1e-30), 6),
            "undone_share": round(max(0.0, -dot / max(p_sq, 1e-30)), 6),
            "output_overlap": round(in_sq / max(u_sq, 1e-30), 6),
            "chance_overlap": round(chance, 6),
        }
        for name, value in zip(sums, (dot, p_sq, u_sq, in_sq, chance * u_sq), strict=True):
            sums[name] += value
    return {
        "parent": str(parent_dir),
        "candidate": str(candidate_dir),
        "cosine": round(sums["dot"] / max((sums["p_sq"] * sums["u_sq"]) ** 0.5, 1e-30), 6),
        "undone_share": round(max(0.0, -sums["dot"] / max(sums["p_sq"], 1e-30)), 6),
        "output_overlap": round(sums["in_sq"] / max(sums["u_sq"], 1e-30), 6),
        "chance_overlap": round(sums["chance_sq"] / max(sums["u_sq"], 1e-30), 6),
        "update_to_parent_norm": round((sums["u_sq"] / max(sums["p_sq"], 1e-30)) ** 0.5, 6),
        "modules": modules,
    }


def gain_retention(
    base: dict[int, bool], parent: dict[int, bool], candidate: dict[int, bool]
) -> dict[str, Any]:
    """Of the rows the parent fixed, how many the candidate still gets right.

    Counts only rows all three evals saw: with a `dev_limit` below the split size, each
    round draws its own subset.
    """
    shared = base.keys() & parent.keys() & candidate.keys()
    fixed = [i for i in shared if parent[i] and not base[i]]
    kept = sum(candidate[i] for i in fixed)
    return {
        "rows_compared": len(shared),
        "rows_parent_fixed": len(fixed),
        "still_right": kept,
        "gain_kept_share": round(kept / len(fixed), 4) if fixed else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    soup = sub.add_parser("soup")
    soup.add_argument("--adapters", nargs="+", required=True)
    soup.add_argument("--weights", nargs="+", type=float, default=None)
    soup.add_argument("--method", choices=MERGE_METHODS, default="plain")
    soup.add_argument("--rank", type=int, default=None)
    soup.add_argument("--seed", type=int, default=0)
    soup.add_argument("--out", required=True)
    inter = sub.add_parser("interference")
    inter.add_argument("--parent", required=True)
    inter.add_argument("--candidate", required=True)
    args = parser.parse_args(argv)
    if args.command == "soup":
        report = soup_lora_adapters(
            args.adapters,
            args.out,
            weights=args.weights,
            method=args.method,
            rank=args.rank,
            seed=args.seed,
        )
    else:
        report = round_interference(args.parent, args.candidate)
        report.pop("modules")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
