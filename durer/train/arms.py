"""Compare experiment arms on paired rows, with KL and training cost (roadmap protocol).

    python -m durer.train.arms runs --control RUN_DIR --arm RUN_DIR
    python -m durer.train.arms evals --control A/eval.jsonl --arm B/eval.jsonl
    python -m durer.train.arms confirm --name NAME --slice 6 \\
        --control-adapters C0 C1 --arm-adapters A0 A1 --root RUNS_ROOT

`runs` reads finished loop runs (`<run>/seed_*/round_01`) and compares their dev evals
on every seed both have. The same row seen under several seeds counts as one observation.

`confirm` is the single test read an experiment gets. It claims a slice of the held-out
pool in `<root>/test_slices.json`, which refuses rows any earlier decision used.

`pick-schedule` applies the rule fixed in ADR-0011 Amendment 1 to choose the training
schedule a compounding run uses, from results already on disk. It reads no test rows.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ADVANCE_Z = 1.5
CONFIRM_Z = 2.0


def _rows(path: Path) -> dict[str, bool]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {str(r["id"]): bool(r["correct"]) for r in map(json.loads, filter(None, lines))}


def _besides_columns(pairs: Iterable[tuple[Path, Path]]) -> dict[str, Any] | None:
    """Repeat a SQL comparison with extra columns forgiven. A report, never a criterion.

    If a gain disappears here, the arm learned which columns the dataset shows, not SQL.
    """
    from durer.tasks.text2sql import saved_row_besides_columns

    graded = []
    for pair in pairs:
        sides = []
        for path in pair:
            rows = map(json.loads, filter(None, path.read_text(encoding="utf-8").splitlines()))
            side = {str(r["id"]): saved_row_besides_columns(r) for r in rows}
            if None in side.values():
                return None
            sides.append({row_id: bool(ok) for row_id, ok in side.items()})
        graded.append((sides[0], sides[1]))
    return paired_delta(graded)


def paired_delta(pairs: Iterable[tuple[dict[str, bool], dict[str, bool]]]) -> dict[str, Any]:
    """Mean per-row accuracy difference (arm - control), clustering repeats of a row."""
    diffs: dict[str, list[int]] = {}
    n_pairs = wins = losses = 0
    for control, arm in pairs:
        if control.keys() != arm.keys():
            raise ValueError("Arms were evaluated on different rows; the comparison is not paired")
        for row_id, ok in arm.items():
            diff = int(ok) - int(control[row_id])
            diffs.setdefault(row_id, []).append(diff)
            n_pairs += 1
            wins += diff > 0
            losses += diff < 0
    if not diffs:
        raise ValueError("No paired rows to compare")
    total = [sum(d) for d in diffs.values()]
    n = len(total)
    delta = sum(total) / n_pairs
    spread = sum((t - delta * len(d)) ** 2 for t, d in zip(total, diffs.values(), strict=True))
    se = math.sqrt(spread) / n_pairs
    return {
        "n_rows": n,
        "n_pairs": n_pairs,
        "wins": wins,
        "losses": losses,
        "delta_pts": round(100 * delta, 3),
        "se_pts": round(100 * se, 3),
        "z": round(delta / se, 3) if se > 0 else 0.0,
    }


def _round_stats(round_dir: Path) -> dict[str, Any]:
    ledger = round_dir.parent / "ledger.jsonl"
    kl = None
    for line in filter(None, ledger.read_text(encoding="utf-8").splitlines()):
        entry = json.loads(line)
        is_round = int(entry["round"]) == int(round_dir.name.split("_")[1])
        if is_round and entry["stage"] == "select_checkpoint":
            kl = entry["metrics"]["train_anchor_kl"]
            adapter = entry["artifacts"]["adapter_dir"]
    train = json.loads((round_dir / "train" / "summary.json").read_text(encoding="utf-8"))
    base, cand = _rows(round_dir / "base_dev/eval.jsonl"), _rows(round_dir / "cand_dev/eval.jsonl")
    gain = sum(cand.values()) / len(cand) - sum(base.values()) / len(base)
    return {"gain": gain, "kl": kl, "wall_s": train.get("wall_s"), "adapter": adapter}


def _mean(values: Iterable[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return sum(known) / len(known) if known else None


def compare_runs(control: str | Path, arm: str | Path, *, round_idx: int = 1) -> dict[str, Any]:
    """Paired dev comparison of two loop runs, plus gain, KL, gain per nat and train time."""
    seeds = sorted(
        p.name
        for p in Path(arm).glob("seed_*")
        if (Path(control) / p.name / f"round_{round_idx:02d}/cand_dev/eval.jsonl").is_file()
        and (p / f"round_{round_idx:02d}/cand_dev/eval.jsonl").is_file()
    )
    if not seeds:
        raise ValueError(f"No finished seed in common between {control} and {arm}")
    report: dict[str, Any] = {"seeds": seeds}
    dirs = {
        name: [Path(root) / s / f"round_{round_idx:02d}" for s in seeds]
        for name, root in (("control", control), ("arm", arm))
    }
    for name, rounds in dirs.items():
        stats = [_round_stats(d) for d in rounds]
        gain = sum(s["gain"] for s in stats) / len(stats)
        kl, wall = _mean(s["kl"] for s in stats), _mean(s["wall_s"] for s in stats)
        report[name] = {
            "gain_over_base_pts": round(100 * gain, 3),
            "anchor_kl": kl,
            "gain_pts_per_millinat": round(100 * gain / (1000 * kl), 3) if kl else None,
            "train_wall_min": round(wall / 60, 1) if wall is not None else None,
            "adapters": [s["adapter"] for s in stats],
        }
    files = [
        (c / "cand_dev/eval.jsonl", a / "cand_dev/eval.jsonl")
        for c, a in zip(dirs["control"], dirs["arm"], strict=True)
    ]
    report["paired"] = paired_delta((_rows(c), _rows(a)) for c, a in files)
    report["paired_besides_columns"] = _besides_columns(files)
    paired = report["paired"]
    report["advance_to_test"] = paired["delta_pts"] > 0 and paired["z"] >= ADVANCE_Z
    return report


def confirm(
    *,
    name: str,
    root: str | Path,
    slice_index: int,
    control_adapters: list[str],
    arm_adapters: list[str],
    task: str = "text2sql_heldout",
    slice_size: int = 3500,
    control_model: str = "Qwen/Qwen3-0.6B",
    arm_model: str = "Qwen/Qwen3-0.6B",
    arm_vote_n: int = 1,
    split_seed: int = 0,
    batch_size: int = 32,
    arm_batch_size: int | None = None,
    max_new_tokens: int | None = 256,
) -> dict[str, Any]:
    """Read one fresh test slice for an experiment and decide whether it beat the control.

    Adapters pair up by position; a single adapter (or `none` for the bare model) is paired
    with every one on the other side. KL is not measured here: take it from `runs` or
    `durer.train.gate`, since an arm over its budget should never reach this step.
    """
    from durer.train.eval_gsm8k import evaluate_task
    from durer.train.splits import claim_test_slice

    n = max(len(control_adapters), len(arm_adapters))
    if any(len(side) not in (1, n) for side in (control_adapters, arm_adapters)):
        raise ValueError("Give the same number of adapters on both sides, or one on a side")
    claim_test_slice(
        Path(root) / "test_slices.json",
        task=task,
        slice_index=slice_index,
        slice_size=slice_size,
        owner=f"confirm/{name}",
    )
    out = Path(root) / "confirm" / name

    def evaluate(
        side: str, model: str, adapters: list[str], vote_n: int, rows_per_batch: int
    ) -> list[dict[str, bool]]:
        rows = []
        for i, adapter in enumerate(adapters):
            bare = adapter == "none"
            evaluate_task(
                model_id=model,
                task_name=task,
                adapter_type="none" if bare else "lora",
                adapter_path=None if bare else adapter,
                split="test",
                limit=slice_size,
                test_slice=slice_index,
                split_seed=split_seed,
                batch_size=rows_per_batch,
                max_new_tokens=max_new_tokens,
                out_dir=out / f"{side}_{i}",
                resume=True,
                vote_n=vote_n,
            )
            rows.append(_rows(out / f"{side}_{i}" / "eval.jsonl"))
        return rows * (n // len(rows))

    control = evaluate("control", control_model, control_adapters, 1, batch_size)
    arm_rows = arm_batch_size or max(1, batch_size // arm_vote_n)
    arm = evaluate("arm", arm_model, arm_adapters, arm_vote_n, arm_rows)
    per_pair = [paired_delta([pair]) for pair in zip(control, arm, strict=True)]
    pooled = paired_delta(zip(control, arm, strict=True))

    def side_file(side: str, adapters: list[str], i: int) -> Path:
        return out / f"{side}_{i if len(adapters) > 1 else 0}" / "eval.jsonl"

    pairs = [
        (side_file("control", control_adapters, i), side_file("arm", arm_adapters, i))
        for i in range(n)
    ]
    report = {
        "name": name,
        "slice": slice_index,
        "control": {"model": control_model, "adapters": control_adapters},
        "arm": {"model": arm_model, "adapters": arm_adapters, "vote_n": arm_vote_n},
        "pooled": pooled,
        "per_pair": per_pair,
        # A report, never a criterion: the same read with extra or reordered columns forgiven.
        "besides_columns": _besides_columns(pairs),
        "beats_control": pooled["z"] >= CONFIRM_Z and all(p["delta_pts"] > 0 for p in per_pair),
    }
    (out / "confirm.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


SCHEDULES = ("drift_hot", "drift_x64")


def pick_schedule(
    runs: str | Path,
    *,
    tv_cap: float,
    max_drop: float = 0.05,
    z_loss: float = 1.645,
    retention_tasks: tuple[str, ...] = ("gsm8k", "code_pytest"),
) -> dict[str, Any]:
    """Choose the schedule for the compounding run (ADR-0011 Amendment 1), or none.

    1. drift_x32 must have beaten the base on its test slice (`confirm/drift_x32`).
       Otherwise dev gains did not transfer and no schedule is chosen.
    2. A longer or hotter schedule replaces x32 only if it beat x32 on dev (delta > 0,
       z >= 1.5), lost nothing significant on any retention task for any seed it ran, and
       moved the policy at most `tv_cap` in mean TV. Among those, the larger dev gain wins.
    3. Otherwise x32, if its own TV from the base is within `tv_cap` on both seeds.
    """
    from durer.train.gate import retention_decision

    root = Path(runs)
    report: dict[str, Any] = {"tv_cap": tv_cap, "schedule": None, "candidates": {}}
    confirm_path = root / "loop" / "confirm" / "drift_x32" / "confirm.json"
    confirmed = confirm_path.is_file() and bool(
        json.loads(confirm_path.read_text(encoding="utf-8")).get("beats_control")
    )
    report["x32_confirmed"] = confirmed
    if not confirmed:
        report["reason"] = "drift_x32 did not beat the base on test slice 6"
        return report

    def tv(name: str) -> float | None:
        path = root / "drift" / f"{name}.json"
        if not path.is_file():
            return None
        return float(json.loads(path.read_text(encoding="utf-8"))["tv_vs_base"])

    def retention_ok(label: str) -> bool:
        checked = 0
        for seed_dir in sorted((root / "retention").glob(f"{label}-s*")):
            for task in retention_tasks:
                base = root / "retention" / "base" / task / "eval.jsonl"
                cand = seed_dir / task / "eval.jsonl"
                if not (base.is_file() and cand.is_file()):
                    return False
                dec = retention_decision(base, cand, max_drop=max_drop, z_loss=z_loss)
                if not dec["pass"]:
                    return False
                checked += 1
        return checked > 0

    for name in SCHEDULES:
        comparison = root / "loop" / f"exp_{name}" / "comparison_vs_drift_x32.json"
        if not comparison.is_file():
            report["candidates"][name] = {"eligible": False, "reason": "not run"}
            continue
        comp = json.loads(comparison.read_text(encoding="utf-8"))
        cand = {
            "dev_delta_pts": comp["paired"]["delta_pts"],
            "dev_z": comp["paired"]["z"],
            "beats_x32_on_dev": bool(comp["advance_to_test"]),
            "retention_pass": retention_ok(name),
            "tv_vs_base": tv(f"{name}-s1"),
        }
        cand["eligible"] = bool(
            cand["beats_x32_on_dev"]
            and cand["retention_pass"]
            and cand["tv_vs_base"] is not None
            and cand["tv_vs_base"] <= tv_cap
        )
        report["candidates"][name] = cand
    eligible = [n for n in SCHEDULES if report["candidates"][n]["eligible"]]
    x32_tv = [tv(f"drift_x32-s{seed}") for seed in (0, 1)]
    report["candidates"]["drift_x32"] = {"tv_vs_base": x32_tv}
    if eligible:
        report["schedule"] = max(
            eligible, key=lambda n: report["candidates"][n]["dev_delta_pts"]
        ).removeprefix("drift_")
    elif all(t is not None and t <= tv_cap for t in x32_tv):
        report["schedule"] = "x32"
    else:
        report["reason"] = f"drift_x32 moved more than {tv_cap} in mean TV from the base"
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("runs", "evals"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--control", required=True)
        cmd.add_argument("--arm", required=True)
        cmd.add_argument("--out", default=None)
    conf = sub.add_parser("confirm")
    conf.add_argument("--name", required=True)
    conf.add_argument("--root", required=True, help="Folder that holds all loop runs")
    conf.add_argument("--slice", type=int, required=True)
    conf.add_argument("--control-adapters", nargs="+", required=True)
    conf.add_argument("--arm-adapters", nargs="+", required=True)
    conf.add_argument("--control-model", default="Qwen/Qwen3-0.6B")
    conf.add_argument("--arm-model", default="Qwen/Qwen3-0.6B")
    conf.add_argument("--arm-vote-n", type=int, default=1)
    conf.add_argument("--batch-size", type=int, default=32)
    conf.add_argument("--arm-batch-size", type=int, default=None)
    pick = sub.add_parser("pick-schedule")
    pick.add_argument("--runs", required=True, help="OUT_ROOT of the Colab queues")
    pick.add_argument("--tv-cap", type=float, required=True)
    pick.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    if args.command == "pick-schedule":
        report = pick_schedule(args.runs, tv_cap=args.tv_cap)
    elif args.command == "confirm":
        report = confirm(
            name=args.name,
            root=args.root,
            slice_index=args.slice,
            control_adapters=args.control_adapters,
            arm_adapters=args.arm_adapters,
            control_model=args.control_model,
            arm_model=args.arm_model,
            arm_vote_n=args.arm_vote_n,
            batch_size=args.batch_size,
            arm_batch_size=args.arm_batch_size,
        )
    elif args.command == "runs":
        report = compare_runs(args.control, args.arm)
    else:
        files = Path(args.control), Path(args.arm)
        report = paired_delta([(_rows(files[0]), _rows(files[1]))])
        report["besides_columns"] = _besides_columns([files])
    text = json.dumps(report, indent=2)
    print(text)
    if getattr(args, "out", None):
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
