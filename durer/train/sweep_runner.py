"""Dry-run planner for the 16-model CN / US / EU `trialproof` `standard-v1` sweep."""

from __future__ import annotations

import json
import shlex
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _slug(model_id: str) -> str:
    out = []
    for ch in model_id.lower():
        if ch.isalnum() or ch in ".-":
            out.append(ch)
        elif not out or out[-1] != "-":
            out.append("-")
    return "".join(out).strip("-")


def plan_trialproof_sweep(
    suite_path: str | Path,
    *,
    out_dir: str | Path,
    tier: str = "all",
    region: str = "all",
    models: Sequence[str] | None = None,
    domain: str = "text2sql_final_exam",
    lrs: Sequence[float] = (1e-5, 3e-5, 8e-5),
    seeds: Sequence[int] = (0, 1),
    lora_rank: int = 16,
    steps: int = 60,
    tv_cap: float = 0.068,
) -> dict[str, Any]:
    """Generate `sweep_plan.json` and `run_sweep.sh` (strictly planning — executes zero GPUs)."""
    suite = json.loads(Path(suite_path).read_text(encoding="utf-8"))
    if suite.get("schema") != "trialproof-suite-v1":
        raise ValueError(f"Expected schema 'trialproof-suite-v1', got {suite.get('schema')!r}")

    allow_set = {m.lower() for m in models} if models else None
    selected: list[dict[str, Any]] = []
    for spec in suite.get("models", []):
        if tier != "all" and spec.get("tier_class") != tier:
            continue
        if region != "all" and spec.get("region") != region:
            continue
        if allow_set is not None and str(spec.get("model", "")).lower() not in allow_set:
            continue
        selected.append(spec)

    jobs: list[dict[str, Any]] = []
    sh_lines = [
        "#!/usr/bin/env bash",
        "# Auto-generated trialproof standard-v1 sweep plan (DRY-RUN REVIEW BEFORE EXECUTION)",
        "set -euo pipefail",
        'OUT_ROOT="${OUT_ROOT:-runs/trialproof-sweep}"',
        'mkdir -p "$OUT_ROOT"',
        "",
    ]
    for spec in selected:
        model_id = str(spec["model"])
        slug = _slug(model_id)
        job_dir = f"$OUT_ROOT/{slug}"
        cmds = {
            "base_eval": (
                f"python -m durer.train.eval_gsm8k --task {shlex.quote(domain)} "
                f"--split test --limit 500 --seed 0 --model {shlex.quote(model_id)} "
                f"--out {job_dir}/base_test"
            ),
            "lr_sweep": [
                (
                    f"python -m durer.train.grpo --task {shlex.quote(domain)} "
                    f"--model {shlex.quote(model_id)} --adapter-type lora --objective cispo "
                    f"--optimizer muon_ogd --rank {int(lora_rank)} --lr {lr:.1e} "
                    f"--kl-beta 0.02 --steps {int(steps)} --stop-on-tv-cap {tv_cap} "
                    f"--seed 0 --out {job_dir}/lr_{lr:.1e}"
                )
                for lr in lrs
            ],
            "sealed_seeds": [
                (
                    f"python -m durer.train.grpo --task {shlex.quote(domain)} "
                    f"--model {shlex.quote(model_id)} --adapter-type lora --objective cispo "
                    f"--optimizer muon_ogd --rank {int(lora_rank)} --lr 3.0e-05 "
                    f"--kl-beta 0.02 --steps {int(steps)} --stop-on-tv-cap {tv_cap} "
                    f"--seed {int(seed)} --out {job_dir}/seed_{int(seed)}"
                )
                for seed in seeds
            ],
            "export_cmd": (
                f"durer trialproof-export --base-summary {job_dir}/base_test/summary.json "
                f"--cand-summary {job_dir}/seed_0_test/summary.json "
                f"--drift {job_dir}/seed_0_drift.json "
                f"--region {shlex.quote(str(spec['region']))} "
                f"--lab {shlex.quote(str(spec['lab']))} "
                f"--tier-class {shlex.quote(str(spec['tier_class']))} "
                f"--regime rlvr --track standard-v1 "
                f"--model-variant {shlex.quote(str(spec['variant']))} "
                f"--params-b {spec['params_b']} "
                f"--license {shlex.quote(str(spec['license']))} "
                f"--run-id {slug}_{domain}_standard-v1 "
                f"--out {job_dir}/trialproof_record.json"
            ),
            "validate_cmd": f"trialproof validate --strict {job_dir}/trialproof_record.json",
        }
        jobs.append(
            {
                "model": model_id,
                "slug": slug,
                "region": spec["region"],
                "lab": spec["lab"],
                "tier_class": spec["tier_class"],
                "variant": spec["variant"],
                "params_b": spec["params_b"],
                "min_vram_gb": spec["min_vram_gb"],
                "license": spec["license"],
                "paired_counterpart": spec.get("paired_counterpart"),
                "commands": cmds,
            }
        )
        sh_lines.append(f"echo '=== [{spec['region']}] {model_id} ({spec['tier_class']}) ==='")
        sh_lines.append(cmds["base_eval"])
        sh_lines.extend(cmds["lr_sweep"])
        sh_lines.extend(cmds["sealed_seeds"])
        sh_lines.append(cmds["export_cmd"])
        sh_lines.append(cmds["validate_cmd"])
        sh_lines.append("")

    plan = {
        "schema": "durer-trialproof-sweep-plan-v1",
        "suite": suite.get("suite", "suite-v1"),
        "track": "standard-v1",
        "domain": domain,
        "tier_filter": tier,
        "region_filter": region,
        "lrs": [float(lr) for lr in lrs],
        "seeds": [int(s) for s in seeds],
        "lora_rank": int(lora_rank),
        "steps": int(steps),
        "tv_cap": float(tv_cap),
        "model_count": len(jobs),
        "jobs": jobs,
    }

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    plan_path = out_root / "sweep_plan.json"
    sh_path = out_root / "run_sweep.sh"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    sh_path.write_text("\n".join(sh_lines), encoding="utf-8")
    return plan
