"""Dry-run planner for the 16-model CN / US / EU `trialproof` `standard-v1` sweep."""

from __future__ import annotations

import json
import shlex
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from durer.trialproof import VALID_TRIALPROOF_REGIMES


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
    objective: str = "cispo",
    regime: str = "rlvr",
    limit: int = 500,
    eval_batch_size: int = 32,
    micro_batch: int = 1,
    gradient_checkpointing: bool = True,
    skip_lr_sweep: bool = False,
    lrs: Sequence[float] = (1e-5, 3e-5, 8e-5),
    seeds: Sequence[int] = (0, 1),
    lora_rank: int = 16,
    steps: int = 60,
    tv_cap: float = 0.068,
) -> dict[str, Any]:
    """Generate `sweep_plan.json` and `run_sweep.sh` (strictly planning — executes zero GPUs)."""
    if regime not in VALID_TRIALPROOF_REGIMES:
        expected = ", ".join(VALID_TRIALPROOF_REGIMES)
        raise ValueError(f"Invalid regime {regime!r}; expected one of {expected}")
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

    gc_flag = " --gradient-checkpointing" if gradient_checkpointing else ""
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
        drift_and_gate = (
            f"python - {shlex.quote(model_id)} {shlex.quote(domain)} {shlex.quote(regime)} "
            f"{job_dir}/seed_0/final {job_dir}/base_test/eval.jsonl "
            f"{job_dir}/seed_0_test/eval.jsonl "
            f"{job_dir}/seed_0_drift.json {job_dir}/seed_0_promotion.json <<'PY'\n"
            "import json, sys\n"
            "from pathlib import Path\n"
            "from durer.train.gate import promotion_decision, resolve_regime_drift_caps\n"
            "from durer.train.kl import measure_adapter_anchor_kl\n"
            "model_id, task_name, regime = sys.argv[1], sys.argv[2], sys.argv[3]\n"
            "ad, base_j, cand_j, drift_p, promo_p = map(Path, sys.argv[4:9])\n"
            "caps = resolve_regime_drift_caps(regime)\n"
            "if drift_p.is_file() and drift_p.stat().st_size > 0:\n"
            "    drift = json.loads(drift_p.read_text(encoding='utf-8'))\n"
            "else:\n"
            "    drift = measure_adapter_anchor_kl(model_id=model_id, adapter_type='lora', "
            "adapter_path=str(ad), task_name=task_name, anchor_limit=256, max_new_tokens=64, "
            "micro_batch=2, seed=0)\n"
            "    drift_p.write_text(json.dumps(drift, indent=2) + '\\n', encoding='utf-8')\n"
            "promo = promotion_decision(base_j, cand_j, anchor_kl=float(drift['anchor_kl']), "
            "max_logit_shift=float(drift.get('max_logit_shift', 0.0)), "
            "anchor_kl_source='measured', "
            "kl_budget=float(caps['kl_budget']), min_n=30, "
            "tv_vs_base=float(drift['tv_vs_base']) "
            "if drift.get('tv_vs_base') is not None else None, "
            "tv_cap=float(caps['per_round_tv_cap']) "
            "if caps.get('per_round_tv_cap') is not None else None)\n"
            "promo['drift_regime'] = regime\n"
            "promo['task'] = task_name\n"
            "promo_p.write_text(json.dumps(promo, indent=2) + '\\n', encoding='utf-8')\n"
            "PY"
        )
        cmds: dict[str, Any] = {
            "base_eval": (
                f"python -m durer.train.eval_gsm8k --task {shlex.quote(domain)} "
                f"--split test --limit {int(limit)} --seed 0 --split-seed 0 "
                f"--model {shlex.quote(model_id)} --batch-size {int(eval_batch_size)} "
                f"--resume --out {job_dir}/base_test"
            ),
            "lr_sweep": (
                []
                if skip_lr_sweep
                else [
                    (
                        f"python -m durer.train.grpo --task {shlex.quote(domain)} "
                        f"--model {shlex.quote(model_id)} --adapter-type lora "
                        f"--objective {shlex.quote(objective)} --optimizer muon_ogd "
                        f"--rank {int(lora_rank)} --lr {lr:.1e} --kl-beta 0.02 "
                        f"--steps {int(steps)} --micro-batch {int(micro_batch)} "
                        f"--stop-on-tv-cap {tv_cap}{gc_flag} --seed 0 --resume "
                        f"--out {job_dir}/lr_{lr:.1e}"
                    )
                    for lr in lrs
                ]
            ),
            "sealed_seeds": [
                (
                    f"python -m durer.train.grpo --task {shlex.quote(domain)} "
                    f"--model {shlex.quote(model_id)} --adapter-type lora "
                    f"--objective {shlex.quote(objective)} --optimizer muon_ogd "
                    f"--rank {int(lora_rank)} --lr 3.0e-05 --kl-beta 0.02 "
                    f"--steps {int(steps)} --micro-batch {int(micro_batch)} "
                    f"--stop-on-tv-cap {tv_cap}{gc_flag} --seed {int(seed)} --resume "
                    f"--out {job_dir}/seed_{int(seed)}"
                )
                for seed in seeds
            ],
            "cand_eval": (
                f"python -m durer.train.eval_gsm8k --task {shlex.quote(domain)} "
                f"--split test --limit {int(limit)} --seed 0 --split-seed 0 "
                f"--model {shlex.quote(model_id)} --adapter-type lora "
                f"--adapter {job_dir}/seed_0/final --batch-size {int(eval_batch_size)} "
                f"--resume --out {job_dir}/seed_0_test"
            ),
            "drift_and_gate": drift_and_gate,
            "export_cmd": (
                f"durer trialproof-export --base-summary {job_dir}/base_test/summary.json "
                f"--cand-summary {job_dir}/seed_0_test/summary.json "
                f"--promotion {job_dir}/seed_0_promotion.json "
                f"--drift {job_dir}/seed_0_drift.json "
                f"--region {shlex.quote(str(spec['region']))} "
                f"--lab {shlex.quote(str(spec['lab']))} "
                f"--tier-class {shlex.quote(str(spec['tier_class']))} "
                f"--regime {shlex.quote(regime)} --track standard-v1 "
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
        sh_lines.append(cmds["cand_eval"])
        sh_lines.append(cmds["drift_and_gate"])
        sh_lines.append(cmds["export_cmd"])
        sh_lines.append(cmds["validate_cmd"])
        sh_lines.append("")

    plan = {
        "schema": "durer-trialproof-sweep-plan-v1",
        "suite": suite.get("suite", "suite-v1"),
        "track": "standard-v1",
        "domain": domain,
        "objective": objective,
        "regime": regime,
        "limit": int(limit),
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
