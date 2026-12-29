"""Command-line interface for Durer (`durer`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from durer import __version__
from durer.arch_registry import ARCH_REGISTRY, get_model_spec
from durer.sync_plugins import (
    DurerLoRAReceiptResolver,
    ReceiptVerificationError,
    blake3_hex,
    verify_adapter_directory_receipt,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="durer",
        description="Durer proof-carrying recursive self-improvement engine CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="Print durer package version")

    arch_parser = sub.add_parser("arch", help="Inspect Apache-2.0 foundation model registry")
    arch_sub = arch_parser.add_subparsers(dest="arch_cmd", required=True)
    arch_sub.add_parser("list", help="List registered Apache-2.0 checkpoints")
    arch_show = arch_sub.add_parser("show", help="Print JSON specification for a checkpoint")
    arch_show.add_argument("model_id", help="Checkpoint identifier (e.g. Qwen/Qwen3-8B)")

    hash_parser = sub.add_parser("hash", help="Compute 64-char BLAKE3 digest of a file")
    hash_parser.add_argument("path", type=Path, help="Path to artifact file")

    verify_parser = sub.add_parser(
        "verify-receipt",
        help="Verify a Ring-0 Ed25519 receipt for CAS LoRA or trained adapter directory",
    )
    verify_parser.add_argument("--pubkey", required=True, help="Ring-0 32-byte Ed25519 pubkey hex")
    verify_parser.add_argument("--cas-dir", type=Path, default=None, help="CAS directory path")
    verify_parser.add_argument("--lora-name", default=None, help="Adapter identifier in CAS")
    verify_parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Target model identifier")
    verify_parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=None,
        help="Trained adapter directory containing attestation.json and durer.receipt.sig",
    )
    verify_parser.add_argument(
        "--promotion",
        type=Path,
        default=None,
        help="Path to promotion.json when validating --adapter-dir",
    )
    verify_parser.add_argument(
        "--certificate",
        type=Path,
        default=None,
        help="Path to certificate.json when validating --adapter-dir",
    )

    loop_parser = sub.add_parser(
        "loop",
        help="Run unattended eval/train/KL-gate/promotion orchestration loop",
    )
    loop_parser.add_argument("--config", type=Path, required=True, help="Loop YAML configuration")
    loop_parser.add_argument("--resume", action="store_true", help="Resume from ledger.jsonl")
    loop_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run offline synthetic dry-run without GPU/HF downloads",
    )
    loop_parser.add_argument(
        "--certificate",
        choices=("none", "lean"),
        default=None,
        help="Certificate mode for promoted adapters (default from config or 'none')",
    )
    loop_parser.add_argument(
        "--all-seeds",
        action="store_true",
        help="Execute across every seed in `seeds` and write `multiseed_summary.json`",
    )
    loop_parser.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help="Override config out_root (e.g. Google Drive persistent dir)",
    )
    loop_parser.add_argument(
        "--lean-verify",
        action="store_true",
        help="Compile generated Solution.lean via `lake env lean` and block promotion on failure",
    )
    loop_parser.add_argument(
        "--commitd-socket",
        type=Path,
        default=None,
        help="Unix socket path for Ring-0 durer-commitd receipt minting",
    )
    loop_parser.add_argument(
        "--lean-witness-key",
        type=Path,
        default=None,
        help="Ring-1 LeanParanoid Ed25519 signing key path (.sk)",
    )
    loop_parser.add_argument(
        "--mech-witness-key",
        type=Path,
        default=None,
        help="Ring-1 MechEval Ed25519 signing key path (.sk)",
    )

    serve_parser = sub.add_parser(
        "serve",
        help="Start Edge Rail OpenAI-compatible HTTP proxy and/or MCP JSON-RPC server",
    )
    serve_parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    serve_parser.add_argument("--port", type=int, default=8080, help="Bind port (default 8080)")
    serve_parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Allow binding beyond loopback interfaces",
    )
    serve_parser.add_argument(
        "--upstream",
        default=None,
        help="Upstream OpenAI-compatible base URL (e.g. http://127.0.0.1:8000)",
    )
    serve_parser.add_argument(
        "--upstream-api-key-env",
        default=None,
        help="Environment variable name holding upstream Bearer token",
    )
    serve_parser.add_argument(
        "--pinned-model",
        default=None,
        help="Optional model/LoRA name forwarded to upstream OpenAI server",
    )
    serve_parser.add_argument(
        "--commitd-socket",
        type=Path,
        default=None,
        help="Unix socket path for querying Ring-0 committed weight_version",
    )
    serve_parser.add_argument(
        "--stdio",
        action="store_true",
        help="Run newline-delimited MCP JSON-RPC 2.0 on stdin/stdout instead of HTTP",
    )

    sub.add_parser("tasks", help="List registered verifiable evaluation/training tasks")

    eval_parser = sub.add_parser("eval", help="Evaluate a model/adapter on a registered task split")
    eval_parser.add_argument("--task", default="gsm8k", help="Registered task name")
    eval_parser.add_argument("--model", default="Qwen/Qwen3-0.6B", help="Model ID or path")
    eval_parser.add_argument("--split", choices=("dev", "test", "anchor"), default="dev")
    eval_parser.add_argument("--limit", type=int, default=200)
    eval_parser.add_argument("--seed", type=int, default=0)
    eval_parser.add_argument("--adapter", default=None, help="Optional adapter directory path")
    eval_parser.add_argument("--adapter-type", choices=("tinylora", "lora"), default="lora")
    eval_parser.add_argument("--batch-size", type=int, default=16)
    eval_parser.add_argument("--max-new-tokens", type=int, default=None)
    eval_parser.add_argument("--out", type=Path, required=True, help="Output eval directory")
    eval_parser.add_argument("--resume", action="store_true")

    report_parser = sub.add_parser(
        "report",
        help="Generate a self-contained HTML5 dashboard for a Durer loop or artifact directory",
    )
    report_parser.add_argument("--run-dir", type=Path, required=True, help="Run or artifact dir")
    report_parser.add_argument("--out", type=Path, default=None, help="Optional output HTML path")

    verify_cert_parser = sub.add_parser(
        "verify-certificate",
        help="Offline verify certificate metrics, Solution.lean, adapter hashes, and eval cone",
    )
    verify_cert_parser.add_argument("--metrics", type=Path, required=True)
    verify_cert_parser.add_argument("--solution", type=Path, default=None)
    verify_cert_parser.add_argument("--adapter-dir", type=Path, default=None)
    verify_cert_parser.add_argument("--promotion", type=Path, default=None)

    package_parser = sub.add_parser(
        "package-adapter",
        help="Build a shareable folder (adapter, evidence, model card). Uploads nothing",
    )
    package_parser.add_argument("--adapter-dir", type=Path, required=True)
    package_parser.add_argument(
        "--evidence-dir", type=Path, required=True, help="Folder with promotion.json"
    )
    package_parser.add_argument("--name", required=True, help="Model card title")
    package_parser.add_argument("--out", type=Path, required=True, help="New or empty folder")
    package_parser.add_argument(
        "--pubkey", default=None, help="Ring-0 public key; also verifies the finished package"
    )

    pub_parser = sub.add_parser(
        "publish-adapter",
        help="Validate BLAKE3/Ed25519 receipt and upload a signed adapter package to HF Hub",
    )
    pub_parser.add_argument("--package-dir", type=Path, required=True)
    pub_parser.add_argument("--repo-id", required=True, help="Target HF model repo (user/name)")
    pub_parser.add_argument("--pubkey", default=None)
    pub_parser.add_argument("--private", action="store_true")
    pub_parser.add_argument("--dry-run", action="store_true")

    init_task_parser = sub.add_parser(
        "init-task",
        help="Scaffold a starter JSONL dataset and loop YAML configuration for a custom task",
    )
    init_task_parser.add_argument("--name", required=True, help="Short slug for the custom task")
    init_task_parser.add_argument("--out", type=Path, required=True, help="Target output directory")

    tp_parser = sub.add_parser(
        "trialproof-export",
        help="Export a canonical trialproof-run-v1 malleability record from Durer artifacts",
    )
    tp_parser.add_argument("--base-summary", type=Path, required=True)
    tp_parser.add_argument("--cand-summary", type=Path, required=True)
    tp_parser.add_argument("--promotion", type=Path, default=None)
    tp_parser.add_argument("--drift", type=Path, default=None)
    tp_parser.add_argument("--receipt", type=Path, default=None)
    tp_parser.add_argument("--ref-summary", type=Path, default=None)
    tp_parser.add_argument("--retention", type=Path, default=None)
    tp_parser.add_argument("--headroom", type=Path, default=None)
    tp_parser.add_argument("--lr-bandwidth", type=Path, default=None)
    tp_parser.add_argument("--suite", default="suite-v1")
    tp_parser.add_argument("--run-id", default=None)
    tp_parser.add_argument("--region", default=None)
    tp_parser.add_argument("--lab", default=None)
    tp_parser.add_argument("--tier-class", default=None)
    tp_parser.add_argument("--regime", choices=("rlvr", "sft", "hybrid"), default=None)
    tp_parser.add_argument("--track", choices=("open-v1", "standard-v1"), default=None)
    tp_parser.add_argument("--grader-version", default=None)
    tp_parser.add_argument("--model-variant", default=None)
    tp_parser.add_argument("--params-b", type=float, default=None)
    tp_parser.add_argument("--license", default=None)
    tp_parser.add_argument("--out", type=Path, required=True)

    sweep_parser = sub.add_parser(
        "trialproof-sweep",
        help="Generate a dry-run two-tier CN/US/EU trialproof standard-v1 sweep plan",
    )
    sweep_parser.add_argument("--suite", type=Path, required=True)
    sweep_parser.add_argument("--out", type=Path, required=True)
    sweep_parser.add_argument("--tier", default="all")
    sweep_parser.add_argument("--region", default="all")
    sweep_parser.add_argument("--domain", default="text2sql_final_exam")
    sweep_parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "version":
        print(f"durer {__version__}")
        return 0

    if args.command == "arch":
        if args.arch_cmd == "list":
            for model_id, spec in ARCH_REGISTRY.items():
                print(f"{model_id}\t{spec.license}\t{spec.text_params:,} params\t{spec.role}")
            return 0
        if args.arch_cmd == "show":
            try:
                spec = get_model_spec(args.model_id)
            except KeyError as exc:
                print(str(exc), file=sys.stderr)
                return 2
            print(json.dumps(asdict(spec), indent=2))
            return 0

    if args.command == "hash":
        if not args.path.is_file():
            print(f"file not found: {args.path}", file=sys.stderr)
            return 2
        print(blake3_hex(args.path.read_bytes()))
        return 0

    if args.command == "verify-receipt":
        if args.adapter_dir is not None:
            try:
                verified = verify_adapter_directory_receipt(
                    args.pubkey,
                    args.adapter_dir,
                    promotion_path=args.promotion,
                    certificate_path=args.certificate,
                )
            except (ReceiptVerificationError, OSError, ValueError) as exc:
                print(f"verification failed: {exc}", file=sys.stderr)
                return 1
            print(json.dumps({"status": "verified", **verified}, indent=2))
            return 0

        if args.cas_dir is None or args.lora_name is None:
            print(
                "verify-receipt requires either --adapter-dir or both --cas-dir and --lora-name",
                file=sys.stderr,
            )
            return 2

        resolver = DurerLoRAReceiptResolver(args.pubkey, args.cas_dir)
        try:
            resolved = resolver.resolve_lora(args.lora_name, args.model)
        except ReceiptVerificationError as exc:
            print(f"verification failed: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "status": "verified",
                    "lora_name": resolved.lora_name,
                    "committed_version": resolved.committed_version,
                    "artifact_digest_hex": resolved.artifact_digest_hex,
                    "merkle_root_hex": resolved.merkle_root_hex,
                    "leaf_index": resolved.leaf_index,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "loop":
        from durer.loop import run_loop, run_multiseed_loop

        if not args.config.is_file():
            print(f"config not found: {args.config}", file=sys.stderr)
            return 2
        runner = run_multiseed_loop if args.all_seeds else run_loop
        summary = runner(
            args.config,
            resume=args.resume,
            dry_run=args.dry_run,
            certificate=args.certificate,
            lean_verify=True if args.lean_verify else None,
            commitd_socket=args.commitd_socket,
            lean_witness_key=args.lean_witness_key,
            mech_witness_key=args.mech_witness_key,
            out_root_base=args.out_root,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "serve":
        from durer.adapters.edge_rail import create_edge_app, run_mcp_stdio, serve_edge_http

        if args.stdio:
            return run_mcp_stdio(
                commitd_socket=args.commitd_socket,
                upstream_configured=bool(args.upstream),
            )
        api_key = os.environ.get(args.upstream_api_key_env) if args.upstream_api_key_env else None
        app = create_edge_app(
            upstream_url=args.upstream,
            upstream_api_key=api_key,
            commitd_socket=args.commitd_socket,
            pinned_model=args.pinned_model,
        )
        serve_edge_http(app, host=args.host, port=args.port, allow_remote=args.allow_remote)
        return 0

    if args.command == "tasks":
        from durer.tasks import list_tasks

        for task_name in list_tasks():
            print(task_name)
        return 0

    if args.command == "eval":
        from durer.train.eval_gsm8k import evaluate_task

        summary = evaluate_task(
            model_id=args.model,
            task_name=args.task,
            split=args.split,
            limit=args.limit,
            seed=args.seed,
            adapter_path=args.adapter,
            adapter_type=args.adapter_type,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            out_dir=args.out,
            resume=args.resume,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "report":
        from durer.loop.report import generate_html_report

        html_path = generate_html_report(args.run_dir, out_html=args.out)
        print(json.dumps({"report_html": str(html_path)}, indent=2))
        return 0

    if args.command == "verify-certificate":
        from durer import _native
        from durer.prover_agent.static_gate import audit_solution_source
        from durer.train.certificate import canonical_adapter_digest

        errors: list[str] = []
        metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
        if metrics.get("envelope_pass") is not True:
            errors.append("certificate_metrics.json has envelope_pass != true")

        is_measured_tv = metrics.get("drift_envelope") == "total_tv_le_measured_chain"
        if is_measured_tv:
            if float(metrics.get("per_round_tv", 1e9)) > float(
                metrics.get("per_round_tv_cap", -1.0)
            ):
                errors.append("per_round_tv exceeds per_round_tv_cap")
            if float(metrics.get("tv_vs_base", 1e9)) > float(
                metrics.get("total_drift_tv_cap", -1.0)
            ):
                errors.append("tv_vs_base exceeds total_drift_tv_cap")

        if args.adapter_dir is not None:
            actual_files = dict(_native.hash_adapter_directory(str(args.adapter_dir)))
            expected_files = metrics.get("adapter_files_blake3")
            if isinstance(expected_files, dict) and actual_files != expected_files:
                errors.append("adapter_files_blake3 mismatch against adapter_dir")
            actual_digest = canonical_adapter_digest(actual_files)
            expected_digest = metrics.get("adapter_blake3")
            if expected_digest is not None and actual_digest != expected_digest:
                errors.append("adapter_blake3 mismatch against adapter_dir")

        if args.solution is not None:
            sol_src = args.solution.read_text(encoding="utf-8")
            audit = audit_solution_source(sol_src)
            if not audit.passed:
                errors.append(f"Solution.lean failed static gate: {audit.violations}")
            if "SafeMeasuredTVCommit" in sol_src:
                for key in ("adapter_blake3", "eval_cone_blake3"):
                    val = metrics.get(key)
                    if val and str(val) not in sol_src:
                        errors.append(f"Solution.lean missing bound {key}: {val}")

        if args.promotion is not None:
            promo = json.loads(args.promotion.read_text(encoding="utf-8"))
            m_cone = metrics.get("eval_cone_blake3")
            p_cone = promo.get("eval_cone_blake3")
            if m_cone and p_cone and str(m_cone) != str(p_cone):
                errors.append("eval_cone_blake3 mismatch between metrics and promotion.json")

        payload = {
            "status": "verified" if not errors else "failed",
            "measured_tv": is_measured_tv,
            "adapter_blake3": metrics.get("adapter_blake3"),
            "eval_cone_blake3": metrics.get("eval_cone_blake3"),
            "errors": errors,
        }
        print(json.dumps(payload, indent=2))
        return 0 if not errors else 1

    if args.command == "package-adapter":
        from durer.publish import build_adapter_package

        try:
            package = build_adapter_package(
                args.adapter_dir, args.evidence_dir, args.out, name=args.name, pubkey=args.pubkey
            )
        except (ReceiptVerificationError, OSError, ValueError) as exc:
            print(f"packaging failed: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(package, indent=2))
        return 0

    if args.command == "init-task":
        import yaml

        slug = args.name.strip().lower().replace(" ", "_")
        target_dir = args.out
        target_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = target_dir / f"{slug}.jsonl"
        starter_rows = [
            {
                "question": f"Example task {i + 1}: compute {12 + i} * 3 - {i}",
                "answer": f"#### {(12 + i) * 3 - i}",
            }
            for i in range(5)
        ]
        jsonl_path.write_text(
            "\n".join(json.dumps(r) for r in starter_rows) + "\n", encoding="utf-8"
        )
        cfg_path = target_dir / f"loop_{slug}.yaml"
        starter_cfg = {
            "run_id": f"{slug}_rft",
            "out_root": "runs/loop",
            "model": "Qwen/Qwen3-0.6B",
            "task": "arithmetic",
            "adapter_type": "lora",
            "rounds": 1,
            "seeds": [0, 1, 2],
            "dev_limit": 200,
            "test_limit": 500,
            "anchor_size": 32,
            "certificate": "lean",
            "train": {
                "objective": "rft",
                "steps": 16,
                "lr": 7e-6,
                "kl_beta": 2.0,
                "rank": 8,
            },
            "gate": {
                "z_threshold": 2.0,
                "kl_budget": 0.003362,
                "select_kl_margin": 0.85,
                "min_n": 30,
            },
        }
        cfg_path.write_text(yaml.safe_dump(starter_cfg, sort_keys=False), encoding="utf-8")
        print(
            json.dumps(
                {
                    "task_slug": slug,
                    "dataset_jsonl": str(jsonl_path),
                    "loop_config": str(cfg_path),
                    "next_steps": [
                        f"durer loop --config {cfg_path} --dry-run",
                        "python -m durer.train.power --p0 0.55 --n 500",
                    ],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "trialproof-export":
        from durer.trialproof import export_trialproof_record

        rec = export_trialproof_record(
            base_summary_path=args.base_summary,
            cand_summary_path=args.cand_summary,
            out_path=args.out,
            promotion_path=args.promotion,
            drift_path=args.drift,
            receipt_path=args.receipt,
            ref_summary_path=args.ref_summary,
            retention_path=args.retention,
            headroom_path=args.headroom,
            lr_bandwidth_path=args.lr_bandwidth,
            suite=args.suite,
            run_id=args.run_id,
            region=args.region,
            lab=args.lab,
            tier_class=args.tier_class,
            regime=args.regime,
            track=args.track,
            grader_version=args.grader_version,
            model_variant=args.model_variant,
            params_b=args.params_b,
            license_id=args.license,
        )
        print(json.dumps(rec, indent=2))
        return 0

    if args.command == "publish-adapter":
        from durer.train.hf_publish import publish_adapter_package

        result = publish_adapter_package(
            args.package_dir,
            repo_id=args.repo_id,
            pubkey_hex=args.pubkey,
            private=args.private,
            dry_run=args.dry_run,
        )
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "trialproof-sweep":
        from durer.train.sweep_runner import plan_trialproof_sweep

        plan = plan_trialproof_sweep(
            args.suite,
            out_dir=args.out,
            tier=args.tier,
            region=args.region,
            domain=args.domain,
        )
        print(
            json.dumps(
                {
                    "schema": plan["schema"],
                    "model_count": plan["model_count"],
                    "out_dir": str(args.out),
                    "dry_run": bool(args.dry_run),
                },
                indent=2,
            )
        )
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
