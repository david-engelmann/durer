"""Command-line interface for Dürer (`durer`)."""

from __future__ import annotations

import argparse
import json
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
        description="Dürer proof-carrying recursive self-improvement engine CLI",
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
            out_root_base=args.out_root,
        )
        print(json.dumps(summary, indent=2))
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
