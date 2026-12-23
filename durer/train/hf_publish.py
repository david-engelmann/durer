"""Fail-closed HF Hub publisher for signed `durer` adapter packages (`PR-044`, `PR-075`)."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from durer import _native


def resolve_hf_token(env_file: Path | None = None) -> str | None:
    """Resolve an HF token from environment or `.env.local` without printing or logging secrets."""
    for var in ("HF_TOKEN", "HF_FULL_ACCESS_TOKEN"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    candidate = env_file if env_file is not None else Path(".env.local")
    if candidate.is_file():
        for raw in candidate.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() in {"HF_TOKEN", "HF_FULL_ACCESS_TOKEN"}:
                cleaned = val.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    return None


def _discover_pubkey(package_dir: Path, explicit: str | None) -> str | None:
    if explicit:
        return explicit.strip()
    keyring = package_dir.parent / "ring0_keys" / "keyring.pub.json"
    if keyring.is_file():
        data = json.loads(keyring.read_text(encoding="utf-8"))
        for key in ("pubkey_hex", "ring0_pubkey_hex", "active_pubkey_hex"):
            if isinstance(data.get(key), str) and len(data[key]) == 64:
                return str(data[key])
        keys = data.get("keys")
        if isinstance(keys, list) and keys:
            first = keys[0]
            if isinstance(first, str) and len(first) == 64:
                return first
            if isinstance(first, dict) and isinstance(first.get("pubkey_hex"), str):
                return str(first["pubkey_hex"])
    return None


def validate_package_for_publish(
    package_dir: Path,
    *,
    pubkey_hex: str | None = None,
) -> dict[str, Any]:
    """Fail-closed pre-flight verification before uploading an adapter package to HF Hub."""
    adapter_dir = package_dir / "adapter"
    required = [
        adapter_dir / "adapter_config.json",
        adapter_dir / "adapter_model.safetensors",
        adapter_dir / "attestation.json",
        adapter_dir / "durer.receipt.sig",
    ]
    missing = [str(p.relative_to(package_dir)) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Package {package_dir} is missing required file(s): {', '.join(missing)}"
        )

    att = json.loads((adapter_dir / "attestation.json").read_text(encoding="utf-8"))
    expected_digest = (att.get("adapter_files") or {}).get("adapter_model.safetensors")
    if not expected_digest:
        raise ValueError("attestation.json missing adapter_files['adapter_model.safetensors']")

    actual_digest = str(
        _native.blake3_hex((adapter_dir / "adapter_model.safetensors").read_bytes())
    )
    if actual_digest != expected_digest:
        raise ValueError(
            f"BLAKE3 mismatch on adapter_model.safetensors: "
            f"actual={actual_digest} != expected={expected_digest}"
        )

    pk = _discover_pubkey(package_dir, pubkey_hex)
    receipt_verified = False
    if pk is not None:
        receipt_json = (adapter_dir / "durer.receipt.sig").read_text(encoding="utf-8")
        receipt = json.loads(receipt_json)
        if receipt.get("ring0_pubkey_hex") and receipt["ring0_pubkey_hex"] != pk:
            raise ValueError("Receipt pubkey does not match expected Ring-0 pubkey")
        if hasattr(_native, "verify_adapter_receipt"):
            _native.verify_adapter_receipt(str(adapter_dir), pk)
            receipt_verified = True

    return {
        "package_dir": str(package_dir),
        "adapter_id": att.get("adapter_id", package_dir.name),
        "base_model_id": att.get("base_model_id", "unknown"),
        "adapter_blake3": actual_digest,
        "pubkey_hex": pk,
        "receipt_verified": receipt_verified,
    }


def render_hf_model_card(package_dir: Path, *, repo_id: str) -> str:
    """Render a valid Hugging Face PEFT model card (`README.md`) with verification commands."""
    adapter_dir = package_dir / "adapter"
    att = json.loads((adapter_dir / "attestation.json").read_text(encoding="utf-8"))
    base_model = str(att.get("base_model_id", "unknown"))
    adapter_id = str(att.get("adapter_id", package_dir.name))
    task_id = str(att.get("task_id", "unknown"))
    kl_val = att.get("measured_anchor_kl")
    kl_line = f"`{kl_val:.6f}` nats" if isinstance(kl_val, (int, float)) else "`n/a`"

    promo_path = package_dir / "evidence" / "promotion.json"
    metrics_md = ""
    if promo_path.is_file():
        promo = json.loads(promo_path.read_text(encoding="utf-8"))
        base_acc = promo.get("base_acc")
        cand_acc = promo.get("cand_acc")
        z_val = promo.get("z")
        if isinstance(base_acc, (int, float)) and isinstance(cand_acc, (int, float)):
            metrics_md = (
                "\n## Paired Gate Summary\n\n"
                f"- **Base accuracy:** `{base_acc * 100:.2f}%`\n"
                f"- **Candidate accuracy:** `{cand_acc * 100:.2f}%`\n"
                f"- **Paired delta:** `{(cand_acc - base_acc) * 100:+.2f} pts`\n"
            )
            if isinstance(z_val, (int, float)):
                metrics_md += f"- **Paired Wald z:** `{z_val:.3f}`\n"

    return (
        "---\n"
        f"base_model: {base_model}\n"
        "library_name: peft\n"
        "license: apache-2.0\n"
        "tags:\n"
        "  - durer\n"
        "  - lora\n"
        "  - rlvr\n"
        f"  - {task_id}\n"
        "---\n\n"
        f"# {adapter_id}\n\n"
        f"Proof-carrying PEFT LoRA adapter for `{base_model}` produced by "
        "[Durer](https://github.com/david-engelmann/durer).\n\n"
        f"- **Task:** `{task_id}`\n"
        f"- **Measured anchor KL:** {kl_line}\n"
        f"- **Certificate mode:** `{att.get('certificate_mode', 'unknown')}`\n"
        f"{metrics_md}\n"
        "## Offline Receipt Verification\n\n"
        "```bash\n"
        f"huggingface-cli download {repo_id} --local-dir ./{package_dir.name}\n"
        f"durer verify-receipt --adapter-dir ./{package_dir.name}\n"
        "```\n"
    )


def publish_adapter_package(
    package_dir: str | Path,
    *,
    repo_id: str,
    token: str | None = None,
    pubkey_hex: str | None = None,
    private: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate, stage PEFT layout + evidence, and upload a signed adapter package to HF Hub."""
    pkg = Path(package_dir)
    info = validate_package_for_publish(pkg, pubkey_hex=pubkey_hex)
    resolved_token = token if token is not None else resolve_hf_token()
    if not dry_run and not resolved_token:
        raise RuntimeError(
            "No Hugging Face token found (set HF_TOKEN or HF_FULL_ACCESS_TOKEN in env/.env.local)"
        )

    card = render_hf_model_card(pkg, repo_id=repo_id)
    with tempfile.TemporaryDirectory(prefix="durer-hf-stage-") as td:
        stage = Path(td)
        (stage / "README.md").write_text(card, encoding="utf-8")
        for fname in (
            "adapter_config.json",
            "adapter_model.safetensors",
            "attestation.json",
            "durer.receipt.sig",
        ):
            shutil.copy2(pkg / "adapter" / fname, stage / fname)
        for sub in ("evidence", "serving"):
            src = pkg / sub
            if src.is_dir():
                shutil.copytree(src, stage / sub)

        staged_files = sorted(str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file())
        if dry_run:
            return {
                **info,
                "repo_id": repo_id,
                "dry_run": True,
                "uploaded": False,
                "staged_files": staged_files,
            }

        from huggingface_hub import HfApi

        api = HfApi(token=resolved_token)
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        commit = api.upload_folder(
            folder_path=str(stage),
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload signed Durer adapter {info['adapter_id']}",
        )
        return {
            **info,
            "repo_id": repo_id,
            "dry_run": False,
            "uploaded": True,
            "staged_files": staged_files,
            "commit_url": str(getattr(commit, "commit_url", f"https://huggingface.co/{repo_id}")),
        }
