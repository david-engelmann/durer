"""Unit tests for the `durer` Python CLI entrypoint."""

from __future__ import annotations

import json
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from durer import __version__
from durer.cli import main
from durer.sync_plugins import blake3_hex
from durer.sync_plugins.vllm_lora_receipt_resolver import canonical_receipt_message


def test_cli_version_and_arch(capsys) -> None:
    assert main(["version"]) == 0
    assert capsys.readouterr().out.strip() == f"durer {__version__}"

    assert main(["arch", "list"]) == 0
    out_list = capsys.readouterr().out
    assert "Qwen/Qwen3-8B" in out_list
    assert "Qwen/Qwen3.8-27B" in out_list

    assert main(["arch", "show", "Qwen/Qwen3-8B"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["text_params"] == 8_190_735_360

    assert main(["arch", "show", "nonexistent/model"]) == 2
    capsys.readouterr()


def test_cli_hash_and_verify_receipt(tmp_path: Path, capsys) -> None:
    sample = tmp_path / "weights.bin"
    sample.write_bytes(b"abc")
    assert main(["hash", str(sample)]) == 0
    assert (
        capsys.readouterr().out.strip()
        == "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
    )

    ring0_sk = Ed25519PrivateKey.generate()
    pk_hex = ring0_sk.public_key().public_bytes_raw().hex()
    cas_dir = tmp_path / "cas"
    adapter_bytes = b"cli-adapter"
    digest = blake3_hex(adapter_bytes)
    entry = cas_dir / digest
    entry.mkdir(parents=True)
    (entry / "cli_lora.safetensors").write_bytes(adapter_bytes)
    root = "b" * 64
    sig = ring0_sk.sign(canonical_receipt_message(1, digest, root, 0)).hex()
    (entry / "cli_lora.receipt.sig").write_text(
        json.dumps(
            {
                "adapter_id": "cli_lora",
                "artifact_digest_hex": digest,
                "committed_version": 1,
                "merkle_root_hex": root,
                "leaf_index": 0,
                "ring0_signature_hex": sig,
                "ring0_pubkey_hex": pk_hex,
            }
        ),
        encoding="utf-8",
    )

    assert (
        main(
            [
                "verify-receipt",
                "--pubkey",
                pk_hex,
                "--cas-dir",
                str(cas_dir),
                "--lora-name",
                "cli_lora",
            ]
        )
        == 0
    )
    verified = json.loads(capsys.readouterr().out)
    assert verified["status"] == "verified"

    (entry / "cli_lora.safetensors").write_bytes(b"tampered")
    assert (
        main(
            [
                "verify-receipt",
                "--pubkey",
                pk_hex,
                "--cas-dir",
                str(cas_dir),
                "--lora-name",
                "cli_lora",
            ]
        )
        == 1
    )
    capsys.readouterr()
