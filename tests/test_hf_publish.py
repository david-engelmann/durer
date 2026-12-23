"""Tests for fail-closed Hugging Face Hub adapter publisher (`PR-044`, `PR-075`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from durer import _native
from durer.train.hf_publish import (
    publish_adapter_package,
    render_hf_model_card,
    resolve_hf_token,
    validate_package_for_publish,
)


def _make_fake_package(root: Path, *, include_weights: bool = True) -> Path:
    pkg = root / "durer-test-adapter-v1"
    ad = pkg / "adapter"
    ev = pkg / "evidence"
    ad.mkdir(parents=True)
    ev.mkdir(parents=True)
    weight_bytes = b"fake-safetensors-payload"
    digest = str(_native.blake3_hex(weight_bytes))
    if include_weights:
        (ad / "adapter_model.safetensors").write_bytes(weight_bytes)
    (ad / "adapter_config.json").write_text('{"r": 8}\n', encoding="utf-8")
    (ad / "attestation.json").write_text(
        json.dumps(
            {
                "adapter_id": "durer-test-adapter-v1",
                "base_model_id": "Qwen/Qwen3-1.7B",
                "task_id": "text2sql_final_exam",
                "measured_anchor_kl": 0.3003,
                "certificate_mode": "lean",
                "adapter_files": {"adapter_model.safetensors": digest},
            }
        ),
        encoding="utf-8",
    )
    (ad / "durer.receipt.sig").write_text('{"adapter_id": "durer-test-adapter-v1"}\n')
    (ev / "promotion.json").write_text(
        json.dumps({"base_acc": 0.59, "cand_acc": 0.65, "z": 6.72}),
        encoding="utf-8",
    )
    return pkg


def test_resolve_hf_token_reads_env_local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_FULL_ACCESS_TOKEN", raising=False)
    env_file = tmp_path / ".env.local"
    env_file.write_text('# comment\nHF_FULL_ACCESS_TOKEN="hf_dummy_test_123"\n', encoding="utf-8")
    assert resolve_hf_token(env_file) == "hf_dummy_test_123"


def test_validate_and_dry_run_publish_fail_closed(tmp_path: Path) -> None:
    missing = _make_fake_package(tmp_path / "m", include_weights=False)
    with pytest.raises(FileNotFoundError, match="adapter_model.safetensors"):
        validate_package_for_publish(missing)

    valid = _make_fake_package(tmp_path / "v", include_weights=True)
    card = render_hf_model_card(valid, repo_id="david-engelmann/durer-test-adapter-v1")
    assert "base_model: Qwen/Qwen3-1.7B" in card
    assert "library_name: peft" in card
    assert "durer verify-receipt" in card

    res = publish_adapter_package(
        valid,
        repo_id="david-engelmann/durer-test-adapter-v1",
        token="hf_unused",
        dry_run=True,
    )
    assert res["dry_run"] is True
    assert res["uploaded"] is False
    assert "README.md" in res["staged_files"]
    assert "adapter_model.safetensors" in res["staged_files"]
    assert "evidence/promotion.json" in res["staged_files"]

    # Tampering with weight bytes must fail closed.
    (valid / "adapter" / "adapter_model.safetensors").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="BLAKE3 mismatch"):
        validate_package_for_publish(valid)
