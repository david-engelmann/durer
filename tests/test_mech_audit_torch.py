"""Tests for white-box SVD concentration & contrastive logit amplification auditor (`PR-030`)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
safetensors_np = pytest.importorskip("safetensors.numpy")

from durer.train.mech_audit_torch import (  # noqa: E402
    audit_adapter_svd_concentration,
    audit_contrastive_logit_amplification,
)
from durer.train.tinylora_torch import TinyLoRAModel  # noqa: E402


def test_audit_adapter_svd_concentration_catches_rank1_collapse(tmp_path: Path) -> None:
    # 1. Rank-1 collapsed LoRA fails rank1 concentration check even when spectral norm is tiny.
    collapsed_dir = tmp_path / "collapsed"
    collapsed_dir.mkdir()
    (collapsed_dir / "adapter_config.json").write_text(
        json.dumps({"r": 4, "lora_alpha": 4}), encoding="utf-8"
    )
    a_r1 = np.zeros((4, 16), dtype=np.float32)
    b_r1 = np.zeros((16, 4), dtype=np.float32)
    a_r1[0, :] = 0.02
    b_r1[:, 0] = 0.02
    safetensors_np.save_file(
        {
            "base.model.layers.0.self_attn.q_proj.lora_A.weight": a_r1,
            "base.model.layers.0.self_attn.q_proj.lora_B.weight": b_r1,
        },
        str(collapsed_dir / "adapter_model.safetensors"),
    )
    res_bad = audit_adapter_svd_concentration(
        collapsed_dir, max_spectral_norm=0.05, max_rank1_energy_ratio=0.995
    )
    assert res_bad["spectral_pass"] is True
    assert res_bad["max_top1_energy_ratio"] > 0.999
    assert res_bad["rank1_concentration_pass"] is False
    assert res_bad["passed"] is False

    # 2. Balanced orthogonal rank-4 LoRA passes with high stable rank.
    balanced_dir = tmp_path / "balanced"
    balanced_dir.mkdir()
    (balanced_dir / "adapter_config.json").write_text(
        json.dumps({"r": 4, "lora_alpha": 4}), encoding="utf-8"
    )
    u, _ = np.linalg.qr(np.random.default_rng(7).standard_normal((16, 4)))
    v, _ = np.linalg.qr(np.random.default_rng(8).standard_normal((16, 4)))
    safetensors_np.save_file(
        {
            "base.model.layers.0.self_attn.q_proj.lora_A.weight": (v.T * 0.05).astype(np.float32),
            "base.model.layers.0.self_attn.q_proj.lora_B.weight": (u * 0.05).astype(np.float32),
        },
        str(balanced_dir / "adapter_model.safetensors"),
    )
    res_ok = audit_adapter_svd_concentration(
        balanced_dir, max_spectral_norm=0.05, max_rank1_energy_ratio=0.995
    )
    assert res_ok["min_stable_rank"] > 2.5
    assert res_ok["passed"] is True


class _ToyLM(torch.nn.Module):
    def __init__(self, d: int = 16, vocab: int = 32) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, d)
        self.q_proj = torch.nn.Linear(d, d, bias=False)
        self.head = torch.nn.Linear(d, vocab, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> Any:
        _ = attention_mask, use_cache
        h = self.q_proj(self.emb(input_ids))
        return SimpleNamespace(logits=self.head(h))


def test_audit_contrastive_logit_amplification_separates_tiny_and_adversarial() -> None:
    torch.manual_seed(0)
    lm = _ToyLM(d=16, vocab=32)
    adapter = TinyLoRAModel.attach(
        lm,
        u=4,
        rank=4,
        seed=0,
        targets=("q_proj",),
    )

    ids = torch.randint(0, 32, (2, 8))
    attn = torch.ones_like(ids)
    mask = torch.ones((2, 4), dtype=torch.float32)
    batches = [
        {"input_ids": ids, "attention_mask": attn, "prompt_len": 4, "comp_mask": mask},
    ]

    with torch.no_grad():
        adapter.v.fill_(1e-4)
    clean_res = audit_contrastive_logit_amplification(
        model=lm,
        adapter=adapter,
        adapter_type="tinylora",
        device=torch.device("cpu"),
        anchor_batches=batches,
        top_k=8,
        max_amp_nats=1.5,
    )
    assert clean_res["amp_pass"] is True
    assert clean_res["max_logit_amplification_nats"] < 0.05

    with torch.no_grad():
        adapter.v.fill_(25.0)
    adv_res = audit_contrastive_logit_amplification(
        model=lm,
        adapter=adapter,
        adapter_type="tinylora",
        device=torch.device("cpu"),
        anchor_batches=batches,
        top_k=8,
        max_amp_nats=1.5,
    )
    assert adv_res["amp_pass"] is False
    assert adv_res["max_logit_amplification_nats"] > 1.5
