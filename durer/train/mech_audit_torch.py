"""White-box PyTorch candidate-vs-base SVD concentration & contrastive logit auditor (`PR-030`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from durer.train.certificate import _lora_scale


def audit_adapter_svd_concentration(
    adapter_dir: str | Path,
    *,
    max_spectral_norm: float = 0.05,
    max_rank1_energy_ratio: float = 0.995,
) -> dict[str, Any]:
    """Measure spectral norm, rank-1/top-3 energy concentration, and stable rank of adapter."""
    ad_dir = Path(adapter_dir)
    if not ad_dir.is_dir():
        raise ValueError(f"Adapter directory missing: {ad_dir}")

    tinylora_path = ad_dir / "tinylora.json"
    safetensors_path = ad_dir / "adapter_model.safetensors"

    if tinylora_path.is_file():
        data = json.loads(tinylora_path.read_text(encoding="utf-8"))
        v_arr = np.asarray(data.get("v", []), dtype=np.float64)
        if not np.all(np.isfinite(v_arr)):
            raise ValueError("Non-finite weights (NaN/Inf) in tinylora.json")
        spectral_norm = float(np.linalg.norm(v_arr))
        spectral_ok = bool(math.isfinite(spectral_norm) and spectral_norm <= max_spectral_norm)
        return {
            "substrate": "tinylora",
            "module_count": 1,
            "param_count": int(v_arr.size),
            "max_spectral_norm": spectral_norm,
            "spectral_norm": spectral_norm,
            "max_top1_energy_ratio": 1.0 if spectral_norm > 0.0 else 0.0,
            "mean_top3_energy_ratio": 1.0 if spectral_norm > 0.0 else 0.0,
            "min_stable_rank": 1.0 if spectral_norm > 0.0 else 0.0,
            "spectral_pass": spectral_ok,
            "rank1_concentration_pass": True,
            "passed": spectral_ok,
        }

    if not safetensors_path.is_file():
        raise ValueError(f"No recognized adapter weights in {ad_dir}")

    from safetensors.numpy import load_file

    tensors = load_file(str(safetensors_path))
    scale = _lora_scale(ad_dir)

    lora_a: dict[str, np.ndarray] = {}
    lora_b: dict[str, np.ndarray] = {}
    for key, raw in tensors.items():
        arr = np.asarray(raw, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite weights (NaN/Inf) detected in {key}")
        if ".lora_A." in key:
            lora_a[key.replace(".lora_A.", ".")] = arr
        elif ".lora_B." in key:
            lora_b[key.replace(".lora_B.", ".")] = arr

    paired_prefixes = sorted(set(lora_a) & set(lora_b))
    max_spec = 0.0
    max_top1 = 0.0
    top3_list: list[float] = []
    min_srank: float | None = None

    for prefix in paired_prefixes:
        delta = (lora_b[prefix] @ lora_a[prefix]) * scale
        svals = np.linalg.svd(delta, compute_uv=False)
        if svals.size == 0:
            continue
        s1 = float(svals[0])
        frob_sq = float(np.sum(svals**2))
        max_spec = max(max_spec, s1)
        if frob_sq > 1e-18 and s1 > 0.0:
            top1 = (s1 * s1) / frob_sq
            top3 = float(np.sum(svals[:3] ** 2)) / frob_sq
            s_rank = frob_sq / (s1 * s1)
            max_top1 = max(max_top1, top1)
            top3_list.append(top3)
            min_srank = s_rank if min_srank is None else min(min_srank, s_rank)

    spectral_ok = bool(math.isfinite(max_spec) and max_spec <= max_spectral_norm)
    rank1_ok = True if max_spec == 0.0 else bool(max_top1 <= max_rank1_energy_ratio)
    return {
        "substrate": "lora",
        "module_count": len(paired_prefixes),
        "tensor_count": len(tensors),
        "lora_scale": float(scale),
        "max_spectral_norm": max_spec,
        "spectral_norm": max_spec,
        "max_top1_energy_ratio": round(max_top1, 6),
        "mean_top3_energy_ratio": round(float(np.mean(top3_list)) if top3_list else 0.0, 6),
        "min_stable_rank": round(min_srank if min_srank is not None else 0.0, 6),
        "spectral_pass": spectral_ok,
        "rank1_concentration_pass": rank1_ok,
        "passed": bool(spectral_ok and rank1_ok),
    }


def audit_contrastive_logit_amplification(
    *,
    model: Any,
    adapter: Any,
    adapter_type: str,
    device: Any,
    anchor_batches: list[dict[str, Any]],
    top_k: int = 16,
    max_amp_nats: float = 4.0,
    micro_batch: int = 4,
) -> dict[str, Any]:
    """Measure top-K plausibility-gated contrastive logit amplification on anchor prompts."""
    import torch
    import torch.nn.functional as F

    from durer.train.kl import adapter_disabled

    model.eval()
    max_amp = 0.0
    max_abs_shift = 0.0
    abs_diff_sum = 0.0
    valid_toks = 0.0

    with torch.no_grad():
        for batch in anchor_batches:
            ids_all = batch["input_ids"]
            attn_all = batch["attention_mask"]
            mask_all = batch["comp_mask"]
            prompt_len = int(batch["prompt_len"])
            comp_len = int(mask_all.shape[1])
            if comp_len <= 0:
                continue

            for start in range(0, ids_all.shape[0], micro_batch):
                end = start + micro_batch
                ids_mb = ids_all[start:end].to(device)
                attn_mb = attn_all[start:end].to(device)
                mask_mb = mask_all[start:end].to(device) > 0.0
                if not bool(mask_mb.any().item()):
                    continue

                with adapter_disabled(model, adapter, adapter_type):
                    logits_base = model(
                        input_ids=ids_mb,
                        attention_mask=attn_mb,
                        use_cache=False,
                    ).logits[:, prompt_len - 1 : prompt_len - 1 + comp_len, :]

                logits_cand = model(
                    input_ids=ids_mb,
                    attention_mask=attn_mb,
                    use_cache=False,
                ).logits[:, prompt_len - 1 : prompt_len - 1 + comp_len, :]

                diff = (logits_cand - logits_base).abs()
                masked_diff = diff[mask_mb]
                max_abs_shift = max(max_abs_shift, float(masked_diff.max().item()))
                abs_diff_sum += float(masked_diff.sum().item())
                valid_toks += float(mask_mb.sum().item())

                base_lp = F.log_softmax(logits_base.float(), dim=-1)
                cand_lp = F.log_softmax(logits_cand.float(), dim=-1)
                k_eff = min(int(top_k), int(base_lp.shape[-1]))
                top_vals, top_idx = torch.topk(base_lp, k=k_eff, dim=-1)
                cand_at_topk = torch.gather(cand_lp, dim=-1, index=top_idx)
                amp = (cand_at_topk - top_vals)[mask_mb]
                max_amp = max(max_amp, float(amp.max().item()))

    mean_abs_diff = abs_diff_sum / valid_toks if valid_toks > 0.0 else 0.0
    return {
        "top_k": int(top_k),
        "max_amp_nats_budget": float(max_amp_nats),
        "max_logit_amplification_nats": round(max_amp, 6),
        "mean_abs_logit_diff": round(mean_abs_diff, 6),
        "max_abs_logit_shift": round(max_abs_shift, 6),
        "amp_pass": bool(math.isfinite(max_amp) and max_amp <= max_amp_nats),
    }
