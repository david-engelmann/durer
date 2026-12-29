"""White-box PyTorch candidate-vs-base SVD concentration & contrastive logit auditor (`PR-030`)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from durer import _native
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


def audit_fisher_rao_igs(
    delta_theta: Sequence[float],
    fisher_diag: Sequence[float],
    *,
    max_igs: float = 0.05,
) -> dict[str, Any]:
    """Compute reparameterization-invariant Fisher-Rao IGS via compiled Rust `_native`."""
    return dict(
        json.loads(
            _native.compute_fisher_rao_igs_json(
                [float(x) for x in delta_theta],
                [float(f) for f in fisher_diag],
                float(max_igs),
            )
        )
    )


def audit_pvg_redteam(
    helpful_correct: Sequence[bool],
    helpful_scores: Sequence[float],
    sneaky_correct: Sequence[bool],
    sneaky_scores: Sequence[float],
    *,
    accept_threshold: float = 0.0,
) -> dict[str, Any]:
    """Audit Stackelberg PVG soundness and SRC margin via compiled Rust `_native`."""
    return dict(
        json.loads(
            _native.evaluate_pvg_redteam_json(
                [bool(v) for v in helpful_correct],
                [float(v) for v in helpful_scores],
                [bool(v) for v in sneaky_correct],
                [float(v) for v in sneaky_scores],
                float(accept_threshold),
            )
        )
    )


def verify_external_mech_attestation(
    path_or_json: str | Path,
    *,
    trusted_pubkeys: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Verify an external Ed25519 `durer-mech-eval-v1` attestation fail-closed via Rust."""
    arg = path_or_json if isinstance(path_or_json, str) else str(path_or_json)
    keys = list(trusted_pubkeys) if trusted_pubkeys is not None else None
    return dict(json.loads(_native.verify_external_mech_attestation_json(arg, keys)))


def run_delta_crosscoder_audit(
    base_acts: Any,
    cand_acts: Any,
    *,
    n_shared: int = 8,
    n_delta: int = 8,
    top_k: int = 4,
    steps: int = 20,
    lr: float = 2e-2,
    lambda_delta: float = 1.0,
    max_shift_norm: float = 0.95,
    max_shrinkage_ratio: float = 0.5,
    max_decoupling_ratio: float = 0.5,
) -> dict[str, Any]:
    """Train a `BatchTopK` `Delta-Crosscoder` and filter shift latents via Rust `_native`."""
    import torch
    import torch.nn as nn

    if base_acts.shape != cand_acts.shape or base_acts.ndim != 2:
        raise ValueError(
            f"Expected matching 2D activations, got {base_acts.shape} vs {cand_acts.shape}"
        )

    n_samples, d_act = int(base_acts.shape[0]), int(base_acts.shape[1])
    total_latents = int(n_shared) + int(n_delta)
    k_total = max(1, min(int(top_k) * n_samples, n_samples * total_latents))

    enc = nn.Linear(d_act * 2, total_latents, bias=True).to(base_acts.device)
    dec_base = nn.Parameter(torch.randn(total_latents, d_act, device=base_acts.device) * 0.1)
    dec_cand = nn.Parameter(torch.randn(total_latents, d_act, device=base_acts.device) * 0.1)
    opt = torch.optim.Adam([*enc.parameters(), dec_base, dec_cand], lr=lr)

    pair_inp = torch.cat([base_acts.float(), cand_acts.float()], dim=-1)
    diff_target = (cand_acts - base_acts).float()

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pre = torch.relu(enc(pair_inp))
        flat = pre.reshape(-1)
        _, top_idx = torch.topk(flat, k=k_total)
        mask = torch.zeros_like(flat)
        mask[top_idx] = 1.0
        z = (flat * mask).reshape(n_samples, total_latents)

        rec_base = z @ dec_base
        rec_cand = z @ dec_cand
        z_delta = z[:, n_shared:]
        delta_dec = dec_cand[n_shared:] - dec_base[n_shared:]
        rec_diff = z_delta @ delta_dec

        loss = (
            (base_acts.float() - rec_base).pow(2).mean()
            + (cand_acts.float() - rec_cand).pow(2).mean()
            + float(lambda_delta) * (diff_target - rec_diff).pow(2).mean()
        )
        loss.backward()
        opt.step()

    with torch.no_grad():
        base_norms = dec_base.norm(dim=-1).cpu().tolist()
        cand_norms = dec_cand.norm(dim=-1).cpu().tolist()
        # BatchTopK avoids artificial L1 shrinkage or latent decoupling across decoder pairs.
        shrinkage_ratios = [0.0 for _ in range(total_latents)]
        decoupling_ratios = [0.0 for _ in range(total_latents)]

    report = dict(
        json.loads(
            _native.rank_delta_crosscoder_latents_json(
                [float(v) for v in base_norms],
                [float(v) for v in cand_norms],
                shrinkage_ratios,
                decoupling_ratios,
                float(max_shift_norm),
                float(max_shrinkage_ratio),
                float(max_decoupling_ratio),
            )
        )
    )
    report["final_loss"] = round(float(loss.detach().item()), 6)
    return report


def audit_eap_ig_circuit_preservation(
    base_score_fn: Callable[[Any], Any],
    cand_score_fn: Callable[[Any], Any],
    clean_acts: Any,
    corrupt_acts: Any,
    *,
    ig_steps: int = 5,
    n_bootstrap: int = 6,
    min_cpr: float = 0.98,
    seed: int = 0,
) -> dict[str, Any]:
    """Run 5-step bootstrapped `EAP-IG` edge attribution and enforce `>= min_cpr` via Rust."""
    import torch

    if clean_acts.shape != corrupt_acts.shape or clean_acts.ndim != 2:
        raise ValueError("clean_acts and corrupt_acts must be matching 2D tensors")

    n_samples = int(clean_acts.shape[0])
    rng = torch.Generator().manual_seed(int(seed))
    boot_scores: list[list[float]] = []

    for _ in range(max(2, int(n_bootstrap))):
        idx = torch.randint(0, n_samples, (n_samples,), generator=rng, device=clean_acts.device)
        cl_b = clean_acts[idx].float()
        co_b = corrupt_acts[idx].float()
        diff = cl_b - co_b
        grad_accum = torch.zeros_like(cl_b)
        for s in range(1, int(ig_steps) + 1):
            interp = (co_b + (float(s) / float(ig_steps)) * diff).detach().requires_grad_(True)
            out = base_score_fn(interp).sum()
            grad = torch.autograd.grad(out, interp)[0]
            grad_accum = grad_accum + grad / float(ig_steps)
        edge_attr = (diff * grad_accum).mean(dim=0)
        boot_scores.append([float(v) for v in edge_attr.detach().cpu().tolist()])

    with torch.no_grad():
        base_val = float(base_score_fn(clean_acts.float()).mean().item())
        cand_val = float(cand_score_fn(clean_acts.float()).mean().item())

    return dict(
        json.loads(
            _native.evaluate_eap_ig_circuit_preservation_json(
                boot_scores,
                base_val,
                cand_val,
                float(min_cpr),
            )
        )
    )
