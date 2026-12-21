"""Certificate metrics extractor and optional `Solution.lean` generator backed by Rust."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from durer import _native


def _lora_scale(adapter_dir: Path) -> float:
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        return 1.0
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        r = float(cfg.get("r", 0) or 0)
        alpha = float(cfg.get("lora_alpha", 0) or 0)
        if r > 0 and alpha > 0:
            return alpha / r
    except (OSError, ValueError, TypeError):
        pass
    return 1.0


def paired_lora_spectral_norm(tensors: dict[str, np.ndarray], scale: float = 1.0) -> float:
    """Compute max spectral norm across paired `lora_A`/`lora_B` deltas `(scale * B @ A)`."""
    lora_a: dict[str, np.ndarray] = {}
    lora_b: dict[str, np.ndarray] = {}
    unpaired: list[np.ndarray] = []

    for key, arr in tensors.items():
        if ".lora_A." in key:
            lora_a[key.replace(".lora_A.", ".")] = np.asarray(arr, dtype=np.float64)
        elif ".lora_B." in key:
            lora_b[key.replace(".lora_B.", ".")] = np.asarray(arr, dtype=np.float64)
        else:
            unpaired.append(np.asarray(arr, dtype=np.float64))

    max_op = 0.0
    for prefix in sorted(set(lora_a) & set(lora_b)):
        delta = (lora_b[prefix] @ lora_a[prefix]) * scale
        max_op = max(max_op, float(np.linalg.norm(delta, ord=2)))

    for prefix in sorted(set(lora_a) ^ set(lora_b)):
        arr = lora_a.get(prefix, lora_b.get(prefix))
        if arr is not None:
            unpaired.append(arr)

    for arr in unpaired:
        if arr.ndim == 2:
            max_op = max(max_op, float(np.linalg.norm(arr, ord=2)))
        elif arr.size > 0:
            max_op = max(max_op, float(np.linalg.norm(arr)))
    return max_op


def _inspect_adapter_spectral_bound(adapter_dir: Path) -> float:
    tinylora_path = adapter_dir / "tinylora.json"
    if tinylora_path.is_file():
        data = json.loads(tinylora_path.read_text(encoding="utf-8"))
        v_arr = np.asarray(data.get("v", []), dtype=np.float64)
        return float(np.linalg.norm(v_arr))

    safetensors_path = adapter_dir / "adapter_model.safetensors"
    if safetensors_path.is_file():
        from safetensors.numpy import load_file

        tensors = load_file(str(safetensors_path))
        return paired_lora_spectral_norm(tensors, scale=_lora_scale(adapter_dir))

    return 0.0


def canonical_adapter_digest(file_hashes: dict[str, str]) -> str:
    """Compute a deterministic BLAKE3 hex digest over sorted adapter file hashes."""
    canonical = json.dumps(file_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return str(_native.blake3_hex(canonical))


def measure_certificate_metrics(
    adapter_dir: str | Path,
    *,
    anchor_kl: float | None,
    max_logit_shift: float | None,
    kl_budget: float = 0.003362,
    eta_spectral_max: float = 0.05,
    null_space_residual: float = 0.0,
    eps_null_max: float = 1e-5,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure quantitative adapter norms and drift bounds via compiled Rust."""
    ad_dir = Path(adapter_dir)
    file_hashes = dict(_native.hash_adapter_directory(str(ad_dir)))
    spectral_bound = _inspect_adapter_spectral_bound(ad_dir)
    payload_json = _native.evaluate_certificate_envelope_json(
        str(ad_dir),
        float(spectral_bound),
        json.dumps(file_hashes),
        float(anchor_kl) if anchor_kl is not None else None,
        float(max_logit_shift) if max_logit_shift is not None else None,
        float(kl_budget),
        float(eta_spectral_max),
        float(null_space_residual),
        float(eps_null_max),
    )
    metrics = dict(json.loads(payload_json))
    metrics["adapter_blake3"] = canonical_adapter_digest(file_hashes)
    if extra:
        for key, value in extra.items():
            if value is not None:
                metrics[key] = value
    return metrics


def generate_solution_lean(
    metrics: dict[str, Any],
    *,
    out_path: str | Path | None = None,
) -> str:
    """Emit a static-gate-compliant Lean 4 certificate checked against `DurerVerify.Gate`."""
    return str(
        _native.generate_solution_lean(
            json.dumps(metrics),
            str(out_path) if out_path is not None else None,
        )
    )
