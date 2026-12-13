"""Certificate metrics extractor and optional `Solution.lean` generator (`--certificate`)."""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from durer.sync_plugins._blake3 import blake3_hex


def _to_rational_expr(val: float) -> str:
    frac = Fraction(f"{val:.8f}").limit_denominator(100_000_000)
    return f"({frac.numerator} : ℚ) / ({frac.denominator} : ℚ)"


def _inspect_adapter_weights(adapter_dir: Path) -> tuple[float, dict[str, str]]:
    file_hashes: dict[str, str] = {}
    for p in sorted(adapter_dir.rglob("*")):
        if p.is_file() and p.name not in {"attestation.json", "durer.receipt.sig"}:
            file_hashes[p.relative_to(adapter_dir).as_posix()] = blake3_hex(p.read_bytes())

    tinylora_path = adapter_dir / "tinylora.json"
    if tinylora_path.is_file():
        data = json.loads(tinylora_path.read_text(encoding="utf-8"))
        v_arr = np.asarray(data.get("v", []), dtype=np.float64)
        # Scalar vector L2 norm is an upper bound for normalized rank projections.
        return float(np.linalg.norm(v_arr)), file_hashes

    safetensors_path = adapter_dir / "adapter_model.safetensors"
    if safetensors_path.is_file():
        from safetensors.numpy import load_file

        tensors = load_file(str(safetensors_path))
        max_op = 0.0
        for arr in tensors.values():
            if arr.ndim == 2:
                max_op = max(max_op, float(np.linalg.norm(arr.astype(np.float64), ord=2)))
            elif arr.size > 0:
                max_op = max(max_op, float(np.linalg.norm(arr.astype(np.float64))))
        return max_op, file_hashes

    return 0.0, file_hashes


def measure_certificate_metrics(
    adapter_dir: str | Path,
    *,
    anchor_kl: float | None,
    max_logit_shift: float | None,
    kl_budget: float = 0.003362,
    eta_spectral_max: float = 0.05,
    null_space_residual: float = 0.0,
    eps_null_max: float = 1e-5,
) -> dict[str, Any]:
    """Measure quantitative adapter norms and drift bounds for certificate serialization."""
    ad_dir = Path(adapter_dir)
    if not ad_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {ad_dir}")

    spectral_bound, file_hashes = _inspect_adapter_weights(ad_dir)
    kl_val = float(anchor_kl) if anchor_kl is not None else float("nan")
    shift_val = float(max_logit_shift) if max_logit_shift is not None else 0.0
    kl_upper = 0.5 * (shift_val**2) if max_logit_shift is not None else None

    spectral_ok = bool(math.isfinite(spectral_bound) and spectral_bound <= eta_spectral_max)
    kl_ok = bool(math.isfinite(kl_val) and kl_val <= kl_budget)
    null_ok = bool(math.isfinite(null_space_residual) and null_space_residual <= eps_null_max)

    return {
        "schema": "durer-certificate-metrics-v1",
        "adapter_dir": str(ad_dir),
        "adapter_files_blake3": file_hashes,
        "measured_spectral_bound": round(spectral_bound, 8),
        "eta_spectral_max": eta_spectral_max,
        "measured_anchor_kl": None if anchor_kl is None else round(kl_val, 8),
        "kl_budget": kl_budget,
        "max_logit_shift": None if max_logit_shift is None else round(shift_val, 8),
        "kl_upper_from_logit_shift": None if kl_upper is None else round(kl_upper, 8),
        "null_space_residual": round(float(null_space_residual), 10),
        "eps_null_max": eps_null_max,
        "spectral_pass": spectral_ok,
        "kl_pass": kl_ok,
        "null_space_pass": null_ok,
        "envelope_pass": bool(spectral_ok and kl_ok and null_ok),
    }


def generate_solution_lean(
    metrics: dict[str, Any],
    *,
    out_path: str | Path | None = None,
) -> str:
    """Emit a static-gate-compliant rational Lean 4 certificate module from measured metrics."""
    kl_val = metrics.get("measured_anchor_kl")
    if kl_val is None or not math.isfinite(float(kl_val)):
        raise ValueError("Cannot generate Solution.lean without finite measured_anchor_kl")

    spec_q = _to_rational_expr(float(metrics["measured_spectral_bound"]))
    eta_q = _to_rational_expr(float(metrics["eta_spectral_max"]))
    kl_q = _to_rational_expr(float(kl_val))
    kl_budget_q = _to_rational_expr(float(metrics["kl_budget"]))
    null_q = _to_rational_expr(float(metrics["null_space_residual"]))
    eps_null_q = _to_rational_expr(float(metrics["eps_null_max"]))

    source = f"""import Mathlib.Tactic.NormNum

/-!
Auto-generated per-candidate numerical certificate (Decision D3 interim format).
All obligations are stated over signed rationals `ℚ` with exact `norm_num` closure.
-/

namespace DurerVerify.CandidateCert

def measuredSpectralBound : ℚ := {spec_q}
def etaSpectralMax : ℚ := {eta_q}
def measuredAnchorKl : ℚ := {kl_q}
def klBudget : ℚ := {kl_budget_q}
def measuredNullResidual : ℚ := {null_q}
def epsNullMax : ℚ := {eps_null_q}

theorem spectral_within_cap : measuredSpectralBound ≤ etaSpectralMax := by
  dsimp [measuredSpectralBound, etaSpectralMax]
  norm_num

theorem anchor_kl_within_budget : measuredAnchorKl ≤ klBudget := by
  dsimp [measuredAnchorKl, klBudget]
  norm_num

theorem null_residual_within_eps : measuredNullResidual ≤ epsNullMax := by
  dsimp [measuredNullResidual, epsNullMax]
  norm_num

end DurerVerify.CandidateCert
"""
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(source, encoding="utf-8")
    return source
