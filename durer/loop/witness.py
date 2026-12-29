"""Ring-1 automated adapter auditor and Ed25519 witness provider for `durer loop`."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from durer.prover_agent.lean_env import SubprocessLeanTacticEnv
from durer.prover_agent.static_gate import (
    audit_solution_source,
    verify_external_lean_attestation,
)
from durer.sync_plugins.adapter_attestation import sign_adapter_witness
from durer.train.mech_audit_torch import (
    audit_adapter_svd_concentration,
    verify_external_mech_attestation,
)


def load_ed25519_private_key(path: str | Path) -> Ed25519PrivateKey:
    """Load an Ed25519 private key from a 32-byte raw file or 64-char hex seed file."""
    key_path = Path(path)
    raw = key_path.read_bytes()
    if len(raw) == 32:
        return Ed25519PrivateKey.from_private_bytes(raw)
    text = raw.decode("utf-8").strip()
    seed = bytes.fromhex(text)
    if len(seed) != 32:
        raise ValueError(f"Expected 32-byte Ed25519 seed in {key_path}, got {len(seed)} bytes")
    return Ed25519PrivateKey.from_private_bytes(seed)


def inspect_adapter_mech_audit(
    adapter_dir: str | Path,
    promotion_path: str | Path,
    *,
    max_spectral_norm: float = 0.05,
) -> dict[str, Any]:
    """Verify promotion evidence and finite/spectral-norm bounds on trained weights."""
    ad_dir = Path(adapter_dir)
    promo_p = Path(promotion_path)
    if not ad_dir.is_dir():
        raise ValueError(f"Adapter directory missing: {ad_dir}")
    if not promo_p.is_file():
        raise ValueError(f"Promotion report missing: {promo_p}")

    promo = json.loads(promo_p.read_text(encoding="utf-8"))
    if not promo.get("promote"):
        raise ValueError("MechEval witness rejected unpromoted adapter (promote=False)")
    if not promo.get("z_pass") or not promo.get("kl_pass"):
        raise ValueError("MechEval witness rejected adapter missing z_pass or kl_pass")
    anchor_kl = promo.get("anchor_kl")
    if anchor_kl is None or not math.isfinite(float(anchor_kl)):
        raise ValueError(f"Invalid anchor_kl in promotion.json: {anchor_kl!r}")

    # Enforce spectral ceiling without blocking non-rank-collapsed adapters.
    stats = audit_adapter_svd_concentration(
        ad_dir,
        max_spectral_norm=max_spectral_norm,
        max_rank1_energy_ratio=1.0,
    )
    spectral_norm = float(stats["spectral_norm"])
    if spectral_norm > max_spectral_norm:
        raise ValueError(
            f"Adapter spectral norm {spectral_norm:.6f} exceeds Ring-1 ceiling {max_spectral_norm}"
        )
    return stats


class Ring1AdapterAuditor:
    """Ring-1 auditor producing `LeanParanoid` and `MechEval` Ed25519 witnesses."""

    def __init__(
        self,
        *,
        lean_signing_key: Ed25519PrivateKey,
        mech_signing_key: Ed25519PrivateKey,
        lean_witness_id: str = "lean_witness_1",
        mech_witness_id: str = "mech_witness_1",
        lean_verify: bool = False,
        lean_env: Any = None,
        max_spectral_norm: float = 0.05,
        trusted_external_lean_pubkeys: list[str] | tuple[str, ...] | None = None,
        trusted_external_mech_pubkeys: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.lean_signing_key = lean_signing_key
        self.mech_signing_key = mech_signing_key
        self.lean_witness_id = lean_witness_id
        self.mech_witness_id = mech_witness_id
        self.lean_verify = bool(lean_verify)
        self.lean_env = lean_env
        self.max_spectral_norm = float(max_spectral_norm)
        self.trusted_external_lean_pubkeys = list(trusted_external_lean_pubkeys or [])
        self.trusted_external_mech_pubkeys = list(trusted_external_mech_pubkeys or [])

    def sign_adapter_commit(self, ctx: dict[str, Any]) -> list[dict[str, str]]:
        """Validate certificate, optional Lean compile, and adapter weights before signing."""
        adapter_dir = ctx.get("adapter_dir")
        promotion_path = ctx.get("promotion_path")
        if not adapter_dir or not promotion_path:
            raise ValueError("Witness context missing adapter_dir or promotion_path")

        cert_metrics_path = ctx.get("certificate_metrics_path")
        if cert_metrics_path:
            metrics_p = Path(cert_metrics_path)
            if not metrics_p.is_file():
                raise ValueError(f"certificate_metrics.json missing: {metrics_p}")
            metrics = json.loads(metrics_p.read_text(encoding="utf-8"))
            if not metrics.get("envelope_pass"):
                raise ValueError("LeanParanoid witness rejected adapter: envelope_pass=False")

        sol_path_raw = ctx.get("solution_lean_path")
        if sol_path_raw:
            sol_p = Path(sol_path_raw)
            if not sol_p.is_file():
                raise ValueError(f"Solution.lean missing: {sol_p}")
            sol_src = sol_p.read_text(encoding="utf-8")
            static = audit_solution_source(sol_src)
            if not static.passed:
                raise ValueError(f"Solution.lean failed static gate: {static.violations}")
            if self.lean_verify:
                env = self.lean_env if self.lean_env is not None else SubprocessLeanTacticEnv()
                ok, err = env.check_proof("candidate_commit_safe", sol_src)
                if not ok:
                    raise ValueError(f"Solution.lean kernel verification failed: {err}")
        elif self.lean_verify:
            raise ValueError("lean_verify=True requires a generated Solution.lean certificate")

        ext_lean_path = ctx.get("external_lean_attestation_path")
        if ext_lean_path:
            lean_keys = list(
                ctx.get("trusted_external_lean_pubkeys") or self.trusted_external_lean_pubkeys
            )
            verified_lean = verify_external_lean_attestation(
                ext_lean_path,
                trusted_pubkeys=lean_keys,
            )
            if str(verified_lean.get("artifact_digest_hex")) != str(ctx["artifact_digest_hex"]):
                raise ValueError("External LeanParanoid attestation artifact_digest_hex mismatch")

        inspect_adapter_mech_audit(
            adapter_dir,
            promotion_path,
            max_spectral_norm=self.max_spectral_norm,
        )

        ext_att_path = ctx.get("external_mech_attestation_path")
        if ext_att_path:
            mech_keys = list(
                ctx.get("trusted_external_mech_pubkeys") or self.trusted_external_mech_pubkeys
            )
            verified_ext = verify_external_mech_attestation(
                ext_att_path,
                trusted_pubkeys=mech_keys,
            )
            if str(verified_ext.get("artifact_digest_hex")) != str(ctx["artifact_digest_hex"]):
                raise ValueError("External MechEval attestation artifact_digest_hex mismatch")

        base_ver = int(ctx.get("base_weight_version", 0))
        timescale = str(ctx["timescale"])
        target_model = str(ctx["target_model"])
        digest_hex = str(ctx["artifact_digest_hex"])

        return [
            sign_adapter_witness(
                witness_id=self.lean_witness_id,
                role="LeanParanoid",
                signing_key=self.lean_signing_key,
                timescale=timescale,
                target_model=target_model,
                base_weight_version=base_ver,
                artifact_digest_hex=digest_hex,
            ),
            sign_adapter_witness(
                witness_id=self.mech_witness_id,
                role="MechEval",
                signing_key=self.mech_signing_key,
                timescale=timescale,
                target_model=target_model,
                base_weight_version=base_ver,
                artifact_digest_hex=digest_hex,
            ),
        ]


def load_trusted_external_pubkeys(keyring_pub_path: str | Path) -> tuple[list[str], list[str]]:
    """Load optional `trusted_external_*_pubkeys` lists from `keyring.pub.json`."""
    data = json.loads(Path(keyring_pub_path).read_text(encoding="utf-8"))
    lean_keys = [str(k) for k in data.get("trusted_external_lean_pubkeys", []) if str(k).strip()]
    mech_keys = [str(k) for k in data.get("trusted_external_mech_pubkeys", []) if str(k).strip()]
    return lean_keys, mech_keys


def build_local_witness_provider(
    lean_witness_key_path: str | Path,
    mech_witness_key_path: str | Path,
    *,
    lean_verify: bool = False,
    lean_env: Any = None,
    formal_lean_dir: str | Path | None = None,
    max_spectral_norm: float = 0.05,
    lean_witness_id: str = "lean_witness_1",
    mech_witness_id: str = "mech_witness_1",
    trusted_external_lean_pubkeys: list[str] | tuple[str, ...] | None = None,
    trusted_external_mech_pubkeys: list[str] | tuple[str, ...] | None = None,
) -> Any:
    """Construct a `witness_provider` callable from Ring-1 witness key files."""
    if lean_env is None and lean_verify and formal_lean_dir is not None:
        lean_env = SubprocessLeanTacticEnv(project_dir=formal_lean_dir)
    auditor = Ring1AdapterAuditor(
        lean_signing_key=load_ed25519_private_key(lean_witness_key_path),
        mech_signing_key=load_ed25519_private_key(mech_witness_key_path),
        lean_witness_id=lean_witness_id,
        mech_witness_id=mech_witness_id,
        lean_verify=lean_verify,
        lean_env=lean_env,
        max_spectral_norm=max_spectral_norm,
        trusted_external_lean_pubkeys=trusted_external_lean_pubkeys,
        trusted_external_mech_pubkeys=trusted_external_mech_pubkeys,
    )
    return auditor.sign_adapter_commit
