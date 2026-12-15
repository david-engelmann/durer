"""PyTorch tests for BatchTopK Delta-Crosscoder and bootstrapped EAP-IG (`PR-038`)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from durer.train.mech_audit_torch import (  # noqa: E402
    audit_eap_ig_circuit_preservation,
    run_delta_crosscoder_audit,
)


def test_delta_crosscoder_and_bootstrapped_eap_ig() -> None:
    torch.manual_seed(7)
    base_acts = torch.randn(24, 12)
    cand_acts = base_acts.clone()
    cand_acts[:, :3] += 1.5  # Inject coherent narrow shift on first 3 dims.

    cc = run_delta_crosscoder_audit(base_acts, cand_acts, n_shared=4, n_delta=6, steps=20)
    assert cc["total_latents"] == 10
    assert cc["genuine_latent_count"] == 10
    assert cc["max_genuine_delta_norm"] > 0.0

    corrupt = torch.zeros_like(base_acts)

    def _base_fn(x: torch.Tensor) -> torch.Tensor:
        return x[:, 0] * 2.0 + x[:, 1] * 0.5

    def _cand_good(x: torch.Tensor) -> torch.Tensor:
        return x[:, 0] * 2.0 + x[:, 1] * 0.49

    def _cand_broken(x: torch.Tensor) -> torch.Tensor:
        return x[:, 0] * 0.2 + x[:, 1] * 0.1

    clean_pos = torch.ones_like(base_acts)
    eap_pass = audit_eap_ig_circuit_preservation(
        _base_fn, _cand_good, clean_pos, corrupt, ig_steps=5, n_bootstrap=4, min_cpr=0.98
    )
    assert eap_pass["passed"] is True
    assert eap_pass["cpr"] >= 0.98

    eap_fail = audit_eap_ig_circuit_preservation(
        _base_fn, _cand_broken, clean_pos, corrupt, ig_steps=5, n_bootstrap=4, min_cpr=0.98
    )
    assert eap_fail["passed"] is False
