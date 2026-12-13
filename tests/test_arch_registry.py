"""Verify canonical Apache-2.0 open-weight architecture descriptors."""

from __future__ import annotations

import pytest

from durer.arch_registry import ARCH_REGISTRY, get_model_spec, validate_apache2_license


# TST-011: Architecture registry & zero external IDE artifacts
def test_all_registered_checkpoints_are_apache2_and_exact() -> None:
    expected_ids = {
        "Qwen/Qwen3-0.6B",
        "Qwen/Qwen3-1.7B",
        "Qwen/Qwen3-8B",
        "Qwen/Qwen3.8-27B",
        "google/gemma-4-31B-it",
        "Goedel-LM/Goedel-Prover-V2-8B",
        "Goedel-LM/Goedel-Prover-V2-32B",
    }
    assert set(ARCH_REGISTRY.keys()) == expected_ids
    for model_id in expected_ids:
        assert validate_apache2_license(model_id) is True

    qwen8 = get_model_spec("Qwen/Qwen3-8B")
    assert qwen8.text_params == 8_190_735_360
    assert qwen8.num_layers == 36

    qwen27 = get_model_spec("Qwen/Qwen3.8-27B")
    assert qwen27.text_params == 26_895_998_464
    assert qwen27.mtp_params == 424_699_392
    assert qwen27.num_layers == 64
    assert sum(g.count for g in qwen27.layer_groups) == 64
    assert qwen27.layer_groups[0].attention_type == "Qwen3_5GatedDeltaNet"
    assert qwen27.layer_groups[0].symmetry_group == "O(d_k)"
    assert qwen27.layer_groups[1].has_double_width_gated_q is True
    assert qwen27.vision_tower_mounted is False

    gemma31 = get_model_spec("google/gemma-4-31B-it")
    assert gemma31.text_params == 30_697_345_340
    assert gemma31.num_layers == 60
    assert sum(g.count for g in gemma31.layer_groups) == 60
    assert gemma31.layer_groups[1].has_v_proj is False
    assert gemma31.layer_groups[1].symmetry_group == "S_512"
    assert gemma31.logit_softcap == 30.0
    assert gemma31.vision_tower_mounted is False

    qwen06 = get_model_spec("Qwen/Qwen3-0.6B")
    assert qwen06.text_params == 596_049_920
    assert qwen06.num_layers == 28

    prover32 = get_model_spec("Goedel-LM/Goedel-Prover-V2-32B")
    assert prover32.text_params == 32_762_123_264


def test_unregistered_model_fails_closed() -> None:
    with pytest.raises(KeyError):
        get_model_spec("proprietary/closed-model")
