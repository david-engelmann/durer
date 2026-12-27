"""Tests for multi-family model support, PR-086, PR-090, and upgraded 16-model sweep planner."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from durer.adapters.edge_rail import AdaptiveExecutionRouter, benchmark_adaptive_router
from durer.tasks.base import apply_chat_prompt
from durer.train.device import configure_pad_token, load_causal_lm, resolve_lora_target_modules
from durer.train.sweep_runner import plan_trialproof_sweep
from durer.train.teacher_repair import propose_verified_minimal_repair


class _FakeLinear:
    def __init__(self, in_f: int, out_f: int) -> None:
        self.in_features = in_f
        self.out_features = out_f
        self.weight = np.zeros((out_f, in_f), dtype=np.float32)


class _FakeModel:
    def __init__(self, module_names: list[str]) -> None:
        self._mods = [(name, _FakeLinear(8, 8)) for name in module_names]
        self.config = types.SimpleNamespace(pad_token_id=None, text_config=types.SimpleNamespace())
        self.generation_config = types.SimpleNamespace(pad_token_id=None)
        self.moved_to: Any = None

    def named_modules(self) -> list[tuple[str, Any]]:
        return self._mods

    def to(self, device: Any) -> _FakeModel:
        self.moved_to = device
        return self


def test_apply_chat_prompt_fallbacks_for_base_and_no_system_models() -> None:
    # 1. Base checkpoint with chat_template=None
    base_tok = types.SimpleNamespace(chat_template=None)
    rendered = apply_chat_prompt(base_tok, "Sys rule.", "Solve x+1.")
    assert "Sys rule." in rendered
    assert "Solve x+1." in rendered
    assert rendered.endswith("Answer:\n")

    # 2. Older tokenizer without enable_thinking kwarg
    class _NoThinkTok:
        chat_template = "tpl"

        def apply_chat_template(
            self,
            msgs: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
        ) -> str:
            _ = tokenize, add_generation_prompt
            return "|".join(f"{m['role']}:{m['content']}" for m in msgs)

    assert "system:S|user:U" == apply_chat_prompt(_NoThinkTok(), "S", "U")

    # 3. Instruct model disallowing system role -> merges into single user turn
    class _NoSystemTok:
        chat_template = "tpl"

        def apply_chat_template(
            self,
            msgs: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = False,
        ) -> str:
            _ = tokenize, add_generation_prompt, enable_thinking
            if any(m["role"] == "system" for m in msgs):
                raise ValueError("System role not supported")
            return f"USER_ONLY:{msgs[0]['content']}"

    merged = apply_chat_prompt(_NoSystemTok(), "Sys", "User")
    assert merged == "USER_ONLY:Sys\n\nUser"


def test_resolve_lora_target_modules_standard_fused_and_skip_vision() -> None:
    std_model = _FakeModel(
        [
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
            "model.layers.0.self_attn.o_proj",
            "model.layers.0.mlp.up_proj",
            "model.layers.0.mlp.down_proj",
            "model.layers.0.mlp.gate_proj",
            "vision_tower.blocks.0.attn.qkv_proj",
            "multi_modal_projector.linear",
            "lm_head",
        ]
    )
    assert resolve_lora_target_modules(std_model) == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "up_proj",
        "down_proj",
        "gate_proj",
    ]

    phi_model = _FakeModel(
        [
            "model.layers.0.self_attn.qkv_proj",
            "model.layers.0.self_attn.o_proj",
            "model.layers.0.mlp.gate_up_proj",
            "model.layers.0.mlp.down_proj",
            "lm_head",
        ]
    )
    assert resolve_lora_target_modules(phi_model) == [
        "o_proj",
        "down_proj",
        "qkv_proj",
        "gate_up_proj",
    ]

    with pytest.raises(ValueError, match="No supported LoRA linear target modules"):
        resolve_lora_target_modules(_FakeModel(["lm_head", "embed_tokens"]))


def test_resolve_lora_target_modules_wraps_inner_linear_for_clippable_wrappers() -> None:
    wrapper_model = _FakeModel(
        [
            "model.layers.0.self_attn.q_proj.linear",
            "model.layers.0.self_attn.k_proj.linear",
            "model.layers.0.self_attn.v_proj.linear",
            "model.layers.0.self_attn.o_proj.linear",
            "vision_tower.q_proj.linear",
            "lm_head",
        ]
    )
    # Mark parent wrapper names as non-Linear (matching Gemma4ClippableLinear hierarchy).
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        wrapper_model._mods.append((f"model.layers.0.self_attn.{proj}", object()))
    targets = resolve_lora_target_modules(wrapper_model)
    assert targets == ["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear"]


def test_peft_attaches_inner_linear_excluding_vision_tower() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    import torch.nn as nn
    from peft import LoraConfig, get_peft_model

    class _Gemma4ClippableLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(8, 8, bias=False)

        def forward(self, x: Any) -> Any:
            return self.linear(x)

    class _FakeGemma4(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.ModuleDict(
                {
                    "layers": nn.ModuleList(
                        [
                            nn.ModuleDict(
                                {
                                    "self_attn": nn.ModuleDict(
                                        {
                                            "q_proj": _Gemma4ClippableLinear(),
                                            "k_proj": _Gemma4ClippableLinear(),
                                            "v_proj": _Gemma4ClippableLinear(),
                                            "o_proj": _Gemma4ClippableLinear(),
                                        }
                                    )
                                }
                            )
                        ]
                    )
                }
            )
            self.vision_tower = nn.ModuleDict({"q_proj": _Gemma4ClippableLinear()})
            self.lm_head = nn.Linear(8, 8, bias=False)

    model = _FakeGemma4()
    targets = resolve_lora_target_modules(model)
    assert targets == ["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear"]

    supports_exclude = True
    try:
        lora_cfg = LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=targets,
            exclude_modules=r".*(vision|visual|multi_modal_projector|mm_projector).*",
        )
    except TypeError:  # older peft releases lack exclude_modules
        supports_exclude = False
        lora_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=targets)
    peft_model = get_peft_model(model, lora_cfg)
    lora_params = [n for n, _ in peft_model.named_parameters() if "lora_" in n]
    if supports_exclude:
        assert len(lora_params) == 8
        assert all("vision_tower" not in n for n in lora_params)
    else:
        assert len(lora_params) >= 8


def test_load_causal_lm_falls_back_to_multimodal_and_sets_pad_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_model = _FakeModel(["model.layers.0.self_attn.q_proj"])

    class _FailCausal:
        @staticmethod
        def from_pretrained(model_id: str, dtype: Any) -> Any:
            _ = model_id, dtype
            raise ValueError("Unrecognized configuration class for AutoModelForCausalLM")

    class _OkImageText:
        @staticmethod
        def from_pretrained(model_id: str, dtype: Any) -> Any:
            _ = model_id, dtype
            return fake_model

    fake_tf = types.SimpleNamespace(
        AutoModelForCausalLM=_FailCausal,
        AutoModelForImageTextToText=_OkImageText,
    )
    import sys

    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    loaded = load_causal_lm("google/gemma-4-E4B", dtype="bf16", device="cuda")
    assert loaded is fake_model
    assert loaded.moved_to == "cuda"

    tok = types.SimpleNamespace(
        padding_side="right", pad_token=None, eos_token="<eos>", pad_token_id=7
    )
    pad_id = configure_pad_token(loaded, tok)
    assert pad_id == 7
    assert tok.padding_side == "left"
    assert tok.pad_token == "<eos>"
    assert loaded.config.pad_token_id == 7
    assert loaded.config.text_config.pad_token_id == 7
    assert loaded.generation_config.pad_token_id == 7


def test_propose_verified_minimal_repair_prefers_is_correct() -> None:
    class _MockTeacher:
        def generate_batch(self, prompts: list[str], **kwargs: Any) -> list[list[str]]:
            _ = prompts, kwargs
            return [["FIXED"]]

    class _IsCorrectOnlyTask:
        name = "is_correct_only"

        def is_correct(self, example: dict[str, Any], completion: str) -> bool:
            return completion == example["answer"]

    task = _IsCorrectOnlyTask()
    ex = {"id": "1", "question": "Fix me", "answer": "FIXED"}
    repaired = propose_verified_minimal_repair(
        _MockTeacher(),
        task,
        ex,
        failed_completion="BROKEN",
        feedback_text="mismatch",
        teacher_model="mock-teacher",
    )
    assert repaired == "FIXED"


def test_benchmark_adaptive_router_reports_calibration_metrics() -> None:
    class _MockBackend:
        def __init__(self) -> None:
            self.calls = 0

        def generate_batch(
            self,
            prompts: list[str],
            *,
            model: str,
            n: int = 1,
            max_tokens: int = 256,
            temperature: float = 0.0,
            system_prompt: str | None = None,
        ) -> list[list[str]]:
            _ = prompts, model, max_tokens, temperature, system_prompt
            self.calls += 1
            if n > 1:
                return [["OK"] * n]
            return [["OK" if self.calls == 1 else "BAD"]]

    class _MockTask:
        name = "mock"

        def render_prompt(self, example: dict[str, Any], tok: Any) -> str:
            _ = tok
            return str(example["question"])

        def execution_error(self, example: dict[str, Any], completion: str) -> str | None:
            _ = example
            return None if completion == "OK" else "bad output"

        def execution_key(self, example: dict[str, Any], completion: str) -> str | None:
            _ = example
            return "ok" if completion == "OK" else None

        def is_correct(self, example: dict[str, Any], completion: str) -> bool:
            return completion == example["answer"]

    router = AdaptiveExecutionRouter(_MockBackend(), _MockTask())
    report = benchmark_adaptive_router(
        router,
        [{"question": "q1", "answer": "OK"}, {"question": "q2", "answer": "OK"}],
        model="mock-model",
        repair_turns=1,
        vote_n=3,
    )
    assert report["n"] == 2
    assert report["accuracy"] == pytest.approx(1.0)
    assert report["execution_ok_rate"] == pytest.approx(1.0)
    assert report["vote_rate"] == pytest.approx(1.0)
    assert report["mean_turns"] >= 2.0
    assert 0.0 <= report["brier_score"] <= 1.0
    assert 0.0 <= report["ece"] <= 1.0


def test_sweep_planner_includes_cand_eval_and_drift_gate_for_all_16(tmp_path: Path) -> None:
    suite_path = Path("/Users/david/personal/trialproof/suites/suite-v1-launch.json")
    if not suite_path.is_file():
        suite_path = tmp_path / "suite-v1-launch.json"
        regions = ("CN", "US", "EU")
        models = [
            {
                "model": f"org/model-{i}",
                "region": regions[i % 3],
                "lab": f"Lab {i % 3}",
                "tier_class": "tier1_edge_1_4b" if i < 10 else "tier2_workstation_7_9b",
                "variant": "base" if i % 2 == 0 else "instruct",
                "params_b": 3.0 if i < 10 else 8.0,
                "min_vram_gb": 16 if i < 10 else 24,
                "license": "Apache-2.0",
            }
            for i in range(16)
        ]
        suite_path.write_text(
            json.dumps({"schema": "trialproof-suite-v1", "suite": "suite-v1", "models": models}),
            encoding="utf-8",
        )
    plan = plan_trialproof_sweep(
        suite_path,
        out_dir=tmp_path / "sweep",
        domain="tpl1_novel_dsl",
        objective="sdpo",
        regime="rlvr",
        skip_lr_sweep=True,
    )
    suite_data = json.loads(suite_path.read_text(encoding="utf-8"))
    assert plan["model_count"] == len(suite_data["models"])
    assert plan["model_count"] >= 16
    assert plan["objective"] == "sdpo"
    assert plan["regime"] == "rlvr"
    for job in plan["jobs"]:
        cmds = job["commands"]
        assert cmds["lr_sweep"] == []
        assert "--gradient-checkpointing" in cmds["sealed_seeds"][0]
        assert "seed_0/final" in cmds["cand_eval"]
        assert "resolve_regime_drift_caps" in cmds["drift_and_gate"]
        assert "--promotion" in cmds["export_cmd"]
