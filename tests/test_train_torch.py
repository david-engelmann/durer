"""CPU unit tests for `durer.train.tinylora_torch` (skipped automatically if torch missing)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

# PyTorch TinyLoRA tests compare directly against NumPy SVD formula below.
from durer.tasks import SyntheticArithmeticTask  # noqa: E402
from durer.train import gate  # noqa: E402
from durer.train.device import pick_device_and_dtype, sync_and_free  # noqa: E402
from durer.train.kl import measure_anchor_kl, prepare_anchor_cache  # noqa: E402
from durer.train.tinylora_torch import TinyLoRAModel  # noqa: E402


class _TinyBlock(nn.Module):
    def __init__(self, in_features: int = 32, out_features: int = 48) -> None:
        super().__init__()
        self.proj_stack = nn.Module()
        self.proj_stack.q_proj = nn.Linear(in_features, out_features, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_stack.q_proj(x)


def test_tinylora_torch_matches_numpy_and_roundtrips(tmp_path: Path) -> None:
    torch.manual_seed(42)
    u = 13
    rank = 8
    seed = 7
    block = _TinyBlock(in_features=32, out_features=48)
    w_orig = block.proj_stack.q_proj.weight.detach().clone()
    b_orig = block.proj_stack.q_proj.bias.detach().clone()

    x = torch.randn(4, 5, 32, dtype=torch.float32)
    with torch.no_grad():
        base_out = block(x)

    cache_dir = tmp_path / "svd_cache"
    adapter = TinyLoRAModel.attach(
        block,
        u=u,
        rank=rank,
        seed=seed,
        targets=("q_proj",),
        svd_cache_dir=cache_dir,
        model_id="unit/tiny-block",
    )

    trainable = sum(p.numel() for p in block.parameters() if p.requires_grad)
    assert trainable == u

    # Zero-initialized v leaves forward output identical to the base layer.
    with torch.no_grad():
        zero_out = block(x)
    assert torch.allclose(zero_out, base_out, atol=1e-6)

    mod = adapter.modules["proj_stack.q_proj"]
    expected_proj0 = (
        np.random.default_rng(seed + 0).standard_normal((u, rank, rank)) / np.sqrt(rank)
    ).astype(np.float32)
    assert np.allclose(mod.proj.detach().cpu().numpy(), expected_proj0, atol=1e-6)

    # Set random v and verify delta_weight matches the NumPy reference formula.
    rng = np.random.default_rng(123)
    v_np = rng.normal(scale=0.1, size=(u,)).astype(np.float32)
    with torch.no_grad():
        adapter.v.copy_(torch.from_numpy(v_np))

    us_np = mod.us.detach().cpu().numpy()
    vt_np = mod.vt.detach().cpu().numpy()
    proj_np = mod.proj.detach().cpu().numpy()
    expected_delta = us_np @ np.einsum("u,uij->ij", v_np, proj_np) @ vt_np
    actual_delta = mod.delta_weight().detach().cpu().numpy()
    assert np.allclose(actual_delta, expected_delta, atol=1e-4)

    # Forward output with v != 0 equals x @ (W + delta).T + b.
    w_eff = w_orig + torch.from_numpy(actual_delta)
    expected_y = x @ w_eff.t() + b_orig
    with torch.no_grad():
        actual_y = block(x)
    assert torch.allclose(actual_y, expected_y, atol=1e-4)

    # Save & load round-trip reproduces identical outputs and v vector.
    save_dir = tmp_path / "saved_adapter"
    adapter.save(save_dir)

    block2 = _TinyBlock(in_features=32, out_features=48)
    with torch.no_grad():
        block2.proj_stack.q_proj.weight.copy_(w_orig)
        block2.proj_stack.q_proj.bias.copy_(b_orig)
    reloaded = TinyLoRAModel.load(block2, save_dir, svd_cache_dir=cache_dir)
    assert torch.allclose(reloaded.v.detach().cpu(), adapter.v.detach().cpu(), atol=1e-7)
    with torch.no_grad():
        assert torch.allclose(block2(x), actual_y, atol=1e-6)


def test_pick_device_and_sync_and_free() -> None:
    dev, dtype = pick_device_and_dtype()
    assert isinstance(dev, torch.device)
    assert isinstance(dtype, torch.dtype)
    assert dev.type in {"cuda", "mps", "cpu"}
    sync_and_free(torch.device("cpu"))


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.layer = nn.Module()
        self.layer.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.head = nn.Linear(hidden, vocab, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> Any:
        _ = attention_mask, use_cache
        h = self.layer.q_proj(self.emb(input_ids))
        return SimpleNamespace(logits=self.head(h))

    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 4,
        do_sample: bool = False,
        use_cache: bool = True,
    ) -> torch.Tensor:
        _ = attention_mask, do_sample, use_cache
        bsz = input_ids.shape[0]
        cont = torch.tensor([[3, 4, 2]] * bsz, dtype=torch.long, device=input_ids.device)
        return torch.cat([input_ids, cont[:, :max_new_tokens]], dim=1)


class _MiniTok:
    eos_token_id = 2
    pad_token_id = 0

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        _ = tokenize, add_generation_prompt, enable_thinking
        return "|".join(m["content"] for m in messages)

    def __call__(
        self,
        prompts: list[str],
        *,
        padding: bool = True,
        return_tensors: str = "pt",
    ) -> Any:
        _ = padding, return_tensors
        seq = torch.tensor([[5 + (i % 7), 8, 9, 10] for i in range(len(prompts))], dtype=torch.long)
        mask = torch.ones_like(seq)

        class _Enc(dict):
            def to(self, device: Any) -> Any:
                return _Enc({k: v.to(device) for k, v in self.items()})

        return _Enc({"input_ids": seq, "attention_mask": mask})


def test_gate_measures_anchor_kl_and_rejects_perturbed_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    torch.manual_seed(0)
    lm = _TinyCausalLM()
    tok = _MiniTok()
    task = SyntheticArithmeticTask(train_size=20, dev_size=10, anchor_size=4, test_size=10)
    anchor_examples = task.splits(seed=0)["anchor"]
    adapter = TinyLoRAModel.attach(
        lm,
        u=13,
        rank=4,
        seed=0,
        targets=("q_proj",),
        svd_cache_dir=tmp_path / "svd",
        model_id="unit/tiny-causal-lm",
    )
    batches = prepare_anchor_cache(
        model=lm,
        tok=tok,
        task=task,
        adapter=adapter,
        adapter_type="tinylora",
        device=torch.device("cpu"),
        anchor_examples=anchor_examples,
        max_new_tokens=3,
    )
    zero_stats = measure_anchor_kl(
        model=lm,
        adapter=adapter,
        adapter_type="tinylora",
        device=torch.device("cpu"),
        anchor_batches=batches,
    )
    assert zero_stats["anchor_kl"] == pytest.approx(0.0, abs=1e-7)
    assert zero_stats["max_logit_shift"] == pytest.approx(0.0, abs=1e-6)

    with torch.no_grad():
        adapter.v.fill_(1.5)
    perturbed = measure_anchor_kl(
        model=lm,
        adapter=adapter,
        adapter_type="tinylora",
        device=torch.device("cpu"),
        anchor_batches=batches,
    )
    assert perturbed["anchor_kl"] > gate.DEFAULT_KL_BUDGET
    assert perturbed["max_logit_shift"] > 0.0

    adapter_dir = tmp_path / "perturbed_adapter"
    adapter.save(adapter_dir)

    base_jsonl = tmp_path / "base.jsonl"
    cand_jsonl = tmp_path / "cand.jsonl"
    n = 40
    base_jsonl.write_text(
        "\n".join(json.dumps({"idx": i, "correct": i < 10}) for i in range(n)) + "\n",
        encoding="utf-8",
    )
    cand_jsonl.write_text(
        "\n".join(json.dumps({"idx": i, "correct": i < 25}) for i in range(n)) + "\n",
        encoding="utf-8",
    )

    def _fake_measure(**kwargs: Any) -> dict[str, Any]:
        assert kwargs["adapter_path"] == str(adapter_dir)
        return perturbed

    monkeypatch.setattr(gate, "measure_adapter_anchor_kl", _fake_measure)
    rc = gate.main(
        [
            "--base",
            str(base_jsonl),
            "--cand",
            str(cand_jsonl),
            "--adapter",
            str(adapter_dir),
            "--task",
            "arithmetic",
        ]
    )
    assert rc == 0
    decision = json.loads((tmp_path / "promotion.json").read_text(encoding="utf-8"))
    assert decision["anchor_kl_source"] == "measured"
    assert decision["z_pass"] is True
    assert decision["kl_pass"] is False
    assert decision["promote"] is False
    assert decision["max_logit_shift"] == pytest.approx(perturbed["max_logit_shift"])


def test_measure_certificate_metrics_reads_safetensors_lora(tmp_path: Path) -> None:
    import json

    from safetensors.numpy import save_file

    from durer.train.certificate import measure_certificate_metrics

    ad_dir = tmp_path / "lora_adapter"
    ad_dir.mkdir()
    (ad_dir / "adapter_config.json").write_text(
        json.dumps({"r": 4, "lora_alpha": 8}), encoding="utf-8"
    )
    b = np.zeros((8, 4), dtype=np.float32)
    b[0, 0] = 0.01
    save_file(
        {
            "base_model.model.layers.0.q_proj.lora_A.weight": np.eye(4, 8, dtype=np.float32),
            "base_model.model.layers.0.q_proj.lora_B.weight": b,
        },
        str(ad_dir / "adapter_model.safetensors"),
    )
    metrics = measure_certificate_metrics(ad_dir, anchor_kl=0.001, max_logit_shift=0.02)
    assert metrics["measured_spectral_bound"] == pytest.approx(0.02, abs=1e-6)
    assert metrics["envelope_pass"] is True


def test_run_grpo_dapo_batched_resampling_and_grad_clip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from durer.tasks import TASK_REGISTRY, SyntheticArithmeticTask
    from durer.train.grpo import run_grpo

    class _AlternatingDapoTask(SyntheticArithmeticTask):
        name = "test_dapo_unit"

        def reward(
            self, example: dict[str, Any], completion: str, *, truncated: bool = False
        ) -> float:
            _ = example, truncated
            return 1.0 if "GOOD" in completion else 0.0

    class _DapoTok(_MiniTok):
        pad_token = "<pad>"

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            _ = skip_special_tokens
            return "GOOD" if 4 in ids else "BAD"

    class _DapoLM(_TinyCausalLM):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(pad_token_id=0)
            self.generation_config = SimpleNamespace(pad_token_id=0)
            self._toggle = 0

        def generate(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            max_new_tokens: int = 4,
            do_sample: bool = False,
            temperature: float = 1.0,
            use_cache: bool = True,
            **kwargs: Any,
        ) -> torch.Tensor:
            _ = attention_mask, do_sample, temperature, use_cache, kwargs
            bsz = input_ids.shape[0]
            rows = []
            for idx in range(bsz):
                tok_id = 4 if (idx + self._toggle) % 2 == 0 else 3
                rows.append([tok_id, 2])
            self._toggle += 1
            cont = torch.tensor(rows, dtype=torch.long, device=input_ids.device)
            return torch.cat([input_ids, cont[:, :max_new_tokens]], dim=1)

    dapo_task = _AlternatingDapoTask(train_size=12, dev_size=4, anchor_size=4, test_size=4)
    monkeypatch.setitem(TASK_REGISTRY, "test_dapo_unit", dapo_task)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: _DapoTok())
    monkeypatch.setattr(
        "transformers.AutoModelForCausalLM.from_pretrained", lambda *a, **kw: _DapoLM()
    )
    monkeypatch.setattr(
        "durer.train.grpo.pick_device_and_dtype", lambda: (torch.device("cpu"), torch.float32)
    )

    out_dir = tmp_path / "grpo_dapo"
    summary = run_grpo(
        model_id="unit/dapo-tiny",
        task_name="test_dapo_unit",
        adapter_type="tinylora",
        u=4,
        rank=2,
        lr=1e-2,
        steps=1,
        prompts_per_step=1,
        group_size=2,
        max_new_tokens=2,
        temperature=1.05,
        micro_batch=2,
        rollout_batch_size=4,
        min_kept_groups=2,
        max_resample_rounds=3,
        grad_clip=0.5,
        kl_every=1,
        kl_beta=0.1,
        save_every=1,
        seed=0,
        out_dir=out_dir,
    )
    assert summary["steps_completed"] == 1
    rows = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 1
    assert rows[0]["n_groups_used"] == 2
    assert rows[0]["resample_rounds"] == 2
    assert rows[0]["zero_signal_frac"] == 0.0


def test_run_grpo_kl_anchored_sft_objective_updates_and_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from durer.tasks import TASK_REGISTRY, SyntheticArithmeticTask
    from durer.train.grpo import run_grpo

    class _SftTok(_MiniTok):
        pad_token = "<pad>"
        eos_token = "<eos>"

    class _SftLM(_TinyCausalLM):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(pad_token_id=0)
            self.generation_config = SimpleNamespace(pad_token_id=0)

        def generate(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            max_new_tokens: int = 4,
            do_sample: bool = False,
            use_cache: bool = True,
            **kwargs: Any,
        ) -> torch.Tensor:
            _ = attention_mask, do_sample, use_cache, kwargs
            bsz = input_ids.shape[0]
            cont = torch.tensor([[3, 4, 2]] * bsz, dtype=torch.long, device=input_ids.device)
            return torch.cat([input_ids, cont[:, :max_new_tokens]], dim=1)

    sft_task = SyntheticArithmeticTask(train_size=12, dev_size=4, anchor_size=4, test_size=4)
    monkeypatch.setitem(TASK_REGISTRY, "test_sft_unit", sft_task)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: _SftTok())
    monkeypatch.setattr(
        "transformers.AutoModelForCausalLM.from_pretrained", lambda *a, **kw: _SftLM()
    )
    monkeypatch.setattr(
        "durer.train.grpo.pick_device_and_dtype", lambda: (torch.device("cpu"), torch.float32)
    )

    out_dir = tmp_path / "grpo_sft"
    summary = run_grpo(
        model_id="unit/sft-tiny",
        task_name="test_sft_unit",
        adapter_type="tinylora",
        objective="sft",
        u=4,
        rank=2,
        lr=1e-2,
        steps=2,
        prompts_per_step=2,
        group_size=1,
        max_new_tokens=4,
        micro_batch=2,
        grad_clip=1.0,
        kl_every=1,
        kl_beta=0.2,
        save_every=1,
        seed=0,
        out_dir=out_dir,
    )
    assert summary["objective"] == "sft"
    assert summary["steps_completed"] == 2
    assert (out_dir / "step_0002" / "tinylora.json").is_file()
    rows = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 2
    assert all(r["objective"] == "sft" for r in rows)
    assert all(r["loss"] > 0.0 for r in rows)
    assert all(r["anchor_kl"] is not None for r in rows)


def test_run_grpo_rft_trains_only_on_verified_self_rollouts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from durer.tasks import TASK_REGISTRY, SyntheticArithmeticTask
    from durer.train.grpo import run_grpo

    class _RftTask(SyntheticArithmeticTask):
        name = "test_rft_unit"

        def reward(
            self, example: dict[str, Any], completion: str, *, truncated: bool = False
        ) -> float:
            _ = example, truncated
            return 1.0 if "GOOD" in completion else 0.0

    class _RftTok(_MiniTok):
        pad_token = "<pad>"

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            _ = skip_special_tokens
            return "GOOD" if 4 in ids else "BAD"

    class _RftLM(_TinyCausalLM):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(pad_token_id=0)
            self.generation_config = SimpleNamespace(pad_token_id=0)

        def generate(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            max_new_tokens: int = 4,
            do_sample: bool = False,
            temperature: float = 1.0,
            use_cache: bool = True,
            **kwargs: Any,
        ) -> torch.Tensor:
            _ = attention_mask, do_sample, temperature, use_cache, kwargs
            bsz = input_ids.shape[0]
            rows = [[4, 2] if idx % 2 == 0 else [3, 2] for idx in range(bsz)]
            cont = torch.tensor(rows, dtype=torch.long, device=input_ids.device)
            return torch.cat([input_ids, cont[:, :max_new_tokens]], dim=1)

    monkeypatch.setitem(
        TASK_REGISTRY,
        "test_rft_unit",
        _RftTask(train_size=12, dev_size=4, anchor_size=4, test_size=4),
    )
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: _RftTok())
    monkeypatch.setattr(
        "transformers.AutoModelForCausalLM.from_pretrained", lambda *a, **kw: _RftLM()
    )
    monkeypatch.setattr(
        "durer.train.grpo.pick_device_and_dtype", lambda: (torch.device("cpu"), torch.float32)
    )

    out_dir = tmp_path / "grpo_rft"
    summary = run_grpo(
        model_id="unit/rft-tiny",
        task_name="test_rft_unit",
        adapter_type="tinylora",
        objective="rft",
        u=4,
        rank=2,
        lr=1e-2,
        steps=1,
        prompts_per_step=1,
        group_size=2,
        max_new_tokens=2,
        rollout_batch_size=4,
        min_kept_groups=2,
        max_resample_rounds=3,
        kl_every=1,
        kl_beta=0.1,
        save_every=1,
        seed=0,
        out_dir=out_dir,
    )
    assert summary["objective"] == "rft"
    assert summary["steps_completed"] == 1
    rows = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 1
    assert rows[0]["n_groups_used"] == 2
    assert rows[0]["resample_rounds"] == 2
    assert rows[0]["loss"] > 0.0
    assert rows[0]["anchor_kl"] is not None


def test_from_pretrained_honors_dtype_keyword(tmp_path: Path) -> None:
    """Durer's loaders call `from_pretrained(model_id, dtype=...)`.

    `transformers` before 4.56 rejects the `dtype` keyword, so this pins the declared lower bound
    (`transformers>=4.56` in `pyproject.toml`), which the minimum-versions CI job installs.
    """
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    transformers.AutoModelForCausalLM.from_config(config).save_pretrained(tmp_path)
    model = transformers.AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.bfloat16)
    assert next(model.parameters()).dtype == torch.bfloat16
