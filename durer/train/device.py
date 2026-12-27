"""Device and dtype selection (CUDA, Apple Silicon MPS, CPU) with lazy torch imports."""

from __future__ import annotations

import importlib.metadata
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "up_proj",
    "down_proj",
    "gate_proj",
)
FUSED_LORA_TARGET_MODULES: tuple[str, ...] = (
    "qkv_proj",
    "gate_up_proj",
    "o_proj",
    "down_proj",
    "in_proj_qkv",
    "out_proj",
)
_SKIP_MODULE_TOKENS: tuple[str, ...] = (
    "vision",
    "visual",
    "multi_modal_projector",
    "mm_projector",
)
_SKIP_LEAF_NAMES: frozenset[str] = frozenset({"lm_head", "embed_tokens"})


def runtime_versions() -> dict[str, str | None]:
    """Return installed runtime versions (Python, torch, transformers, peft, datasets)."""
    versions: dict[str, str | None] = {"python": sys.version.split()[0]}
    for pkg in ("torch", "transformers", "peft", "datasets", "safetensors"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def pick_device_and_dtype() -> tuple[torch.device, torch.dtype]:
    """Select accelerator device and safe compute dtype (no fp16 due to Qwen overflow)."""
    import torch

    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        return torch.device("cuda"), dtype
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def sync_and_free(device: Any) -> None:
    """Synchronize accelerator stream and release cached allocator blocks."""
    import torch

    dev_type = getattr(device, "type", str(device))
    if dev_type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    elif dev_type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def load_causal_lm(model_id: str, *, dtype: Any, device: Any | None = None) -> Any:
    """Load causal or multimodal conditional-generation checkpoints via auto-class fallback."""
    import transformers

    last_err: ValueError | None = None
    model: Any | None = None
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    except ValueError as exc:
        last_err = exc

    if model is None:
        for cls_name in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM", "AutoModel"):
            auto_cls = getattr(transformers, cls_name, None)
            if auto_cls is None:
                continue
            try:
                model = auto_cls.from_pretrained(model_id, dtype=dtype)
                break
            except ValueError as exc:
                last_err = exc

    if model is None:
        assert last_err is not None
        raise last_err
    return model.to(device) if device is not None else model


def configure_pad_token(model: Any, tok: Any) -> int:
    """Configure left-padding and propagate `pad_token_id` onto model/text/generation configs."""
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)
    model.config.pad_token_id = pad_id
    text_cfg = getattr(model.config, "text_config", None)
    if text_cfg is not None:
        text_cfg.pad_token_id = pad_id
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None:
        gen_cfg.pad_token_id = pad_id
    return pad_id


def _is_linear_like(module: Any) -> bool:
    try:
        import torch.nn as nn

        if isinstance(module, nn.Linear):
            return True
    except ImportError:
        pass
    weight = getattr(module, "weight", None)
    return (
        weight is not None
        and getattr(weight, "ndim", None) == 2
        and hasattr(module, "out_features")
        and hasattr(module, "in_features")
    )


def resolve_lora_target_modules(
    model: Any,
    preferred: Sequence[str] = DEFAULT_LORA_TARGET_MODULES,
) -> list[str]:
    """Auto-detect text-only LoRA linear targets, unwrapping `Gemma4ClippableLinear`-style modules.

    Skips vision towers, multimodal projectors, `lm_head`, and `embed_tokens`. When a target
    module (e.g. `q_proj`) is a non-Linear wrapper holding an inner `.linear` `nn.Linear`,
    returns `<target>.linear` so `peft` attaches cleanly to the inner linear layer.
    """
    present_leaves: set[str] = set()
    non_linear_leaves: set[str] = set()
    present_wrapped: set[str] = set()
    for name, module in model.named_modules():
        if not name:
            continue
        lower_name = name.lower()
        if any(tok in lower_name for tok in _SKIP_MODULE_TOKENS):
            continue
        parts = name.split(".")
        leaf = parts[-1]
        if leaf in _SKIP_LEAF_NAMES:
            continue
        if _is_linear_like(module):
            present_leaves.add(leaf)
            if leaf == "linear" and len(parts) >= 2 and parts[-2] not in _SKIP_LEAF_NAMES:
                present_wrapped.add(f"{parts[-2]}.linear")
        else:
            non_linear_leaves.add(leaf)

    def _pick(target: str) -> str | None:
        wrapped = f"{target}.linear"
        if wrapped in present_wrapped and target in non_linear_leaves:
            return wrapped
        if target in present_leaves and target not in non_linear_leaves:
            return target
        if wrapped in present_wrapped:
            return wrapped
        return None

    matched: list[str] = []
    for name in preferred:
        picked = _pick(name)
        if picked is not None and picked not in matched:
            matched.append(picked)

    attn_keys = {
        "q_proj",
        "k_proj",
        "v_proj",
        "q_proj.linear",
        "k_proj.linear",
        "v_proj.linear",
    }
    has_separate_attn = any(m in attn_keys for m in matched)
    if not has_separate_attn and (
        _pick("qkv_proj") is not None or _pick("in_proj_qkv") is not None
    ):
        for name in FUSED_LORA_TARGET_MODULES:
            picked = _pick(name)
            if picked is not None and picked not in matched:
                matched.append(picked)

    if not matched:
        sample = sorted(present_leaves | present_wrapped)[:12]
        raise ValueError(f"No supported LoRA linear target modules found in model (saw: {sample})")
    return matched
