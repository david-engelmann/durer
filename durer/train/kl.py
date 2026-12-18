"""Shared anchor-set KL divergence and max per-token logit-shift measurement."""

from __future__ import annotations

import contextlib
import gc
import math
from typing import Any

from durer.tasks import Task, count_generated_tokens, get_task
from durer.train.device import pick_device_and_dtype, sync_and_free
from durer.train.tinylora_torch import TinyLoRAModel


@contextlib.contextmanager
def adapter_disabled(model: Any, adapter: Any, adapter_type: str) -> Any:
    """Temporarily disable TinyLoRA or PEFT adapter weights to expose the base policy."""
    if adapter_type == "tinylora":
        adapter.set_enabled(False)
        try:
            yield
        finally:
            adapter.set_enabled(True)
    elif adapter_type == "lora":
        with model.disable_adapter():
            yield
    else:
        raise ValueError(f"Unsupported adapter_type for KL measurement: {adapter_type!r}")


PARENT_ADAPTER_NAME = "durer_parent"


def _set_active_adapter(model: Any, name: str, *, trainable: bool) -> None:
    try:
        model.set_adapter(name, inference_mode=not trainable)
    except TypeError:  # peft < 0.17 has no inference_mode argument
        model.set_adapter(name)


@contextlib.contextmanager
def peft_adapter_active(model: Any, name: str) -> Any:
    """Temporarily route a multi-adapter PEFT model through adapter `name`.

    Used to evaluate the promoted parent policy (base + parent adapter) next to the
    candidate without loading a second copy of the base model.
    """
    prev = model.active_adapter
    prev_trainable = any(p.requires_grad for n, p in model.named_parameters() if f".{prev}." in n)
    _set_active_adapter(model, name, trainable=False)
    try:
        yield
    finally:
        _set_active_adapter(model, prev, trainable=prev_trainable)


def reference_policy(
    model: Any, adapter: Any, adapter_type: str, parent_adapter_name: str | None
) -> Any:
    """Context manager exposing the reference policy: the parent if loaded, else the base."""
    if parent_adapter_name is not None:
        if adapter_type != "lora":
            raise ValueError("A parent reference policy requires adapter_type='lora'")
        return peft_adapter_active(model, parent_adapter_name)
    return adapter_disabled(model, adapter, adapter_type)


def load_parent_adapter(model: Any, parent_adapter_path: str | Any) -> str:
    """Load a frozen copy of the promoted parent adapter next to the active one."""
    active = model.active_adapter
    model.load_adapter(
        str(parent_adapter_path), adapter_name=PARENT_ADAPTER_NAME, is_trainable=False
    )
    if model.active_adapter != active:
        _set_active_adapter(model, active, trainable=True)
    return PARENT_ADAPTER_NAME


def _window_logits(model: Any, ids: Any, attn: Any, window: slice) -> Any:
    return model(input_ids=ids, attention_mask=attn, use_cache=False).logits[:, window, :]


def _token_divergences(
    logits_ref: Any, logits_pol: Any, mask: Any
) -> tuple[list[float], float, float]:
    """Return each row's summed KL(ref || pol), the total TV(ref, pol), and the max logit shift."""
    import torch

    diff = torch.abs(logits_pol.float() - logits_ref.float()) * mask.unsqueeze(-1)
    max_shift = float(diff.max().item()) if diff.numel() > 0 else 0.0
    del diff
    logp_ref = torch.log_softmax(logits_ref.float(), dim=-1)
    logp_pol = torch.log_softmax(logits_pol.float(), dim=-1)
    p_ref = torch.exp(logp_ref)
    tok_kl = (p_ref * (logp_ref - logp_pol)).sum(dim=-1)
    tok_tv = 0.5 * torch.abs(p_ref - torch.exp(logp_pol)).sum(dim=-1)
    kl_rows = [float(v) for v in (tok_kl * mask).sum(dim=-1).tolist()]
    tv_sum = float((tok_tv * mask).sum().item())
    del logp_ref, logp_pol, p_ref, tok_kl, tok_tv
    return kl_rows, tv_sum, max_shift


def _upper_bound_95(kl_rows: list[float], tok_rows: list[float]) -> float:
    """One-sided 95% upper bound on token-mean KL, treating each anchor as one observation.

    Tokens of one anchor move together, so the error comes from the spread between anchors
    (ratio-estimator variance). It is a normal approximation: read it with enough anchors.
    """
    total = max(sum(tok_rows), 1.0)
    mean = sum(kl_rows) / total
    n = len(kl_rows)
    if n < 2:
        return math.inf
    spread = sum((k - mean * t) ** 2 for k, t in zip(kl_rows, tok_rows, strict=True))
    return mean + 1.6449 * math.sqrt(spread * n / (n - 1)) / total


def prepare_anchor_cache(
    *,
    model: Any,
    tok: Any,
    task: Task,
    adapter: Any,
    adapter_type: str,
    device: Any,
    anchor_examples: list[dict[str, Any]],
    max_new_tokens: int = 64,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    """Generate greedy base completions on fixed anchor prompts once before scoring KL."""
    import torch

    batches: list[dict[str, Any]] = []
    model.eval()
    with adapter_disabled(model, adapter, adapter_type), torch.no_grad():
        for start in range(0, len(anchor_examples), batch_size):
            sub = anchor_examples[start : start + batch_size]
            prompts = [task.render_prompt(ex, tok) for ex in sub]
            enc = tok(prompts, padding=True, return_tensors="pt").to(device)
            prompt_len = int(enc["input_ids"].shape[1])
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
            comp_len = int(gen.shape[1] - prompt_len)
            attn = torch.ones_like(gen)
            attn[:, :prompt_len] = enc["attention_mask"]
            comp_mask = torch.zeros((len(sub), comp_len), dtype=torch.float32)
            for i in range(len(sub)):
                n_tok, _ = count_generated_tokens(
                    gen[i, prompt_len:].tolist(),
                    tok.eos_token_id,
                    tok.pad_token_id,
                )
                n_tok = max(n_tok, 1) if comp_len > 0 else 0
                attn[i, prompt_len + n_tok :] = 0
                if n_tok > 0:
                    comp_mask[i, :n_tok] = 1.0
            batches.append(
                {
                    "input_ids": gen.cpu(),
                    "attention_mask": attn.cpu(),
                    "prompt_len": prompt_len,
                    "comp_mask": comp_mask,
                }
            )
    return batches


def measure_anchor_kl(
    *,
    model: Any,
    adapter: Any,
    adapter_type: str,
    device: Any,
    anchor_batches: list[dict[str, Any]],
    micro_batch: int = 4,
    parent_adapter_name: str | None = None,
) -> dict[str, float]:
    """Measure policy drift on fixed base-generated anchor contexts.

    `anchor_kl` and `max_logit_shift` are taken against the reference policy: the
    promoted parent when `parent_adapter_name` names a loaded PEFT adapter, else the
    base model. Drift from the base (`kl_vs_base`, `tv_vs_base`) is always reported.
    All values are means over the same completion tokens, so per-round TV values
    chain by the triangle inequality (see `MultiRoundEnvelope.lean`).
    """
    import torch

    model.eval()
    sums = {"kl_base": 0.0, "tv_base": 0.0, "kl_par": 0.0, "tv_par": 0.0}
    shift_base = 0.0
    shift_par = 0.0
    tok_count = 0.0
    ref_kl_rows: list[float] = []
    tok_rows: list[float] = []
    with torch.no_grad():
        for batch in anchor_batches:
            ids_all = batch["input_ids"]
            attn_all = batch["attention_mask"]
            mask_all = batch["comp_mask"]
            prompt_len = int(batch["prompt_len"])
            comp_len = int(mask_all.shape[1])
            if comp_len <= 0:
                continue
            window = slice(prompt_len - 1, prompt_len - 1 + comp_len)

            for start in range(0, ids_all.shape[0], micro_batch):
                end = start + micro_batch
                ids_mb = ids_all[start:end].to(device)
                attn_mb = attn_all[start:end].to(device)
                mask_mb = mask_all[start:end].to(device)

                with adapter_disabled(model, adapter, adapter_type):
                    logits_base = _window_logits(model, ids_mb, attn_mb, window)
                logits_pol = _window_logits(model, ids_mb, attn_mb, window)
                kl_rows, tv, shift = _token_divergences(logits_base, logits_pol, mask_mb)
                sums["kl_base"] += sum(kl_rows)
                sums["tv_base"] += tv
                shift_base = max(shift_base, shift)
                del logits_base
                if parent_adapter_name is not None:
                    with reference_policy(model, adapter, adapter_type, parent_adapter_name):
                        logits_par = _window_logits(model, ids_mb, attn_mb, window)
                    kl_rows, tv, shift = _token_divergences(logits_par, logits_pol, mask_mb)
                    sums["kl_par"] += sum(kl_rows)
                    sums["tv_par"] += tv
                    shift_par = max(shift_par, shift)
                    del logits_par
                ref_kl_rows += kl_rows
                tok_rows += [float(v) for v in mask_mb.sum(dim=-1).tolist()]
                tok_count += float(mask_mb.sum().item())
                del ids_mb, attn_mb, mask_mb, logits_pol

    n = max(tok_count, 1.0)
    out: dict[str, float] = {
        "kl_vs_base": sums["kl_base"] / n,
        "tv_vs_base": sums["tv_base"] / n,
        "max_logit_shift_vs_base": shift_base,
        "n_anchor_tokens": float(tok_count),
    }
    if parent_adapter_name is not None:
        out["kl_vs_parent"] = sums["kl_par"] / n
        out["tv_vs_parent"] = sums["tv_par"] / n
        out["max_logit_shift_vs_parent"] = shift_par
        ref_kl, ref_shift = out["kl_vs_parent"], shift_par
    else:
        ref_kl, ref_shift = out["kl_vs_base"], shift_base
    out["anchor_kl"] = ref_kl
    out["anchor_kl_ucb95"] = _upper_bound_95(ref_kl_rows, tok_rows)
    out["n_anchors"] = float(len(tok_rows))
    out["max_logit_shift"] = ref_shift
    out["kl_upper_from_logit_shift"] = 0.5 * (ref_shift**2)
    return out


def measure_adapter_anchor_kl(
    *,
    model_id: str,
    adapter_type: str,
    adapter_path: str,
    task_name: str = "gsm8k",
    anchor_limit: int = 32,
    max_new_tokens: int = 64,
    micro_batch: int = 4,
    seed: int = 0,
    parent_adapter_path: str | None = None,
) -> dict[str, Any]:
    """Load base model + candidate adapter on current device and measure task anchor KL.

    With `parent_adapter_path`, `anchor_kl` is measured against base + parent adapter
    (per-round drift policy) and drift from the base is reported alongside it.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    task = get_task(task_name)
    anchor_examples = task.splits(seed=seed)["anchor"][:anchor_limit]
    device, dtype = pick_device_and_dtype()

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model: Any = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    adapter: Any = None
    anchor_batches: list[dict[str, Any]] = []
    try:
        model.config.pad_token_id = tok.pad_token_id
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.pad_token_id = tok.pad_token_id

        if adapter_type == "tinylora":
            adapter = TinyLoRAModel.load(model, adapter_path)
        elif adapter_type == "lora":
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path).to(device)
            adapter = model
        else:
            raise ValueError(f"Unsupported adapter_type: {adapter_type!r}")
        parent_name: str | None = None
        if parent_adapter_path is not None:
            if adapter_type != "lora":
                raise ValueError("parent_adapter_path requires adapter_type='lora'")
            parent_name = load_parent_adapter(model, parent_adapter_path)
            model.to(device)

        anchor_batches = prepare_anchor_cache(
            model=model,
            tok=tok,
            task=task,
            adapter=adapter,
            adapter_type=adapter_type,
            device=device,
            anchor_examples=anchor_examples,
            max_new_tokens=max_new_tokens,
        )
        stats = measure_anchor_kl(
            model=model,
            adapter=adapter,
            adapter_type=adapter_type,
            device=device,
            anchor_batches=anchor_batches,
            micro_batch=micro_batch,
            parent_adapter_name=parent_name,
        )
        return {
            **stats,
            "task": task.name,
            "model": model_id,
            "adapter_type": adapter_type,
            "adapter_path": adapter_path,
            "parent_adapter_path": parent_adapter_path,
            "device": str(device),
            "dtype": str(dtype),
        }
    finally:
        del model, adapter, anchor_batches
        gc.collect()
        sync_and_free(device)
