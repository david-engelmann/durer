"""Shared anchor-set KL divergence and max per-token logit-shift measurement."""

from __future__ import annotations

import contextlib
import gc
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
) -> dict[str, float]:
    """Measure mean per-token `KL(base || policy)` and max `|logits_pol - logits_base|`."""
    import torch

    model.eval()
    kl_sum = 0.0
    tok_count = 0.0
    max_logit_shift = 0.0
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
                mask_mb = mask_all[start:end].to(device)

                with adapter_disabled(model, adapter, adapter_type):
                    logits_base = model(
                        input_ids=ids_mb,
                        attention_mask=attn_mb,
                        use_cache=False,
                    ).logits[:, prompt_len - 1 : prompt_len - 1 + comp_len, :]
                logits_pol = model(
                    input_ids=ids_mb,
                    attention_mask=attn_mb,
                    use_cache=False,
                ).logits[:, prompt_len - 1 : prompt_len - 1 + comp_len, :]

                diff = torch.abs(logits_pol.float() - logits_base.float())
                active_diff = diff * mask_mb.unsqueeze(-1)
                mb_max = float(active_diff.max().item()) if active_diff.numel() > 0 else 0.0
                if mb_max > max_logit_shift:
                    max_logit_shift = mb_max

                logp_base = torch.log_softmax(logits_base.float(), dim=-1)
                logp_pol = torch.log_softmax(logits_pol.float(), dim=-1)
                p_base = torch.exp(logp_base)
                tok_kl = (p_base * (logp_base - logp_pol)).sum(dim=-1)
                kl_sum += float((tok_kl * mask_mb).sum().item())
                tok_count += float(mask_mb.sum().item())
                del (
                    ids_mb,
                    attn_mb,
                    mask_mb,
                    logits_base,
                    logits_pol,
                    diff,
                    active_diff,
                    logp_base,
                    logp_pol,
                    p_base,
                    tok_kl,
                )

    mean_kl = kl_sum / max(tok_count, 1.0)
    return {
        "anchor_kl": mean_kl,
        "max_logit_shift": max_logit_shift,
        "kl_upper_from_logit_shift": 0.5 * (max_logit_shift**2),
        "n_anchor_tokens": float(tok_count),
    }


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
) -> dict[str, Any]:
    """Load base model + candidate adapter on current device and measure task anchor KL."""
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
        )
        return {
            **stats,
            "task": task.name,
            "model": model_id,
            "adapter_type": adapter_type,
            "adapter_path": adapter_path,
            "device": str(device),
            "dtype": str(dtype),
        }
    finally:
        del model, adapter, anchor_batches
        gc.collect()
        sync_and_free(device)
