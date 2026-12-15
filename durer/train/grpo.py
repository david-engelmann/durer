"""GRPO/DAPO verifiable-RL training loop on Apple Silicon MPS / CPU."""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from durer.tasks import count_generated_tokens, get_task
from durer.train.device import pick_device_and_dtype, runtime_versions, sync_and_free
from durer.train.grpo_math import (
    filter_zero_signal_groups,
    group_advantages,
    token_level_pg_loss_weights,
)
from durer.train.kl import adapter_disabled, measure_anchor_kl, prepare_anchor_cache
from durer.train.splits import write_split_manifest
from durer.train.tinylora_torch import DEFAULT_TINYLORA_TARGETS, TinyLoRAModel


def _find_latest_step_checkpoint(out_root: Path) -> tuple[int, Path] | None:
    if not out_root.exists():
        return None
    found: list[tuple[int, Path]] = []
    for child in out_root.iterdir():
        if child.is_dir() and child.name.startswith("step_"):
            suffix = child.name.removeprefix("step_")
            if suffix.isdigit():
                found.append((int(suffix), child))
    return max(found, key=lambda item: item[0]) if found else None


def _save_adapter(
    *,
    adapter: Any,
    model: Any,
    adapter_type: str,
    save_dir: Path,
) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    if adapter_type == "tinylora":
        adapter.save(save_dir)
    else:
        model.save_pretrained(save_dir)


def _encode_ids(tok: Any, text: str, *, add_special_tokens: bool = True) -> list[int]:
    try:
        enc = tok([text], add_special_tokens=add_special_tokens, return_tensors="pt")
    except TypeError:
        enc = tok([text], return_tensors="pt")
    return enc["input_ids"][0].tolist()


def _generate_rollout_groups(
    *,
    model: Any,
    tok: Any,
    task: Any,
    prompt_batch: list[dict[str, Any]],
    group_size: int,
    rollout_batch_size: int,
    max_new_tokens: int,
    temperature: float,
    pad_id: int,
    device: Any,
) -> tuple[list[list[int]], list[list[int]], list[int], list[float]]:
    import torch

    rendered_prompts = [task.render_prompt(ex, tok) for ex in prompt_batch]
    prompt_lists = [
        tok([rendered], return_tensors="pt")["input_ids"][0].tolist()
        for rendered in rendered_prompts
    ]
    seq_records = [
        (ex, p_list)
        for ex, p_list in zip(prompt_batch, prompt_lists, strict=True)
        for _ in range(group_size)
    ]

    prompt_ids_out: list[list[int]] = []
    comp_ids_out: list[list[int]] = []
    comp_lengths_out: list[int] = []
    rewards_out: list[float] = []

    chunk_bs = max(1, int(rollout_batch_size))
    for c0 in range(0, len(seq_records), chunk_bs):
        chunk = seq_records[c0 : c0 + chunk_bs]
        max_p = max(len(p_list) for _, p_list in chunk)
        inp = torch.full((len(chunk), max_p), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(chunk), max_p), dtype=torch.long, device=device)
        for row_j, (_, p_list) in enumerate(chunk):
            p_len = len(p_list)
            inp[row_j, max_p - p_len :] = torch.tensor(p_list, dtype=torch.long, device=device)
            attn[row_j, max_p - p_len :] = 1

        with torch.no_grad():
            gen_group = model.generate(
                input_ids=inp,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                use_cache=True,
            )
        gen_cpu = gen_group.cpu()
        del inp, attn, gen_group
        sync_and_free(device)

        for row_j, (ex, p_list) in enumerate(chunk):
            raw_comp = gen_cpu[row_j, max_p:].tolist()
            n_tok, truncated = count_generated_tokens(
                raw_comp,
                tok.eos_token_id,
                tok.pad_token_id,
            )
            trimmed_comp = raw_comp[:n_tok]
            comp_text = tok.decode(trimmed_comp, skip_special_tokens=True)
            reward = task.reward(ex, comp_text, truncated=truncated)
            prompt_ids_out.append(p_list)
            comp_ids_out.append(trimmed_comp)
            comp_lengths_out.append(n_tok)
            rewards_out.append(reward)

    return prompt_ids_out, comp_ids_out, comp_lengths_out, rewards_out


def run_grpo(
    *,
    model_id: str = "Qwen/Qwen3-0.6B",
    task_name: str = "gsm8k",
    adapter_type: str = "tinylora",
    objective: str = "grpo",
    optimizer_type: str = "adam",
    u: int = 13,
    rank: int = 8,
    lr: float = 1e-3,
    steps: int = 100,
    prompts_per_step: int = 8,
    group_size: int = 8,
    max_new_tokens: int = 320,
    temperature: float = 1.0,
    micro_batch: int = 4,
    rollout_batch_size: int = 32,
    min_kept_groups: int = 0,
    max_resample_rounds: int = 1,
    grad_clip: float = 1.0,
    kl_every: int = 10,
    kl_beta: float = 0.0,
    lr_decay: str = "none",
    save_every: int = 10,
    seed: int = 0,
    max_wall_min: float | None = None,
    out_dir: str | Path = "runs/grpo/default",
    init_adapter: str | Path | None = None,
    resume: bool = False,
    rollout_backend_url: str | None = None,
    rollout_concurrency: int = 16,
    train_examples_override: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run on-policy GRPO/DAPO or KL-anchored SFT over a registered Task train split."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from durer.train.manifold_torch import build_manifold_optimizer
    from durer.train.rollout_backend import (
        AsyncOpenAIRolloutClient,
        generate_rollout_groups_via_backend,
    )

    rollout_client = (
        AsyncOpenAIRolloutClient(rollout_backend_url, max_concurrency=rollout_concurrency)
        if rollout_backend_url
        else None
    )

    if objective not in {"grpo", "sft", "rft"}:
        raise ValueError(f"Unsupported objective: {objective!r}")

    task = get_task(task_name)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    metrics_path = out_root / "metrics.jsonl"

    ckpt = _find_latest_step_checkpoint(out_root) if resume else None
    start_step = (ckpt[0] + 1) if ckpt is not None else 1

    torch.manual_seed(seed)
    py_rng = random.Random(seed + start_step if ckpt is not None else seed)
    device, dtype = pick_device_and_dtype()

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    model: Any = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    adapter: Any = None
    optimizer: Any = None
    scheduler: Any = None
    anchor_batches: list[dict[str, Any]] = []
    try:
        model.config.pad_token_id = pad_id
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.pad_token_id = pad_id

        if adapter_type == "tinylora":
            adapter = TinyLoRAModel.attach(
                model,
                u=u,
                rank=rank,
                seed=seed,
                targets=DEFAULT_TINYLORA_TARGETS,
                model_id=model_id,
            )
            load_src = (
                ckpt[1] if ckpt is not None else (Path(init_adapter) if init_adapter else None)
            )
            if load_src is not None:
                saved_data = json.loads((load_src / "tinylora.json").read_text(encoding="utf-8"))
                adapter.v.data.copy_(
                    torch.tensor(saved_data["v"], dtype=adapter.v.dtype, device=adapter.v.device)
                )
                print(
                    f"[grpo] loaded TinyLoRA init from {load_src} (next step={start_step})",
                    flush=True,
                )
            trainable_params = adapter.parameters()
            named_trainable = [("tinylora.v", adapter.v)]
        elif adapter_type == "lora":
            from peft import LoraConfig, PeftModel, get_peft_model

            load_src = (
                ckpt[1] if ckpt is not None else (Path(init_adapter) if init_adapter else None)
            )
            if load_src is not None:
                model = PeftModel.from_pretrained(model, str(load_src), is_trainable=True).to(
                    device
                )
                print(
                    f"[grpo] loaded LoRA init from {load_src} (next step={start_step})",
                    flush=True,
                )
            else:
                lora_cfg = LoraConfig(
                    r=rank,
                    lora_alpha=2 * rank,
                    lora_dropout=0.0,
                    target_modules=list(DEFAULT_TINYLORA_TARGETS),
                    task_type="CAUSAL_LM",
                )
                model = get_peft_model(model, lora_cfg).to(device)
            adapter = model
            named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            trainable_params = [p for _, p in named_trainable]
            n_train = sum(p.numel() for p in trainable_params)
            print(f"[lora] attached r={rank}, trainable_params={n_train:,}", flush=True)
        else:
            raise ValueError(f"Unsupported adapter_type: {adapter_type!r}")

        # Optimizer state is not saved/restored across --resume restarts.
        optimizer = build_manifold_optimizer(
            named_trainable,
            optimizer_type=optimizer_type,
            lr=lr,
        )
        if lr_decay == "cosine":
            step_offset = ckpt[0] if ckpt is not None else 0

            def _cosine_to_tenth(step_idx: int) -> float:
                progress = min(max((step_idx + step_offset) / float(max(steps, 1)), 0.0), 1.0)
                return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_cosine_to_tenth)
        elif lr_decay != "none":
            raise ValueError(f"Unsupported lr_decay: {lr_decay!r}")

        manifest: dict[str, Any] | None = None
        if hasattr(task, "split_manifest_and_splits"):
            manifest, all_splits = task.split_manifest_and_splits(seed=seed)
            write_split_manifest(manifest, out_root / "split_manifest.json")
        else:
            all_splits = task.splits(seed=seed)
        train_examples = (
            list(train_examples_override)
            if train_examples_override is not None
            else all_splits["train"]
        )
        anchor_examples = all_splits["anchor"][:32]
        anchor_batches = prepare_anchor_cache(
            model=model,
            tok=tok,
            task=task,
            adapter=adapter,
            adapter_type=adapter_type,
            device=device,
            anchor_examples=anchor_examples,
            max_new_tokens=64,
        )

        run_t0 = time.time()
        last_anchor_kl: float | None = None
        last_max_logit_shift: float | None = None
        completed_steps = ckpt[0] if ckpt is not None else 0
        metrics_mode = "a" if (ckpt is not None and metrics_path.exists()) else "w"
        if metrics_mode == "a":
            for line in metrics_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                prev = json.loads(line)
                if prev.get("anchor_kl") is not None:
                    last_anchor_kl = float(prev["anchor_kl"])
                if prev.get("max_logit_shift") is not None:
                    last_max_logit_shift = float(prev["max_logit_shift"])

        with metrics_path.open(metrics_mode, encoding="utf-8") as mf:
            for step in range(start_step, steps + 1):
                step_t0 = time.time()
                model.eval()

                prompt_ids_list: list[list[int]] = []
                comp_ids_list: list[list[int]] = []
                comp_lengths: list[int] = []
                kept_advs: list[float] = []
                kept_group_count = 0
                rounds_used = 1
                min_update_groups = 1

                if objective == "sft":
                    prompt_batch = py_rng.sample(
                        train_examples, min(prompts_per_step, len(train_examples))
                    )
                    eos_str = getattr(tok, "eos_token", None) or ""
                    for ex in prompt_batch:
                        p_ids = _encode_ids(
                            tok, task.render_prompt(ex, tok), add_special_tokens=True
                        )
                        ans_text = str(ex["answer"]) + eos_str
                        c_ids = _encode_ids(tok, ans_text, add_special_tokens=False)[
                            :max_new_tokens
                        ]
                        if not c_ids:
                            continue
                        prompt_ids_list.append(p_ids)
                        comp_ids_list.append(c_ids)
                        comp_lengths.append(len(c_ids))
                        kept_advs.append(1.0)
                    kept_group_count = len(prompt_ids_list)
                    zero_signal_frac = 0.0 if kept_group_count > 0 else 1.0
                    reward_mean = 1.0 if kept_group_count > 0 else 0.0
                else:
                    sampled_group_count = 0
                    reward_sum = 0.0
                    reward_count = 0
                    max_rounds = max(1, int(max_resample_rounds))
                    target_groups = int(min_kept_groups)
                    min_update_groups = max(1, target_groups // 2) if target_groups > 0 else 1

                    for r_idx in range(1, max_rounds + 1):
                        rounds_used = r_idx
                        prompt_batch = py_rng.sample(
                            train_examples, min(prompts_per_step, len(train_examples))
                        )
                        if rollout_client is not None:
                            b_prompts, b_comps, b_lengths, b_rewards = (
                                generate_rollout_groups_via_backend(
                                    backend=rollout_client,
                                    model_id=model_id,
                                    tok=tok,
                                    task=task,
                                    prompt_batch=prompt_batch,
                                    group_size=group_size,
                                    max_new_tokens=max_new_tokens,
                                    temperature=temperature,
                                )
                            )
                        else:
                            b_prompts, b_comps, b_lengths, b_rewards = _generate_rollout_groups(
                                model=model,
                                tok=tok,
                                task=task,
                                prompt_batch=prompt_batch,
                                group_size=group_size,
                                rollout_batch_size=rollout_batch_size,
                                max_new_tokens=max_new_tokens,
                                temperature=temperature,
                                pad_id=pad_id,
                                device=device,
                            )
                        sampled_group_count += len(prompt_batch)
                        reward_sum += float(sum(b_rewards))
                        reward_count += len(b_rewards)

                        rewards_by_group = [
                            np.array(
                                b_rewards[g * group_size : (g + 1) * group_size],
                                dtype=np.float64,
                            )
                            for g in range(len(prompt_batch))
                        ]
                        kept_local = filter_zero_signal_groups(rewards_by_group)
                        for g_idx in kept_local:
                            base_offset = g_idx * group_size
                            if objective == "rft":
                                added_any = False
                                for local_i in range(group_size):
                                    seq_i = base_offset + local_i
                                    if b_rewards[seq_i] >= 1.0 - 1e-6 and b_lengths[seq_i] > 0:
                                        prompt_ids_list.append(b_prompts[seq_i])
                                        comp_ids_list.append(b_comps[seq_i])
                                        comp_lengths.append(b_lengths[seq_i])
                                        kept_advs.append(1.0)
                                        added_any = True
                                if added_any:
                                    kept_group_count += 1
                            else:
                                adv = group_advantages(rewards_by_group[g_idx])
                                for local_i in range(group_size):
                                    prompt_ids_list.append(b_prompts[base_offset + local_i])
                                    comp_ids_list.append(b_comps[base_offset + local_i])
                                    comp_lengths.append(b_lengths[base_offset + local_i])
                                    kept_advs.append(float(adv[local_i]))
                                kept_group_count += 1

                        if target_groups <= 0 or kept_group_count >= target_groups:
                            break

                    zero_signal_frac = 1.0 - kept_group_count / float(max(sampled_group_count, 1))
                    reward_mean = reward_sum / float(max(reward_count, 1))

                loss_val = 0.0
                train_kl_sum = 0.0
                train_kl_toks = 0.0
                kept_seq_indices = list(range(len(prompt_ids_list)))
                total_kept_tokens = sum(comp_lengths)

                if (
                    kept_group_count >= min_update_groups
                    and kept_seq_indices
                    and total_kept_tokens > 0
                ):
                    kept_lengths_arr = np.array(
                        [comp_lengths[i] for i in kept_seq_indices], dtype=np.int64
                    )
                    seq_weights = token_level_pg_loss_weights(
                        np.array(kept_advs, dtype=np.float64),
                        kept_lengths_arr,
                    )

                    model.train()
                    optimizer.zero_grad(set_to_none=True)

                    for mb_start in range(0, len(kept_seq_indices), micro_batch):
                        mb_seq_idxs = kept_seq_indices[mb_start : mb_start + micro_batch]
                        mb_weights_np = seq_weights[mb_start : mb_start + micro_batch]
                        max_p = max(len(prompt_ids_list[i]) for i in mb_seq_idxs)
                        max_c = max(comp_lengths[i] for i in mb_seq_idxs)
                        if max_c <= 0:
                            continue

                        mb_n = len(mb_seq_idxs)
                        mb_ids = torch.full(
                            (mb_n, max_p + max_c), pad_id, dtype=torch.long, device=device
                        )
                        mb_attn = torch.zeros(
                            (mb_n, max_p + max_c), dtype=torch.long, device=device
                        )
                        mb_comp_mask = torch.zeros(
                            (mb_n, max_c), dtype=torch.float32, device=device
                        )

                        for row_j, seq_idx in enumerate(mb_seq_idxs):
                            p_row = prompt_ids_list[seq_idx]
                            c_row = comp_ids_list[seq_idx]
                            p_k = len(p_row)
                            n_k = len(c_row)
                            mb_ids[row_j, max_p - p_k : max_p] = torch.tensor(
                                p_row, dtype=torch.long, device=device
                            )
                            mb_attn[row_j, max_p - p_k : max_p] = 1
                            if n_k > 0:
                                mb_ids[row_j, max_p : max_p + n_k] = torch.tensor(
                                    c_row, dtype=torch.long, device=device
                                )
                                mb_attn[row_j, max_p : max_p + n_k] = 1
                                mb_comp_mask[row_j, :n_k] = 1.0

                        logits_comp = model(
                            input_ids=mb_ids,
                            attention_mask=mb_attn,
                            use_cache=False,
                        ).logits[:, max_p - 1 : max_p - 1 + max_c, :]
                        target_ids = mb_ids[:, max_p : max_p + max_c]
                        # Fused cross-entropy avoids materializing [B, T, V] fp32 log_softmax.
                        nll_tok = F.cross_entropy(
                            logits_comp.float().reshape(-1, logits_comp.shape[-1]),
                            target_ids.reshape(-1),
                            reduction="none",
                        ).view(mb_n, max_c)
                        tok_lp = -nll_tok
                        if objective in {"sft", "rft"}:
                            mb_loss = (nll_tok * mb_comp_mask).sum() / float(total_kept_tokens)
                        else:
                            seq_lp = (tok_lp * mb_comp_mask).sum(dim=-1)
                            mb_weights = torch.tensor(
                                mb_weights_np, dtype=torch.float32, device=device
                            )
                            mb_loss = -(mb_weights * seq_lp).sum()
                            del seq_lp, mb_weights

                        if kl_beta > 0.0:
                            with adapter_disabled(model, adapter, adapter_type), torch.no_grad():
                                ref_logits = model(
                                    input_ids=mb_ids,
                                    attention_mask=mb_attn,
                                    use_cache=False,
                                ).logits[:, max_p - 1 : max_p - 1 + max_c, :]
                                ref_lp = -F.cross_entropy(
                                    ref_logits.float().reshape(-1, ref_logits.shape[-1]),
                                    target_ids.reshape(-1),
                                    reduction="none",
                                ).view(mb_n, max_c)
                                del ref_logits
                            if objective == "sft":
                                # Bounded penalty prevents exp(r) spikes on SFT.
                                kl_tok = 0.5 * (tok_lp - ref_lp).pow(2)
                            else:
                                r_kl = (ref_lp - tok_lp).clamp(-3.0, 3.0)
                                kl_tok = torch.exp(r_kl) - r_kl - 1.0
                            mb_loss = mb_loss + kl_beta * (kl_tok * mb_comp_mask).sum() / float(
                                total_kept_tokens
                            )
                            train_kl_sum += float((kl_tok.detach() * mb_comp_mask).sum().item())
                            train_kl_toks += float(mb_comp_mask.sum().item())
                            del ref_lp, kl_tok

                        mb_loss.backward()
                        loss_val += float(mb_loss.detach().item())
                        del (
                            mb_ids,
                            mb_attn,
                            mb_comp_mask,
                            logits_comp,
                            target_ids,
                            nll_tok,
                            tok_lp,
                            mb_loss,
                        )
                        sync_and_free(device)

                    if grad_clip > 0.0:
                        torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
                    optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    sync_and_free(device)

                anchor_kl_val: float | None = None
                max_logit_shift_val: float | None = None
                wall_min = (time.time() - run_t0) / 60.0
                will_stop = step == steps or (max_wall_min is not None and wall_min >= max_wall_min)
                if (
                    (kl_every > 0 and step % kl_every == 0)
                    or (will_stop and last_anchor_kl is None)
                    or (will_stop and kl_every > 0 and step % kl_every != 0)
                ):
                    kl_stats = measure_anchor_kl(
                        model=model,
                        adapter=adapter,
                        adapter_type=adapter_type,
                        device=device,
                        anchor_batches=anchor_batches,
                        micro_batch=micro_batch,
                    )
                    anchor_kl_val = kl_stats["anchor_kl"]
                    max_logit_shift_val = kl_stats["max_logit_shift"]
                    last_anchor_kl = anchor_kl_val
                    last_max_logit_shift = max_logit_shift_val

                step_s = time.time() - step_t0
                train_kl_val = (
                    train_kl_sum / train_kl_toks
                    if (kl_beta > 0.0 and train_kl_toks > 0.0)
                    else None
                )
                record: dict[str, Any] = {
                    "step": step,
                    "objective": objective,
                    "reward_mean": round(reward_mean, 6),
                    "zero_signal_frac": round(zero_signal_frac, 4),
                    "n_groups_used": kept_group_count,
                    "resample_rounds": rounds_used,
                    "loss": round(loss_val, 6),
                    "completion_tokens": int(sum(comp_lengths)),
                    "step_s": round(step_s, 3),
                    "anchor_kl": round(anchor_kl_val, 8) if anchor_kl_val is not None else None,
                    "max_logit_shift": (
                        round(max_logit_shift_val, 6) if max_logit_shift_val is not None else None
                    ),
                    "train_kl": round(train_kl_val, 8) if train_kl_val is not None else None,
                }
                if adapter_type == "tinylora":
                    record["v_norm"] = round(adapter.v_norm(), 6)

                mf.write(json.dumps(record) + "\n")
                mf.flush()
                completed_steps = step

                kl_msg = f" kl={anchor_kl_val:.6f}" if anchor_kl_val is not None else ""
                vn_msg = f" v_norm={record['v_norm']:.4f}" if "v_norm" in record else ""
                print(
                    f"[{objective}] step={step}/{steps} reward={reward_mean:.3f} "
                    f"zero_sig={zero_signal_frac:.2f} groups={kept_group_count} "
                    f"rounds={rounds_used} loss={loss_val:.4f} s={step_s:.2f}{kl_msg}{vn_msg}",
                    flush=True,
                )

                if save_every > 0 and step % save_every == 0:
                    _save_adapter(
                        adapter=adapter,
                        model=model,
                        adapter_type=adapter_type,
                        save_dir=out_root / f"step_{step:04d}",
                    )

                if max_wall_min is not None and (time.time() - run_t0) / 60.0 >= max_wall_min:
                    print(
                        f"[{objective}] stopping cleanly at max_wall_min={max_wall_min}", flush=True
                    )
                    break

        final_dir = out_root / "final"
        _save_adapter(adapter=adapter, model=model, adapter_type=adapter_type, save_dir=final_dir)
        summary = {
            "task": task.name,
            "model": model_id,
            "adapter_type": adapter_type,
            "objective": objective,
            "optimizer": optimizer_type,
            "device": str(device),
            "dtype": str(dtype),
            "runtime": runtime_versions(),
            "steps_completed": completed_steps,
            "last_anchor_kl": last_anchor_kl,
            "last_max_logit_shift": last_max_logit_shift,
            "manifest_sha256": manifest["manifest_sha256"] if manifest is not None else None,
            "wall_s": round(time.time() - run_t0, 2),
            "final_dir": str(final_dir),
        }
        (out_root / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(f"GRPO_OK steps={completed_steps} last_anchor_kl={last_anchor_kl}")
        return summary
    finally:
        del model, adapter, optimizer, scheduler, anchor_batches
        gc.collect()
        sync_and_free(device)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run GRPO/DAPO RL on a registered Task plugin")
    parser.add_argument("--task", default="gsm8k")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter-type", choices=("tinylora", "lora"), default="tinylora")
    parser.add_argument("--objective", choices=("grpo", "sft", "rft"), default="grpo")
    parser.add_argument(
        "--optimizer",
        choices=("adam", "muon_ogd", "manifold_lora"),
        default="adam",
    )
    parser.add_argument("--u", type=int, default=13)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--prompts-per-step", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--rollout-batch-size", type=int, default=32)
    parser.add_argument("--min-kept-groups", type=int, default=0)
    parser.add_argument("--max-resample-rounds", type=int, default=1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--kl-every", type=int, default=10)
    parser.add_argument("--kl-beta", type=float, default=0.0)
    parser.add_argument("--lr-decay", choices=("none", "cosine"), default="none")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-wall-min", type=float, default=None)
    parser.add_argument("--out", default="runs/grpo/default")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--rollout-backend-url",
        default=None,
        help="Optional OpenAI/vLLM base URL for async concurrent rollouts",
    )
    parser.add_argument("--rollout-concurrency", type=int, default=16)
    args = parser.parse_args(argv)

    run_grpo(
        model_id=args.model,
        task_name=args.task,
        adapter_type=args.adapter_type,
        objective=args.objective,
        optimizer_type=args.optimizer,
        u=args.u,
        rank=args.rank,
        lr=args.lr,
        steps=args.steps,
        prompts_per_step=args.prompts_per_step,
        group_size=args.group_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        micro_batch=args.micro_batch,
        rollout_batch_size=args.rollout_batch_size,
        min_kept_groups=args.min_kept_groups,
        max_resample_rounds=args.max_resample_rounds,
        grad_clip=args.grad_clip,
        kl_every=args.kl_every,
        kl_beta=args.kl_beta,
        lr_decay=args.lr_decay,
        save_every=args.save_every,
        seed=args.seed,
        max_wall_min=args.max_wall_min,
        out_dir=args.out,
        resume=args.resume,
        rollout_backend_url=args.rollout_backend_url,
        rollout_concurrency=args.rollout_concurrency,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
