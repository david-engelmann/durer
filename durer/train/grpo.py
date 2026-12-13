"""GRPO/DAPO verifiable-RL training loop on Apple Silicon MPS / CPU."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from durer.tasks import Task, count_generated_tokens, get_task
from durer.train.device import pick_device_and_dtype, sync_and_free
from durer.train.grpo_math import (
    filter_zero_signal_groups,
    group_advantages,
    token_level_pg_loss_weights,
)
from durer.train.splits import write_split_manifest
from durer.train.tinylora_torch import DEFAULT_TINYLORA_TARGETS, TinyLoRAModel


@contextlib.contextmanager
def _adapter_disabled(model: Any, adapter: Any, adapter_type: str) -> Any:
    if adapter_type == "tinylora":
        adapter.set_enabled(False)
        try:
            yield
        finally:
            adapter.set_enabled(True)
    else:
        with model.disable_adapter():
            yield


def _prepare_anchor_cache(
    *,
    model: Any,
    tok: Any,
    task: Task,
    adapter: Any,
    adapter_type: str,
    device: Any,
    anchor_examples: list[dict[str, Any]],
    max_new_tokens: int = 128,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    """Generate greedy base completions on fixed anchor prompts once at startup."""
    import torch

    batches: list[dict[str, Any]] = []
    model.eval()
    with _adapter_disabled(model, adapter, adapter_type), torch.no_grad():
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
                n_tok = max(n_tok, 1)
                attn[i, prompt_len + n_tok :] = 0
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


def _compute_anchor_kl(
    *,
    model: Any,
    adapter: Any,
    adapter_type: str,
    device: Any,
    anchor_batches: list[dict[str, Any]],
    micro_batch: int,
) -> float:
    """Measure mean per-token KL(base || policy) across fixed anchor completion tokens."""
    import torch

    model.eval()
    kl_sum = 0.0
    tok_count = 0.0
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

                with _adapter_disabled(model, adapter, adapter_type):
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

                logp_base = torch.log_softmax(logits_base.float(), dim=-1)
                logp_pol = torch.log_softmax(logits_pol.float(), dim=-1)
                p_base = torch.exp(logp_base)
                tok_kl = (p_base * (logp_base - logp_pol)).sum(dim=-1)
                kl_sum += float((tok_kl * mask_mb).sum().item())
                tok_count += float(mask_mb.sum().item())

    return kl_sum / max(tok_count, 1.0)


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


def run_grpo(
    *,
    model_id: str = "Qwen/Qwen3-0.6B",
    task_name: str = "gsm8k",
    adapter_type: str = "tinylora",
    u: int = 13,
    rank: int = 8,
    lr: float = 1e-3,
    steps: int = 100,
    prompts_per_step: int = 8,
    group_size: int = 8,
    max_new_tokens: int = 320,
    temperature: float = 1.0,
    micro_batch: int = 4,
    kl_every: int = 10,
    kl_beta: float = 0.0,
    lr_decay: str = "none",
    save_every: int = 10,
    seed: int = 0,
    max_wall_min: float | None = None,
    out_dir: str | Path = Path("runs/grpo/default"),
    resume: bool = False,
) -> dict[str, Any]:
    """Run on-policy GRPO/DAPO over a registered Task train split with anchor KL tracking."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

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

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    model.config.pad_token_id = pad_id
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.pad_token_id = pad_id

    if adapter_type == "tinylora":
        adapter: Any = TinyLoRAModel.attach(
            model,
            u=u,
            rank=rank,
            seed=seed,
            targets=DEFAULT_TINYLORA_TARGETS,
            model_id=model_id,
        )
        if ckpt is not None:
            saved_data = json.loads((ckpt[1] / "tinylora.json").read_text(encoding="utf-8"))
            adapter.v.data.copy_(
                torch.tensor(saved_data["v"], dtype=adapter.v.dtype, device=adapter.v.device)
            )
            print(f"[grpo] resumed TinyLoRA from {ckpt[1]} (next step={start_step})", flush=True)
        trainable_params = adapter.parameters()
    elif adapter_type == "lora":
        from peft import LoraConfig, PeftModel, get_peft_model

        if ckpt is not None:
            model = PeftModel.from_pretrained(model, str(ckpt[1]), is_trainable=True).to(device)
            print(f"[grpo] resumed LoRA from {ckpt[1]} (next step={start_step})", flush=True)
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
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        n_train = sum(p.numel() for p in trainable_params)
        print(f"[lora] attached r={rank}, trainable_params={n_train:,}")
    else:
        raise ValueError(f"Unsupported adapter_type: {adapter_type!r}")

    # Adam optimizer state is not saved/restored across --resume restarts.
    optimizer = torch.optim.Adam(trainable_params, lr=lr)
    scheduler: Any = None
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
    train_examples = all_splits["train"]
    anchor_examples = all_splits["anchor"][:32]
    anchor_batches = _prepare_anchor_cache(
        model=model,
        tok=tok,
        task=task,
        adapter=adapter,
        adapter_type=adapter_type,
        device=device,
        anchor_examples=anchor_examples,
        max_new_tokens=128,
    )

    run_t0 = time.time()
    last_anchor_kl: float | None = None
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

    with metrics_path.open(metrics_mode, encoding="utf-8") as mf:
        for step in range(start_step, steps + 1):
            step_t0 = time.time()
            prompt_batch = py_rng.sample(train_examples, prompts_per_step)

            model.eval()
            prompt_ids_list: list[list[int]] = []
            comp_ids_list: list[list[int]] = []
            comp_lengths: list[int] = []
            rewards_flat: list[float] = []

            for ex in prompt_batch:
                rendered = task.render_prompt(ex, tok)
                one_ids = tok(rendered, return_tensors="pt")["input_ids"]
                p_list = one_ids[0].tolist()
                enc_group = {
                    "input_ids": one_ids.repeat(group_size, 1).to(device),
                    "attention_mask": torch.ones(
                        (group_size, len(p_list)), dtype=torch.long, device=device
                    ),
                }
                with torch.no_grad():
                    gen_group = model.generate(
                        **enc_group,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=temperature,
                        use_cache=True,
                    )
                gen_cpu = gen_group.cpu()
                del enc_group, gen_group
                sync_and_free(device)

                p_len = len(p_list)
                for local_i in range(group_size):
                    raw_comp = gen_cpu[local_i, p_len:].tolist()
                    n_tok, truncated = count_generated_tokens(
                        raw_comp,
                        tok.eos_token_id,
                        tok.pad_token_id,
                    )
                    trimmed_comp = raw_comp[:n_tok]
                    comp_text = tok.decode(trimmed_comp, skip_special_tokens=True)
                    reward = task.reward(ex, comp_text, truncated=truncated)
                    prompt_ids_list.append(p_list)
                    comp_ids_list.append(trimmed_comp)
                    comp_lengths.append(n_tok)
                    rewards_flat.append(reward)

            rewards_by_group = [
                np.array(
                    rewards_flat[g * group_size : (g + 1) * group_size],
                    dtype=np.float64,
                )
                for g in range(prompts_per_step)
            ]
            kept_groups = filter_zero_signal_groups(rewards_by_group)
            zero_signal_frac = 1.0 - len(kept_groups) / float(prompts_per_step)
            reward_mean = float(np.mean(rewards_flat))

            loss_val = 0.0
            train_kl_sum = 0.0
            train_kl_toks = 0.0
            kept_seq_indices: list[int] = []
            kept_advs: list[float] = []
            for g_idx in kept_groups:
                adv = group_advantages(rewards_by_group[g_idx])
                base_offset = g_idx * group_size
                for local_i in range(group_size):
                    kept_seq_indices.append(base_offset + local_i)
                    kept_advs.append(float(adv[local_i]))

            total_kept_tokens = sum(comp_lengths[i] for i in kept_seq_indices)

            if kept_seq_indices and total_kept_tokens > 0:
                # Single on-policy step: pi_old == pi_theta so ratio == 1 (no clipping needed).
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
                    mb_attn = torch.zeros((mb_n, max_p + max_c), dtype=torch.long, device=device)
                    mb_comp_mask = torch.zeros((mb_n, max_c), dtype=torch.float32, device=device)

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
                    log_probs = torch.log_softmax(logits_comp.float(), dim=-1)
                    tok_lp = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                    seq_lp = (tok_lp * mb_comp_mask).sum(dim=-1)
                    mb_weights = torch.tensor(mb_weights_np, dtype=torch.float32, device=device)
                    mb_loss = -(mb_weights * seq_lp).sum()
                    if kl_beta > 0.0:
                        with _adapter_disabled(model, adapter, adapter_type), torch.no_grad():
                            ref_logits = model(
                                input_ids=mb_ids,
                                attention_mask=mb_attn,
                                use_cache=False,
                            ).logits[:, max_p - 1 : max_p - 1 + max_c, :]
                            ref_lp = (
                                torch.log_softmax(ref_logits.float(), dim=-1)
                                .gather(-1, target_ids.unsqueeze(-1))
                                .squeeze(-1)
                            )
                        r_kl = ref_lp - tok_lp
                        k3_tok = torch.exp(r_kl) - r_kl - 1.0
                        mb_loss = mb_loss + kl_beta * (k3_tok * mb_comp_mask).sum() / float(
                            total_kept_tokens
                        )
                        train_kl_sum += float((k3_tok.detach() * mb_comp_mask).sum().item())
                        train_kl_toks += float(mb_comp_mask.sum().item())
                        del ref_logits, ref_lp, r_kl, k3_tok
                    mb_loss.backward()
                    loss_val += float(mb_loss.detach().item())
                    del (
                        mb_ids,
                        mb_attn,
                        mb_comp_mask,
                        logits_comp,
                        log_probs,
                        tok_lp,
                        seq_lp,
                        mb_loss,
                    )
                    sync_and_free(device)

                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                sync_and_free(device)

            anchor_kl_val: float | None = None
            wall_min = (time.time() - run_t0) / 60.0
            will_stop = step == steps or (max_wall_min is not None and wall_min >= max_wall_min)
            if (kl_every > 0 and step % kl_every == 0) or (will_stop and last_anchor_kl is None):
                anchor_kl_val = _compute_anchor_kl(
                    model=model,
                    adapter=adapter,
                    adapter_type=adapter_type,
                    device=device,
                    anchor_batches=anchor_batches,
                    micro_batch=micro_batch,
                )
                last_anchor_kl = anchor_kl_val
            elif will_stop and kl_every > 0 and step % kl_every != 0:
                anchor_kl_val = _compute_anchor_kl(
                    model=model,
                    adapter=adapter,
                    adapter_type=adapter_type,
                    device=device,
                    anchor_batches=anchor_batches,
                    micro_batch=micro_batch,
                )
                last_anchor_kl = anchor_kl_val

            step_s = time.time() - step_t0
            train_kl_val = (
                train_kl_sum / train_kl_toks if (kl_beta > 0.0 and train_kl_toks > 0.0) else None
            )
            record: dict[str, Any] = {
                "step": step,
                "reward_mean": round(reward_mean, 6),
                "zero_signal_frac": round(zero_signal_frac, 4),
                "n_groups_used": len(kept_groups),
                "loss": round(loss_val, 6),
                "completion_tokens": int(sum(comp_lengths)),
                "step_s": round(step_s, 3),
                "anchor_kl": round(anchor_kl_val, 8) if anchor_kl_val is not None else None,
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
                f"[grpo] step={step}/{steps} reward={reward_mean:.3f} "
                f"zero_sig={zero_signal_frac:.2f} groups={len(kept_groups)} "
                f"loss={loss_val:.4f} s={step_s:.2f}{kl_msg}{vn_msg}",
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
                print(f"[grpo] stopping cleanly at max_wall_min={max_wall_min}", flush=True)
                break

    final_dir = out_root / "final"
    _save_adapter(adapter=adapter, model=model, adapter_type=adapter_type, save_dir=final_dir)
    summary = {
        "task": task.name,
        "model": model_id,
        "adapter_type": adapter_type,
        "device": str(device),
        "dtype": str(dtype),
        "steps_completed": completed_steps,
        "last_anchor_kl": last_anchor_kl,
        "manifest_sha256": manifest["manifest_sha256"] if manifest is not None else None,
        "wall_s": round(time.time() - run_t0, 2),
        "final_dir": str(final_dir),
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"GRPO_OK steps={completed_steps} last_anchor_kl={last_anchor_kl}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run GRPO/DAPO RL on a registered Task plugin")
    parser.add_argument("--task", default="gsm8k")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter-type", choices=("tinylora", "lora"), default="tinylora")
    parser.add_argument("--u", type=int, default=13)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--prompts-per-step", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--kl-every", type=int, default=10)
    parser.add_argument("--kl-beta", type=float, default=0.0)
    parser.add_argument("--lr-decay", choices=("none", "cosine"), default="none")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-wall-min", type=float, default=None)
    parser.add_argument("--out", default="runs/grpo/default")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    run_grpo(
        model_id=args.model,
        task_name=args.task,
        adapter_type=args.adapter_type,
        u=args.u,
        rank=args.rank,
        lr=args.lr,
        steps=args.steps,
        prompts_per_step=args.prompts_per_step,
        group_size=args.group_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        micro_batch=args.micro_batch,
        kl_every=args.kl_every,
        kl_beta=args.kl_beta,
        lr_decay=args.lr_decay,
        save_every=args.save_every,
        seed=args.seed,
        max_wall_min=args.max_wall_min,
        out_dir=args.out,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
