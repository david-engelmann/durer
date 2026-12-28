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
from durer.train.device import (
    configure_pad_token,
    load_causal_lm,
    pick_device_and_dtype,
    resolve_lora_target_modules,
    runtime_versions,
    sync_and_free,
)
from durer.train.frontier import FrontierSampler
from durer.train.grpo_math import (
    dr_grpo_advantages,
    filter_zero_signal_groups,
    group_advantages,
    pass_at_k_weights,
    token_level_pg_loss_weights,
)
from durer.train.kl import (
    load_parent_adapter,
    measure_anchor_kl,
    prepare_anchor_cache,
    reference_policy,
)
from durer.train.sdpo import build_self_teacher_prompt, sdpo_token_kl_loss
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


# A rollout counts as solved at full reward; graded tasks give partial credit below this.
PASS_REWARD = 1.0 - 1e-6


def should_stop_on_drift_caps(
    anchor_kl: float | None,
    round_tv: float | None,
    stop_on_kl_cap: float | None,
    stop_on_tv_cap: float | None,
) -> tuple[bool, bool, bool]:
    """Evaluate drift early-stop caps.

    Returns `(within_budget, hit_tv_cap, hit_kl_cap)`.
    """
    hit_tv = stop_on_tv_cap is not None and round_tv is not None and round_tv > stop_on_tv_cap
    hit_kl = stop_on_kl_cap is not None and anchor_kl is not None and anchor_kl > stop_on_kl_cap
    within_budget = not hit_tv and not hit_kl
    return (within_budget, hit_tv, hit_kl)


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
        # Save only the trainable adapter, never a loaded parent reference.
        model.save_pretrained(save_dir, selected_adapters=[model.active_adapter])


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


def rft_weights(rewards: np.ndarray, *, pass_at_k: int, soft_reward: bool) -> np.ndarray:
    """Return per-rollout `rft` sample weights; plain `rft` is 1 for a pass and 0 otherwise."""
    weights = pass_at_k_weights(rewards >= PASS_REWARD, pass_at_k)
    if soft_reward:
        # Below half of the worlds right, the query is wrong rather than nearly right.
        partial = (rewards < PASS_REWARD) & (rewards >= 0.55)
        weights = np.where(partial, rewards**2, weights)
    return weights


def _load_teacher(teacher_id: str, *, student: Any, tok: Any, dtype: Any) -> Any:
    from transformers import AutoTokenizer

    teacher_tok = AutoTokenizer.from_pretrained(teacher_id)
    if teacher_tok.get_vocab() != tok.get_vocab():
        raise ValueError(f"Teacher {teacher_id!r} does not share the student's tokenizer")
    teacher: Any = load_causal_lm(teacher_id, dtype=dtype)
    if teacher.config.get_text_config().vocab_size != student.config.get_text_config().vocab_size:
        raise ValueError(f"Teacher {teacher_id!r} does not share the student's output vocabulary")
    teacher.requires_grad_(False)
    return teacher.eval()


def _reverse_kl_sum(student_logits: Any, teacher_logits: Any, mask: Any) -> Any:
    """Sum of per-token KL(student || teacher), one sequence at a time to bound memory."""
    import torch
    from torch.utils.checkpoint import checkpoint

    def one(s_logits: Any, t_logits: Any, row_mask: Any) -> Any:
        logp_s = torch.log_softmax(s_logits.float(), dim=-1)
        logp_t = torch.log_softmax(t_logits.float(), dim=-1)
        return ((logp_s.exp() * (logp_s - logp_t)).sum(dim=-1) * row_mask).sum()

    return torch.stack(
        [
            checkpoint(one, student_logits[i], teacher_logits[i], mask[i], use_reentrant=False)
            for i in range(student_logits.shape[0])
        ]
    ).sum()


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
    rollout_lora_sync: bool = False,
    ppo_epochs: int = 1,
    clip_low: float = 0.8,
    clip_high: float = 1.28,
    adaptive_temp: bool = False,
    sdpo_beta: float = 1.0,
    max_turns: int = 1,
    train_examples_override: list[dict[str, Any]] | None = None,
    reference_adapter: str | Path | None = None,
    split_seed: int | None = None,
    frontier_sampling: bool = False,
    frontier_state: str | Path | None = None,
    rescue_weight: float = 0.0,
    soft_reward: bool = False,
    pass_at_k: int = 1,
    teacher_model: str | None = None,
    distill_lambda: float = 0.0,
    distill_steps: int | None = None,
    stop_on_tv_cap: float | None = None,
    stop_on_kl_cap: float | None = None,
    teacher_repair_url: str | None = None,
    teacher_repair_model: str | None = None,
    gradient_checkpointing: bool = False,
) -> dict[str, Any]:
    """Run on-policy GRPO/DAPO or KL-anchored SFT over a registered Task train split.

    `reference_adapter` (LoRA only) re-anchors the round: the KL penalty and the logged
    anchor KL are taken against base + that adapter (the promoted parent) instead of
    the base. `split_seed` fixes the train/dev/anchor partition independently of `seed`,
    so later rounds never train on rows an earlier round held out (default: `seed`).

    Experiment switches (all off by default, see the roadmap):
    - `frontier_sampling` draws prompts by expected signal `p (1 - p)` (PR-055);
      `frontier_state` starts from an earlier round's pass rates.
    - `rescue_weight` adds the reference answer, at this weight, for prompts where every
      rollout failed (PR-055, `rft` only).
    - `soft_reward` also trains on partly correct rollouts, weighted by reward (PR-054, `rft`
      only, needs a task with graded rewards).
    - `pass_at_k` weights correct rollouts by their marginal pass@k (PR-057, `rft` only).
    - `teacher_model` adds reverse KL to a larger same-tokenizer model on the student's own
      rollouts, at `distill_lambda` falling linearly to zero over `distill_steps` (PR-056).
    """
    if objective != "rft" and (rescue_weight > 0.0 or soft_reward or pass_at_k != 1):
        raise ValueError("rescue_weight, soft_reward and pass_at_k require objective='rft'")
    if not 1 <= pass_at_k <= group_size:
        raise ValueError(f"pass_at_k must be in [1, group_size], got {pass_at_k}")
    if teacher_model is not None and (objective == "sft" or distill_lambda <= 0.0):
        raise ValueError("teacher_model needs an on-policy objective and distill_lambda > 0")
    if reference_adapter is not None and adapter_type != "lora":
        raise ValueError("reference_adapter requires adapter_type='lora'")
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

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

    valid_objectives = {"grpo", "sft", "rft", "cispo", "gspo", "dr_grpo", "sdpo"}
    if objective not in valid_objectives:
        raise ValueError(f"Unsupported objective: {objective!r}")
    if ppo_epochs < 1:
        raise ValueError(f"ppo_epochs must be >= 1, got {ppo_epochs}")
    if not (0.0 < clip_low <= 1.0 <= clip_high):
        raise ValueError(f"Invalid clip bounds: clip_low={clip_low}, clip_high={clip_high}")

    task = get_task(task_name)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    metrics_path = out_root / "metrics.jsonl"

    ckpt = _find_latest_step_checkpoint(out_root) if resume else None
    start_step = (ckpt[0] + 1) if ckpt is not None else 1

    partition_seed = seed if split_seed is None else split_seed
    torch.manual_seed(seed)
    py_rng = random.Random(seed + start_step if ckpt is not None else seed)
    device, dtype = pick_device_and_dtype()

    tok = AutoTokenizer.from_pretrained(model_id)
    model: Any = load_causal_lm(model_id, dtype=dtype, device=device)
    adapter: Any = None
    optimizer: Any = None
    scheduler: Any = None
    anchor_batches: list[dict[str, Any]] = []
    parent_adapter_name: str | None = None
    teacher: Any = None
    distill_horizon = max(int(distill_steps if distill_steps is not None else steps), 1)
    try:
        pad_id = configure_pad_token(model, tok)
        if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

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
                lora_kwargs: dict[str, Any] = {
                    "r": rank,
                    "lora_alpha": 2 * rank,
                    "lora_dropout": 0.0,
                    "target_modules": resolve_lora_target_modules(model, DEFAULT_TINYLORA_TARGETS),
                    "task_type": "CAUSAL_LM",
                }
                try:
                    lora_cfg = LoraConfig(
                        **lora_kwargs,
                        exclude_modules=r".*(vision|visual|multi_modal_projector|mm_projector).*",
                    )
                except TypeError:  # older peft releases lack exclude_modules
                    lora_cfg = LoraConfig(**lora_kwargs)
                model = get_peft_model(model, lora_cfg).to(device)
            adapter = model
            named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            trainable_params = [p for _, p in named_trainable]
            n_train = sum(p.numel() for p in trainable_params)
            print(f"[lora] attached r={rank}, trainable_params={n_train:,}", flush=True)
            if reference_adapter is not None:
                parent_adapter_name = load_parent_adapter(model, reference_adapter)
                model.to(device)
                print(f"[lora] reference policy = base + {reference_adapter}", flush=True)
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
            manifest, all_splits = task.split_manifest_and_splits(seed=partition_seed)
            write_split_manifest(manifest, out_root / "split_manifest.json")
        else:
            all_splits = task.splits(seed=partition_seed)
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

        if teacher_model is not None:
            teacher = _load_teacher(teacher_model, student=model, tok=tok, dtype=dtype).to(device)
        teacher_repair_client = None
        if teacher_repair_url and teacher_repair_model:
            from durer.train.rollout_backend import AsyncOpenAIRolloutClient
            from durer.train.teacher_repair import propose_verified_minimal_repair

            teacher_repair_client = AsyncOpenAIRolloutClient(
                teacher_repair_url, disable_thinking=True
            )
        else:
            propose_verified_minimal_repair = None
        sampler = FrontierSampler(train_examples) if frontier_sampling else None
        sampler_path = out_root / "frontier_state.json"
        if sampler is not None:
            start_state = sampler_path if ckpt is not None else frontier_state
            if start_state is not None and Path(start_state).is_file():
                sampler.load(start_state)

        run_t0 = time.time()
        current_temp = float(temperature)
        active_rollout_lora: str | None = None
        last_anchor_kl: float | None = None
        last_max_logit_shift: float | None = None
        last_round_tv: float | None = None
        last_tv_vs_base: float | None = None
        stopped_early_tv_cap = False
        stopped_early_kl_cap = False
        best_in_budget_step: int | None = None
        best_in_budget_kl: float | None = None
        best_in_budget_tv: float | None = None
        best_in_budget_dir: str | None = None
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
                if prev.get("round_tv") is not None:
                    last_round_tv = float(prev["round_tv"])
                if prev.get("tv_vs_base") is not None:
                    last_tv_vs_base = float(prev["tv_vs_base"])

        with metrics_path.open(metrics_mode, encoding="utf-8") as mf:
            for step in range(start_step, steps + 1):
                step_t0 = time.time()
                model.eval()

                prompt_ids_list: list[list[int]] = []
                comp_ids_list: list[list[int]] = []
                comp_lengths: list[int] = []
                kept_advs: list[float] = []
                sdpo_teacher_prompts: list[list[int] | None] = []
                kept_group_count = 0
                distill_now = (
                    distill_lambda * max(0.0, 1.0 - (step - 1) / distill_horizon)
                    if teacher is not None
                    else 0.0
                )
                rounds_used = 1
                min_update_groups = 1
                rescued = 0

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
                        prompt_batch = (
                            sampler.sample(py_rng, prompts_per_step)
                            if sampler is not None
                            else py_rng.sample(
                                train_examples, min(prompts_per_step, len(train_examples))
                            )
                        )
                        if max_turns > 1:
                            from durer.train.multiturn import generate_multiturn_rollout_groups

                            def _turn1(
                                batch_ex: list[dict[str, Any]],
                                *,
                                _model: Any = model,
                                _temp: float = current_temp,
                                _lora: str | None = active_rollout_lora,
                            ) -> tuple[list[list[int]], list[list[int]], list[int], list[float]]:
                                if rollout_client is not None:
                                    return generate_rollout_groups_via_backend(
                                        backend=rollout_client,
                                        model_id=model_id,
                                        tok=tok,
                                        task=task,
                                        prompt_batch=batch_ex,
                                        group_size=group_size,
                                        max_new_tokens=max_new_tokens,
                                        temperature=_temp,
                                        active_model_name=_lora,
                                    )
                                return _generate_rollout_groups(
                                    model=_model,
                                    tok=tok,
                                    task=task,
                                    prompt_batch=batch_ex,
                                    group_size=group_size,
                                    rollout_batch_size=rollout_batch_size,
                                    max_new_tokens=max_new_tokens,
                                    temperature=_temp,
                                    pad_id=pad_id,
                                    device=device,
                                )

                            def _repair(
                                r_prompts: list[str],
                                *,
                                _model: Any = model,
                                _temp: float = current_temp,
                                _lora: str | None = active_rollout_lora,
                            ) -> tuple[list[list[int]], list[list[int]], list[int]]:
                                rp_ids = [_encode_ids(tok, p) for p in r_prompts]
                                if rollout_client is not None:
                                    texts = rollout_client.generate_batch(
                                        r_prompts,
                                        model=_lora or model_id,
                                        n=1,
                                        max_tokens=max_new_tokens,
                                        temperature=_temp,
                                    )
                                    rc_ids = [
                                        _encode_ids(tok, g[0], add_special_tokens=False)
                                        for g in texts
                                    ]
                                    return rp_ids, rc_ids, [len(c) for c in rc_ids]
                                rc_out: list[list[int]] = []
                                rl_out: list[int] = []
                                chunk = max(1, int(rollout_batch_size))
                                for c0 in range(0, len(rp_ids), chunk):
                                    sub = rp_ids[c0 : c0 + chunk]
                                    mp = max(len(x) for x in sub)
                                    inp = torch.full(
                                        (len(sub), mp), pad_id, dtype=torch.long, device=device
                                    )
                                    attn = torch.zeros(
                                        (len(sub), mp), dtype=torch.long, device=device
                                    )
                                    for rj, p_l in enumerate(sub):
                                        inp[rj, mp - len(p_l) :] = torch.tensor(
                                            p_l, dtype=torch.long, device=device
                                        )
                                        attn[rj, mp - len(p_l) :] = 1
                                    with torch.no_grad():
                                        gen_r = _model.generate(
                                            input_ids=inp,
                                            attention_mask=attn,
                                            max_new_tokens=max_new_tokens,
                                            do_sample=True,
                                            temperature=_temp,
                                            use_cache=True,
                                        )
                                    gcpu = gen_r.cpu()
                                    del inp, attn, gen_r
                                    sync_and_free(device)
                                    for rj in range(len(sub)):
                                        raw_c = gcpu[rj, mp:].tolist()
                                        nt, _ = count_generated_tokens(
                                            raw_c, tok.eos_token_id, tok.pad_token_id
                                        )
                                        rc_out.append(raw_c[:nt])
                                        rl_out.append(nt)
                                return rp_ids, rc_out, rl_out

                            b_prompts, b_comps, b_lengths, b_rewards = (
                                generate_multiturn_rollout_groups(
                                    turn1_fn=_turn1,
                                    repair_fn=_repair,
                                    tok=tok,
                                    task=task,
                                    prompt_batch=prompt_batch,
                                    group_size=group_size,
                                    max_turns=max_turns,
                                )
                            )
                        elif rollout_client is not None:
                            b_prompts, b_comps, b_lengths, b_rewards = (
                                generate_rollout_groups_via_backend(
                                    backend=rollout_client,
                                    model_id=model_id,
                                    tok=tok,
                                    task=task,
                                    prompt_batch=prompt_batch,
                                    group_size=group_size,
                                    max_new_tokens=max_new_tokens,
                                    temperature=current_temp,
                                    active_model_name=active_rollout_lora,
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
                                temperature=current_temp,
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
                        if sampler is not None:
                            for ex, grp in zip(prompt_batch, rewards_by_group, strict=True):
                                sampler.record(
                                    ex, passed=int((grp >= PASS_REWARD).sum()), total=len(grp)
                                )
                        kept_local = set(filter_zero_signal_groups(rewards_by_group))
                        for g_idx, group_rewards in enumerate(rewards_by_group):
                            base_offset = g_idx * group_size
                            if objective == "rft":
                                weights = rft_weights(
                                    group_rewards, pass_at_k=pass_at_k, soft_reward=soft_reward
                                )
                                if g_idx not in kept_local:
                                    weights[:] = 0.0
                                added_any = False
                                for local_i in range(group_size):
                                    seq_i = base_offset + local_i
                                    # With a teacher, unrewarded rollouts still carry the
                                    # distillation term, at zero reward weight.
                                    if b_lengths[seq_i] > 0 and (
                                        weights[local_i] > 0.0 or distill_now > 0.0
                                    ):
                                        prompt_ids_list.append(b_prompts[seq_i])
                                        comp_ids_list.append(b_comps[seq_i])
                                        comp_lengths.append(b_lengths[seq_i])
                                        kept_advs.append(float(weights[local_i]))
                                        added_any = added_any or weights[local_i] > 0.0
                                if rescue_weight > 0.0 and not (group_rewards >= PASS_REWARD).any():
                                    c_ids = _encode_ids(
                                        tok,
                                        str(prompt_batch[g_idx]["answer"])
                                        + (getattr(tok, "eos_token", None) or ""),
                                        add_special_tokens=False,
                                    )[:max_new_tokens]
                                    if c_ids:
                                        prompt_ids_list.append(b_prompts[base_offset])
                                        comp_ids_list.append(c_ids)
                                        comp_lengths.append(len(c_ids))
                                        kept_advs.append(float(rescue_weight))
                                        # Not counted as a kept group: rescue adds to the
                                        # on-policy signal, it must not replace any.
                                        rescued += 1
                                if added_any:
                                    kept_group_count += 1
                            elif objective == "sdpo":
                                ex_item = prompt_batch[g_idx]
                                comp_texts = [
                                    tok.decode(b_comps[base_offset + j], skip_special_tokens=True)
                                    for j in range(group_size)
                                ]
                                sibling_ok = next(
                                    (
                                        comp_texts[j]
                                        for j in range(group_size)
                                        if group_rewards[j] >= PASS_REWARD
                                    ),
                                    None,
                                )
                                fb_fn = getattr(task, "feedback", None)
                                if (
                                    sibling_ok is None
                                    and teacher_repair_client is not None
                                    and propose_verified_minimal_repair is not None
                                    and teacher_repair_model is not None
                                    and comp_texts
                                ):
                                    seed_fb = (
                                        fb_fn(ex_item, comp_texts[0]) if callable(fb_fn) else None
                                    )
                                    repaired = propose_verified_minimal_repair(
                                        teacher_repair_client,
                                        task,
                                        ex_item,
                                        failed_completion=comp_texts[0],
                                        feedback_text=seed_fb,
                                        teacher_model=teacher_repair_model,
                                        max_tokens=max_new_tokens,
                                    )
                                    if repaired is not None:
                                        sibling_ok = repaired
                                        rescued += 1
                                added_any = False
                                for local_i in range(group_size):
                                    seq_i = base_offset + local_i
                                    if b_lengths[seq_i] <= 0:
                                        continue
                                    if group_rewards[local_i] >= PASS_REWARD:
                                        prompt_ids_list.append(b_prompts[seq_i])
                                        comp_ids_list.append(b_comps[seq_i])
                                        comp_lengths.append(b_lengths[seq_i])
                                        kept_advs.append(1.0)
                                        sdpo_teacher_prompts.append(None)
                                        added_any = True
                                    else:
                                        fb_txt = (
                                            fb_fn(ex_item, comp_texts[local_i])
                                            if callable(fb_fn)
                                            else None
                                        )
                                        if fb_txt or sibling_ok:
                                            t_prompt = build_self_teacher_prompt(
                                                tok,
                                                task,
                                                ex_item,
                                                failed_completion=comp_texts[local_i],
                                                feedback_text=fb_txt,
                                                sibling_solution=sibling_ok,
                                            )
                                            prompt_ids_list.append(b_prompts[seq_i])
                                            comp_ids_list.append(b_comps[seq_i])
                                            comp_lengths.append(b_lengths[seq_i])
                                            kept_advs.append(0.0)
                                            sdpo_teacher_prompts.append(t_prompt)
                                            added_any = True
                                if added_any:
                                    kept_group_count += 1
                            elif g_idx not in kept_local:
                                continue
                            else:
                                adv = (
                                    dr_grpo_advantages(group_rewards)
                                    if objective == "dr_grpo"
                                    else group_advantages(group_rewards)
                                )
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
                distill_kl_sum = 0.0
                kept_seq_indices = list(range(len(prompt_ids_list)))
                total_kept_tokens = sum(comp_lengths)

                if (
                    (kept_group_count >= min_update_groups or distill_now > 0.0)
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

                    # Weighted token count; equals the plain count when every weight is 1.
                    weighted_tokens = float(
                        sum(w * n for w, n in zip(kept_advs, comp_lengths, strict=True))
                    )
                    uses_old_lp = objective in {"cispo", "gspo", "dr_grpo"} or (
                        objective == "grpo" and ppo_epochs > 1
                    )
                    effective_epochs = (
                        int(ppo_epochs) if objective in {"cispo", "gspo", "dr_grpo", "grpo"} else 1
                    )
                    old_tok_lps: dict[int, Any] = {}
                    if uses_old_lp:
                        model.eval()
                        with torch.no_grad():
                            for seq_idx in kept_seq_indices:
                                p_row = prompt_ids_list[seq_idx]
                                c_row = comp_ids_list[seq_idx]
                                if not c_row:
                                    continue
                                ids_t = torch.tensor(
                                    [p_row + c_row], dtype=torch.long, device=device
                                )
                                attn_t = torch.ones_like(ids_t)
                                p_k = len(p_row)
                                n_k = len(c_row)
                                lg = model(
                                    input_ids=ids_t,
                                    attention_mask=attn_t,
                                    use_cache=False,
                                ).logits[:, p_k - 1 : p_k - 1 + n_k, :]
                                tgt = ids_t[:, p_k : p_k + n_k]
                                lp_one = -F.cross_entropy(
                                    lg.float().reshape(-1, lg.shape[-1]),
                                    tgt.reshape(-1),
                                    reduction="none",
                                ).detach()
                                old_tok_lps[seq_idx] = lp_one
                                del ids_t, attn_t, lg, tgt

                    model.train()
                    n_kept_seqs = float(max(len(kept_seq_indices), 1))
                    for _epoch in range(effective_epochs):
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
                                mb_w = torch.tensor(
                                    [kept_advs[i] for i in mb_seq_idxs],
                                    dtype=torch.float32,
                                    device=device,
                                ).unsqueeze(-1)
                                mb_loss = (nll_tok * mb_comp_mask * mb_w).sum() / max(
                                    weighted_tokens, 1e-6
                                )
                            elif objective == "sdpo":
                                mb_w = torch.tensor(
                                    [kept_advs[i] for i in mb_seq_idxs],
                                    dtype=torch.float32,
                                    device=device,
                                ).unsqueeze(-1)
                                pos_denom = max(weighted_tokens, float(total_kept_tokens), 1.0)
                                mb_loss = (nll_tok * mb_comp_mask * mb_w).sum() / pos_denom
                                if sdpo_beta > 0.0 and sdpo_teacher_prompts:
                                    sdpo_losses = []
                                    for row_j, seq_idx in enumerate(mb_seq_idxs):
                                        if seq_idx >= len(sdpo_teacher_prompts):
                                            continue
                                        t_prompt = sdpo_teacher_prompts[seq_idx]
                                        c_row = comp_ids_list[seq_idx]
                                        if t_prompt is None or not c_row:
                                            continue
                                        t_len = len(t_prompt)
                                        n_k = len(c_row)
                                        t_ids = torch.tensor(
                                            [t_prompt + c_row], dtype=torch.long, device=device
                                        )
                                        t_attn = torch.ones_like(t_ids)
                                        with torch.no_grad():
                                            t_lg = model(
                                                input_ids=t_ids,
                                                attention_mask=t_attn,
                                                use_cache=False,
                                            ).logits[:, t_len - 1 : t_len - 1 + n_k, :]
                                        sdpo_losses.append(
                                            sdpo_token_kl_loss(
                                                logits_comp[row_j : row_j + 1, :n_k, :],
                                                t_lg,
                                                mb_comp_mask[row_j : row_j + 1, :n_k],
                                            )
                                        )
                                        del t_ids, t_attn, t_lg
                                    if sdpo_losses:
                                        mb_loss = mb_loss + float(sdpo_beta) * (
                                            torch.stack(sdpo_losses).sum() / n_kept_seqs
                                        )
                            elif objective in {"cispo", "gspo", "dr_grpo"}:
                                mb_old = torch.zeros_like(tok_lp)
                                for row_j, seq_idx in enumerate(mb_seq_idxs):
                                    old_row = old_tok_lps.get(seq_idx)
                                    if old_row is not None:
                                        mb_old[row_j, : old_row.shape[0]] = old_row
                                mb_adv = torch.tensor(
                                    [kept_advs[i] for i in mb_seq_idxs],
                                    dtype=torch.float32,
                                    device=device,
                                )
                                log_ratio = (tok_lp - mb_old).clamp(-20.0, 20.0)
                                if objective == "cispo":
                                    is_w = torch.clamp(
                                        torch.exp(log_ratio), clip_low, clip_high
                                    ).detach()
                                    mb_loss = -(
                                        is_w * mb_adv.unsqueeze(-1) * tok_lp * mb_comp_mask
                                    ).sum() / float(max(total_kept_tokens, 1))
                                elif objective == "gspo":
                                    lengths_t = mb_comp_mask.sum(dim=-1).clamp_min(1.0)
                                    seq_lr = (log_ratio * mb_comp_mask).sum(dim=-1) / lengths_t
                                    s_ratio = torch.exp(seq_lr.clamp(-20.0, 20.0))
                                    unclipped = s_ratio * mb_adv
                                    clipped = torch.clamp(s_ratio, clip_low, clip_high) * mb_adv
                                    mb_loss = -torch.minimum(unclipped, clipped).sum() / n_kept_seqs
                                else:
                                    ratio = torch.exp(log_ratio)
                                    adv_t = mb_adv.unsqueeze(-1)
                                    unclipped = ratio * adv_t
                                    clipped = torch.clamp(ratio, clip_low, clip_high) * adv_t
                                    mb_loss = -(
                                        torch.minimum(unclipped, clipped) * mb_comp_mask
                                    ).sum() / float(max(total_kept_tokens, 1))
                            else:
                                seq_lp = (tok_lp * mb_comp_mask).sum(dim=-1)
                                mb_weights = torch.tensor(
                                    mb_weights_np, dtype=torch.float32, device=device
                                )
                                mb_loss = -(mb_weights * seq_lp).sum()
                                del seq_lp, mb_weights

                            if kl_beta > 0.0:
                                with (
                                    reference_policy(
                                        model, adapter, adapter_type, parent_adapter_name
                                    ),
                                    torch.no_grad(),
                                ):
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

                            if distill_now > 0.0:
                                with torch.no_grad():
                                    teacher_logits = teacher(
                                        input_ids=mb_ids,
                                        attention_mask=mb_attn,
                                        use_cache=False,
                                        logits_to_keep=max_c + 1,
                                    ).logits[:, :-1, :]
                                rkl_sum = _reverse_kl_sum(logits_comp, teacher_logits, mb_comp_mask)
                                mb_loss = mb_loss + distill_now * rkl_sum / float(total_kept_tokens)
                                distill_kl_sum += float(rkl_sum.detach().item())
                                del teacher_logits, rkl_sum

                            mb_loss.backward()
                            loss_val += float(mb_loss.detach().item()) / float(effective_epochs)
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
                        optimizer.zero_grad(set_to_none=True)
                        sync_and_free(device)

                    if scheduler is not None:
                        scheduler.step()
                    old_tok_lps.clear()

                anchor_kl_val: float | None = None
                max_logit_shift_val: float | None = None
                round_tv_val: float | None = None
                tv_vs_base_val: float | None = None
                kl_vs_base_val: float | None = None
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
                        parent_adapter_name=parent_adapter_name,
                    )
                    anchor_kl_val = kl_stats["anchor_kl"]
                    max_logit_shift_val = kl_stats["max_logit_shift"]
                    round_tv_val = float(kl_stats.get("tv_vs_parent", kl_stats["tv_vs_base"]))
                    tv_vs_base_val = float(kl_stats["tv_vs_base"])
                    kl_vs_base_val = float(kl_stats["kl_vs_base"])
                    last_anchor_kl = anchor_kl_val
                    last_max_logit_shift = max_logit_shift_val
                    last_round_tv = round_tv_val
                    last_tv_vs_base = tv_vs_base_val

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
                    "round_tv": round(round_tv_val, 8) if round_tv_val is not None else None,
                    "tv_vs_base": round(tv_vs_base_val, 8) if tv_vs_base_val is not None else None,
                    "kl_vs_base": round(kl_vs_base_val, 8) if kl_vs_base_val is not None else None,
                    "max_logit_shift": (
                        round(max_logit_shift_val, 6) if max_logit_shift_val is not None else None
                    ),
                    "train_kl": round(train_kl_val, 8) if train_kl_val is not None else None,
                    "temperature": round(current_temp, 4),
                }
                if rescue_weight > 0.0:
                    record["rescued"] = rescued
                if teacher is not None:
                    record["distill_kl"] = round(distill_kl_sum / max(total_kept_tokens, 1), 8)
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

                if adaptive_temp:
                    if zero_signal_frac > 0.70:
                        current_temp = min(1.35, current_temp + 0.10)
                    elif zero_signal_frac < 0.35:
                        current_temp = max(float(temperature), current_temp - 0.05)

                if (
                    rollout_client is not None
                    and rollout_lora_sync
                    and adapter_type == "lora"
                    and step < steps
                ):
                    sync_dir = out_root / "_rollout_sync" / f"step_{step:04d}"
                    _save_adapter(
                        adapter=adapter,
                        model=model,
                        adapter_type=adapter_type,
                        save_dir=sync_dir,
                    )
                    new_name = f"durer_step_{step:04d}"
                    rollout_client.load_lora_adapter(new_name, sync_dir)
                    if active_rollout_lora is not None:
                        rollout_client.unload_lora_adapter(active_rollout_lora)
                    active_rollout_lora = new_name

                if sampler is not None:
                    sampler.save(sampler_path)
                if save_every > 0 and step % save_every == 0:
                    _save_adapter(
                        adapter=adapter,
                        model=model,
                        adapter_type=adapter_type,
                        save_dir=out_root / f"step_{step:04d}",
                    )

                within_budget, hit_tv_cap, hit_kl_cap = should_stop_on_drift_caps(
                    anchor_kl_val,
                    round_tv_val,
                    stop_on_kl_cap,
                    stop_on_tv_cap,
                )
                if (
                    anchor_kl_val is not None
                    and within_budget
                    and (stop_on_kl_cap is not None or stop_on_tv_cap is not None)
                ):
                    bib_dir = out_root / "best_in_budget"
                    _save_adapter(
                        adapter=adapter,
                        model=model,
                        adapter_type=adapter_type,
                        save_dir=bib_dir,
                    )
                    best_in_budget_step = step
                    best_in_budget_kl = round(anchor_kl_val, 8)
                    best_in_budget_tv = (
                        round(round_tv_val, 8) if round_tv_val is not None else None
                    )
                    best_in_budget_dir = str(bib_dir)

                if hit_tv_cap:
                    stopped_early_tv_cap = True
                    print(
                        f"[{objective}] stopping early at step={step}: "
                        f"round_tv={round_tv_val:.6f} > stop_on_tv_cap={stop_on_tv_cap:.6f}",
                        flush=True,
                    )
                    break

                if hit_kl_cap:
                    stopped_early_kl_cap = True
                    print(
                        f"[{objective}] stopping early at step={step}: "
                        f"anchor_kl={anchor_kl_val:.6f} > stop_on_kl_cap={stop_on_kl_cap:.6f}",
                        flush=True,
                    )
                    break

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
            "last_round_tv": last_round_tv,
            "last_tv_vs_base": last_tv_vs_base,
            "stopped_early_tv_cap": stopped_early_tv_cap,
            "stopped_early_kl_cap": stopped_early_kl_cap,
            "best_in_budget_step": best_in_budget_step,
            "best_in_budget_kl": best_in_budget_kl,
            "best_in_budget_tv": best_in_budget_tv,
            "best_in_budget_dir": best_in_budget_dir,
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
        del model, adapter, optimizer, scheduler, anchor_batches, teacher
        gc.collect()
        sync_and_free(device)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run GRPO/DAPO RL on a registered Task plugin")
    parser.add_argument("--task", default="gsm8k")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter-type", choices=("tinylora", "lora"), default="tinylora")
    parser.add_argument(
        "--init-adapter",
        default=None,
        help="Optional parent adapter directory to warm-start from",
    )
    parser.add_argument(
        "--objective",
        choices=("grpo", "sft", "rft", "cispo", "gspo", "dr_grpo", "sdpo"),
        default="grpo",
    )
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
    parser.add_argument("--rollout-lora-sync", action="store_true")
    parser.add_argument("--ppo-epochs", type=int, default=1)
    parser.add_argument("--clip-low", type=float, default=0.8)
    parser.add_argument("--clip-high", type=float, default=1.28)
    parser.add_argument("--adaptive-temp", action="store_true")
    parser.add_argument("--sdpo-beta", type=float, default=1.0)
    parser.add_argument("--max-turns", type=int, default=1)
    parser.add_argument(
        "--stop-on-tv-cap",
        type=float,
        default=None,
        help="Optional measured round TV cap for early stopping (PR-080)",
    )
    parser.add_argument(
        "--stop-on-kl-cap",
        type=float,
        default=None,
        help="Optional measured anchor KL cap for early stopping and best_in_budget snapshots",
    )
    parser.add_argument(
        "--teacher-repair-url",
        default=None,
        help="Optional OpenAI/vLLM URL for PR-086 reward-gated minimal-repair teacher",
    )
    parser.add_argument(
        "--teacher-repair-model",
        default=None,
        help="Model name on --teacher-repair-url for PR-086 minimal repairs",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing to fit larger checkpoints in 24 GB VRAM",
    )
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
        init_adapter=args.init_adapter,
        rollout_backend_url=args.rollout_backend_url,
        rollout_concurrency=args.rollout_concurrency,
        rollout_lora_sync=args.rollout_lora_sync,
        ppo_epochs=args.ppo_epochs,
        clip_low=args.clip_low,
        clip_high=args.clip_high,
        adaptive_temp=args.adaptive_temp,
        sdpo_beta=args.sdpo_beta,
        max_turns=args.max_turns,
        stop_on_tv_cap=args.stop_on_tv_cap,
        stop_on_kl_cap=args.stop_on_kl_cap,
        teacher_repair_url=args.teacher_repair_url,
        teacher_repair_model=args.teacher_repair_model,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
