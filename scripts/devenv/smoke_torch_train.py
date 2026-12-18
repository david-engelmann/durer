#!/usr/bin/env python3
"""Torch + MPS smoke test for Durer dev env.

Loads a causal LM in bfloat16 on MPS, generates, scores log-probs of a fixed
answer, runs 3 LoRA SFT steps, saves and reloads the adapter, and checks logits.
Exits non-zero on any failure.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

QUESTION = (
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many "
    "clips in May. How many clips did Natalia sell altogether in April and May?"
)
ANSWER = "In May she sold 48 / 2 = 24 clips. Altogether she sold 48 + 24 = 72 clips.\n#### 72"


def mem_gb(torch) -> float:
    return torch.mps.driver_allocated_memory() / 1e9


def chat_prompt(tok, question: str) -> str:
    msgs = [{"role": "user", "content": question}]
    try:
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--out", default=None, help="adapter dir (default runs/smoke_lora/<name>)")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.backends.mps.is_available():
        print("FAIL: MPS not available", file=sys.stderr)
        return 1
    dev = torch.device("mps")
    dtype = torch.bfloat16
    out = Path(args.out or f"runs/smoke_lora/{args.model.split('/')[-1]}")
    torch.manual_seed(0)
    peak = 0.0

    # 1. load
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(dev)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    p0 = next(model.parameters())
    print(
        f"[load] model={args.model} params={n_params:,} dtype={p0.dtype} device={p0.device} "
        f"load_s={time.time() - t0:.2f}"
    )
    peak = max(peak, mem_gb(torch))

    # 2. generate
    prompt = chat_prompt(tok, QUESTION)
    enc = tok(prompt, return_tensors="pt").to(dev)
    t0 = time.time()
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=64, do_sample=False)
    new = gen[0, enc["input_ids"].shape[1] :]
    gen_s = time.time() - t0
    print(f"[generate] new_tokens={new.numel()} s={gen_s:.2f} tok_per_s={new.numel() / gen_s:.1f}")
    print("[generate] text:", repr(tok.decode(new, skip_special_tokens=True)))
    peak = max(peak, mem_gb(torch))

    # 3. log-probs of fixed answer
    p_ids = tok(prompt, return_tensors="pt")["input_ids"]
    a_ids = tok(ANSWER, add_special_tokens=False, return_tensors="pt")["input_ids"]
    ids = torch.cat([p_ids, a_ids], dim=1).to(dev)
    with torch.no_grad():
        logits = model(input_ids=ids).logits.float()
    lp = torch.log_softmax(logits[0, :-1], dim=-1)
    tgt = ids[0, 1:]
    tok_lp = lp.gather(-1, tgt[:, None])[:, 0][p_ids.shape[1] - 1 :]
    print(
        f"[logprob] answer_tokens={tok_lp.numel()} sum={tok_lp.sum().item():.4f} "
        f"mean={tok_lp.mean().item():.4f}"
    )
    print("[logprob] first8:", [round(x, 4) for x in tok_lp[:8].tolist()])
    peak = max(peak, mem_gb(torch))

    # 4. LoRA SFT steps
    cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[lora] trainable_params={trainable:,} ({100 * trainable / n_params:.4f}%)")
    labels = ids.clone()
    labels[0, : p_ids.shape[1]] = -100
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    model.train()
    losses = []
    for step in range(1, args.steps + 1):
        t0 = time.time()
        loss = model(input_ids=ids, labels=labels).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.mps.synchronize()
        dt = time.time() - t0
        peak = max(peak, mem_gb(torch))
        losses.append(loss.item())
        print(
            f"[train] step={step} loss={loss.item():.4f} s_per_step={dt:.3f} "
            f"mps_driver_mem_gb={mem_gb(torch):.2f}"
        )
    print(f"[train] peak_mps_driver_mem_gb={peak:.2f}")
    if not all(b < a for a, b in zip(losses, losses[1:], strict=False)):
        print(f"FAIL: loss did not decrease monotonically: {losses}", file=sys.stderr)
        return 1

    # 5. save, reload, compare logits
    model.eval()
    probe = tok("The answer is 72.", return_tensors="pt")["input_ids"].to(dev)
    with torch.no_grad():
        ref = model(input_ids=probe).logits.float().cpu()
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    print(f"[save] adapter -> {out}")
    del model, opt
    torch.mps.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(dev)
    re = PeftModel.from_pretrained(base, out).to(dev)
    re.eval()
    with torch.no_grad():
        got = re(input_ids=probe).logits.float().cpu()
    max_diff = (ref - got).abs().max().item()
    identical = torch.equal(ref, got)
    print(f"[reload] identical={identical} max_abs_diff={max_diff:.3e}")
    if not identical:
        print("FAIL: reloaded adapter logits differ", file=sys.stderr)
        return 1
    print("SMOKE_OK")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        print(f"FAIL: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
