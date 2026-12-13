"""Batched task evaluator for Qwen3 checkpoints on Apple Silicon MPS / CPU."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

from durer.tasks import count_generated_tokens, get_task
from durer.train.device import pick_device_and_dtype, runtime_versions, sync_and_free
from durer.train.splits import select_split_examples, write_split_manifest
from durer.train.tinylora_torch import TinyLoRAModel


def evaluate_task(
    *,
    model_id: str,
    task_name: str = "gsm8k",
    adapter_type: str = "none",
    adapter_path: str | None = None,
    adapter_json: str | None = None,
    split: str = "test",
    limit: int | None = None,
    seed: int = 0,
    legacy_exclude_tail: int = 0,
    batch_size: int = 32,
    max_new_tokens: int | None = None,
    out_dir: str | Path = Path("runs/eval/default"),
    resume: bool = False,
) -> dict[str, Any]:
    """Run batched greedy task evaluation and write `eval.jsonl` + `summary.json`."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    task = get_task(task_name)
    resolved_max_new_tokens = (
        int(max_new_tokens) if max_new_tokens is not None else int(task.max_new_tokens)
    )

    device, dtype = pick_device_and_dtype()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model: Any = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    try:
        model.config.pad_token_id = tok.pad_token_id
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.pad_token_id = tok.pad_token_id

        resolved_adapter = adapter_path
        if adapter_type == "tinylora":
            if adapter_json:
                adapter_dir = out_root / "adapter"
                adapter_dir.mkdir(parents=True, exist_ok=True)
                parsed = json.loads(adapter_json)
                (adapter_dir / "tinylora.json").write_text(
                    json.dumps(parsed, indent=2) + "\n",
                    encoding="utf-8",
                )
                resolved_adapter = str(adapter_dir)
            elif not resolved_adapter:
                raise ValueError(
                    "--adapter or --adapter-json is required for --adapter-type tinylora"
                )
            TinyLoRAModel.load(model, resolved_adapter)
        elif adapter_type == "lora":
            if not resolved_adapter:
                raise ValueError("--adapter is required when --adapter-type lora")
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, resolved_adapter).to(device)
        elif adapter_type != "none":
            raise ValueError(f"Unsupported adapter_type: {adapter_type!r}")

        model.eval()

        manifest: dict[str, Any] | None = None
        if hasattr(task, "split_manifest_and_splits"):
            try:
                manifest, all_splits = task.split_manifest_and_splits(
                    seed=seed, exclude_tail=legacy_exclude_tail
                )
            except TypeError:
                manifest, all_splits = task.split_manifest_and_splits(seed=seed)
            write_split_manifest(manifest, out_root / "split_manifest.json")
        else:
            all_splits = task.splits(seed=seed)

        if split not in all_splits:
            raise ValueError(f"Unknown split {split!r} for task {task.name!r}")
        examples = select_split_examples(all_splits[split], limit=limit, seed=seed)

        eval_path = out_root / "eval.jsonl"
        summary_path = out_root / "summary.json"

        t0 = time.time()
        n_correct = 0
        n_truncated = 0
        total_tokens = 0
        existing_rows: list[dict[str, Any]] = []
        done_idxs: set[int] = set()
        if resume and eval_path.exists():
            with eval_path.open(encoding="utf-8") as rf:
                for line in rf:
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    idx_val = int(item["idx"])
                    if idx_val not in done_idxs:
                        done_idxs.add(idx_val)
                        existing_rows.append(item)
                        n_correct += int(bool(item["correct"]))
                        n_truncated += int(bool(item["truncated"]))
                        total_tokens += int(item["n_tokens"])
            # Rewrite clean deduplicated prefix before appending remaining examples.
            with eval_path.open("w", encoding="utf-8") as wf:
                for item in existing_rows:
                    wf.write(json.dumps(item) + "\n")
            if existing_rows:
                print(
                    f"[eval] resumed {len(existing_rows)}/{len(examples)} completed rows",
                    flush=True,
                )

        pending = [ex for ex in examples if int(ex["idx"]) not in done_idxs]
        mode = "a" if existing_rows else "w"
        resumed_tokens = total_tokens

        with eval_path.open(mode, encoding="utf-8") as fh:
            for start in range(0, len(pending), batch_size):
                batch = pending[start : start + batch_size]
                prompts = [task.render_prompt(ex, tok) for ex in batch]
                enc = tok(prompts, padding=True, return_tensors="pt").to(device)
                prompt_len = int(enc["input_ids"].shape[1])

                with torch.no_grad():
                    gen = model.generate(
                        **enc,
                        max_new_tokens=resolved_max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                    )
                gen_cpu = gen.cpu()
                del enc, gen
                sync_and_free(device)

                for i, ex in enumerate(batch):
                    comp_ids = gen_cpu[i, prompt_len:].tolist()
                    n_tok, truncated = count_generated_tokens(
                        comp_ids,
                        tok.eos_token_id,
                        tok.pad_token_id,
                    )
                    comp_text = tok.decode(comp_ids[:n_tok], skip_special_tokens=True)
                    ref = task.extract_reference(ex)
                    pred = task.extract_prediction(comp_text)
                    correct = task.is_correct(ex, comp_text)

                    n_correct += int(correct)
                    n_truncated += int(truncated)
                    total_tokens += n_tok

                    row = {
                        "idx": ex["idx"],
                        "id": ex.get("id", f"{split}:{ex['idx']}"),
                        "question": ex["question"],
                        "reference": ref,
                        "completion": comp_text,
                        "pred": pred,
                        "correct": correct,
                        "n_tokens": n_tok,
                        "truncated": truncated,
                    }
                    fh.write(json.dumps(row) + "\n")
                fh.flush()

                done = len(existing_rows) + start + len(batch)
                elapsed = max(time.time() - t0, 1e-6)
                new_tokens = total_tokens - resumed_tokens
                print(
                    f"[eval] {done}/{len(examples)} acc={n_correct / done:.4f} "
                    f"tok/s={new_tokens / elapsed:.1f}",
                    flush=True,
                )

        wall_s = time.time() - t0
        n_total = len(examples)
        new_tokens_final = total_tokens - resumed_tokens
        summary = {
            "task": task.name,
            "model": model_id,
            "adapter": {"type": adapter_type, "path": resolved_adapter},
            "device": str(device),
            "dtype": str(dtype),
            "runtime": runtime_versions(),
            "n": n_total,
            "accuracy": n_correct / n_total if n_total else 0.0,
            "wall_s": round(wall_s, 3),
            "tokens_per_s": round(new_tokens_final / max(wall_s, 1e-6), 2),
            "truncated_frac": n_truncated / n_total if n_total else 0.0,
            "split": split,
            "limit": limit,
            "seed": seed,
            "manifest_sha256": manifest["manifest_sha256"] if manifest is not None else None,
            "legacy_exclude_tail": legacy_exclude_tail,
        }
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(
            f"EVAL_OK task={task.name} accuracy={summary['accuracy']:.4f} "
            f"wall_s={summary['wall_s']}"
        )
        return summary
    finally:
        del model
        gc.collect()
        sync_and_free(device)


def evaluate_gsm8k(**kwargs: Any) -> dict[str, Any]:
    """Backward-compatible wrapper around `evaluate_task`."""
    return evaluate_task(**kwargs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Qwen3 on a registered Task plugin")
    parser.add_argument("--task", default="gsm8k")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter-type", choices=("none", "tinylora", "lora"), default="none")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--adapter-json", default=None)
    parser.add_argument("--split", choices=("train", "dev", "test", "anchor"), default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--legacy-exclude-tail", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--out", default="runs/eval/default")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    evaluate_task(
        model_id=args.model,
        task_name=args.task,
        adapter_type=args.adapter_type,
        adapter_path=args.adapter,
        adapter_json=args.adapter_json,
        split=args.split,
        limit=args.limit,
        seed=args.seed,
        legacy_exclude_tail=args.legacy_exclude_tail,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        out_dir=args.out,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
