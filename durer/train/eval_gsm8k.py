"""Batched task evaluator for Qwen3 checkpoints on Apple Silicon MPS / CPU."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

from durer.tasks import count_generated_tokens, decode_final_completion, get_task
from durer.train.device import (
    configure_pad_token,
    load_causal_lm,
    pick_device_and_dtype,
    runtime_versions,
    sync_and_free,
)
from durer.train.splits import (
    select_split_examples,
    select_split_slice,
    write_split_manifest,
)
from durer.train.tinylora_torch import TinyLoRAModel


def execution_vote(task: Any, example: dict[str, Any], texts: list[str]) -> tuple[int, float]:
    """Return the first answer in the largest same-result cluster, and that cluster's share.

    Answers that do not run are not counted as votes. If none runs, the first answer is
    returned with agreement 0, so a caller can abstain.
    """
    clusters: dict[Any, list[int]] = {}
    for i, text in enumerate(texts):
        key = task.execution_key(example, text)
        if key is not None:
            clusters.setdefault(key, []).append(i)
    if not clusters:
        return 0, 0.0
    best = max(clusters.values(), key=len)
    return best[0], len(best) / len(texts)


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
    test_slice: int | None = None,
    split_seed: int | None = None,
    vote_n: int = 1,
    vote_temperature: float = 0.8,
    repair_turns: int = 0,
) -> dict[str, Any]:
    """Run batched greedy task evaluation and write `eval.jsonl` + `summary.json`.

    `test_slice` reads single-use slice `test_slice` (size `limit`) of the test pool
    instead of a seeded subsample, so each gate decision sees rows no earlier one saw.
    `split_seed` fixes the split partition independently of the subsample `seed`.

    `vote_n > 1` samples that many answers per row, runs each one, and scores the answer
    whose result most samples agree on (PR-057). The task must provide `execution_key`.
    """
    if vote_n > 1 and not hasattr(get_task(task_name), "execution_key"):
        raise ValueError(f"Task {task_name!r} has no execution_key, so it cannot vote")
    import torch
    from transformers import AutoTokenizer

    task = get_task(task_name)
    partition_seed = seed if split_seed is None else split_seed
    resolved_max_new_tokens = (
        int(max_new_tokens) if max_new_tokens is not None else int(task.max_new_tokens)
    )

    device, dtype = pick_device_and_dtype()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(model_id)
    model: Any = load_causal_lm(model_id, dtype=dtype, device=device)
    try:
        configure_pad_token(model, tok)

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
        torch.manual_seed(seed)  # only voting samples; greedy decoding is unaffected

        manifest: dict[str, Any] | None = None
        if hasattr(task, "split_manifest_and_splits"):
            try:
                manifest, all_splits = task.split_manifest_and_splits(
                    seed=partition_seed, exclude_tail=legacy_exclude_tail
                )
            except TypeError:
                manifest, all_splits = task.split_manifest_and_splits(seed=partition_seed)
            write_split_manifest(manifest, out_root / "split_manifest.json")
        else:
            all_splits = task.splits(seed=partition_seed)

        if split not in all_splits:
            raise ValueError(f"Unknown split {split!r} for task {task.name!r}")
        if test_slice is not None:
            if split != "test" or limit is None:
                raise ValueError("test_slice requires split='test' and a limit (the slice size)")
            examples = select_split_slice(
                all_splits[split], slice_index=test_slice, slice_size=limit
            )
        else:
            examples = select_split_examples(all_splits[split], limit=limit, seed=seed)

        eval_path = out_root / "eval.jsonl"
        summary_path = out_root / "summary.json"

        task_grader_version = str(getattr(task, "grader_version", "v1"))
        t0 = time.time()
        n_correct = 0
        n_truncated = 0
        repaired_total = 0
        total_tokens = 0
        needs_regrade = False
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
            needs_regrade = any(
                item.get("grader_version") != task_grader_version for item in existing_rows
            )
            if needs_regrade:
                ex_by_idx = {int(ex["idx"]): ex for ex in examples}
                for item in existing_rows:
                    ex_match = ex_by_idx.get(int(item["idx"]))
                    if ex_match is not None:
                        comp_text = str(item.get("completion", ""))
                        item["pred"] = task.extract_prediction(comp_text)
                        item["correct"] = task.is_correct(ex_match, comp_text)
                    item["grader_version"] = task_grader_version
            for item in existing_rows:
                n_correct += int(bool(item["correct"]))
                n_truncated += int(bool(item["truncated"]))
                total_tokens += int(item["n_tokens"])
            # Rewrite clean deduplicated prefix before appending remaining examples.
            with eval_path.open("w", encoding="utf-8") as wf:
                for item in existing_rows:
                    wf.write(json.dumps(item) + "\n")
            if existing_rows:
                if needs_regrade:
                    print(
                        f"[eval] regraded {len(existing_rows)} resumed rows to "
                        f"grader_version={task_grader_version}",
                        flush=True,
                    )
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
                        use_cache=True,
                        **(
                            {
                                "do_sample": True,
                                "temperature": vote_temperature,
                                "num_return_sequences": vote_n,
                            }
                            if vote_n > 1
                            else {"do_sample": False}
                        ),
                    )
                gen_cpu = gen.cpu()
                del enc, gen
                sync_and_free(device)

                batch_texts: list[str] = []
                batch_toks: list[int] = []
                batch_truncs: list[bool] = []
                batch_agrees: list[float] = []
                for i, ex in enumerate(batch):
                    samples = []
                    for comp_ids in gen_cpu[i * vote_n : (i + 1) * vote_n, prompt_len:].tolist():
                        n_one, cut = count_generated_tokens(
                            comp_ids, tok.eos_token_id, tok.pad_token_id
                        )
                        text = decode_final_completion(tok, comp_ids[:n_one])
                        samples.append((text, n_one, cut))
                    winner, agreement = (
                        execution_vote(task, ex, [text for text, _, _ in samples])
                        if vote_n > 1
                        else (0, 1.0)
                    )
                    comp_text, _, truncated = samples[winner]
                    batch_texts.append(comp_text)
                    batch_toks.append(sum(n for _, n, _ in samples))
                    batch_truncs.append(truncated)
                    batch_agrees.append(agreement)

                if repair_turns > 0:
                    from durer.train.multiturn import apply_eval_repair_turns

                    def _repair_gen(
                        repair_prompts: list[str],
                        *,
                        _model: Any = model,
                    ) -> list[tuple[str, int, bool]]:
                        r_enc = tok(repair_prompts, padding=True, return_tensors="pt").to(device)
                        r_plen = int(r_enc["input_ids"].shape[1])
                        with torch.no_grad():
                            r_gen = _model.generate(
                                **r_enc,
                                max_new_tokens=resolved_max_new_tokens,
                                use_cache=True,
                                do_sample=False,
                            )
                        r_cpu = r_gen.cpu()
                        del r_enc, r_gen
                        sync_and_free(device)
                        out: list[tuple[str, int, bool]] = []
                        for rj in range(len(repair_prompts)):
                            r_ids = r_cpu[rj, r_plen:].tolist()
                            rn, rcut = count_generated_tokens(
                                r_ids, tok.eos_token_id, tok.pad_token_id
                            )
                            out.append((decode_final_completion(tok, r_ids[:rn]), rn, rcut))
                        return out

                    batch_texts, n_rep, batch_toks, batch_truncs = apply_eval_repair_turns(
                        task=task,
                        examples=batch,
                        completions=batch_texts,
                        repair_turns=repair_turns,
                        generate_fn=_repair_gen,
                        tok=tok,
                        truncated_flags=batch_truncs,
                        token_counts=batch_toks,
                    )
                    repaired_total += n_rep

                for ex, comp_text, n_tok, truncated, agreement in zip(
                    batch, batch_texts, batch_toks, batch_truncs, batch_agrees, strict=True
                ):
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
                        "grader_version": task_grader_version,
                    }
                    if vote_n > 1:
                        row["agreement"] = round(agreement, 4)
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
        manifest_sha = manifest["manifest_sha256"] if manifest is not None else None
        if resume and not pending and not needs_regrade and summary_path.is_file():
            try:
                prev = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                prev = None
            if (
                isinstance(prev, dict)
                and prev.get("task") == task.name
                and prev.get("model") == model_id
                and prev.get("n") == n_total
                and prev.get("split") == split
                and prev.get("limit") == limit
                and prev.get("seed") == seed
                and prev.get("manifest_sha256") == manifest_sha
                and prev.get("vote_n", 1) == vote_n
                and prev.get("repair_turns", 0) == repair_turns
                and prev.get("grader_version") == task_grader_version
            ):
                print(
                    f"EVAL_OK task={task.name} accuracy={prev['accuracy']:.4f} "
                    f"wall_s={prev['wall_s']} (resumed complete)"
                )
                return prev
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
            "manifest_sha256": manifest_sha,
            "legacy_exclude_tail": legacy_exclude_tail,
            "vote_n": vote_n,
            "repair_turns": repair_turns,
            "repaired_count": repaired_total,
            "tokens_per_row": round(total_tokens / n_total, 1) if n_total else 0.0,
            "grader_version": task_grader_version,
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
    parser.add_argument("--test-slice", type=int, default=None)
    parser.add_argument("--split-seed", type=int, default=None)
    parser.add_argument("--vote-n", type=int, default=1)
    parser.add_argument("--vote-temperature", type=float, default=0.8)
    parser.add_argument("--repair-turns", type=int, default=0)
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
        test_slice=args.test_slice,
        split_seed=args.split_seed,
        vote_n=args.vote_n,
        vote_temperature=args.vote_temperature,
        repair_turns=args.repair_turns,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
