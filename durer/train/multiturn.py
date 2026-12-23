"""Multi-turn execution-feedback repair helpers (`PR-085`, `SQL-Trail` / `ReToolSQL` pattern).

Environment error strings sit inside the Turn-2+ prompt context so policy gradients flow strictly
through the model's repair completion tokens rather than environment diagnostics.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def _runtime_error(task: Any, example: dict[str, Any], completion: str) -> str | None:
    fn = getattr(task, "execution_error", None)
    if callable(fn):
        return fn(example, completion)
    return None


def format_repair_prompt(
    tok: Any,
    task: Any,
    example: dict[str, Any],
    *,
    prev_completion: str,
    error_text: str,
    max_prev_chars: int = 800,
    max_err_chars: int = 300,
) -> str:
    """Build a Turn-2+ repair prompt carrying the failed attempt and exact execution error."""
    base_prompt = str(task.render_prompt(example, tok)).rstrip()
    prev = prev_completion.strip()[:max_prev_chars]
    err = error_text.strip()[:max_err_chars]
    return (
        f"{base_prompt}\n\n"
        f"Previous attempt:\n{prev}\n\n"
        f"Execution error:\n{err}\n\n"
        "Fix the error and return only the corrected answer in the required format."
    )


def apply_eval_repair_turns(
    *,
    task: Any,
    examples: list[dict[str, Any]],
    completions: list[str],
    repair_turns: int,
    generate_fn: Callable[[list[str]], list[tuple[str, int, bool]]],
    tok: Any,
    truncated_flags: list[bool] | None = None,
    token_counts: list[int] | None = None,
) -> tuple[list[str], int, list[int], list[bool]]:
    """Iteratively repair only rows with non-empty `task.execution_error(...)`.

    Returns ``(final_completions, repaired_count, total_tokens, final_truncated)``.
    """
    out_texts = list(completions)
    out_toks = list(token_counts) if token_counts is not None else [0] * len(completions)
    out_trunc = list(truncated_flags) if truncated_flags is not None else [False] * len(completions)
    repaired_indices: set[int] = set()

    for _ in range(max(int(repair_turns), 0)):
        bad_idxs: list[int] = []
        repair_prompts: list[str] = []
        for idx, (ex, text) in enumerate(zip(examples, out_texts, strict=True)):
            err = _runtime_error(task, ex, text)
            if err is not None:
                bad_idxs.append(idx)
                repair_prompts.append(
                    format_repair_prompt(tok, task, ex, prev_completion=text, error_text=err)
                )
        if not bad_idxs:
            break
        repairs = generate_fn(repair_prompts)
        for idx, (new_text, n_tok, trunc) in zip(bad_idxs, repairs, strict=True):
            out_texts[idx] = new_text
            out_toks[idx] += int(n_tok)
            out_trunc[idx] = bool(trunc)
            repaired_indices.add(idx)

    return out_texts, len(repaired_indices), out_toks, out_trunc


def _encode_ids_compat(tok: Any, text: str) -> list[int]:
    try:
        enc = tok([text], add_special_tokens=True, return_tensors="pt")
        raw = enc["input_ids"][0]
        return [int(x) for x in (raw.tolist() if hasattr(raw, "tolist") else raw)]
    except (TypeError, KeyError, AttributeError):
        return [int(x) for x in tok.encode(text, add_special_tokens=True)]


def generate_multiturn_rollout_groups(
    *,
    turn1_fn: Callable[
        [list[dict[str, Any]]], tuple[list[list[int]], list[list[int]], list[int], list[float]]
    ],
    repair_fn: Callable[[list[str]], tuple[list[list[int]], list[list[int]], list[int]]],
    tok: Any,
    task: Any,
    prompt_batch: list[dict[str, Any]],
    group_size: int,
    max_turns: int = 2,
    use_training_feedback: bool = False,
) -> tuple[list[list[int]], list[list[int]], list[int], list[float]]:
    """Run Turn-1 rollouts and iteratively repair failing trajectories up to `max_turns`.

    Turn-2+ prompt tokens carry the previous attempt and execution error so gradients apply
    exclusively to the model's repair completion tokens.
    """
    prompts, comps, lengths, rewards = turn1_fn(prompt_batch)
    if max_turns <= 1 or not prompts:
        return prompts, comps, lengths, rewards

    err_fn = (
        getattr(task, "feedback", None)
        if use_training_feedback
        else getattr(task, "execution_error", None)
    )
    if not callable(err_fn):
        return prompts, comps, lengths, rewards

    for _turn in range(2, int(max_turns) + 1):
        fix_indices: list[int] = []
        fix_prompts: list[str] = []
        for idx in range(len(prompts)):
            if rewards[idx] >= 1.0 - 1e-6:
                continue
            ex = prompt_batch[idx // max(group_size, 1)]
            prev_text = tok.decode(comps[idx], skip_special_tokens=True)
            err = err_fn(ex, prev_text)
            if not err:
                continue
            fix_indices.append(idx)
            fix_prompts.append(
                format_repair_prompt(tok, task, ex, prev_completion=prev_text, error_text=err)
            )
        if not fix_indices:
            break

        r_prompts, r_comps, r_lengths = repair_fn(fix_prompts)
        for pos, idx in enumerate(fix_indices):
            ex = prompt_batch[idx // max(group_size, 1)]
            new_text = tok.decode(r_comps[pos], skip_special_tokens=True)
            new_reward = float(task.reward(ex, new_text, truncated=False))
            prompts[idx] = (
                r_prompts[pos] if r_prompts[pos] else _encode_ids_compat(tok, fix_prompts[pos])
            )
            comps[idx] = r_comps[pos]
            lengths[idx] = r_lengths[pos]
            rewards[idx] = new_reward

    return prompts, comps, lengths, rewards
