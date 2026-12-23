"""Self-Distillation Policy Optimization (`SDPO`, `PR-084`) helpers.

Turns rich executor feedback (SQLite errors, row diffs, Python tracebacks) or passing sibling
rollouts into token-level supervision using the current policy conditioned in-context as its
own stop-gradient self-teacher.
"""

from __future__ import annotations

from typing import Any


def _encode_prompt_ids(tok: Any, text: str) -> list[int]:
    try:
        enc = tok([text], add_special_tokens=True, return_tensors="pt")
        raw = enc["input_ids"][0]
        return [int(x) for x in (raw.tolist() if hasattr(raw, "tolist") else raw)]
    except (TypeError, KeyError, AttributeError):
        return [int(x) for x in tok.encode(text, add_special_tokens=True)]


def build_self_teacher_prompt(
    tok: Any,
    task: Any,
    example: dict[str, Any],
    *,
    failed_completion: str,
    feedback_text: str | None = None,
    sibling_solution: str | None = None,
    max_feedback_chars: int = 400,
) -> list[int]:
    """Build an in-context retrospective self-teacher prompt for a failed rollout.

    Injects teacher context into the *user* question copy prior to `task.render_prompt`
    so chat templates keep the assistant generation prefix intact.
    """
    hints: list[str] = []
    if failed_completion.strip():
        hints.append(f"Previous failed attempt:\n{failed_completion.strip()[:max_feedback_chars]}")
    if feedback_text and feedback_text.strip():
        hints.append(f"Execution feedback:\n{feedback_text.strip()[:max_feedback_chars]}")
    if sibling_solution and sibling_solution.strip():
        hints.append(
            f"Verified correct reference solution:\n{sibling_solution.strip()[:max_feedback_chars]}"
        )
    if hints:
        hint_block = "\n\n".join(hints)
        aug_example = dict(example)
        base_q = str(example.get("question", "")).rstrip()
        aug_example["question"] = (
            f"{base_q}\n\n"
            f"[Retrospective teacher context — use to guide the next token]\n{hint_block}\n"
            "[End context]"
        )
        rendered = str(task.render_prompt(aug_example, tok))
    else:
        rendered = str(task.render_prompt(example, tok))
    return _encode_prompt_ids(tok, rendered)


def sdpo_token_kl_loss(
    student_logits: Any,
    teacher_logits: Any,
    mask: Any,
    *,
    mode: str = "jsd",
    top_k: int = 64,
) -> Any:
    """Compute memory-bounded token-level SDPO loss with stop-gradient on `teacher_logits`.

    Supports:
    - ``mode="jsd"``: symmetric Jensen-Shannon divergence over the teacher's top-K support.
    - ``mode="reverse_kl"``: reverse KL ``KL(student || teacher)`` over the teacher's top-K.
    """
    import torch
    import torch.nn.functional as F

    if mode not in {"jsd", "reverse_kl"}:
        raise ValueError(f"Unsupported SDPO mode: {mode!r} (expected 'jsd' or 'reverse_kl')")

    t_detached = teacher_logits.detach().float()
    s_float = student_logits.float()
    vocab = s_float.shape[-1]
    k = min(max(int(top_k), 1), vocab)

    if k < vocab:
        _, top_idx = torch.topk(t_detached, k=k, dim=-1)
        t_sub = torch.gather(t_detached, -1, top_idx)
        s_sub = torch.gather(s_float, -1, top_idx)
    else:
        t_sub = t_detached
        s_sub = s_float

    logp_t = F.log_softmax(t_sub, dim=-1)
    logp_s = F.log_softmax(s_sub, dim=-1)
    p_t = logp_t.exp()
    p_s = logp_s.exp()

    if mode == "reverse_kl":
        per_tok = (p_s * (logp_s - logp_t)).sum(dim=-1)
    else:
        m = 0.5 * (p_s + p_t)
        log_m = torch.log(m.clamp_min(1e-12))
        kl_sm = (p_s * (logp_s - log_m)).sum(dim=-1)
        kl_tm = (p_t * (logp_t - log_m)).sum(dim=-1)
        per_tok = 0.5 * (kl_sm + kl_tm)

    m_f = mask.float()
    denom = m_f.sum().clamp_min(1.0)
    return (per_tok * m_f).sum() / denom
