#!/usr/bin/env python3
"""Check the local LM Studio OpenAI-compatible server with a judge-style prompt."""

from __future__ import annotations

import argparse
import sys
import time

PROMPT = "Score this answer 1-5 and explain: Q: 2+2? A: 4"


def _loaded_llm(base_url: str) -> str | None:
    """Prefer a model that is already loaded (LM Studio REST v0), to avoid JIT loads."""
    import httpx

    try:
        url = base_url.rstrip("/").removesuffix("/v1") + "/api/v0/models"
        data = httpx.get(url, timeout=10).json().get("data", [])
        return next(
            (
                m["id"]
                for m in data
                if m.get("state") == "loaded" and m.get("type") in ("llm", "vlm")
            ),
            None,
        )
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    ap.add_argument("--model", default=None, help="model id (default: first loaded LLM)")
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    from openai import OpenAI

    client = OpenAI(base_url=args.base_url, api_key="lm-studio")
    ids = [m.id for m in client.models.list().data]
    print("[models]", ids)
    model = (
        args.model or _loaded_llm(args.base_url) or next((i for i in ids if "embed" not in i), None)
    )
    if not model:
        print("FAIL: no LLM available on server", file=sys.stderr)
        return 1
    t0 = time.time()
    r = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": PROMPT}],
        max_tokens=args.max_tokens,
        temperature=0,
    )
    dt = time.time() - t0
    msg = r.choices[0].message
    text = msg.content or ""
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
    print(f"[judge] model={model} latency_s={dt:.2f} finish={r.choices[0].finish_reason}")
    if r.usage:
        ct = r.usage.completion_tokens
        print(
            f"[judge] prompt_tokens={r.usage.prompt_tokens} completion_tokens={ct} "
            f"tok_per_s_end_to_end={ct / dt:.1f}"
        )
    stats = getattr(r, "stats", None) or (r.model_extra or {}).get("stats")
    if stats:
        print("[judge] server_stats:", stats)
    if reasoning:
        print("[judge] reasoning_chars:", len(reasoning))
    print("[judge] response:", text)
    if not text.strip() and not reasoning:
        print("FAIL: empty response", file=sys.stderr)
        return 1
    print("LMSTUDIO_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
