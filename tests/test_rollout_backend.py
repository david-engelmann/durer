"""Tests for `AsyncOpenAIRolloutClient` and `generate_rollout_groups_via_backend` (`PR-031`)."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from durer.tasks import SyntheticArithmeticTask
from durer.train.rollout_backend import (
    AsyncOpenAIRolloutClient,
    generate_rollout_groups_via_backend,
)


def test_async_openai_rollout_client_retries_503_and_preserves_order() -> None:
    attempts: dict[str, int] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        n = int(body["n"])
        attempts[user_msg] = attempts.get(user_msg, 0) + 1
        # Simulate transient 503 on first try for prompt #1
        if user_msg == "p1" and attempts[user_msg] == 1:
            return httpx.Response(503, json={"detail": "busy"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"index": k, "message": {"role": "assistant", "content": f"{user_msg}-c{k}"}}
                    for k in range(n)
                ]
            },
        )

    client = AsyncOpenAIRolloutClient(
        "http://127.0.0.1:8000",
        max_concurrency=4,
        max_retries=2,
        transport=httpx.MockTransport(_handler),
    )
    out = client.generate_batch(["p0", "p1", "p2"], model="Qwen/Qwen3-8B", n=4)
    assert attempts["p1"] == 2
    assert out == [
        ["p0-c0", "p0-c1", "p0-c2", "p0-c3"],
        ["p1-c0", "p1-c1", "p1-c2", "p1-c3"],
        ["p2-c0", "p2-c1", "p2-c2", "p2-c3"],
    ]


class _StubTokenizer:
    def apply_chat_template(
        self,
        msgs: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        _ = tokenize, add_generation_prompt, enable_thinking
        return msgs[-1]["content"]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [ord(ch) for ch in text]


def test_generate_rollout_groups_via_backend_scores_arithmetic_rewards() -> None:
    task = SyntheticArithmeticTask(train_size=8, dev_size=4, anchor_size=2, test_size=4)
    prompt_batch = task.splits(seed=0)["train"][:2]

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        q = body["messages"][-1]["content"]
        # Extract ground-truth arithmetic answer for first candidate, wrong for second.
        m = re.search(r"\((\d+) \* (\d+)\) \+ (\d+) - (\d+)", q)
        assert m is not None
        a, b, c, d = (int(m.group(i)) for i in range(1, 5))
        ans = a * b + c - d
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": f"#### {ans}"}},
                    {"index": 1, "message": {"role": "assistant", "content": "#### -999999"}},
                ]
            },
        )

    backend = AsyncOpenAIRolloutClient(
        "http://127.0.0.1:8000/v1",
        max_concurrency=2,
        transport=httpx.MockTransport(_handler),
    )
    tok: Any = _StubTokenizer()
    p_ids, c_ids, c_lens, rewards = generate_rollout_groups_via_backend(
        backend=backend,
        model_id="Qwen/Qwen3-0.6B",
        tok=tok,
        task=task,
        prompt_batch=prompt_batch,
        group_size=2,
        max_new_tokens=64,
        temperature=0.8,
    )
    assert len(p_ids) == 4
    assert len(c_ids) == 4
    assert len(c_lens) == 4 and all(x > 0 for x in c_lens)
    assert rewards == [1.0, 0.0, 1.0, 0.0]
