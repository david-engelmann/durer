"""Async OpenAI / vLLM concurrent rollout generation backend (`PR-031`, torchless-safe)."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx


def _encode_ids_compat(tok: Any, text: str) -> list[int]:
    if hasattr(tok, "encode"):
        encoded = tok.encode(text, add_special_tokens=False)
        return [int(x) for x in encoded]
    out = tok([text])["input_ids"][0]
    return [int(x) for x in (out.tolist() if hasattr(out, "tolist") else out)]


class AsyncOpenAIRolloutClient:
    """Concurrent `/v1/chat/completions` client with retry/backoff and input-order retention."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        max_concurrency: int = 16,
        timeout_s: float = 120.0,
        max_retries: int = 2,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        cleaned = base_url.rstrip("/")
        self.endpoint = (
            f"{cleaned}/chat/completions"
            if cleaned.endswith("/v1")
            else f"{cleaned}/v1/chat/completions"
        )
        self.api_key = api_key
        self.max_concurrency = max(1, int(max_concurrency))
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self._transport = transport

    async def _request_one(
        self,
        client: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        prompt: str,
        *,
        model: str,
        n: int,
        max_tokens: int,
        temperature: float,
        system_prompt: str | None,
    ) -> list[str]:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": model,
            "messages": messages,
            "n": int(n),
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        async with sem:
            last_exc: Exception | None = None
            for attempt in range(self.max_retries + 1):
                try:
                    resp = await client.post(self.endpoint, json=payload, headers=headers)
                    if resp.status_code in {429, 503} and attempt < self.max_retries:
                        await asyncio.sleep(0.05 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    choices = data.get("choices", [])
                    texts = [
                        str((c.get("message") or {}).get("content", c.get("text", "")))
                        for c in choices[:n]
                    ]
                    while len(texts) < n:
                        texts.append("")
                    return texts
                except (httpx.HTTPError, ValueError) as exc:
                    last_exc = exc
                    if attempt < self.max_retries:
                        await asyncio.sleep(0.05 * (attempt + 1))
                        continue
                    raise
            assert last_exc is not None
            raise last_exc

    async def generate_batch_async(
        self,
        prompts: list[str],
        *,
        model: str,
        n: int = 1,
        max_tokens: int = 256,
        temperature: float = 1.0,
        system_prompt: str | None = None,
    ) -> list[list[str]]:
        """Dispatch concurrent completions across `prompts` while preserving prompt ordering."""
        if not prompts:
            return []
        sem = asyncio.Semaphore(self.max_concurrency)
        async with httpx.AsyncClient(
            transport=self._transport,
            timeout=self.timeout_s,
        ) as client:
            tasks = [
                self._request_one(
                    client,
                    sem,
                    prompt,
                    model=model,
                    n=n,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    system_prompt=system_prompt,
                )
                for prompt in prompts
            ]
            return list(await asyncio.gather(*tasks))

    def generate_batch(
        self,
        prompts: list[str],
        *,
        model: str,
        n: int = 1,
        max_tokens: int = 256,
        temperature: float = 1.0,
        system_prompt: str | None = None,
    ) -> list[list[str]]:
        """Synchronous wrapper for `generate_batch_async`."""
        return asyncio.run(
            self.generate_batch_async(
                prompts,
                model=model,
                n=n,
                max_tokens=max_tokens,
                temperature=temperature,
                system_prompt=system_prompt,
            )
        )


def generate_rollout_groups_via_backend(
    *,
    backend: AsyncOpenAIRolloutClient,
    model_id: str,
    tok: Any,
    task: Any,
    prompt_batch: list[dict[str, Any]],
    group_size: int,
    max_new_tokens: int,
    temperature: float,
) -> tuple[list[list[int]], list[list[int]], list[int], list[float]]:
    """Generate and reward-score grouped rollouts via an async OpenAI/vLLM endpoint."""
    if not prompt_batch:
        return [], [], [], []

    questions = [str(ex["question"]) for ex in prompt_batch]
    rendered_prompts = [task.render_prompt(ex, tok) for ex in prompt_batch]
    prompt_id_lists = [_encode_ids_compat(tok, rendered) for rendered in rendered_prompts]
    grouped_texts = backend.generate_batch(
        questions,
        model=model_id,
        n=group_size,
        max_tokens=max_new_tokens,
        temperature=temperature,
    )

    prompt_ids_out: list[list[int]] = []
    comp_ids_out: list[list[int]] = []
    comp_lengths_out: list[int] = []
    rewards_out: list[float] = []

    for ex, p_ids, completions in zip(prompt_batch, prompt_id_lists, grouped_texts, strict=True):
        for comp_text in completions:
            comp_ids = _encode_ids_compat(tok, comp_text)
            n_tok = len(comp_ids)
            truncated = n_tok >= max_new_tokens
            reward = float(task.reward(ex, comp_text, truncated=truncated))
            prompt_ids_out.append(p_ids)
            comp_ids_out.append(comp_ids)
            comp_lengths_out.append(n_tok)
            rewards_out.append(reward)

    return prompt_ids_out, comp_ids_out, comp_lengths_out, rewards_out
