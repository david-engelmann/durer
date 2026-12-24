"""Tests for Durer v2.0 Wave 1 & Wave 2 upgrades (PR-081..PR-084, PR-088)."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from durer.tasks.code_mbpp import CodeMBPPTask
from durer.tasks.code_pytest import CodePytestTask
from durer.tasks.text2sql import Text2SQLTask
from durer.train.certificate import generate_solution_lean, measure_certificate_metrics
from durer.train.frontier import FrontierSampler
from durer.train.grpo_math import (
    cispo_clipped_ratio,
    dr_grpo_advantages,
    gspo_sequence_clipped_ratio,
)
from durer.train.rollout_backend import AsyncOpenAIRolloutClient
from durer.train.sdpo import build_self_teacher_prompt, sdpo_token_kl_loss

REPO_ROOT = Path(__file__).resolve().parents[1]


class _DummyTok:
    def apply_chat_template(
        self,
        msgs: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        _ = tokenize, add_generation_prompt, enable_thinking
        return "\n".join(f"{m['role']}: {m['content']}" for m in msgs)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        _ = add_special_tokens
        return [ord(ch) % 127 + 1 for ch in text]


def test_dr_grpo_cispo_gspo_math() -> None:
    # Dr. GRPO centers without std division; equal groups yield zeros.
    assert np.allclose(dr_grpo_advantages(np.array([1.0, 1.0, 1.0])), 0.0)
    adv = dr_grpo_advantages(np.array([0.0, 0.0, 1.0, 1.0]))
    assert np.allclose(adv, np.array([-0.5, -0.5, 0.5, 0.5]))

    # CISPO clips token ratios smoothly into [clip_low, clip_high].
    ratios = cispo_clipped_ratio(
        np.array([-1.0, -5.0, 0.0, 5.0]),
        np.array([-1.0, -1.0, -1.0, -1.0]),
        clip_low=0.8,
        clip_high=1.28,
    )
    assert np.allclose(ratios, np.array([1.0, 0.8, 1.28, 1.28]))

    # GSPO length-normalizes sequence log-ratio before clipping.
    raw, clipped = gspo_sequence_clipped_ratio(
        np.array([-10.0, -20.0]),
        np.array([-10.0, -10.0]),
        np.array([10, 10]),
        clip_low=0.8,
        clip_high=1.28,
    )
    assert np.isclose(raw[0], 1.0)
    assert np.isclose(raw[1], np.exp(-1.0))
    assert np.isclose(clipped[1], 0.8)


def test_frontier_sampler_downweights_saturated_prompts() -> None:
    examples = [
        {"id": "dead", "question": "q1"},
        {"id": "solved", "question": "q2"},
        {"id": "frontier", "question": "q3"},
        {"id": "unseen", "question": "q4"},
    ]
    sampler = FrontierSampler(
        examples, low_band=0.10, high_band=0.90, saturated_min_trials=8, saturated_floor=0.05
    )
    sampler.record(examples[0], passed=0, total=16)
    sampler.record(examples[1], passed=16, total=16)
    sampler.record(examples[2], passed=8, total=16)

    assert sampler.stats() == {
        "frontier_count": 1,
        "solved_count": 1,
        "dead_count": 1,
        "unseen_count": 1,
    }

    rng = random.Random(42)
    counts: dict[str, int] = {"dead": 0, "solved": 0, "frontier": 0, "unseen": 0}
    for _ in range(400):
        picked = sampler.sample(rng, 1)[0]["id"]
        counts[picked] += 1
    assert counts["frontier"] > counts["dead"] * 5
    assert counts["frontier"] > counts["solved"] * 5


def test_rollout_client_disable_thinking_and_lora_hot_swap() -> None:
    seen: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen.append((request.url.path, body))
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(200, json={"choices": [{"message": {"content": "SELECT 1;"}}]})
        if request.url.path == "/v1/load_lora_adapter":
            return httpx.Response(200, json={"status": "loaded", "lora_name": body["lora_name"]})
        if request.url.path == "/v1/unload_lora_adapter":
            return httpx.Response(200, json={"status": "unloaded"})
        return httpx.Response(404)

    client = AsyncOpenAIRolloutClient(
        "http://127.0.0.1:8000",
        disable_thinking=True,
        transport=httpx.MockTransport(handler),
    )
    out = client.generate_batch(["count users"], model="durer_step_0001", n=1, max_tokens=32)
    assert out == [["SELECT 1;"]]
    assert seen[0][1]["chat_template_kwargs"] == {"enable_thinking": False}

    load_res = client.load_lora_adapter("durer_step_0002", Path("/tmp/fake_lora"))
    assert load_res["status"] == "loaded"
    client.unload_lora_adapter("durer_step_0001")
    assert [p for p, _ in seen] == [
        "/v1/chat/completions",
        "/v1/load_lora_adapter",
        "/v1/unload_lora_adapter",
    ]


def test_rollout_client_handles_vllm_plaintext_and_already_loaded() -> None:
    calls: list[str] = []
    first_load = True

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal first_load
        calls.append(request.url.path)
        if request.url.path == "/v1/load_lora_adapter" and first_load:
            first_load = False
            return httpx.Response(
                400,
                text="LoRA adapter durer_step_0001 is already loaded.",
            )
        if request.url.path == "/v1/unload_lora_adapter":
            return httpx.Response(200, text="Success: adapter unloaded.")
        if request.url.path == "/v1/load_lora_adapter":
            return httpx.Response(200, text="Success: LoRA adapter added successfully.")
        return httpx.Response(404)

    client = AsyncOpenAIRolloutClient(
        "http://127.0.0.1:8000",
        transport=httpx.MockTransport(handler),
    )
    res = client.load_lora_adapter("durer_step_0001", Path("/tmp/fake_lora"))
    assert res["status"] == "loaded"
    assert "added successfully" in res["message"]
    assert calls == [
        "/v1/load_lora_adapter",
        "/v1/unload_lora_adapter",
        "/v1/load_lora_adapter",
    ]


def test_task_execution_feedback_for_sdpo() -> None:
    sql_task = Text2SQLTask.from_rows(
        train_rows=[
            {
                "sql_context": "CREATE TABLE u (id INT); INSERT INTO u VALUES (1),(2);",
                "sql_prompt": "Count rows in u",
                "sql": "SELECT COUNT(*) FROM u",
            }
        ],
        test_rows=[],
        dev_size=0,
        anchor_size=0,
    )
    sql_ex = sql_task.splits()["train"][0]
    assert sql_task.feedback(sql_ex, "```sql\nSELECT COUNT(*) FROM u\n```") is None
    assert "No valid SQL" in (sql_task.feedback(sql_ex, "not sql") or "")
    assert "SQLite error" in (sql_task.feedback(sql_ex, "```sql\nSELECT * FROM nope\n```") or "")
    assert "Wrong query result" in (sql_task.feedback(sql_ex, "```sql\nSELECT 99\n```") or "")

    py_task = CodePytestTask(train_size=4, dev_size=1, anchor_size=1, test_size=1)
    py_ex = py_task.splits()["train"][0]
    assert py_task.feedback(py_ex, str(py_ex["answer"])) is None
    bad_fb = py_task.feedback(py_ex, "```python\ndef broken(:\n    pass\n```")
    assert bad_fb is not None and "SyntaxError" in bad_fb

    mbpp_task = CodeMBPPTask.from_rows(
        train_rows=[
            {
                "task_id": 1,
                "text": "Return x + 1",
                "code": "def inc(x): return x + 1",
                "test_list": ["assert inc(1) == 2"],
            }
        ],
        test_rows=[],
        dev_size=0,
        anchor_size=0,
    )
    mbpp_ex = mbpp_task.splits()["train"][0]
    assert mbpp_task.feedback(mbpp_ex, "```python\ndef inc(x): return x + 1\n```") is None
    mbpp_bad = mbpp_task.feedback(mbpp_ex, "```python\ndef inc(x): return x - 1\n```")
    assert mbpp_bad is not None and "AssertionError" in mbpp_bad


def test_sdpo_prompt_and_stop_gradient_loss() -> None:
    torch = pytest.importorskip("torch")

    class _MockTask:
        def render_prompt(self, ex: dict[str, Any], tokenizer: Any) -> str:
            return tokenizer.apply_chat_template([{"role": "user", "content": ex["question"]}]) + (
                "\n<|assistant|>"
            )

    seen_prompts: list[str] = []

    class _RecordingTok(_DummyTok):
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            seen_prompts.append(text)
            return super().encode(text, add_special_tokens=add_special_tokens)

    ids = build_self_teacher_prompt(
        _RecordingTok(),
        _MockTask(),
        {"question": "Count users"},
        failed_completion="SELECT nope",
        feedback_text="SQLite error: no such column: nope",
        sibling_solution="SELECT COUNT(*) FROM users",
    )
    assert len(ids) > 20
    assert seen_prompts[0].endswith("<|assistant|>")
    assert "Retrospective teacher context" in seen_prompts[0].split("<|assistant|>")[0]

    s_logits = torch.randn(1, 5, 32, requires_grad=True)
    t_logits = torch.randn(1, 5, 32, requires_grad=True)
    mask = torch.ones(1, 5)
    loss_jsd = sdpo_token_kl_loss(s_logits, t_logits, mask, mode="jsd", top_k=8)
    loss_jsd.backward()
    assert s_logits.grad is not None and float(s_logits.grad.abs().sum()) > 0.0
    assert t_logits.grad is None

    s2 = torch.randn(1, 4, 16, requires_grad=True)
    t2 = torch.randn(1, 4, 16, requires_grad=True)
    loss_rkl = sdpo_token_kl_loss(s2, t2, torch.ones(1, 4), mode="reverse_kl", top_k=8)
    assert float(loss_rkl.detach()) >= -1e-6


def test_calibrated_safe_measured_tv_certificate(tmp_path: Path) -> None:
    sf_np = pytest.importorskip("safetensors.numpy")
    save_file = sf_np.save_file

    ad = tmp_path / "adapter"
    ad.mkdir()
    (ad / "adapter_config.json").write_text('{"r": 2, "lora_alpha": 4}\n', encoding="utf-8")
    save_file(
        {
            "base.q_proj.lora_A.weight": np.array([[0.5, 0.0], [0.0, 0.5]], dtype=np.float32),
            "base.q_proj.lora_B.weight": np.array([[0.42, 0.0], [0.0, 0.42]], dtype=np.float32),
        },
        str(ad / "adapter_model.safetensors"),
    )
    metrics = measure_certificate_metrics(
        ad,
        anchor_kl=0.30,
        max_logit_shift=0.5,
        kl_budget=0.430336,
        eta_spectral_max=1.0,
        extra={
            "drift_envelope": "total_tv_le_measured_chain",
            "per_round_tv": 0.0483,
            "tv_vs_base": 0.0483,
            "per_round_tv_cap": 0.068,
            "total_drift_tv_cap": 0.205,
            "rounds_completed": 1,
            "max_rounds": 1,
            "n_anchors": 512,
            "eval_cone_blake3": "a" * 64,
        },
    )
    assert metrics["spectral_pass"] is True
    assert metrics["kl_pass"] is True
    assert metrics["null_space_pass"] is True
    sol = generate_solution_lean(metrics, out_path=tmp_path / "Solution.lean")
    assert "SafeMeasuredTVCommit" in sol
    assert "total_tv_le_measured_chain" in sol


def test_v2_turbo_config_dry_run(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "durer.cli",
            "loop",
            "--config",
            str(REPO_ROOT / "configs" / "loop_text2sql_1_7b_v2_turbo.yaml"),
            "--dry-run",
            "--out-root",
            str(tmp_path / "v2_dry"),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_campaign_v2_turbo_script_has_valid_eval_cone_split_loader() -> None:
    script_path = REPO_ROOT / "scripts" / "colab" / "campaign_v2_turbo.sh"
    text = script_path.read_text(encoding="utf-8")
    assert "task.load_split(" not in text
    assert "split_manifest_and_splits" in text
    assert "select_split_examples" in text
    proc = subprocess.run(
        ["bash", "-n", str(script_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_campaign_v2_compound_config_scripts_and_init_adapter(tmp_path: Path) -> None:
    # 1. 3-round SDPO CoDe-LoRA config passes dry-run.
    cfg = REPO_ROOT / "configs" / "loop_text2sql_1_7b_3round_sdpo_codelora.yaml"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "durer.cli",
            "loop",
            "--config",
            str(cfg),
            "--dry-run",
            "--out-root",
            str(tmp_path / "compound_dry"),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

    # 2. Campaign and run_job scripts parse cleanly and avoid task.load_split(.
    for script_name in ("campaign_v2_compound.sh", "run_job.sh"):
        script_path = REPO_ROOT / "scripts" / "colab" / script_name
        assert "task.load_split(" not in script_path.read_text(encoding="utf-8")
        check = subprocess.run(
            ["bash", "-n", str(script_path)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert check.returncode == 0, check.stderr or check.stdout

    # 3. grpo CLI exposes --init-adapter.
    help_proc = subprocess.run(
        [sys.executable, "-m", "durer.train.grpo", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr or help_proc.stdout
    assert "--init-adapter" in help_proc.stdout
