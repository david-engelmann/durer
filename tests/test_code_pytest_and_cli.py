"""Tests for `code_pytest` task plugin, `durer report` HTML dashboard, and CLI subcommands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from durer import cli
from durer.tasks import CodePytestTask, Task, get_task, list_tasks
from durer.tasks.code_pytest import audit_python_ast

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_code_pytest_registry_splits_and_all_families() -> None:
    assert "code_pytest" in list_tasks()
    task = get_task("code_pytest")
    assert isinstance(task, Task)

    s1 = task.splits(seed=0)
    s2 = task.splits(seed=0)
    assert [ex["id"] for ex in s1["train"]] == [ex["id"] for ex in s2["train"]]
    assert [ex["id"] for ex in s1["test"]] == [ex["id"] for ex in s2["test"]]

    train_ids = {ex["id"] for ex in s1["train"]}
    dev_ids = {ex["id"] for ex in s1["dev"]}
    anchor_ids = {ex["id"] for ex in s1["anchor"]}
    test_ids = {ex["id"] for ex in s1["test"]}
    assert not (train_ids & dev_ids)
    assert not (train_ids & anchor_ids)
    assert not (dev_ids & anchor_ids)
    assert not ((train_ids | dev_ids | anchor_ids) & test_ids)

    # Every reference solution in the first 15 examples (all 15 families) passes sandboxed tests
    fast_task = CodePytestTask(train_size=15, dev_size=2, anchor_size=2, test_size=4, timeout_s=2.0)
    fast_splits = fast_task.splits(seed=0)
    for ex in fast_splits["train"][:15]:
        think_wrapped = f"<think>\nLet's solve {ex['entry_point']}.\n</think>\n{ex['answer']}"
        assert fast_task.is_correct(ex, think_wrapped) is True
        assert fast_task.reward(ex, think_wrapped) == 1.0


def test_code_pytest_rejects_wrong_disallowed_and_timeout() -> None:
    task = CodePytestTask(train_size=4, dev_size=2, anchor_size=2, test_size=2, timeout_s=0.4)
    ex = task.splits(seed=0)["test"][0]
    fn = ex["entry_point"]

    # Wrong output
    assert task.reward(ex, f"```python\ndef {fn}(*a, **kw):\n    return None\n```") == 0.0

    # Disallowed import / builtin / dunder escape blocked at AST level
    for bad in (
        f"import os\ndef {fn}(*a, **kw):\n    return os.getcwd()",
        f"def {fn}(*a, **kw):\n    return open('/etc/passwd').read()",
        f"def {fn}(*a, **kw):\n    return eval('1+1')",
        f"def {fn}(*a, **kw):\n    return ().__class__.__subclasses__()",
    ):
        ok, err = audit_python_ast(bad)
        assert ok is False and err is not None
        assert task.reward(ex, f"```python\n{bad}\n```") == 0.0

    # Infinite loop caught by subprocess timeout
    hang = f"```python\ndef {fn}(*a, **kw):\n    while True:\n        pass\n```"
    assert task.reward(ex, hang) == 0.0


def test_cli_init_task_dry_run_and_html_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    capsys.readouterr()
    assert cli.main(["tasks"]) == 0
    listed = capsys.readouterr().out.splitlines()
    assert set(["arithmetic", "code_pytest", "gsm8k", "text2sql"]) <= set(listed)

    with pytest.raises(SystemExit) as exc:
        cli.main(["eval", "--help"])
    assert exc.value.code == 0
    assert "--task" in capsys.readouterr().out

    scaffold_dir = tmp_path / "custom_team_task"
    assert cli.main(["init-task", "--name", "Team SQL", "--out", str(scaffold_dir)]) == 0
    init_res = json.loads(capsys.readouterr().out)
    cfg_path = Path(init_res["loop_config"])
    assert cfg_path.is_file()
    assert Path(init_res["dataset_jsonl"]).is_file()

    assert (
        cli.main(
            [
                "loop",
                "--config",
                str(cfg_path),
                "--dry-run",
                "--out-root",
                str(tmp_path / "runs"),
            ]
        )
        == 0
    )
    loop_res = json.loads(capsys.readouterr().out)
    run_dir = Path(loop_res["out_dir"])

    html_out = tmp_path / "custom_report.html"
    assert cli.main(["report", "--run-dir", str(run_dir), "--out", str(html_out)]) == 0
    rep_res = json.loads(capsys.readouterr().out)
    assert Path(rep_res["report_html"]) == html_out
    html_text = html_out.read_text(encoding="utf-8")
    assert "<svg" in html_text
    assert "0.003362" in html_text
    assert "\u00fc" not in html_text and "\u00dc" not in html_text


def test_html_report_on_archived_promoted_text2sql_artifacts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    artifact_dir = (
        REPO_ROOT / "docs" / "fleet" / "artifacts" / "d1_rft_kl_v2_qwen3_0_6b_text2sql_lora_r8"
    )
    out_html = tmp_path / "text2sql_report.html"
    capsys.readouterr()
    assert cli.main(["report", "--run-dir", str(artifact_dir), "--out", str(out_html)]) == 0
    html_text = out_html.read_text(encoding="utf-8")
    assert "PROMOTED" in html_text
    assert "135 / 13" in html_text
    assert "0.003362" in html_text
    assert "<svg" in html_text
    assert "\u00fc" not in html_text and "\u00dc" not in html_text
