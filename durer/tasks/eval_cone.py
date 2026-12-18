"""Frozen eval cone: one digest over everything that decides a gate score except the model.

The cone covers the grader source, the split manifest, the test rows and the eval settings.
Both arms of a gate must be scored under the same cone. A deliberate grader change gives a
new cone, so both arms have to be scored again.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from durer import _native

EVAL_CONE_SCHEMA = "durer-eval-cone-v1"
# Row selection and scoring happen here for every task. Hashed without their imports, so
# unrelated training changes do not look like grader changes.
_EVAL_MODULES: tuple[str, ...] = ("durer.train.eval_gsm8k", "durer.train.splits")


class EvalConeMismatchError(RuntimeError):
    """Rows on disk were scored under a different eval cone."""


def _digest(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return str(_native.blake3_hex(payload.encode("utf-8")))


def _module_path(name: str) -> Path | None:
    origin = getattr(sys.modules.get(name), "__file__", None)
    if origin is None:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            return None
        origin = spec.origin if spec is not None else None
    path = Path(origin) if origin else None
    return path if path is not None and path.suffix == ".py" and path.is_file() else None


def grader_source_digests(task: Any) -> dict[str, str]:
    """Hash the task's defining module and every `durer.tasks` module it imports."""
    pending = [type(task).__module__]
    out: dict[str, str] = {}
    while pending:
        name = pending.pop()
        if name in out:
            continue
        path = _module_path(name)
        if path is None:
            out[name] = "source_unavailable"
            continue
        source = path.read_bytes()
        out[name] = str(_native.blake3_hex(source))
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            pending.extend(n for n in names if n.startswith("durer.tasks."))
    for name in _EVAL_MODULES:
        path = _module_path(name)
        out[name] = str(_native.blake3_hex(path.read_bytes())) if path else "source_unavailable"
    return out


def build_eval_cone(
    task: Any,
    *,
    manifest_sha256: str | None,
    test_rows: Sequence[dict[str, Any]],
    eval_config: dict[str, Any],
) -> dict[str, Any]:
    """Return the cone document; `blake3` is the digest of every other field."""
    cone: dict[str, Any] = {
        "schema": EVAL_CONE_SCHEMA,
        "task": task.name,
        "task_settings": {
            k: v for k, v in sorted(vars(task).items()) if isinstance(v, (bool, int, float, str))
        },
        "grader_sources": grader_source_digests(task),
        "manifest_sha256": manifest_sha256,
        "test_rows_blake3": _digest(list(test_rows)),
        "eval_config": dict(eval_config),
    }
    cone["blake3"] = _digest(cone)
    return cone


def pin_eval_cone(out_dir: str | Path, cone: dict[str, Any]) -> str:
    """Write `eval_cone.json` before scoring, or refuse to resume rows from another cone."""
    path = Path(out_dir) / "eval_cone.json"
    if path.is_file():
        pinned = json.loads(path.read_text(encoding="utf-8"))
        if pinned.get("blake3") != cone["blake3"]:
            changed = sorted(k for k in cone if k != "blake3" and pinned.get(k) != cone[k])
            raise EvalConeMismatchError(
                f"{path.parent} holds rows scored under another eval cone "
                f"(changed: {', '.join(changed)}). Score both arms again in a new run."
            )
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cone, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return str(cone["blake3"])
