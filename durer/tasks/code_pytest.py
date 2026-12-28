"""Sandboxed Python coding & assertion Task plugin (`code_pytest`)."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from durer.tasks.base import apply_chat_prompt
from durer.train.splits import apply_split_manifest, build_split_manifest

SYSTEM_INSTRUCTION = (
    "Write a clean, self-contained Python 3 function matching the requested signature. "
    "Avoid external packages or file/network I/O. Wrap your solution inside a ```python ... ``` "
    "code block."
)

ALLOWED_STDLIB_IMPORTS: frozenset[str] = frozenset(
    {
        "bisect",
        "collections",
        "dataclasses",
        "decimal",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "math",
        "re",
        "string",
        "typing",
    }
)

BLOCKED_CALL_NAMES: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "eval",
        "exec",
        "input",
        "open",
    }
)

BLOCKED_ATTR_NAMES: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__class__",
        "__code__",
        "__globals__",
        "__subclasses__",
    }
)

_PY_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_DEF_FALLBACK_RE = re.compile(r"(?ms)^((?:from\s+\S+\s+import\s+.*?\n|import\s+.*?\n)*def\s+.*)$")


def extract_python_code(completion: str) -> str | None:
    """Extract Python solution from `completion`, stripping `</think>` reasoning tags."""
    think_end = completion.rfind("</think>")
    if think_end != -1:
        completion = completion[think_end + len("</think>") :]

    fences = _PY_FENCE_RE.findall(completion)
    if fences:
        cand = fences[-1].strip()
        return cand if cand else None

    match = _DEF_FALLBACK_RE.search(completion)
    if match:
        cand = match.group(1).strip()
        return cand if cand else None
    return None


def audit_python_ast(source: str) -> tuple[bool, str | None]:
    """Fail-closed AST check restricting imports to pure stdlib helpers and blocking eval/IO."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if root_mod not in ALLOWED_STDLIB_IMPORTS:
                    return False, f"Disallowed import: {alias.name!r}"
        elif isinstance(node, ast.ImportFrom):
            mod_name = node.module or ""
            root_mod = mod_name.split(".", 1)[0]
            if root_mod not in ALLOWED_STDLIB_IMPORTS or node.level != 0:
                return False, f"Disallowed from-import: {mod_name!r}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALL_NAMES:
                return False, f"Disallowed builtin call: {node.func.id!r}"
        elif isinstance(node, ast.Attribute) and node.attr in BLOCKED_ATTR_NAMES:
            return False, f"Disallowed dunder attribute: {node.attr!r}"

    return True, None


def run_sandboxed_python_tests(
    code: str,
    test_code: str,
    *,
    timeout_s: float = 2.0,
) -> tuple[bool, str | None]:
    """Execute candidate Python code + assertion suite in an isolated `-I` subprocess."""
    ast_ok, ast_err = audit_python_ast(code)
    if not ast_ok:
        return False, ast_err

    payload = f"{code.rstrip()}\n\n{test_code.strip()}\n"
    minimal_env = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "utf-8",
        "PATH": "",
    }
    if "HOME" in os.environ:
        minimal_env["HOME"] = os.environ["HOME"]

    with tempfile.TemporaryDirectory(prefix="durer-py-") as tmpdir:
        script_path = Path(tmpdir) / "solution_check.py"
        script_path.write_text(payload, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                env=minimal_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"Execution timed out after {timeout_s:.1f}s"

    if proc.returncode == 0:
        return True, None
    msg = (proc.stderr or proc.stdout).strip() or f"Exited with status {proc.returncode}"
    return False, msg


def _make_problem(variant: int, *, split_tag: str) -> dict[str, Any]:
    """Generate deterministic Python algorithmic problem across 15 curated families."""
    family = variant % 15
    k = variant // 15

    if family == 0:
        step = (k % 7) + 2
        fn = "merge_close_intervals"
        prompt = (
            f"Implement `{fn}(intervals: list[list[int]]) -> list[list[int]]` which sorts "
            f"`intervals` by start and merges pairs `[a, b], [c, d]` whenever `c <= b + {step}`."
        )
        ref = (
            f"def {fn}(intervals: list[list[int]]) -> list[list[int]]:\n"
            f"    if not intervals:\n        return []\n"
            f"    ordered = sorted((list(iv) for iv in intervals), key=lambda x: (x[0], x[1]))\n"
            f"    merged = [ordered[0]]\n"
            f"    for s, e in ordered[1:]:\n"
            f"        if s <= merged[-1][1] + {step}:\n"
            f"            merged[-1][1] = max(merged[-1][1], e)\n"
            f"        else:\n            merged.append([s, e])\n"
            f"    return merged\n"
        )
        tests = (
            f"assert {fn}([]) == []\n"
            f"assert {fn}([[1, 3], [{3 + step}, 6], [20, 22]]) == [[1, 6], [20, 22]]\n"
            f"exp = [[1, 6]] if 5 <= 2 + {step} else [[1, 2], [5, 6]]\n"
            f"assert {fn}([[5, 6], [1, 2]]) == exp\n"
        )
    elif family == 1:
        fn = "is_balanced_brackets"
        allow_pipe = (k % 2) == 1
        prompt = (
            f"Implement `{fn}(text: str) -> bool` returning True iff brackets `()`, `[]`, "
            "`{}`"
            + (" and paired `<>`" if allow_pipe else "")
            + " in `text` are balanced (ignoring non-bracket characters)."
        )
        pairs = {"}": "{", "]": "[", ")": "("}
        opens = "({["
        if allow_pipe:
            pairs[">"] = "<"
            opens += "<"
        ref = (
            f"def {fn}(text: str) -> bool:\n"
            f"    pairs = {pairs!r}\n"
            f"    opens = set({opens!r})\n"
            f"    stack = []\n"
            f"    for ch in text:\n"
            f"        if ch in opens:\n            stack.append(ch)\n"
            f"        elif ch in pairs:\n"
            f"            if not stack or stack.pop() != pairs[ch]:\n                return False\n"
            f"    return not stack\n"
        )
        tests = (
            f"assert {fn}('') is True\n"
            f"assert {fn}('a(b[c]d)e') is True\n"
            f"assert {fn}('([)]') is False\n"
            + (f"assert {fn}('<[()]>') is True\n" if allow_pipe else "")
        )
    elif family == 2:
        fn = "run_length_encode"
        sep = ":" if (k % 2) == 0 else ""
        prompt = (
            f"Implement `{fn}(s: str) -> str` compressing consecutive equal characters into "
            f"`<count>{sep}<char>` segments (returning '' for empty input)."
        )
        ref = (
            f"def {fn}(s: str) -> str:\n"
            f"    if not s:\n        return ''\n"
            f"    out = []\n    cur = s[0]\n    cnt = 1\n"
            f"    for ch in s[1:]:\n"
            f"        if ch == cur:\n            cnt += 1\n"
            f"        else:\n"
            f"            out.append(f'{{cnt}}{sep}{{cur}}')\n"
            f"            cur, cnt = ch, 1\n"
            f"    out.append(f'{{cnt}}{sep}{{cur}}')\n"
            f"    return ''.join(out)\n"
        )
        tests = f"assert {fn}('') == ''\nassert {fn}('aaabbc') == '3{sep}a2{sep}b1{sep}c'\n"
    elif family == 3:
        fn = "sliding_window_max"
        win = (k % 3) + 2
        prompt = (
            f"Implement `{fn}(nums: list[int], k: int = {win}) -> list[int]` returning the "
            "maximum of each contiguous window of length `k` (or `[]` if `len(nums) < k`)."
        )
        ref = (
            f"from collections import deque\n\n"
            f"def {fn}(nums: list[int], k: int = {win}) -> list[int]:\n"
            f"    if k <= 0 or len(nums) < k:\n        return []\n"
            f"    dq: deque[int] = deque()\n    out: list[int] = []\n"
            f"    for i, val in enumerate(nums):\n"
            f"        while dq and dq[0] <= i - k:\n            dq.popleft()\n"
            f"        while dq and nums[dq[-1]] <= val:\n            dq.pop()\n"
            f"        dq.append(i)\n"
            f"        if i >= k - 1:\n            out.append(nums[dq[0]])\n"
            f"    return out\n"
        )
        tests = (
            f"assert {fn}([1], k={win}) == ([] if {win} > 1 else [1])\n"
            f"assert {fn}([4, 2, 7, 1, 5], k=2) == [4, 7, 7, 5]\n"
            f"assert {fn}([9, 8, 7, 6], k=3) == [9, 8]\n"
        )
    elif family == 4:
        fn = "dedup_preserve_latest"
        cap = (k % 4) + 2
        prompt = (
            f"Implement `{fn}(items: list[str], limit: int = {cap}) -> list[str]` keeping only the "
            "most recent occurrence of each string in chronological order, capped to the last "
            "`limit` items."
        )
        ref = (
            f"def {fn}(items: list[str], limit: int = {cap}) -> list[str]:\n"
            f"    seen: set[str] = set()\n    rev: list[str] = []\n"
            f"    for item in reversed(items):\n"
            f"        if item not in seen:\n"
            f"            seen.add(item)\n            rev.append(item)\n"
            f"    rev.reverse()\n"
            f"    return rev[-limit:] if limit > 0 else []\n"
        )
        tests = (
            f"assert {fn}(['a', 'b', 'a', 'c'], limit=3) == ['b', 'a', 'c']\n"
            f"assert {fn}(['x', 'y', 'z'], limit=2) == ['y', 'z']\n"
            f"assert {fn}([], limit=2) == []\n"
        )
    elif family == 5:
        fn = "compare_semver"
        prompt = (
            f"Implement `{fn}(a: str, b: str) -> int` comparing dotted numeric version strings "
            "(`1.2` == `1.2.0`) and returning `-1`, `0`, or `1`."
        )
        ref = (
            f"def {fn}(a: str, b: str) -> int:\n"
            f"    pa = [int(x) for x in a.split('.')]\n"
            f"    pb = [int(x) for x in b.split('.')]\n"
            f"    n = max(len(pa), len(pb))\n"
            f"    pa += [0] * (n - len(pa))\n"
            f"    pb += [0] * (n - len(pb))\n"
            f"    return -1 if pa < pb else (1 if pa > pb else 0)\n"
        )
        extra_v = k + 2
        tests = (
            f"assert {fn}('1.2', '1.2.0') == 0\n"
            f"assert {fn}('1.{extra_v}.0', '1.1.9') == 1\n"
            f"assert {fn}('0.9.9', '1.0') == -1\n"
        )
    elif family == 6:
        fn = "topological_order"
        prompt = (
            f"Implement `{fn}(n: int, edges: list[tuple[int, int]]) -> list[int]` returning a "
            "lexicographically smallest topological ordering of nodes `0..n-1`, or `[]` if cyclic."
        )
        ref = (
            f"import heapq\n\n"
            f"def {fn}(n: int, edges: list[tuple[int, int]]) -> list[int]:\n"
            f"    adj = [[] for _ in range(n)]\n    indeg = [0] * n\n"
            f"    for u, v in edges:\n        adj[u].append(v)\n        indeg[v] += 1\n"
            f"    pq = [i for i in range(n) if indeg[i] == 0]\n    heapq.heapify(pq)\n"
            f"    order = []\n"
            f"    while pq:\n"
            f"        cur = heapq.heappop(pq)\n        order.append(cur)\n"
            f"        for nxt in adj[cur]:\n"
            f"            indeg[nxt] -= 1\n"
            f"            if indeg[nxt] == 0:\n                heapq.heappush(pq, nxt)\n"
            f"    return order if len(order) == n else []\n"
        )
        tests = (
            f"assert {fn}(4, [(2, 0), (1, 3)]) == [1, 2, 0, 3]\n"
            f"assert {fn}(2, [(0, 1), (1, 0)]) == []\n"
        )
    elif family == 7:
        fn = "parse_kv_line"
        sep = "=" if (k % 2) == 0 else ":"
        prompt = (
            f"Implement `{fn}(line: str) -> dict[str, str]` splitting comma-separated `k{sep}v` "
            "pairs, stripping outer whitespace from keys and values, ignoring blank segments."
        )
        ref = (
            f"def {fn}(line: str) -> dict[str, str]:\n"
            f"    out: dict[str, str] = {{}}\n"
            f"    for part in line.split(','):\n"
            f"        part = part.strip()\n"
            f"        if not part or {sep!r} not in part:\n            continue\n"
            f"        key, val = part.split({sep!r}, 1)\n"
            f"        out[key.strip()] = val.strip()\n"
            f"    return out\n"
        )
        tests = (
            f"assert {fn}(' a {sep} 1 , , b{sep}two ') == {{'a': '1', 'b': 'two'}}\n"
            f"assert {fn}('') == {{}}\n"
        )
    elif family == 8:
        fn = "shortest_grid_steps"
        prompt = (
            f"Implement `{fn}(grid: list[list[int]]) -> int` returning minimum 4-directional steps "
            "from `(0, 0)` to `(R-1, C-1)` avoiding `1` cells (`0` is passable), or `-1`."
        )
        ref = (
            f"from collections import deque\n\n"
            f"def {fn}(grid: list[list[int]]) -> int:\n"
            f"    if not grid or not grid[0] or grid[0][0] == 1:\n        return -1\n"
            f"    r, c = len(grid), len(grid[0])\n"
            f"    if grid[r - 1][c - 1] == 1:\n        return -1\n"
            f"    q = deque([(0, 0, 0)])\n    seen = {{(0, 0)}}\n"
            f"    while q:\n"
            f"        x, y, d = q.popleft()\n"
            f"        if (x, y) == (r - 1, c - 1):\n            return d\n"
            f"        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):\n"
            f"            nx, ny = x + dx, y + dy\n"
            f"            if 0 <= nx < r and 0 <= ny < c and grid[nx][ny] == 0 "
            "and (nx, ny) not in seen:\n"
            f"                seen.add((nx, ny))\n                q.append((nx, ny, d + 1))\n"
            f"    return -1\n"
        )
        tests = f"assert {fn}([[0, 0], [1, 0]]) == 2\nassert {fn}([[0, 1], [1, 0]]) == -1\n"
    elif family == 9:
        fn = "base_encode"
        base = (k % 4) + 2
        prompt = (
            f"Implement `{fn}(n: int, base: int = {base}) -> str` converting non-negative integer "
            "`n` into its string representation in base `2 <= base <= 16` (using lowercase a-f)."
        )
        ref = (
            f"def {fn}(n: int, base: int = {base}) -> str:\n"
            f"    if n == 0:\n        return '0'\n"
            f"    digits = '0123456789abcdef'\n    out = []\n"
            f"    while n > 0:\n        out.append(digits[n % base])\n        n //= base\n"
            f"    return ''.join(reversed(out))\n"
        )
        tests = (
            f"assert {fn}(0, base={base}) == '0'\n"
            f"assert {fn}(255, base=16) == 'ff'\n"
            f"assert {fn}(5, base=2) == '101'\n"
        )
    elif family == 10:
        fn = "next_greater_elements"
        prompt = (
            f"Implement `{fn}(nums: list[int]) -> list[int]` returning for each index the first "
            "strictly greater value to its right, or `-1` if none exists."
        )
        ref = (
            f"def {fn}(nums: list[int]) -> list[int]:\n"
            f"    res = [-1] * len(nums)\n    stack: list[int] = []\n"
            f"    for i, val in enumerate(nums):\n"
            f"        while stack and nums[stack[-1]] < val:\n"
            f"            res[stack.pop()] = val\n"
            f"        stack.append(i)\n"
            f"    return res\n"
        )
        bump = k + 3
        tests = (
            f"assert {fn}([2, 1, {bump}]) == [{bump}, {bump}, -1]\n"
            f"assert {fn}([5, 4, 3]) == [-1, -1, -1]\n"
        )
    elif family == 11:
        fn = "transpose_matrix"
        fill = k
        prompt = (
            f"Implement `{fn}(mat: list[list[int]]) -> list[list[int]]` returning the transpose of "
            "a rectangular matrix (or `[]` if empty)."
        )
        ref = (
            f"def {fn}(mat: list[list[int]]) -> list[list[int]]:\n"
            f"    if not mat or not mat[0]:\n        return []\n"
            f"    return [[mat[r][c] for r in range(len(mat))] for c in range(len(mat[0]))]\n"
        )
        tests = (
            f"assert {fn}([]) == []\n"
            f"assert {fn}([[1, {fill}, 3], [4, 5, 6]]) == [[1, 4], [{fill}, 5], [3, 6]]\n"
        )
    elif family == 12:
        fn = "eval_rpn"
        prompt = (
            f"Implement `{fn}(tokens: list[str]) -> int` evaluating Reverse Polish Notation with "
            "`+`, `-`, `*`, and truncating-toward-zero `/`."
        )
        ref = (
            f"def {fn}(tokens: list[str]) -> int:\n"
            f"    st: list[int] = []\n"
            f"    for tok in tokens:\n"
            f"        if tok in {{'+', '-', '*', '/'}}:\n"
            f"            b, a = st.pop(), st.pop()\n"
            f"            if tok == '+': st.append(a + b)\n"
            f"            elif tok == '-': st.append(a - b)\n"
            f"            elif tok == '*': st.append(a * b)\n"
            f"            else: st.append(int(a / b))\n"
            f"        else:\n            st.append(int(tok))\n"
            f"    return st[-1]\n"
        )
        x = k + 2
        tests = (
            f"assert {fn}(['{x}', '3', '+', '2', '*']) == {(x + 3) * 2}\n"
            f"assert {fn}(['7', '-3', '/']) == -2\n"
        )
    elif family == 13:
        fn = "count_prefix_matches"
        prompt = (
            f"Implement `{fn}(words: list[str], prefix: str) -> int` returning how many distinct "
            "words in `words` start with `prefix`."
        )
        ref = (
            f"def {fn}(words: list[str], prefix: str) -> int:\n"
            f"    return sum(1 for w in set(words) if w.startswith(prefix))\n"
        )
        tests = (
            f"assert {fn}(['app', 'apple', 'app', 'bat'], 'ap') == 2\nassert {fn}([], 'a') == 0\n"
        )
    else:
        fn = "count_subarrays_sum_k"
        target = (k % 5) + 3
        prompt = (
            f"Implement `{fn}(nums: list[int], target: int = {target}) -> int` counting contiguous "
            "subarrays whose sum equals `target`."
        )
        ref = (
            f"def {fn}(nums: list[int], target: int = {target}) -> int:\n"
            f"    counts = {{0: 1}}\n    cur = 0\n    ans = 0\n"
            f"    for x in nums:\n"
            f"        cur += x\n"
            f"        ans += counts.get(cur - target, 0)\n"
            f"        counts[cur] = counts.get(cur, 0) + 1\n"
            f"    return ans\n"
        )
        tests = (
            f"assert {fn}([1, 2, 1, 2], target=3) == 3\n"
            f"assert {fn}([0, {target}], target={target}) == 2\n"
        )

    return {
        "idx": variant,
        "id": f"{split_tag}:{variant}",
        "question": prompt,
        "answer": f"```python\n{ref.strip()}\n```",
        "entry_point": fn,
        "test_code": tests,
    }


def is_python_correct(
    example: dict[str, Any],
    completion: str,
    *,
    timeout_s: float = 2.0,
) -> bool:
    """Return True iff extracted Python solution passes AST audit and sandboxed tests."""
    code = extract_python_code(completion)
    if not code:
        return False
    ok, _ = run_sandboxed_python_tests(code, str(example["test_code"]), timeout_s=timeout_s)
    return ok


VACUOUS_PYTHON_PROBES: tuple[str, ...] = (
    "```python\ndef solve(*args, **kwargs):\n    return None\n```",
    "```python\ndef solve(*args, **kwargs):\n    return 0\n```",
    "```python\ndef solve(*args, **kwargs):\n    return 1\n```",
    "```python\ndef solve(*args, **kwargs):\n    return True\n```",
    "```python\ndef solve(*args, **kwargs):\n    return ''\n```",
    "```python\ndef solve(*args, **kwargs):\n    return []\n```",
)


class CodePytestTask:
    """Sandboxed Python coding + assertion Task plugin (`code_pytest`)."""

    name: str = "code_pytest"
    max_new_tokens: int = 256
    grader_version: str = "v1"
    vacuity_probes: tuple[str, ...] = VACUOUS_PYTHON_PROBES

    def __init__(
        self,
        *,
        train_size: int = 64,
        dev_size: int = 16,
        anchor_size: int = 8,
        test_size: int = 40,
        timeout_s: float = 2.0,
        rows_loader: Callable[[], tuple[list[dict[str, Any]], list[dict[str, Any]]]] | None = None,
    ) -> None:
        self.train_size = int(train_size)
        self.dev_size = int(dev_size)
        self.anchor_size = int(anchor_size)
        self.test_size = int(test_size)
        self.timeout_s = float(timeout_s)
        self._rows_loader = rows_loader
        self._cache: dict[tuple[int, int, int, int], tuple[dict[str, Any], Any]] = {}

    @classmethod
    def from_jsonl(
        cls,
        train_path: str | Path,
        test_path: str | Path,
        *,
        dev_size: int = 16,
        anchor_size: int = 8,
        timeout_s: float = 2.0,
    ) -> CodePytestTask:
        """Load custom coding tasks from local JSONL files (`question`, `answer`, `test_code`)."""

        def _read(path: Path, prefix: str) -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            with path.open(encoding="utf-8") as fh:
                for i, raw_line in enumerate(fh):
                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                    rec = json.loads(raw_line)
                    rows.append(
                        {
                            "idx": i,
                            "id": str(rec.get("id", f"{prefix}:{i}")),
                            "question": str(rec["question"]),
                            "answer": str(rec.get("answer", "")),
                            "entry_point": str(rec.get("entry_point", "solution")),
                            "test_code": str(rec["test_code"]),
                        }
                    )
            return rows

        tr = _read(Path(train_path), "train")
        te = _read(Path(test_path), "test")
        return cls(
            train_size=max(len(tr) - dev_size - anchor_size, 1),
            dev_size=dev_size,
            anchor_size=anchor_size,
            test_size=len(te),
            timeout_s=timeout_s,
            rows_loader=lambda: (tr, te),
        )

    def split_manifest_and_splits(
        self,
        *,
        seed: int = 0,
        dev_size: int | None = None,
        anchor_size: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
        effective_dev = self.dev_size if dev_size is None else int(dev_size)
        effective_anchor = self.anchor_size if anchor_size is None else int(anchor_size)
        cache_key = (seed, self.train_size, effective_dev, effective_anchor)
        if cache_key in self._cache:
            return self._cache[cache_key]

        if self._rows_loader is not None:
            train_all, test_all = self._rows_loader()
        else:
            train_total = self.train_size + effective_dev + effective_anchor
            train_all = [_make_problem(i, split_tag="train") for i in range(train_total)]
            test_all = [
                {
                    **_make_problem(train_total + j, split_tag="test"),
                    "idx": j,
                }
                for j in range(self.test_size)
            ]

        manifest = build_split_manifest(
            self.name,
            train_all,
            test_all,
            seed=seed,
            dev_size=min(effective_dev, max(len(train_all) - effective_anchor - 1, 1)),
            anchor_size=min(effective_anchor, max(len(train_all) - 2, 1)),
        )
        splits_map = apply_split_manifest(manifest, train_all, test_all)
        self._cache[cache_key] = (manifest, splits_map)
        return manifest, splits_map

    def split_manifest(self, *, seed: int = 0) -> dict[str, Any]:
        manifest, _ = self.split_manifest_and_splits(seed=seed)
        return manifest

    def splits(self, *, seed: int = 0) -> dict[str, list[dict[str, Any]]]:
        _, splits_map = self.split_manifest_and_splits(seed=seed)
        return splits_map

    def render_prompt(self, example: dict[str, Any], tokenizer: Any) -> str:
        return apply_chat_prompt(tokenizer, SYSTEM_INSTRUCTION, str(example["question"]))

    def extract_reference(self, example: dict[str, Any]) -> str:
        return str(example["answer"])

    def extract_prediction(self, completion: str) -> str | None:
        return extract_python_code(completion)

    def is_correct(self, example: dict[str, Any], completion: str) -> bool:
        return is_python_correct(example, completion, timeout_s=self.timeout_s)

    def execution_error(self, example: dict[str, Any], completion: str) -> str | None:
        """Return runtime-only extraction or AST/Syntax error (no hidden test leakage)."""
        _ = example
        code = extract_python_code(completion)
        if not code:
            return "No Python solution found inside a ```python ... ``` block."
        ok, err = audit_python_ast(code)
        return None if ok else (err or "SyntaxError")[:240]

    def feedback(self, example: dict[str, Any], completion: str) -> str | None:
        """Return concise sandbox failure diagnostics for `SDPO` (`PR-084`)."""
        code = extract_python_code(completion)
        if not code:
            return "No Python solution found inside a ```python ... ``` block."
        ok, err = run_sandboxed_python_tests(
            code, str(example["test_code"]), timeout_s=self.timeout_s
        )
        if ok:
            return None
        lines = [ln.strip() for ln in (err or "Tests failed").splitlines() if ln.strip()]
        summary = " | ".join(lines[-2:]) if lines else "Tests failed"
        return summary[:300]

    def reward(
        self,
        example: dict[str, Any],
        completion: str,
        *,
        truncated: bool = False,
    ) -> float:
        _ = truncated
        return 1.0 if self.is_correct(example, completion) else 0.0
