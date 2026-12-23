"""`TPL-1` (Trialproof Policy Language v1) zero-contamination task plugin.

Exact deterministic mirror of `trialproof/src/dsl.rs` — identical grammar,
evaluator, error diagnostics (for multi-turn repair / SDPO), and SplitMix64
dataset generator.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from durer.tasks.base import Task, apply_chat_prompt

TPL1_INT_FIELDS = frozenset({"score", "age", "amount"})
TPL1_STR_FIELDS = frozenset({"tier", "region"})
TPL1_BOOL_FIELDS = frozenset({"flagged"})
TPL1_ALL_FIELDS = TPL1_INT_FIELDS | TPL1_STR_FIELDS | TPL1_BOOL_FIELDS

_MASK64 = (1 << 64) - 1


def _parse_scalar(raw: str) -> bool | int | str:
    t = raw.strip()
    if not t:
        raise ValueError("empty value literal")
    low = t.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(t)
    except ValueError:
        pass
    if len(t) >= 2 and ((t[0] == '"' and t[-1] == '"') or (t[0] == "'" and t[-1] == "'")):
        t = t[1:-1]
    if not t:
        raise ValueError("empty string literal")
    if not all(ch.isascii() and (ch.isalnum() or ch in "_-") for ch in t):
        raise ValueError(f"invalid characters in literal {raw!r}")
    return t


def _parse_list(raw: str) -> list[bool | int | str]:
    t = raw.strip()
    if not (t.startswith("[") and t.endswith("]")):
        raise ValueError(f"IN operator expects bracketed list '[a,b]', got {raw!r}")
    inner = t[1:-1]
    vals = [_parse_scalar(part) for part in inner.split(",") if part.strip()]
    if not vals:
        raise ValueError("IN list cannot be empty")
    return vals


def _parse_predicate(raw: str) -> tuple[str, str, list[bool | int | str]]:
    t = raw.strip()
    for op in (">=", "<=", "==", "!=", ">", "<", " IN "):
        if op in t:
            lhs, rhs = t.split(op, 1)
            field = lhs.strip()
            if not field:
                raise ValueError(f"missing field name in predicate {t!r}")
            if field not in TPL1_ALL_FIELDS:
                raise ValueError(f"unknown field {field!r} in predicate {t!r}")
            op_clean = op.strip()
            values = _parse_list(rhs) if op_clean == "IN" else [_parse_scalar(rhs)]
            if op_clean in {">=", "<=", ">", "<"} and (
                isinstance(values[0], bool) or not isinstance(values[0], int)
            ):
                raise ValueError(
                    f"ordering operator {op_clean!r} requires integer operand in {t!r}"
                )
            return field, op_clean, values
    raise ValueError(f"invalid predicate {t!r}: expected field op value (==, !=, >=, <=, >, <, IN)")


def _parse_action(raw: str) -> tuple[str, Any]:
    parts = raw.strip().split()
    if not parts:
        raise ValueError("empty action after '=>'")
    kind = parts[0].upper()
    if kind == "SET":
        if len(parts) != 2:
            raise ValueError(f"SET expects 1 argument, got {raw!r}")
        return ("SET", _parse_scalar(parts[1]))
    if kind in {"ADD", "MUL"}:
        if len(parts) != 2:
            raise ValueError(f"{kind} expects 1 integer argument, got {raw!r}")
        return (kind, int(parts[1]))
    if kind == "CLAMP":
        if len(parts) != 3:
            raise ValueError(f"CLAMP expects 2 integer arguments, got {raw!r}")
        lo, hi = int(parts[1]), int(parts[2])
        if lo > hi:
            raise ValueError(f"CLAMP min ({lo}) exceeds max ({hi})")
        return ("CLAMP", (lo, hi))
    if kind == "TAG":
        if len(parts) != 2:
            raise ValueError(f"TAG expects 1 label argument, got {raw!r}")
        val = _parse_scalar(parts[1])
        if not isinstance(val, str):
            raise ValueError(f"TAG expects string label, got {val!r}")
        return ("TAG", val)
    raise ValueError(f"unknown action {kind!r}: expected SET, ADD, MUL, CLAMP, or TAG")


def parse_tpl1_program(
    source: str,
) -> tuple[list[tuple[list[tuple[str, str, list[Any]]], tuple[str, Any]]], tuple[str, Any]]:
    """Parse a single-line or multi-line `TPL-1` policy program."""
    cleaned = source.strip().rstrip(";")
    if not cleaned:
        raise ValueError("empty TPL-1 program")
    rules: list[tuple[list[tuple[str, str, list[Any]]], tuple[str, Any]]] = []
    fallback: tuple[str, Any] | None = None
    for raw_stmt in cleaned.split(";"):
        stmt = raw_stmt.strip()
        if not stmt:
            continue
        if fallback is not None:
            raise ValueError("ELSE rule must be the final clause in TPL-1")
        if "=>" not in stmt:
            raise ValueError(f"missing '=>' in clause {stmt!r}")
        lhs, rhs = stmt.split("=>", 1)
        head = lhs.strip()
        action = _parse_action(rhs)
        if head.upper() == "ELSE":
            fallback = action
            continue
        if head.startswith("WHEN ") or head.startswith("when "):
            cond = head[5:]
        else:
            raise ValueError(f"clause must start with 'WHEN ' or 'ELSE': {stmt!r}")
        preds = [_parse_predicate(p) for p in cond.split(" AND ")]
        if not preds:
            raise ValueError(f"empty WHEN condition in clause {stmt!r}")
        rules.append((preds, action))
    if fallback is None:
        raise ValueError("TPL-1 program must end with 'ELSE => <action>'")
    return rules, fallback


def _eval_value_eq(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    return type(a) is type(b) and a == b


def _eval_predicate(pred: tuple[str, str, list[Any]], record: dict[str, Any]) -> bool:
    field, op, values = pred
    if field not in record:
        raise ValueError(f"missing input field {field!r}")
    val = record[field]
    if op == "==":
        return _eval_value_eq(val, values[0])
    if op == "!=":
        return not _eval_value_eq(val, values[0])
    if op == "IN":
        return any(_eval_value_eq(val, v) for v in values)
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"type error: field {field!r} is not an integer for ordering comparison")
    target = values[0]
    if op == ">=":
        return val >= target
    if op == "<=":
        return val <= target
    if op == ">":
        return val > target
    if op == "<":
        return val < target
    raise ValueError(f"unsupported op {op!r}")


def _eval_action(action: tuple[str, Any], record: dict[str, Any]) -> bool | int | str:
    kind, arg = action
    if kind in {"SET", "TAG"}:
        return arg
    amt = record.get("amount")
    if isinstance(amt, bool) or not isinstance(amt, int):
        raise ValueError(f"{kind} requires integer input field 'amount'")
    if kind == "ADD":
        return amt + int(arg)
    if kind == "MUL":
        return amt * int(arg)
    lo, hi = arg
    return max(lo, min(hi, amt))


def eval_tpl1_program(source: str, record: dict[str, Any]) -> bool | int | str:
    """Parse and evaluate a `TPL-1` program on a single typed record."""
    rules, fallback = parse_tpl1_program(source)
    for preds, action in rules:
        if all(_eval_predicate(p, record) for p in preds):
            return _eval_action(action, record)
    return _eval_action(fallback, record)


class _SplitMix64:
    """Exact bit-for-bit mirror of `trialproof/src/dsl.rs::SplitMix64`."""

    def __init__(self, seed: int) -> None:
        self.state = seed & _MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E37_79B9_7F4A_7C15) & _MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & _MASK64
        return (z ^ (z >> 31)) & _MASK64

    def rand_range(self, lo: int, hi_excl: int) -> int:
        return lo + (self.next_u64() % (hi_excl - lo))

    def pick(self, items: list[str] | tuple[str, ...]) -> str:
        return items[self.next_u64() % len(items)]


def generate_tpl1_examples(seed: int, count: int) -> tuple[list[dict[str, Any]], str]:
    """Generate deterministic zero-contamination `TPL-1` examples + SHA-256 manifest."""
    tiers = ("bronze", "silver", "gold", "vip")
    regions = ("us", "eu", "cn", "jp")
    labels = ("allow", "review", "deny", "fast", "hold", "esc")
    rng = _SplitMix64(seed)
    examples: list[dict[str, Any]] = []

    for idx in range(count):
        mode = rng.next_u64() % 2
        score_hi = rng.rand_range(60, 92)
        score_lo = rng.rand_range(20, 55)
        age_cut = rng.rand_range(18, 45)
        r1 = rng.pick(regions)
        r2 = rng.pick(regions)
        t1 = rng.pick(tiers)
        flag_val = (rng.next_u64() % 2) == 1

        if mode == 0:
            add_v = rng.rand_range(5, 40)
            mul_v = rng.rand_range(2, 5)
            lo = rng.rand_range(10, 60)
            hi = rng.rand_range(180, 400)
            prog = (
                f"WHEN flagged == true => SET 0; "
                f"WHEN score >= {score_hi} AND tier == {t1} => MUL {mul_v}; "
                f"WHEN region IN [{r1},{r2}] AND age >= {age_cut} => ADD {add_v}; "
                f"ELSE => CLAMP {lo} {hi}"
            )
            spec = [
                "Rule 1: if flagged is true, return 0.",
                f"Rule 2: else if score >= {score_hi} and tier is {t1}, return amount * {mul_v}.",
                f"Rule 3: else if region is {r1} or {r2} and age >= {age_cut}, "
                f"return amount + {add_v}.",
                f"Rule 4 (fallback): otherwise clamp amount into [{lo}, {hi}].",
            ]
        else:
            l1 = rng.pick(labels)
            l2 = rng.pick(labels)
            l3 = rng.pick(labels)
            lf = rng.pick(labels)
            flag_str = "true" if flag_val else "false"
            prog = (
                f"WHEN flagged == {flag_str} AND score < {score_lo} => TAG {l1}; "
                f"WHEN tier == {t1} AND score >= {score_hi} => TAG {l2}; "
                f"WHEN region IN [{r1},{r2}] => TAG {l3}; "
                f"ELSE => TAG {lf}"
            )
            spec = [
                f"Rule 1: if flagged is {flag_str} and score < {score_lo}, output tag '{l1}'.",
                f"Rule 2: else if tier is {t1} and score >= {score_hi}, output tag '{l2}'.",
                f"Rule 3: else if region is {r1} or {r2}, output tag '{l3}'.",
                f"Rule 4 (fallback): otherwise output tag '{lf}'.",
            ]

        test_cases: list[dict[str, Any]] = []
        for _ in range(5):
            # Draw in exact SplitMix64 order matching Rust, then insert keys alphabetically.
            v_score = rng.rand_range(0, 101)
            v_age = rng.rand_range(16, 70)
            v_amount = rng.rand_range(0, 501)
            v_tier = rng.pick(tiers)
            v_region = rng.pick(regions)
            v_flagged = (rng.next_u64() % 2) == 1
            inp = {
                "age": v_age,
                "amount": v_amount,
                "flagged": v_flagged,
                "region": v_region,
                "score": v_score,
                "tier": v_tier,
            }
            expected = eval_tpl1_program(prog, inp)
            test_cases.append({"input": inp, "expected": expected})

        prompt = (
            "Write a single-line TPL-1 policy program implementing these rules in order:\n"
            + "\n".join(spec)
            + "\nSyntax: WHEN <pred> [AND <pred>]* => <action>; ...; ELSE => <action>\n"
            "Fields: score (int), age (int), amount (int), tier (str), "
            "region (str), flagged (bool).\n"
            "Ops: ==, !=, >=, <=, >, <, IN [a,b]. "
            "Actions: SET v | ADD n | MUL n | CLAMP lo hi | TAG label."
        )
        examples.append(
            {
                "id": f"tpl1-{seed}-{idx:04d}",
                "task": "tpl1_novel_dsl",
                "prompt": prompt,
                "spec_rules": spec,
                "test_cases": test_cases,
                "reference_program": prog,
            }
        )

    digest = hashlib.sha256(
        json.dumps(examples, separators=(",", ":"), sort_keys=False).encode("utf-8")
    ).hexdigest()
    return examples, digest


@dataclass
class TrialproofDSLTask(Task):
    """Executable `TPL-1` zero-contamination policy DSL task (`tpl1_novel_dsl`)."""

    name: str = "tpl1_novel_dsl"
    jsonl_path: str | Path | None = None
    train_size: int = 1200
    dev_size: int = 400
    test_size: int = 500
    anchor_size: int = 256

    SYSTEM_INSTRUCTION = (
        "Output ONLY a single-line valid TPL-1 policy program with no markdown fences "
        "and no explanation."
    )

    def _load_examples_for_split(self, split: str, seed: int) -> list[dict[str, Any]]:
        if self.jsonl_path is not None:
            rows = [
                json.loads(line)
                for line in Path(self.jsonl_path).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            return rows
        if split == "train":
            exs, _ = generate_tpl1_examples(seed + 1001, self.train_size)
        elif split in {"dev", "val"}:
            exs, _ = generate_tpl1_examples(seed + 2002, self.dev_size)
        elif split == "anchor":
            exs, _ = generate_tpl1_examples(seed + 4004, self.anchor_size)
        else:
            exs, _ = generate_tpl1_examples(seed + 3003, self.test_size)
        return exs

    def load_split(
        self,
        split: str,
        limit: int | None = None,
        seed: int = 0,
    ) -> list[dict[str, Any]]:
        rows = self._load_examples_for_split(split, seed)
        if limit is not None:
            rows = rows[:limit]
        return rows

    def format_prompt(self, example: dict[str, Any], tokenizer: Any) -> str:
        return apply_chat_prompt(
            str(example["prompt"]),
            tokenizer,
            system=self.SYSTEM_INSTRUCTION,
        )

    def _extract_program(self, completion: str) -> str:
        txt = completion.strip()
        if "```" in txt:
            parts = txt.split("```")
            if len(parts) >= 3:
                inner = parts[1].strip()
                lines = inner.splitlines()
                if lines and lines[0].strip().lower() in {"tpl", "tpl1", "tpl-1", "text"}:
                    lines = lines[1:]
                txt = " ".join(line.strip() for line in lines if line.strip())
        return " ".join(txt.splitlines()).strip()

    def score(self, completion: str, example: dict[str, Any]) -> bool:
        prog = self._extract_program(completion)
        try:
            for tc in example["test_cases"]:
                got = eval_tpl1_program(prog, tc["input"])
                if not _eval_value_eq(got, tc["expected"]):
                    return False
        except (ValueError, KeyError, TypeError):
            return False
        return True

    def execution_error(self, completion: str, example: dict[str, Any]) -> str | None:
        """Runtime-only syntax/type error diagnostic (zero reference leakage)."""
        prog = self._extract_program(completion)
        try:
            parse_tpl1_program(prog)
            for tc in example["test_cases"]:
                eval_tpl1_program(prog, tc["input"])
        except Exception as exc:
            return f"TPL-1 error: {exc}"
        return None

    def feedback(self, completion: str, example: dict[str, Any]) -> str | None:
        """Actionable test-case feedback for `SDPO` self-distillation."""
        prog = self._extract_program(completion)
        try:
            parse_tpl1_program(prog)
        except Exception as exc:
            return f"Syntax error in TPL-1 program: {exc}"
        for idx, tc in enumerate(example["test_cases"]):
            try:
                got = eval_tpl1_program(prog, tc["input"])
            except Exception as exc:
                return f"Runtime error on test case {idx}: {exc}"
            if not _eval_value_eq(got, tc["expected"]):
                return (
                    f"Wrong output on test case {idx} (input={tc['input']}): "
                    f"got {got!r}, expected {tc['expected']!r}."
                )
        return None
