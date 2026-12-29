"""`TPL-1` (Trialproof Policy Language v1) zero-contamination task plugin.

Exact deterministic mirror of `trialproof/src/dsl.rs` — identical grammar,
evaluator, error diagnostics (for multi-turn repair / SDPO), and SplitMix64
dataset generator.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from durer.tasks.base import Task, apply_chat_prompt
from durer.train.splits import apply_split_manifest, build_split_manifest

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


def generate_tpl1_v2_examples(seed: int, count: int) -> tuple[list[dict[str, Any]], str]:
    """Generate deterministic `tpl1_novel_dsl_v2` examples matching `trialproof` (`f99a9df`).

    Uses the exact same SplitMix64 program draw as `generate_tpl1_examples` (`tpl1-v1`) with
    canonical domain constants (`tiers`, `regions`, `labels`), except tag programs draw
    4 distinct labels without replacement. Numeric programs emit 10 deterministic test cases
    and tag programs emit 9 deterministic test cases covering every rule, the ELSE fallback,
    and both sides of every threshold boundary (0/500 missing-rule pass rate).
    """
    tiers = ("bronze", "silver", "gold", "vip")
    regions = ("us", "eu", "cn", "jp")
    labels = ("allow", "review", "deny", "fast", "hold", "esc")
    rng = _SplitMix64(seed)
    examples: list[dict[str, Any]] = []

    def _make_input(
        score: int,
        age: int,
        amount: int,
        tier: str,
        region: str,
        flagged: bool,
    ) -> dict[str, Any]:
        # Alphabetical key order matching Rust serde_json::BTreeMap serialization.
        return {
            "age": age,
            "amount": amount,
            "flagged": flagged,
            "region": region,
            "score": score,
            "tier": tier,
        }

    for idx in range(count):
        mode = rng.next_u64() % 2
        score_hi = rng.rand_range(60, 92)
        score_lo = rng.rand_range(20, 55)
        age_cut = rng.rand_range(18, 45)
        r1 = rng.pick(regions)
        r2 = rng.pick(regions)
        t1 = rng.pick(tiers)
        flag_val = (rng.next_u64() % 2) == 1
        non_t1 = next(t for t in tiers if t != t1)
        non_r = next(r for r in regions if r not in (r1, r2))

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

            def _four_distinct(
                amt: int,
                _mul: int = mul_v,
                _add: int = add_v,
                _lo: int = lo,
                _hi: int = hi,
            ) -> bool:
                vals = {0, amt * _mul, amt + _add, max(_lo, min(_hi, amt))}
                return len(vals) == 4

            if _four_distinct(100):
                amt_base = 100
            else:
                amt_base = next(a for a in range(17, 501) if _four_distinct(a))

            raw_inputs = [
                # 1. Rule 1 hit (would fall through to Rule 2 if Rule 1 omitted)
                _make_input(score_hi, age_cut, amt_base, t1, r1, True),
                # 2. Rule 2 hit (would fall through to Rule 3 if Rule 2 omitted)
                _make_input(score_hi, age_cut, amt_base, t1, r1, False),
                # 3. score_hi - 1 boundary (ELSE)
                _make_input(score_hi - 1, age_cut - 1, amt_base, t1, non_r, False),
                # 4. wrong tier for Rule 2 (ELSE)
                _make_input(score_hi, age_cut - 1, amt_base, non_t1, non_r, False),
                # 5. Rule 3 hit via r1, age=age_cut (falls through to ELSE if Rule 3 omitted)
                _make_input(score_lo, age_cut, amt_base, non_t1, r1, False),
                # 6. Rule 3 hit via r2, age at age_cut
                _make_input(score_lo, age_cut, amt_base, non_t1, r2, False),
                # 7. age_cut - 1 boundary (ELSE)
                _make_input(score_lo, age_cut - 1, amt_base, non_t1, r1, False),
                # 8. wrong region for Rule 3 (ELSE)
                _make_input(score_lo, age_cut, amt_base, non_t1, non_r, False),
                # 9. ELSE clamp low bound (lo >= 10)
                _make_input(score_lo, age_cut - 1, 5, non_t1, non_r, False),
                # 10. ELSE clamp high bound (hi < 400)
                _make_input(score_lo, age_cut - 1, 500, non_t1, non_r, False),
            ]
        else:
            remaining = list(labels)
            l1 = remaining.pop(rng.rand_range(0, len(remaining)))
            l2 = remaining.pop(rng.rand_range(0, len(remaining)))
            l3 = remaining.pop(rng.rand_range(0, len(remaining)))
            lf = remaining.pop(rng.rand_range(0, len(remaining)))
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
            raw_inputs = [
                # 1. Rule 1 hit
                _make_input(score_lo - 1, 30, 100, non_t1, non_r, flag_val),
                # 2. score_lo boundary (ELSE)
                _make_input(score_lo, 30, 100, non_t1, non_r, flag_val),
                # 3. wrong flag for Rule 1 (ELSE)
                _make_input(score_lo - 1, 30, 100, non_t1, non_r, not flag_val),
                # 4. Rule 2 hit
                _make_input(score_hi, 30, 100, t1, non_r, not flag_val),
                # 5. score_hi - 1 boundary (ELSE)
                _make_input(score_hi - 1, 30, 100, t1, non_r, not flag_val),
                # 6. wrong tier for Rule 2 (ELSE)
                _make_input(score_hi, 30, 100, non_t1, non_r, not flag_val),
                # 7. Rule 3 hit via r1
                _make_input(score_lo, 30, 100, non_t1, r1, not flag_val),
                # 8. Rule 3 hit via r2
                _make_input(score_lo, 30, 100, non_t1, r2, not flag_val),
                # 9. ELSE fallback
                _make_input(score_lo, 30, 100, non_t1, non_r, not flag_val),
            ]

        test_cases = [
            {"input": inp, "expected": eval_tpl1_program(prog, inp)} for inp in raw_inputs
        ]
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
                "id": f"tpl1v2-{seed}-{idx:04d}",
                "task": "tpl1_novel_dsl_v2",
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
    max_new_tokens: int = 192
    grader_version: str = "tpl1-v2"
    jsonl_path: str | Path | None = None
    train_size: int = 1200
    dev_size: int = 400
    test_size: int = 500
    anchor_size: int = 256

    SYSTEM_INSTRUCTION = (
        "Output ONLY a single-line valid TPL-1 policy program with no markdown fences "
        "and no explanation."
    )

    @staticmethod
    def _with_task_fields(rows: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            item = dict(row)
            item.setdefault("idx", idx)
            item.setdefault("id", f"{prefix}:{idx}")
            item["question"] = str(item.get("question") or item["prompt"])
            item["answer"] = str(item.get("answer") or item["reference_program"])
            out.append(item)
        return out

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

    def split_manifest_and_splits(
        self,
        *,
        seed: int = 0,
    ) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
        if self.jsonl_path is not None:
            raw = self._with_task_fields(self._load_examples_for_split("train", seed), "train")
            train_all = raw
            test_all = self._with_task_fields(self._load_examples_for_split("test", seed), "test")
            dev_size = min(self.dev_size, max(len(train_all) - 2, 0))
            anchor_size = min(self.anchor_size, max(len(train_all) - dev_size - 1, 0))
        else:
            train_raw = self._load_examples_for_split("train", seed)
            dev_raw = self._load_examples_for_split("dev", seed)
            anchor_raw = self._load_examples_for_split("anchor", seed)
            test_raw = self._load_examples_for_split("test", seed)
            train_all = self._with_task_fields(train_raw + dev_raw + anchor_raw, "train")
            test_all = self._with_task_fields(test_raw, "test")
            dev_size = len(dev_raw)
            anchor_size = len(anchor_raw)
        manifest = build_split_manifest(
            self.name,
            train_all,
            test_all,
            seed=seed,
            dev_size=dev_size,
            anchor_size=anchor_size,
        )
        splits_map = apply_split_manifest(manifest, train_all, test_all)
        return manifest, splits_map

    def splits(self, *, seed: int = 0) -> dict[str, list[dict[str, Any]]]:
        _, splits_map = self.split_manifest_and_splits(seed=seed)
        return splits_map

    def render_prompt(self, example: dict[str, Any], tokenizer: Any) -> str:
        return apply_chat_prompt(
            tokenizer,
            self.SYSTEM_INSTRUCTION,
            str(example.get("question") or example["prompt"]),
        )

    def format_prompt(self, example: dict[str, Any], tokenizer: Any) -> str:
        return self.render_prompt(example, tokenizer)

    def extract_reference(self, example: dict[str, Any]) -> str:
        return str(example.get("reference_program") or example["answer"])

    def extract_prediction(self, completion: str) -> str | None:
        prog = self._extract_program(completion)
        return prog if prog else None

    def _extract_program(self, completion: str) -> str:
        # 1. OpenAI Harmony final-channel extraction (e.g. gpt-oss-20b)
        harmony_marker = "<|channel|>final<|message|>"
        h_idx = completion.rfind(harmony_marker)
        if h_idx != -1:
            completion = completion[h_idx + len(harmony_marker) :]
        elif "<|channel|>analysis<|message|>" in completion:
            return ""

        # 2. Strip closed reasoning tags and Inkling content marker
        for close_tag in (
            "<|content_text|>",
            "</think>",
            "</thought>",
            "<|/thought|>",
            "<|/thinking|>",
        ):
            tag_idx = completion.rfind(close_tag)
            if tag_idx != -1:
                completion = completion[tag_idx + len(close_tag) :]

        # Critical (#24): reject completions with unclosed opening reasoning tags
        for open_tag in ("<think>", "<thought>", "<|thought|>", "<|thinking|>"):
            if open_tag in completion:
                return ""

        # 3. Strip trailing special end markers at the earliest occurrence
        txt = completion.strip()
        cut = len(txt)
        for end_tok in (
            "<|return|>",
            "<|end|>",
            "<|endoftext|>",
            "<|im_end|>",
            "<|eot_id|>",
            "<|end_of_text|>",
            "</s>",
        ):
            pos = txt.find(end_tok)
            if pos != -1 and pos < cut:
                cut = pos
        txt = txt[:cut].strip()

        # 4. Handle decoded Harmony text without channel markers (`analysis...assistantfinal...`)
        if "assistantfinal" in txt:
            txt = txt[txt.rfind("assistantfinal") + len("assistantfinal") :].strip()
        elif txt.startswith("analysis"):
            return ""

        # 5. Unwrap fenced code block if present, then matching inline backticks
        if "```" in txt:
            parts = txt.split("```")
            if len(parts) >= 3:
                inner = parts[1].strip()
                lines = inner.splitlines()
                if lines and lines[0].strip().lower() in {"tpl", "tpl1", "tpl-1", "text"}:
                    lines = lines[1:]
                txt = " ".join(line.strip() for line in lines if line.strip())
        stripped_txt = txt.strip()
        if len(stripped_txt) >= 2 and stripped_txt[0] == "`" and stripped_txt[-1] == "`":
            txt = stripped_txt[1:-1].strip()

        joined = " ".join(txt.splitlines()).strip()
        if not joined:
            return joined
        try:
            parse_tpl1_program(joined)
            return joined
        except ValueError:
            pass

        # 6. Strict fallback: scan every uppercase `WHEN ` whose immediately preceding
        #    non-space character is NOT `;` (so a broken rule 1 cannot be silently dropped).
        search_pos = 0
        while True:
            pos = joined.find("WHEN ", search_pos)
            if pos == -1:
                break
            search_pos = pos + 1
            prev_idx = pos - 1
            while prev_idx >= 0 and joined[prev_idx].isspace():
                prev_idx -= 1
            if prev_idx >= 0 and joined[prev_idx] == ";":
                continue
            cand = self._trim_after_else_action(joined[pos:])
            if cand is None:
                continue
            try:
                parse_tpl1_program(cand)
                return cand
            except ValueError:
                continue

        return joined

    @staticmethod
    def _slice_from_keyword(text: str) -> str | None:
        pos = text.find("WHEN ")
        if pos == -1:
            return None
        return text[pos:].strip()

    @staticmethod
    def _trim_after_else_action(text: str) -> str | None:
        match = re.search(r"\bELSE\s*=>", text, flags=re.IGNORECASE)
        if match is None:
            return None
        prefix = text[: match.end()]
        after_tokens = text[match.end() :].strip().split()
        if not after_tokens:
            return None
        action = after_tokens[0].upper()
        if action == "CLAMP":
            n_args = 3
        elif action in {"SET", "ADD", "MUL", "TAG"}:
            n_args = 2
        else:
            return None
        if len(after_tokens) < n_args:
            return None
        kept = " ".join(after_tokens[:n_args]).rstrip(";,.`")
        return f"{prefix} {kept}".strip()

    def is_correct(self, example: dict[str, Any], completion: str) -> bool:
        prog = self._extract_program(completion)
        try:
            for tc in example["test_cases"]:
                got = eval_tpl1_program(prog, tc["input"])
                if not _eval_value_eq(got, tc["expected"]):
                    return False
        except (ValueError, KeyError, TypeError):
            return False
        return True

    def score(self, completion: str, example: dict[str, Any]) -> bool:
        return self.is_correct(example, completion)

    def reward(
        self,
        example: dict[str, Any],
        completion: str,
        *,
        truncated: bool = False,
    ) -> float:
        prog = self._extract_program(completion)
        if not prog:
            return 0.0
        if truncated and "ELSE" not in prog.upper():
            return 0.0
        try:
            parse_tpl1_program(prog)
            all_pass = True
            for tc in example["test_cases"]:
                got = eval_tpl1_program(prog, tc["input"])
                if not _eval_value_eq(got, tc["expected"]):
                    all_pass = False
        except (ValueError, KeyError, TypeError):
            return 0.0
        return 1.0 if all_pass else 0.15

    @staticmethod
    def _unpack_args(first: Any, second: Any) -> tuple[dict[str, Any], str]:
        if isinstance(first, dict):
            return first, str(second)
        return second, str(first)

    def execution_error(self, first: Any, second: Any) -> str | None:
        """Runtime-only syntax/type error diagnostic (zero reference leakage)."""
        example, completion = self._unpack_args(first, second)
        prog = self._extract_program(completion)
        try:
            parse_tpl1_program(prog)
            for tc in example["test_cases"]:
                eval_tpl1_program(prog, tc["input"])
        except Exception as exc:
            return f"TPL-1 error: {exc}"
        return None

    def feedback(self, first: Any, second: Any) -> str | None:
        """Actionable test-case feedback for `SDPO` self-distillation."""
        example, completion = self._unpack_args(first, second)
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


@dataclass
class TrialproofDSLV2Task(TrialproofDSLTask):
    """Boundary-covering `TPL-1` v2 policy DSL task (`tpl1_novel_dsl_v2`, `trialproof #4`)."""

    name: str = "tpl1_novel_dsl_v2"
    grader_version: str = "tpl1-v2"

    def _load_examples_for_split(self, split: str, seed: int) -> list[dict[str, Any]]:
        if self.jsonl_path is not None:
            return [
                json.loads(line)
                for line in Path(self.jsonl_path).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        if split == "train":
            exs, _ = generate_tpl1_v2_examples(seed + 1001, self.train_size)
        elif split in {"dev", "val"}:
            exs, _ = generate_tpl1_v2_examples(seed + 2002, self.dev_size)
        elif split == "anchor":
            exs, _ = generate_tpl1_v2_examples(seed + 4004, self.anchor_size)
        else:
            exs, _ = generate_tpl1_v2_examples(seed + 3003, self.test_size)
        return exs
