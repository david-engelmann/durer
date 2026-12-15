"""Execution-grounded Absolute Zero Reasoner (`AZR`) frontier curriculum synthesis."""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any

from durer import _native
from durer.tasks.code_pytest import run_sandboxed_python_tests
from durer.tasks.text2sql import execute_sqlite_query

MIN_HUMAN_ANCHOR_FRACTION = 0.25
DEFAULT_ZERO_SIGNAL_THRESHOLD = 0.65


def azr_proposer_reward(solve_rate: float) -> float:
    """Compute AZR proposer reward via compiled Rust `_native`."""
    return float(_native.azr_proposer_reward(solve_rate))


def evaluate_frontier_stats(
    solve_rates: list[float],
    *,
    zero_signal_threshold: float = DEFAULT_ZERO_SIGNAL_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate prompt solve-rate saturation via compiled Rust `_native`."""
    return json.loads(_native.evaluate_frontier_stats_json(solve_rates, zero_signal_threshold))


def _digest_exec(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def synthesize_azr_sql_examples(
    *,
    count: int = 8,
    seed: int = 0,
    difficulty: int = 1,
) -> list[dict[str, Any]]:
    """Synthesize execution-verified SQLite Text-to-SQL frontier tasks."""
    if count <= 0:
        return []
    rng = random.Random(seed)
    examples: list[dict[str, Any]] = []

    for i in range(count):
        family = (i + rng.randint(0, 1000)) % 4
        if family == 0:
            base_amt = rng.randint(40, 160)
            min_orders = 2 if difficulty > 1 else 1
            sql_ctx = (
                "CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, tier TEXT);\n"
                "CREATE TABLE orders "
                "(id INTEGER PRIMARY KEY, customer_id INTEGER, amount INTEGER, status TEXT);\n"
                "INSERT INTO customers VALUES "
                "(1,'Ada','pro'),(2,'Grace','pro'),(3,'Lin','free'),(4,'Alan','ent');\n"
                f"INSERT INTO orders VALUES (1,1,{base_amt},'paid'),(2,1,{base_amt + 35},'paid'),"
                f"(3,2,{base_amt - 15},'paid'),(4,3,{base_amt + 90},'refund'),"
                f"(5,4,{base_amt + 60},'paid'),(6,4,{base_amt + 10},'paid');"
            )
            ref_sql = (
                "SELECT c.name, SUM(o.amount) AS total_spend "
                "FROM customers c JOIN orders o ON c.id = o.customer_id "
                "WHERE o.status = 'paid' "
                f"GROUP BY c.id, c.name HAVING COUNT(o.id) >= {min_orders} "
                "ORDER BY total_spend DESC, c.name ASC"
            )
            prompt = (
                "Return customer names and total paid spend (`total_spend`) for customers with "
                f"at least {min_orders} paid order(s), ordered by `total_spend` descending then "
                "`name` ascending."
            )
        elif family == 1:
            cutoff = rng.randint(15, 75)
            sql_ctx = (
                "CREATE TABLE services (id INTEGER PRIMARY KEY, service_name TEXT, ring TEXT);\n"
                "CREATE TABLE deployments "
                "(id INTEGER PRIMARY KEY, service_id INTEGER, latency_ms INTEGER, ok INTEGER);\n"
                "INSERT INTO services VALUES "
                "(1,'commitd','ring0'),(2,'sandbox','ring3'),(3,'edge','ring2');\n"
                f"INSERT INTO deployments VALUES (1,1,{cutoff - 5},1),(2,1,{cutoff + 12},1),"
                f"(3,2,{cutoff + 40},0),(4,2,{cutoff + 8},1),(5,3,{cutoff - 2},1);"
            )
            ref_sql = (
                "SELECT s.service_name, MAX(d.latency_ms) AS max_latency "
                "FROM services s JOIN deployments d ON s.id = d.service_id "
                f"WHERE d.ok = 1 AND d.latency_ms >= {cutoff - 10} "
                "GROUP BY s.id, s.service_name ORDER BY max_latency DESC, s.service_name ASC"
            )
            prompt = (
                "List each service name and its maximum successful (`ok = 1`) deployment "
                f"latency (`max_latency`) among deployments with `latency_ms >= {cutoff - 10}`, "
                "ordered by `max_latency` descending."
            )
        elif family == 2:
            min_score = rng.randint(60, 80)
            sql_ctx = (
                "CREATE TABLE runs "
                "(run_id TEXT PRIMARY KEY, model_tag TEXT, score INTEGER, kl REAL);\n"
                f"INSERT INTO runs VALUES ('r1','qwen-a',{min_score + 5},0.0012),"
                f"('r2','qwen-a',{min_score + 12},0.0021),('r3','qwen-b',{min_score - 8},0.0009),"
                f"('r4','qwen-b',{min_score + 2},0.0045),('r5','gemma-a',{min_score + 9},0.0018);"
            )
            ref_sql = (
                "SELECT model_tag, AVG(score) AS avg_score "
                "FROM runs WHERE kl <= 0.003362 "
                f"GROUP BY model_tag HAVING MAX(score) >= {min_score} "
                "ORDER BY avg_score DESC, model_tag ASC"
            )
            prompt = (
                "Compute each `model_tag`'s average score (`avg_score`) across KL-compliant runs "
                f"(`kl <= 0.003362`) where its best run scored at least {min_score}, ordered by "
                "`avg_score` descending."
            )
        else:
            dept_floor = rng.randint(100, 140)
            sql_ctx = (
                "CREATE TABLE teams (id INTEGER PRIMARY KEY, dept TEXT);\n"
                "CREATE TABLE metrics "
                "(id INTEGER PRIMARY KEY, team_id INTEGER, throughput INTEGER);\n"
                "INSERT INTO teams VALUES (1,'verify'),(2,'train'),(3,'infra');\n"
                f"INSERT INTO metrics VALUES (1,1,{dept_floor + 20}),(2,1,{dept_floor + 40}),"
                f"(3,2,{dept_floor - 15}),(4,3,{dept_floor + 10}),(5,3,{dept_floor + 50});"
            )
            ref_sql = (
                "SELECT t.dept, SUM(m.throughput) AS total_tp "
                "FROM teams t JOIN metrics m ON t.id = m.team_id "
                f"WHERE m.throughput >= {dept_floor} "
                "GROUP BY t.id, t.dept ORDER BY total_tp DESC LIMIT 2"
            )
            prompt = (
                "Find the top 2 departments by total throughput (`total_tp`) counting records with "
                f"`throughput >= {dept_floor}`."
            )

        ok, rows, err = execute_sqlite_query(sql_ctx, ref_sql)
        if not ok or not rows:
            raise RuntimeError(f"AZR SQL verification failed for synthesized sample {i}: {err}")

        question = (
            f"SQLite schema and seed statements:\n```sql\n{sql_ctx}\n```\n\nRequest: {prompt}"
        )
        exec_hash = _digest_exec({"sql_context": sql_ctx, "ref_sql": ref_sql, "rows": rows})
        examples.append(
            {
                "idx": i,
                "id": f"azr_sql:{seed}:{i}",
                "question": question,
                "answer": f"```sql\n{ref_sql}\n```",
                "sql_context": sql_ctx,
                "reference_sql": ref_sql,
                "provenance": "azr_synthetic",
                "regime": "sql_frontier",
                "exec_sha256": exec_hash,
                "meta": {"domain": "azr_sql", "difficulty": int(difficulty)},
            }
        )
    return examples


def synthesize_azr_code_examples(
    *,
    count: int = 6,
    seed: int = 0,
    regimes: tuple[str, ...] = ("deduction", "abduction", "induction"),
) -> list[dict[str, Any]]:
    """Synthesize sandbox-verified AZR `(program, input, output)` code tasks across regimes."""
    if count <= 0:
        return []
    rng = random.Random(seed)
    examples: list[dict[str, Any]] = []

    for i in range(count):
        regime = regimes[i % len(regimes)]
        if regime == "deduction":
            k = rng.randint(2, 9)
            mod = rng.randint(3, 7)
            fn = "azr_weighted_prefix_sum"
            question = (
                f"[AZR Deduction] Implement `{fn}(nums: list[int]) -> int` returning the sum of "
                f"elements `x` in `nums` (at index `idx`) satisfying `(x + idx) % {mod} == 0`, "
                f"multiplied by {k}."
            )
            ref = (
                f"def {fn}(nums: list[int]) -> int:\n"
                f"    return {k} * sum(x for idx, x in enumerate(nums) if (x + idx) % {mod} == 0)\n"
            )
            exp1 = k * sum(x for idx, x in enumerate([0, 1, 2, 3, 4, 5]) if (x + idx) % mod == 0)
            s2 = [mod, mod - 1, 10, 12]
            exp2 = k * sum(x for idx, x in enumerate(s2) if (x + idx) % mod == 0)
            test_code = (
                f"assert {fn}([]) == 0\n"
                f"assert {fn}([0, 1, 2, 3, 4, 5]) == {exp1}\n"
                f"assert {fn}({s2}) == {exp2}\n"
            )
        elif regime == "abduction":
            shift = rng.randint(3, 17)
            fn = "azr_recover_preimage"
            question = (
                f"[AZR Abduction] Forward program `f(x) = (x * 2) + {shift}` mapped integers to "
                f"targets. Implement `{fn}(target: int) -> int` returning a valid integer "
                "pre-image `x` such that `f(x) == target`."
            )
            ref = f"def {fn}(target: int) -> int:\n    return (target - {shift}) // 2\n"
            t1 = 4 * 2 + shift
            t2 = (-7) * 2 + shift
            test_code = (
                f"for t in ({shift}, {t1}, {t2}):\n"
                f"    x = {fn}(t)\n"
                f"    assert isinstance(x, int) and (x * 2) + {shift} == t\n"
            )
        else:
            slope = rng.randint(2, 6)
            bias = rng.randint(1, 11)
            fn = "azr_induce_sequence"
            pairs = [(n, slope * n * n + bias) for n in range(4)]
            question = (
                f"[AZR Induction] Given observed I/O pairs {pairs}, infer the integer program and "
                f"implement `{fn}(n: int) -> int` matching all observed and held-out inputs."
            )
            ref = f"def {fn}(n: int) -> int:\n    return {slope} * (n * n) + {bias}\n"
            cases = pairs + [(5, slope * 25 + bias), (-3, slope * 9 + bias)]
            test_code = f"for n, out in {cases}:\n    assert {fn}(n) == out\n"

        ok, err = run_sandboxed_python_tests(ref, test_code, timeout_s=2.0)
        if not ok:
            raise RuntimeError(f"AZR code verification failed for sample {i} ({regime}): {err}")

        exec_hash = _digest_exec({"ref": ref, "test_code": test_code, "regime": regime})
        examples.append(
            {
                "idx": i,
                "id": f"azr_code:{regime}:{seed}:{i}",
                "question": question,
                "answer": f"```python\n{ref.rstrip()}\n```",
                "entry_point": fn,
                "test_code": test_code,
                "provenance": "azr_synthetic",
                "regime": regime,
                "exec_sha256": exec_hash,
            }
        )
    return examples


def build_frontier_curriculum(
    human_examples: list[dict[str, Any]],
    synthetic_examples: list[dict[str, Any]],
    *,
    target_n: int,
    min_human_fraction: float = MIN_HUMAN_ANCHOR_FRACTION,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Combine human golden and AZR synthetic examples through Rust's `>= 25%` provenance floor."""
    human_by_id: dict[str, dict[str, Any]] = {}
    human_ids: list[str] = []
    for pos, ex in enumerate(human_examples):
        ex_id = str(ex.get("id", f"human:{pos}"))
        if ex_id not in human_by_id:
            tagged = dict(ex)
            tagged.setdefault("provenance", "human_golden")
            human_by_id[ex_id] = tagged
            human_ids.append(ex_id)

    syn_by_id: dict[str, dict[str, Any]] = {}
    syn_ids: list[str] = []
    for pos, ex in enumerate(synthetic_examples):
        ex_id = str(ex.get("id", f"azr:{pos}"))
        if ex_id not in syn_by_id and ex_id not in human_by_id:
            tagged = dict(ex)
            tagged["provenance"] = "azr_synthetic"
            syn_by_id[ex_id] = tagged
            syn_ids.append(ex_id)

    mix = json.loads(
        _native.mix_curriculum_provenance_json(
            human_ids,
            syn_ids,
            int(target_n),
            float(min_human_fraction),
            int(seed),
        )
    )
    mixed_examples: list[dict[str, Any]] = []
    for item in mix["items"]:
        item_id = str(item["id"])
        src = human_by_id.get(item_id) or syn_by_id[item_id]
        copied = dict(src)
        copied["provenance"] = str(item["provenance"])
        mixed_examples.append(copied)
    return mixed_examples, mix
