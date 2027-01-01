"""Deterministic TPL-1 v2 (tpl1_novel_dsl_v2) generation and strict grading demo.

Runs completely offline with zero GPU and zero network downloads.
"""

from __future__ import annotations

from durer.tasks.tpl1_dsl import (
    TrialproofDSLV2Task,
    eval_tpl1_program,
    generate_tpl1_v2_examples,
)


def _drop_first_rule(program: str) -> str:
    clauses = [part.strip() for part in program.split(";") if part.strip()]
    return "; ".join(clauses[1:])


def main() -> int:
    seed = 3003
    sample_count = 5
    examples, manifest_sha256 = generate_tpl1_v2_examples(seed=seed, count=sample_count)
    task = TrialproofDSLV2Task()

    print(f"Task: {task.name} (grader_version={task.grader_version})")
    print(f"Seed: {seed} | Examples: {len(examples)} | SHA-256 manifest: {manifest_sha256}")
    print()

    first = examples[0]
    ref_prog = first["reference_program"]
    missing_rule_prog = _drop_first_rule(ref_prog)
    broken_prog = "WHEN flagged == true => SET 0; ELSE => BAD_ACTION 1"
    unclosed_think_prog = f"<think>drafting...\n{ref_prog}"

    print(f"Sample ID: {first['id']} ({len(first['test_cases'])} boundary-covering test cases)")
    print(f"Reference program: {ref_prog}")
    sample_tc = first["test_cases"][0]
    got_ref = eval_tpl1_program(ref_prog, sample_tc["input"])
    print(
        f"Test case 0: input={sample_tc['input']} -> "
        f"got={got_ref!r}, expected={sample_tc['expected']!r}"
    )
    print()

    candidates = [
        ("valid_reference", ref_prog, True),
        ("missing_rule_1", missing_rule_prog, False),
        ("broken_syntax", broken_prog, False),
        ("unclosed_think_tag", unclosed_think_prog, False),
    ]

    print("Strict grading results on sample 0:")
    for label, prog, expect_ok in candidates:
        ok = task.is_correct(first, prog)
        rew = task.reward(first, prog)
        err = task.execution_error(first, prog)
        fb = task.feedback(first, prog)
        print(f"  - {label:20s} is_correct={ok!s:5s} reward={rew:.2f} exec_err={err!r} feedback={fb!r}")
        assert ok is expect_ok, f"Unexpected verdict for {label}: got {ok}, expected {expect_ok}"

    # Verify 0/5 missing-rule pass rate across the entire deterministic sample
    missing_passes = sum(
        1 for ex in examples if task.is_correct(ex, _drop_first_rule(ex["reference_program"]))
    )
    ref_passes = sum(1 for ex in examples if task.is_correct(ex, ex["reference_program"]))
    print()
    print(f"Batch check ({sample_count} examples): reference={ref_passes}/{sample_count}, missing_rule_1={missing_passes}/{sample_count}")
    assert ref_passes == sample_count
    assert missing_passes == 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
