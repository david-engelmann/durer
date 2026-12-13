"""Verify single-direction spec traceability (REQ -> CTR -> TST) and zero external IDE files."""

from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SPECS_DIR = REPO_ROOT / "docs" / "specs"

REQ_RE = re.compile(r"<!--\s*REQ:(REQ-\d+)\s*-->")
CTR_RE = re.compile(r"<!--\s*CTR:(CTR-\d+)\s*->\s*(REQ-\d+)\s*-->")
TST_RE = re.compile(r"<!--\s*TST:(TST-\d+)\s*->\s*(CTR-\d+)\s*-->")

FORBIDDEN_IDE_PATHS = (
    ".agents",
    ".claude",
    ".opencode",
    ".pi",
    "GEMINI.md",
    "AGENTS.md",
    "CLAUDE.md",
    "GROK.md",
)

IGNORED_WALK_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "target",
        "node_modules",
        "runs",
        "data",
        "models",
        "build",
        "dist",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
        ".lake",
    }
)


def _parse_frontmatter(text: str) -> dict:
    assert text.startswith("---\n"), "Spec must start with YAML frontmatter"
    _, fm_raw, _ = text.split("---\n", 2)
    return yaml.safe_load(fm_raw)


def test_all_specs_have_canonical_frontmatter() -> None:
    md_files = sorted(SPECS_DIR.rglob("*.md"))
    assert len(md_files) >= 13, "Expected PRD, SDD, 2 TSDs, BDD, and 8 ADRs"
    for path in md_files:
        fm = _parse_frontmatter(path.read_text(encoding="utf-8"))
        assert "id" in fm
        assert "profile" in fm
        assert fm.get("status") in {"proposed", "accepted", "deprecated", "superseded"}


def test_single_direction_traceability_req_ctr_tst() -> None:
    reqs: set[str] = set()
    ctrs: dict[str, str] = {}
    tsts: dict[str, str] = {}

    for path in sorted(SPECS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for m in REQ_RE.finditer(text):
            reqs.add(m.group(1))
        for m in CTR_RE.finditer(text):
            ctrs[m.group(1)] = m.group(2)
        for m in TST_RE.finditer(text):
            tsts[m.group(1)] = m.group(2)

    assert len(reqs) >= 7
    assert len(ctrs) >= 17
    assert len(tsts) >= 18

    # Every CTR links to an existing REQ.
    for ctr_id, req_id in ctrs.items():
        assert req_id in reqs, f"{ctr_id} references unknown {req_id}"

    # Every REQ is covered by >= 1 CTR.
    covered_reqs = set(ctrs.values())
    assert reqs <= covered_reqs, f"Uncovered REQs: {reqs - covered_reqs}"

    # Every TST links to an existing CTR.
    for tst_id, ctr_id in tsts.items():
        assert ctr_id in ctrs, f"{tst_id} references unknown {ctr_id}"

    # All 17 CTRs across Phases 1-3 are covered by >= 1 TST.
    covered_ctrs = set(tsts.values())
    uncovered = set(ctrs.keys()) - covered_ctrs
    assert not uncovered, f"Uncovered CTRs: {uncovered}"


def test_every_tst_id_referenced_in_tests() -> None:
    declared_tsts: set[str] = set()
    for path in sorted(SPECS_DIR.glob("*.md")):
        for m in TST_RE.finditer(path.read_text(encoding="utf-8")):
            declared_tsts.add(m.group(1))
    assert len(declared_tsts) >= 18

    referenced_tsts: set[str] = set()
    tst_ref_re = re.compile(r"\bTST-\d{3}\b")
    candidate_files = [
        *(REPO_ROOT / "tests").rglob("*.py"),
        *(REPO_ROOT / "daemon").glob("*/tests/**/*.rs"),
        *(REPO_ROOT / "daemon").glob("*/src/**/*.rs"),
    ]
    for path in sorted(candidate_files):
        if path.name == "test_spec_traceability.py":
            continue
        for m in tst_ref_re.finditer(path.read_text(encoding="utf-8")):
            referenced_tsts.add(m.group(0))

    missing = sorted(declared_tsts - referenced_tsts)
    assert not missing, f"TST ID(s) not referenced by any test file: {missing}"


def test_zero_external_ide_files_in_repo() -> None:
    forbidden = frozenset(FORBIDDEN_IDE_PATHS)
    matches: list[Path] = []
    for root, dirnames, filenames in os.walk(REPO_ROOT):
        dirnames[:] = [
            d for d in dirnames if d not in IGNORED_WALK_DIRS and not d.endswith(".egg-info")
        ]
        root_path = Path(root)
        for d in dirnames:
            if d in forbidden:
                matches.append(root_path / d)
        for f in filenames:
            if f in forbidden:
                matches.append(root_path / f)
    assert not matches, f"Forbidden external IDE path(s) found: {matches}"
