"""Verify single-direction spec traceability (REQ -> CTR -> TST) and zero external IDE files."""

from __future__ import annotations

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
    assert len(tsts) >= 12

    # Every CTR links to an existing REQ.
    for ctr_id, req_id in ctrs.items():
        assert req_id in reqs, f"{ctr_id} references unknown {req_id}"

    # Every REQ is covered by >= 1 CTR.
    covered_reqs = set(ctrs.values())
    assert reqs <= covered_reqs, f"Uncovered REQs: {reqs - covered_reqs}"

    # Every TST links to an existing CTR.
    for tst_id, ctr_id in tsts.items():
        assert ctr_id in ctrs, f"{tst_id} references unknown {ctr_id}"

    # Every Phase 1 CTR (CTR-001..CTR-011, CTR-014) is covered by >= 1 TST.
    phase1_ctrs = {f"CTR-{i:03d}" for i in range(1, 12)} | {"CTR-014"}
    covered_ctrs = set(tsts.values())
    assert phase1_ctrs <= covered_ctrs, f"Uncovered Phase 1 CTRs: {phase1_ctrs - covered_ctrs}"


def test_zero_external_ide_files_in_repo() -> None:
    for rel in FORBIDDEN_IDE_PATHS:
        matches = list(REPO_ROOT.rglob(rel))
        assert not matches, f"Forbidden external IDE path(s) found: {matches}"
