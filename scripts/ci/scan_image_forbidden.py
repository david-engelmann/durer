#!/usr/bin/env python3
"""Scan a container image for FORBIDDEN_IDE_PATHS from tests/test_spec_traceability.py."""

from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_spec_traceability import FORBIDDEN_IDE_PATHS  # noqa: E402


def scan_image(image: str) -> int:
    """Run `find / -xdev` inside `image` for every name in `FORBIDDEN_IDE_PATHS`."""
    predicates = " -o ".join(f"-name {shlex.quote(name)}" for name in FORBIDDEN_IDE_PATHS)
    shell_cmd = f"find / -xdev \\( {predicates} \\) -print 2>/dev/null || true"
    proc = subprocess.run(
        ["docker", "run", "--rm", "--entrypoint", "sh", image, "-c", shell_cmd],
        check=True,
        capture_output=True,
        text=True,
    )
    hits = [line for line in proc.stdout.splitlines() if line.strip()]
    if hits:
        print(
            f"FAIL: forbidden IDE/agent paths found in {image}: {hits}",
            file=sys.stderr,
        )
        return 1
    print(f"SCAN_OK {image}: 0 hits across {len(FORBIDDEN_IDE_PATHS)} forbidden paths")
    return 0


def main(argv: list[str] | None = None) -> int:
    images = (argv if argv is not None else sys.argv[1:]) or []
    if not images:
        print("Usage: scan_image_forbidden.py <image> [<image>...]", file=sys.stderr)
        return 2
    rc = 0
    for img in images:
        rc |= scan_image(img)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
