"""Self-contained HTML5 dashboard generator (`durer report`) backed by Rust `durer._native`."""

from __future__ import annotations

from pathlib import Path

from durer import _native


def generate_html_report(run_dir: str | Path, out_html: str | Path | None = None) -> Path:
    """Render a single-file HTML5/SVG dashboard for a Durer run directory via compiled Rust."""
    out_str = _native.generate_html_report(
        str(run_dir),
        str(out_html) if out_html is not None else None,
    )
    return Path(out_str)
