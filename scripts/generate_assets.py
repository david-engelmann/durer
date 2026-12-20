#!/usr/bin/env python3
"""Draw the README and docs figures in docs/assets/ from the committed run artifacts.

The charts read their numbers from docs/fleet/artifacts/ and configs/; none are typed in by
hand. Every figure is drawn twice, for GitHub's light and dark themes, as SVG, then rasterised
to a PNG at twice its size with headless Chrome. Set CHROME to the browser binary if it is not
at the default macOS location.

    python3 scripts/generate_assets.py                   # write every PNG
    python3 scripts/generate_assets.py --only four-rings # one figure
    python3 scripts/generate_assets.py --svg-dir out/    # also keep the SVGs

The PNGs without a -light or -dark suffix in docs/assets/ are frozen: the README published
with version 0.5.0 on PyPI and crates.io links to them, so they stay as they were.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
ARTIFACTS = REPO_ROOT / "docs" / "fleet" / "artifacts"
PUSH_DIR = ARTIFACTS / "campaign_2026-12-18_push"
EVAL_8B = ARTIFACTS / "campaign_2026-12-17" / "eval_dev" / "qwen3-8b" / "summary.json"
LOOP_CONFIG = "loop_text2sql_compound_hot.yaml"
DEFAULT_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"
MONO = "ui-monospace, 'SF Mono', SFMono-Regular, Menlo, Consolas, monospace"


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    panel: str
    border: str
    ink: str
    ink2: str
    grid: str
    axis: str
    blue: str
    orange: str
    red: str
    violet: str
    amber: str
    green: str
    aqua: str


# Series colours are steps of the dataviz reference palette, validated against each surface
# (scripts/validate_palette.js in the dataviz skill): blue/orange and blue/red pass every check.
LIGHT = Theme(
    name="light",
    surface="#ffffff",
    panel="#f6f8fa",
    border="#d0d7de",
    ink="#1f2328",
    ink2="#59636e",
    grid="#eaeef2",
    axis="#afb8c1",
    blue="#257de0",
    orange="#f47230",
    red="#ec4647",
    violet="#6a4ce2",
    amber="#d28e05",
    green="#008a17",
    aqua="#00a888",
)
DARK = Theme(
    name="dark",
    surface="#0d1117",
    panel="#161b22",
    border="#30363d",
    ink="#e6edf3",
    ink2="#9198a1",
    grid="#21262d",
    axis="#3d444d",
    blue="#338ced",
    orange="#e76624",
    red="#eb6263",
    violet="#9887ef",
    amber="#d28e05",
    green="#0aac23",
    aqua="#00a888",
)


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------


def _ledger(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _stage(rows: list[dict[str, Any]], rnd: int, name: str) -> dict[str, Any] | None:
    for row in rows:
        if row["round"] == rnd and row["stage"] == name:
            return row
    return None


def _metrics(rows: list[dict[str, Any]], rnd: int, name: str) -> dict[str, Any]:
    row = _stage(rows, rnd, name)
    if row is None:
        raise KeyError(f"round {rnd} has no {name} stage")
    return row["metrics"]


@dataclass(frozen=True)
class Round:
    seed: int
    rnd: int
    cand_dev: float
    delta_pts: float
    z: float
    wins: int
    losses: int
    tv_vs_base: float
    kl_vs_base: float
    per_round_tv_cap: float
    promoted: bool


def load_compounding() -> list[Round]:
    """The three hot-schedule rounds of both seeds (TRAINING_RESULTS.md section 11)."""
    out: list[Round] = []
    for seed in (0, 1):
        rows = _ledger(PUSH_DIR / "compound_hot" / f"seed_{seed}_ledger.jsonl")
        summary = json.loads(
            (PUSH_DIR / "compound_hot" / f"seed_{seed}_loop_summary.json").read_text()
        )
        counts = {r["round"]: r for r in summary["sequential_e_process"]["rounds"]}
        for rnd in (1, 2, 3):
            gate = _metrics(rows, rnd, "gate")
            drift = _metrics(rows, rnd, "drift_precheck")
            promote = _stage(rows, rnd, "promote_base")
            out.append(
                Round(
                    seed=seed,
                    rnd=rnd,
                    cand_dev=_metrics(rows, rnd, "cand_dev_eval")["accuracy"],
                    delta_pts=100.0 * gate["delta"],
                    z=gate["z"],
                    wins=counts[rnd]["discordant_gain"],
                    losses=counts[rnd]["discordant_loss"],
                    tv_vs_base=drift["drift"]["tv_vs_base"],
                    kl_vs_base=drift["drift"]["kl_vs_base"],
                    per_round_tv_cap=drift["per_round_tv_cap"],
                    promoted=promote is not None and promote["status"] == "ok",
                )
            )
    return out


def load_base_dev() -> float:
    rows = _ledger(PUSH_DIR / "compound_hot" / "seed_0_ledger.jsonl")
    return _metrics(rows, 1, "base_dev_eval")["accuracy"]


def load_reference_dev() -> dict[str, float]:
    """Untrained larger models on the same 2,000 dev rows (same split manifest hash)."""
    ladder = _ledger(PUSH_DIR / "ladder_1_7b_x32" / "seed_0_ledger.jsonl")
    return {
        "Qwen3-1.7B": _metrics(ladder, 1, "base_dev_eval")["accuracy"],
        "Qwen3-8B": json.loads(EVAL_8B.read_text())["accuracy"],
    }


def config_value(name: str, key: str) -> float:
    """Read `key` from a loop config, following its `extends:` chain (no YAML dependency)."""
    path = REPO_ROOT / "configs" / name
    while True:
        text = path.read_text()
        m = re.search(rf"^\s*{re.escape(key)}:\s*([0-9.]+)", text, re.MULTILINE)
        if m:
            return float(m.group(1))
        parent = re.search(r"^extends:\s*(\S+)", text, re.MULTILINE)
        if not parent:
            raise KeyError(f"{key} is not set in {name} or the configs it extends")
        path = path.parent / parent.group(1)


def pct(x: float) -> str:
    """A rate as a percentage with one decimal, rounded half up as the docs do (0.5795: 58.0%)."""
    return f"{math.floor(x * 1000 + 0.5 + 1e-9) / 10:.1f}%"


# --------------------------------------------------------------------------------------------
# SVG primitives
# --------------------------------------------------------------------------------------------


class Svg:
    def __init__(self, width: int, height: int, theme: Theme) -> None:
        self.w, self.h, self.t = width, height, theme
        self.defs: list[str] = []
        self.parts: list[str] = [
            f'<rect width="{width}" height="{height}" fill="{theme.surface}"/>'
        ]

    def add(self, s: str) -> None:
        self.parts.append(s)

    def text(
        self,
        x: float,
        y: float,
        s: str,
        *,
        size: float = 15,
        color: str | None = None,
        weight: int = 400,
        anchor: str = "start",
        mono: bool = False,
        tabular: bool = False,
        halo: bool = False,
    ) -> None:
        fam = MONO if mono else SANS
        style = "font-variant-numeric: tabular-nums;" if tabular else ""
        extra = (
            f' stroke="{self.t.surface}" stroke-width="5" stroke-linejoin="round" '
            'paint-order="stroke"'
            if halo
            else ""
        )
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color or self.t.ink}" text-anchor="{anchor}" '
            f'style="{style}"{extra}>{escape(s)}</text>'
        )

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str,
        *,
        width: float = 1.0,
        dash: str | None = None,
        cap: str = "butt",
    ) -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
            f'stroke-width="{width}" stroke-linecap="{cap}"{d}/>'
        )

    def polyline(self, pts: list[tuple[float, float]], color: str, *, width: float = 2.5) -> None:
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        self.add(
            f'<path d="{d}" stroke="{color}" stroke-width="{width}" fill="none" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str,
        stroke: str | None = None,
        rx: float = 0,
        sw: float = 1.0,
    ) -> None:
        s = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
            f'fill="{fill}"{s}/>'
        )

    def dot(self, x: float, y: float, r: float, fill: str) -> None:
        """A marker with a 2px ring in the surface colour, so it reads where lines cross."""
        self.add(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r + 2}" fill="{self.t.surface}"/>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}"/>'
        )

    def bar_h(self, x0: float, x1: float, yc: float, h: float, fill: str, r: float = 4.0) -> None:
        """A horizontal bar from baseline x0 to x1, rounded at the data end only."""
        top, bot = yc - h / 2, yc + h / 2
        if abs(x1 - x0) < 2 * r:
            self.rect(min(x0, x1), top, abs(x1 - x0), h, fill=fill)
            return
        s = 1 if x1 > x0 else -1
        e = x1 - s * r
        sweep = 1 if s > 0 else 0
        self.add(
            f'<path d="M{x0:.1f},{top:.1f} L{e:.1f},{top:.1f} '
            f"A{r},{r} 0 0 {sweep} {x1:.1f},{top + r:.1f} L{x1:.1f},{bot - r:.1f} "
            f'A{r},{r} 0 0 {sweep} {e:.1f},{bot:.1f} L{x0:.1f},{bot:.1f} Z" fill="{fill}"/>'
        )

    def arrow(self, pts: list[tuple[float, float]], color: str, *, width: float = 1.75) -> None:
        mid = f"head-{color.lstrip('#')}"
        if not any(mid in d for d in self.defs):
            self.defs.append(
                f'<marker id="{mid}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" '
                f'markerHeight="7" orient="auto-start-reverse"><path d="M0,1 L10,5 L0,9 z" '
                f'fill="{color}"/></marker>'
            )
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        self.add(
            f'<path d="{d}" stroke="{color}" stroke-width="{width}" fill="none" '
            f'stroke-linejoin="round" marker-end="url(#{mid})"/>'
        )

    def render(self) -> str:
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}">'
        )
        defs = f"<defs>{''.join(self.defs)}</defs>" if self.defs else ""
        return "\n".join([head, defs, *self.parts, "</svg>"]) + "\n"


def header(svg: Svg, title: str, subtitle: list[str], *, x: float = 40) -> float:
    """Title and subtitle; returns the y below them."""
    svg.text(x, 54, title, size=26, weight=650)
    y = 86.0
    for line in subtitle:
        svg.text(x, y, line, size=16, color=svg.t.ink2)
        y += 23
    return y


def footer(svg: Svg, lines: list[str], *, x: float = 40) -> None:
    y = svg.h - 24 - 20 * (len(lines) - 1)
    for line in lines:
        svg.text(x, y, line, size=13.5, color=svg.t.ink2)
        y += 20


SOURCE = "Source: docs/fleet/artifacts/campaign_2026-12-18_push."


# --------------------------------------------------------------------------------------------
# Figure: dev accuracy after each promoted round
# --------------------------------------------------------------------------------------------


def fig_compounding(t: Theme, rounds: list[Round], base: float, refs: dict[str, float]) -> Svg:
    svg = Svg(1000, 640, t)
    finals = {s: [r for r in rounds if r.seed == s and r.promoted][-1] for s in (0, 1)}
    top = header(
        svg,
        f"Three gated rounds took Qwen3-0.6B from {pct(base)[:2]}% to "
        f"{pct(finals[0].cand_dev)[:2]}% on text2sql",
        [
            "Accuracy on the same 2,000 held-out dev rows after each promoted round. Each",
            "promotion also won a paired test on a fresh 1,750-row slice no run had read.",
        ],
    )

    ly = top + 20
    lx = 40.0
    colors = {0: t.blue, 1: t.orange}
    for seed in (0, 1):
        svg.line(lx, ly - 5, lx + 24, ly - 5, colors[seed], width=2.5, cap="round")
        svg.text(lx + 32, ly, f"Seed {seed}", size=15)
        lx += 112
    svg.line(lx, ly - 5, lx + 24, ly - 5, t.ink2, width=1.5, dash="6 4")
    svg.text(lx + 32, ly, "Larger Qwen3 models, untrained, same rows", size=15)

    x0, x1 = 84.0, 790.0
    y0, y1 = ly + 36, 548.0
    lo, hi = 40.0, 70.0

    def ys(v: float) -> float:
        return y1 - (v * 100 - lo) / (hi - lo) * (y1 - y0)

    xs = [x0 + 48 + i * (x1 - x0 - 96) / 3 for i in range(4)]
    for tick in range(int(lo), int(hi) + 1, 5):
        y = ys(tick / 100)
        svg.line(x0, y, x1, y, t.axis if tick == lo else t.grid)
        svg.text(x0 - 10, y + 5, f"{tick}%", size=14, color=t.ink2, anchor="end", tabular=True)
    for x, c in zip(xs, ["Base", "Round 1", "Round 2", "Round 3"], strict=True):
        svg.text(x, y1 + 28, c, size=15, color=t.ink2, anchor="middle")

    # Reference lines: full plot width, ending in their name and number.
    for name, v in refs.items():
        y = ys(v)
        svg.line(x0, y, x1, y, t.ink2, width=1.5, dash="6 4")
        svg.text(x1 + 12, y + 5, f"{name}  {pct(v)}", size=15, weight=600)

    series = {
        s: [(xs[0], base)] + [(xs[r.rnd], r.cand_dev) for r in rounds if r.seed == s and r.promoted]
        for s in (0, 1)
    }
    for s in (1, 0):
        svg.polyline([(x, ys(v)) for x, v in series[s]], colors[s])
    for s in (1, 0):
        for x, v in series[s][1:]:
            svg.dot(x, ys(v), 5, colors[s])
    svg.dot(xs[0], ys(base), 5, t.ink2)
    svg.text(xs[0] - 14, ys(base) + 5, pct(base), size=15, weight=600, anchor="end")

    # Seed 1 has no round-2 point: that candidate was rejected and round 3 trained from round 1.
    rej = next(r for r in rounds if r.seed == 1 and not r.promoted)
    ay = (ys(series[1][1][1]) + ys(series[1][2][1])) / 2 + 36
    svg.text(
        xs[rej.rnd],
        ay,
        f"Seed 1's round-{rej.rnd} candidate was vetoed",
        size=13.5,
        color=t.ink2,
        anchor="middle",
        halo=True,
    )
    svg.text(
        xs[rej.rnd],
        ay + 19,
        "by a false alarm; its round 3 trained from round 1",
        size=13.5,
        color=t.ink2,
        anchor="middle",
        halo=True,
    )

    # End labels: a colour key beside ink text, one above and one below the shared end point.
    ex = xs[3] + 16
    for seed, dy in ((0, -10), (1, 18)):
        y = ys(finals[seed].cand_dev) + dy
        svg.add(f'<circle cx="{ex + 4:.1f}" cy="{y - 5:.1f}" r="4.5" fill="{colors[seed]}"/>')
        svg.text(ex + 15, y, f"Seed {seed}  {pct(finals[seed].cand_dev)}", size=15, weight=600)

    footer(svg, [f"Qwen3-0.6B, LoRA r = 8, hot schedule, NVIDIA L4, 2026-12-18. {SOURCE}"])
    return svg


# --------------------------------------------------------------------------------------------
# Figure: wins and losses on each test read
# --------------------------------------------------------------------------------------------


def fig_paired_reads(t: Theme, rounds: list[Round]) -> Svg:
    row_h = 50
    svg = Svg(1000, 226 + len(rounds) * row_h + 50, t)
    wins = sum(r.wins for r in rounds)
    losses = sum(r.losses for r in rounds)
    z_pool = (wins - losses) / math.sqrt(wins + losses)
    top = header(
        svg,
        f"All six test reads favored the new adapter: {wins:,} rows won, {losses:,} lost",
        [
            "Rows of each fresh 1,750-row test slice that only the candidate answered correctly",
            f"(won) or only its parent did (lost). Pooled paired z = {z_pool:.1f}; the gate needs "
            "z ≥ 2 on each read.",
        ],
    )

    label_x, center, scale = 40.0, 300.0, 0.98
    col_gain, col_z, col_out = 750.0, 836.0, 864.0
    hy = top + 34
    for x, s, anchor in (
        (center - 12, "Lost", "end"),
        (center + 12, "Won", "start"),
        (col_gain, "Gain", "end"),
        (col_z, "z", "end"),
        (col_out, "Outcome", "start"),
    ):
        svg.text(x, hy, s, size=14, color=t.ink2, anchor=anchor, weight=600)

    y = hy + 16
    svg.line(center, y, center, y + len(rounds) * row_h, t.axis)
    prev = rounds[0].seed
    for r in rounds:
        if r.seed != prev:
            svg.line(label_x, y, svg.w - 40, y, t.grid)
            prev = r.seed
        yc = y + row_h / 2
        svg.text(label_x, yc + 5, f"Seed {r.seed}, round {r.rnd}", size=15)
        svg.bar_h(center + 1, center + 1 + r.wins * scale, yc, 22, t.blue)
        svg.bar_h(center - 1, center - 1 - r.losses * scale, yc, 22, t.red)
        svg.text(center + 10 + r.wins * scale, yc + 5, f"{r.wins}", size=14.5, tabular=True)
        svg.text(
            center - 10 - r.losses * scale,
            yc + 5,
            f"{r.losses}",
            size=14.5,
            anchor="end",
            tabular=True,
        )
        svg.text(col_gain, yc + 5, f"+{r.delta_pts:.1f} pts", size=15, anchor="end", tabular=True)
        svg.text(col_z, yc + 5, f"{r.z:.1f}", size=15, anchor="end", tabular=True)
        if r.promoted:
            svg.text(col_out, yc + 5, "✓ promoted", size=15)
        else:
            svg.text(col_out, yc - 2, "✕ vetoed", size=15)
            svg.text(col_out, yc + 16, "false alarm", size=13, color=t.ink2)
        y += row_h

    footer(
        svg,
        [
            "Each read compares a candidate with the adapter it trained from. Seed 1's round 3",
            f"trained from its round 1. Qwen3-0.6B, text2sql_heldout. {SOURCE}",
        ],
    )
    return svg


# --------------------------------------------------------------------------------------------
# Figure: drift from the base against the Lean-checked cap
# --------------------------------------------------------------------------------------------


def fig_drift(t: Theme, rounds: list[Round], *, cap: float) -> Svg:
    promoted = [r for r in rounds if r.promoted]
    per_round = {r.per_round_tv_cap for r in rounds}
    assert len(per_round) == 1, per_round
    per_round_cap = per_round.pop()
    row_h = 42
    svg = Svg(1000, 340 + len(promoted) * row_h, t)
    peak = max(r.tv_vs_base for r in promoted)
    max_kl = max(r.kl_vs_base for r in rounds)
    top = header(
        svg,
        f"Drift from the base peaked at {peak:.3f}, about a third of its {cap:.3f} cap",
        [
            "Mean total-variation distance from the base model on 512 fixed anchor prompts,",
            "measured before each round's test slice was opened.",
        ],
    )

    label_x, x0, x1, vmax = 40.0, 200.0, 900.0, 0.25

    def xs(v: float) -> float:
        return x0 + v / vmax * (x1 - x0)

    y_first = top + 64
    y_last = y_first + len(promoted) * row_h
    for tick in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25):
        svg.line(xs(tick), y_first, xs(tick), y_last, t.axis if tick == 0 else t.grid)
        svg.text(
            xs(tick),
            y_last + 24,
            f"{tick:.2f}",
            size=14,
            color=t.ink2,
            anchor="middle",
            tabular=True,
        )
    y = y_first
    for r in promoted:
        yc = y + row_h / 2
        svg.text(label_x, yc + 5, f"Seed {r.seed}, round {r.rnd}", size=15)
        svg.bar_h(x0, xs(r.tv_vs_base), yc, 20, t.blue)
        svg.text(
            xs(r.tv_vs_base) + 10, yc + 5, f"{r.tv_vs_base:.3f}", size=14.5, tabular=True, halo=True
        )
        y += row_h
    svg.line(xs(cap), y_first - 24, xs(cap), y_last, t.ink2, width=1.5, dash="6 4")
    svg.text(
        xs(cap), y_first - 32, f"Lean-checked cap  {cap:.3f}", size=15, weight=600, anchor="middle"
    )

    pinsker = math.sqrt(max_kl / 2)
    footer(
        svg,
        [
            "The cap is the theorem MultiRoundEnvelope.measured_three_round_cap: three rounds that",
            f"each move at most {per_round_cap:.3f} from their parent stay under {cap:.3f} "
            "in total. KL from the base reached",
            f"{max_kl:.2f} nats, where a Pinsker bound would only promise TV under {pinsker:.2f}. "
            f"{SOURCE}",
        ],
    )
    return svg


# --------------------------------------------------------------------------------------------
# Diagrams
# --------------------------------------------------------------------------------------------


def stage_card(
    svg: Svg,
    x: float,
    y: float,
    w: float,
    h: float,
    accent: str,
    num: str,
    title: str,
    body: list[str],
) -> None:
    t = svg.t
    svg.rect(x, y, w, h, fill=t.panel, stroke=t.border, rx=10)
    svg.add(
        f'<path d="M{x},{y + 10} A10,10 0 0 1 {x + 10},{y} L{x + w - 10},{y} '
        f'A10,10 0 0 1 {x + w},{y + 10} L{x + w},{y + 5} L{x},{y + 5} Z" fill="{accent}"/>'
    )
    svg.text(x + 16, y + 36, num, size=15, weight=700, color=t.ink2, mono=True)
    svg.text(x + 38, y + 36, title, size=15, weight=700, mono=True)
    by = y + 64
    for line in body:
        svg.text(x + 16, by, line, size=15, color=t.ink2)
        by += 22


def fig_loop(t: Theme) -> Svg:
    svg = Svg(1100, 700, t)
    top = header(
        svg,
        "One round of the gated loop",
        [
            "Each stage is written to a crash-safe ledger. A round promotes only if every check",
            "passes; a failed check keeps the parent adapter and records why.",
        ],
    )
    ly = top + 16
    lx = 40.0
    for color, label in (
        (t.green, "Rings 2–3: train"),
        (t.blue, "Ring 1: judge"),
        (t.amber, "Ring 0: commit"),
    ):
        svg.rect(lx, ly - 11, 22, 6, fill=color, rx=2)
        svg.text(lx + 30, ly, label, size=15)
        lx += 190

    gap, h = 22.0, 138.0
    w = (svg.w - 80 - 3 * gap) / 4
    xs = [40 + i * (w + gap) for i in range(4)]
    r1 = ly + 30
    r2 = r1 + h + 86
    # Numbers are the flagship text2sql settings (configs/loop_text2sql_compound_hot.yaml).
    row1 = [
        (
            "1",
            "split_manifest",
            ["Hashed train, dev and", "anchor splits; probe the", "grader with a blind query"],
            t.green,
        ),
        (
            "2",
            "train",
            ["RFT or GRPO on LoRA,", "starting from the parent,", "KL penalty toward it"],
            t.green,
        ),
        (
            "3",
            "select_checkpoint",
            ["Latest step inside the", "round's KL budget,", "measured vs the parent"],
            t.green,
        ),
        (
            "4",
            "cand_dev_eval",
            ["Must beat the parent on", "2,000 dev rows, before", "any test row is read"],
            t.blue,
        ),
    ]
    row2 = [  # drawn right to left: 5 sits under 4, and 8 under 1
        (
            "5",
            "drift_precheck",
            ["Mean TV from the parent", "≤ 0.068 on 512 fixed", "anchor prompts"],
            t.blue,
        ),
        (
            "6",
            "gate",
            ["Fresh 1,750-row slice:", "paired z ≥ 2, total drift", "from the base ≤ 0.205"],
            t.blue,
        ),
        (
            "7",
            "retention_eval",
            ["gsm8k (500), code (27):", "veto a real loss over", "5 points (exact sign test)"],
            t.blue,
        ),
        (
            "8",
            "promote_base",
            ["Solution.lean static gate,", "signed receipt; the", "candidate becomes parent"],
            t.amber,
        ),
    ]
    for x, (num, title, body, acc) in zip(xs, row1, strict=True):
        stage_card(svg, x, r1, w, h, acc, num, title, body)
    for x, (num, title, body, acc) in zip(reversed(xs), row2, strict=True):
        stage_card(svg, x, r2, w, h, acc, num, title, body)

    a = t.ink2
    for i in range(3):
        svg.arrow([(xs[i] + w + 3, r1 + h / 2), (xs[i + 1] - 4, r1 + h / 2)], a)
        svg.arrow([(xs[i + 1] - 3, r2 + h / 2), (xs[i] + w + 4, r2 + h / 2)], a)
    svg.arrow([(xs[3] + w / 2, r1 + h + 4), (xs[3] + w / 2, r2 - 5)], a)
    loop_x = xs[0] + w / 2
    svg.arrow([(loop_x, r2 - 4), (loop_x, r1 + h + 5)], t.amber, width=2.25)
    svg.text(
        loop_x + 14,
        (r1 + h + r2) / 2 + 6,
        "Next round: the promoted adapter is the new parent",
        size=15,
        weight=600,
    )

    fy = r2 + h + 30
    notes = [
        ("Fail closed", ["A rejected round logs why;", "the parent keeps serving."]),
        ("Test rows are scarce", ["Stages 4 and 5 run before", "the test slice is opened."]),
        ("Crash-safe", ["--resume restarts at the", "last finished stage."]),
    ]
    nw = (svg.w - 80 - 2 * 22) / 3
    for i, (head, body) in enumerate(notes):
        x = 40 + i * (nw + 22)
        svg.rect(x, fy, nw, 82, fill=t.panel, stroke=t.border, rx=10)
        svg.text(x + 16, fy + 28, head, size=15, weight=700)
        for j, line in enumerate(body):
            svg.text(x + 16, fy + 52 + j * 20, line, size=14.5, color=t.ink2)
    return svg


def fig_architecture(t: Theme) -> Svg:
    svg = Svg(1200, 1170, t)
    header(
        svg,
        "Durer's four rings",
        [
            "Training and search (Rings 2–3) cannot promote their own work. The gate (Ring 1) and",
            "the signed commit (Ring 0) decide which adapter is served.",
        ],
    )
    lx, lw = 40.0, 790.0

    def ring(
        y: float, accent: str, title: str, badge: str, boxes: list[tuple[str, list[str]]]
    ) -> float:
        h = 196.0
        svg.rect(lx, y, lw, h, fill=t.surface, stroke=accent, rx=14, sw=2)
        svg.text(lx + 22, y + 34, title, size=19, weight=700)
        svg.text(lx + 22, y + 58, badge, size=13, color=t.ink2, mono=True)
        gap = 16.0
        iw = (lw - 44 - gap) / 2
        for i, (head, lines) in enumerate(boxes):
            bx, by = lx + 22 + i * (iw + gap), y + 76
            svg.rect(bx, by, iw, h - 96, fill=t.panel, stroke=t.border, rx=10)
            svg.text(bx + 16, by + 28, head, size=14, weight=700, mono=True)
            for j, line in enumerate(lines):
                svg.text(bx + 16, by + 54 + j * 21, line, size=14.5, color=t.ink2)
        return y + h

    def link(y_from: float, y_to: float, label: str) -> None:
        svg.arrow([(lx + 200, y_from + 3), (lx + 200, y_to - 5)], t.ink2)
        svg.text(lx + 216, (y_from + y_to) / 2 + 5, label, size=14.5, color=t.ink2)

    gap_y = 56.0
    y3 = 138.0
    e3 = ring(
        y3,
        t.violet,
        "Ring 3: micro-harness and policy rollouts",
        "UID 10030+ · networkless · ephemeral",
        [
            (
                "durer::self_hpo + durer/loop",
                ["EVOLVE-BLOCK edits, an AIDE-85", "UCB1 bandit, failure memory"],
            ),
            (
                "durer-sandbox",
                ["bwrap, Landlock ABI ≥ 4, seccomp", "(no AF_UNIX), zero-swap cgroups"],
            ),
        ],
    )
    y1 = e3 + gap_y
    link(e3, y1, "Bounded proposals only: no private test rows, no keys")
    e1 = ring(
        y1,
        t.blue,
        "Ring 1: promotion gate and formal checks",
        "UID 10010 · networkless · read-only specs",
        [
            ("durer/train/gate.py", ["Paired z ≥ 2, exact McNemar,", "drift caps, retention veto"]),
            ("formal_lean/DurerVerify", ["15 Lean modules, no sorry,", "axioms audited in CI"]),
        ],
    )
    y0 = e1 + gap_y
    link(e1, y0, "AF_UNIX + SO_PEERCRED, two Ed25519 witness signatures")
    e0 = ring(
        y0,
        t.amber,
        "Ring 0: commit control plane (trusted base)",
        "UID 10000 · mode 0600 keys · immutable",
        [
            ("durer-commitd", ["Dual-signature commits, an", "RFC 6962 BLAKE3 Merkle ledger"]),
            ("vLLM transaction", ["/pause, load, verify, /resume;", "roll back, or stay paused"]),
        ],
    )
    y2 = e0 + gap_y
    link(e0, y2, "Internal sync-net: a signed .receipt.sig and the adapter")
    e2 = ring(
        y2,
        t.green,
        "Ring 2: GPU trainer and serving runtime",
        "UID 10020 / 10021 · sync-net pinned",
        [
            ("durer/train", ["RFT, DAPO and GRPO on PEFT", "LoRA and TinyLoRA"]),
            (
                "vLLM + receipt resolver",
                ["Checks the Ring-0 receipt", "before it serves an adapter"],
            ),
        ],
    )

    rx, rw = lx + lw + 30, svg.w - (lx + lw + 30) - 40

    def side(
        y: float, accent: str, title: str, sub: str | None, items: list[tuple[str, str]]
    ) -> float:
        ih = 62.0
        h = (86 if sub else 64) + len(items) * (ih + 10)
        svg.rect(
            rx, y, rw, h, fill=t.surface, stroke=accent, rx=14, sw=2 if accent != t.border else 1.5
        )
        svg.text(rx + 20, y + 34, title, size=19, weight=700)
        iy = y + 52
        if sub:
            svg.text(rx + 20, y + 58, sub, size=13, color=t.ink2, mono=True)
            iy = y + 74
        for head, body in items:
            svg.rect(rx + 16, iy, rw - 32, ih, fill=t.panel, stroke=t.border, rx=8)
            svg.text(rx + 30, iy + 25, head, size=14, weight=700, mono=True)
            svg.text(rx + 30, iy + 47, body, size=14, color=t.ink2)
            iy += ih + 10
        return y + h

    side(
        y3,
        t.border,
        "Hard invariants",
        None,
        [
            ("No --best-effort", "Sandbox exits if Landlock < 4"),
            ("No BF16 in-place merge", "Edits stay in FP32 branches"),
            ("Fail-closed sync", "Failed rollback pauses serving"),
            ("No assistant files", "CI rejects .agents/, .claude/"),
            ("Keyless releases", "PyPI and crates.io via OIDC"),
        ],
    )
    edge_items = [
        ("MCP Streamable HTTP", "Strict Origin check"),
        ("OpenAI-compatible proxy", "/v1/chat/completions"),
        ("SKILL.md exporter", "No model invocation"),
    ]
    edge_y = e2 - ((86) + len(edge_items) * 72)
    edge_end = side(edge_y, t.aqua, "Edge rail", "127.0.0.1:8080 · read-only", edge_items)
    ay = edge_end - 120
    svg.arrow([(rx - 3, ay), (lx + lw + 5, ay)], t.ink2)

    footer(
        svg,
        [
            "Design view. The README's status table says which parts have run on real hardware "
            "and which are interfaces only.",
        ],
    )
    return svg


# --------------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------------


def rasterize(svg: Svg, out_png: Path, chrome: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "figure.html"
        page.write_text(
            "<!doctype html><html><head><meta charset='utf-8'><style>"
            "html,body{margin:0;padding:0;overflow:hidden}svg{display:block}"
            f"</style></head><body>{svg.render()}</body></html>",
            encoding="utf-8",
        )
        out_png.unlink(missing_ok=True)
        subprocess.run(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=2",
                f"--window-size={svg.w},{svg.h}",
                f"--screenshot={out_png}",
                page.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )
    if not out_png.exists():
        raise FileNotFoundError(out_png)


def build_all() -> dict[str, dict[str, Svg]]:
    rounds = load_compounding()
    base = load_base_dev()
    refs = load_reference_dev()
    cap = config_value(LOOP_CONFIG, "total_drift_tv_cap")
    out: dict[str, dict[str, Svg]] = {}
    for th in (LIGHT, DARK):
        out.setdefault("compounding-dev-accuracy", {})[th.name] = fig_compounding(
            th, rounds, base, refs
        )
        out.setdefault("paired-test-reads", {})[th.name] = fig_paired_reads(th, rounds)
        out.setdefault("drift-vs-cap", {})[th.name] = fig_drift(th, rounds, cap=cap)
        out.setdefault("gated-round", {})[th.name] = fig_loop(th)
        out.setdefault("four-rings", {})[th.name] = fig_architecture(th)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Draw the docs/assets figures.")
    ap.add_argument("--svg-dir", type=Path, help="also write the SVGs here")
    ap.add_argument("--only", help="build one figure, by name (e.g. four-rings)")
    ap.add_argument("--no-png", action="store_true", help="skip the browser step")
    args = ap.parse_args(argv)

    chrome = os.environ.get("CHROME", DEFAULT_CHROME)
    for name, by_theme in build_all().items():
        if args.only and name != args.only:
            continue
        for theme_name, svg in by_theme.items():
            stem = f"{name}-{theme_name}"
            if args.svg_dir:
                args.svg_dir.mkdir(parents=True, exist_ok=True)
                (args.svg_dir / f"{stem}.svg").write_text(svg.render(), encoding="utf-8")
            if not args.no_png:
                rasterize(svg, ASSETS_DIR / f"{stem}.png", chrome)
                print(f"wrote docs/assets/{stem}.png ({svg.w * 2}x{svg.h * 2})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
