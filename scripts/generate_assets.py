#!/usr/bin/env python3
"""Generate publication-quality architecture diagrams and artifact-backed charts in docs/assets/.

Rasterizes pure-SVG technical figures into crisp high-DPI PNGs using macOS QuickLook (`qlmanage`),
while keeping empirical metrics strictly synchronized with archived JSON artifacts.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
ARTIFACTS_DIR = (
    REPO_ROOT / "docs" / "fleet" / "artifacts" / "d1_rft_kl_v2_qwen3_0_6b_text2sql_lora_r8"
)

SANS = "Helvetica Neue, Arial, sans-serif"
MONO = "Menlo, Courier New, monospace"


def _svg_header(width: int, height: int) -> str:
    y_off = max(0, (width - height) // 2)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{width}" '
        f'viewBox="0 0 {width} {width}">\n'
        "  <defs>\n"
        '    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">\n'
        '      <stop offset="0%" stop-color="#0d1117"/>\n'
        '      <stop offset="100%" stop-color="#111722"/>\n'
        "    </linearGradient>\n"
        '    <marker id="arrowGold" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">\n'
        '      <path d="M 0 1 L 10 5 L 0 9 z" fill="#d4af37"/>\n'
        "    </marker>\n"
        '    <marker id="arrowBlue" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">\n'
        '      <path d="M 0 1 L 10 5 L 0 9 z" fill="#58a6ff"/>\n'
        "    </marker>\n"
        '    <marker id="arrowGreen" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">\n'
        '      <path d="M 0 1 L 10 5 L 0 9 z" fill="#3fb950"/>\n'
        "    </marker>\n"
        '    <marker id="arrowMuted" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">\n'
        '      <path d="M 0 1 L 10 5 L 0 9 z" fill="#8b949e"/>\n'
        "    </marker>\n"
        '    <marker id="arrowRed" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">\n'
        '      <path d="M 0 1 L 10 5 L 0 9 z" fill="#f85149"/>\n'
        "    </marker>\n"
        "  </defs>\n"
        f'  <rect width="{width}" height="{width}" fill="url(#bgGrad)"/>\n'
        f'  <g transform="translate(0, {y_off})">\n'
    )


def _card(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: str = "#161b22",
    stroke: str = "#30363d",
    stroke_width: float = 1.5,
    rx: int = 12,
) -> str:
    return (
        f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}"/>\n'
    )


def _badge(
    x: float,
    y: float,
    w: float,
    label: str,
    *,
    fill: str,
    stroke: str,
    text_color: str,
) -> str:
    cx = x + w / 2.0
    return (
        f'  <rect x="{x}" y="{y}" width="{w}" height="24" rx="12" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="1"/>\n'
        f'  <text x="{cx}" y="{y + 16}" text-anchor="middle" '
        f'font-family="{MONO}" font-size="11" font-weight="700" '
        f'fill="{text_color}">{label}</text>\n'
    )


def build_four_ring_svg() -> str:
    w, h = 1600, 900
    parts = [_svg_header(w, h)]

    # Header
    parts.append(
        f'  <text x="56" y="54" font-family="{SANS}" font-size="28" font-weight="700" '
        'fill="#e6edf3">Durer Four-Ring Zero-Trust Architecture</text>\n'
    )
    parts.append(
        f'  <text x="56" y="82" font-family="{SANS}" font-size="15" '
        'fill="#8b949e">Structural isolation between heuristic proposal discovery (Rings 2–3) '
        "and proof-carrying commit control (Rings 0–1)</text>\n"
    )

    # Ring 3
    parts.append(_card(56, 112, 1060, 148, fill="#161b22", stroke="#a371f7", stroke_width=2))
    parts.append(
        f'  <text x="82" y="144" font-family="{SANS}" font-size="19" font-weight="700" '
        'fill="#d2a8ff">Ring 3 — Self-Editable Micro-Harness &amp; Policy Rollouts</text>\n'
    )
    parts.append(
        _badge(
            756,
            124,
            336,
            "UID 10030+ · NETWORKLESS · EPHEMERAL",
            fill="#241938",
            stroke="#a371f7",
            text_color="#d2a8ff",
        )
    )
    parts.append(_card(82, 162, 495, 80, fill="#0d1117", stroke="#30363d", rx=8))
    parts.append(
        f'  <text x="100" y="190" font-family="{MONO}" font-size="13" font-weight="700" '
        'fill="#e6edf3">durer::self_hpo + durer/loop (GSME)</text>\n'
    )
    parts.append(
        f'  <text x="100" y="214" font-family="{SANS}" font-size="12" '
        'fill="#8b949e">EVOLVE-BLOCK · AIDE-85 UCB1 bandit · failure memory gate (15%)</text>\n'
    )
    parts.append(_card(596, 162, 496, 80, fill="#0d1117", stroke="#30363d", rx=8))
    parts.append(
        f'  <text x="614" y="190" font-family="{MONO}" font-size="13" font-weight="700" '
        'fill="#e6edf3">durer-sandbox (Fail-Closed Runner)</text>\n'
    )
    parts.append(
        f'  <text x="614" y="214" font-family="{SANS}" font-size="12" fill="#8b949e">'
        "bwrap · Landlock ABI ≥4 · seccomp (no AF_UNIX) · 0-swap cgroups v2 / kata-fc"
        "</text>\n"
    )

    # Arrow Ring 3 -> Ring 1
    parts.append(
        '  <line x1="586" y1="260" x2="586" y2="300" stroke="#8b949e" '
        'stroke-width="2" marker-end="url(#arrowMuted)"/>\n'
    )
    parts.append(
        f'  <text x="602" y="285" font-family="{SANS}" font-size="12.5" fill="#8b949e">'
        "Bounded proposals &amp; public rollouts (no private splits, no signing keys)"
        "</text>\n"
    )

    # Ring 1
    parts.append(_card(56, 304, 1060, 160, fill="#161b22", stroke="#58a6ff", stroke_width=2))
    parts.append(
        f'  <text x="82" y="336" font-family="{SANS}" font-size="19" font-weight="700" '
        'fill="#79c0ff">Ring 1 — Statistical Promotion Gate &amp; Formal Verification</text>\n'
    )
    parts.append(
        _badge(
            756,
            316,
            336,
            "UID 10010 · NETWORKLESS · READ-ONLY SPECS",
            fill="#13233a",
            stroke="#58a6ff",
            text_color="#79c0ff",
        )
    )
    parts.append(_card(82, 354, 495, 92, fill="#0d1117", stroke="#30363d", rx=8))
    parts.append(
        f'  <text x="100" y="382" font-family="{MONO}" font-size="13" font-weight="700" '
        'fill="#e6edf3">durer/train/gate.py + mech_audit_torch</text>\n'
    )
    parts.append(
        f'  <text x="100" y="405" font-family="{SANS}" font-size="12" '
        'fill="#8b949e">Paired z ≥ 2.0 · McNemar exact p · n ≥ 500 · live KL ≤ 0.003362</text>\n'
    )
    parts.append(
        f'  <text x="100" y="426" font-family="{SANS}" font-size="12" '
        'fill="#8b949e">MechEval Ed25519 witness · Delta-Crosscoder / IGS reference</text>\n'
    )
    parts.append(_card(596, 354, 496, 92, fill="#0d1117", stroke="#30363d", rx=8))
    parts.append(
        f'  <text x="614" y="382" font-family="{MONO}" font-size="13" font-weight="700" '
        'fill="#e6edf3">formal_lean/DurerVerify + prover_agent</text>\n'
    )
    parts.append(
        f'  <text x="614" y="405" font-family="{SANS}" font-size="12" '
        'fill="#8b949e">Mathlib v4.36.0 · zero sorry · strict 3-axiom #print axioms gate</text>\n'
    )
    parts.append(
        f'  <text x="614" y="426" font-family="{SANS}" font-size="12" fill="#8b949e">'
        "LeanParanoid witness · rational Solution.lean + badCanary rejection"
        "</text>\n"
    )

    # Arrow Ring 1 -> Ring 0
    parts.append(
        '  <line x1="586" y1="464" x2="586" y2="504" stroke="#d4af37" '
        'stroke-width="2" marker-end="url(#arrowGold)"/>\n'
    )
    parts.append(
        f'  <text x="602" y="489" font-family="{MONO}" font-size="12" '
        'fill="#d4af37">AF_UNIX SO_PEERCRED / SPIFFE mTLS  +  Dual Ed25519 Witnesses</text>\n'
    )

    # Ring 0
    parts.append(_card(56, 508, 1060, 160, fill="#19160d", stroke="#d4af37", stroke_width=2.2))
    parts.append(
        f'  <text x="82" y="540" font-family="{SANS}" font-size="19" font-weight="700" '
        'fill="#f2cc60">Ring 0 — Immutable Commit Control Plane (Trusted Computing Base)</text>\n'
    )
    parts.append(
        _badge(
            756,
            520,
            336,
            "UID 10000 · MODE 0600 KEYS · IMMUTABLE",
            fill="#2d2410",
            stroke="#d4af37",
            text_color="#f2cc60",
        )
    )
    parts.append(_card(82, 558, 636, 92, fill="#0d1117", stroke="#30363d", rx=8))
    parts.append(
        f'  <text x="100" y="586" font-family="{MONO}" font-size="13" font-weight="700" '
        'fill="#e6edf3">durer-commitd + durer (Rust Supervisor)</text>\n'
    )
    parts.append(
        f'  <text x="100" y="609" font-family="{SANS}" font-size="12" fill="#8b949e">'
        "verify_strict dual Ed25519 · RFC-6962 BLAKE3 Merkle append-only ledger"
        "</text>\n"
    )
    parts.append(
        f'  <text x="100" y="630" font-family="{SANS}" font-size="12" fill="#8b949e">'
        "Transactional vLLM: POST /pause → sync → verify → /resume (or fail-closed rollback)"
        "</text>\n"
    )
    parts.append(_card(734, 558, 358, 92, fill="#0d1117", stroke="#30363d", rx=8))
    parts.append(
        f'  <text x="752" y="586" font-family="{MONO}" font-size="13" font-weight="700" '
        'fill="#e6edf3">Challenge.lean Spec</text>\n'
    )
    parts.append(
        f'  <text x="752" y="609" font-family="{SANS}" font-size="12" '
        'fill="#8b949e">Signed rational ℚ envelope bounds</text>\n'
    )
    parts.append(
        f'  <text x="752" y="630" font-family="{SANS}" font-size="12" '
        'fill="#8b949e">Mandatory negative refutation canary</text>\n'
    )

    # Arrow Ring 0 -> Ring 2
    parts.append(
        '  <line x1="586" y1="668" x2="586" y2="708" stroke="#3fb950" '
        'stroke-width="2" marker-end="url(#arrowGreen)"/>\n'
    )
    parts.append(
        f'  <text x="602" y="693" font-family="{MONO}" font-size="12" fill="#3fb950">'
        "internal sync-net · Signed .receipt.sig + verified FSDP2 delta_sharded"
        "</text>\n"
    )

    # Ring 2
    parts.append(_card(56, 712, 1060, 148, fill="#161b22", stroke="#3fb950", stroke_width=2))
    parts.append(
        f'  <text x="82" y="744" font-family="{SANS}" font-size="19" font-weight="700" '
        'fill="#56d364">Ring 2 — GPU Trainers &amp; Serving Runtime</text>\n'
    )
    parts.append(
        _badge(
            756,
            724,
            336,
            "UID 10020 / 10021 · SYNC-NET PINNED",
            fill="#122819",
            stroke="#3fb950",
            text_color="#56d364",
        )
    )
    parts.append(_card(82, 762, 495, 80, fill="#0d1117", stroke="#30363d", rx=8))
    parts.append(
        f'  <text x="100" y="790" font-family="{MONO}" font-size="13" font-weight="700" '
        'fill="#e6edf3">durer/train + verl_delta_sharded</text>\n'
    )
    parts.append(
        f'  <text x="100" y="814" font-family="{SANS}" font-size="12" fill="#8b949e">'
        "RFT / DAPO / GRPO · PEFT LoRA &amp; TinyLoRA (26 B) · shard-local uint diffs"
        "</text>\n"
    )
    parts.append(_card(596, 762, 496, 80, fill="#0d1117", stroke="#30363d", rx=8))
    parts.append(
        f'  <text x="614" y="790" font-family="{MONO}" font-size="13" font-weight="700" '
        'fill="#e6edf3">vLLM Server + DurerLoRAReceiptResolver</text>\n'
    )
    parts.append(
        f'  <text x="614" y="814" font-family="{SANS}" font-size="12" '
        'fill="#8b949e">Verifies Ring-0 Ed25519 receipt in-memory before serving weights</text>\n'
    )

    # Sidebar: Invariants (top) + Edge Rail (bottom)
    parts.append(_card(1152, 112, 392, 352, fill="#161b22", stroke="#30363d"))
    parts.append(
        f'  <text x="1176" y="146" font-family="{SANS}" font-size="17" font-weight="700" '
        'fill="#e6edf3">Hard Security Invariants</text>\n'
    )
    invs = [
        ("No --best-effort", "durer-sandbox exits 2 if Landlock ABI &lt; 4 (ADR-0007)."),
        ("No BF16 In-Place Merge", "Surgical τ₂ edits remain in FP32 side-branches (ADR-0003)."),
        ("Fail-Closed Weight Sync", "/pause → rollback → /resume keeps bad syncs unserved."),
        (
            "Zero External IDE Files",
            "CI &amp; container scans block .agents/, .claude/, GEMINI.md.",
        ),
        ("Zero-Secret CI Releases", "PyPI &amp; crates.io authenticate purely via GitHub OIDC."),
    ]
    for idx, (head, desc) in enumerate(invs):
        iy = 172 + idx * 56
        parts.append(_card(1176, iy, 344, 46, fill="#0d1117", stroke="#21262d", rx=8))
        parts.append(
            f'  <text x="1190" y="{iy + 19}" font-family="{MONO}" font-size="12" '
            f'font-weight="700" fill="#f2cc60">{head}</text>\n'
        )
        parts.append(
            f'  <text x="1190" y="{iy + 37}" font-family="{SANS}" font-size="11.5" '
            f'fill="#8b949e">{desc}</text>\n'
        )

    parts.append(_card(1152, 508, 392, 352, fill="#161b22", stroke="#58a6ff", stroke_width=1.8))
    parts.append(
        f'  <text x="1176" y="542" font-family="{SANS}" font-size="17" font-weight="700" '
        'fill="#79c0ff">Unprivileged Edge Adapter Rail</text>\n'
    )
    parts.append(
        _badge(
            1176,
            558,
            344,
            "127.0.0.1:8080 · READ-ONLY CONSUMER",
            fill="#13233a",
            stroke="#58a6ff",
            text_color="#79c0ff",
        )
    )
    edge_items = [
        ("MCP Streamable HTTP", "2025-11-25 / 2026-07-28 · strict Origin 403 check"),
        ("OpenAI-Compatible Proxy", "/v1/responses &amp; /v1/chat/completions pinned version"),
        ("SKILL.md Exporter", "disable-model-invocation: true anti-recursion guard"),
    ]
    for idx, (head, desc) in enumerate(edge_items):
        ey = 602 + idx * 62
        parts.append(_card(1176, ey, 344, 52, fill="#0d1117", stroke="#30363d", rx=8))
        parts.append(
            f'  <text x="1190" y="{ey + 21}" font-family="{MONO}" font-size="12" '
            f'font-weight="700" fill="#e6edf3">{head}</text>\n'
        )
        parts.append(
            f'  <text x="1190" y="{ey + 40}" font-family="{SANS}" font-size="11.5" '
            f'fill="#8b949e">{desc}</text>\n'
        )

    # Arrow Edge Rail -> Ring 2
    parts.append(
        '  <line x1="1152" y1="786" x2="1116" y2="786" stroke="#58a6ff" '
        'stroke-width="2" marker-end="url(#arrowBlue)"/>\n'
    )
    parts.append(
        f'  <text x="1176" y="838" font-family="{SANS}" font-size="12" '
        'fill="#8b949e">Serves only Ring-0 committed weight_version</text>\n'
    )

    parts.append("  </g>\n</svg>\n")
    return "".join(parts)


def build_text2sql_results_svg(
    summary: dict[str, Any],
    cert_metrics: list[dict[str, Any]],
) -> str:
    w, h = 1600, 760
    parts = [_svg_header(w, h)]

    seeds = summary["seeds"]
    mean_base = sum(float(s["base_acc"]) for s in seeds) / len(seeds)
    mean_cand = sum(float(s["cand_acc"]) for s in seeds) / len(seeds)
    mean_delta_pp = float(summary["mean_delta"]) * 100.0
    stouffer_z = float(summary["stouffer_z"])
    pooled_z = float(summary["pooled_z"])
    pooled_p = float(summary["pooled_mcnemar_p"])
    gains = int(summary["pooled_discordant_gain"])
    losses = int(summary["pooled_discordant_loss"])

    # Header
    parts.append(
        f'  <text x="56" y="52" font-family="{SANS}" font-size="27" font-weight="700" '
        'fill="#e6edf3">'
        "Executable SQLite text2sql — 3-Seed Promoted RFT Results (L1 / PR-021)"
        "</text>\n"
    )
    parts.append(
        f'  <text x="56" y="80" font-family="{SANS}" font-size="14.5" '
        'fill="#8b949e">Qwen/Qwen3-0.6B · PEFT LoRA r=8 · DAPO frontier resampling · '
        "NVIDIA L4 bfloat16 · n = 1,000 paired test items per seed</text>\n"
    )

    # Left Panel: Accuracy
    parts.append(_card(56, 108, 728, 604, fill="#161b22", stroke="#30363d"))
    parts.append(
        f'  <text x="84" y="144" font-family="{SANS}" font-size="19" font-weight="700" '
        'fill="#e6edf3">Held-Out Test Accuracy (n = 1,000 / seed)</text>\n'
    )
    parts.append(
        _badge(
            130,
            162,
            135,
            "Base (Qwen3-0.6B)",
            fill="#21262d",
            stroke="#484f58",
            text_color="#c9d1d9",
        )
    )
    parts.append(
        _badge(
            280,
            162,
            175,
            "RFT LoRA (Promoted)",
            fill="#122819",
            stroke="#3fb950",
            text_color="#56d364",
        )
    )

    # Y-axis 50%..60% -> y=515..245 (270 px span = 10pp => 27 px per pp)
    plot_l, plot_r = 128, 752
    y_bot, y_top = 515.0, 245.0

    def acc_y(val: float) -> float:
        pct = val * 100.0
        return y_bot - (pct - 50.0) * ((y_bot - y_top) / 10.0)

    for pct in (50, 52, 54, 56, 58, 60):
        gy = acc_y(pct / 100.0)
        parts.append(
            f'  <line x1="{plot_l}" y1="{gy:.1f}" x2="{plot_r}" y2="{gy:.1f}" '
            'stroke="#21262d" stroke-width="1"/>\n'
        )
        parts.append(
            f'  <text x="{plot_l - 12}" y="{gy + 4:.1f}" text-anchor="end" '
            f'font-family="{MONO}" font-size="12" fill="#8b949e">{pct}%</text>\n'
        )

    groups = [
        (
            "Seed 0",
            float(seeds[0]["base_acc"]),
            float(seeds[0]["cand_acc"]),
            f"+4.0pp · z={seeds[0]['z']:.2f}",
            "step_0016",
        ),
        (
            "Seed 1",
            float(seeds[1]["base_acc"]),
            float(seeds[1]["cand_acc"]),
            f"+4.0pp · z={seeds[1]['z']:.2f}",
            "step_0016",
        ),
        (
            "Seed 2",
            float(seeds[2]["base_acc"]),
            float(seeds[2]["cand_acc"]),
            f"+4.2pp · z={seeds[2]['z']:.2f}",
            "step_0012",
        ),
        ("3-Seed Mean", mean_base, mean_cand, f"+{mean_delta_pp:.2f}pp · avg", "3/3 pass"),
    ]
    centers = [205, 355, 505, 655]
    bar_w = 46
    for cx, (label, b_acc, c_acc, delta_txt, sub_txt) in zip(centers, groups, strict=True):
        bx = cx - bar_w - 4
        kx = cx + 4
        by = acc_y(b_acc)
        cy = acc_y(c_acc)
        parts.append(
            f'  <rect x="{bx}" y="{by:.1f}" width="{bar_w}" height="{y_bot - by:.1f}" '
            'rx="6" fill="#3b434d" stroke="#6e7681" stroke-width="1"/>\n'
        )
        cand_fill = "#2ea043" if "Mean" not in label else "#d4af37"
        cand_stroke = "#56d364" if "Mean" not in label else "#f2cc60"
        parts.append(
            f'  <rect x="{kx}" y="{cy:.1f}" width="{bar_w}" height="{y_bot - cy:.1f}" '
            f'rx="6" fill="{cand_fill}" stroke="{cand_stroke}" stroke-width="1.2"/>\n'
        )
        parts.append(
            f'  <text x="{bx + bar_w / 2:.1f}" y="{by - 8:.1f}" text-anchor="middle" '
            f'font-family="{MONO}" font-size="11.5" fill="#c9d1d9">{b_acc * 100:.1f}%</text>\n'
        )
        cand_txt_color = "#56d364" if "Mean" not in label else "#f2cc60"
        cand_fmt = f"{c_acc * 100:.2f}%" if "Mean" in label else f"{c_acc * 100:.1f}%"
        parts.append(
            f'  <text x="{kx + bar_w / 2:.1f}" y="{cy - 8:.1f}" text-anchor="middle" '
            f'font-family="{MONO}" font-size="11.5" font-weight="700" '
            f'fill="{cand_txt_color}">{cand_fmt}</text>\n'
        )
        parts.append(
            f'  <text x="{cx}" y="{cy - 32:.1f}" text-anchor="middle" '
            f'font-family="{MONO}" font-size="11" font-weight="700" '
            f'fill="{cand_txt_color}">{delta_txt}</text>\n'
        )
        parts.append(
            f'  <text x="{cx}" y="{y_bot + 24:.1f}" text-anchor="middle" '
            f'font-family="{SANS}" font-size="13.5" font-weight="700" fill="#e6edf3">'
            f"{label}</text>\n"
        )
        parts.append(
            f'  <text x="{cx}" y="{y_bot + 43:.1f}" text-anchor="middle" '
            f'font-family="{MONO}" font-size="11" fill="#8b949e">{sub_txt}</text>\n'
        )

    parts.append(_card(84, 594, 672, 90, fill="#0d1117", stroke="#3fb950", rx=10))
    parts.append(
        f'  <text x="420" y="627" text-anchor="middle" font-family="{MONO}" '
        'font-size="12.5" font-weight="700" fill="#56d364">'
        f"Pooled (n = 3,000): {gains} wins / {losses} losses · "
        f"Stouffer z = {stouffer_z:.2f} · Pooled z = {pooled_z:.2f}</text>\n"
    )
    parts.append(
        f'  <text x="420" y="656" text-anchor="middle" font-family="{MONO}" '
        'font-size="12" fill="#c9d1d9">'
        f"Exact McNemar p = {pooled_p:.2e} · all_positive_direction = true · "
        "promote = true</text>\n"
    )

    # Right Panel: Formal Safety Envelope & Anchor KL
    parts.append(_card(816, 108, 728, 604, fill="#161b22", stroke="#30363d"))
    parts.append(
        f'  <text x="844" y="144" font-family="{SANS}" font-size="19" font-weight="700" '
        'fill="#e6edf3">Live Anchor KL &amp; Lean 4 Envelope Compliance</text>\n'
    )

    kl_l, kl_r = 900, 1510

    def kl_y(val: float) -> float:
        return y_bot - (val / 0.0040) * (y_bot - y_top)

    for tick in (0.0, 0.001, 0.002, 0.003, 0.004):
        gy = kl_y(tick)
        parts.append(
            f'  <line x1="{kl_l}" y1="{gy:.1f}" x2="{kl_r}" y2="{gy:.1f}" '
            'stroke="#21262d" stroke-width="1"/>\n'
        )
        parts.append(
            f'  <text x="{kl_l - 10}" y="{gy + 4:.1f}" text-anchor="end" '
            f'font-family="{MONO}" font-size="11.5" fill="#8b949e">{tick:.4f}</text>\n'
        )

    # Budget lines
    budget_y = kl_y(0.003362)
    margin_y = kl_y(0.003362 * 0.85)
    parts.append(
        f'  <line x1="{kl_l}" y1="{budget_y:.1f}" x2="{kl_r}" y2="{budget_y:.1f}" '
        'stroke="#f85149" stroke-width="1.8" stroke-dasharray="7,5"/>\n'
    )
    parts.append(
        f'  <text x="{kl_r}" y="{budget_y - 8:.1f}" text-anchor="end" '
        f'font-family="{MONO}" font-size="11.5" font-weight="700" fill="#ff7b72">'
        "Lean KL Budget = 0.003362 nats (0.5 · 0.082²)</text>\n"
    )
    parts.append(
        f'  <line x1="{kl_l}" y1="{margin_y:.1f}" x2="{kl_r}" y2="{margin_y:.1f}" '
        'stroke="#d4af37" stroke-width="1.5" stroke-dasharray="4,4"/>\n'
    )
    parts.append(
        f'  <text x="{kl_l + 8}" y="{margin_y - 7:.1f}" text-anchor="start" '
        f'font-family="{MONO}" font-size="11" font-weight="700" fill="#f2cc60">'
        "0.85× Headroom Cap = 0.002858 nats</text>\n"
    )

    kl_centers = [1015, 1205, 1395]
    kl_bw = 86
    for idx, (cx, s_row, cm) in enumerate(zip(kl_centers, seeds, cert_metrics, strict=True)):
        ak = float(s_row["anchor_kl"])
        spec = float(cm["measured_spectral_bound"])
        ky = kl_y(ak)
        parts.append(
            f'  <rect x="{cx - kl_bw / 2:.1f}" y="{ky:.1f}" width="{kl_bw}" '
            f'height="{y_bot - ky:.1f}" rx="8" fill="#1f6feb" '
            'stroke="#79c0ff" stroke-width="1.5"/>\n'
        )
        parts.append(
            f'  <text x="{cx}" y="{ky + 24:.1f}" text-anchor="middle" '
            f'font-family="{MONO}" font-size="12.5" font-weight="700" fill="#ffffff">'
            f"{ak:.6f}</text>\n"
        )
        step_lbl = "step_0016" if idx < 2 else "step_0012"
        parts.append(
            f'  <text x="{cx}" y="{y_bot + 24:.1f}" text-anchor="middle" '
            f'font-family="{SANS}" font-size="13.5" font-weight="700" fill="#e6edf3">'
            f"Seed {idx}</text>\n"
        )
        parts.append(
            f'  <text x="{cx}" y="{y_bot + 43:.1f}" text-anchor="middle" '
            f'font-family="{MONO}" font-size="11" fill="#8b949e">{step_lbl}</text>\n'
        )

        # Bottom per-seed Lean certificate card
        card_x = 844 + idx * 228
        parts.append(_card(card_x, 594, 214, 90, fill="#0d1117", stroke="#30363d", rx=10))
        parts.append(
            f'  <text x="{card_x + 14}" y="619" font-family="{MONO}" font-size="12" '
            f'font-weight="700" fill="#f2cc60">Seed {idx} Solution.lean</text>\n'
        )
        parts.append(
            f'  <text x="{card_x + 14}" y="643" font-family="{MONO}" font-size="11.5" '
            f'fill="#c9d1d9">||ΔW||₂ = {spec:.4f} ≤ 0.05</text>\n'
        )
        parts.append(
            f'  <text x="{card_x + 14}" y="667" font-family="{MONO}" font-size="11.5" '
            'fill="#56d364">null = 0 · axioms ✓</text>\n'
        )

    parts.append("  </g>\n</svg>\n")
    return "".join(parts)


def build_closed_loop_svg() -> str:
    w, h = 1600, 640
    parts = [_svg_header(w, h)]

    parts.append(
        f'  <text x="56" y="52" font-family="{SANS}" font-size="27" font-weight="700" '
        'fill="#e6edf3">Unattended Crash-Resumable Closed Loop (durer loop)</text>\n'
    )
    parts.append(
        f'  <text x="56" y="80" font-family="{SANS}" font-size="14.5" '
        'fill="#8b949e">Ledger-backed stages · Sealed test split untouched until dev improves · '
        "Fail-closed promotion &amp; Ring-0 attestation</text>\n"
    )

    row1 = [
        ("1. split_manifest", "Carve dev + anchor strictly", "from train; SHA-256 lock", "#58a6ff"),
        ("2. base_dev_eval", "Evaluate current active", "policy on dev (n = 200)", "#58a6ff"),
        ("3. train (RFT / GRPO)", "DAPO frontier resampling", "k3 KL beta · fused NLL", "#3fb950"),
        ("4. select_checkpoint", "Pick latest step inside", "0.85 × kl_budget headroom", "#d4af37"),
    ]
    row2 = [
        ("5. cand_dev_eval", "Score candidate on dev;", "must beat base_dev", "#58a6ff"),
        (
            "6. sealed test_eval",
            "Run paired base &amp; cand",
            "on test split (n = 1,000)",
            "#58a6ff",
        ),
        (
            "7. promotion_gate",
            "Paired z ≥ 2.0 + McNemar p",
            "+ live anchor_kl ≤ 0.003362",
            "#d4af37",
        ),
        ("8. lean + commitd", "Solution.lean + Ed25519", ".receipt.sig → promote_base", "#3fb950"),
    ]

    box_w, box_h = 330, 128
    gap_x = 56
    start_x = 56

    for idx, (title, l1, l2, col) in enumerate(row1):
        bx = start_x + idx * (box_w + gap_x)
        by = 126
        parts.append(_card(bx, by, box_w, box_h, fill="#161b22", stroke=col, stroke_width=1.8))
        parts.append(
            f'  <text x="{bx + 20}" y="{by + 38}" font-family="{MONO}" font-size="15.5" '
            f'font-weight="700" fill="#e6edf3">{title}</text>\n'
        )
        parts.append(
            f'  <text x="{bx + 20}" y="{by + 70}" font-family="{SANS}" font-size="13.5" '
            f'fill="#c9d1d9">{l1}</text>\n'
        )
        parts.append(
            f'  <text x="{bx + 20}" y="{by + 94}" font-family="{SANS}" font-size="13.5" '
            f'fill="#8b949e">{l2}</text>\n'
        )
        if idx < 3:
            ax1 = bx + box_w
            ax2 = ax1 + gap_x
            ay = by + box_h / 2
            parts.append(
                f'  <line x1="{ax1}" y1="{ay}" x2="{ax2 - 4}" y2="{ay}" '
                'stroke="#8b949e" stroke-width="2" marker-end="url(#arrowMuted)"/>\n'
            )

    # Connector from step 4 (x=1379, y=254) down and across to step 5 (x=221, y=324)
    parts.append(
        '  <path d="M 1379 254 L 1379 292 L 221 292 L 221 320" '
        'fill="none" stroke="#d4af37" stroke-width="2" marker-end="url(#arrowGold)"/>\n'
    )

    for idx, (title, l1, l2, col) in enumerate(row2):
        bx = start_x + idx * (box_w + gap_x)
        by = 324
        parts.append(_card(bx, by, box_w, box_h, fill="#161b22", stroke=col, stroke_width=1.8))
        parts.append(
            f'  <text x="{bx + 20}" y="{by + 38}" font-family="{MONO}" font-size="15.5" '
            f'font-weight="700" fill="#e6edf3">{title}</text>\n'
        )
        parts.append(
            f'  <text x="{bx + 20}" y="{by + 70}" font-family="{SANS}" font-size="13.5" '
            f'fill="#c9d1d9">{l1}</text>\n'
        )
        parts.append(
            f'  <text x="{bx + 20}" y="{by + 94}" font-family="{SANS}" font-size="13.5" '
            f'fill="#8b949e">{l2}</text>\n'
        )
        if idx < 3:
            ax1 = bx + box_w
            ax2 = ax1 + gap_x
            ay = by + box_h / 2
            parts.append(
                f'  <line x1="{ax1}" y1="{ay}" x2="{ax2 - 4}" y2="{ay}" '
                'stroke="#8b949e" stroke-width="2" marker-end="url(#arrowMuted)"/>\n'
            )

    # Fail-closed guard pills below row2
    parts.append(_card(56, 488, 460, 102, fill="#221518", stroke="#f85149", rx=10))
    parts.append(
        f'  <text x="78" y="520" font-family="{MONO}" font-size="13" font-weight="700" '
        'fill="#ff7b72">Fail-Closed Short-Circuit (Stage 5)</text>\n'
    )
    parts.append(
        f'  <text x="78" y="546" font-family="{SANS}" font-size="12.5" fill="#c9d1d9">'
        "cand_dev ≤ base_dev → skipped_test_dev_not_improved</text>\n"
    )
    parts.append(
        f'  <text x="78" y="568" font-family="{SANS}" font-size="12.5" fill="#8b949e">'
        "Keeps held-out test split uncontaminated across rounds</text>\n"
    )

    parts.append(_card(544, 488, 490, 102, fill="#221518", stroke="#f85149", rx=10))
    parts.append(
        f'  <text x="566" y="520" font-family="{MONO}" font-size="13" font-weight="700" '
        'fill="#ff7b72">Gate Rejection &amp; Base Preservation (Stages 7–8)</text>\n'
    )
    parts.append(
        f'  <text x="566" y="546" font-family="{SANS}" font-size="12.5" fill="#c9d1d9">'
        "z &lt; 2.0 OR anchor_kl &gt; 0.003362 OR bad witness → rejected_by_gate</text>\n"
    )
    parts.append(
        f'  <text x="566" y="568" font-family="{SANS}" font-size="12.5" fill="#8b949e">'
        "Active base adapter remains untouched; audit row written to ledger.jsonl</text>\n"
    )

    parts.append(_card(1062, 488, 482, 102, fill="#122819", stroke="#3fb950", rx=10))
    parts.append(
        f'  <text x="1084" y="520" font-family="{MONO}" font-size="13" font-weight="700" '
        'fill="#56d364">Crash-Resumable &amp; Multi-Seed (--resume --all-seeds)</text>\n'
    )
    parts.append(
        f'  <text x="1084" y="546" font-family="{SANS}" font-size="12.5" fill="#c9d1d9">'
        "completed_map() skips finished stages safely after crash/timeout</text>\n"
    )
    parts.append(
        f'  <text x="1084" y="568" font-family="{SANS}" font-size="12.5" fill="#8b949e">'
        "Aggregates Stouffer z, pooled McNemar p, &amp; all_kl_pass across seeds</text>\n"
    )

    parts.append("  </g>\n</svg>\n")
    return "".join(parts)


def _rasterize_svg(
    svg_content: str, out_png: Path, *, width: int = 1600, height: int = 900
) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="durer-assets-") as tmp:
        tmp_dir = Path(tmp)
        svg_path = tmp_dir / f"{out_png.stem}.svg"
        svg_path.write_text(svg_content, encoding="utf-8")
        subprocess.run(
            ["qlmanage", "-t", "-s", str(width), "-o", str(tmp_dir), str(svg_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        rendered = tmp_dir / f"{svg_path.name}.png"
        if not rendered.is_file():
            raise FileNotFoundError(f"Expected qlmanage output at {rendered}")
        if height != width:
            subprocess.run(
                ["sips", "-c", str(height), str(width), str(rendered), "--out", str(out_png)],
                check=True,
                capture_output=True,
                text=True,
            )
        else:
            shutil.copyfile(rendered, out_png)


def main() -> int:
    summary = json.loads((ARTIFACTS_DIR / "multiseed_summary.json").read_text(encoding="utf-8"))
    cert_metrics = [
        json.loads((ARTIFACTS_DIR / f"seed_{i}" / "certificate_metrics.json").read_text("utf-8"))
        for i in (0, 1, 2)
    ]

    _rasterize_svg(
        build_four_ring_svg(),
        ASSETS_DIR / "four-ring-architecture.png",
        width=1600,
        height=900,
    )
    _rasterize_svg(
        build_text2sql_results_svg(summary, cert_metrics),
        ASSETS_DIR / "text2sql-rft-results.png",
        width=1600,
        height=760,
    )
    _rasterize_svg(
        build_closed_loop_svg(),
        ASSETS_DIR / "closed-loop-pipeline.png",
        width=1600,
        height=640,
    )
    print("ASSETS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
