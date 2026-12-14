"""Self-contained HTML5 dashboard generator (`durer report`) for loop runs and artifacts."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

KL_ENVELOPE_BUDGET = 0.003362


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _load_eval_map(path: Path) -> dict[int, dict[str, Any]]:
    if not path.is_file():
        return {}
    rows: dict[int, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            rows[int(item["idx"])] = item
    return rows


def _discover_sample_diffs(
    run_path: Path, *, max_examples: int = 4
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    wins: list[dict[str, Any]] = []
    losses: list[dict[str, Any]] = []
    for base_eval in sorted(run_path.glob("**/base_test/eval.jsonl")):
        cand_eval = base_eval.parent.parent / "cand_test" / "eval.jsonl"
        if not cand_eval.is_file():
            continue
        base_map = _load_eval_map(base_eval)
        cand_map = _load_eval_map(cand_eval)
        for idx in sorted(set(base_map) & set(cand_map)):
            b_ok = bool(base_map[idx].get("correct"))
            c_ok = bool(cand_map[idx].get("correct"))
            if not b_ok and c_ok and len(wins) < max_examples:
                wins.append(
                    {
                        "idx": idx,
                        "question": str(base_map[idx].get("question", ""))[:200],
                        "base_pred": str(base_map[idx].get("pred", ""))[:120],
                        "cand_pred": str(cand_map[idx].get("pred", ""))[:120],
                    }
                )
            elif b_ok and not c_ok and len(losses) < max_examples:
                losses.append(
                    {
                        "idx": idx,
                        "question": str(base_map[idx].get("question", ""))[:200],
                        "base_pred": str(base_map[idx].get("pred", ""))[:120],
                        "cand_pred": str(cand_map[idx].get("pred", ""))[:120],
                    }
                )
        if wins or losses:
            break
    return wins, losses


def _collect_run_records(run_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    multiseed = _read_json(run_path / "multiseed_summary.json")
    loop_sum = _read_json(run_path / "loop_summary.json")
    records: list[dict[str, Any]] = []

    if multiseed is not None:
        meta = {
            "mode": "multiseed",
            "run_id": multiseed.get("run_id", run_path.name),
            "model": multiseed.get("model", "unknown"),
            "task": multiseed.get("task", "unknown"),
            "promote": bool(multiseed.get("promote", False)),
            "mean_delta": multiseed.get("mean_delta"),
            "stouffer_z": multiseed.get("stouffer_z"),
            "pooled_z": multiseed.get("pooled_z"),
            "pooled_mcnemar_p": multiseed.get("pooled_mcnemar_p"),
            "discordant_gain": multiseed.get("pooled_discordant_gain"),
            "discordant_loss": multiseed.get("pooled_discordant_loss"),
            "all_kl_pass": multiseed.get("all_kl_pass"),
        }
        for seed_rec in multiseed.get("seeds", []):
            seed_id = seed_rec.get("seed")
            lean_file = None
            receipt_file = None
            if seed_id is not None:
                cand_sols = sorted(run_path.glob(f"seed_{seed_id}/**/Solution.lean"))
                if not cand_sols:
                    cand_sols = sorted(run_path.glob(f"seed_{seed_id}*.lean"))
                if cand_sols:
                    lean_file = cand_sols[0].name
                cand_rcpts = sorted(run_path.glob(f"seed_{seed_id}/**/durer.receipt.sig"))
                if cand_rcpts:
                    receipt_file = cand_rcpts[0]
            cert_status = "lean_generated" if lean_file else "none"
            cert_jsons = (
                sorted(run_path.glob(f"seed_{seed_id}/**/certificate.json"))
                if seed_id is not None
                else []
            )
            if cert_jsons:
                cdata = _read_json(cert_jsons[0])
                if cdata and cdata.get("status"):
                    cert_status = str(cdata["status"])
            receipt_ver = None
            if receipt_file is not None:
                rdata = _read_json(receipt_file)
                if rdata:
                    receipt_ver = rdata.get("committed_version")
            records.append(
                {
                    "label": f"seed_{seed_id}",
                    "base_acc": float(seed_rec.get("base_acc", 0.0)),
                    "cand_acc": float(seed_rec.get("cand_acc", 0.0)),
                    "delta": float(seed_rec.get("delta", 0.0)),
                    "wins": seed_rec.get("discordant_gain"),
                    "losses": seed_rec.get("discordant_loss"),
                    "z": seed_rec.get("z"),
                    "mcnemar_p": seed_rec.get("mcnemar_p"),
                    "anchor_kl": seed_rec.get("anchor_kl"),
                    "kl_pass": seed_rec.get("kl_pass"),
                    "promote": bool(seed_rec.get("promote", False)),
                    "cert_status": cert_status,
                    "committed_version": receipt_ver,
                }
            )
        return meta, records

    if loop_sum is not None:
        rounds = loop_sum.get("rounds", [])
        last_promo: dict[str, Any] = {}
        for r in rounds:
            r_idx = int(r.get("round", 1))
            r_dir = run_path / f"round_{r_idx:02d}"
            promo = _read_json(r_dir / "cand_test" / "promotion.json") or {}
            cert = _read_json(r_dir / "certificate.json") or {}
            rcpts = sorted(r_dir.glob("**/durer.receipt.sig"))
            rcpt = _read_json(rcpts[0]) if rcpts else None
            if promo:
                last_promo = promo
            base_acc = float(promo.get("base_acc", r.get("base_test_acc", 0.0) or 0.0))
            cand_acc = float(promo.get("cand_acc", r.get("cand_test_acc", 0.0) or 0.0))
            records.append(
                {
                    "label": f"round_{r_idx:02d}",
                    "base_acc": base_acc,
                    "cand_acc": cand_acc,
                    "delta": float(promo.get("delta", cand_acc - base_acc)),
                    "wins": promo.get("discordant_gain"),
                    "losses": promo.get("discordant_loss"),
                    "z": promo.get("z"),
                    "mcnemar_p": promo.get("mcnemar_p"),
                    "anchor_kl": promo.get("anchor_kl"),
                    "kl_pass": promo.get("kl_pass"),
                    "promote": bool(r.get("promoted", promo.get("promote", False))),
                    "cert_status": str(cert.get("status", loop_sum.get("certificate", "none"))),
                    "committed_version": rcpt.get("committed_version") if rcpt else None,
                }
            )
        any_promoted = any(rec["promote"] for rec in records)
        meta = {
            "mode": "single_loop",
            "run_id": loop_sum.get("run_id", run_path.name),
            "model": loop_sum.get("model", "unknown"),
            "task": loop_sum.get("task", "unknown"),
            "promote": any_promoted,
            "mean_delta": last_promo.get("delta"),
            "stouffer_z": last_promo.get("z"),
            "pooled_z": last_promo.get("z"),
            "pooled_mcnemar_p": last_promo.get("mcnemar_p"),
            "discordant_gain": last_promo.get("discordant_gain"),
            "discordant_loss": last_promo.get("discordant_loss"),
            "all_kl_pass": last_promo.get("kl_pass"),
        }
        return meta, records

    raise FileNotFoundError(
        f"No multiseed_summary.json or loop_summary.json found under {run_path}"
    )


def _render_accuracy_svg(records: list[dict[str, Any]]) -> str:
    width = 680
    height = 240
    pad_l, pad_r, pad_t, pad_b = 54, 24, 34, 42
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    n = max(len(records), 1)
    slot_w = plot_w / n
    bar_w = min(44.0, slot_w * 0.28)

    items = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" '
        'xmlns="http://www.w3.org/2000/svg">',
        '<text x="16" y="20" fill="#cbd5e1" font-size="13" font-weight="600">'
        "Accuracy (Base vs Candidate)</text>",
    ]
    for pct in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = pad_t + plot_h * (1.0 - pct)
        items.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" '
            'stroke="#1e293b" stroke-width="1"/>'
        )
        items.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'fill="#64748b" font-size="11">{int(pct * 100)}%</text>'
        )

    for idx, rec in enumerate(records):
        cx = pad_l + (idx + 0.5) * slot_w
        b_h = max(2.0, min(1.0, rec["base_acc"]) * plot_h)
        c_h = max(2.0, min(1.0, rec["cand_acc"]) * plot_h)
        by = pad_t + plot_h - b_h
        cy = pad_t + plot_h - c_h
        b_x = cx - bar_w - 4
        c_x = cx + 4
        items.append(
            f'<rect x="{b_x:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{b_h:.1f}" '
            'rx="4" fill="#475569"/>'
        )
        items.append(
            f'<rect x="{c_x:.1f}" y="{cy:.1f}" width="{bar_w:.1f}" height="{c_h:.1f}" '
            'rx="4" fill="#38bdf8"/>'
        )
        items.append(
            f'<text x="{b_x + bar_w / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" '
            f'fill="#94a3b8" font-size="10">{rec["base_acc"]:.3f}</text>'
        )
        items.append(
            f'<text x="{c_x + bar_w / 2:.1f}" y="{cy - 5:.1f}" text-anchor="middle" '
            f'fill="#7dd3fc" font-size="10" font-weight="600">{rec["cand_acc"]:.3f}</text>'
        )
        items.append(
            f'<text x="{cx:.1f}" y="{height - 14}" text-anchor="middle" '
            f'fill="#cbd5e1" font-size="11">{html.escape(str(rec["label"]))}</text>'
        )

    items.append("</svg>")
    return "\n".join(items)


def _render_kl_svg(records: list[dict[str, Any]]) -> str:
    width = 680
    height = 240
    pad_l, pad_r, pad_t, pad_b = 64, 24, 34, 42
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    kls = [float(r["anchor_kl"]) for r in records if r.get("anchor_kl") is not None]
    y_max = max(KL_ENVELOPE_BUDGET * 1.25, max(kls, default=0.0) * 1.15, 0.004)
    n = max(len(records), 1)
    slot_w = plot_w / n
    bar_w = min(56.0, slot_w * 0.44)

    items = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" '
        'xmlns="http://www.w3.org/2000/svg">',
        '<text x="16" y="20" fill="#cbd5e1" font-size="13" font-weight="600">'
        "Measured Anchor KL vs 0.003362 Envelope</text>",
    ]
    budget_y = pad_t + plot_h * (1.0 - min(1.0, KL_ENVELOPE_BUDGET / y_max))
    items.append(
        f'<line x1="{pad_l}" y1="{budget_y:.1f}" x2="{width - pad_r}" y2="{budget_y:.1f}" '
        'stroke="#f87171" stroke-width="1.5" stroke-dasharray="6 4"/>'
    )
    items.append(
        f'<text x="{pad_l + 6}" y="{budget_y - 6:.1f}" fill="#fca5a5" font-size="10">'
        "Lyapunov KL ceiling 0.003362</text>"
    )

    for idx, rec in enumerate(records):
        cx = pad_l + (idx + 0.5) * slot_w
        kl_raw = rec.get("anchor_kl")
        kl_val = float(kl_raw) if kl_raw is not None else 0.0
        h = max(2.0, min(1.0, kl_val / y_max) * plot_h)
        y = pad_t + plot_h - h
        color = "#34d399" if rec.get("kl_pass") else "#f87171"
        items.append(
            f'<rect x="{cx - bar_w / 2:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" '
            f'rx="4" fill="{color}"/>'
        )
        kl_txt = f"{kl_val:.5f}" if kl_raw is not None else "n/a"
        items.append(
            f'<text x="{cx:.1f}" y="{max(pad_t + 10, y - 5):.1f}" text-anchor="middle" '
            f'fill="#e2e8f0" font-size="10">{kl_txt}</text>'
        )
        items.append(
            f'<text x="{cx:.1f}" y="{height - 14}" text-anchor="middle" '
            f'fill="#cbd5e1" font-size="11">{html.escape(str(rec["label"]))}</text>'
        )

    items.append("</svg>")
    return "\n".join(items)


def _fmt(val: Any, fmt_str: str) -> str:
    if val is None:
        return "-"
    try:
        return format(float(val), fmt_str)
    except (TypeError, ValueError):
        return html.escape(str(val))


def generate_html_report(run_dir: str | Path, out_html: str | Path | None = None) -> Path:
    """Render a self-contained single-file HTML5 dashboard for a Durer run directory."""
    run_path = Path(run_dir)
    if not run_path.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_path}")

    meta, records = _collect_run_records(run_path)
    wins, losses = _discover_sample_diffs(run_path)
    target_path = Path(out_html) if out_html is not None else (run_path / "report.html")
    target_path.parent.mkdir(parents=True, exist_ok=True)

    status_badge = (
        '<span class="badge pass">PROMOTED</span>'
        if meta["promote"]
        else '<span class="badge warn">NOT PROMOTED</span>'
    )
    delta_pp = (
        f"{float(meta['mean_delta']) * 100:+.2f} pp" if meta.get("mean_delta") is not None else "-"
    )
    z_str = _fmt(meta.get("stouffer_z"), ".2f")
    p_str = _fmt(meta.get("pooled_mcnemar_p"), ".2e")
    wl_str = (
        f"{meta['discordant_gain']} / {meta['discordant_loss']}"
        if meta.get("discordant_gain") is not None
        else "-"
    )

    rows_html: list[str] = []
    for rec in records:
        kl_cell = (
            f"{_fmt(rec['anchor_kl'], '.6f')} ({'PASS' if rec.get('kl_pass') else 'FAIL'})"
            if rec.get("anchor_kl") is not None
            else "-"
        )
        ver_cell = (
            f"v{rec['committed_version']}" if rec.get("committed_version") is not None else "-"
        )
        promo_cell = "true" if rec["promote"] else "false"
        wl_cell = f"{rec['wins']} / {rec['losses']}" if rec.get("wins") is not None else "-"
        rows_html.append(
            "<tr>"
            f"<td>{html.escape(str(rec['label']))}</td>"
            f"<td>{rec['base_acc']:.4f} -&gt; {rec['cand_acc']:.4f}</td>"
            f"<td>{rec['delta'] * 100:+.2f} pp</td>"
            f"<td>{wl_cell}</td>"
            f"<td>{_fmt(rec.get('z'), '.2f')}</td>"
            f"<td>{kl_cell}</td>"
            f"<td>{html.escape(str(rec['cert_status']))}</td>"
            f"<td>{ver_cell}</td>"
            f"<td><strong>{promo_cell}</strong></td>"
            "</tr>"
        )

    diff_sections: list[str] = []
    for title, group in (
        ("Discordant Wins (Base Wrong -> Cand Right)", wins),
        ("Discordant Losses (Base Right -> Cand Wrong)", losses),
    ):
        if not group:
            continue
        cards = "".join(
            "<div class='diff-card'>"
            f"<div class='diff-id'>idx {item['idx']}</div>"
            f"<div class='diff-q'>{html.escape(item['question'])}</div>"
            f"<div class='diff-p'><span>base:</span> {html.escape(item['base_pred'])}</div>"
            f"<div class='diff-p'><span>cand:</span> {html.escape(item['cand_pred'])}</div>"
            "</div>"
            for item in group
        )
        diff_sections.append(f"<h2>{html.escape(title)}</h2><div class='diff-grid'>{cards}</div>")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Durer Run Report — {html.escape(str(meta["run_id"]))}</title>
<style>
  :root {{
    color-scheme: dark;
    --bg: #0b1120;
    --panel: #111827;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #34d399;
    --warn: #fbbf24;
  }}
  body {{
    margin: 0; padding: 32px 24px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 24px; gap: 12px; }}
  h1 {{ margin: 0; font-size: 1.5rem; }}
  h2 {{ margin: 28px 0 12px; font-size: 1.1rem; color: #cbd5e1; }}
  .sub {{ color: var(--muted); font-size: 0.9rem; }}
  .badge {{ padding: 4px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 700; }}
  .badge.pass {{ background: rgba(52, 211, 153, 0.16); color: var(--ok);
    border: 1px solid rgba(52, 211, 153, 0.4); }}
  .badge.warn {{ background: rgba(251, 191, 36, 0.16); color: var(--warn);
    border: 1px solid rgba(251, 191, 36, 0.4); }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px; margin-bottom: 24px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px; }}
  .kpi-label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; }}
  .kpi-val {{ font-size: 1.3rem; font-weight: 700; margin-top: 4px; color: var(--accent); }}
  .charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
    gap: 16px; margin-bottom: 24px; }}
  .panel {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px; overflow-x: auto; }}
  .chart-svg {{ width: 100%; height: auto; display: block; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--panel);
    border: 1px solid var(--border); border-radius: 10px; overflow: hidden; font-size: 0.9rem; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ background: #0f172a; color: var(--muted); font-size: 0.78rem; text-transform: uppercase; }}
  .diff-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 12px; }}
  .diff-card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    padding: 12px; font-size: 0.85rem; }}
  .diff-id {{ color: var(--accent); font-weight: 700; margin-bottom: 4px; }}
  .diff-q {{ color: var(--text); margin-bottom: 6px; }}
  .diff-p {{ color: var(--muted); word-break: break-word; }}
  .diff-p span {{ color: #cbd5e1; font-weight: 600; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Durer Run Report: {html.escape(str(meta["run_id"]))}</h1>
      <div class="sub">Model: <code>{html.escape(str(meta["model"]))}</code> &middot;
        Task: <code>{html.escape(str(meta["task"]))}</code> &middot;
        Mode: <code>{html.escape(str(meta["mode"]))}</code></div>
    </div>
    {status_badge}
  </header>

  <section class="kpis">
    <div class="kpi"><div class="kpi-label">Accuracy Delta</div>
      <div class="kpi-val">{html.escape(delta_pp)}</div></div>
    <div class="kpi"><div class="kpi-label">Paired / Stouffer z</div>
      <div class="kpi-val">{html.escape(z_str)}</div></div>
    <div class="kpi"><div class="kpi-label">Discordant Wins/Losses</div>
      <div class="kpi-val">{html.escape(wl_str)}</div></div>
    <div class="kpi"><div class="kpi-label">McNemar p-value</div>
      <div class="kpi-val">{html.escape(p_str)}</div></div>
    <div class="kpi"><div class="kpi-label">Anchor KL Budget</div>
      <div class="kpi-val">{"PASS" if meta.get("all_kl_pass") else "FAIL"}</div></div>
  </section>

  <section class="charts">
    <div class="panel">{_render_accuracy_svg(records)}</div>
    <div class="panel">{_render_kl_svg(records)}</div>
  </section>

  <h2>Seeds &amp; Rounds Ledger</h2>
  <table>
    <thead>
      <tr>
        <th>Slice</th><th>Base -&gt; Cand</th><th>Delta</th><th>W / L</th>
        <th>Paired z</th><th>Anchor KL</th><th>Lean Gate</th><th>Receipt</th><th>Promote</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
  </table>
  {"".join(diff_sections)}
</div>
</body>
</html>
"""
    target_path.write_text(html_doc, encoding="utf-8")
    return target_path
