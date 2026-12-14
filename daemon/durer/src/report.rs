use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::error::DurerError;
use crate::stats::DEFAULT_KL_BUDGET;

#[derive(Debug, Clone)]
struct ReportMeta {
    mode: String,
    run_id: String,
    model: String,
    task: String,
    promote: bool,
    mean_delta: Option<f64>,
    stouffer_z: Option<f64>,
    pooled_mcnemar_p: Option<f64>,
    discordant_gain: Option<u64>,
    discordant_loss: Option<u64>,
    all_kl_pass: bool,
}

#[derive(Debug, Clone)]
struct ReportRow {
    label: String,
    base_acc: f64,
    cand_acc: f64,
    delta: f64,
    wins: Option<u64>,
    losses: Option<u64>,
    z: Option<f64>,
    anchor_kl: Option<f64>,
    kl_pass: bool,
    promote: bool,
    cert_status: String,
    committed_version: Option<u64>,
}

#[derive(Debug, Clone)]
struct SampleDiff {
    idx: i64,
    question: String,
    base_pred: String,
    cand_pred: String,
}

fn escape_html(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            _ => out.push(ch),
        }
    }
    out
}

fn read_json_value(path: &Path) -> Option<Value> {
    if !path.is_file() {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn find_files_named(dir: &Path, filename: &str, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            find_files_named(&path, filename, out);
        } else if path.file_name().and_then(|n| n.to_str()) == Some(filename) {
            out.push(path);
        }
    }
}

fn find_files_by_suffix(dir: &Path, suffix: &str, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            find_files_by_suffix(&path, suffix, out);
        } else if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(suffix))
        {
            out.push(path);
        }
    }
}

fn load_eval_map(path: &Path) -> BTreeMap<i64, Value> {
    let mut out = BTreeMap::new();
    let Ok(text) = fs::read_to_string(path) else {
        return out;
    };
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(trimmed)
            && let Some(idx) = val.get("idx").and_then(Value::as_i64)
        {
            out.insert(idx, val);
        }
    }
    out
}

fn discover_sample_diffs(
    run_dir: &Path,
    max_examples: usize,
) -> (Vec<SampleDiff>, Vec<SampleDiff>) {
    let mut eval_files = Vec::new();
    find_files_named(run_dir, "eval.jsonl", &mut eval_files);
    let mut wins = Vec::new();
    let mut losses = Vec::new();

    for base_eval in eval_files {
        let Some(parent) = base_eval.parent() else {
            continue;
        };
        if parent.file_name().and_then(|n| n.to_str()) != Some("base_test") {
            continue;
        }
        let Some(grand) = parent.parent() else {
            continue;
        };
        let cand_eval = grand.join("cand_test").join("eval.jsonl");
        if !cand_eval.is_file() {
            continue;
        }
        let base_map = load_eval_map(&base_eval);
        let cand_map = load_eval_map(&cand_eval);
        for (idx, b_row) in &base_map {
            let Some(c_row) = cand_map.get(idx) else {
                continue;
            };
            let b_ok = b_row
                .get("correct")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let c_ok = c_row
                .get("correct")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if !b_ok && c_ok && wins.len() < max_examples {
                wins.push(SampleDiff {
                    idx: *idx,
                    question: b_row
                        .get("question")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .chars()
                        .take(200)
                        .collect(),
                    base_pred: b_row
                        .get("pred")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .chars()
                        .take(120)
                        .collect(),
                    cand_pred: c_row
                        .get("pred")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .chars()
                        .take(120)
                        .collect(),
                });
            } else if b_ok && !c_ok && losses.len() < max_examples {
                losses.push(SampleDiff {
                    idx: *idx,
                    question: b_row
                        .get("question")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .chars()
                        .take(200)
                        .collect(),
                    base_pred: b_row
                        .get("pred")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .chars()
                        .take(120)
                        .collect(),
                    cand_pred: c_row
                        .get("pred")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .chars()
                        .take(120)
                        .collect(),
                });
            }
        }
        if !wins.is_empty() || !losses.is_empty() {
            break;
        }
    }
    (wins, losses)
}

fn collect_run_records(run_dir: &Path) -> Result<(ReportMeta, Vec<ReportRow>), DurerError> {
    let run_name = run_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("durer_run")
        .to_string();

    if let Some(ms) = read_json_value(&run_dir.join("multiseed_summary.json")) {
        let meta = ReportMeta {
            mode: "multiseed".to_string(),
            run_id: ms
                .get("run_id")
                .and_then(Value::as_str)
                .unwrap_or(&run_name)
                .to_string(),
            model: ms
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string(),
            task: ms
                .get("task")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string(),
            promote: ms.get("promote").and_then(Value::as_bool).unwrap_or(false),
            mean_delta: ms.get("mean_delta").and_then(Value::as_f64),
            stouffer_z: ms.get("stouffer_z").and_then(Value::as_f64),
            pooled_mcnemar_p: ms.get("pooled_mcnemar_p").and_then(Value::as_f64),
            discordant_gain: ms.get("pooled_discordant_gain").and_then(Value::as_u64),
            discordant_loss: ms.get("pooled_discordant_loss").and_then(Value::as_u64),
            all_kl_pass: ms
                .get("all_kl_pass")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        };
        let mut rows = Vec::new();
        if let Some(seeds) = ms.get("seeds").and_then(Value::as_array) {
            for s in seeds {
                let seed_id = s.get("seed").and_then(Value::as_i64);
                let mut cert_status = "none".to_string();
                let mut receipt_ver = None;
                if let Some(sid) = seed_id {
                    let seed_dir = run_dir.join(format!("seed_{sid}"));
                    let mut sols = Vec::new();
                    find_files_named(&seed_dir, "Solution.lean", &mut sols);
                    if sols.is_empty() {
                        find_files_by_suffix(run_dir, ".lean", &mut sols);
                        sols.retain(|p| {
                            p.file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|n| n.starts_with(&format!("seed_{sid}")))
                        });
                    }
                    if !sols.is_empty() {
                        cert_status = "lean_generated".to_string();
                    }
                    let mut certs = Vec::new();
                    find_files_named(&seed_dir, "certificate.json", &mut certs);
                    if let Some(cpath) = certs.first()
                        && let Some(cdata) = read_json_value(cpath)
                        && let Some(st) = cdata.get("status").and_then(Value::as_str)
                    {
                        cert_status = st.to_string();
                    }
                    let mut rcpts = Vec::new();
                    find_files_named(&seed_dir, "durer.receipt.sig", &mut rcpts);
                    if let Some(rpath) = rcpts.first()
                        && let Some(rdata) = read_json_value(rpath)
                    {
                        receipt_ver = rdata.get("committed_version").and_then(Value::as_u64);
                    }
                }
                let label = match seed_id {
                    Some(sid) => format!("seed_{sid}"),
                    None => "seed_none".to_string(),
                };
                rows.push(ReportRow {
                    label,
                    base_acc: s.get("base_acc").and_then(Value::as_f64).unwrap_or(0.0),
                    cand_acc: s.get("cand_acc").and_then(Value::as_f64).unwrap_or(0.0),
                    delta: s.get("delta").and_then(Value::as_f64).unwrap_or(0.0),
                    wins: s.get("discordant_gain").and_then(Value::as_u64),
                    losses: s.get("discordant_loss").and_then(Value::as_u64),
                    z: s.get("z").and_then(Value::as_f64),
                    anchor_kl: s.get("anchor_kl").and_then(Value::as_f64),
                    kl_pass: s.get("kl_pass").and_then(Value::as_bool).unwrap_or(false),
                    promote: s.get("promote").and_then(Value::as_bool).unwrap_or(false),
                    cert_status,
                    committed_version: receipt_ver,
                });
            }
        }
        return Ok((meta, rows));
    }

    if let Some(ls) = read_json_value(&run_dir.join("loop_summary.json")) {
        let mut rows = Vec::new();
        let mut last_promo = Value::Null;
        if let Some(rounds) = ls.get("rounds").and_then(Value::as_array) {
            for r in rounds {
                let r_idx = r.get("round").and_then(Value::as_u64).unwrap_or(1);
                let r_dir = run_dir.join(format!("round_{r_idx:02}"));
                let promo = read_json_value(&r_dir.join("cand_test").join("promotion.json"))
                    .unwrap_or(Value::Null);
                if !promo.is_null() {
                    last_promo = promo.clone();
                }
                let cert = read_json_value(&r_dir.join("certificate.json")).unwrap_or(Value::Null);
                let mut rcpts = Vec::new();
                find_files_named(&r_dir, "durer.receipt.sig", &mut rcpts);
                let rcpt = rcpts.first().and_then(|p| read_json_value(p));

                let base_acc = promo
                    .get("base_acc")
                    .or_else(|| r.get("base_test_acc"))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let cand_acc = promo
                    .get("cand_acc")
                    .or_else(|| r.get("cand_test_acc"))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let delta = promo
                    .get("delta")
                    .and_then(Value::as_f64)
                    .unwrap_or(cand_acc - base_acc);
                let cert_status = cert
                    .get("status")
                    .or_else(|| ls.get("certificate"))
                    .and_then(Value::as_str)
                    .unwrap_or("none")
                    .to_string();

                rows.push(ReportRow {
                    label: format!("round_{r_idx:02}"),
                    base_acc,
                    cand_acc,
                    delta,
                    wins: promo.get("discordant_gain").and_then(Value::as_u64),
                    losses: promo.get("discordant_loss").and_then(Value::as_u64),
                    z: promo.get("z").and_then(Value::as_f64),
                    anchor_kl: promo.get("anchor_kl").and_then(Value::as_f64),
                    kl_pass: promo
                        .get("kl_pass")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    promote: r
                        .get("promoted")
                        .or_else(|| promo.get("promote"))
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    cert_status,
                    committed_version: rcpt
                        .as_ref()
                        .and_then(|v| v.get("committed_version"))
                        .and_then(Value::as_u64),
                });
            }
        }
        let any_promoted = rows.iter().any(|row| row.promote);
        let meta = ReportMeta {
            mode: "single_loop".to_string(),
            run_id: ls
                .get("run_id")
                .and_then(Value::as_str)
                .unwrap_or(&run_name)
                .to_string(),
            model: ls
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string(),
            task: ls
                .get("task")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string(),
            promote: any_promoted,
            mean_delta: last_promo.get("delta").and_then(Value::as_f64),
            stouffer_z: last_promo.get("z").and_then(Value::as_f64),
            pooled_mcnemar_p: last_promo.get("mcnemar_p").and_then(Value::as_f64),
            discordant_gain: last_promo.get("discordant_gain").and_then(Value::as_u64),
            discordant_loss: last_promo.get("discordant_loss").and_then(Value::as_u64),
            all_kl_pass: last_promo
                .get("kl_pass")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        };
        return Ok((meta, rows));
    }

    Err(DurerError::NotFound(format!(
        "no multiseed_summary.json or loop_summary.json found under {}",
        run_dir.display()
    )))
}

fn render_accuracy_svg(rows: &[ReportRow]) -> String {
    let width = 680.0_f64;
    let height = 240.0_f64;
    let (pad_l, pad_r, pad_t, pad_b) = (54.0, 24.0, 34.0, 42.0);
    let plot_w = width - pad_l - pad_r;
    let plot_h = height - pad_t - pad_b;
    let n = rows.len().max(1) as f64;
    let slot_w = plot_w / n;
    let bar_w = 44.0_f64.min(slot_w * 0.28);

    let mut out =
        "<svg viewBox=\"0 0 680 240\" class=\"chart-svg\" xmlns=\"http://www.w3.org/2000/svg\">\
        <text x=\"16\" y=\"20\" fill=\"#cbd5e1\" font-size=\"13\" font-weight=\"600\">\
        Accuracy (Base vs Candidate)</text>"
            .to_string();
    for pct in [0.0_f64, 0.25, 0.5, 0.75, 1.0] {
        let y = pad_t + plot_h * (1.0 - pct);
        let _ = write!(
            out,
            "<line x1=\"{pad_l}\" y1=\"{y:.1}\" x2=\"{}\" y2=\"{y:.1}\" stroke=\"#1e293b\" stroke-width=\"1\"/>\
            <text x=\"{}\" y=\"{:.1}\" text-anchor=\"end\" fill=\"#64748b\" font-size=\"11\">{}%</text>",
            width - pad_r,
            pad_l - 8.0,
            y + 4.0,
            (pct * 100.0) as i32
        );
    }
    for (idx, rec) in rows.iter().enumerate() {
        let cx = pad_l + (idx as f64 + 0.5) * slot_w;
        let b_h = (rec.base_acc.clamp(0.0, 1.0) * plot_h).max(2.0);
        let c_h = (rec.cand_acc.clamp(0.0, 1.0) * plot_h).max(2.0);
        let by = pad_t + plot_h - b_h;
        let cy = pad_t + plot_h - c_h;
        let bx = cx - bar_w - 4.0;
        let cx_bar = cx + 4.0;
        let _ = write!(
            out,
            "<rect x=\"{bx:.1}\" y=\"{by:.1}\" width=\"{bar_w:.1}\" height=\"{b_h:.1}\" rx=\"4\" fill=\"#475569\"/>\
            <rect x=\"{cx_bar:.1}\" y=\"{cy:.1}\" width=\"{bar_w:.1}\" height=\"{c_h:.1}\" rx=\"4\" fill=\"#38bdf8\"/>\
            <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#94a3b8\" font-size=\"10\">{:.3}</text>\
            <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#7dd3fc\" font-size=\"10\" font-weight=\"600\">{:.3}</text>\
            <text x=\"{cx:.1}\" y=\"{}\" text-anchor=\"middle\" fill=\"#cbd5e1\" font-size=\"11\">{}</text>",
            bx + bar_w / 2.0,
            by - 5.0,
            rec.base_acc,
            cx_bar + bar_w / 2.0,
            cy - 5.0,
            rec.cand_acc,
            height - 14.0,
            escape_html(&rec.label)
        );
    }
    out.push_str("</svg>");
    out
}

fn render_kl_svg(rows: &[ReportRow]) -> String {
    let width = 680.0_f64;
    let height = 240.0_f64;
    let (pad_l, pad_r, pad_t, pad_b) = (64.0, 24.0, 34.0, 42.0);
    let plot_w = width - pad_l - pad_r;
    let plot_h = height - pad_t - pad_b;
    let max_kl = rows
        .iter()
        .filter_map(|r| r.anchor_kl)
        .fold(0.0_f64, f64::max);
    let y_max = (DEFAULT_KL_BUDGET * 1.25).max(max_kl * 1.15).max(0.004);
    let n = rows.len().max(1) as f64;
    let slot_w = plot_w / n;
    let bar_w = 56.0_f64.min(slot_w * 0.44);
    let budget_y = pad_t + plot_h * (1.0 - (DEFAULT_KL_BUDGET / y_max).min(1.0));

    let mut out = format!(
        "<svg viewBox=\"0 0 680 240\" class=\"chart-svg\" xmlns=\"http://www.w3.org/2000/svg\">\
        <text x=\"16\" y=\"20\" fill=\"#cbd5e1\" font-size=\"13\" font-weight=\"600\">\
        Measured Anchor KL vs 0.003362 Envelope</text>\
        <line x1=\"{pad_l}\" y1=\"{budget_y:.1}\" x2=\"{}\" y2=\"{budget_y:.1}\" stroke=\"#f87171\" stroke-width=\"1.5\" stroke-dasharray=\"6 4\"/>\
        <text x=\"{}\" y=\"{:.1}\" fill=\"#fca5a5\" font-size=\"10\">Lyapunov KL ceiling 0.003362</text>",
        width - pad_r,
        pad_l + 6.0,
        budget_y - 6.0
    );

    for (idx, rec) in rows.iter().enumerate() {
        let cx = pad_l + (idx as f64 + 0.5) * slot_w;
        let kl_val = rec.anchor_kl.unwrap_or(0.0);
        let h = ((kl_val / y_max).clamp(0.0, 1.0) * plot_h).max(2.0);
        let y = pad_t + plot_h - h;
        let color = if rec.kl_pass { "#34d399" } else { "#f87171" };
        let kl_txt = match rec.anchor_kl {
            Some(_) => format!("{kl_val:.5}"),
            None => "n/a".to_string(),
        };
        let _ = write!(
            out,
            "<rect x=\"{:.1}\" y=\"{y:.1}\" width=\"{bar_w:.1}\" height=\"{h:.1}\" rx=\"4\" fill=\"{color}\"/>\
            <text x=\"{cx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#e2e8f0\" font-size=\"10\">{kl_txt}</text>\
            <text x=\"{cx:.1}\" y=\"{}\" text-anchor=\"middle\" fill=\"#cbd5e1\" font-size=\"11\">{}</text>",
            cx - bar_w / 2.0,
            (y - 5.0).max(pad_t + 10.0),
            height - 14.0,
            escape_html(&rec.label)
        );
    }
    out.push_str("</svg>");
    out
}

/// Render a self-contained single-file HTML5 dashboard for a Durer run directory (`PR-025`).
pub fn generate_html_report(
    run_dir: &Path,
    out_html: Option<&Path>,
) -> Result<PathBuf, DurerError> {
    if !run_dir.is_dir() {
        return Err(DurerError::NotFound(format!(
            "run directory not found: {}",
            run_dir.display()
        )));
    }
    let (meta, rows) = collect_run_records(run_dir)?;
    let (wins, losses) = discover_sample_diffs(run_dir, 4);
    let target_path = out_html
        .map(PathBuf::from)
        .unwrap_or_else(|| run_dir.join("report.html"));
    if let Some(parent) = target_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let status_badge = if meta.promote {
        "<span class=\"badge pass\">PROMOTED</span>"
    } else {
        "<span class=\"badge warn\">NOT PROMOTED</span>"
    };
    let delta_pp = meta
        .mean_delta
        .map_or_else(|| "-".to_string(), |d| format!("{:+.2} pp", d * 100.0));
    let z_str = meta
        .stouffer_z
        .map_or_else(|| "-".to_string(), |z| format!("{z:.2}"));
    let p_str = meta
        .pooled_mcnemar_p
        .map_or_else(|| "-".to_string(), |p| format!("{p:.2e}"));
    let wl_str = match (meta.discordant_gain, meta.discordant_loss) {
        (Some(w), Some(l)) => format!("{w} / {l}"),
        _ => "-".to_string(),
    };

    let mut rows_html = String::new();
    for rec in &rows {
        let kl_cell = match rec.anchor_kl {
            Some(kl) => format!("{kl:.6} ({})", if rec.kl_pass { "PASS" } else { "FAIL" }),
            None => "-".to_string(),
        };
        let ver_cell = match rec.committed_version {
            Some(v) => format!("v{v}"),
            None => "-".to_string(),
        };
        let wl_cell = match (rec.wins, rec.losses) {
            (Some(w), Some(l)) => format!("{w} / {l}"),
            _ => "-".to_string(),
        };
        let z_cell = rec.z.map_or_else(|| "-".to_string(), |z| format!("{z:.2}"));
        let _ = write!(
            rows_html,
            "<tr><td>{}</td><td>{:.4} -&gt; {:.4}</td><td>{:+.2} pp</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td><strong>{}</strong></td></tr>",
            escape_html(&rec.label),
            rec.base_acc,
            rec.cand_acc,
            rec.delta * 100.0,
            wl_cell,
            z_cell,
            kl_cell,
            escape_html(&rec.cert_status),
            ver_cell,
            if rec.promote { "true" } else { "false" }
        );
    }

    let mut diff_sections = String::new();
    for (title, group) in [
        ("Discordant Wins (Base Wrong -> Cand Right)", &wins),
        ("Discordant Losses (Base Right -> Cand Wrong)", &losses),
    ] {
        if group.is_empty() {
            continue;
        }
        let mut cards = String::new();
        for item in group {
            let _ = write!(
                cards,
                "<div class='diff-card'><div class='diff-id'>idx {}</div>\
                <div class='diff-q'>{}</div>\
                <div class='diff-p'><span>base:</span> {}</div>\
                <div class='diff-p'><span>cand:</span> {}</div></div>",
                item.idx,
                escape_html(&item.question),
                escape_html(&item.base_pred),
                escape_html(&item.cand_pred)
            );
        }
        let _ = write!(
            diff_sections,
            "<h2>{}</h2><div class='diff-grid'>{}</div>",
            escape_html(title),
            cards
        );
    }

    let html_doc = format!(
        "<!DOCTYPE html>
<html lang=\"en\">
<head>
<meta charset=\"utf-8\"/>
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"/>
<title>Durer Run Report — {run_id_esc}</title>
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
    font-family: -apple-system, BlinkMacSystemFont, \"Segoe UI\", Roboto, sans-serif;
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
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi-label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; }}
  .kpi-val {{ font-size: 1.3rem; font-weight: 700; margin-top: 4px; color: var(--accent); }}
  .charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
    gap: 16px; margin-bottom: 24px; }}
  .panel {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px; overflow-x: auto; }}
  .chart-svg {{ width: 100%; height: auto; display: block; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--panel);
    border: 1px solid var(--border); border-radius: 10px; overflow: hidden; font-size: 0.9rem; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ background: #0f172a; color: var(--muted); font-size: 0.78rem; text-transform: uppercase; }}
  .diff-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; }}
  .diff-card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 12px; font-size: 0.85rem; }}
  .diff-id {{ color: var(--accent); font-weight: 700; margin-bottom: 4px; }}
  .diff-q {{ color: var(--text); margin-bottom: 6px; }}
  .diff-p {{ color: var(--muted); word-break: break-word; }}
  .diff-p span {{ color: #cbd5e1; font-weight: 600; }}
</style>
</head>
<body>
<div class=\"wrap\">
  <header>
    <div>
      <h1>Durer Run Report: {run_id_esc}</h1>
      <div class=\"sub\">Model: <code>{model_esc}</code> &middot; Task: <code>{task_esc}</code> &middot; Mode: <code>{mode_esc}</code></div>
    </div>
    {status_badge}
  </header>
  <section class=\"kpis\">
    <div class=\"kpi\"><div class=\"kpi-label\">Accuracy Delta</div><div class=\"kpi-val\">{delta_esc}</div></div>
    <div class=\"kpi\"><div class=\"kpi-label\">Paired / Stouffer z</div><div class=\"kpi-val\">{z_esc}</div></div>
    <div class=\"kpi\"><div class=\"kpi-label\">Discordant Wins/Losses</div><div class=\"kpi-val\">{wl_esc}</div></div>
    <div class=\"kpi\"><div class=\"kpi-label\">McNemar p-value</div><div class=\"kpi-val\">{p_esc}</div></div>
    <div class=\"kpi\"><div class=\"kpi-label\">Anchor KL Budget</div><div class=\"kpi-val\">{kl_status}</div></div>
  </section>
  <section class=\"charts\">
    <div class=\"panel\">{acc_svg}</div>
    <div class=\"panel\">{kl_svg}</div>
  </section>
  <h2>Seeds &amp; Rounds Ledger</h2>
  <table>
    <thead>
      <tr>
        <th>Slice</th><th>Base -&gt; Cand</th><th>Delta</th><th>W / L</th>
        <th>Paired z</th><th>Anchor KL</th><th>Lean Gate</th><th>Receipt</th><th>Promote</th>
      </tr>
    </thead>
    <tbody>{rows_html}</tbody>
  </table>
  {diff_sections}
</div>
</body>
</html>
",
        run_id_esc = escape_html(&meta.run_id),
        model_esc = escape_html(&meta.model),
        task_esc = escape_html(&meta.task),
        mode_esc = escape_html(&meta.mode),
        delta_esc = escape_html(&delta_pp),
        z_esc = escape_html(&z_str),
        wl_esc = escape_html(&wl_str),
        p_esc = escape_html(&p_str),
        kl_status = if meta.all_kl_pass { "PASS" } else { "FAIL" },
        acc_svg = render_accuracy_svg(&rows),
        kl_svg = render_kl_svg(&rows),
    );
    fs::write(&target_path, html_doc.as_bytes())?;
    Ok(target_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn generates_multiseed_and_loop_html_reports_with_escaped_strings() {
        let dir = tempdir().unwrap();
        let ms_dir = dir.path().join("ms");
        fs::create_dir_all(&ms_dir).unwrap();
        fs::write(
            ms_dir.join("multiseed_summary.json"),
            r#"{
              "run_id": "test<xss>",
              "model": "Qwen/Qwen3-0.6B",
              "task": "text2sql",
              "promote": true,
              "mean_delta": 0.04,
              "stouffer_z": 10.2,
              "pooled_mcnemar_p": 1e-10,
              "pooled_discordant_gain": 60,
              "pooled_discordant_loss": 10,
              "all_kl_pass": true,
              "seeds": [
                {"seed": 0, "base_acc": 0.53, "cand_acc": 0.57, "delta": 0.04, "discordant_gain": 20, "discordant_loss": 3, "z": 3.5, "anchor_kl": 0.0012, "kl_pass": true, "promote": true}
              ]
            }"#,
        )
        .unwrap();
        let out = generate_html_report(&ms_dir, None).unwrap();
        let body = fs::read_to_string(&out).unwrap();
        assert!(body.contains("PROMOTED"));
        assert!(body.contains("test&lt;xss&gt;"));
        assert!(!body.contains("test<xss>"));
        assert!(body.contains("<svg"));

        let loop_dir = dir.path().join("loop");
        fs::create_dir_all(loop_dir.join("round_01/cand_test")).unwrap();
        fs::write(
            loop_dir.join("loop_summary.json"),
            r#"{"run_id": "loop-1", "model": "Qwen/Qwen3-0.6B", "task": "text2sql", "rounds": [{"round": 1, "promoted": true}]}"#,
        )
        .unwrap();
        fs::write(
            loop_dir.join("round_01/cand_test/promotion.json"),
            r#"{"base_acc": 0.50, "cand_acc": 0.56, "delta": 0.06, "discordant_gain": 18, "discordant_loss": 4, "z": 2.98, "mcnemar_p": 0.004, "anchor_kl": 0.0015, "kl_pass": true, "promote": true}"#,
        )
        .unwrap();
        let loop_out = generate_html_report(&loop_dir, None).unwrap();
        assert!(fs::read_to_string(&loop_out).unwrap().contains("round_01"));
    }
}
