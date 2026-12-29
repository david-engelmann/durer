import React, { useMemo, useState } from "react";
import { VizSuite } from "../components/VizSuite";
import { CAMPAIGN_ROWS } from "../data/durerData";
import type { CampaignCategory, CampaignRow } from "../data/durerData";

type SortKey = "model" | "acc" | "delta" | "tv" | "ptsPerTv";

export const BenchmarksView: React.FC = () => {
  const [category, setCategory] = useState<CampaignCategory>("all");
  const [query, setQuery] = useState("");
  const [sortKey, setSortKey] = useState<SortKey>("ptsPerTv");
  const [sortDir, setSortDir] = useState<1 | -1>(-1);
  const [expandedKey, setExpandedKey] = useState<string | null>(
    "Qwen3-8B-open-v1 Arm 1 (strict tpl1-v2)-test (500)"
  );

  const filteredRows = useMemo(() => {
    const q = query.trim().toLowerCase();
    return CAMPAIGN_ROWS.filter((r) => {
      if (category !== "all" && r.category !== category) return false;
      if (!q) return true;
      return `${r.model} ${r.run} ${r.task} ${r.split} ${r.status} ${r.note ?? ""}`
        .toLowerCase()
        .includes(q);
    }).sort((a, b) => {
      const av = a[sortKey];
      const bv = b[sortKey];
      if (typeof av === "string" && typeof bv === "string") {
        return av.localeCompare(bv) * sortDir;
      }
      const na = av === null ? -999999 : Number(av);
      const nb = bv === null ? -999999 : Number(bv);
      return (na - nb) * sortDir;
    });
  }, [category, query, sortKey, sortDir]);

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortDir((d) => (d === -1 ? 1 : -1));
    } else {
      setSortKey(key);
      setSortDir(-1);
    }
  };

  const exportJson = () => {
    const payload = {
      source: "https://durer.online/benchmarks (docs/fleet/TRAINING_RESULTS.md)",
      exported_at: new Date().toISOString(),
      filter: { category, query },
      rows: filteredRows
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "durer_verified_campaigns.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const badgeClass = (o: CampaignRow["outcome"]) => {
    if (o === "promoted") return "badge-pass";
    if (o === "vetoed") return "badge-veto";
    if (o === "eval") return "badge-copper";
    return "badge-steel";
  };

  const outcomeLabel = (o: CampaignRow["outcome"]) => {
    if (o === "promoted") return "Promoted";
    if (o === "vetoed") return "Vetoed";
    if (o === "eval") return "Eval";
    return "Baseline";
  };

  const rowKey = (r: CampaignRow) => `${r.model}-${r.run}-${r.split}`;

  return (
    <div className="container">
      <div className="page-intro">
        <div className="section-eyebrow">Verified GPU Telemetry</div>
        <h1 className="page-title">Benchmarks &amp; Drift Analysis</h1>
        <p className="page-lead">
          Every figure is transcribed directly from archived NVIDIA L4 and A100-80GB ledgers in{" "}
          <code>docs/fleet/TRAINING_RESULTS.md</code>. Multi-round SQL runs gated each round against
          the prior checkpoint — expand any row to inspect <strong>Per-Round Drift</strong>{" "}
          alongside <strong>Cumulative TV / KL vs Base</strong> and full provenance notes.
        </p>
      </div>

      {/* Executive Findings Strip */}
      <div className="exec-strip" aria-label="Executive findings">
        <div className="exec-card">
          <div className="exec-num emerald">+76.2 pp</div>
          <div className="exec-label">Strict tpl1-v2 record</div>
          <div className="exec-sub">
            Qwen3-8B tpl1-v2: 15.4% → 91.6% at TV 0.0277 (2,747.3 pts/TV).
          </div>
        </div>
        <div className="exec-card">
          <div className="exec-num copper">12.1×</div>
          <div className="exec-label">Tighter than Pinsker</div>
          <div className="exec-sub">
            gemma-4-12B-it anchor TV (0.0344) vs √(KL/2) bound (0.4167).
          </div>
        </div>
        <div className="exec-card">
          <div className="exec-num ink">71.6%</div>
          <div className="exec-label">Sealed SQL gap closed</div>
          <div className="exec-sub">
            1.7B reaches 64.55% on 2,330 unread rows (8B ref 66.70%).
          </div>
        </div>
        <div className="exec-card">
          <div className="exec-num emerald">4×</div>
          <div className="exec-label">LR collapse rescue</div>
          <div className="exec-sub">
            Ministral-3B 8e-5 → 2e-5 flipped -19.8 pp into +28.6 pp win.
          </div>
        </div>
      </div>

      {/* Full-Width Interactive Visual Explorer */}
      <VizSuite />

      {/* Scannable 7-Column Campaign Ledger with Expandable Audit Drawer */}
      <section className="section">
        <div className="section-header">
          <div>
            <div className="section-eyebrow">Audit Ledger</div>
            <h2 className="section-title">Campaign Results ({filteredRows.length})</h2>
            <p className="section-desc">
              Click any row to open the Audit Drawer with per-round drift, cumulative TV/KL vs base,
              paired z-score, and provenance disclosures (marked with{" "}
              <span className="note-flag">*</span>).
            </p>
          </div>
        </div>

        <div className="toolbar">
          <div className="chip-row" role="group" aria-label="Filter by campaign category">
            {(
              [
                ["all", "All Runs"],
                ["open-v1", "open-v1"],
                ["sql", "SQL / Exam"],
                ["tpl1", "TPL-1 / SFT"],
                ["ood", "Spider OOD"]
              ] as [CampaignCategory, string][]
            ).map(([cid, label]) => (
              <button
                key={cid}
                type="button"
                className={`chip-btn${category === cid ? " active" : ""}`}
                onClick={() => setCategory(cid)}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="toolbar-right">
            <input
              type="search"
              className="search-box"
              placeholder="Search model, task, note..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Search campaign rows"
            />
            <button type="button" className="btn btn-sm" onClick={exportJson}>
              Export JSON
            </button>
          </div>
        </div>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th className="sortable" onClick={() => toggleSort("model")}>
                  Model {sortKey === "model" ? (sortDir === -1 ? "↓" : "↑") : ""}
                </th>
                <th>Task</th>
                <th className="num sortable" onClick={() => toggleSort("acc")}>
                  Accuracy {sortKey === "acc" ? (sortDir === -1 ? "↓" : "↑") : ""}
                </th>
                <th className="num sortable" onClick={() => toggleSort("delta")}>
                  Gain {sortKey === "delta" ? (sortDir === -1 ? "↓" : "↑") : ""}
                </th>
                <th className="num sortable" onClick={() => toggleSort("tv")}>
                  TV Drift {sortKey === "tv" ? (sortDir === -1 ? "↓" : "↑") : ""}
                </th>
                <th className="num sortable" onClick={() => toggleSort("ptsPerTv")}>
                  pts/TV {sortKey === "ptsPerTv" ? (sortDir === -1 ? "↓" : "↑") : ""}
                </th>
                <th className="num">Outcome</th>
              </tr>
            </thead>
            <tbody>
              {filteredRows.map((r) => {
                const k = rowKey(r);
                const isOpen = expandedKey === k;
                const tvPct = r.tv !== null ? Math.min(100, (r.tv / 0.14) * 100) : 0;
                const tvOk = r.tv !== null && r.tv <= 0.068;
                const gainPct = Math.min(100, (Math.abs(r.delta) / 100) * 100);
                const roundTvVal = r.roundTv ?? r.tv;
                const roundKlVal = r.roundKl ?? r.kl;

                return (
                  <React.Fragment key={k}>
                    <tr
                      className={`ledger-row${isOpen ? " expanded" : ""}`}
                      onClick={() => setExpandedKey(isOpen ? null : k)}
                      aria-expanded={isOpen}
                    >
                      <td>
                        <div className="model-cell">
                          <span className="model-name">{r.model}</span>
                          <span className="track-chip">{r.category}</span>
                          {r.note && (
                            <span className="note-flag" title="Contains provenance note">
                              *
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="mono" style={{ fontSize: 12, whiteSpace: "nowrap", color: "var(--ink-muted)" }}>
                        {r.task}
                      </td>
                      <td className="num" style={{ whiteSpace: "nowrap" }}>
                        {r.baseAcc !== null && r.baseAcc !== r.acc ? (
                          <>
                            <span style={{ color: "var(--ink-dim)" }}>{r.baseAcc.toFixed(1)}%</span>
                            <span style={{ color: "var(--ink-dim)", margin: "0 4px" }}>→</span>
                            <span style={{ color: "var(--ink)", fontWeight: 600 }}>
                              {r.acc.toFixed(2)}%
                            </span>
                          </>
                        ) : (
                          <span style={{ color: "var(--ink)", fontWeight: 600 }}>
                            {r.acc.toFixed(2)}%
                          </span>
                        )}
                      </td>
                      <td className="num">
                        <div className="inline-metric-wrap">
                          <span className="inline-mini-track" aria-hidden="true">
                            <div
                              className="inline-mini-fill"
                              style={{
                                width: `${gainPct}%`,
                                background:
                                  r.delta > 0
                                    ? "var(--emerald)"
                                    : r.delta < 0
                                      ? "var(--crimson)"
                                      : "var(--ink-dim)"
                              }}
                            />
                          </span>
                          <span
                            style={{
                              minWidth: 58,
                              color:
                                r.delta > 0
                                  ? "var(--emerald-hi)"
                                  : r.delta < 0
                                    ? "var(--crimson-hi)"
                                    : "var(--ink-dim)",
                              fontWeight: r.delta !== 0 ? 600 : 400
                            }}
                          >
                            {r.delta > 0 ? `+${r.delta.toFixed(2)}` : r.delta.toFixed(2)}
                          </span>
                        </div>
                      </td>
                      <td className="num">
                        {r.tv !== null ? (
                          <div className="inline-metric-wrap">
                            <span className="inline-mini-track" aria-hidden="true">
                              <div
                                className="inline-mini-fill"
                                style={{
                                  width: `${tvPct}%`,
                                  background: tvOk ? "var(--emerald)" : "var(--crimson)"
                                }}
                              />
                            </span>
                            <span
                              style={{
                                color: tvOk ? "var(--ink-secondary)" : "var(--crimson-hi)"
                              }}
                            >
                              {r.tv.toFixed(4)}
                            </span>
                          </div>
                        ) : (
                          <span style={{ color: "var(--ink-dim)" }}>—</span>
                        )}
                      </td>
                      <td className="num" style={{ whiteSpace: "nowrap" }}>
                        {r.ptsPerTv !== null ? r.ptsPerTv.toFixed(1) : "—"}
                      </td>
                      <td className="num">
                        <div className="outcome-cell">
                          <span className={`badge ${badgeClass(r.outcome)}`}>
                            {outcomeLabel(r.outcome)}
                          </span>
                          <span className={`chevron${isOpen ? " open" : ""}`} aria-hidden="true">
                            ▸
                          </span>
                        </div>
                      </td>
                    </tr>

                    {isOpen && (
                      <tr className="audit-drawer-row">
                        <td colSpan={7}>
                          <div className="audit-drawer">
                            <div
                              style={{
                                display: "flex",
                                flexWrap: "wrap",
                                justifyContent: "space-between",
                                alignItems: "center",
                                gap: 8,
                                marginBottom: 12
                              }}
                            >
                              <div className="mono" style={{ fontSize: 12, color: "var(--ink)" }}>
                                <strong>{r.run}</strong> · {r.split}
                              </div>
                              <span className={`badge ${badgeClass(r.outcome)}`}>{r.status}</span>
                            </div>

                            <div className="audit-grid">
                              <div>
                                <div className="audit-kv-k">Per-Round Drift</div>
                                <div className="audit-kv-v">
                                  {roundTvVal !== null && roundTvVal !== undefined
                                    ? `TV ${roundTvVal.toFixed(4)} / KL ${roundKlVal !== null && roundKlVal !== undefined ? roundKlVal.toFixed(4) : "—"}`
                                    : "—"}
                                </div>
                              </div>
                              <div>
                                <div className="audit-kv-k">Cumulative TV vs Base</div>
                                <div className="audit-kv-v">
                                  {r.tv !== null ? r.tv.toFixed(4) : "—"}
                                </div>
                              </div>
                              <div>
                                <div className="audit-kv-k">Cumulative KL vs Base</div>
                                <div className="audit-kv-v">
                                  {r.kl !== null ? `${r.kl.toFixed(4)} nats` : "—"}
                                </div>
                              </div>
                              <div>
                                <div className="audit-kv-k">Paired z-score</div>
                                <div className="audit-kv-v">{r.z !== null ? r.z.toFixed(2) : "—"}</div>
                              </div>
                              <div>
                                <div className="audit-kv-k">Split</div>
                                <div className="audit-kv-v">{r.split}</div>
                              </div>
                            </div>

                            {r.note && (
                              <div className="audit-note">
                                <strong>Provenance note:</strong> {r.note}
                              </div>
                            )}
                          </div>
                        </td>
                      </tr>
                    )}
                  </React.Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
