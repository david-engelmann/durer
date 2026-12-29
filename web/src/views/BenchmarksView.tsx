import React, { useMemo, useState } from "react";
import { Plate } from "../components/Plate";
import { PinskerChart, TrajectoryChart } from "../components/SvgCharts";
import { CAMPAIGN_ROWS } from "../data/durerData";
import type { CampaignCategory, CampaignRow } from "../data/durerData";

type SortKey = "model" | "acc" | "delta" | "z" | "tv" | "kl" | "ptsPerTv";

export const BenchmarksView: React.FC = () => {
  const [trajMode, setTrajMode] = useState<"all" | "0.6b" | "1.7b">("all");
  const [category, setCategory] = useState<CampaignCategory>("all");
  const [query, setQuery] = useState("");
  const [sortKey, setSortKey] = useState<SortKey>("ptsPerTv");
  const [sortDir, setSortDir] = useState<1 | -1>(-1);

  const filteredRows = useMemo(() => {
    const q = query.trim().toLowerCase();
    return CAMPAIGN_ROWS.filter((r) => {
      if (category !== "all" && r.category !== category) return false;
      if (!q) return true;
      return `${r.model} ${r.run} ${r.task} ${r.split} ${r.status}`.toLowerCase().includes(q);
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
    if (o === "eval") return "badge-brass";
    return "badge-steel";
  };

  return (
    <div className="container">
      <div className="page-intro">
        <span className="plate-kicker">Telemetry Archive · Verified GPU Runs</span>
        <h1 className="page-title">Verified Campaigns &amp; Compounding Explorer</h1>
        <p className="page-lead">
          Every figure is transcribed directly from archived NVIDIA L4 and A100-80GB ledgers in{" "}
          <code>docs/fleet/TRAINING_RESULTS.md</code> — spanning <code>text2sql_heldout</code>, the
          sealed 2,330-row final exam, <code>Spider</code> OOD, <code>CISPO</code>/<code>SFT</code>/
          <code>SDPO</code>, and <code>open-v1</code> <code>TPL-1</code> champions. Multi-round SQL
          runs gated each round against the prior checkpoint (shown under <strong>Per-Round Drift</strong>),
          separate from <strong>Cumulative Drift vs Base</strong>.
        </p>
      </div>

      <div className="grid-2">
        <Plate framed>
          <div className="section-header" style={{ marginBottom: 14, paddingBottom: 10 }}>
            <div>
              <span className="plate-kicker">Fig. A · Dev n = 2,000</span>
              <h2 className="section-title" style={{ fontSize: 20 }}>
                Compounding &amp; Scale Trajectory
              </h2>
            </div>
            <div className="tab-row">
              {(["all", "0.6b", "1.7b"] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  className={`chip-btn${trajMode === m ? " active" : ""}`}
                  onClick={() => setTrajMode(m)}
                >
                  {m === "all" ? "All" : m.toUpperCase()}
                </button>
              ))}
            </div>
          </div>
          <TrajectoryChart mode={trajMode} />
        </Plate>

        <Plate framed>
          <div className="section-header" style={{ marginBottom: 14, paddingBottom: 10 }}>
            <div>
              <span className="plate-kicker">Fig. B · Anchor Drift</span>
              <h2 className="section-title" style={{ fontSize: 20 }}>
                Measured TV vs. Pinsker &radic;(KL/2)
              </h2>
            </div>
            <span className="badge badge-brass">verdigris = TV · copper = Pinsker</span>
          </div>
          <PinskerChart />
        </Plate>
      </div>

      <section className="section">
        <div className="section-header">
          <div>
            <span className="plate-kicker">Campaign Ledger</span>
            <h2 className="section-title">Sortable Verified Results ({filteredRows.length})</h2>
          </div>
          <button type="button" className="btn" onClick={exportJson}>
            Export JSON
          </button>
        </div>

        <div className="toolbar">
          <div className="tab-row" role="group" aria-label="Filter by campaign category">
            {(
              [
                ["all", "All Runs"],
                ["open-v1", "open-v1"],
                ["sql", "SQL / Final Exam"],
                ["tpl1", "TPL-1 / CISPO / SFT"],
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

          <input
            type="search"
            className="search-box"
            placeholder="Search model, run, status..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            aria-label="Search campaign rows"
          />
        </div>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th className="sortable" onClick={() => toggleSort("model")}>
                  Model {sortKey === "model" ? (sortDir === -1 ? "v" : "^") : ""}
                </th>
                <th>Run / Arm</th>
                <th>Task · Split</th>
                <th className="num sortable" onClick={() => toggleSort("acc")}>
                  Acc {sortKey === "acc" ? (sortDir === -1 ? "v" : "^") : ""}
                </th>
                <th className="num sortable" onClick={() => toggleSort("delta")}>
                  Delta {sortKey === "delta" ? (sortDir === -1 ? "v" : "^") : ""}
                </th>
                <th className="num sortable" onClick={() => toggleSort("z")}>
                  z {sortKey === "z" ? (sortDir === -1 ? "v" : "^") : ""}
                </th>
                <th className="num">Per-Round Drift</th>
                <th className="num sortable" onClick={() => toggleSort("tv")}>
                  Cum. TV vs Base {sortKey === "tv" ? (sortDir === -1 ? "v" : "^") : ""}
                </th>
                <th className="num sortable" onClick={() => toggleSort("kl")}>
                  Cum. KL vs Base {sortKey === "kl" ? (sortDir === -1 ? "v" : "^") : ""}
                </th>
                <th className="num sortable" onClick={() => toggleSort("ptsPerTv")}>
                  pts/TV {sortKey === "ptsPerTv" ? (sortDir === -1 ? "v" : "^") : ""}
                </th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {filteredRows.map((r) => (
                <tr key={`${r.model}-${r.run}-${r.split}`}>
                  <td style={{ color: "var(--ink)", fontWeight: 600 }}>{r.model}</td>
                  <td className="mono" style={{ fontSize: 12 }}>
                    {r.run}
                  </td>
                  <td className="mono" style={{ fontSize: 11.5 }}>
                    {r.task}
                    <div style={{ color: "var(--ink-muted)" }}>{r.split}</div>
                  </td>
                  <td className="num">{r.acc.toFixed(2)}%</td>
                  <td
                    className="num"
                    style={{
                      color:
                        r.delta > 0
                          ? "var(--verdigris-hi)"
                          : r.delta < 0
                            ? "var(--crimson-hi)"
                            : "var(--ink-muted)"
                    }}
                  >
                    {r.delta > 0 ? `+${r.delta.toFixed(2)}` : r.delta.toFixed(2)}
                  </td>
                  <td className="num">{r.z !== null ? r.z.toFixed(2) : "-"}</td>
                  <td className="num mono" style={{ fontSize: 11.5 }}>
                    {r.roundTv != null || r.roundKl != null
                      ? `TV ${r.roundTv != null ? r.roundTv.toFixed(4) : "-"} / KL ${r.roundKl != null ? r.roundKl.toFixed(4) : "-"}`
                      : r.tv != null
                        ? `TV ${r.tv.toFixed(4)} / KL ${r.kl != null ? r.kl.toFixed(4) : "-"}`
                        : "-"}
                  </td>
                  <td className="num">{r.tv !== null ? r.tv.toFixed(4) : "-"}</td>
                  <td className="num">{r.kl !== null ? r.kl.toFixed(4) : "-"}</td>
                  <td className="num">{r.ptsPerTv !== null ? r.ptsPerTv.toFixed(1) : "-"}</td>
                  <td>
                    <span className={`badge ${badgeClass(r.outcome)}`}>{r.status}</span>
                    {r.note && (
                      <div className="mono" style={{ fontSize: 10.5, color: "var(--ink-muted)", marginTop: 3, maxWidth: 260 }}>
                        {r.note}
                      </div>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
