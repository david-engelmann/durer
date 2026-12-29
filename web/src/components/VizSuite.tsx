import React, { useMemo, useState } from "react";
import { CAMPAIGN_ROWS, PINSKER_DATA, TRAJECTORY_DATA } from "../data/durerData";

interface TooltipState {
  x: number;
  y: number;
  lines: string[];
}

export type VizTabId = "frontier" | "trajectory" | "pinsker";

export const VizSuite: React.FC = () => {
  const [tab, setTab] = useState<VizTabId>("frontier");

  return (
    <div className="viz-panel">
      <div className="viz-header">
        <div>
          <h2 className="section-title" style={{ fontSize: 19 }}>
            {tab === "frontier"
              ? "Malleability Frontier — TV Drift vs. Paired Gain"
              : tab === "trajectory"
                ? "Compounding & Scale Trajectory — Dev n = 2,000"
                : "Measured TV vs. Pinsker √(KL/2) Upper Bound"}
          </h2>
          <p style={{ margin: "3px 0 0", fontSize: 13, color: "var(--ink-muted)" }}>
            {tab === "frontier"
              ? "Hover or click any point or row to inspect verified runs inside and outside the 0.068 TV cap."
              : tab === "trajectory"
                ? "Multi-round compounding RLVR measured on fixed text2sql_heldout dev split against larger base references."
                : "Empirical anchor TV stays 2× to 12.1× tighter than the worst-case Pinsker bound."}
          </p>
        </div>

        <div className="segmented" role="tablist" aria-label="Benchmark chart view">
          {(
            [
              ["frontier", "Malleability Frontier"],
              ["trajectory", "Compounding Trajectory"],
              ["pinsker", "TV vs. Pinsker"]
            ] as [VizTabId, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={tab === id}
              className={`seg-btn${tab === id ? " active" : ""}`}
              onClick={() => setTab(id)}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      <div className="viz-body">
        {tab === "frontier" && <FrontierScatter />}
        {tab === "trajectory" && <TrajectoryPanel />}
        {tab === "pinsker" && <PinskerDumbbell />}
      </div>
    </div>
  );
};

/* ── 1. Malleability Frontier Scatter + Ranked Sync List ───────── */
const FrontierScatter: React.FC = () => {
  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const [tip, setTip] = useState<TooltipState | null>(null);

  const points = useMemo(() => {
    return CAMPAIGN_ROWS.filter((r) => r.tv !== null && r.outcome !== "baseline")
      .map((r) => ({
        key: `${r.model}-${r.run}-${r.split}`,
        row: r,
        tv: r.tv as number,
        delta: r.delta
      }))
      .sort((a, b) => (b.row.ptsPerTv ?? -9999) - (a.row.ptsPerTv ?? -9999));
  }, []);

  const activePoint = selectedKey
    ? points.find((p) => p.key === selectedKey) ?? points[0]
    : points[0];

  const W = 740;
  const H = 390;
  const pad = { l: 58, r: 28, t: 38, b: 48 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;
  const tvMax = 0.148;
  const yMin = -22;
  const yMax = 108;

  const sx = (tv: number) => pad.l + (Math.min(tvMax, Math.max(0, tv)) / tvMax) * pw;
  const sy = (d: number) => pad.t + ph - ((Math.min(yMax, Math.max(yMin, d)) - yMin) / (yMax - yMin)) * ph;

  const capX = sx(0.068);
  const zeroY = sy(0);

  const colorFor = (outcome: string) =>
    outcome === "promoted"
      ? "var(--emerald)"
      : outcome === "vetoed"
        ? "var(--crimson)"
        : "var(--copper)";

  return (
    <div className="frontier-layout">
      <div className="chart-host" onMouseLeave={() => setTip(null)}>
        <div className="viz-legend">
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "var(--emerald)" }} />
            Promoted
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "var(--crimson)" }} />
            Vetoed
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: "var(--copper)" }} />
            Eval / Retention
          </span>
          <span className="legend-item">
            <span
              style={{
                width: 12,
                height: 10,
                borderRadius: 2,
                background: "var(--safe-zone)",
                border: "1px solid var(--safe-zone-border)",
                display: "inline-block"
              }}
            />
            Safe TV &le; 0.068
          </span>
        </div>

        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Malleability frontier scatter chart">
          <rect
            x={pad.l}
            y={pad.t}
            width={pw}
            height={ph}
            rx="6"
            fill="var(--chart-bg)"
            stroke="var(--border)"
          />

          {/* Shaded emerald safe zone (TV <= 0.068) */}
          <rect
            x={pad.l}
            y={pad.t}
            width={Math.max(0, capX - pad.l)}
            height={ph}
            fill="var(--safe-zone)"
          />

          {/* Horizontal grid ticks */}
          {[-20, 0, 20, 40, 60, 80, 100].map((tick) => {
            const y = sy(tick);
            return (
              <g key={tick}>
                <line
                  x1={pad.l}
                  y1={y}
                  x2={pad.l + pw}
                  y2={y}
                  stroke={tick === 0 ? "var(--chart-axis)" : "var(--chart-grid)"}
                  strokeWidth={tick === 0 ? 1.2 : 1}
                />
                <text
                  x={pad.l - 10}
                  y={y + 4}
                  textAnchor="end"
                  fill="var(--ink-dim)"
                  fontSize="11"
                  fontFamily="var(--font-mono)"
                >
                  {tick > 0 ? `+${tick}` : tick}
                </text>
              </g>
            );
          })}

          {/* Vertical grid ticks */}
          {[0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14].map((tv) => {
            const x = sx(tv);
            return (
              <g key={tv}>
                <line
                  x1={x}
                  y1={pad.t}
                  x2={x}
                  y2={pad.t + ph}
                  stroke="var(--chart-grid)"
                  strokeWidth="1"
                />
                <text
                  x={x}
                  y={pad.t + ph + 18}
                  textAnchor="middle"
                  fill="var(--ink-dim)"
                  fontSize="10.5"
                  fontFamily="var(--font-mono)"
                >
                  {tv.toFixed(2)}
                </text>
              </g>
            );
          })}

          {/* Cap line at TV = 0.068 with pill label safely ABOVE plot */}
          <line
            x1={capX}
            y1={pad.t - 6}
            x2={capX}
            y2={pad.t + ph}
            stroke="var(--emerald)"
            strokeWidth="1.4"
            strokeDasharray="4 4"
          />
          <rect
            x={capX - 54}
            y={pad.t - 28}
            width="108"
            height="20"
            rx="10"
            fill="var(--emerald-soft)"
            stroke="var(--emerald-line)"
          />
          <text
            x={capX}
            y={pad.t - 14.5}
            textAnchor="middle"
            fill="var(--emerald-hi)"
            fontSize="10.5"
            fontWeight="700"
            fontFamily="var(--font-mono)"
          >
            TV cap 0.068
          </text>

          {/* Axis labels */}
          <text
            x={pad.l + pw / 2}
            y={H - 8}
            textAnchor="middle"
            fill="var(--ink-muted)"
            fontSize="11.5"
            fontFamily="var(--font-sans)"
          >
            Measured Cumulative Anchor TV Drift (lower is safer)
          </text>
          <text
            x={14}
            y={pad.t + ph / 2}
            textAnchor="middle"
            fill="var(--ink-muted)"
            fontSize="11.5"
            fontFamily="var(--font-sans)"
            transform={`rotate(-90 14 ${pad.t + ph / 2})`}
          >
            Paired Gain (pp)
          </text>

          {/* Active hover crosshair */}
          {activePoint && (
            <g pointerEvents="none" opacity="0.5">
              <line
                x1={sx(activePoint.tv)}
                y1={pad.t}
                x2={sx(activePoint.tv)}
                y2={pad.t + ph}
                stroke="var(--ink-dim)"
                strokeDasharray="3 3"
                strokeWidth="1"
              />
              <line
                x1={pad.l}
                y1={sy(activePoint.delta)}
                x2={pad.l + pw}
                y2={sy(activePoint.delta)}
                stroke="var(--ink-dim)"
                strokeDasharray="3 3"
                strokeWidth="1"
              />
            </g>
          )}

          {/* Zero baseline subtle label */}
          <text
            x={pad.l + pw - 6}
            y={zeroY - 5}
            textAnchor="end"
            fill="var(--ink-dim)"
            fontSize="10"
            fontFamily="var(--font-mono)"
          >
            0 pp
          </text>

          {/* Scatter dots */}
          {points.map((p) => {
            const cx = sx(p.tv);
            const cy = sy(p.delta);
            const isActive = activePoint?.key === p.key;
            const c = colorFor(p.row.outcome);
            return (
              <g key={p.key}>
                {isActive && (
                  <circle cx={cx} cy={cy} r="11" fill={c} opacity="0.22" pointerEvents="none" />
                )}
                <circle
                  cx={cx}
                  cy={cy}
                  r={isActive ? 6.5 : 4.8}
                  fill={c}
                  stroke="var(--chart-bg)"
                  strokeWidth={isActive ? 2 : 1.2}
                  style={{ cursor: "pointer", transition: "r 0.14s ease" }}
                  onMouseEnter={(e) => {
                    setSelectedKey(p.key);
                    setTip({
                      x: e.clientX,
                      y: e.clientY,
                      lines: [
                        `${p.row.model}`,
                        `${p.row.run}`,
                        `Gain: ${p.delta > 0 ? "+" : ""}${p.delta.toFixed(2)} pp (${p.row.acc.toFixed(2)}%)`,
                        `TV: ${p.tv.toFixed(4)}${p.row.kl !== null ? ` · KL: ${p.row.kl.toFixed(4)}` : ""}`,
                        `${p.row.ptsPerTv !== null ? `${p.row.ptsPerTv.toFixed(1)} pts/TV · ` : ""}${p.row.status}`
                      ]
                    });
                  }}
                  onMouseMove={(e) =>
                    setTip({
                      x: e.clientX,
                      y: e.clientY,
                      lines: [
                        `${p.row.model}`,
                        `${p.row.run}`,
                        `Gain: ${p.delta > 0 ? "+" : ""}${p.delta.toFixed(2)} pp (${p.row.acc.toFixed(2)}%)`,
                        `TV: ${p.tv.toFixed(4)}${p.row.kl !== null ? ` · KL: ${p.row.kl.toFixed(4)}` : ""}`,
                        `${p.row.ptsPerTv !== null ? `${p.row.ptsPerTv.toFixed(1)} pts/TV · ` : ""}${p.row.status}`
                      ]
                    })
                  }
                  onClick={() => setSelectedKey(p.key)}
                />
              </g>
            );
          })}
        </svg>

        {activePoint && (
          <div
            style={{
              marginTop: 10,
              padding: "10px 14px",
              borderRadius: "var(--radius-sm)",
              background: "var(--bg-inset)",
              border: "1px solid var(--border)",
              display: "flex",
              flexWrap: "wrap",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 10,
              fontSize: 12.5
            }}
          >
            <div>
              <strong style={{ color: "var(--ink)" }}>{activePoint.row.model}</strong>{" "}
              <span className="mono" style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                · {activePoint.row.run} · {activePoint.row.split}
              </span>
            </div>
            <div className="mono tabular" style={{ display: "flex", gap: 14, flexWrap: "wrap", fontSize: 12 }}>
              <span style={{ color: activePoint.delta >= 0 ? "var(--emerald-hi)" : "var(--crimson-hi)" }}>
                {activePoint.delta > 0 ? "+" : ""}
                {activePoint.delta.toFixed(2)} pp
              </span>
              <span style={{ color: "var(--ink-secondary)" }}>TV {activePoint.tv.toFixed(4)}</span>
              <span style={{ color: "var(--copper-hi)" }}>
                {activePoint.row.ptsPerTv !== null ? `${activePoint.row.ptsPerTv.toFixed(1)} pts/TV` : "-"}
              </span>
            </div>
          </div>
        )}

        {tip && (
          <div
            className="chart-tooltip"
            style={{
              left: Math.min(window.innerWidth - 300, tip.x + 14),
              top: Math.min(window.innerHeight - 140, tip.y + 14)
            }}
          >
            {tip.lines.join("\n")}
          </div>
        )}
      </div>

      {/* Synchronized Ranked List */}
      <div className="ranked-panel">
        <div className="ranked-head">Ranked by pts / TV ({points.length})</div>
        <div className="ranked-list">
          {points.map((p, idx) => {
            const isActive = activePoint?.key === p.key;
            return (
              <button
                key={p.key}
                type="button"
                className={`ranked-row${isActive ? " active" : ""}`}
                onMouseEnter={() => setSelectedKey(p.key)}
                onClick={() => setSelectedKey(p.key)}
              >
                <span className="ranked-idx">{idx + 1}</span>
                <span style={{ minWidth: 0 }}>
                  <div className="ranked-name">{p.row.model}</div>
                  <div className="ranked-sub">
                    {p.row.task} · TV {p.tv.toFixed(4)}
                  </div>
                </span>
                <span
                  className="ranked-val"
                  style={{
                    color:
                      p.row.outcome === "promoted"
                        ? "var(--emerald-hi)"
                        : p.row.outcome === "vetoed"
                          ? "var(--crimson-hi)"
                          : "var(--copper-hi)"
                  }}
                >
                  {p.row.ptsPerTv !== null ? p.row.ptsPerTv.toFixed(0) : "-"}
                </span>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};

/* ── 2. Full-Width Compounding & Scale Trajectory ──────────────── */
const TrajectoryPanel: React.FC = () => {
  const [mode, setMode] = useState<"all" | "0.6b" | "1.7b">("all");
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [tip, setTip] = useState<TooltipState | null>(null);

  const W = 960;
  const H = 360;
  const pad = { l: 56, r: 34, t: 28, b: 44 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;
  const lo = 40;
  const hi = 70;

  const sx = (i: number) => pad.l + (i / 4) * pw;
  const sy = (pct: number) => pad.t + ph - ((pct - lo) / (hi - lo)) * ph;

  const series = [];
  if (mode === "all" || mode === "1.7b") {
    series.push({
      id: "m1_7b",
      name: "Qwen3-1.7B Ladder (66.35%)",
      color: "var(--emerald)",
      pts: TRAJECTORY_DATA.m1_7b
    });
  }
  if (mode === "all" || mode === "0.6b") {
    series.push({
      id: "s0",
      name: "Qwen3-0.6B Seed 0 (59.75%)",
      color: "var(--steel)",
      pts: TRAJECTORY_DATA.s0
    });
    series.push({
      id: "s1",
      name: "Qwen3-0.6B Seed 1 (57.65%)",
      color: "var(--copper)",
      pts: TRAJECTORY_DATA.s1
    });
  }

  return (
    <div>
      <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 12, marginBottom: 14 }}>
        <div className="viz-legend" style={{ marginBottom: 0 }}>
          {series.map((g) => (
            <span key={g.id} className="legend-item">
              <span className="legend-swatch" style={{ background: g.color }} />
              {g.name}
            </span>
          ))}
          <span className="legend-item">
            <span className="legend-line" />
            Untrained base refs
          </span>
        </div>

        <div className="segmented">
          {(["all", "0.6b", "1.7b"] as const).map((m) => (
            <button
              key={m}
              type="button"
              className={`seg-btn${mode === m ? " active" : ""}`}
              onClick={() => setMode(m)}
            >
              {m === "all" ? "All" : m.toUpperCase()}
            </button>
          ))}
        </div>
      </div>

      <div
        className="chart-host"
        onMouseLeave={() => {
          setTip(null);
          setHoverIdx(null);
        }}
      >
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Compounding dev accuracy trajectory">
          <rect
            x={pad.l}
            y={pad.t}
            width={pw}
            height={ph}
            rx="6"
            fill="var(--chart-bg)"
            stroke="var(--border)"
          />

          {[40, 45, 50, 55, 60, 65, 70].map((tick) => {
            const y = sy(tick);
            return (
              <g key={tick}>
                <line
                  x1={pad.l}
                  y1={y}
                  x2={pad.l + pw}
                  y2={y}
                  stroke={tick === 40 ? "var(--chart-axis)" : "var(--chart-grid)"}
                  strokeWidth="1"
                />
                <text
                  x={pad.l - 12}
                  y={y + 4}
                  textAnchor="end"
                  fill="var(--ink-dim)"
                  fontSize="11.5"
                  fontFamily="var(--font-mono)"
                >
                  {tick}%
                </text>
              </g>
            );
          })}

          {["Base", "Round 1", "Round 2", "Round 3", "Round 4"].map((lbl, i) => (
            <g key={lbl}>
              <line
                x1={sx(i)}
                y1={pad.t}
                x2={sx(i)}
                y2={pad.t + ph}
                stroke={hoverIdx === i ? "var(--border-strong)" : "var(--chart-grid)"}
                strokeWidth={hoverIdx === i ? 1.4 : 1}
              />
              <text
                x={sx(i)}
                y={H - 14}
                textAnchor="middle"
                fill={hoverIdx === i ? "var(--ink)" : "var(--ink-dim)"}
                fontSize="12"
                fontFamily="var(--font-mono)"
              >
                {lbl}
              </text>
            </g>
          ))}

          {/* Reference lines with clean inset pills */}
          {TRAJECTORY_DATA.refs.map((ref) => {
            const y = sy(ref.acc);
            const isBelow = ref.name.includes("1.7B");
            const label = `${ref.name} · ${ref.acc.toFixed(2)}%`;
            const pillW = Math.max(172, Math.round(label.length * 6.8 + 18));
            const pillY = isBelow ? y + 5 : y - 22;
            const textY = isBelow ? y + 17.5 : y - 9.5;
            return (
              <g key={ref.name}>
                <line
                  x1={pad.l}
                  y1={y}
                  x2={pad.l + pw}
                  y2={y}
                  stroke="var(--ink-dim)"
                  strokeWidth="1.2"
                  strokeDasharray="6 5"
                  opacity="0.7"
                />
                <rect
                  x={pad.l + 10}
                  y={pillY}
                  width={pillW}
                  height="18"
                  rx="9"
                  fill="var(--bg-elevated)"
                  stroke="var(--border-strong)"
                />
                <text
                  x={pad.l + 10 + pillW / 2}
                  y={textY}
                  textAnchor="middle"
                  fill="var(--ink-secondary)"
                  fontSize="10.2"
                  fontWeight="600"
                  fontFamily="var(--font-mono)"
                >
                  {label}
                </text>
              </g>
            );
          })}

          {/* Hover vertical scrub guide */}
          {hoverIdx !== null && (
            <line
              x1={sx(hoverIdx)}
              y1={pad.t}
              x2={sx(hoverIdx)}
              y2={pad.t + ph}
              stroke="var(--emerald)"
              strokeWidth="1.2"
              strokeDasharray="4 4"
              opacity="0.75"
              pointerEvents="none"
            />
          )}

          {/* Data series */}
          {series.map((g) => {
            const d = g.pts
              .map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.acc).toFixed(1)}`)
              .join(" ");
            return (
              <g key={g.id}>
                <path
                  d={d}
                  fill="none"
                  stroke={g.color}
                  strokeWidth="2.8"
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
                {g.pts.map((p) => {
                  const cx = sx(p.x);
                  const cy = sy(p.acc);
                  const isHovered = hoverIdx === p.x;
                  return (
                    <g key={`${g.id}-${p.label}`}>
                      <circle cx={cx} cy={cy} r={isHovered ? 8.5 : 6.5} fill="var(--chart-bg)" />
                      <circle
                        cx={cx}
                        cy={cy}
                        r={isHovered ? 5.5 : 4.5}
                        fill={g.color}
                        style={{ cursor: "pointer" }}
                        onMouseMove={(e) => {
                          setHoverIdx(p.x);
                          const lines = [
                            `${g.name.split(" (")[0]} · ${p.label}`,
                            `Dev Acc: ${p.acc.toFixed(2)}%`,
                            `Delta: +${p.delta.toFixed(2)} pp`
                          ];
                          if (p.tv !== null) lines.push(`Anchor TV: ${p.tv.toFixed(4)}`);
                          lines.push(p.note);
                          setTip({ x: e.clientX, y: e.clientY, lines });
                        }}
                      />
                    </g>
                  );
                })}
              </g>
            );
          })}
        </svg>

        {tip && (
          <div
            className="chart-tooltip"
            style={{
              left: Math.min(window.innerWidth - 300, tip.x + 14),
              top: Math.min(window.innerHeight - 140, tip.y + 14)
            }}
          >
            {tip.lines.join("\n")}
          </div>
        )}
      </div>
    </div>
  );
};

/* ── 3. Full-Width Measured TV vs. Pinsker Dumbbell Chart ──────── */
const PinskerDumbbell: React.FC = () => {
  const [tip, setTip] = useState<TooltipState | null>(null);

  const rows = useMemo(() => {
    return [...PINSKER_DATA]
      .map((r) => {
        const pin = Math.sqrt(r.kl / 2);
        const ratio = r.tv > 0 ? pin / r.tv : 0;
        return { ...r, pin, ratio };
      })
      .sort((a, b) => b.ratio - a.ratio);
  }, []);

  const rowH = 30;
  const W = 940;
  const H = 68 + rows.length * rowH;
  // Dedicated right column (x > pad.l + pw) keeps multiplier badges strictly OUTSIDE axis lines
  const pad = { l: 210, r: 96, t: 38, b: 34 };
  const pw = W - pad.l - pad.r;
  const vmax = 0.94;
  const sx = (v: number) => pad.l + (Math.min(vmax, v) / vmax) * pw;
  const badgeColX = W - pad.r + 18;

  return (
    <div>
      <div className="viz-legend">
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: "var(--emerald)" }} />
          Measured Anchor TV
        </span>
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: "var(--copper)" }} />
          Pinsker Bound √(KL / 2)
        </span>
        <span style={{ marginLeft: "auto", fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--ink-dim)" }}>
          Sorted by tightness ratio (Pinsker / TV)
        </span>
      </div>

      <div className="chart-host" onMouseLeave={() => setTip(null)}>
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Measured TV drift versus Pinsker upper bound">
          <rect
            x={pad.l}
            y={pad.t}
            width={pw}
            height={rows.length * rowH}
            rx="6"
            fill="var(--chart-bg)"
            stroke="var(--border)"
          />

          {[0, 0.2, 0.4, 0.6, 0.8].map((tick) => (
            <g key={tick}>
              <line
                x1={sx(tick)}
                y1={pad.t}
                x2={sx(tick)}
                y2={pad.t + rows.length * rowH}
                stroke={tick === 0 ? "var(--chart-axis)" : "var(--chart-grid)"}
                strokeWidth="1"
              />
              <text
                x={sx(tick)}
                y={H - 12}
                textAnchor="middle"
                fill="var(--ink-dim)"
                fontSize="11"
                fontFamily="var(--font-mono)"
              >
                {tick.toFixed(1)}
              </text>
            </g>
          ))}

          {/* 0.068 per-round cap line */}
          <line
            x1={sx(0.068)}
            y1={pad.t - 6}
            x2={sx(0.068)}
            y2={pad.t + rows.length * rowH}
            stroke="var(--emerald)"
            strokeWidth="1.2"
            strokeDasharray="4 4"
          />
          <text
            x={sx(0.068)}
            y={pad.t - 12}
            textAnchor="middle"
            fill="var(--emerald-hi)"
            fontSize="10.5"
            fontWeight="600"
            fontFamily="var(--font-mono)"
          >
            0.068
          </text>

          {/* 0.205 total cap line */}
          <line
            x1={sx(0.205)}
            y1={pad.t - 6}
            x2={sx(0.205)}
            y2={pad.t + rows.length * rowH}
            stroke="var(--copper)"
            strokeWidth="1.2"
            strokeDasharray="4 4"
          />
          <text
            x={sx(0.205)}
            y={pad.t - 12}
            textAnchor="middle"
            fill="var(--copper-hi)"
            fontSize="10.5"
            fontWeight="600"
            fontFamily="var(--font-mono)"
          >
            0.205 cap
          </text>

          {/* Dedicated right column header */}
          <text
            x={badgeColX + 30}
            y={pad.t - 12}
            textAnchor="middle"
            fill="var(--ink-dim)"
            fontSize="10"
            fontWeight="600"
            fontFamily="var(--font-mono)"
          >
            TIGHTER
          </text>

          {rows.map((r, idx) => {
            const yc = pad.t + idx * rowH + rowH / 2;
            const lines = [
              r.label,
              `Measured TV: ${r.tv.toFixed(4)}`,
              `KL vs base: ${r.kl.toFixed(4)} nats`,
              `Pinsker √(KL/2): ${r.pin.toFixed(4)}`,
              `Tightness: ${r.ratio.toFixed(2)}× tighter`
            ];
            return (
              <g
                key={r.label}
                style={{ cursor: "pointer" }}
                onMouseMove={(e) => setTip({ x: e.clientX, y: e.clientY, lines })}
              >
                {idx % 2 === 1 && (
                  <rect
                    x={pad.l + 1}
                    y={pad.t + idx * rowH}
                    width={pw - 2}
                    height={rowH}
                    fill="var(--border-subtle)"
                    pointerEvents="none"
                  />
                )}
                <text
                  x={pad.l - 12}
                  y={yc + 4}
                  textAnchor="end"
                  fill="var(--ink-secondary)"
                  fontSize="11.5"
                  fontFamily="var(--font-mono)"
                >
                  {r.label}
                </text>
                <line
                  x1={sx(r.tv)}
                  y1={yc}
                  x2={sx(r.pin)}
                  y2={yc}
                  stroke="var(--border-strong)"
                  strokeWidth="5"
                  strokeLinecap="round"
                />
                <circle cx={sx(r.tv)} cy={yc} r="4.8" fill="var(--emerald)" />
                <circle cx={sx(r.pin)} cy={yc} r="4.8" fill="var(--copper)" />
                {/* Dedicated multiplier pill strictly outside axis area */}
                <rect
                  x={badgeColX}
                  y={yc - 10}
                  width="60"
                  height="20"
                  rx="10"
                  fill="var(--bg-inset)"
                  stroke={r.ratio >= 10 ? "var(--emerald-line)" : "var(--border)"}
                />
                <text
                  x={badgeColX + 30}
                  y={yc + 3.5}
                  textAnchor="middle"
                  fill={r.ratio >= 10 ? "var(--emerald-hi)" : "var(--ink-secondary)"}
                  fontSize="10.5"
                  fontWeight="700"
                  fontFamily="var(--font-mono)"
                >
                  {r.ratio.toFixed(1)}×
                </text>
              </g>
            );
          })}
        </svg>

        {tip && (
          <div
            className="chart-tooltip"
            style={{
              left: Math.min(window.innerWidth - 300, tip.x + 14),
              top: Math.min(window.innerHeight - 140, tip.y + 14)
            }}
          >
            {tip.lines.join("\n")}
          </div>
        )}
      </div>
    </div>
  );
};
