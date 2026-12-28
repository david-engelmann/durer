import React, { useState } from "react";
import { PINSKER_DATA, TRAJECTORY_DATA } from "../data/durerData";

interface TooltipState {
  x: number;
  y: number;
  lines: string[];
}

export const TrajectoryChart: React.FC<{ mode: "all" | "0.6b" | "1.7b" }> = ({ mode }) => {
  const [tip, setTip] = useState<TooltipState | null>(null);

  const W = 720;
  const H = 310;
  const pad = { l: 48, r: 170, t: 24, b: 42 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;
  const lo = 40;
  const hi = 70;

  const sx = (i: number) => pad.l + (i / 4) * pw;
  const sy = (pct: number) => pad.t + ph - ((pct - lo) / (hi - lo)) * ph;

  const series = [];
  if (mode === "all" || mode === "0.6b") {
    series.push({
      id: "s1",
      name: "0.6B Seed 1",
      color: "var(--brass)",
      pts: TRAJECTORY_DATA.s1,
      endTag: "0.6B s1 R3",
      dy: 12
    });
    series.push({
      id: "s0",
      name: "0.6B Seed 0",
      color: "var(--steel)",
      pts: TRAJECTORY_DATA.s0,
      endTag: "0.6B R4 hot",
      dy: 7
    });
  }
  if (mode === "all" || mode === "1.7b") {
    series.push({
      id: "m1_7b",
      name: "1.7B Ladder",
      color: "var(--verdigris)",
      pts: TRAJECTORY_DATA.m1_7b,
      endTag: "1.7B blaze",
      dy: 6
    });
  }

  return (
    <div className="chart-host" onMouseLeave={() => setTip(null)}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Compounding dev accuracy trajectory">
        <rect
          x={pad.l}
          y={pad.t}
          width={pw}
          height={ph}
          fill="var(--chart-bg)"
          stroke="var(--border)"
          strokeWidth="1"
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
                x={pad.l - 10}
                y={y + 4}
                fill="var(--ink-muted)"
                fontSize="11"
                textAnchor="end"
                fontFamily="var(--font-mono)"
              >
                {tick}%
              </text>
            </g>
          );
        })}

        {["Base", "Round 1", "Round 2", "Round 3", "Round 4"].map((lbl, i) => (
          <text
            key={lbl}
            x={sx(i)}
            y={H - 14}
            fill="var(--ink-muted)"
            fontSize="11.5"
            textAnchor="middle"
            fontFamily="var(--font-mono)"
          >
            {lbl}
          </text>
        ))}

        {TRAJECTORY_DATA.refs.map((ref) => {
          const y = sy(ref.acc);
          return (
            <g key={ref.name}>
              <line
                x1={pad.l}
                y1={y}
                x2={pad.l + pw}
                y2={y}
                stroke="var(--ink-dim)"
                strokeWidth="1.2"
                strokeDasharray="5 4"
              />
              <text
                x={pad.l + pw + 8}
                y={y + (ref.name.includes("1.7B") ? -4 : -5)}
                fill="var(--ink-secondary)"
                fontSize="10.4"
                fontFamily="var(--font-mono)"
              >
                {ref.name} {ref.acc.toFixed(1)}%
              </text>
            </g>
          );
        })}

        {series.map((g) => {
          const d = g.pts
            .map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.acc).toFixed(1)}`)
            .join(" ");
          const last = g.pts[g.pts.length - 1];
          return (
            <g key={g.id}>
              <path
                d={d}
                fill="none"
                stroke={g.color}
                strokeWidth="2.5"
                strokeLinejoin="round"
                strokeLinecap="round"
              />
              {g.pts.map((p) => {
                const cx = sx(p.x);
                const cy = sy(p.acc);
                return (
                  <g key={`${g.id}-${p.label}`}>
                    <circle cx={cx} cy={cy} r="6.5" fill="var(--chart-bg)" />
                    <circle
                      cx={cx}
                      cy={cy}
                      r="4.5"
                      fill={g.color}
                      style={{ cursor: "pointer" }}
                      onMouseMove={(e) => {
                        const lines = [
                          `${g.name} · ${p.label}`,
                          `Dev Acc: ${p.acc.toFixed(2)}%`,
                          `Delta: +${p.delta.toFixed(2)} pts`
                        ];
                        if (p.tv !== null) lines.push(`Anchor TV: ${p.tv.toFixed(4)}`);
                        lines.push(p.note);
                        setTip({ x: e.clientX, y: e.clientY, lines });
                      }}
                    />
                  </g>
                );
              })}
              <text
                x={pad.l + pw + 8}
                y={sy(last.acc) + g.dy}
                fill={g.color}
                fontSize="10.4"
                fontWeight="700"
                fontFamily="var(--font-mono)"
              >
                {g.endTag} {last.acc.toFixed(1)}%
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
            top: Math.min(window.innerHeight - 130, tip.y + 14)
          }}
        >
          {tip.lines.join("\n")}
        </div>
      )}
    </div>
  );
};

export const PinskerChart: React.FC = () => {
  const [tip, setTip] = useState<TooltipState | null>(null);
  const rows = PINSKER_DATA;
  const rowH = 30;
  const W = 580;
  const H = 62 + rows.length * rowH;
  const pad = { l: 168, r: 58, t: 30, b: 30 };
  const pw = W - pad.l - pad.r;
  const vmax = 0.92;
  const sx = (v: number) => pad.l + (Math.min(vmax, v) / vmax) * pw;

  return (
    <div className="chart-host" onMouseLeave={() => setTip(null)}>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label="Measured TV drift versus Pinsker upper bound"
      >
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
              y={H - 10}
              fill="var(--ink-muted)"
              fontSize="10.5"
              textAnchor="middle"
              fontFamily="var(--font-mono)"
            >
              {tick.toFixed(1)}
            </text>
          </g>
        ))}

        {/* 0.068 round TV cap */}
        <line
          x1={sx(0.068)}
          y1={pad.t - 6}
          x2={sx(0.068)}
          y2={pad.t + rows.length * rowH}
          stroke="var(--crimson)"
          strokeWidth="1.2"
          strokeDasharray="3 3"
        />
        <text
          x={sx(0.068)}
          y={pad.t - 10}
          fill="var(--crimson-hi)"
          fontSize="9.5"
          textAnchor="middle"
          fontFamily="var(--font-mono)"
        >
          0.068
        </text>

        {/* 0.205 total TV cap */}
        <line
          x1={sx(0.205)}
          y1={pad.t - 6}
          x2={sx(0.205)}
          y2={pad.t + rows.length * rowH}
          stroke="var(--brass)"
          strokeWidth="1.2"
          strokeDasharray="4 3"
        />
        <text
          x={sx(0.205)}
          y={pad.t - 10}
          fill="var(--brass-hi)"
          fontSize="9.5"
          textAnchor="middle"
          fontFamily="var(--font-mono)"
        >
          0.205 cap
        </text>

        {rows.map((r, idx) => {
          const pin = Math.sqrt(r.kl / 2);
          const ratio = pin / r.tv;
          const yc = pad.t + idx * rowH + rowH / 2;
          const lines = [
            r.label,
            `Measured TV: ${r.tv.toFixed(4)}`,
            `KL vs base: ${r.kl.toFixed(4)} nats`,
            `Pinsker sqrt(KL/2): ${pin.toFixed(4)}`,
            `Gap: ${ratio.toFixed(2)}x tighter`
          ];
          return (
            <g
              key={r.label}
              style={{ cursor: "pointer" }}
              onMouseMove={(e) => setTip({ x: e.clientX, y: e.clientY, lines })}
            >
              <text
                x={pad.l - 10}
                y={yc + 4}
                fill="var(--ink-secondary)"
                fontSize="10.8"
                textAnchor="end"
                fontFamily="var(--font-mono)"
              >
                {r.label}
              </text>
              <line
                x1={sx(r.tv)}
                y1={yc}
                x2={sx(pin)}
                y2={yc}
                stroke="var(--border-strong)"
                strokeWidth="5"
                strokeLinecap="round"
              />
              <circle cx={sx(r.tv)} cy={yc} r="4.5" fill="var(--verdigris)" />
              <circle cx={sx(pin)} cy={yc} r="4.5" fill="var(--copper)" />
              <text
                x={Math.min(W - 44, sx(pin) + 9)}
                y={yc + 4}
                fill="var(--brass-hi)"
                fontSize="10"
                fontWeight="700"
                fontFamily="var(--font-mono)"
              >
                {ratio.toFixed(1)}x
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
            top: Math.min(window.innerHeight - 130, tip.y + 14)
          }}
        >
          {tip.lines.join("\n")}
        </div>
      )}
    </div>
  );
};
