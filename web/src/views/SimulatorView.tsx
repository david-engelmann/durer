import React, { useMemo, useState } from "react";
import { CopyButton } from "../components/CopyButton";
import { Plate } from "../components/Plate";
import { LEAN_KERNELS } from "../data/durerData";
import {
  DRIFT_REGIMES,
  SIMULATOR_PRESETS,
  computeWinLossBounds,
  evaluateGate,
  generateLeanSnippet,
  generateReceiptJson
} from "../lib/gateMath";
import type { DriftRegimeId, GateInput } from "../lib/gateMath";

export const SimulatorView: React.FC = () => {
  const [activePresetId, setActivePresetId] = useState<string>(SIMULATOR_PRESETS[0].id);
  const [input, setInput] = useState<GateInput>({ ...SIMULATOR_PRESETS[0].input });
  const [codeTab, setCodeTab] = useState<"lean" | "receipt">("lean");

  const activePreset = SIMULATOR_PRESETS.find((p) => p.id === activePresetId) ?? null;

  const result = useMemo(() => evaluateGate(input), [input]);
  const leanSnippet = useMemo(() => generateLeanSnippet(result), [result]);
  const receiptJson = useMemo(() => generateReceiptJson(result), [result]);

  const applyPreset = (id: string) => {
    const p = SIMULATOR_PRESETS.find((item) => item.id === id);
    if (!p) return;
    setActivePresetId(p.id);
    setInput({ ...p.input });
  };

  const bounds = useMemo(() => computeWinLossBounds(input.baseAcc, input.n), [input.baseAcc, input.n]);

  const updateField = <K extends keyof GateInput>(key: K, value: GateInput[K]) => {
    setActivePresetId("custom");
    setInput((prev) => {
      const next = { ...prev, [key]: value };
      const b = computeWinLossBounds(next.baseAcc, next.n);
      next.wins = Math.max(0, Math.min(b.maxWins, Math.round(Number(next.wins))));
      next.losses = Math.max(0, Math.min(b.maxLosses, Math.round(Number(next.losses))));
      next.candAcc = Math.max(
        0,
        Math.min(100, Math.round((b.baseAcc + ((next.wins - next.losses) / b.n) * 100) * 100) / 100)
      );
      return next;
    });
  };

  const tvPct = Math.min(100, (result.summary.roundTv / Math.max(0.25, result.regime.perRoundTvCap * 1.4)) * 100);
  const tvCapPct = Math.min(
    100,
    (result.regime.perRoundTvCap / Math.max(0.25, result.regime.perRoundTvCap * 1.4)) * 100
  );
  const cumScale = Math.max(0.42, result.regime.totalTvCap * 1.25);
  const cumPct = Math.min(100, (result.summary.cumTv / cumScale) * 100);
  const cumCapPct = Math.min(100, (result.regime.totalTvCap / cumScale) * 100);
  const klScale = Math.max(2.0, result.regime.klCap * 1.2);
  const klPct = Math.min(100, (result.summary.anchorKl / klScale) * 100);
  const klCapPct = Math.min(100, (result.regime.klCap / klScale) * 100);

  return (
    <div className="container">
      <div className="page-intro">
        <span className="plate-kicker">Interactive Lab · Ring 1 &amp; Lean 4.36.0</span>
        <h1 className="page-title">Promotion Gate &amp; MultiRoundEnvelope Simulator</h1>
        <p className="page-lead">
          Adjust paired win/loss counts, measured total-variation drift, anchor KL, spectral norm,
          and drift regime (<code>rlvr</code> / <code>sft</code> / <code>hybrid</code>) to compute
          exact gate verdicts and emit live Lean 4.36.0 <code>SafeMeasuredTVCommit</code> code plus
          canonical JSON receipts.
        </p>
      </div>

      {/* Presets */}
      <div className="preset-row" role="group" aria-label="Verified campaign presets">
        {SIMULATOR_PRESETS.map((p) => (
          <button
            key={p.id}
            type="button"
            className={`chip-btn${activePresetId === p.id ? " active" : ""}`}
            onClick={() => applyPreset(p.id)}
          >
            {p.label}
          </button>
        ))}
      </div>

      {activePreset && (
        <Plate className="section" framed={false}>
          <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", gap: 8 }}>
            <div>
              <strong style={{ color: "var(--ink)" }}>{activePreset.shortDesc}</strong>
              <div className="mono" style={{ fontSize: 11.5, color: "var(--ink-muted)", marginTop: 3 }}>
                Source: {activePreset.source}
              </div>
            </div>
            <span className={`badge ${result.promote ? "badge-pass" : "badge-veto"}`}>
              {result.promote ? "PASS" : "VETO"}
            </span>
          </div>
          <div className="mono" style={{ fontSize: 11.5, color: "var(--brass-hi)", marginTop: 8 }}>
            Note: {activePreset.note}
          </div>
        </Plate>
      )}

      <div className="sim-layout" style={{ marginTop: 20 }}>
        {/* Left: Controls */}
        <Plate framed>
          <div className="plate-kicker" style={{ marginBottom: 12 }}>
            Candidate Telemetry &amp; Drift Regime
          </div>

          <div className="regime-bar" role="radiogroup" aria-label="Drift regime">
            {(Object.keys(DRIFT_REGIMES) as DriftRegimeId[]).map((rid) => {
              const r = DRIFT_REGIMES[rid];
              return (
                <button
                  key={rid}
                  type="button"
                  role="radio"
                  aria-checked={input.regime === rid}
                  className={`step-btn${input.regime === rid ? " active" : ""}`}
                  onClick={() => updateField("regime", rid)}
                >
                  <span className="step-num">{rid.toUpperCase()}</span>
                  <span className="step-name" style={{ fontSize: 11 }}>
                    TV&le;{r.perRoundTvCap} · KL&le;{r.klCap}
                  </span>
                </button>
              );
            })}
          </div>

          <div className="control-grid">
            <SliderRow
              id="baseAcc"
              label="Base Acc (%)"
              min={0}
              max={100}
              step={0.1}
              value={input.baseAcc}
              onChange={(v) => updateField("baseAcc", v)}
            />
            <div className="slider-row">
              <div className="slider-head">
                <label htmlFor="candAccDerived">Cand Acc (derived)</label>
                <span id="candAccDerived" className="tabular mono">
                  {result.summary.candAcc.toFixed(2)}%
                </span>
              </div>
              <div className="mono" style={{ fontSize: 11, color: "var(--ink-muted)", paddingTop: 4 }}>
                base + (W - L) / {result.summary.n} · W &le; {bounds.maxWins}, L &le; {bounds.maxLosses}
              </div>
            </div>
            <SliderRow
              id="wins"
              label="Paired Wins (W)"
              min={0}
              max={bounds.maxWins}
              step={1}
              value={result.summary.wins}
              onChange={(v) => updateField("wins", v)}
            />
            <SliderRow
              id="losses"
              label="Paired Losses (L)"
              min={0}
              max={bounds.maxLosses}
              step={1}
              value={result.summary.losses}
              onChange={(v) => updateField("losses", v)}
            />
            <SliderRow
              id="roundTv"
              label="Per-Round TV"
              min={0}
              max={0.25}
              step={0.0005}
              value={input.roundTv}
              onChange={(v) => updateField("roundTv", v)}
            />
            <SliderRow
              id="cumTv"
              label="3-Rnd Cumul. TV"
              min={0}
              max={0.45}
              step={0.0005}
              value={input.cumTv}
              onChange={(v) => updateField("cumTv", v)}
            />
            <SliderRow
              id="anchorKl"
              label="Anchor KL (nats)"
              min={0}
              max={2.2}
              step={0.001}
              value={input.anchorKl}
              onChange={(v) => updateField("anchorKl", v)}
            />
            <SliderRow
              id="spectralNorm"
              label="Spectral Norm"
              min={0}
              max={1.5}
              step={0.005}
              value={input.spectralNorm}
              onChange={(v) => updateField("spectralNorm", v)}
            />
          </div>
        </Plate>

        {/* Right: Verdict + Meters + Obligations */}
        <Plate>
          <div className={`verdict-banner ${result.promote ? "pass" : "veto"}`}>
            <div>
              <div className="mono" style={{ fontSize: 10.5, letterSpacing: "0.14em" }}>
                RING-1 GATE VERDICT · {result.regime.id.toUpperCase()} REGIME
              </div>
              <h2 className="verdict-title">
                {result.promote ? "PROMOTE · ENVELOPE PASS" : "VETO · BLOCKED BY GATE"}
              </h2>
            </div>
            <span className={`badge ${result.promote ? "badge-pass" : "badge-veto"}`}>
              promote: {String(result.promote)}
            </span>
          </div>

          <div className="stat-grid-4">
            <div className="kv-box">
              <div className="kv-key">Paired z-score</div>
              <div className="kv-val tabular" style={{ fontSize: 18 }}>
                {result.pairedZ.toFixed(2)}{" "}
                <span style={{ fontSize: 11, color: "var(--ink-muted)" }}>
                  ({result.deltaPts >= 0 ? "+" : ""}
                  {result.deltaPts.toFixed(2)} pts)
                </span>
              </div>
            </div>
            <div className="kv-box">
              <div className="kv-key">Pinsker sqrt(KL/2)</div>
              <div className="kv-val tabular" style={{ fontSize: 18 }}>
                {result.pinskerBound.toFixed(4)}{" "}
                <span style={{ fontSize: 11, color: "var(--brass-hi)" }}>
                  {result.pinskerLooseness !== null
                    ? `${result.pinskerLooseness.toFixed(1)}x looser`
                    : "-"}
                </span>
              </div>
            </div>
            <div className="kv-box">
              <div className="kv-key">Efficiency (delta / TV)</div>
              <div className="kv-val tabular" style={{ fontSize: 18 }}>
                {result.deltaPerTv !== null ? `${result.deltaPerTv.toFixed(1)} pts/TV` : "-"}
              </div>
            </div>
            <div className="kv-box">
              <div className="kv-key">Triangle Bound</div>
              <div className="kv-val tabular" style={{ fontSize: 18 }}>
                {result.threeRoundTriangleBound.toFixed(4)}{" "}
                <span style={{ fontSize: 11, color: "var(--ink-muted)" }}>
                  ({result.summary.roundsCompleted}r &le; {result.regime.totalTvCap.toFixed(3)})
                </span>
              </div>
            </div>
          </div>

          {/* Drift meters */}
          <div className="meter">
            <div className="meter-head">
              <span>Per-Round TV vs cap ({result.regime.perRoundTvCap.toFixed(3)})</span>
              <span className="tabular">{result.summary.roundTv.toFixed(4)}</span>
            </div>
            <div className="meter-track">
              <div
                className="meter-fill"
                style={{
                  width: `${tvPct}%`,
                  background:
                    result.summary.roundTv <= result.regime.perRoundTvCap + 1e-9
                      ? "var(--verdigris)"
                      : "var(--crimson)"
                }}
              />
              <div className="meter-cap-line" style={{ left: `${tvCapPct}%` }} />
            </div>
          </div>

          <div className="meter">
            <div className="meter-head">
              <span>Cumulative TV vs envelope cap ({result.regime.totalTvCap.toFixed(3)})</span>
              <span className="tabular">{result.summary.cumTv.toFixed(4)}</span>
            </div>
            <div className="meter-track">
              <div
                className="meter-fill"
                style={{
                  width: `${cumPct}%`,
                  background:
                    result.summary.cumTv <= result.regime.totalTvCap + 1e-9
                      ? "var(--verdigris)"
                      : "var(--crimson)"
                }}
              />
              <div className="meter-cap-line" style={{ left: `${cumCapPct}%` }} />
            </div>
          </div>

          <div className="meter">
            <div className="meter-head">
              <span>Anchor KL vs budget ({result.regime.klCap.toFixed(4)} nats)</span>
              <span className="tabular">{result.summary.anchorKl.toFixed(4)}</span>
            </div>
            <div className="meter-track">
              <div
                className="meter-fill"
                style={{
                  width: `${klPct}%`,
                  background:
                    result.summary.anchorKl <= result.regime.klCap + 1e-9
                      ? "var(--verdigris)"
                      : "var(--crimson)"
                }}
              />
              <div className="meter-cap-line" style={{ left: `${klCapPct}%` }} />
            </div>
          </div>

          {/* Obligation checklist */}
          <div className="obligation-stack" style={{ marginTop: 14 }}>
            {result.checks.map((c) => (
              <div key={c.id} className="obligation-row">
                <div>
                  <div className="obligation-name">{c.name}</div>
                  <div className="obligation-detail tabular">{c.detail}</div>
                </div>
                <span className={`badge ${c.ok ? "badge-pass" : "badge-veto"}`}>
                  {c.ok ? "PASS" : "VETO"}
                </span>
              </div>
            ))}
          </div>
        </Plate>
      </div>

      {/* Live Generated Lean 4.36.0 & Receipt */}
      <section className="section">
        <Plate framed>
          <div className="section-header" style={{ borderBottom: "none", marginBottom: 12, paddingBottom: 0 }}>
            <div>
              <span className="plate-kicker">Live Proof &amp; Receipt Synthesis</span>
              <h2 className="section-title" style={{ fontSize: 22 }}>
                Generated Certificate Artifact
              </h2>
            </div>
            <div className="tab-row">
              <button
                type="button"
                className={`chip-btn${codeTab === "lean" ? " active" : ""}`}
                onClick={() => setCodeTab("lean")}
              >
                Solution.lean (4.36.0)
              </button>
              <button
                type="button"
                className={`chip-btn${codeTab === "receipt" ? " active" : ""}`}
                onClick={() => setCodeTab("receipt")}
              >
                receipt.json
              </button>
              <CopyButton
                text={codeTab === "lean" ? leanSnippet : receiptJson}
                label={codeTab === "lean" ? "Copy Lean" : "Copy JSON"}
              />
            </div>
          </div>
          <pre className="code-panel">{codeTab === "lean" ? leanSnippet : receiptJson}</pre>
        </Plate>
      </section>

      {/* 4-kernel CI matrix */}
      <section className="section">
        <div className="section-header">
          <div>
            <span className="plate-kicker">CI Replay Matrix</span>
            <h2 className="section-title">Four-Kernel Lean 4.36.0 Verification</h2>
          </div>
        </div>
        <div className="metric-strip" style={{ marginTop: 0 }}>
          {LEAN_KERNELS.map((k) => (
            <Plate key={k.name} className="metric-card accent-verdigris">
              <div className="mono" style={{ fontSize: 13, fontWeight: 700, color: "var(--ink)" }}>
                {k.name}
              </div>
              <div style={{ fontSize: 12.5, color: "var(--ink-muted)", marginTop: 4 }}>{k.lang}</div>
              <div className="mono" style={{ fontSize: 11, color: "var(--copper-hi)", marginTop: 8 }}>
                {k.ref}
              </div>
              <div style={{ marginTop: 8 }}>
                <span className="badge badge-pass">{k.status}</span>
              </div>
            </Plate>
          ))}
        </div>
      </section>
    </div>
  );
};

interface SliderRowProps {
  id: string;
  label: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (val: number) => void;
}

const SliderRow: React.FC<SliderRowProps> = ({ id, label, min, max, step, value, onChange }) => (
  <div className="slider-control">
    <label htmlFor={id}>{label}</label>
    <input
      id={id}
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(parseFloat(e.target.value))}
    />
    <input
      type="number"
      className="num-input tabular"
      min={min}
      max={max}
      step={step}
      value={value}
      aria-label={`${label} numeric input`}
      onChange={(e) => {
        const parsed = parseFloat(e.target.value);
        if (!Number.isNaN(parsed)) onChange(parsed);
      }}
    />
  </div>
);
