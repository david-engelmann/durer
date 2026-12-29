import React, { useMemo, useState } from "react";
import { CopyButton } from "../components/CopyButton";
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

type WorkbenchTab = "synthesizer" | "verifier";

interface VerifierCheck {
  id: string;
  label: string;
  ok: boolean;
  detail: string;
}

const VERIFIER_PRESETS: { id: string; label: string; json: string }[] = [
  {
    id: "qwen8b",
    label: "Qwen3-8B open-v1",
    json: JSON.stringify(
      {
        schema: "durer-adapter-receipt-v1",
        model: "Qwen3-8B",
        run: "open-v1 Arm 1 (klguard)",
        regime: "rlvr",
        promote: true,
        envelope_pass: true,
        round_tv: 0.0322,
        anchor_kl_nats: 0.2904,
        paired_z: 41.1,
        adapter_digest_blake3:
          "7a3f9c0d1b2e4a5f6c7d8e9f0a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b",
        eval_cone_blake3:
          "c1d2e3f4a5b6c7d8e9f0a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2"
      },
      null,
      2
    )
  },
  {
    id: "sft-veto",
    label: "v2-tpl1-sft Veto",
    json: JSON.stringify(
      {
        schema: "durer-adapter-receipt-v1",
        model: "Qwen3-1.7B",
        run: "v2-tpl1-sft (25 steps)",
        regime: "rlvr",
        promote: false,
        envelope_pass: false,
        round_tv: 0.1329,
        anchor_kl_nats: 1.5475,
        paired_z: 64.2,
        adapter_digest_blake3:
          "2b4c6d8e0f1a3b5c7d9e1f3a5b7c9d1e3f5a7b9c1d3e5f7a9b1c3d5e7f9a1b3c",
        eval_cone_blake3:
          "d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2c3d4e5"
      },
      null,
      2
    )
  },
  {
    id: "sql-exam",
    label: "Qwen3-1.7B SQL Exam",
    json: JSON.stringify(
      {
        schema: "durer-adapter-receipt-v1",
        model: "Qwen3-1.7B",
        run: "blaze s0 (sealed 2,330)",
        regime: "rlvr",
        promote: true,
        envelope_pass: true,
        round_tv: 0.0483,
        anchor_kl_nats: 0.3003,
        paired_z: 6.72,
        adapter_digest_blake3:
          "9f8e7d6c5b4a3f2e1d0c9b8a7f6e5d4c3b2a1f0e9d8c7b6a5f4e3d2c1b0a9f8e",
        eval_cone_blake3:
          "0a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b"
      },
      null,
      2
    )
  }
];

function isHex64(val: unknown): boolean {
  return typeof val === "string" && /^[0-9a-fA-F]{64}$/.test(val);
}

function readNum(obj: Record<string, unknown>, ...keys: string[]): number | null {
  for (const k of keys) {
    const v = obj[k];
    if (typeof v === "number" && Number.isFinite(v)) return v;
  }
  const drift = obj.drift;
  if (drift && typeof drift === "object") {
    const dObj = drift as Record<string, unknown>;
    for (const k of keys) {
      const v = dObj[k];
      if (typeof v === "number" && Number.isFinite(v)) return v;
    }
  }
  const stats = obj.paired_stats;
  if (stats && typeof stats === "object") {
    const sObj = stats as Record<string, unknown>;
    for (const k of keys) {
      const v = sObj[k];
      if (typeof v === "number" && Number.isFinite(v)) return v;
    }
  }
  return null;
}

export const SimulatorView: React.FC = () => {
  const [workbenchTab, setWorkbenchTab] = useState<WorkbenchTab>("synthesizer");

  return (
    <div className="container">
      <div className="page-intro">
        <div className="section-eyebrow">Interactive Workbench · Ring 1 &amp; Lean 4.36.0</div>
        <h1 className="page-title">Promotion Gate &amp; Receipt Sandbox</h1>
        <p className="page-lead">
          Adjust paired win/loss counts, drift budgets, and regimes to synthesize live Lean 4.36.0{" "}
          <code>SafeMeasuredTVCommit</code> proofs — or paste any receipt JSON to run client-side
          invariant checks.
        </p>

        <div style={{ marginTop: 20 }}>
          <div className="segmented" role="tablist" aria-label="Sandbox tool">
            <button
              type="button"
              role="tab"
              aria-selected={workbenchTab === "synthesizer"}
              className={`seg-btn${workbenchTab === "synthesizer" ? " active" : ""}`}
              onClick={() => setWorkbenchTab("synthesizer")}
            >
              Gate &amp; Lean Proof Synthesizer
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={workbenchTab === "verifier"}
              className={`seg-btn${workbenchTab === "verifier" ? " active" : ""}`}
              onClick={() => setWorkbenchTab("verifier")}
            >
              Receipt &amp; Promotion Verifier
            </button>
          </div>
        </div>
      </div>

      {workbenchTab === "synthesizer" ? <GateSynthesizer /> : <ReceiptVerifier />}
    </div>
  );
};

/* ── Tab 1: Gate & Lean Proof Synthesizer ───────────────────────── */
const GateSynthesizer: React.FC = () => {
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

  const bounds = useMemo(
    () => computeWinLossBounds(input.baseAcc, input.n),
    [input.baseAcc, input.n]
  );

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

  const downloadArtifact = () => {
    const isLean = codeTab === "lean";
    const content = isLean ? leanSnippet : receiptJson;
    const blob = new Blob([content], { type: isLean ? "text/plain" : "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = isLean ? "Solution.lean" : "receipt.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const tvScale = Math.max(0.25, result.regime.perRoundTvCap * 1.4);
  const tvPct = Math.min(100, (result.summary.roundTv / tvScale) * 100);
  const tvCapPct = Math.min(100, (result.regime.perRoundTvCap / tvScale) * 100);
  const cumScale = Math.max(0.42, result.regime.totalTvCap * 1.25);
  const cumPct = Math.min(100, (result.summary.cumTv / cumScale) * 100);
  const cumCapPct = Math.min(100, (result.regime.totalTvCap / cumScale) * 100);
  const klScale = Math.max(2.0, result.regime.klCap * 1.2);
  const klPct = Math.min(100, (result.summary.anchorKl / klScale) * 100);
  const klCapPct = Math.min(100, (result.regime.klCap / klScale) * 100);

  return (
    <div>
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
        <div
          className="surface"
          style={{
            marginBottom: 20,
            padding: "16px 20px",
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 12
          }}
        >
          <div>
            <div style={{ fontWeight: 600, color: "var(--ink)", fontSize: 14 }}>
              {activePreset.shortDesc}
            </div>
            <div className="mono" style={{ fontSize: 11.5, color: "var(--ink-muted)", marginTop: 3 }}>
              {activePreset.source}
            </div>
            <div style={{ fontSize: 12, color: "var(--copper-hi)", marginTop: 5 }}>
              {activePreset.note}
            </div>
          </div>
          <span className={`badge ${result.promote ? "badge-pass" : "badge-veto"}`}>
            <span className="badge-dot" />
            {result.promote ? "PASS" : "VETO"}
          </span>
        </div>
      )}

      <div className="sim-layout">
        {/* Controls */}
        <div className="surface-elevated">
          <div className="section-eyebrow" style={{ marginBottom: 14 }}>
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

            <div className="slider-derived">
              <div>
                <div style={{ fontWeight: 600, color: "var(--ink)" }}>Cand Acc (derived)</div>
                <div className="mono" style={{ fontSize: 11, color: "var(--ink-dim)", marginTop: 2 }}>
                  base + (W - L) / {result.summary.n} · W &le; {bounds.maxWins}, L &le;{" "}
                  {bounds.maxLosses}
                </div>
              </div>
              <span
                id="candAccDerived"
                className="tabular mono"
                style={{ fontSize: 17, fontWeight: 700, color: "var(--emerald-hi)" }}
              >
                {result.summary.candAcc.toFixed(2)}%
              </span>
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
        </div>

        {/* Verdict & Meters */}
        <div className="surface">
          <div className={`verdict-banner ${result.promote ? "pass" : "veto"}`}>
            <div>
              <div className="mono" style={{ fontSize: 10.5, letterSpacing: "0.08em", color: "var(--ink-secondary)" }}>
                RING-1 VERDICT · {result.regime.id.toUpperCase()} REGIME
              </div>
              <h2 className="verdict-title">
                {result.promote ? "Promote · Envelope Pass" : "Veto · Blocked by Gate"}
              </h2>
            </div>
            <span className={`badge ${result.promote ? "badge-pass" : "badge-veto"}`}>
              promote: {String(result.promote)}
            </span>
          </div>

          <div className="stat-grid-4">
            <div className="kv-box">
              <div className="kv-key">Paired z-score</div>
              <div className="kv-val tabular" style={{ fontSize: 17 }}>
                {result.pairedZ.toFixed(2)}{" "}
                <span style={{ fontSize: 11, color: "var(--ink-muted)" }}>
                  ({result.deltaPts >= 0 ? "+" : ""}
                  {result.deltaPts.toFixed(2)} pts)
                </span>
              </div>
            </div>
            <div className="kv-box">
              <div className="kv-key">Pinsker √(KL/2)</div>
              <div className="kv-val tabular" style={{ fontSize: 17 }}>
                {result.pinskerBound.toFixed(4)}{" "}
                <span style={{ fontSize: 11, color: "var(--copper-hi)" }}>
                  {result.pinskerLooseness !== null
                    ? `${result.pinskerLooseness.toFixed(1)}× looser`
                    : "—"}
                </span>
              </div>
            </div>
            <div className="kv-box">
              <div className="kv-key">Efficiency (Δ / TV)</div>
              <div className="kv-val tabular" style={{ fontSize: 17 }}>
                {result.deltaPerTv !== null ? `${result.deltaPerTv.toFixed(1)} pts/TV` : "—"}
              </div>
            </div>
            <div className="kv-box">
              <div className="kv-key">Triangle Bound</div>
              <div className="kv-val tabular" style={{ fontSize: 17 }}>
                {result.threeRoundTriangleBound.toFixed(4)}{" "}
                <span style={{ fontSize: 11, color: "var(--ink-muted)" }}>
                  ({result.summary.roundsCompleted}r &le; {result.regime.totalTvCap.toFixed(3)})
                </span>
              </div>
            </div>
          </div>

          <div className="meter">
            <div className="meter-head">
              <span>Per-Round TV vs cap ({result.regime.perRoundTvCap.toFixed(3)})</span>
              <span className="tabular mono">{result.summary.roundTv.toFixed(4)}</span>
            </div>
            <div className="meter-track">
              <div
                className="meter-fill"
                style={{
                  width: `${tvPct}%`,
                  background:
                    result.summary.roundTv <= result.regime.perRoundTvCap + 1e-9
                      ? "var(--emerald)"
                      : "var(--crimson)"
                }}
              />
              <div className="meter-cap-line" style={{ left: `${tvCapPct}%` }} />
            </div>
          </div>

          <div className="meter">
            <div className="meter-head">
              <span>Cumulative TV vs cap ({result.regime.totalTvCap.toFixed(3)})</span>
              <span className="tabular mono">{result.summary.cumTv.toFixed(4)}</span>
            </div>
            <div className="meter-track">
              <div
                className="meter-fill"
                style={{
                  width: `${cumPct}%`,
                  background:
                    result.summary.cumTv <= result.regime.totalTvCap + 1e-9
                      ? "var(--emerald)"
                      : "var(--crimson)"
                }}
              />
              <div className="meter-cap-line" style={{ left: `${cumCapPct}%` }} />
            </div>
          </div>

          <div className="meter">
            <div className="meter-head">
              <span>Anchor KL vs budget ({result.regime.klCap.toFixed(4)} nats)</span>
              <span className="tabular mono">{result.summary.anchorKl.toFixed(4)}</span>
            </div>
            <div className="meter-track">
              <div
                className="meter-fill"
                style={{
                  width: `${klPct}%`,
                  background:
                    result.summary.anchorKl <= result.regime.klCap + 1e-9
                      ? "var(--emerald)"
                      : "var(--crimson)"
                }}
              />
              <div className="meter-cap-line" style={{ left: `${klCapPct}%` }} />
            </div>
          </div>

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
        </div>
      </div>

      {/* Generated Lean 4.36.0 & Receipt */}
      <section className="section">
        <div className="surface-elevated">
          <div className="section-header" style={{ marginBottom: 14 }}>
            <div>
              <div className="section-eyebrow">Live Synthesis</div>
              <h2 className="section-title" style={{ fontSize: 21 }}>
                Generated Certificate Artifact
              </h2>
            </div>
            <div className="tab-row">
              <div className="segmented">
                <button
                  type="button"
                  className={`seg-btn${codeTab === "lean" ? " active" : ""}`}
                  onClick={() => setCodeTab("lean")}
                >
                  Solution.lean (4.36.0)
                </button>
                <button
                  type="button"
                  className={`seg-btn${codeTab === "receipt" ? " active" : ""}`}
                  onClick={() => setCodeTab("receipt")}
                >
                  receipt.json
                </button>
              </div>
              <CopyButton
                text={codeTab === "lean" ? leanSnippet : receiptJson}
                label={codeTab === "lean" ? "Copy Lean" : "Copy JSON"}
              />
              <button type="button" className="btn btn-sm" onClick={downloadArtifact}>
                Download
              </button>
            </div>
          </div>
          <pre className="code-panel">{codeTab === "lean" ? leanSnippet : receiptJson}</pre>
        </div>
      </section>

      {/* 4-kernel CI matrix */}
      <section className="section">
        <div className="section-header">
          <div>
            <div className="section-eyebrow">CI Replay Matrix</div>
            <h2 className="section-title">Four-Kernel Lean 4.36.0 Verification</h2>
          </div>
        </div>
        <div className="grid-4">
          {LEAN_KERNELS.map((k) => (
            <div key={k.name} className="surface" style={{ padding: 18 }}>
              <div className="mono" style={{ fontSize: 13.5, fontWeight: 700, color: "var(--ink)" }}>
                {k.name}
              </div>
              <div style={{ fontSize: 12.5, color: "var(--ink-muted)", marginTop: 4 }}>{k.lang}</div>
              <div className="mono" style={{ fontSize: 11, color: "var(--copper-hi)", marginTop: 8 }}>
                {k.ref}
              </div>
              <div style={{ marginTop: 10 }}>
                <span className="badge badge-pass">{k.status}</span>
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};

/* ── Tab 2: Receipt & Promotion Verifier ────────────────────────── */
const ReceiptVerifier: React.FC = () => {
  const [presetId, setPresetId] = useState(VERIFIER_PRESETS[0].id);
  const [rawJson, setRawJson] = useState(VERIFIER_PRESETS[0].json);

  const loadPreset = (id: string) => {
    const p = VERIFIER_PRESETS.find((x) => x.id === id);
    if (!p) return;
    setPresetId(id);
    setRawJson(p.json);
  };

  const verification = useMemo(() => {
    let parsed: Record<string, unknown>;
    try {
      const obj = JSON.parse(rawJson);
      if (!obj || typeof obj !== "object" || Array.isArray(obj)) {
        return { error: "Receipt root must be a JSON object.", checks: [] as VerifierCheck[], allOk: false };
      }
      parsed = obj as Record<string, unknown>;
    } catch (e) {
      return {
        error: e instanceof Error ? e.message : "Invalid JSON syntax.",
        checks: [] as VerifierCheck[],
        allOk: false
      };
    }

    const tv = readNum(parsed, "round_tv", "tv");
    const kl = readNum(parsed, "anchor_kl_nats", "kl");
    const promote = parsed.promote === true;
    const envelopePass = parsed.envelope_pass === true;
    const adapterDigestOk = isHex64(parsed.adapter_digest_blake3);
    const coneDigestOk = isHex64(parsed.eval_cone_blake3);
    const tvCap = parsed.regime === "sft" || parsed.regime === "hybrid" ? 0.2 : 0.068;
    const klCap = parsed.regime === "sft" || parsed.regime === "hybrid" ? 2.0 : 0.430336;

    const checks: VerifierCheck[] = [
      {
        id: "promote",
        label: "promote === true",
        ok: promote,
        detail: `Received ${String(parsed.promote)}`
      },
      {
        id: "envelope",
        label: "envelope_pass === true",
        ok: envelopePass,
        detail: `Received ${String(parsed.envelope_pass)}`
      },
      {
        id: "tv",
        label: `Measured TV <= ${tvCap}`,
        ok: tv !== null && tv >= 0 && tv <= tvCap + 1e-9,
        detail: tv !== null ? `round_tv = ${tv.toFixed(4)} vs cap ${tvCap}` : "Missing numeric round_tv"
      },
      {
        id: "kl",
        label: `Anchor KL <= ${klCap.toFixed(3)} nats`,
        ok: kl !== null && kl >= 0 && kl <= klCap + 1e-9,
        detail:
          kl !== null
            ? `anchor_kl_nats = ${kl.toFixed(4)} vs cap ${klCap.toFixed(3)}`
            : "Missing numeric anchor_kl_nats"
      },
      {
        id: "adapter_digest",
        label: "adapter_digest_blake3 (64 hex)",
        ok: adapterDigestOk,
        detail:
          typeof parsed.adapter_digest_blake3 === "string"
            ? `Length ${parsed.adapter_digest_blake3.length} chars`
            : "Missing 64-char hex digest"
      },
      {
        id: "cone_digest",
        label: "eval_cone_blake3 (64 hex)",
        ok: coneDigestOk,
        detail:
          typeof parsed.eval_cone_blake3 === "string"
            ? `Length ${parsed.eval_cone_blake3.length} chars`
            : "Missing 64-char hex digest"
      }
    ];

    return { error: null, checks, allOk: checks.every((c) => c.ok) };
  }, [rawJson]);

  return (
    <div>
      <div className="preset-row" role="group" aria-label="Load receipt preset">
        {VERIFIER_PRESETS.map((p) => (
          <button
            key={p.id}
            type="button"
            className={`chip-btn${presetId === p.id ? " active" : ""}`}
            onClick={() => loadPreset(p.id)}
          >
            {p.label}
          </button>
        ))}
      </div>

      <div className="sim-layout">
        <div className="surface-elevated">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
            <div className="section-eyebrow" style={{ marginBottom: 0 }}>
              Receipt JSON Input
            </div>
            <CopyButton text={rawJson} label="Copy JSON" />
          </div>
          <textarea
            className="json-textarea"
            value={rawJson}
            onChange={(e) => {
              setPresetId("custom");
              setRawJson(e.target.value);
            }}
            spellCheck={false}
            aria-label="Paste receipt JSON to verify"
          />
          <div style={{ marginTop: 10, fontSize: 12, color: "var(--ink-dim)" }}>
            100% client-side verification. Cryptographic Ed25519 signature checks run inside Ring-0{" "}
            <code>durer-commitd</code>.
          </div>
        </div>

        <div className="surface">
          <div className={`verdict-banner ${verification.allOk ? "pass" : "veto"}`}>
            <div>
              <div className="mono" style={{ fontSize: 10.5, letterSpacing: "0.08em", color: "var(--ink-secondary)" }}>
                CLIENT-SIDE RECEIPT AUDIT
              </div>
              <h2 className="verdict-title">
                {verification.error
                  ? "Invalid JSON Payload"
                  : verification.allOk
                    ? "Verified · All Invariants Pass"
                    : "Rejected · Invariant Failure"}
              </h2>
            </div>
            <span className={`badge ${verification.allOk ? "badge-pass" : "badge-veto"}`}>
              {verification.allOk ? "PASS" : "FAIL"}
            </span>
          </div>

          {verification.error ? (
            <div className="obligation-row" style={{ borderColor: "var(--crimson-line)" }}>
              <div>
                <div className="obligation-name">JSON Parse Error</div>
                <div className="obligation-detail" style={{ color: "var(--crimson-hi)" }}>
                  {verification.error}
                </div>
              </div>
              <span className="badge badge-veto">ERR</span>
            </div>
          ) : (
            <div className="obligation-stack">
              {verification.checks.map((c) => (
                <div key={c.id} className="obligation-row">
                  <div>
                    <div className="obligation-name mono">{c.label}</div>
                    <div className="obligation-detail">{c.detail}</div>
                  </div>
                  <span className={`badge ${c.ok ? "badge-pass" : "badge-veto"}`}>
                    {c.ok ? "PASS" : "FAIL"}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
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
