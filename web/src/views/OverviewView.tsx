import React, { useState } from "react";
import { CopyButton } from "../components/CopyButton";
import { Plate } from "../components/Plate";
import { PolyhedronMark } from "../components/PolyhedronMark";
import {
  GATED_ROUND_STAGES,
  HARDWARE_MATRIX,
  HEADLINE_METRICS,
  UNGATED_CONTRASTS
} from "../data/durerData";
import type { RoutePath } from "../lib/router";

interface OverviewViewProps {
  onNavigate: (to: RoutePath) => void;
}

const PIP_CMD = 'pip install "durer[train]"';
const CARGO_CMD = "cargo install durer-commitd durer-sandbox";

export const OverviewView: React.FC<OverviewViewProps> = ({ onNavigate }) => {
  const [stageIdx, setStageIdx] = useState(0);
  const stage = GATED_ROUND_STAGES[stageIdx];

  const go = (e: React.MouseEvent<HTMLAnchorElement>, to: RoutePath) => {
    e.preventDefault();
    onNavigate(to);
  };

  return (
    <div className="container">
      {/* Hero */}
      <section className="hero-grid">
        <div>
          <span className="plate-kicker">Plate I · Rust Ring-0 &amp; Lean 4.36.0</span>
          <h1 className="hero-headline">
            RL training is untrusted code. <em>Nothing ships until it passes the gate.</em>
          </h1>
          <p className="hero-body">
            Durer compounds small Apache-2.0 models inside a four-ring Rust control plane. A
            candidate adapter ships only after winning a paired statistical test, staying inside a
            measured total-variation drift envelope on fixed anchors, passing exact sign-test
            retention, and carrying a passing Lean 4.36.0 certificate (<code>envelope_pass: true</code>) and Ed25519 Merkle receipt.
          </p>

          <div className="hero-cta-row">
            <a
              href="/simulator"
              className="btn btn-primary"
              onClick={(e) => go(e, "/simulator")}
            >
              Open Gate Simulator
            </a>
            <a href="/benchmarks" className="btn" onClick={(e) => go(e, "/benchmarks")}>
              Explore Verified Runs
            </a>
            <a href="/rings" className="btn" onClick={(e) => go(e, "/rings")}>
              Inspect Ring 0-3
            </a>
          </div>

          <div className="install-stack">
            <div className="install-cmd">
              <span>
                <span className="prompt">$</span>
                <code>{PIP_CMD}</code>
              </span>
              <CopyButton text={PIP_CMD} label="Copy" />
            </div>
            <div className="install-cmd">
              <span>
                <span className="prompt">$</span>
                <code>{CARGO_CMD}</code>
              </span>
              <CopyButton text={CARGO_CMD} label="Copy" />
            </div>
          </div>
        </div>

        <Plate framed className="hero-art-plate">
          <div className="hero-poly-wrap">
            <PolyhedronMark size={290} detailed />
          </div>
          <div className="plate-caption">
            Fig. 1 · Truncated Rhombohedron · Four-Ring Isolation &amp; Proof Envelope
          </div>
        </Plate>
      </section>

      {/* Headline Metric Strip */}
      <section className="metric-strip" aria-label="Headline verified metrics">
        {HEADLINE_METRICS.map((m) => (
          <Plate key={m.label} className={`metric-card accent-${m.accent}`}>
            <div className="metric-label">{m.label}</div>
            <div className="metric-value tabular">{m.value}</div>
            <div className="metric-sub">{m.sub}</div>
          </Plate>
        ))}
      </section>

      {/* Why Ungated RL Fails */}
      <section className="section">
        <div className="section-header">
          <div>
            <span className="plate-kicker">Plate II · Failure Evidence</span>
            <h2 className="section-title">Why Ungated RL Fails</h2>
            <p className="section-desc">
              Every contrast below comes directly from archived GPU campaigns in{" "}
              <code>docs/fleet/TRAINING_RESULTS.md</code> — zero synthetic examples.
            </p>
          </div>
          <a href="/simulator" className="btn" onClick={(e) => go(e, "/simulator")}>
            Test in Simulator
          </a>
        </div>

        <div className="grid-3">
          {UNGATED_CONTRASTS.map((c) => (
            <Plate key={c.title} className="contrast-card">
              <div>
                <div className="mono" style={{ fontSize: "11px", color: "var(--copper-hi)" }}>
                  {c.task}
                </div>
                <h3 style={{ marginTop: "4px" }}>{c.title}</h3>
              </div>
              <p style={{ margin: 0, fontSize: "13.5px", color: "var(--ink-secondary)" }}>
                {c.summary}
              </p>
              <div className="contrast-row">
                <div className="contrast-box bad">
                  <div className="contrast-box-head">
                    <span>{c.bad.label}</span>
                    <span className="badge badge-veto">{c.bad.badge}</span>
                  </div>
                  <div style={{ color: "var(--ink)", fontWeight: 600 }}>{c.bad.detail}</div>
                  <div className="contrast-box-meta">{c.bad.meta}</div>
                </div>
                <div className="contrast-box good">
                  <div className="contrast-box-head">
                    <span>{c.good.label}</span>
                    <span className="badge badge-pass">{c.good.badge}</span>
                  </div>
                  <div style={{ color: "var(--ink)", fontWeight: 600 }}>{c.good.detail}</div>
                  <div className="contrast-box-meta">{c.good.meta}</div>
                </div>
              </div>
            </Plate>
          ))}
        </div>
      </section>

      {/* 8-Stage Crash-Safe Gated Round Stepper */}
      <section className="section">
        <div className="section-header">
          <div>
            <span className="plate-kicker">Plate III · Round Ledger</span>
            <h2 className="section-title">Eight Crash-Safe Stages per Gated Round</h2>
            <p className="section-desc">
              Click any stage to inspect its privilege ring, artifact digest, hard guard, and
              fail-closed recovery behavior.
            </p>
          </div>
        </div>

        <Plate framed>
          <div className="stepper-pills" role="tablist" aria-label="Gated round stages">
            {GATED_ROUND_STAGES.map((st, idx) => (
              <button
                key={st.num}
                type="button"
                role="tab"
                aria-selected={idx === stageIdx}
                className={`step-btn${idx === stageIdx ? " active" : ""}`}
                onClick={() => setStageIdx(idx)}
              >
                <span className="step-num">STAGE {st.num}</span>
                <span className="step-name">{st.name}</span>
              </button>
            ))}
          </div>

          <div className="step-detail" role="tabpanel">
            <div className="step-detail-head">
              <h3>
                {stage.num}. {stage.name}
              </h3>
              <span className="badge badge-copper">{stage.ring}</span>
            </div>
            <p>{stage.summary}</p>
            <div className="kv-strip">
              <div className="kv-box">
                <div className="kv-key">Artifact Emitted</div>
                <div className="kv-val">{stage.artifact}</div>
              </div>
              <div className="kv-box">
                <div className="kv-key">Hard Invariant</div>
                <div className="kv-val">{stage.guard}</div>
              </div>
              <div className="kv-box">
                <div className="kv-key">On Failure</div>
                <div className="kv-val">{stage.onFail}</div>
              </div>
            </div>
          </div>
        </Plate>
      </section>

      {/* Honest Hardware Verification Matrix */}
      <section className="section">
        <div className="section-header">
          <div>
            <span className="plate-kicker">Plate IV · Audit Ledger</span>
            <h2 className="section-title">Honest Hardware Verification Matrix</h2>
            <p className="section-desc">
              Clear separation between capabilities verified on real L4 / A100-80GB / Linux 7.0.0 CI
              hardware versus interface or wire-format-only modules.
            </p>
          </div>
        </div>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Capability</th>
                <th>Verified State</th>
                <th>Evidence &amp; Scope Notes</th>
              </tr>
            </thead>
            <tbody>
              {HARDWARE_MATRIX.map((row) => (
                <tr key={row.capability}>
                  <td style={{ color: "var(--ink)", fontWeight: 600 }}>{row.capability}</td>
                  <td>
                    <span className={`badge badge-${row.badge}`}>{row.status}</span>
                  </td>
                  <td>{row.evidence}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
