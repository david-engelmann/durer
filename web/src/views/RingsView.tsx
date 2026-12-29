import React, { useState } from "react";
import { RING_SPECS, VLLM_TX_STEPS } from "../data/durerData";

export const RingsView: React.FC = () => {
  const [ringId, setRingId] = useState(RING_SPECS[0].id);
  const [txIdx, setTxIdx] = useState(0);

  const ring = RING_SPECS.find((r) => r.id === ringId) ?? RING_SPECS[0];
  const tx = VLLM_TX_STEPS[txIdx];

  return (
    <div className="container">
      <div className="page-intro">
        <div className="section-eyebrow">Zero-Trust Architecture</div>
        <h1 className="page-title">Four-Ring Isolation &amp; Transactional vLLM Sync</h1>
        <p className="page-lead">
          Training and rollout generation (Rings 2–3) have zero permission to sign receipts, modify
          specs, or activate serving weights. Select any ring or transaction phase to inspect UIDs,
          Landlock ABI &ge; 4 rules, seccomp allowlists, and live-verified status.
        </p>
      </div>

      <div className="ring-layout">
        <div className="surface">
          <div className="section-eyebrow" style={{ marginBottom: 12 }}>
            Privilege Ring Stack
          </div>
          <div className="ring-list" role="tablist" aria-label="Privilege rings">
            {RING_SPECS.map((r) => (
              <button
                key={r.id}
                type="button"
                role="tab"
                aria-selected={r.id === ringId}
                className={`ring-item${r.id === ringId ? " active" : ""}`}
                onClick={() => setRingId(r.id)}
              >
                <div style={{ minWidth: 0 }}>
                  <div className="ring-item-title">{r.label}</div>
                  <div className="ring-item-meta">{r.subtitle}</div>
                </div>
                <span className={`badge badge-${r.badgeType}`}>{r.badge}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="surface-elevated">
          <div className="section-header" style={{ marginBottom: 14 }}>
            <div>
              <div className="mono" style={{ fontSize: 11.5, color: "var(--emerald-hi)", marginBottom: 4 }}>
                {ring.uid}
              </div>
              <h2 className="section-title" style={{ fontSize: 22 }}>
                {ring.label}
              </h2>
            </div>
            <span className={`badge badge-${ring.badgeType}`}>{ring.badge}</span>
          </div>

          <p style={{ margin: "0 0 18px", fontSize: 14.5, color: "var(--ink-muted)", lineHeight: 1.6 }}>
            {ring.role}
          </p>

          <div className="stat-grid-4">
            {ring.kvs.map((kv) => (
              <div key={kv.k} className="kv-box">
                <div className="kv-key">{kv.k}</div>
                <div className="kv-val">{kv.v}</div>
              </div>
            ))}
          </div>

          <div className="kv-key" style={{ margin: "20px 0 10px" }}>
            Hard Invariants
          </div>
          <div className="inv-stack">
            {ring.invariants.map((inv) => (
              <div key={inv} className="inv-item">
                {inv}
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Interactive 5-step transactional vLLM hot-swap stepper */}
      <section className="section">
        <div className="section-header">
          <div>
            <div className="section-eyebrow">Fail-Closed Commit Protocol</div>
            <h2 className="section-title">
              durer-commitd &harr; vLLM Transactional Hot-Swap (809 ms)
            </h2>
            <p className="section-desc">
              Verified live against <code>vllm 0.35.0</code> on NVIDIA L4 (
              <code>durer_06b_r3</code>, <code>status: verified</code>) plus 1,000 fault-injected
              cycles.
            </p>
          </div>
        </div>

        <div className="surface-elevated">
          <div className="stepper-pills stepper-pills-5" role="tablist" aria-label="vLLM sync steps">
            {VLLM_TX_STEPS.map((st, idx) => (
              <button
                key={st.num}
                type="button"
                role="tab"
                aria-selected={idx === txIdx}
                className={`step-btn${idx === txIdx ? " active" : ""}`}
                onClick={() => setTxIdx(idx)}
              >
                <span className="step-num">STEP {st.num}</span>
                <span className="step-name">{st.phase}</span>
              </button>
            ))}
          </div>

          <div className="step-detail" role="tabpanel">
            <div className="step-detail-head">
              <h3>
                {tx.num}. {tx.phase}
              </h3>
              <span
                className={`badge ${
                  tx.status === "safe"
                    ? "badge-pass"
                    : tx.status === "fail"
                      ? "badge-veto"
                      : "badge-copper"
                }`}
              >
                {tx.status === "safe"
                  ? "COMMITTED"
                  : tx.status === "fail"
                    ? "FAIL-CLOSED"
                    : "STAGED"}
              </span>
            </div>
            <p>{tx.detail}</p>
            <div className="kv-strip" style={{ gridTemplateColumns: "1fr 1fr" }}>
              <div className="kv-box">
                <div className="kv-key">Wire Operation</div>
                <div className="kv-val">{tx.command}</div>
              </div>
              <div className="kv-box">
                <div className="kv-key">Guarantee</div>
                <div className="kv-val">{tx.guarantee}</div>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};
