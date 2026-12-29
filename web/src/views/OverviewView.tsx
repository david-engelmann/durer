import React, { useState } from "react";
import { ControlPlaneSandbox } from "../components/ControlPlaneSandbox";
import { CopyButton } from "../components/CopyButton";
import { HeroBackdrop } from "../components/HeroBackdrop";
import { HARDWARE_MATRIX } from "../data/durerData";
import type { RoutePath } from "../lib/router";

interface OverviewViewProps {
  onNavigate: (to: RoutePath) => void;
}

interface HeroOutcome {
  id: string;
  tab: string;
  model: string;
  sub: string;
  baseAcc: number;
  candAcc: number;
  tv: number;
  tvCap: number;
  kl: number;
  klCap: number;
  z: string;
  efficiency: string;
  verdict: "PROMOTE" | "VETO" | "RESCUED";
  verdictClass: "badge-pass" | "badge-veto" | "badge-pass";
  note: string;
}

const HERO_OUTCOMES: HeroOutcome[] = [
  {
    id: "qwen8b-v2",
    tab: "Qwen3-8B (tpl1-v2)",
    model: "Qwen3-8B · strict tpl1-v2",
    sub: "tpl1_novel_dsl_v2 · test n=500 · 381W / 0L",
    baseAcc: 15.4,
    candAcc: 91.6,
    tv: 0.0277,
    tvCap: 0.068,
    kl: 0.1962,
    klCap: 0.430336,
    z: "39.97",
    efficiency: "2,747 pts/TV",
    verdict: "PROMOTE",
    verdictClass: "badge-pass",
    note: "Zero-caveat tpl1-v2 · manifest aeeeccb6f716 · step 25 best_in_budget"
  },
  {
    id: "sft",
    tab: "SFT Overshoot",
    model: "Qwen3-1.7B · v2-tpl1-sft",
    sub: "25 steps, 91.8 s · RLVR drift envelope",
    baseAcc: 10.8,
    candAcc: 100.0,
    tv: 0.1329,
    tvCap: 0.068,
    kl: 1.5475,
    klCap: 0.430336,
    z: "64.20",
    efficiency: "671 pts/TV",
    verdict: "VETO",
    verdictClass: "badge-veto",
    note: "Blocked: TV 1.95× and KL 3.60× above RLVR caps"
  },
  {
    id: "ministral",
    tab: "Ministral 2e-5",
    model: "Ministral-3-3B-Instruct",
    sub: "open-v1 Arm 2 · lr 8e-5 -> 2e-5",
    baseAcc: 23.8,
    candAcc: 52.4,
    tv: 0.0552,
    tvCap: 0.068,
    kl: 0.0772,
    klCap: 0.430336,
    z: "14.14",
    efficiency: "518 pts/TV",
    verdict: "RESCUED",
    verdictClass: "badge-pass",
    note: "4× lower LR flipped -19.8 pp collapse to +28.6 pp win"
  }
];

interface VisualContrast {
  title: string;
  task: string;
  summary: string;
  bad: {
    label: string;
    badge: string;
    baseAcc: number;
    candAcc: number;
    tv: number;
    kl: number;
  };
  good: {
    label: string;
    badge: string;
    baseAcc: number;
    candAcc: number;
    tv: number;
    kl: number;
  };
}

const VISUAL_CONTRASTS: VisualContrast[] = [
  {
    title: "v2-tpl1-sft (25 steps, 91.8 s)",
    task: "tpl1_novel_dsl · Qwen3-1.7B",
    summary:
      "Accuracy hits 100%, yet drift breaches both RLVR caps. Durer refuses to silently ship SFT-magnitude updates under RLVR envelopes.",
    bad: {
      label: "RLVR Envelope Check",
      badge: "VETO",
      baseAcc: 10.8,
      candAcc: 100.0,
      tv: 0.1329,
      kl: 1.5475
    },
    good: {
      label: "v2-tpl1-1_7b (CISPO, 40s)",
      badge: "PROMOTE",
      baseAcc: 10.8,
      candAcc: 52.4,
      tv: 0.0479,
      kl: 0.3786
    }
  },
  {
    title: "Ministral-3-3B-Instruct-2512",
    task: "tpl1_novel_dsl · EU 3B",
    summary:
      "Aggressive learning rates destroy a strong zero-shot prior. Lowering LR 4× turns collapse into a certified champion.",
    bad: {
      label: "standard-v1 (lr = 8e-5)",
      badge: "COLLAPSE",
      baseAcc: 23.8,
      candAcc: 4.0,
      tv: 0.0954,
      kl: 0.1282
    },
    good: {
      label: "open-v1 Arm 2 (lr = 2e-5)",
      badge: "PROMOTE",
      baseAcc: 23.8,
      candAcc: 52.4,
      tv: 0.0552,
      kl: 0.0772
    }
  },
  {
    title: "Qwen3-8B (Pareto #1)",
    task: "tpl1_novel_dsl · 8.0B base",
    summary:
      "Unstopped SDPO overshoots KL even at 100%. Adding --stop-on-kl-cap + best_in_budget keeps 99.8% while halving KL.",
    bad: {
      label: "standard-v1 (no KL stop)",
      badge: "KL VETO",
      baseAcc: 23.0,
      candAcc: 100.0,
      tv: 0.037,
      kl: 0.6229
    },
    good: {
      label: "open-v1 Arm 1 (best_in_budget)",
      badge: "PROMOTE #1",
      baseAcc: 22.6,
      candAcc: 99.8,
      tv: 0.0322,
      kl: 0.2904
    }
  }
];

const PIP_CMD = 'pip install "durer[train]"';
const CARGO_CMD = "cargo install durer-commitd durer-sandbox";

export const OverviewView: React.FC<OverviewViewProps> = ({ onNavigate }) => {
  const [heroIdx, setHeroIdx] = useState(0);
  const [bgPaused, setBgPaused] = useState(false);
  const [cliTab, setCliTab] = useState<"pip" | "cargo">("pip");

  const outcome = HERO_OUTCOMES[heroIdx];
  const tvScale = 0.15;
  const tvPct = Math.min(100, (outcome.tv / tvScale) * 100);
  const tvCapPct = Math.min(100, (outcome.tvCap / tvScale) * 100);
  const tvOk = outcome.tv <= outcome.tvCap;
  const klOk = outcome.kl <= outcome.klCap;

  const go = (e: React.MouseEvent<HTMLAnchorElement>, to: RoutePath) => {
    e.preventDefault();
    onNavigate(to);
  };

  return (
    <div>
      {/* ── Above-the-Fold Hero ─────────────────────────── */}
      <section className="hero-shell">
        <HeroBackdrop paused={bgPaused} />

        <div className="container">
          <div className="hero-grid">
            <div className="hero-left">
              <div className="hero-kicker">
                <span className="hero-kicker-dot" />
                Rust Ring-0 · Lean 4.36.0
              </div>

              <h1 className="hero-headline">
                RL training is untrusted code.{" "}
                <span className="hero-gradient">Nothing ships until it passes the gate.</span>
              </h1>

              <p className="hero-body">
                Durer compounds small Apache-2.0 models inside a four-ring Rust control plane. Every
                adapter must pass paired significance, stay inside measured anchor-TV caps, and
                carry a passing Lean 4.36.0 certificate (<code>envelope_pass: true</code>) before
                Ring-0 signs the hot-swap.
              </p>

              <div className="hero-cta-row">
                <a
                  href="/simulator"
                  className="btn btn-primary"
                  onClick={(e) => go(e, "/simulator")}
                >
                  Launch live sandbox →
                </a>
                <a href="/benchmarks" className="btn" onClick={(e) => go(e, "/benchmarks")}>
                  Explore benchmarks
                </a>
              </div>

              <div className="hero-stat-strip" aria-label="Headline verified results">
                <div className="hero-stat-item">
                  <div className="hero-stat-val emerald">+76.2 pp</div>
                  <div className="hero-stat-lbl">Strict tpl1-v2 champion</div>
                </div>
                <div className="hero-stat-item">
                  <div className="hero-stat-val">64.55%</div>
                  <div className="hero-stat-lbl">Sealed 2,330 SQL exam</div>
                </div>
                <div className="hero-stat-item">
                  <div className="hero-stat-val copper">809 ms</div>
                  <div className="hero-stat-lbl">Live vLLM hot-swap</div>
                </div>
              </div>
            </div>

            {/* Interactive Hero Proof Card */}
            <div className="hero-proof-card" aria-label="Interactive recorded gate outcome card">
              <div className="proof-tabs" role="tablist" aria-label="Recorded outcome presets">
                {HERO_OUTCOMES.map((o, idx) => (
                  <button
                    key={o.id}
                    type="button"
                    role="tab"
                    aria-selected={idx === heroIdx}
                    className={`proof-tab${idx === heroIdx ? " active" : ""}`}
                    onClick={() => setHeroIdx(idx)}
                  >
                    {o.tab}
                  </button>
                ))}
              </div>

              <div className="proof-head">
                <div>
                  <div className="proof-model">{outcome.model}</div>
                  <div className="proof-sub">{outcome.sub}</div>
                </div>
                <span className={`badge ${outcome.verdictClass}`}>
                  <span className="badge-dot" />
                  {outcome.verdict}
                </span>
              </div>

              {/* Base -> Candidate accuracy bar */}
              <div className="proof-metric-block">
                <div className="proof-metric-row">
                  <span className="proof-metric-label">Task Accuracy (Base → Candidate)</span>
                  <span className="proof-metric-val">
                    {outcome.baseAcc.toFixed(1)}% → {outcome.candAcc.toFixed(1)}%
                  </span>
                </div>
                <div className="bar-track">
                  <div
                    className={`bar-fill ${tvOk && klOk ? "emerald" : "crimson"}`}
                    style={{ width: `${outcome.candAcc}%` }}
                  />
                  <div
                    className="bar-base-tick"
                    style={{ left: `${outcome.baseAcc}%` }}
                    title={`Base: ${outcome.baseAcc}%`}
                  />
                </div>
              </div>

              {/* Measured TV vs 0.068 cap */}
              <div className="proof-metric-block">
                <div className="proof-metric-row">
                  <span className="proof-metric-label">Measured TV vs. 0.068 cap</span>
                  <span
                    className="proof-metric-val"
                    style={{ color: tvOk ? "var(--emerald-hi)" : "var(--crimson-hi)" }}
                  >
                    {outcome.tv.toFixed(4)} {tvOk ? "≤ 0.068" : "> 0.068"}
                  </span>
                </div>
                <div className="bar-track">
                  <div
                    className={`bar-fill ${tvOk ? "emerald" : "crimson"}`}
                    style={{ width: `${tvPct}%` }}
                  />
                  <div
                    className="bar-cap-tick"
                    style={{ left: `${tvCapPct}%` }}
                    title="RLVR cap: 0.068"
                  />
                </div>
              </div>

              {/* Compact 3-cell telemetry strip */}
              <div className="proof-mini-grid">
                <div className="proof-mini-cell">
                  <div className="proof-mini-k">Anchor KL</div>
                  <div
                    className="proof-mini-v"
                    style={{ color: klOk ? "var(--ink)" : "var(--crimson-hi)" }}
                  >
                    {outcome.kl.toFixed(4)}
                  </div>
                </div>
                <div className="proof-mini-cell">
                  <div className="proof-mini-k">Paired z</div>
                  <div className="proof-mini-v">{outcome.z}</div>
                </div>
                <div className="proof-mini-cell">
                  <div className="proof-mini-k">Efficiency</div>
                  <div className="proof-mini-v" style={{ color: "var(--copper-hi)" }}>
                    {outcome.efficiency}
                  </div>
                </div>
              </div>

              <div className="proof-footer">
                <span>{outcome.note}</span>
                <a
                  href="/benchmarks"
                  onClick={(e) => go(e, "/benchmarks")}
                  style={{ whiteSpace: "nowrap", fontWeight: 500 }}
                >
                  Audit →
                </a>
              </div>
            </div>
          </div>
        </div>

        <button
          type="button"
          className="hero-pause-btn"
          onClick={() => setBgPaused((p) => !p)}
          aria-pressed={bgPaused}
          title={bgPaused ? "Resume ambient wave" : "Pause ambient wave"}
        >
          {bgPaused ? "Play wave" : "Pause wave"}
        </button>
      </section>

      <div className="container">
        {/* ── Playable Inline Four-Ring Control Plane Sandbox ── */}
        <section className="section">
          <div className="section-header">
            <div>
              <div className="section-eyebrow">Live Control Plane</div>
              <h2 className="section-title">Watch a candidate survive all four privilege rings</h2>
              <p className="section-desc">
                Switch between real recorded GPU outcomes. Step through sandbox rollouts, untrusted
                LoRA updates, measured-TV gating, and Ring-0 Ed25519 commit receipts.
              </p>
            </div>
          </div>

          <ControlPlaneSandbox onNavigate={onNavigate} />
        </section>

        {/* ── Visual Failure Evidence ─────────────────────── */}
        <section className="section">
          <div className="section-header">
            <div>
              <div className="section-eyebrow">Failure Evidence</div>
              <h2 className="section-title">Why ungated RL fails</h2>
              <p className="section-desc">
                Every bar compares an archived vetoed or collapsed run against its gated counterpart
                from <code>docs/fleet/TRAINING_RESULTS.md</code>.
              </p>
            </div>
            <a href="/simulator" className="btn btn-sm" onClick={(e) => go(e, "/simulator")}>
              Test in sandbox →
            </a>
          </div>

          <div className="grid-3">
            {VISUAL_CONTRASTS.map((c) => (
              <div key={c.title} className="surface contrast-card">
                <div>
                  <div className="mono" style={{ fontSize: 11, color: "var(--copper-hi)" }}>
                    {c.task}
                  </div>
                  <h3 className="contrast-title">{c.title}</h3>
                  <p className="contrast-summary" style={{ marginTop: 8 }}>
                    {c.summary}
                  </p>
                </div>

                <div className="contrast-compare">
                  <ContrastArmBlock arm={c.bad} kind="bad" />
                  <ContrastArmBlock arm={c.good} kind="good" />
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* ── Install / Deploy & Honest Verification Summary ── */}
        <section className="section">
          <div className="section-header">
            <div>
              <div className="section-eyebrow">Quickstart &amp; Verification</div>
              <h2 className="section-title">Deploy the control plane</h2>
              <p className="section-desc">
                Install the Python training loop or standalone Rust Ring-0 daemons. Capabilities
                below separate live GPU and CI verification from wire-format-only modules.
              </p>
            </div>
          </div>

          <div className="surface cli-card" style={{ marginBottom: 24 }}>
            <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
              <div className="segmented" role="tablist" aria-label="Install method">
                <button
                  type="button"
                  role="tab"
                  aria-selected={cliTab === "pip"}
                  className={`seg-btn${cliTab === "pip" ? " active" : ""}`}
                  onClick={() => setCliTab("pip")}
                >
                  Python trainer
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={cliTab === "cargo"}
                  className={`seg-btn${cliTab === "cargo" ? " active" : ""}`}
                  onClick={() => setCliTab("cargo")}
                >
                  Rust Ring-0 daemons
                </button>
              </div>
              <span className="mono" style={{ fontSize: 11.5, color: "var(--ink-dim)" }}>
                MIT License · Apache-2.0 open weights
              </span>
            </div>

            <div className="cli-box">
              <span>
                <span className="cli-prompt">$</span>
                <code>{cliTab === "pip" ? PIP_CMD : CARGO_CMD}</code>
              </span>
              <CopyButton text={cliTab === "pip" ? PIP_CMD : CARGO_CMD} label="Copy" />
            </div>
          </div>

          <div className="cap-grid">
            {HARDWARE_MATRIX.map((row) => (
              <div key={row.capability} className="cap-item">
                <div className="cap-item-head">
                  <div className="cap-name">{row.capability}</div>
                  <span className={`badge badge-${row.badge}`}>{row.status}</span>
                </div>
                <div className="cap-desc">{row.evidence}</div>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
};

interface ContrastArmBlockProps {
  arm: VisualContrast["bad"];
  kind: "bad" | "good";
}

const ContrastArmBlock: React.FC<ContrastArmBlockProps> = ({ arm, kind }) => {
  const tvCap = 0.068;
  const klCap = 0.430336;
  const tvMax = 0.16;
  const klMax = 1.75;
  const tvOk = arm.tv <= tvCap;
  const klOk = arm.kl <= klCap;

  return (
    <div className={`contrast-arm ${kind}`}>
      <div className="contrast-arm-head">
        <span>{arm.label}</span>
        <span className={`badge ${kind === "bad" ? "badge-veto" : "badge-pass"}`}>{arm.badge}</span>
      </div>

      <div className="mini-bar-row">
        <span className="lbl">Acc</span>
        <div className="bar-track thin">
          <div
            className={`bar-fill ${arm.candAcc < arm.baseAcc ? "crimson" : kind === "good" ? "emerald" : "muted"}`}
            style={{ width: `${arm.candAcc}%` }}
          />
          <div className="bar-base-tick" style={{ left: `${arm.baseAcc}%` }} />
        </div>
        <span className="val">{arm.candAcc.toFixed(1)}%</span>
      </div>

      <div className="mini-bar-row">
        <span className="lbl">TV</span>
        <div className="bar-track thin">
          <div
            className={`bar-fill ${tvOk ? "emerald" : "crimson"}`}
            style={{ width: `${Math.min(100, (arm.tv / tvMax) * 100)}%` }}
          />
          <div className="bar-cap-tick" style={{ left: `${(tvCap / tvMax) * 100}%` }} />
        </div>
        <span className="val" style={{ color: tvOk ? "var(--emerald-hi)" : "var(--crimson-hi)" }}>
          {arm.tv.toFixed(4)}
        </span>
      </div>

      <div className="mini-bar-row">
        <span className="lbl">KL</span>
        <div className="bar-track thin">
          <div
            className={`bar-fill ${klOk ? "emerald" : "crimson"}`}
            style={{ width: `${Math.min(100, (arm.kl / klMax) * 100)}%` }}
          />
          <div className="bar-cap-tick" style={{ left: `${(klCap / klMax) * 100}%` }} />
        </div>
        <span className="val" style={{ color: klOk ? "var(--ink-secondary)" : "var(--crimson-hi)" }}>
          {arm.kl.toFixed(3)}
        </span>
      </div>
    </div>
  );
};
