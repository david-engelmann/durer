import React, { useEffect, useState } from "react";
import type { RoutePath } from "../lib/router";

interface ControlPlaneSandboxProps {
  onNavigate: (to: RoutePath) => void;
}

interface SandboxScenario {
  id: string;
  label: string;
  model: string;
  task: string;
  verdict: "pass" | "veto";
  verdictTitle: string;
  verdictDetail: string;
  failStage: number | null;
  provenanceNote?: string;
  stages: {
    ring: string;
    name: string;
    desc: string;
    metric: string;
  }[];
  diff: {
    promptLabel: string;
    baseLabel: string;
    baseStatus: string;
    baseCode: string;
    candLabel: string;
    candStatus: string;
    candCode: string;
  };
}

const SCENARIOS: SandboxScenario[] = [
  {
    id: "qwen8b",
    label: "Qwen3-8B open-v1",
    model: "Qwen3-8B",
    task: "tpl1_novel_dsl · test n=500",
    verdict: "pass",
    verdictTitle: "Committed · +77.2 pp verified & ready for 809 ms vLLM hot-swap",
    verdictDetail: "TV 0.0322 ≤ 0.068 · KL 0.2904 ≤ 0.430 · z = 41.10 · 2,398.2 pts/TV",
    failStage: null,
    provenanceNote:
      "Ran 14:53-15:18 UTC Dec 28 under tpl1-legacy-v1 before commit 3693d6b (15:32 UTC); other 7 open-v1 runs used tpl1-strict-v2.",
    stages: [
      {
        ring: "Ring 3 · Sandbox",
        name: "Rollout Execution",
        desc: "Confined bwrap + Landlock ABI >= 4 executes TPL-1 programs with zero egress.",
        metric: "n=500 · 386W / 0L"
      },
      {
        ring: "Ring 2 · Untrusted",
        name: "KL-Guard LoRA",
        desc: "Arm 1 --stop-on-kl-cap + best_in_budget keeps the tightest winning checkpoint.",
        metric: "KL 0.2904 · 22.6% -> 99.8%"
      },
      {
        ring: "Ring 1 · Gate",
        name: "Drift & Lean Gate",
        desc: "Checks measured TV against 0.068 cap, paired z >= 2.0, and replays Lean 4.36.0.",
        metric: "TV 0.0322 · z = 41.10"
      },
      {
        ring: "Ring 0 · Commit",
        name: "Ed25519 Receipt",
        desc: "Dual witnesses sign .receipt.sig, append BLAKE3 Merkle leaf, hot-swap vLLM.",
        metric: "envelope_pass: true"
      }
    ],
    diff: {
      promptLabel: "TPL-1 novel DSL · illustrative task structure",
      baseLabel: "Base Qwen3-8B (22.6%)",
      baseStatus: "FAIL",
      baseCode: `// Ignores operator precedence & tag binding
let r = fold(xs, 0, add)
emit(r)           // missing TPL-1 guard frame`,
      candLabel: "open-v1 Arm 1 (99.8%)",
      candStatus: "PASS",
      candCode: `// Preserves exact TPL-1 semantics (386/0 paired)
frame tpl1 {
  let r = fold(xs, 0, checked_add)
  assert(in_bounds(r))
  emit_tagged(r)
}`
    }
  },
  {
    id: "sft-veto",
    label: "v2-tpl1-sft Veto",
    model: "Qwen3-1.7B",
    task: "tpl1_novel_dsl · RLVR regime",
    verdict: "veto",
    verdictTitle: "Fail-closed veto — base weights untouched",
    verdictDetail: "100.0% task accuracy rejected: TV 0.1329 > 0.068 cap & KL 1.5475 > 0.430 cap",
    failStage: 2,
    stages: [
      {
        ring: "Ring 3 · Sandbox",
        name: "Rollout Execution",
        desc: "Confined sandbox scores all 500 held-out TPL-1 prompts with zero host writes.",
        metric: "n=500 · 446W / 0L"
      },
      {
        ring: "Ring 2 · Untrusted",
        name: "SFT 25 Steps",
        desc: "91.8 s supervised update jumps to 100% accuracy while moving far off-policy.",
        metric: "KL 1.5475 · 10.8% -> 100.0%"
      },
      {
        ring: "Ring 1 · Gate",
        name: "Drift & Lean Gate",
        desc: "Anchor drift check breaches BOTH per-round TV (0.1329) and KL (1.5475) caps.",
        metric: "VETO · TV 0.1329 > 0.068"
      },
      {
        ring: "Ring 0 · Commit",
        name: "Signing Refused",
        desc: "Commit daemon never receives a valid proof. Serving stays on parent weights.",
        metric: "BLOCKED · parent intact"
      }
    ],
    diff: {
      promptLabel: "Anchor drift check · 256 fixed prompts",
      baseLabel: "Task Accuracy Check",
      baseStatus: "100.0%",
      baseCode: `base_acc: 10.80%
cand_acc: 100.00% (+89.20 pp, z = 64.20)
// Naive eval would ship this blindly`,
      candLabel: "Ring-1 Drift Envelope",
      candStatus: "VETO",
      candCode: `round_tv:  0.1329  [CAP 0.068]   FAIL (1.95x over)
anchor_kl: 1.5475  [CAP 0.430]   FAIL (3.60x over)
spectral:  0.0638  [CAP 1.000]   PASS
verdict:   REFUSED (use SFT regime to authorize)`
    }
  },
  {
    id: "ministral",
    label: "Ministral-3B Rescue",
    model: "Ministral-3-3B-Instruct",
    task: "tpl1_novel_dsl · lr 8e-5 -> 2e-5",
    verdict: "pass",
    verdictTitle: "Rescued & promoted · 4× lower LR turns -19.8 pp collapse into +28.6 pp win",
    verdictDetail: "TV 0.0552 ≤ 0.068 · KL 0.0772 ≤ 0.430 · z = 14.14 · 517.9 pts/TV",
    failStage: null,
    stages: [
      {
        ring: "Ring 3 · Sandbox",
        name: "Rollout Execution",
        desc: "Paired evaluation compares candidate directly against unmodified 23.8% prior.",
        metric: "n=500 · 143W / 0L"
      },
      {
        ring: "Ring 2 · Untrusted",
        name: "Arm 2 (lr=2e-5)",
        desc: "Dropping learning rate 4× from 8e-5 prevents destruction of instruction prior.",
        metric: "KL 0.0772 · 23.8% -> 52.4%"
      },
      {
        ring: "Ring 1 · Gate",
        name: "Drift & Lean Gate",
        desc: "Measure TV well inside 0.068 cap; previous lr=8e-5 run failed at TV 0.0954.",
        metric: "TV 0.0552 · z = 14.14"
      },
      {
        ring: "Ring 0 · Commit",
        name: "Ed25519 Receipt",
        desc: "Signed SafeMeasuredTVCommit certificate appended to Merkle commit ledger.",
        metric: "promote: true"
      }
    ],
    diff: {
      promptLabel: "Learning-rate sensitivity · same base model",
      baseLabel: "standard-v1 (lr = 8e-5)",
      baseStatus: "COLLAPSE",
      baseCode: `base_acc: 23.80% -> cand_acc: 4.00% (-19.80 pp)
paired:   0W / 99L (z = -11.10)
tv_drift: 0.0954 [CAP 0.068] -> VETO`,
      candLabel: "open-v1 Arm 2 (lr = 2e-5)",
      candStatus: "PROMOTE",
      candCode: `base_acc: 23.80% -> cand_acc: 52.40% (+28.60 pp)
paired:   143W / 0L (z = +14.14)
tv_drift: 0.0552 [CAP 0.068] -> PASS`
    }
  },
  {
    id: "sql-exam",
    label: "Qwen3-1.7B SQL Exam",
    model: "Qwen3-1.7B",
    task: "text2sql_final_exam · sealed n=2,330",
    verdict: "pass",
    verdictTitle: "Promoted on sealed exam · 71.6% of the 1.7B → 8B gap closed",
    verdictDetail: "59.14% → 64.55% (+5.41 pp, z=6.72, p=2.47e-11) · TV 0.0483 ≤ 0.068",
    failStage: null,
    stages: [
      {
        ring: "Ring 3 · Sandbox",
        name: "8-DB SQL Grader",
        desc: "Executes generated queries across 8 isolated SQLite worlds with vacuity filtering.",
        metric: "n=2,330 · 242W / 116L"
      },
      {
        ring: "Ring 2 · Untrusted",
        name: "blaze s0 Adapter",
        desc: "Multi-round compounding RLVR reaches within 2.15 pp of untrained 8B reference.",
        metric: "KL 0.3003 · 59.14% -> 64.55%"
      },
      {
        ring: "Ring 1 · Gate",
        name: "Drift & Retention",
        desc: "Drift check passes on 512 anchors (8.0× tighter than Pinsker √(KL/2) = 0.3875).",
        metric: "TV 0.0483 · z = 6.72"
      },
      {
        ring: "Ring 0 · Commit",
        name: "Ed25519 Receipt",
        desc: "Commits verified adapter digest and seals single-use final-exam slice forever.",
        metric: "p = 2.47e-11 · PROMOTE"
      }
    ],
    diff: {
      promptLabel: "text2sql_final_exam · sealed 2,330 unread rows",
      baseLabel: "Base Qwen3-1.7B (59.14%)",
      baseStatus: "REF",
      baseCode: `SELECT name FROM accounts
WHERE balance > 0
-- Missing GROUP BY & HAVING filter on joined ledger`,
      candLabel: "blaze s0 (64.55% · 8B ref 66.70%)",
      candStatus: "PASS",
      candCode: `SELECT a.name
FROM accounts a
JOIN ledger l ON l.account_id = a.id
GROUP BY a.id, a.name
HAVING SUM(l.amount) > 0`
    }
  }
];

export const ControlPlaneSandbox: React.FC<ControlPlaneSandboxProps> = ({ onNavigate }) => {
  const [scenarioId, setScenarioId] = useState<string>(SCENARIOS[0].id);
  const [activeStep, setActiveStep] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(true);

  const scenario = SCENARIOS.find((s) => s.id === scenarioId) ?? SCENARIOS[0];

  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => {
      setActiveStep((prev) => (prev + 1) % 4);
    }, 2400);
    return () => window.clearInterval(timer);
  }, [playing, scenarioId]);

  const selectScenario = (id: string) => {
    setScenarioId(id);
    setActiveStep(0);
    setPlaying(true);
  };

  const stepForward = () => {
    setPlaying(false);
    setActiveStep((prev) => (prev + 1) % 4);
  };

  const reset = () => {
    setPlaying(false);
    setActiveStep(0);
  };

  const isFailedAt = (idx: number) => scenario.failStage !== null && idx >= scenario.failStage;
  const reachedVerdict = activeStep === 3 || (scenario.failStage !== null && activeStep >= scenario.failStage);

  return (
    <div className="sandbox-window">
      <div className="sandbox-chrome">
        <div className="sandbox-chrome-left">
          <span className="window-dots" aria-hidden="true">
            <span />
            <span />
            <span />
          </span>
          <span className="sandbox-title">durer-commitd · four-ring live replay</span>
        </div>

        <div className="sandbox-controls">
          <span className={`badge ${scenario.verdict === "pass" ? "badge-pass" : "badge-veto"}`}>
            <span className="badge-dot" />
            {scenario.verdict === "pass" ? "PROMOTE" : "VETO"}
          </span>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setPlaying((p) => !p)}
            aria-label={playing ? "Pause simulation" : "Play simulation"}
          >
            {playing ? "Pause" : "Play"}
          </button>
          <button type="button" className="btn btn-sm" onClick={stepForward}>
            Step
          </button>
          <button type="button" className="btn btn-sm" onClick={reset}>
            Reset
          </button>
        </div>
      </div>

      <div className="sandbox-body">
        <div className="scenario-bar" role="tablist" aria-label="Replay scenarios">
          {SCENARIOS.map((s) => (
            <button
              key={s.id}
              type="button"
              role="tab"
              aria-selected={s.id === scenarioId}
              className={`chip-btn${s.id === scenarioId ? " active" : ""}`}
              onClick={() => selectScenario(s.id)}
            >
              {s.label}
            </button>
          ))}
        </div>

        <div className="pipeline-grid">
          {scenario.stages.map((st, idx) => {
            const isActive = idx === activeStep;
            const isDone = idx < activeStep && !isFailedAt(idx);
            const isVetoCard = isFailedAt(idx) && activeStep >= (scenario.failStage ?? 99);
            const pct = isActive ? 100 : isDone ? 100 : 0;

            return (
              <button
                key={st.ring}
                type="button"
                className={`pipe-card${isActive ? " active" : ""}${isDone ? " done" : ""}${isVetoCard ? " vetoed" : ""}`}
                onClick={() => {
                  setPlaying(false);
                  setActiveStep(idx);
                }}
              >
                <div>
                  <div className="pipe-head">
                    <span className="pipe-ring">{st.ring}</span>
                    <span
                      className={`badge ${
                        isVetoCard
                          ? "badge-veto"
                          : isDone || (isActive && scenario.verdict === "pass")
                            ? "badge-pass"
                            : isActive
                              ? "badge-copper"
                              : ""
                      }`}
                    >
                      {isVetoCard ? "VETO" : isDone ? "OK" : isActive ? "LIVE" : `0${idx + 1}`}
                    </span>
                  </div>
                  <div className="pipe-name" style={{ marginTop: 8 }}>
                    {st.name}
                  </div>
                  <p className="pipe-desc" style={{ marginTop: 6 }}>
                    {st.desc}
                  </p>
                </div>

                <div>
                  <div className="pipe-metric">{st.metric}</div>
                  <div className="pipe-progress" style={{ marginTop: 8 }}>
                    <div
                      className={`pipe-progress-fill${isVetoCard ? " veto" : ""}`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              </button>
            );
          })}
        </div>

        <div className={`sandbox-verdict ${reachedVerdict ? scenario.verdict : ""}`}>
          <div>
            <strong>
              {reachedVerdict
                ? scenario.verdictTitle
                : `Stage ${activeStep + 1}/4 · ${scenario.model} (${scenario.task})`}
            </strong>
            <div className="mono" style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 3 }}>
              {scenario.verdictDetail}
              {scenario.provenanceNote ? ` · ${scenario.provenanceNote}` : ""}
            </div>
          </div>
          <a
            href="/sandbox"
            className="btn btn-sm btn-primary"
            onClick={(e) => {
              e.preventDefault();
              onNavigate("/sandbox");
            }}
          >
            Open full interactive sandbox →
          </a>
        </div>

        <div className="task-diff-grid">
          <div className="diff-pane">
            <div className="diff-pane-head">
              <span>{scenario.diff.baseLabel}</span>
              <span className={`badge ${scenario.diff.baseStatus === "FAIL" || scenario.diff.baseStatus === "COLLAPSE" ? "badge-veto" : "badge-steel"}`}>
                {scenario.diff.baseStatus}
              </span>
            </div>
            <pre>{scenario.diff.baseCode}</pre>
          </div>
          <div className="diff-pane">
            <div className="diff-pane-head">
              <span>{scenario.diff.candLabel}</span>
              <span className={`badge ${scenario.diff.candStatus === "VETO" ? "badge-veto" : "badge-pass"}`}>
                {scenario.diff.candStatus}
              </span>
            </div>
            <pre>{scenario.diff.candCode}</pre>
          </div>
        </div>
      </div>
    </div>
  );
};
