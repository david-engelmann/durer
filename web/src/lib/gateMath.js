/**
 * Pure Durer promotion gate & SafeMeasuredTVCommit rational calculation engine.
 * Shared directly between the Vite React UI and Node automated tests.
 */

export const DRIFT_REGIMES = {
  rlvr: {
    id: "rlvr",
    label: "RLVR (strict)",
    klCap: 0.430336,
    perRoundTvCap: 0.068,
    totalTvCap: 0.205,
    spectralCap: 1.0,
    zThreshold: 2.0
  },
  sft: {
    id: "sft",
    label: "SFT (warm-start)",
    klCap: 2.0,
    perRoundTvCap: 0.20,
    totalTvCap: 0.35,
    spectralCap: 1.0,
    zThreshold: 2.0
  },
  hybrid: {
    id: "hybrid",
    label: "Hybrid (SFT+RL)",
    klCap: 2.0,
    perRoundTvCap: 0.20,
    totalTvCap: 0.40,
    spectralCap: 1.0,
    zThreshold: 2.0
  }
};

export const SIMULATOR_PRESETS = [
  {
    id: "qwen3-8b-open-v1",
    label: "Qwen3-8B open-v1",
    shortDesc: "Arm 1 --stop-on-kl-cap + best_in_budget (#1 all-time, 2,398.2 pts/TV)",
    source: "TRAINING_RESULTS.md sec. 20 (tpl1_novel_dsl, test n=500, 256 anchors)",
    note: "Spectral norm was not printed in the sec. 20 ledger; 0.0300 is shown as an illustrative in-budget placeholder.",
    input: {
      baseAcc: 22.6,
      candAcc: 99.8,
      n: 500,
      wins: 386,
      losses: 0,
      roundTv: 0.0322,
      cumTv: 0.0322,
      anchorKl: 0.2904,
      spectralNorm: 0.03,
      nullResidual: 0.0,
      roundsCompleted: 1,
      nAnchors: 256,
      minAnchors: 256,
      regime: "rlvr"
    }
  },
  {
    id: "qwen3-1.7b-final-exam",
    label: "Qwen3-1.7B Final Exam",
    shortDesc: "Sealed 2,330-row SQL final exam (71.6% of 1.7B->8B gap closed)",
    source: "TRAINING_RESULTS.md sec. 13.1 (text2sql_final_exam, n=2330, 512 anchors)",
    note: "Passes v2 eta_spectral_max=1.0; archived v1 certificate.json flagged 0.4180 against strict default 0.05.",
    input: {
      baseAcc: 59.14,
      candAcc: 64.55,
      n: 2330,
      wins: 242,
      losses: 116,
      roundTv: 0.0483,
      cumTv: 0.0483,
      anchorKl: 0.3003,
      spectralNorm: 0.418,
      nullResidual: 0.0,
      roundsCompleted: 1,
      nAnchors: 512,
      minAnchors: 512,
      regime: "rlvr"
    }
  },
  {
    id: "r4-rescue-pr055-veto",
    label: "r4_rescue PR-055 Veto",
    shortDesc: "PR-055 reference-answer rescue breached 0.068 round TV cap (s1)",
    source: "TRAINING_RESULTS.md sec. 12 (exp-r4_rescue s1, dev n=2000, 512 anchors)",
    note: "Spectral norm was not printed in sec. 12; round TV (0.0719 > 0.068) and z (0.18 < 2.0) both veto promotion.",
    input: {
      baseAcc: 57.95,
      candAcc: 58.2,
      n: 2000,
      wins: 390,
      losses: 385,
      roundTv: 0.0719,
      cumTv: 0.0949,
      anchorKl: 0.3363,
      spectralNorm: 0.04,
      nullResidual: 0.0,
      roundsCompleted: 3,
      nAnchors: 512,
      minAnchors: 512,
      regime: "rlvr"
    }
  },
  {
    id: "sft-25-step-veto",
    label: "SFT 25-step Veto",
    shortDesc: "100% accuracy in 91.8s — vetoed under strict RLVR drift caps",
    source: "TRAINING_RESULTS.md sec. 17.2 (v2-tpl1-sft, test n=500, 256 anchors)",
    note: "Switch Drift Regime from rlvr to sft to inspect how regime-scoped caps authorize the exact same run.",
    input: {
      baseAcc: 10.8,
      candAcc: 100.0,
      n: 500,
      wins: 446,
      losses: 0,
      roundTv: 0.1329,
      cumTv: 0.1329,
      anchorKl: 1.5475,
      spectralNorm: 0.0638,
      nullResidual: 0.0,
      roundsCompleted: 1,
      nAnchors: 256,
      minAnchors: 256,
      regime: "rlvr"
    }
  },
  {
    id: "ministral-3-3b-rescue",
    label: "Ministral-3-3B Rescue",
    shortDesc: "lr=2e-5 flipped collapse (-19.80 pp) into certified +28.60 pp gain",
    source: "TRAINING_RESULTS.md sec. 20 (Arm 2 lr=2e-5, test n=500, 256 anchors)",
    note: "Spectral norm was not printed in the sec. 20 ledger; 0.0300 is shown as an illustrative in-budget placeholder.",
    input: {
      baseAcc: 23.8,
      candAcc: 52.4,
      n: 500,
      wins: 143,
      losses: 0,
      roundTv: 0.0552,
      cumTv: 0.0552,
      anchorKl: 0.0772,
      spectralNorm: 0.03,
      nullResidual: 0.0,
      roundsCompleted: 1,
      nAnchors: 256,
      minAnchors: 256,
      regime: "rlvr"
    }
  }
];

function roundTo(val, digits) {
  const f = Math.pow(10, digits);
  return Math.round(val * f) / f;
}

export function toLeanRat(value, scale = 10000) {
  const n = Math.round(value * scale);
  return `${n} / ${scale}`;
}

export function computeWinLossBounds(baseAcc, n) {
  const safeN = Math.max(1, Math.round(Number(n || 500)));
  const safeBase = Math.max(0, Math.min(100, Number(baseAcc)));
  const maxWins = Math.max(0, Math.round(((100 - safeBase) / 100) * safeN));
  const maxLosses = Math.max(0, Math.round((safeBase / 100) * safeN));
  return { maxWins, maxLosses, n: safeN, baseAcc: safeBase };
}

export function evaluateGate(input) {
  const regime = DRIFT_REGIMES[input.regime] || DRIFT_REGIMES.rlvr;
  const { maxWins, maxLosses, n, baseAcc } = computeWinLossBounds(input.baseAcc, input.n);
  const wins = Math.max(0, Math.min(maxWins, Math.round(Number(input.wins))));
  const losses = Math.max(0, Math.min(maxLosses, Math.round(Number(input.losses))));
  // Couple candidate accuracy strictly to baseAcc + (wins - losses) / n (#26).
  const candAcc = Math.max(
    0,
    Math.min(100, roundTo(baseAcc + ((wins - losses) / n) * 100, 2))
  );
  const roundTv = Math.max(0, Number(input.roundTv));
  const cumTv = Math.max(0, Number(input.cumTv));
  const anchorKl = Math.max(0, Number(input.anchorKl));
  const spectralNorm = Math.max(0, Number(input.spectralNorm));
  const nullResidual = Math.max(0, Number(input.nullResidual ?? 0));
  const roundsCompleted = Math.max(1, Math.min(10, Math.round(Number(input.roundsCompleted ?? 1))));
  const nAnchors = Math.max(0, Math.round(Number(input.nAnchors ?? 512)));
  const minAnchors = Math.max(0, Math.round(Number(input.minAnchors ?? 512)));

  const deltaPts = roundTo(candAcc - baseAcc, 2);
  const disc = wins + losses;
  let pairedZ = 0;
  if (disc > 0) {
    const diff = wins - losses;
    const variance = n > disc ? disc - (diff * diff) / n : disc;
    pairedZ = variance > 1e-12 ? diff / Math.sqrt(variance) : Math.sign(diff) * 99;
  }

  const pinskerBound = Math.sqrt(anchorKl / 2);
  const pinskerLooseness = roundTv > 0 ? pinskerBound / roundTv : null;
  const deltaPerTv = roundTv > 0 ? deltaPts / roundTv : null;

  // 3-round worst-case triangle inequality envelope check (MultiRoundEnvelope.lean)
  const threeRoundTriangleBound = roundsCompleted * roundTv;
  const envelopeArithmeticOk = roundsCompleted * regime.perRoundTvCap <= regime.totalTvCap + 1e-9;

  const checks = [
    {
      id: "paired_z",
      name: "Paired significance (z >= 2.00)",
      ok: pairedZ >= regime.zThreshold - 1e-9,
      detail: `z = ${pairedZ.toFixed(2)} (${wins}W / ${losses}L, n=${n})`
    },
    {
      id: "round_tv",
      name: "roundTv <= perRoundTvCap",
      ok: roundTv <= regime.perRoundTvCap + 1e-9,
      detail: `${roundTv.toFixed(4)} <= ${regime.perRoundTvCap.toFixed(3)}`
    },
    {
      id: "total_tv",
      name: "totalTv <= totalDriftTvCap",
      ok: cumTv <= regime.totalTvCap + 1e-9,
      detail: `${cumTv.toFixed(4)} <= ${regime.totalTvCap.toFixed(3)} (triangle sum ${threeRoundTriangleBound.toFixed(4)})`
    },
    {
      id: "anchor_kl",
      name: "anchorKl <= klStepBudgetNats",
      ok: anchorKl <= regime.klCap + 1e-9,
      detail: `${anchorKl.toFixed(4)} <= ${regime.klCap.toFixed(6)} nats`
    },
    {
      id: "spectral",
      name: "spectralBound <= etaSpectralMax",
      ok: spectralNorm <= regime.spectralCap + 1e-9,
      detail: `${spectralNorm.toFixed(4)} <= ${regime.spectralCap.toFixed(2)}`
    },
    {
      id: "anchors",
      name: "minAnchors <= nAnchors",
      ok: nAnchors >= minAnchors,
      detail: `${nAnchors} anchors >= ${minAnchors} required`
    }
  ];

  const vetoReasons = checks.filter((c) => !c.ok).map((c) => `${c.name}: ${c.detail}`);
  const promote = vetoReasons.length === 0;

  return {
    regime,
    deltaPts,
    pairedZ,
    pinskerBound,
    pinskerLooseness,
    deltaPerTv,
    threeRoundTriangleBound,
    envelopeArithmeticOk,
    checks,
    vetoReasons,
    promote,
    summary: {
      baseAcc,
      candAcc,
      n,
      wins,
      losses,
      roundTv,
      cumTv,
      anchorKl,
      spectralNorm,
      nullResidual,
      roundsCompleted,
      nAnchors,
      minAnchors
    }
  };
}

export function generateLeanSnippet(result) {
  const s = result.summary;
  const r = result.regime;
  const statusComment = result.promote
    ? "-- VERDICT: PROMOTE (all SafeMeasuredTVCommit obligations satisfied)"
    : `-- VERDICT: VETO (${result.vetoReasons.length} failing obligation(s))`;

  return [
    `-- Generated by durer.online Simulator (Lean v4.36.0 + Mathlib)`,
    statusComment,
    `import DurerVerify.Challenge`,
    `import DurerVerify.MultiRoundEnvelope`,
    ``,
    `open DurerVerify.Gate`,
    ``,
    `def CurrentEnvelope : MeasuredTVEnvelope where`,
    `  etaSpectralMax  := ${toLeanRat(r.spectralCap, 100)}       -- ${r.spectralCap.toFixed(2)}`,
    `  epsNullFp32Max  := 1 / 100000     -- 0.00001`,
    `  perRoundTvCap   := ${toLeanRat(r.perRoundTvCap, 1000)}     -- ${r.perRoundTvCap.toFixed(3)} (${r.id})`,
    `  totalDriftTvCap := ${toLeanRat(r.totalTvCap, 1000)}     -- ${r.totalTvCap.toFixed(3)} (${r.id})`,
    `  minAnchors      := ${s.minAnchors}`,
    `  maxRounds       := ${Math.max(3, s.roundsCompleted)}`,
    ``,
    `def SimulatorCandidate : MeasuredTVCandidate where`,
    `  spectralBound       := ${toLeanRat(s.spectralNorm, 10000)}`,
    `  nullResidual        := ${toLeanRat(s.nullResidual, 100000)}`,
    `  roundTv             := ${toLeanRat(s.roundTv, 10000)}`,
    `  totalTv             := ${toLeanRat(s.cumTv, 10000)}`,
    `  roundsCompleted     := ${s.roundsCompleted}`,
    `  nAnchors            := ${s.nAnchors}`,
    `  adapterDigestBlake3 := "0000000000000000000000000000000000000000000000000000000000000000"`,
    `  evalConeBlake3      := "1111111111111111111111111111111111111111111111111111111111111111"`,
    ``,
    result.promote
      ? [
          `theorem candidate_commit_safe :`,
          `    SafeMeasuredTVCommit CurrentEnvelope SimulatorCandidate := by`,
          `  unfold SafeMeasuredTVCommit CurrentEnvelope SimulatorCandidate`,
          `  refine ⟨⟨by norm_num, by norm_num⟩, ⟨by norm_num, by norm_num⟩,`,
          `          ⟨by norm_num, by norm_num⟩, ⟨by norm_num, by norm_num⟩,`,
          `          by norm_num, by norm_num, by decide, by decide⟩`
        ].join("\n")
      : [
          `-- Cannot prove SafeMeasuredTVCommit CurrentEnvelope SimulatorCandidate.`,
          `-- Failing checks:`,
          ...result.vetoReasons.map((reason) => `--   * ${reason}`),
          `-- Ring-0 refuses to sign .receipt.sig for this candidate.`
        ].join("\n")
  ].join("\n");
}

export function generateReceiptJson(result) {
  const s = result.summary;
  const r = result.regime;
  const receipt = {
    schema: "durer-adapter-receipt-v1",
    domain_separator: "DURER-COMMIT-V1\\0",
    regime: r.id,
    promote: result.promote,
    paired_stats: {
      n: s.n,
      base_acc: roundTo(s.baseAcc / 100, 4),
      cand_acc: roundTo(s.candAcc / 100, 4),
      delta_pts: result.deltaPts,
      wins: s.wins,
      losses: s.losses,
      paired_z: roundTo(result.pairedZ, 3)
    },
    drift: {
      round_tv: roundTo(s.roundTv, 4),
      per_round_tv_cap: r.perRoundTvCap,
      total_tv: roundTo(s.cumTv, 4),
      total_drift_tv_cap: r.totalTvCap,
      anchor_kl_nats: roundTo(s.anchorKl, 4),
      kl_budget_nats: r.klCap,
      pinsker_bound: roundTo(result.pinskerBound, 4),
      pinsker_looseness_x:
        result.pinskerLooseness !== null ? roundTo(result.pinskerLooseness, 3) : null,
      delta_pts_per_tv: result.deltaPerTv !== null ? roundTo(result.deltaPerTv, 2) : null,
      spectral_bound: roundTo(s.spectralNorm, 4),
      eta_spectral_max: r.spectralCap,
      null_space_residual: s.nullResidual,
      n_anchors: s.nAnchors
    },
    envelope_pass: result.promote,
    veto_reasons: result.vetoReasons,
    witnesses: ["LeanParanoid", "MechEval"],
    replay_kernels: ["lean4_official", "lean4lean", "con-ron", "nanoda_bin"],
    note: "Illustrative client-side receipt preview; live signing occurs exclusively inside Ring-0 durer-commitd."
  };
  return JSON.stringify(receipt, null, 2);
}
