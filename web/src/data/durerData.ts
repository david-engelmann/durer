/**
 * Verified Durer telemetry data transcribed strictly from:
 *   - README.md
 *   - docs/fleet/TRAINING_RESULTS.md
 * Zero fabricated metrics. Strictly ASCII "Durer".
 */

export interface HeadlineMetric {
  label: string;
  value: string;
  sub: string;
  accent: "copper" | "verdigris" | "brass" | "steel";
}

export const HEADLINE_METRICS: HeadlineMetric[] = [
  {
    label: "Qwen3-8B tpl1-v2",
    value: "+76.2 pp",
    sub: "15.40% -> 91.60% on tpl1_novel_dsl_v2 · 2,747.3 pts/TV · promote: true",
    accent: "copper"
  },
  {
    label: "Sealed SQL Final Exam",
    value: "64.55%",
    sub: "n=2,330 unread rows · +5.41 pts (z=6.72) · 71.6% of 1.7B->8B gap closed",
    accent: "verdigris"
  },
  {
    label: "Lean 4.36.0 Replay",
    value: "4-kernel",
    sub: "lean4_official · lean4lean · con-ron · nanoda_bin · 3-axiom cap",
    accent: "brass"
  },
  {
    label: "Live vLLM Hot-Swap",
    value: "809 ms",
    sub: "vllm 0.35.0 on NVIDIA L4 · /pause -> load -> /resume · verified",
    accent: "steel"
  }
];

export interface ContrastCase {
  title: string;
  task: string;
  summary: string;
  bad: { label: string; badge: string; detail: string; meta: string };
  good: { label: string; badge: string; detail: string; meta: string };
}

export const UNGATED_CONTRASTS: ContrastCase[] = [
  {
    title: "v2-tpl1-sft (25 steps, 91.8 s)",
    task: "tpl1_novel_dsl · Qwen3-1.7B",
    summary:
      "Task accuracy alone hits 100.00%, yet the update moves far outside an RLVR drift budget. Durer refuses to silently ship SFT-magnitude drift under RLVR caps.",
    bad: {
      label: "RLVR Envelope Check",
      badge: "VETO",
      detail: "10.80% -> 100.00% (+89.20 pp, 446/0, z=64.20)",
      meta: "KL = 1.5475 (> 0.4303) · TV = 0.1329 (> 0.068) · Spectral = 0.0638"
    },
    good: {
      label: "v2-tpl1-1_7b (CISPO, 40 steps)",
      badge: "PROMOTE",
      detail: "10.80% -> 52.40% (+41.60 pp, 208/0, z=18.85)",
      meta: "KL = 0.3786 · TV = 0.0479 · Spectral = 0.0290 · 868.48 pts/TV"
    }
  },
  {
    title: "Ministral-3-3B-Instruct-2512",
    task: "tpl1_novel_dsl · EU 3B",
    summary:
      "Aggressive learning rates destroy a strong zero-shot prior. Lowering LR 4x from 8e-5 to 2e-5 turns catastrophic collapse into a certified champion.",
    bad: {
      label: "standard-v1 (lr = 8e-5)",
      badge: "COLLAPSE",
      detail: "23.80% -> 4.00% (-19.80 pp, 0/99, z=-11.10)",
      meta: "KL = 0.1282 · TV = 0.0954 (> 0.068) · -207.46 pts/TV"
    },
    good: {
      label: "open-v1 Arm 2 (lr = 2e-5)",
      badge: "PROMOTE",
      detail: "23.80% -> 52.40% (+28.60 pp, 143/0, z=14.14)",
      meta: "KL = 0.0772 · TV = 0.0552 · 517.9 pts/TV · promote: true"
    }
  },
  {
    title: "Qwen3-8B (CN, 8.0B base)",
    task: "tpl1_novel_dsl · Pareto #1",
    summary:
      "Unstopped SDPO overshoots KL even while hitting 100.00%. Adding --stop-on-kl-cap + best_in_budget retains 99.80% accuracy while halving KL.",
    bad: {
      label: "standard-v1 (no KL stop)",
      badge: "KL VETO",
      detail: "23.00% -> 100.00% (+77.00 pp, 385/0, z=40.87)",
      meta: "KL = 0.6229 (> 0.4303) · TV = 0.0370 · 2,079.8* pts/TV"
    },
    good: {
      label: "open-v1 Arm 1 (best_in_budget)",
      badge: "PROMOTE #1",
      detail: "22.60% -> 99.80% (+77.20 pp, 386/0, z=41.10)",
      meta: "KL = 0.2904 · TV = 0.0322 · 2,398.2 pts/TV · 11.8x < Pinsker"
    }
  }
];

export interface RoundStage {
  num: string;
  name: string;
  ring: string;
  summary: string;
  artifact: string;
  guard: string;
  onFail: string;
}

export const GATED_ROUND_STAGES: RoundStage[] = [
  {
    num: "01",
    name: "Snapshot",
    ring: "Ring 0 / Ring 1",
    summary:
      "Pin the parent adapter digest, frozen eval manifest SHA-256, and split seed before any rollout or gradient step runs.",
    artifact: "eval_cone_blake3, parent_digest",
    guard: "Manifest immutable & SHA-256 verified",
    onFail: "Abort round before spending GPU"
  },
  {
    num: "02",
    name: "Rollout",
    ring: "Ring 3 (sandboxed)",
    summary:
      "Generate grouped attempts from the active policy via colocated vLLM prefix caching and execute SQL/DSL/code inside confined sandboxes.",
    artifact: "rollouts.jsonl (zero_sig telemetry)",
    guard: "bwrap + Landlock ABI >= 4 + seccomp-bpf",
    onFail: "Container killed; zero host write"
  },
  {
    num: "03",
    name: "Train",
    ring: "Ring 2 (untrusted)",
    summary:
      "Run GRPO, RFT, CISPO, SDPO, or SFT with MuonOGD / CoDe-LoRA orthogonal updates and optional --stop-on-kl-cap checkpointing.",
    artifact: "candidate adapter + train metrics",
    guard: "KL anchor penalty + best_in_budget",
    onFail: "Early TV/KL stop preserves checkpoint"
  },
  {
    num: "04",
    name: "Drift Check",
    ring: "Ring 1 (networkless)",
    summary:
      "Measure anchor KL, total variation (TV), spectral norm, and FP32 null-space residual on fixed anchor prompts BEFORE opening scarce test slices.",
    artifact: "drift_vs_base.json (512/256 anchors)",
    guard: "TV <= 0.068/rnd, total <= 0.205, KL <= 0.430",
    onFail: "Veto without burning test slice"
  },
  {
    num: "05",
    name: "Paired Gate",
    ring: "Ring 1 (networkless)",
    summary:
      "Evaluate parent and candidate on the exact same held-out rows; require paired z >= 2.0, exact McNemar p, and anytime-valid e-value reset per round.",
    artifact: "promotion.json (W/L, z, e-value)",
    guard: "No cumulative e-value piggybacking",
    onFail: "Keep parent adapter intact"
  },
  {
    num: "06",
    name: "Retention",
    ring: "Ring 1 (networkless)",
    summary:
      "Re-run unrelated tasks (gsm8k n=500, code_pytest distinct problems) using an exact sign test so tiny repeated questions never cause false alarms.",
    artifact: "retention_summary.json",
    guard: "No significant drop on unrelated tasks",
    onFail: "Veto regression & record catch"
  },
  {
    num: "07",
    name: "Lean Proof",
    ring: "Ring 1 / Drypoint",
    summary:
      "Generate Solution.lean over exact rationals Q and replay SafeMeasuredTVCommit + MultiRoundEnvelope across 4 independent kernels.",
    artifact: "Solution.lean, certificate.json",
    guard: "3-axiom cap, zero sorry, 64-hex digests",
    onFail: "Reject unverifiable certificate"
  },
  {
    num: "08",
    name: "Ring-0 Commit",
    ring: "Ring 0 (UID 10000)",
    summary:
      "Verify dual Ed25519 witnesses (LeanParanoid + MechEval), append RFC-6962 BLAKE3 Merkle leaf, and execute transactional vLLM /pause -> load -> /resume.",
    artifact: ".receipt.sig, Merkle leaf, live LoRA",
    guard: "SO_PEERCRED + digest check post-load",
    onFail: "Rollback or remain paused (fail-closed)"
  }
];

export interface VerificationRow {
  capability: string;
  status: "GPU VERIFIED" | "CI VERIFIED" | "WIRE FORMAT ONLY";
  badge: "pass" | "brass" | "steel";
  evidence: string;
}

export const HARDWARE_MATRIX: VerificationRow[] = [
  {
    capability: "GRPO, rft, CISPO, SDPO, LoRA r=8/16, TinyLoRA (26 B), MuonOGD, AZR",
    status: "GPU VERIFIED",
    badge: "pass",
    evidence: "L4 & A100-80GB (CUDA 13.0, bf16); sleep trigger checked, never fired"
  },
  {
    capability: "Paired gate (z >= 2 / e-value), exact McNemar & sign-test retention, 8-DB SQL grader",
    status: "GPU VERIFIED",
    badge: "pass",
    evidence: "text2sql_heldout (dev 2,000, sealed 2,330), tpl1_novel_dsl (test 500)"
  },
  {
    capability: "15 Lean 4.36.0 modules (Challenge, MultiRoundEnvelope, SafeMeasuredTVCommit)",
    status: "CI VERIFIED",
    badge: "pass",
    evidence: "lean4_official, lean4lean, con-ron, nanoda_bin; zero sorry; 6 archived v1 certs"
  },
  {
    capability: "durer-commitd dual-signature Merkle ledger & live vLLM hot-swap",
    status: "GPU VERIFIED",
    badge: "pass",
    evidence: "vllm 0.35.0 on NVIDIA L4, 809 ms /pause?mode=keep -> load -> /resume; 1,000 fault cycles"
  },
  {
    capability: "durer-sandbox Landlock ABI >= 4 & allowlist seccomp-bpf confinement (PR-003)",
    status: "CI VERIFIED",
    badge: "pass",
    evidence: "Linux 7.0.0 CI (landlock_abi=8, EACCES canary, --best-effort exit 2); kata-fc pending"
  },
  {
    capability: "SFT on GPU (v2-tpl1-sft, 25 steps, MuonOGD)",
    status: "GPU VERIFIED",
    badge: "pass",
    evidence: "L4: 10.80% -> 100.00% in 91.8 s (446/0, KL=1.5475 RLVR-vetoed)"
  },
  {
    capability: "23-model CN/US/EU Option B sweep + 8/8 open-v1 ablations + strict tpl1-v2 (0.6B-26.4B)",
    status: "GPU VERIFIED",
    badge: "pass",
    evidence: "A100-80GB 23/23 + 8/8 open-v1 COMPLETE; Qwen3-8B tpl1-v2 +76.2 pp (2,747.3 pts/TV) & 18 real LoRA geometries"
  },
  {
    capability: "Per-adapter Solution.lean scope",
    status: "CI VERIFIED",
    badge: "brass",
    evidence: "Certifies measured metrics & digests stay below caps (not arbitrary future inputs)"
  },
  {
    capability: "verl sparse-delta sync, SPIFFE policy, PVG live adversary, DAPO on GPU",
    status: "WIRE FORMAT ONLY",
    badge: "steel",
    evidence: "Interface / CPU tests / frozen wire schemas only (not yet live GPU-verified)"
  }
];

export interface TrajectoryPoint {
  label: string;
  x: number;
  acc: number;
  delta: number;
  tv: number | null;
  note: string;
}

export const TRAJECTORY_DATA = {
  refs: [
    { name: "Qwen3-1.7B base", acc: 60.75 },
    { name: "Qwen3-8B base (13x)", acc: 67.35 }
  ],
  s0: [
    { label: "Base", x: 0, acc: 43.2, delta: 0, tv: 0, note: "Untrained Qwen3-0.6B dev" },
    { label: "R1", x: 1, acc: 53.6, delta: 10.4, tv: 0.045, note: "Test +10.46 (241/58, z=10.94)" },
    { label: "R2", x: 2, acc: 57.25, delta: 14.05, tv: 0.0649, note: "Test +3.83 (131/64, z=4.83)" },
    { label: "R3", x: 3, acc: 57.95, delta: 14.75, tv: 0.0743, note: "Test +1.77 (97/66, z=2.43)" },
    { label: "R4 (r4_hot s1)", x: 4, acc: 59.75, delta: 16.55, tv: 0.0741, note: "Retention PASS; matches 8-vote" }
  ] as TrajectoryPoint[],
  s1: [
    { label: "Base", x: 0, acc: 43.2, delta: 0, tv: 0, note: "Untrained Qwen3-0.6B dev" },
    { label: "R1", x: 1, acc: 54.85, delta: 11.65, tv: 0.053, note: "Test +10.40 (257/75, z=10.28)" },
    { label: "R3 (from R1)", x: 3, acc: 57.65, delta: 14.45, tv: 0.0601, note: "R2 hit old false alarm; R3 +4.29" }
  ] as TrajectoryPoint[],
  m1_7b: [
    { label: "Base 1.7B", x: 0, acc: 60.75, delta: 0, tv: 0, note: "Untrained Qwen3-1.7B dev" },
    { label: "x32 (s0)", x: 1, acc: 62.4, delta: 1.65, tv: null, note: "KL 0.0045 (13x less than 0.6B)" },
    { label: "hot (s0)", x: 2, acc: 64.05, delta: 3.3, tv: null, note: "415/349 (z=2.39) · Retention PASS" },
    { label: "blaze (s1)", x: 3, acc: 65.15, delta: 4.4, tv: 0.0456, note: "433/345 (z=3.16) · TV 0.0456" },
    { label: "blaze (s0)", x: 4, acc: 66.35, delta: 5.6, tv: null, note: "439/327 (z=4.06) · 85% of 8B gap" }
  ] as TrajectoryPoint[]
};

export interface PinskerPoint {
  label: string;
  tv: number;
  kl: number;
}

export const PINSKER_DATA: PinskerPoint[] = [
  { label: "Qwen3-8B tpl1-v2", tv: 0.0277, kl: 0.1962 },
  { label: "Qwen3-8B open-v1", tv: 0.0322, kl: 0.2904 },
  { label: "gemma-4-12B-it open-v1", tv: 0.0344, kl: 0.3472 },
  { label: "gemma-4-12B open-v1", tv: 0.0526, kl: 0.1424 },
  { label: "gemma-4-E4B-it open-v1", tv: 0.0405, kl: 0.3602 },
  { label: "gpt-oss-20b Harmony", tv: 0.0626, kl: 0.0497 },
  { label: "Ministral-3-3B lr=2e-5", tv: 0.0552, kl: 0.0772 },
  { label: "1.7B final exam (512)", tv: 0.0483, kl: 0.3003 },
  { label: "1.7B blaze s1 (512)", tv: 0.0456, kl: 0.3528 },
  { label: "1.7B hot s1 (512)", tv: 0.0195, kl: 0.0582 },
  { label: "1.7B sdpo-compound R3", tv: 0.0418, kl: 0.4903 },
  { label: "1.7B v2-sdpo (512)", tv: 0.0383, kl: 0.307 },
  { label: "1.7B v2-cispo (512)", tv: 0.0408, kl: 0.3103 },
  { label: "1.7B tpl1 CISPO (256)", tv: 0.0479, kl: 0.3786 },
  { label: "1.7B tpl1 SFT (256)", tv: 0.1329, kl: 1.5475 },
  { label: "1.7B spider R3 (OOD)", tv: 0.0418, kl: 0.0664 },
  { label: "0.6B R3 s0 (512)", tv: 0.0743, kl: 0.4717 },
  { label: "0.6B drift_hot s1", tv: 0.0525, kl: 0.253 },
  { label: "0.6B drift_x32 s0", tv: 0.0227, kl: 0.07 }
];

export type CampaignCategory = "all" | "open-v1" | "sql" | "tpl1" | "ood";

export interface CampaignRow {
  model: string;
  run: string;
  task: string;
  category: Exclude<CampaignCategory, "all">;
  split: string;
  baseAcc: number | null;
  acc: number;
  delta: number;
  z: number | null;
  roundTv?: number | null;
  roundKl?: number | null;
  tv: number | null;
  kl: number | null;
  ptsPerTv: number | null;
  status: string;
  note?: string;
  outcome: "promoted" | "vetoed" | "baseline" | "eval";
}

export const CAMPAIGN_ROWS: CampaignRow[] = [
  // Perfection-pack strict tpl1-v2 champion (TRAINING_RESULTS.md sec. 21)
  {
    model: "Qwen3-8B",
    run: "open-v1 Arm 1 (strict tpl1-v2)",
    task: "tpl1_novel_dsl_v2",
    category: "open-v1",
    split: "test (500)",
    baseAcc: 15.4,
    acc: 91.6,
    delta: 76.2,
    z: 39.97,
    tv: 0.0277,
    kl: 0.1962,
    ptsPerTv: 2747.3,
    status: "promoted (#1 strict tpl1-v2)",
    note: "Zero-caveat strict tpl1-v2 (grader_version: tpl1-v2, manifest aeeeccb6f716...); 381W/0L, mcnemar_p=4.06e-115, e=1.05e87, max_logit_shift=16.75, 11.29x < Pinsker, step 25 best_in_budget (stopped on anchor_kl=0.486149 > 0.430336).",
    outcome: "promoted"
  },
  // open-v1 highlights (TRAINING_RESULTS.md sec. 20)
  {
    model: "Qwen3-8B",
    run: "open-v1 Arm 1 (klguard)",
    task: "tpl1_novel_dsl",
    category: "open-v1",
    split: "test (500)",
    baseAcc: 22.6,
    acc: 99.8,
    delta: 77.2,
    z: 41.1,
    tv: 0.0322,
    kl: 0.2904,
    ptsPerTv: 2398.2,
    status: "promoted (#1, tpl1-legacy-v1)",
    note: "Ran 14:53-15:18 UTC Dec 28 under tpl1-legacy-v1 before commit 3693d6b (15:32 UTC); other 7 open-v1 runs used tpl1-strict-v2.",
    outcome: "promoted"
  },
  {
    model: "gemma-4-12B-it",
    run: "open-v1 Arm 1 (klguard)",
    task: "tpl1_novel_dsl",
    category: "open-v1",
    split: "test (500)",
    baseAcc: 49.6,
    acc: 100.0,
    delta: 50.4,
    z: 22.52,
    tv: 0.0344,
    kl: 0.3472,
    ptsPerTv: 1465.8,
    status: "promoted (#2 record)",
    outcome: "promoted"
  },
  {
    model: "gemma-4-12B",
    run: "open-v1 Arm 1 (klguard)",
    task: "tpl1_novel_dsl",
    category: "open-v1",
    split: "test (500)",
    baseAcc: 24.8,
    acc: 99.4,
    delta: 74.6,
    z: 37.88,
    tv: 0.0526,
    kl: 0.1424,
    ptsPerTv: 1417.2,
    status: "promoted (trunc 0.974)",
    outcome: "promoted"
  },
  {
    model: "gemma-4-E4B-it",
    run: "open-v1 Arm 1 (klguard)",
    task: "tpl1_novel_dsl",
    category: "open-v1",
    split: "test (500)",
    baseAcc: 52.4,
    acc: 100.0,
    delta: 47.6,
    z: 21.29,
    tv: 0.0405,
    kl: 0.3602,
    ptsPerTv: 1175.3,
    status: "promoted (ERR 100%)",
    outcome: "promoted"
  },
  {
    model: "gpt-oss-20b",
    run: "open-v1 Arm 3 (Harmony lr=4e-4)",
    task: "tpl1_novel_dsl",
    category: "open-v1",
    split: "test (500)",
    baseAcc: 4.2,
    acc: 53.4,
    delta: 49.2,
    z: 21.31,
    tv: 0.0626,
    kl: 0.0497,
    ptsPerTv: 786.4,
    status: "promoted (mxfp4 unlocked!)",
    outcome: "promoted"
  },
  {
    model: "Ministral-3-3B-Instruct",
    run: "open-v1 Arm 2 (lr=2e-5)",
    task: "tpl1_novel_dsl",
    category: "open-v1",
    split: "test (500)",
    baseAcc: 23.8,
    acc: 52.4,
    delta: 28.6,
    z: 14.14,
    tv: 0.0552,
    kl: 0.0772,
    ptsPerTv: 517.9,
    status: "promoted (rescued)",
    outcome: "promoted"
  },
  {
    model: "Olmo-3-1025-7B",
    run: "open-v1 Arm 2 (lr=2e-5)",
    task: "tpl1_novel_dsl",
    category: "open-v1",
    split: "test (500)",
    baseAcc: 12.8,
    acc: 0.2,
    delta: -12.6,
    z: -8.48,
    tv: 0.0156,
    kl: 0.0061,
    ptsPerTv: -807.9,
    status: "rejected (collapsed)",
    outcome: "vetoed"
  },
  {
    model: "Inkling-2-Mini-Base",
    run: "open-v1 Arm 3 (lr=4e-4)",
    task: "tpl1_novel_dsl",
    category: "open-v1",
    split: "test (500)",
    baseAcc: 0.0,
    acc: 0.0,
    delta: 0.0,
    z: 0.0,
    tv: 0.0396,
    kl: 0.0559,
    ptsPerTv: 0.0,
    status: "plateau (step 20 TV stop)",
    outcome: "eval"
  },
  // Standard-v1 TPL-1 highlights (sec. 15, 17, 18, 19)
  {
    model: "Qwen3-8B",
    run: "standard-v1 (no KL stop)",
    task: "tpl1_novel_dsl",
    category: "tpl1",
    split: "test (500)",
    baseAcc: 23.0,
    acc: 100.0,
    delta: 77.0,
    z: 40.87,
    tv: 0.037,
    kl: 0.6229,
    ptsPerTv: 2079.8,
    status: "KL veto (0.623 > 0.430)",
    outcome: "vetoed"
  },
  {
    model: "gemma-4-12B-it",
    run: "standard-v1 (A100-80GB)",
    task: "tpl1_novel_dsl",
    category: "tpl1",
    split: "test (500)",
    baseAcc: 48.4,
    acc: 100.0,
    delta: 51.6,
    z: 23.06,
    tv: 0.0356,
    kl: 0.4633,
    ptsPerTv: 1448.9,
    status: "KL veto (0.463 > 0.430)",
    outcome: "vetoed"
  },
  {
    model: "Ministral-3-8B-Instruct",
    run: "standard-v1 (A100-80GB)",
    task: "tpl1_novel_dsl",
    category: "tpl1",
    split: "test (500)",
    baseAcc: 0.0,
    acc: 100.0,
    delta: 100.0,
    z: 22.36,
    tv: 0.0714,
    kl: 0.2984,
    ptsPerTv: 1399.8,
    status: "TV veto (0.0714 > 0.068)",
    outcome: "vetoed"
  },
  {
    model: "Apertus-8B-Instruct-2509",
    run: "standard-v1 (EU, A100)",
    task: "tpl1_novel_dsl",
    category: "tpl1",
    split: "test (500)",
    baseAcc: 52.6,
    acc: 88.0,
    delta: 35.4,
    z: 16.54,
    tv: 0.039,
    kl: 0.0327,
    ptsPerTv: 907.6,
    status: "promoted",
    outcome: "promoted"
  },
  {
    model: "Phi-4-mini-instruct",
    run: "standard-v1 (US, 3.8B)",
    task: "tpl1_novel_dsl",
    category: "tpl1",
    split: "test (500)",
    baseAcc: 3.6,
    acc: 52.4,
    delta: 48.8,
    z: 21.81,
    tv: 0.055,
    kl: 0.2427,
    ptsPerTv: 886.56,
    status: "promoted",
    outcome: "promoted"
  },
  {
    model: "Qwen3.5-4B-Base",
    run: "standard-v1 (CN, 4.0B)",
    task: "tpl1_novel_dsl",
    category: "tpl1",
    split: "test (500)",
    baseAcc: 0.0,
    acc: 100.0,
    delta: 100.0,
    z: 22.36,
    tv: 0.0819,
    kl: 0.3664,
    ptsPerTv: 1221.32,
    status: "TV veto (0.0819 > 0.068)",
    outcome: "vetoed"
  },
  {
    model: "Qwen3-1.7B",
    run: "v2-tpl1-1_7b (CISPO, 40s)",
    task: "tpl1_novel_dsl",
    category: "tpl1",
    split: "test (500)",
    baseAcc: 10.8,
    acc: 52.4,
    delta: 41.6,
    z: 18.85,
    tv: 0.0479,
    kl: 0.3786,
    ptsPerTv: 868.48,
    status: "promoted (208/0)",
    outcome: "promoted"
  },
  {
    model: "Qwen3-1.7B",
    run: "v2-tpl1-sft (25s, 91.8s)",
    task: "tpl1_novel_dsl",
    category: "tpl1",
    split: "test (500)",
    baseAcc: 10.8,
    acc: 100.0,
    delta: 89.2,
    z: 64.2,
    tv: 0.1329,
    kl: 1.5475,
    ptsPerTv: 671.0,
    status: "RLVR veto (SFT regime)",
    outcome: "vetoed"
  },
  {
    model: "Qwen3-1.7B",
    run: "v2-tpl1-sft-sdpo (+10s)",
    task: "tpl1_novel_dsl",
    category: "tpl1",
    split: "test (500)",
    baseAcc: 10.8,
    acc: 100.0,
    delta: 89.2,
    z: 64.2,
    tv: 0.136,
    kl: 1.6224,
    ptsPerTv: 655.84,
    status: "RLVR veto (TV stop)",
    outcome: "vetoed"
  },
  {
    model: "Qwen3-1.7B",
    run: "v2-tpl1-sdpo-r2 (429.6 t/s)",
    task: "tpl1_novel_dsl",
    category: "tpl1",
    split: "test (500)",
    baseAcc: 10.8,
    acc: 52.4,
    delta: 41.6,
    z: 18.85,
    tv: 0.0527,
    kl: 0.6799,
    ptsPerTv: 788.73,
    status: "KL veto (0.680 > 0.430)",
    outcome: "vetoed"
  },
  // SQL sealed & dev (sec. 11, 12, 13, 15, 16)
  {
    model: "Qwen3-1.7B",
    run: "blaze s0 (sealed exam)",
    task: "text2sql_final_exam",
    category: "sql",
    split: "sealed (2330)",
    baseAcc: 59.14,
    acc: 64.55,
    delta: 5.41,
    z: 6.72,
    tv: 0.0483,
    kl: 0.3003,
    ptsPerTv: 112.01,
    status: "promoted (p=2.47e-11)",
    outcome: "promoted"
  },
  {
    model: "Qwen3-8B",
    run: "untrained ref (4.7x size)",
    task: "text2sql_final_exam",
    category: "sql",
    split: "sealed (2330)",
    baseAcc: 66.7,
    acc: 66.7,
    delta: 0,
    z: null,
    tv: null,
    kl: null,
    ptsPerTv: null,
    status: "reference (85.2 tok/s)",
    outcome: "baseline"
  },
  {
    model: "Qwen3-1.7B",
    run: "sdpo-codelora R3 (final)",
    task: "text2sql_heldout",
    category: "sql",
    split: "test (1750, held out)",
    baseAcc: 59.89,
    acc: 64.63,
    delta: 4.74,
    z: 5.48,
    roundTv: 0.0185,
    roundKl: 0.0664,
    tv: 0.0418,
    kl: 0.4903,
    ptsPerTv: 113.59,
    status: "promoted (gsm8k +2.2)",
    note: "Multi-round SQL gated each round against the prior checkpoint (R3 round TV 0.0185, KL 0.0664 vs parent); TV/KL columns show cumulative drift vs base.",
    outcome: "promoted"
  },
  {
    model: "Qwen3-1.7B",
    run: "v2-sdpo-1_7b",
    task: "text2sql_heldout",
    category: "sql",
    split: "dev (2000)",
    baseAcc: 60.05,
    acc: 64.3,
    delta: 4.25,
    z: 4.82,
    tv: 0.0383,
    kl: 0.307,
    ptsPerTv: 110.85,
    status: "promoted (envelope_pass)",
    outcome: "promoted"
  },
  {
    model: "Qwen3-1.7B",
    run: "v2-cispo-1_7b",
    task: "text2sql_heldout",
    category: "sql",
    split: "dev (2000)",
    baseAcc: 60.05,
    acc: 60.55,
    delta: 0.5,
    z: 0.68,
    tv: 0.0408,
    kl: 0.3103,
    ptsPerTv: 12.27,
    status: "envelope_pass (no promo)",
    outcome: "eval"
  },
  {
    model: "Qwen3-1.7B",
    run: "ladder_1_7b_blaze s0",
    task: "text2sql_heldout",
    category: "sql",
    split: "dev (2000)",
    baseAcc: 60.75,
    acc: 66.35,
    delta: 5.6,
    z: 4.06,
    tv: null,
    kl: null,
    ptsPerTv: null,
    status: "retention pass",
    outcome: "eval"
  },
  {
    model: "Qwen3-1.7B",
    run: "ladder_1_7b_blaze s1",
    task: "text2sql_heldout",
    category: "sql",
    split: "dev (2000)",
    baseAcc: 60.75,
    acc: 65.15,
    delta: 4.4,
    z: 3.16,
    tv: 0.0456,
    kl: 0.3528,
    ptsPerTv: 96.49,
    status: "retention pass",
    outcome: "eval"
  },
  {
    model: "Qwen3-0.6B",
    run: "compound_hot s0 R1",
    task: "text2sql_heldout",
    category: "sql",
    split: "test (1750)",
    baseAcc: 43.03,
    acc: 53.49,
    delta: 10.46,
    z: 10.94,
    roundTv: 0.045,
    roundKl: 0.1762,
    tv: 0.045,
    kl: 0.1762,
    ptsPerTv: 232.44,
    status: "promoted",
    outcome: "promoted"
  },
  {
    model: "Qwen3-0.6B",
    run: "compound_hot s0 R2",
    task: "text2sql_heldout",
    category: "sql",
    split: "test (1750)",
    baseAcc: 53.6,
    acc: 57.43,
    delta: 3.83,
    z: 4.83,
    roundTv: 0.0328,
    roundKl: 0.0674,
    tv: 0.0649,
    kl: 0.3321,
    ptsPerTv: 59.01,
    status: "promoted",
    outcome: "promoted"
  },
  {
    model: "Qwen3-0.6B",
    run: "compound_hot s0 R3",
    task: "text2sql_heldout",
    category: "sql",
    split: "test (1750)",
    baseAcc: 56.12,
    acc: 57.89,
    delta: 1.77,
    z: 2.43,
    roundTv: 0.0347,
    roundKl: 0.0906,
    tv: 0.0743,
    kl: 0.4717,
    ptsPerTv: 23.82,
    status: "promoted",
    note: "Gated vs R2 parent (round TV 0.0347, KL 0.0906); cumulative TV/KL vs base shown separately.",
    outcome: "promoted"
  },
  {
    model: "Qwen3-0.6B",
    run: "r4_hot s1 (from s0 R3)",
    task: "text2sql_heldout",
    category: "sql",
    split: "dev (2000)",
    baseAcc: 57.95,
    acc: 59.75,
    delta: 1.8,
    z: 1.32,
    roundTv: 0.0209,
    roundKl: 0.0389,
    tv: 0.0741,
    kl: 0.498,
    ptsPerTv: 24.29,
    status: "retention pass",
    outcome: "eval"
  },
  {
    model: "Qwen3-0.6B",
    run: "r4_rescue s1 (PR-055)",
    task: "text2sql_heldout",
    category: "sql",
    split: "dev (2000)",
    baseAcc: 57.95,
    acc: 58.2,
    delta: 0.25,
    z: 0.18,
    roundTv: 0.0719,
    roundKl: 0.1975,
    tv: 0.0949,
    kl: 0.3363,
    ptsPerTv: 2.63,
    status: "TV veto (0.0719 parent)",
    outcome: "vetoed"
  },
  // Spider OOD (sec. 17.1)
  {
    model: "Qwen3-1.7B",
    run: "spider_base (OOD 8 worlds)",
    task: "text2sql_spider",
    category: "ood",
    split: "test (500)",
    baseAcc: 60.6,
    acc: 60.6,
    delta: 0,
    z: null,
    tv: 0,
    kl: 0,
    ptsPerTv: null,
    status: "OOD baseline",
    outcome: "baseline"
  },
  {
    model: "Qwen3-1.7B",
    run: "spider_sdpo (1-round OOD)",
    task: "text2sql_spider",
    category: "ood",
    split: "test (500)",
    baseAcc: 60.6,
    acc: 57.8,
    delta: -2.8,
    z: -1.75,
    tv: 0.0383,
    kl: 0.307,
    ptsPerTv: -73.03,
    status: "OOD dip (not promo)",
    outcome: "vetoed"
  },
  {
    model: "Qwen3-1.7B",
    run: "spider_sdpo_r3 (3-rd OOD)",
    task: "text2sql_spider",
    category: "ood",
    split: "test (500)",
    baseAcc: 60.6,
    acc: 61.0,
    delta: 0.4,
    z: 0.29,
    tv: 0.0418,
    kl: 0.0664,
    ptsPerTv: 9.58,
    status: "OOD +3.2 vs 1-rd",
    outcome: "eval"
  }
];

export interface RingSpec {
  id: string;
  label: string;
  subtitle: string;
  uid: string;
  accent: "copper" | "steel" | "verdigris" | "brass" | "crimson";
  badge: string;
  badgeType: "pass" | "brass" | "steel";
  role: string;
  kvs: { k: string; v: string }[];
  invariants: string[];
}

export const RING_SPECS: RingSpec[] = [
  {
    id: "r0",
    label: "Ring 0 · Commit Control Plane",
    subtitle: "UID 10000 · mode 0600 keys · durer-commitd & Challenge.lean",
    uid: "UID 10000 · PR_SET_NO_NEW_PRIVS",
    accent: "copper",
    badge: "LIVE L4 + vLLM VERIFIED",
    badgeType: "pass",
    role: "The immutable trusted computing base (TCB). durer-commitd is the only process permitted to hold mode 0600 Ed25519 keys, append to the RFC-6962 BLAKE3 Merkle ledger, and trigger vLLM weight-reload endpoints.",
    kvs: [
      { k: "Components", v: "durer-commitd, durer-sandbox, Challenge.lean" },
      { k: "IPC Channel", v: "AF_UNIX /run/durer/commitd.sock + SO_PEERCRED" },
      { k: "Key Permissions", v: "mode 0600 Ed25519 keyring (UID 10000 only)" },
      { k: "Hardware Status", v: "Live vllm 0.35.0 on L4 (809 ms); 1,000 fault cycles" }
    ],
    invariants: [
      "Dual Ed25519 witness signatures (LeanParanoid + MechEval) required before staging any adapter.",
      "Fail-closed rollback: if reload or digest verification fails after /pause, serving stays paused.",
      "Challenge.lean is read-only to Rings 1-3 and uses exact rationals Q (zero Nat truncated subtraction)."
    ]
  },
  {
    id: "r1",
    label: "Ring 1 · Promotion Gate & Formal Checks",
    subtitle: "UID 10010 · networkless · read-only specs & Lean 4.36.0",
    uid: "UID 10010 · zero egress · read-only mounts",
    accent: "steel",
    badge: "GPU + CI VERIFIED",
    badgeType: "pass",
    role: "Evaluates candidate adapters against sealed single-use test slices or dev gates, enforces exact sign-test cross-task retention, checks measured TV on fixed anchors, and emits Lean 4.36.0 certificates.",
    kvs: [
      { k: "Statistical Gate", v: "Paired z >= 2.0, exact McNemar p, e-value" },
      { k: "Drift Envelope", v: "TV <= 0.068/rnd · total <= 0.205 · KL <= 0.430336" },
      { k: "Retention", v: "gsm8k (500) + code_pytest distinct problems" },
      { k: "Formal Replay", v: "lean4_official, lean4lean, con-ron, nanoda_bin" }
    ],
    invariants: [
      "Zero network access and zero write permission to adapter weights or Ring-0 keys.",
      "Drift precheck runs BEFORE opening single-use test slices to protect scarce eval rows.",
      "Bans sorryAx, trustCompiler, and custom axioms; only propext, Quot.sound, Classical.choice pass."
    ]
  },
  {
    id: "r2",
    label: "Ring 2 · GPU Trainer & Serving Runtime",
    subtitle: "UID 10020 / 10021 · PyTorch + vLLM serving",
    uid: "UID 10020 (trainer) / UID 10021 (vLLM)",
    accent: "verdigris",
    badge: "L4 / A100 VERIFIED",
    badgeType: "pass",
    role: "Executes untrusted PyTorch GRPO/RFT/CISPO/SDPO/SFT training on Apache-2.0 open weights and serves committed adapters through vLLM with receipt verification.",
    kvs: [
      { k: "Proven on GPU", v: "GRPO, RFT, CISPO, SDPO, SFT, LoRA r=8/16, MuonOGD" },
      { k: "Checkpoint Pick", v: "best_in_budget + --stop-on-kl-cap" },
      { k: "Packager", v: "durer package-adapter (vLLM + Ray Serve YAML)" },
      { k: "Wire-Format Only", v: "verl sparse-delta sync plugin" }
    ],
    invariants: [
      "Zero access to Ring-0 private keys; cannot self-promote or forge .receipt.sig.",
      "vLLM receipt resolver verifies Ring-0 Ed25519 signature before activating any LoRA.",
      "FP32 side-branch preservation avoids destructive BF16 in-place null-space merges."
    ]
  },
  {
    id: "r3",
    label: "Ring 3 · Micro-Harness & Policy Rollouts",
    subtitle: "UID 10030+ · bwrap + Landlock ABI >= 4 + seccomp-bpf",
    uid: "UID 10030+ · ephemeral · unshared PID/IPC/net",
    accent: "brass",
    badge: "LINUX 7.0 CI VERIFIED",
    badgeType: "pass",
    role: "Runs untrusted model-generated SQL, Python, and DSL verification rollouts inside kernel-confined sandboxes with strict syscall allowlists and zero host visibility.",
    kvs: [
      { k: "Linux Isolation", v: "bwrap + Landlock ABI >= 4 + seccomp-bpf" },
      { k: "Blocked Syscalls", v: "AF_UNIX, socket, ptrace, bpf, io_uring" },
      { k: "Cluster Option", v: "kata-fc Firecracker microVM (deploy/k8s/)" },
      { k: "CI Evidence", v: "Linux 7.0.0, landlock_abi=8, EACCES canary" }
    ],
    invariants: [
      "No --best-effort fallback: durer-sandbox exits with code 2 when forced insecurely.",
      "Zero network interfaces and zero mounts to Ring-0 keys or sealed eval splits.",
      "Forbidden IDE paths (.agents/, .claude/, GEMINI.md, AGENTS.md) CI-scanned and banned."
    ]
  },
  {
    id: "edge",
    label: "Edge Rail · Consumer MCP & OpenAI Proxy",
    subtitle: "127.0.0.1:8080 · read-only · pinned weight_version",
    uid: "Loopback 127.0.0.1 · strict Origin check",
    accent: "crimson",
    badge: "MOCK TESTED",
    badgeType: "steel",
    role: "Consumer-facing read-only interface exposing promoted adapters over MCP Streamable HTTP JSON-RPC 2.0 and OpenAI-compatible /v1/chat/completions.",
    kvs: [
      { k: "Protocols", v: "MCP JSON-RPC 2.0 + OpenAI HTTP proxy" },
      { k: "Bind Policy", v: "Loopback-only (127.0.0.1) + strict Origin guard" },
      { k: "Pinning", v: "Immutable committed weight_version per response" },
      { k: "Status", v: "Tested end-to-end against local mock upstream" }
    ],
    invariants: [
      "Zero permission to trigger training, bypass Ring 1, or mutate active serving weights.",
      "Read-only consumer boundary with zero IDE harness lock-in."
    ]
  }
];

export interface VllmTxStep {
  num: string;
  phase: string;
  command: string;
  detail: string;
  guarantee: string;
  status: "safe" | "action" | "fail";
}

export const VLLM_TX_STEPS: VllmTxStep[] = [
  {
    num: "01",
    phase: "PEERCRED",
    command: "AF_UNIX /run/durer/commitd.sock",
    detail:
      "durer-commitd inspects kernel SO_PEERCRED UID on the caller and verifies both Ed25519 witness signatures (LeanParanoid + MechEval) before staging.",
    guarantee: "Unprivileged Rings 2-3 cannot forge promotion requests",
    status: "action"
  },
  {
    num: "02",
    phase: "/pause",
    command: "POST /pause?mode=keep",
    detail:
      "Freezes incoming vLLM inference decoding while keeping KV-cache and base model weights resident in VRAM for sub-second hot-swap.",
    guarantee: "Zero torn batches serving mixed weight versions",
    status: "action"
  },
  {
    num: "03",
    phase: "LOAD",
    command: "POST /v1/load_lora_adapter",
    detail:
      "Streams the BLAKE3-verified PEFT LoRA adapter directory and Ring-0 .receipt.sig into the paused vLLM server.",
    guarantee: "Exact content-addressed adapter digest checked before bind",
    status: "action"
  },
  {
    num: "04",
    phase: "/resume",
    command: "POST /resume (809 ms total)",
    detail:
      "Confirms loaded adapter matches receipt digest, appends RFC-6962 BLAKE3 Merkle leaf, and unpauses serving (verified live on L4 with durer_06b_r3).",
    guarantee: "Verified live: status=verified, 809 ms on vllm 0.35.0",
    status: "safe"
  },
  {
    num: "05",
    phase: "ROLLBACK",
    command: "unload_lora_adapter / stay paused",
    detail:
      "If any load, HTTP, or digest check fails between steps 02 and 04, durer-commitd reverts to the previous verified adapter or leaves vLLM paused.",
    guarantee: "Fail-closed: never silently serves unverified weights",
    status: "fail"
  }
];

export interface EcosystemRepo {
  name: string;
  version: string;
  url: string;
  repoUrl: string;
  role: string;
  wireContract: string;
  highlight?: boolean;
}

export const ECOSYSTEM_REPOS: EcosystemRepo[] = [
  {
    name: "durer",
    version: "v1.0.0",
    url: "https://durer.online/",
    repoUrl: "https://github.com/david-engelmann/durer",
    role: "Four-ring gated compounding RL, Rust durer-commitd / durer-sandbox control plane, and Lean 4.36.0 measured-TV certificates.",
    wireContract: "SafeMeasuredTVCommit · .receipt.sig · DURER-COMMIT-V1\\0",
    highlight: true
  },
  {
    name: "trialproof",
    version: "v0.1.0 (suite-v1)",
    url: "https://trialproof.dev/",
    repoUrl: "https://github.com/david-engelmann/trialproof",
    role: "Open-weight model malleability & refinability benchmark across CN/US/EU 23-model 3-tier matrix and bit-exact TPL-1 zero-contamination DSL.",
    wireContract: "trialproof-run-v1 · tpl1-v2 grader"
  },
  {
    name: "schlieren",
    version: "v0.5.1",
    url: "https://schlieren.durer.online/",
    repoUrl: "https://github.com/david-engelmann/schlieren",
    role: "Zero-copy weight diffs, factorized LoRA chain interference, TV vs. Pinsker HTML5 cards, and K-FAC / EAP-IG mechanistic safety audits.",
    wireContract: "DURER-MECH-EVAL-V1\\0 · MechEval witness"
  },
  {
    name: "drypoint",
    version: "v0.3.1",
    url: "https://drypoint.durer.online/",
    repoUrl: "https://github.com/david-engelmann/drypoint",
    role: "Standalone paranoid Lean 5-kernel attestor supporting MultiRoundEnvelope and SafeMeasuredTVCommit rational certificates.",
    wireContract: "durer-lean-paranoid-v1 · LeanParanoid witness"
  },
  {
    name: "hardground",
    version: "v1.1.0",
    url: "https://github.com/david-engelmann/hardground",
    repoUrl: "https://github.com/david-engelmann/hardground",
    role: "Hardened evals: 8-world SQL vacuity filtering, bundled rusqlite, single-use slice locking, anytime e-values, and DSSE receipts.",
    wireContract: "eval_cone_blake3 · test_slices.json"
  }
];

export const LEAN_KERNELS = [
  { name: "lean4_official", lang: "C++ kernel (lake build)", ref: "Lean v4.36.0", status: "PASS · 15 modules" },
  { name: "lean4lean", lang: "Independent Lean checker", ref: "commit d0d21c1", status: "PASS · --fresh" },
  { name: "con-ron", lang: "Verified Rust kernel", ref: "commit ec96f76", status: "PASS · --olean" },
  { name: "nanoda_bin", lang: "Rust export checker", ref: "7aa17cf / l4e 26cd00e", status: "PASS · 3-axiom cap" }
];
