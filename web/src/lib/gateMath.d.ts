export type DriftRegimeId = "rlvr" | "sft" | "hybrid";

export interface DriftRegime {
  id: DriftRegimeId;
  label: string;
  klCap: number;
  perRoundTvCap: number;
  totalTvCap: number;
  spectralCap: number;
  zThreshold: number;
}

export interface GateInput {
  baseAcc: number;
  candAcc: number;
  n: number;
  wins: number;
  losses: number;
  roundTv: number;
  cumTv: number;
  anchorKl: number;
  spectralNorm: number;
  nullResidual?: number;
  roundsCompleted?: number;
  nAnchors?: number;
  minAnchors?: number;
  regime: DriftRegimeId;
}

export interface GateCheck {
  id: string;
  name: string;
  ok: boolean;
  detail: string;
}

export interface GateResult {
  regime: DriftRegime;
  deltaPts: number;
  pairedZ: number;
  pinskerBound: number;
  pinskerLooseness: number | null;
  deltaPerTv: number | null;
  threeRoundTriangleBound: number;
  envelopeArithmeticOk: boolean;
  checks: GateCheck[];
  vetoReasons: string[];
  promote: boolean;
  summary: Required<Omit<GateInput, "regime">>;
}

export interface SimulatorPreset {
  id: string;
  label: string;
  shortDesc: string;
  source: string;
  note: string;
  input: GateInput;
}

export const DRIFT_REGIMES: Record<DriftRegimeId, DriftRegime>;
export const SIMULATOR_PRESETS: SimulatorPreset[];
export function toLeanRat(value: number, scale?: number): string;
export function computeWinLossBounds(
  baseAcc: number,
  n: number
): { maxWins: number; maxLosses: number; n: number; baseAcc: number };
export function evaluateGate(input: GateInput): GateResult;
export function generateLeanSnippet(result: GateResult): string;
export function generateReceiptJson(result: GateResult): string;
