import DurerVerify.Challenge
import Mathlib.Tactic.NormNum

/-!
Auto-generated per-candidate numerical certificate checked against `DurerVerify.Gate`.
All obligations are stated over signed rationals `ℚ` with exact `norm_num` closure.
-/

namespace DurerVerify.Solution

open DurerVerify.Gate

def candidateEnvelope : CommitEnvelope where
  etaSpectralMax := (1 : ℚ) / (20 : ℚ)
  epsNullFp32Max := (1 : ℚ) / (100000 : ℚ)
  epsLogitInfMax := (9277241 : ℚ) / (10000000 : ℚ)
  klStepBudgetNats := (6724 : ℚ) / (15625 : ℚ)

def candidateMetrics : CandidateMetrics where
  spectralBound := (41796509 : ℚ) / (100000000 : ℚ)
  nullResidual := (0 : ℚ) / (1 : ℚ)
  anchorKl := (30032403 : ℚ) / (100000000 : ℚ)
  maxLogitShift := (115 : ℚ) / (4 : ℚ)

def badCanaryMetrics : CandidateMetrics where
  spectralBound := candidateEnvelope.etaSpectralMax + 1
  nullResidual := candidateEnvelope.epsNullFp32Max + 1
  anchorKl := candidateEnvelope.klStepBudgetNats + 1
  maxLogitShift := candidateEnvelope.epsLogitInfMax + 1

theorem candidate_commit_safe :
    SafeWeightCommit candidateEnvelope candidateMetrics := by
  unfold SafeWeightCommit candidateEnvelope candidateMetrics
  norm_num

theorem candidate_rejects_bad_canary :
    ¬ SafeWeightCommit candidateEnvelope badCanaryMetrics := by
  intro h
  have hbad : badCanaryMetrics.nullResidual ≤ candidateEnvelope.epsNullFp32Max := h.2.1.2
  dsimp [badCanaryMetrics, candidateEnvelope] at hbad
  norm_num at hbad

end DurerVerify.Solution
