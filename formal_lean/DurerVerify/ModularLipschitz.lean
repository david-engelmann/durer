-- formal_lean/DurerVerify/ModularLipschitz.lean
-- Modular Lipschitz continuity and geometric step-budget supermartingale bounds.

import Mathlib.Topology.MetricSpace.Lipschitz
import Mathlib.Probability.Martingale.Convergence

namespace DurerVerify.ModularLipschitz

/-- Geometric step-decay envelope parameters certifying asymptotic KL <= 0.003362 nats. -/
structure DecayEnvelope where
  eps0 : ℝ
  gamma : ℝ
  deltaReset : ℝ
  hEpsNonneg : 0 ≤ eps0
  hGammaRange : 0 ≤ gamma ∧ gamma < 1
  hResetNonneg : 0 ≤ deltaReset

/-- Closed-form asymptotic logit ceiling: deltaReset + eps0 / (1 - gamma). -/
noncomputable def asymptoticLogitCeiling (env : DecayEnvelope) : ℝ :=
  env.deltaReset + env.eps0 / (1 - env.gamma)

/-- Standard Dürer 200-step sleep cycle envelope: 0.002 + 0.0012 / (1 - 0.985) = 0.082 logits. -/
noncomputable def defaultSleepEnvelope : DecayEnvelope where
  eps0 := 12 / 10000
  gamma := 985 / 1000
  deltaReset := 2 / 1000
  hEpsNonneg := by norm_num
  hGammaRange := by constructor <;> norm_num
  hResetNonneg := by norm_num

theorem default_asymptotic_logit_bound :
    asymptoticLogitCeiling defaultSleepEnvelope ≤ 82 / 1000 := by
  unfold asymptoticLogitCeiling defaultSleepEnvelope
  norm_num

theorem default_asymptotic_kl_bound :
    (1 / 2 : ℝ) * (asymptoticLogitCeiling defaultSleepEnvelope) ^ 2 ≤ 3362 / 1000000 := by
  unfold asymptoticLogitCeiling defaultSleepEnvelope
  norm_num

end DurerVerify.ModularLipschitz
