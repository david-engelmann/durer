-- formal_lean/DurerVerify/NullSpaceFP32.lean
-- IEEE-754 Binary32 null-space non-interference bounds (ADR-0003: bans BF16 in-place merges).

import FloatLib
import TorchLean.Verify

namespace DurerVerify.NullSpaceFP32

open FloatLib.Floats

/-- Binary32 unit roundoff u_32 = 2^-24. -/
noncomputable def unitRoundoff32 : ℝ := (2 : ℝ) ^ (-24 : Int)

/-- Higham inner-product rounding factor gamma_n = (n * u_32) / (1 - n * u_32). -/
noncomputable def gammaFactor32 (n : Nat) : ℝ :=
  ((n : ℝ) * unitRoundoff32) / (1 - (n : ℝ) * unitRoundoff32)

/-- Null-space non-interference obligation checked via FloatLib + TorchLean IEEE32Exec. -/
def NullSpaceNonInterference {dOut dIn nAnchor : Nat}
    (wBase deltaFp32 : Matrix (Fin dOut) (Fin dIn) Binary32)
    (kAnchor : Matrix (Fin dIn) (Fin nAnchor) Binary32)
    (epsNullMax : Binary32) : Prop :=
  TorchLean.frobeniusDiffIEEE32 (TorchLean.addMat32 wBase deltaFp32) wBase kAnchor ≤ epsNullMax

end DurerVerify.NullSpaceFP32
