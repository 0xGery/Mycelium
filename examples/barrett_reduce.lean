def clampUint16 (x : Nat) : Nat :=
  min x 65535

theorem clampUint16_le_max (x : Nat) : clampUint16 x ≤ 65535 := by
  sorry
