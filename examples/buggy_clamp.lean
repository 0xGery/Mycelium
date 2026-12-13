def buggyClamp (x : Nat) : Nat :=
  min x 10

theorem buggyClamp_lt_10 (x : Nat) : buggyClamp x < 10 := by
  sorry
