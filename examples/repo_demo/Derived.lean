import Chain

theorem appendCustom_nil_twice (xs : List α) : appendCustom (appendCustom xs []) [] = xs := by
  rw [appendCustom_nil]
  sorry
