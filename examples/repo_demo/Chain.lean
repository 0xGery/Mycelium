def appendCustom : List α → List α → List α
  | [], ys => ys
  | x :: xs, ys => x :: appendCustom xs ys

theorem appendCustom_nil (xs : List α) : appendCustom xs [] = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    sorry

theorem appendCustom_assoc (xs ys zs : List α) : appendCustom (appendCustom xs ys) zs = appendCustom xs (appendCustom ys zs) := by
  sorry
