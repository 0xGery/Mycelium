inductive BinTree (α : Type) where
  | leaf : BinTree α
  | node : BinTree α → α → BinTree α → BinTree α

def mirrorTree {α : Type} : BinTree α → BinTree α
  | .leaf => .leaf
  | .node l v r => .node (mirrorTree r) v (mirrorTree l)

def nodeCount {α : Type} : BinTree α → Nat
  | .leaf => 0
  | .node l _ r => 1 + nodeCount l + nodeCount r

theorem nodeCount_mirror {α : Type} (t : BinTree α) : nodeCount (mirrorTree t) = nodeCount t := by
  induction t with
  | leaf => rfl
  | node l v r ihl ihr =>
    simp [nodeCount, mirrorTree]
    rw [ihl, ihr]
    all_goals omega
