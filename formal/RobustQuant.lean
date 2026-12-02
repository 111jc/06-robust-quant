import Std

namespace RobustQuant

inductive Width | q3 | q4 | q6 deriving Repr, DecidableEq
open Width

def plans : Nat → List (List Width)
  | 0 => [[]]
  | n + 1 => (plans n).map (q3 :: ·) ++ (plans n).map (q4 :: ·) ++ (plans n).map (q6 :: ·)

theorem plans_complete (n : Nat) (xs : List Width) : xs ∈ plans n ↔ xs.length = n := by
  induction n generalizing xs with
  | zero => cases xs <;> simp [plans]
  | succ n ih =>
    cases xs with
    | nil => simp [plans, List.mem_map]
    | cons b bs => cases b <;> simp [plans, List.mem_map, ih]

/-- A tie is resolved by the leftmost candidate. -/
def best {α : Type} (score : α → Nat) : List α → Option α
  | [] => none
  | x :: xs =>
    match best score xs with
    | none => some x
    | some y => if score x ≤ score y then some x else some y

theorem best_none {α : Type} (s : α → Nat) (xs : List α) :
    best s xs = none → xs = [] := by
  cases xs with
  | nil => simp
  | cons x xs =>
    cases h : best s xs with
    | none => simp [best, h]
    | some y => by_cases t : s x ≤ s y <;> simp [best, h, t]

theorem best_spec {α : Type} (s : α → Nat) {xs : List α} {a : α}
    (h : best s xs = some a) : a ∈ xs ∧ ∀ y ∈ xs, s a ≤ s y := by
  induction xs generalizing a with
  | nil => simp [best] at h
  | cons x xs ih =>
    cases he : best s xs with
    | none =>
      have empty := best_none s xs he
      subst xs
      have ha : x = a := by simpa [best] using h
      subst a
      simp
    | some b =>
      obtain ⟨hb, minimal⟩ := ih he
      by_cases t : s x ≤ s b
      · have ha : x = a := by simpa [best, he, t] using h
        subst a
        refine ⟨List.mem_cons_self x xs, ?_⟩
        intro y hy
        rcases List.mem_cons.mp hy with rfl | tail
        · exact Nat.le_refl _
        · exact Nat.le_trans t (minimal y tail)
      · have ha : b = a := by simpa [best, he, t] using h
        subst a
        refine ⟨List.mem_cons_of_mem x hb, ?_⟩
        intro y hy
        rcases List.mem_cons.mp hy with rfl | tail
        · exact Nat.le_of_lt (Nat.lt_of_not_ge t)
        · exact minimal y tail

abbrev Plan := List Width

def solve (n B : Nat) (cost score : Plan → Nat) :=
  best score ((plans n).filter (fun p => decide (cost p ≤ B)))

def worst (loss : Plan → Nat × Nat × Nat) (p : Plan) : Nat :=
  max (loss p).1 (max (loss p).2.1 (loss p).2.2)

theorem solve_spec {n B : Nat} {cost score : Plan → Nat} {a : Plan}
    (h : solve n B cost score = some a) :
    a.length = n ∧ cost a ≤ B ∧ ∀ p, p.length = n → cost p ≤ B → score a ≤ score p := by
  obtain ⟨mem, minimal⟩ := best_spec score h
  simp only [List.mem_filter, decide_eq_true_eq] at mem
  refine ⟨(plans_complete n a).mp mem.1, mem.2, ?_⟩
  intro p hp hb
  apply minimal p
  simp [plans_complete, hp, hb]

theorem robust_proxy_optimal {n B : Nat} {cost : Plan → Nat} {loss : Plan → Nat × Nat × Nat}
    {a : Plan} (h : solve n B cost (worst loss) = some a) :
    a.length = n ∧ cost a ≤ B ∧
      ∀ p, p.length = n → cost p ≤ B → worst loss a ≤ worst loss p :=
  solve_spec h

#print axioms plans_complete
#print axioms best_spec
#print axioms robust_proxy_optimal

end RobustQuant
