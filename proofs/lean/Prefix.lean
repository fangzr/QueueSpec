import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

/-! # QueueSpec, Proposition 3 (Section V-D and Appendix D)
Candidate `i` is numbered from zero; adding it changes width `i` to `i+1`.
The cost starts at zero and subtracts the utility of each admitted candidate.
All comparisons below concern the given candidate order and feasible widths
from zero to `n`. Utilities beyond that finite prefix are unrestricted. -/

namespace QueueSpec.Prefix

/-- Equation (16), the relative surrogate objective on prefixes. -/
noncomputable def prefixCost (u : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => prefixCost u n - u n

/-- The recursive cost agrees exactly with the manuscript's finite sum. -/
theorem prefixCost_eq_neg_sum (u : ℕ → ℝ) (k : ℕ) :
    prefixCost u k = -(∑ i ∈ Finset.range k, u i) := by
  induction k with
  | zero => simp [prefixCost]
  | succ k ih =>
    rw [prefixCost, ih, Finset.sum_range_succ]
    simp [sub_eq_add_neg, add_comm]

/-- Equation (17): the last positive candidate's width, or zero if none. -/
noncomputable def lastPositiveWidth (u : ℕ → ℝ) : ℕ → ℕ
  | 0 => 0
  | n + 1 => if 0 < u n then n + 1 else lastPositiveWidth u n

/-- The hypothesis of Proposition 3 applies only to feasible candidates. -/
def OrderedScores (u : ℕ → ℝ) (n : ℕ) : Prop :=
  ∀ i j, i ≤ j → j < n → u j ≤ u i

theorem lastPositiveWidth_le (u : ℕ → ℝ) (n : ℕ) :
    lastPositiveWidth u n ≤ n := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    rw [lastPositiveWidth]
    split <;> omega

/-- If the width cap is zero or every feasible score is nonpositive,
the smallest minimizing width is zero. No monotonicity is needed here. -/
theorem width_zero_of_nonpositive (u : ℕ → ℝ) (n : ℕ) :
    (∀ i, i < n → u i ≤ 0) → lastPositiveWidth u n = 0 := by
  induction n with
  | zero => intro _; rfl
  | succ n ih =>
    intro h
    have hn : ¬ 0 < u n := not_lt_of_ge (h n (by omega))
    rw [lastPositiveWidth, if_neg hn]
    exact ih (fun i hi => h i (by omega))

/-- With nonincreasing scores, exactly the candidates before the cutoff
have strictly positive utility. This covers ties at zero as well. -/
theorem positive_iff_before (u : ℕ → ℝ) (n : ℕ) :
    OrderedScores u n → ∀ i, i < n → (0 < u i ↔ i < lastPositiveWidth u n) := by
  induction n with
  | zero => intro _ i hi; omega
  | succ n ih =>
    intro ordered i hi
    rw [lastPositiveWidth]
    split
    next hpositive =>
      exact ⟨fun _ => hi, fun _ => lt_of_lt_of_le hpositive (ordered i n (by omega) (by omega))⟩
    next hnonpositive =>
      by_cases heq : i = n
      · subst i
        have hbound := lastPositiveWidth_le u n
        constructor
        · intro h; exact (hnonpositive h).elim
        · intro h; exfalso; omega
      · exact ih (fun a b hab hb => ordered a b hab (by omega)) i (by omega)

private theorem decreasing_segment (F : ℕ → ℝ) (a stop : ℕ)
    (step : ∀ i, i < stop → F (i + 1) < F i) :
    ∀ b, a < b → b ≤ stop → F b < F a := by
  intro b
  induction b with
  | zero => intro h; omega
  | succ b ih =>
    intro hab hb
    have hlast := step b (by omega)
    by_cases heq : a = b
    · simpa [heq] using hlast
    · exact lt_trans hlast (ih (by omega) (by omega))

private theorem nondecreasing_segment (F : ℕ → ℝ) (a stop : ℕ)
    (step : ∀ i, a ≤ i → i < stop → F i ≤ F (i + 1)) :
    ∀ b, a ≤ b → b ≤ stop → F a ≤ F b := by
  intro b
  induction b with
  | zero =>
    intro ha _
    have heq : a = 0 := by omega
    simp [heq]
  | succ b ih =>
    intro ha hb
    by_cases heq : a = b + 1
    · simp [heq]
    · exact le_trans (ih (by omega) (by omega)) (step b (by omega) (by omega))

/-- The cost decreases strictly up to the cutoff and increases weakly
after it, including across any consecutive zero utilities. -/
theorem prefix_unimodal (u : ℕ → ℝ) (n : ℕ) (ordered : OrderedScores u n) :
    (∀ a b, a < b → b ≤ lastPositiveWidth u n → prefixCost u b < prefixCost u a) ∧
    (∀ a b, lastPositiveWidth u n ≤ a → a ≤ b → b ≤ n → prefixCost u a ≤ prefixCost u b) := by
  have hbound := lastPositiveWidth_le u n
  have hsign := positive_iff_before u n ordered
  constructor
  · intro a
    refine decreasing_segment (prefixCost u) a (lastPositiveWidth u n) ?_
    intro i hi
    have hu := (hsign i (by omega)).2 hi
    exact sub_lt_self (prefixCost u i) hu
  · intro a b ha hab hb
    refine nondecreasing_segment (prefixCost u) a n ?_ b hab hb
    intro i hai hin
    have hu : u i ≤ 0 := le_of_not_gt (fun h => by
      have := (hsign i hin).1 h
      omega)
    change prefixCost u i ≤ prefixCost u i - u i
    simpa only [sub_eq_add_neg, add_zero] using
      (add_le_add_left (neg_nonneg.mpr hu) (prefixCost u i))

/-- Proposition 3, including the *smallest* optimal width among all
minimizing feasible prefixes. The third conjunct resolves all zero-score ties. -/
theorem smallest_optimal_prefix (u : ℕ → ℝ) (n : ℕ) (ordered : OrderedScores u n) :
    lastPositiveWidth u n ≤ n ∧
    (∀ k, k ≤ n → prefixCost u (lastPositiveWidth u n) ≤ prefixCost u k) ∧
    (∀ k, k ≤ n → prefixCost u k = prefixCost u (lastPositiveWidth u n) →
      lastPositiveWidth u n ≤ k) := by
  obtain ⟨before, after⟩ := prefix_unimodal u n ordered
  have hbound := lastPositiveWidth_le u n
  refine ⟨hbound, ?_, ?_⟩
  · intro k hk
    by_cases h : k < lastPositiveWidth u n
    · exact le_of_lt (before k _ h (Nat.le_refl _))
    · exact after _ k (Nat.le_refl _) (by omega) hk
  · intro k _ heq
    by_contra h
    have hlt := before k _ (by omega : k < lastPositiveWidth u n) (Nat.le_refl _)
    exact (ne_of_lt hlt) heq.symm

end QueueSpec.Prefix
