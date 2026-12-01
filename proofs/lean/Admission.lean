import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
The local scores in QueueSpec, Eqs. (12), (14), (15), and (22).
All times and costs are real. Credit and loss are nonnegative,
and ties wait.
-/

namespace QueueSpec.Admission

/-- Expected credit on a hit minus the resource cost on a miss. -/
noncomputable def score (p credit loss : ℝ) : ℝ :=
  p * credit - (1 - p) * loss

/-- Break-even probability. No available credit means that no probability
in the unit interval can justify a strict admission. -/
noncomputable def threshold (credit loss : ℝ) : ℝ :=
  if credit = 0 then 1 else loss / (credit + loss)

theorem score_affine (p credit loss : ℝ) :
    score p credit loss = p * (credit + loss) - loss := by
  unfold score
  ring

/-- For nonzero denominator, this is the ratio printed in (14) and (15),
including the zero-credit, positive-loss case. -/
theorem threshold_ratio {c l : ℝ} (hs : 0 < c + l) :
    threshold c l = l / (c + l) := by
  by_cases h : c = 0
  · subst c
    have hl : l ≠ 0 := ne_of_gt (by simpa using hs)
    simp [threshold, hl]
  · simp [threshold, h]

theorem threshold_both_zero : threshold 0 0 = 1 := by simp [threshold]

/-- The strict comparison used for both launch and pre-issue. -/
theorem score_pos_iff {p c l : ℝ} (hp : 0 ≤ p ∧ p ≤ 1) (hc : 0 ≤ c)
    (hl : 0 ≤ l) : 0 < score p c l ↔ threshold c l < p := by
  by_cases h : c = 0
  · subst c
    have hcost := mul_nonneg (sub_nonneg.mpr hp.2) hl
    simp only [score, mul_zero, zero_sub, threshold, if_pos rfl]
    constructor
    · intro hpos
      exact False.elim ((not_lt_of_ge (neg_nonpos.mpr hcost)) hpos)
    · intro hcut
      exact False.elim ((not_lt_of_ge hp.2) hcut)
  · have hs : 0 < c + l := add_pos_of_pos_of_nonneg (lt_of_le_of_ne hc (Ne.symm h)) hl
    rw [score_affine, sub_pos, threshold_ratio hs, div_lt_iff₀ hs]

/-- Equality at the threshold yields zero score, also in degenerate cases. -/
theorem score_at_threshold {c l : ℝ} (hc : 0 ≤ c) (hl : 0 ≤ l) :
    score (threshold c l) c l = 0 := by
  by_cases h : c = 0
  · subst c
    simp [score, threshold]
  · have hs : 0 < c + l := add_pos_of_pos_of_nonneg (lt_of_le_of_ne hc (Ne.symm h)) hl
    rw [score_affine, threshold_ratio hs, div_mul_cancel₀ _ (ne_of_gt hs), sub_self]

theorem threshold_le_one {c l : ℝ} (hc : 0 ≤ c) (hl : 0 ≤ l) :
    threshold c l ≤ 1 := by
  by_cases h : c = 0
  · simp [threshold, h]
  · have hs : 0 < c + l := add_pos_of_pos_of_nonneg (lt_of_le_of_ne hc (Ne.symm h)) hl
    rw [threshold_ratio hs, div_le_iff₀ hs, one_mul]
    linarith

/-- Holding loss fixed, more available credit cannot raise the threshold. -/
theorem antitone_credit {c₁ c₂ l : ℝ} (hc₁ : 0 ≤ c₁) (hle : c₁ ≤ c₂)
    (hl : 0 ≤ l) : threshold c₂ l ≤ threshold c₁ l := by
  by_cases hz : c₁ = 0
  · subst c₁
    calc
      threshold c₂ l ≤ 1 := threshold_le_one hle hl
      _ = threshold 0 l := by simp [threshold]
  · have hpos := lt_of_le_of_ne hc₁ (Ne.symm hz)
    have hs₁ := add_pos_of_pos_of_nonneg hpos hl
    have hs₂ := add_pos_of_pos_of_nonneg (lt_of_lt_of_le hpos hle) hl
    rw [threshold_ratio hs₂, threshold_ratio hs₁, div_le_div_iff₀ hs₂ hs₁]
    exact mul_le_mul_of_nonneg_left (add_le_add_right hle l) hl

/-- Holding credit fixed, more resource cost cannot lower the threshold. -/
theorem monotone_loss {c l₁ l₂ : ℝ} (hc : 0 ≤ c) (hl₁ : 0 ≤ l₁)
    (hle : l₁ ≤ l₂) : threshold c l₁ ≤ threshold c l₂ := by
  by_cases hz : c = 0
  · simp [threshold, hz]
  · have hpos := lt_of_le_of_ne hc (Ne.symm hz)
    have hs₁ := add_pos_of_pos_of_nonneg hpos hl₁
    have hs₂ := add_pos_of_pos_of_nonneg hpos (le_trans hl₁ hle)
    rw [threshold_ratio hs₁, threshold_ratio hs₂, div_le_div_iff₀ hs₁ hs₂]
    calc
      l₁ * (c + l₂) = l₁ * c + l₁ * l₂ := by ring
      _ ≤ l₂ * c + l₁ * l₂ := add_le_add_right (mul_le_mul_of_nonneg_right hle hc) _
      _ = l₂ * (c + l₁) := by ring

/-- Deterministic hit credit in Proposition 2. The argument `room` is the
window minus the start delay. With pre-issue enabled, service overlap and
potential head start sum to the positive part of this difference. -/
noncomputable def windowCredit (twoHop : Bool) (service room : ℝ) : ℝ :=
  if twoHop then max room 0 else min service (max room 0)

/-- With pre-issue enabled, the simplified hit credit equals one-hop
service overlap plus the potential head start after service completes. -/
theorem twohop_credit_decomposition {s : ℝ} (hs : 0 ≤ s) (room : ℝ) :
    windowCredit true s room = min s (max room 0) + max (room - s) 0 := by
  change max room 0 = _
  by_cases h : s ≤ room
  · rw [max_eq_left (le_trans hs h), min_eq_left h, max_eq_left (sub_nonneg.mpr h)]
    ring
  · have h' := le_of_not_ge h
    rw [max_eq_right (sub_nonpos.mpr h'), min_eq_right (max_le h' hs), add_zero]

/-- The active miss cost in Appendix C is α + β/(1−ρ), with
α = κ_w s and β = κ_q Λ_r s²/2. Waiting through the entire window
consumes zero service and incurs zero miss cost. -/
noncomputable def launchThreshold (twoHop : Bool) (service window delay α β ρ : ℝ) : ℝ :=
  threshold (windowCredit twoHop service (window - delay))
    (if delay < window then α + β / (1 - ρ) else 0)

private theorem credit_nonneg (twoHop : Bool) {s : ℝ} (hs : 0 ≤ s) (room : ℝ) :
    0 ≤ windowCredit twoHop s room := by
  cases twoHop
  · exact le_min hs (le_max_right _ _)
  · exact le_max_right _ _

private theorem credit_increases (twoHop : Bool) (s : ℝ) {r₁ r₂ : ℝ} (h : r₁ ≤ r₂) :
    windowCredit twoHop s r₁ ≤ windowCredit twoHop s r₂ := by
  cases twoHop
  · exact min_le_min le_rfl (max_le_max h le_rfl)
  · exact max_le_max h le_rfl

private theorem credit_after_close (twoHop : Bool) {s room : ℝ} (hs : 0 ≤ s)
    (h : room ≤ 0) : windowCredit twoHop s room = 0 := by
  cases twoHop <;> simp [windowCredit, max_eq_right h, min_eq_right hs]

theorem launch_after_close (twoHop : Bool) {s w d : ℝ} (hs : 0 ≤ s) (h : w ≤ d)
    (α β ρ : ℝ) : launchThreshold twoHop s w d α β ρ = 1 := by
  simp [launchThreshold, credit_after_close twoHop hs (sub_nonpos.mpr h), threshold]

private theorem launch_as_ratio (twoHop : Bool) {s : ℝ} (hs : 0 ≤ s) (w d α β ρ : ℝ) :
    launchThreshold twoHop s w d α β ρ =
      threshold (windowCredit twoHop s (w - d)) (α + β / (1 - ρ)) := by
  by_cases h : d < w
  · simp [launchThreshold, h]
  · have hclose := credit_after_close twoHop hs (sub_nonpos.mpr (le_of_not_gt h))
    simp [launchThreshold, hclose, threshold]

/-- Proposition 2, including the transition from a closed to an open window. -/
theorem launch_antitone_window (twoHop : Bool) {s α β ρ w₁ w₂ : ℝ}
    (hs : 0 ≤ s) (hα : 0 ≤ α) (hβ : 0 ≤ β) (hρ : ρ < 1) (hw : w₁ ≤ w₂)
    (d : ℝ) : launchThreshold twoHop s w₂ d α β ρ ≤ launchThreshold twoHop s w₁ d α β ρ := by
  rw [launch_as_ratio twoHop hs, launch_as_ratio twoHop hs]
  exact antitone_credit (credit_nonneg twoHop hs _) (credit_increases twoHop s (sub_le_sub_right hw d))
    (add_nonneg hα (div_nonneg hβ (sub_nonneg.mpr hρ.le)))

theorem launch_monotone_delay (twoHop : Bool) {s α β ρ d₁ d₂ : ℝ}
    (hs : 0 ≤ s) (hα : 0 ≤ α) (hβ : 0 ≤ β) (hρ : ρ < 1) (hd : d₁ ≤ d₂)
    (w : ℝ) : launchThreshold twoHop s w d₁ α β ρ ≤ launchThreshold twoHop s w d₂ α β ρ := by
  rw [launch_as_ratio twoHop hs, launch_as_ratio twoHop hs]
  exact antitone_credit (credit_nonneg twoHop hs _) (credit_increases twoHop s (sub_le_sub_left hd w))
    (add_nonneg hα (div_nonneg hβ (sub_nonneg.mpr hρ.le)))

theorem launch_monotone_load (twoHop : Bool) {s α β ρ₁ ρ₂ : ℝ}
    (hs : 0 ≤ s) (hα : 0 ≤ α) (hβ : 0 ≤ β) (hρ : ρ₁ ≤ ρ₂) (h₂ : ρ₂ < 1)
    (w d : ℝ) :
    launchThreshold twoHop s w d α β ρ₁ ≤ launchThreshold twoHop s w d α β ρ₂ := by
  rw [launch_as_ratio twoHop hs, launch_as_ratio twoHop hs]
  have h₁ : ρ₁ < 1 := lt_of_le_of_lt hρ h₂
  apply monotone_loss (credit_nonneg twoHop hs _) (add_nonneg hα (div_nonneg hβ (sub_nonneg.mpr h₁.le)))
  apply add_le_add_left
  rw [div_le_div_iff₀ (sub_pos.mpr h₁) (sub_pos.mpr h₂)]
  exact mul_le_mul_of_nonneg_left (sub_le_sub_left hρ 1) hβ

/-- Eq. (22), first line. Both evaluations use the same service credit
and loss. The probability error bound is an explicit hypothesis. -/
theorem calibration_lipschitz {estimate truth c l ζ : ℝ} (hc : 0 ≤ c)
    (hl : 0 ≤ l) (herr : |estimate - truth| ≤ ζ) :
    |score estimate c l - score truth c l| ≤ ζ * (c + l) := by
  have hdiff : score estimate c l - score truth c l = (estimate - truth) * (c + l) := by
    unfold score
    ring
  rw [hdiff, abs_mul, abs_of_nonneg (add_nonneg hc hl)]
  exact mul_le_mul_of_nonneg_right herr (add_nonneg hc hl)

/-- Eq. (22), second line. The conclusion concerns the reference score. -/
theorem calibration_margin {estimate truth c l ζ : ℝ} (hp : 0 ≤ truth ∧ truth ≤ 1)
    (hc : 0 ≤ c) (hl : 0 ≤ l) (herr : |estimate - truth| ≤ ζ)
    (hmargin : threshold c l + ζ < estimate) : 0 < score truth c l := by
  apply (score_pos_iff hp hc hl).2
  have h := (abs_le.mp herr).2
  linarith

end QueueSpec.Admission
