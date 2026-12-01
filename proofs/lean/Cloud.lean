import Admission

/-! # QueueSpec, Proposition 1 (Section V-C and Appendix B)

With fixed service distribution, the price in Eq. (10) has the form
`b * ρ / (1 - ρ)^2`. For the threshold, absorb the queue weight into
`b = κ_q E[S_c²] / (2 E[S_c])`, and use the fixed token charge as `base`.
Positive mean service and a positive queue weight give a positive coefficient.
-/

namespace QueueSpec.Cloud

open QueueSpec.Admission

noncomputable def price (b ρ : ℝ) : ℝ :=
  b * ρ / (1 - ρ)^2

theorem price_mono {b x y : ℝ} (hb : 0 ≤ b) (hx : 0 ≤ x) (hxy : x ≤ y)
    (hy : y < 1) : price b x ≤ price b y := by
  have hx' : 0 < 1 - x := by linarith
  have hy' : 0 < 1 - y := by linarith
  have hs : (1 - y)^2 ≤ (1 - x)^2 := by
    nlinarith only [mul_nonneg (sub_nonneg.mpr hxy) (add_nonneg hx'.le hy'.le)]
  unfold price
  apply (div_le_div_iff₀ (sq_pos_of_pos hx') (sq_pos_of_pos hy')).2
  exact (mul_le_mul_of_nonneg_left hs (mul_nonneg hb hx)).trans
    (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hxy hb) (sq_nonneg _))

/-- Includes zero queue weight, where the threshold stays constant. -/
theorem threshold_mono_load {c base b x y : ℝ} (hc : 0 ≤ c) (ht : 0 ≤ base)
    (hb : 0 ≤ b) (hx : 0 ≤ x) (hxy : x ≤ y) (hy : y < 1) :
    threshold c (base + price b x) ≤ threshold c (base + price b y) := by
  apply monotone_loss hc
  · exact add_nonneg ht (div_nonneg (mul_nonneg hb hx) (sq_nonneg _))
  · exact add_le_add_left (price_mono hb hx hxy hy) base

/-- Left divergence of the price: arbitrarily large prices are eventually exceeded. -/
theorem price_diverges {b : ℝ} (hb : 0 < b) (M : ℝ) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ ρ : ℝ, 1 - δ < ρ → ρ < 1 → M < price b ρ := by
  let A := max M 1
  have hA : (0 : ℝ) < A := lt_of_lt_of_le zero_lt_one (le_max_right M 1)
  have hMA : M ≤ A := le_max_left M 1
  have ht : 0 < 2 * A := mul_pos (by norm_num) hA
  let δ := min (1 / 2 : ℝ) (b / (2 * A))
  have hd : 0 < δ := lt_min (by norm_num) (div_pos hb ht)
  refine ⟨δ, hd, ?_⟩
  intro ρ hρ hρ'
  have hgap : 1 - ρ < δ := by linarith only [hρ]
  have hhalf : 1 - ρ < 1 / 2 := lt_of_lt_of_le hgap (min_le_left _ _)
  have hsmall : 1 - ρ < b / (2 * A) := lt_of_lt_of_le hgap (min_le_right _ _)
  have hprod := (lt_div_iff₀ ht).mp hsmall
  have hρpos : 0 < ρ := by linarith only [hhalf]
  have hρhalf : 0 ≤ ρ - 1 / 2 := by linarith only [hhalf]
  have hsq : (1 - ρ)^2 ≤ 1 - ρ := by
    nlinarith only [mul_nonneg hρpos.le (sub_nonneg.mpr hρ'.le)]
  have hupper := mul_le_mul_of_nonneg_left hsq hA.le
  have hcomp := mul_le_mul_of_nonneg_right hMA (sq_nonneg (1 - ρ))
  have hnum := mul_nonneg hb.le hρhalf
  unfold price
  apply (lt_div_iff₀ (sq_pos_of_pos (sub_pos.mpr hρ'))).2
  nlinarith only [hprod, hupper, hcomp, hnum]

/-- At every fixed nonnegative head start, the self-hosted threshold tends to one
as load tends to one from below (the real ε–δ definition of this limit). -/
theorem threshold_tends_to_one {c base b : ℝ} (hc : 0 ≤ c) (ht : 0 ≤ base)
    (hb : 0 < b) :
    ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ ρ : ℝ, 1 - δ < ρ → ρ < 1 →
      |threshold c (base + price b ρ) - 1| < ε := by
  intro ε hε
  obtain ⟨δ, hδ, large⟩ := price_diverges hb (c / ε)
  refine ⟨δ, hδ, ?_⟩
  intro ρ hρ hρ'
  have hprice := large ρ hρ hρ'
  have hpricepos := lt_of_le_of_lt (div_nonneg hc hε.le) hprice
  have hl := add_pos_of_nonneg_of_pos ht hpricepos
  have hs := add_pos_of_nonneg_of_pos hc hl
  have hR : c / ε < c + (base + price b ρ) := by linarith only [hprice, hc, ht]
  have hprod := (div_lt_iff₀ hε).mp hR
  have hlow : 1 - ε < threshold c (base + price b ρ) := by
    rw [threshold_ratio hs, lt_div_iff₀ hs]
    nlinarith only [hprod]
  have hhigh := threshold_le_one hc hl.le
  exact abs_lt.mpr ⟨by linarith only [hlow], by linarith only [hhigh, hε]⟩

end QueueSpec.Cloud
