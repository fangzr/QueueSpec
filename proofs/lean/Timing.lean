import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.Tactic.Linarith

namespace QueueSpec.Timing
open MeasureTheory

/-- The time left before the parent reply when the candidate finishes (Eq. 7). -/
def lead (parent finish : ℝ) : ℝ := max (parent - finish) 0

/-- Difference between usable reply times for waiting and early dispatch.
Both schedules use the same duration for the next request; the early reply
cannot be used before the parent is verified. All times have a common origin. -/
def replyAdvance (parent finish duration : ℝ) : ℝ :=
  parent + duration - max parent (finish + duration)

/-- Lemma 1, pathwise part. On an eligible hit the earlier of the two
bottlenecks determines how much of the next request can be hidden. -/
theorem exact_overlap (parent finish duration : ℝ) (eligible : finish ≤ parent) :
    replyAdvance parent finish duration = min (lead parent finish) duration := by
  unfold replyAdvance lead
  rw [max_eq_left (sub_nonneg.mpr eligible)]
  rcases le_total (finish + duration) parent with h | h
  · rw [max_eq_left h, min_eq_right (by linarith)]
    linarith
  · rw [max_eq_right h, min_eq_left (by linarith)]
    linarith

theorem overlap_bounds (parent finish duration : ℝ) (eligible : finish ≤ parent)
    (duration_nonneg : 0 ≤ duration) :
    0 ≤ replyAdvance parent finish duration ∧
      replyAdvance parent finish duration ≤ lead parent finish := by
  rw [exact_overlap _ _ _ eligible]
  exact ⟨le_min (le_max_right _ _) duration_nonneg, min_le_left _ _⟩

variable {Ω : Type*} [MeasurableSpace Ω]

/-- Lemma 1, mean bound for a fixed launch state. μ is the probability law
at that state; hit and issued may be dependent. Only a correct issued branch
contributes time. The conditional mean lead on a hit is the restricted integral
divided by the hit probability (zero contribution for a null hit event). -/
theorem mean_overlap_le_hit_credit
    (μ : Measure Ω) [IsProbabilityMeasure μ] (hit issued : Set Ω)
    (meas_hit : MeasurableSet hit) (parent finish duration : Ω → ℝ)
    (eligible : ∀ ω ∈ hit ∩ issued, finish ω ≤ parent ω)
    (lead_integrable : Integrable (fun ω => lead (parent ω) (finish ω)) μ)
    (saving_integrable : Integrable ((hit ∩ issued).indicator
      (fun ω => replyAdvance (parent ω) (finish ω) (duration ω))) μ) :
    (∫ ω, (hit ∩ issued).indicator
      (fun w => replyAdvance (parent w) (finish w) (duration w)) ω ∂μ) ≤
      (μ hit).toReal * ((∫ ω in hit, lead (parent ω) (finish ω) ∂μ) / (μ hit).toReal) := by
  classical
  have per_outcome (ω : Ω) :
      (hit ∩ issued).indicator (fun w => replyAdvance (parent w) (finish w) (duration w)) ω ≤
        hit.indicator (fun w => lead (parent w) (finish w)) ω := by
    by_cases h : ω ∈ hit ∩ issued
    · rw [Set.indicator_of_mem h, Set.indicator_of_mem h.1]
      exact (exact_overlap _ _ _ (eligible ω h)).le.trans (min_le_left _ _)
    · rw [Set.indicator_of_not_mem h]
      by_cases hh : ω ∈ hit
      · rw [Set.indicator_of_mem hh]
        exact le_max_right _ _
      · rw [Set.indicator_of_not_mem hh]
  have integrated := integral_mono saving_integrable (lead_integrable.indicator meas_hit) per_outcome
  rw [integral_indicator meas_hit] at integrated
  by_cases null_hit : μ hit = 0
  · simpa [null_hit, setIntegral_zero_measure _ null_hit] using integrated
  · have hp : (μ hit).toReal ≠ 0 :=
      ENNReal.toReal_ne_zero.mpr ⟨null_hit, measure_ne_top _ _⟩
    rwa [mul_div_cancel₀ _ hp]

end QueueSpec.Timing
