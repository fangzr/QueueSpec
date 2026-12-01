import Mathlib.Probability.StrongLaw
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! The largest *new* job on a fluid horizon in Appendix F. A stream is
indexed by potential jobs of one tool. A policy can pick any subset of a
bounded prefix; the bound below is simultaneous for the entire prefix. -/

open MeasureTheory ProbabilityTheory Filter Finset
open scoped Topology

namespace QueueSpec.ServiceTails

private noncomputable def avg (s : ℕ → ℝ) (n : ℕ) :=
  (∑ i ∈ range n, s i) / n

/-- Change from the job-index clock to a fluid-time horizon. If the arrival
count has a positive limiting rate and full service has a sample-path mean,
the offered work rate is their product. In a zero-rate Poisson stream the
count is identically zero, so the full offered work is zero as well. -/
theorem offered_work_at_count {s : ℕ → ℝ} {count : ℕ → ℕ} {a r : ℝ}
    (havg : Tendsto (fun n : ℕ => (∑ i ∈ range n, s i) / n) atTop (𝓝 a))
    (hgrow : Tendsto count atTop atTop)
    (hrate : Tendsto (fun n : ℕ => (count n : ℝ) / n) atTop (𝓝 r)) :
    Tendsto (fun n : ℕ => (∑ i ∈ range (count n), s i) / n) atTop (𝓝 (a * r)) := by
  apply ((havg.comp hgrow).mul hrate).congr'
  filter_upwards [hgrow.eventually (eventually_ge_atTop 1)] with n hn
  have hn' : (count n : ℝ) ≠ 0 := by exact_mod_cast Nat.ne_of_gt hn
  change ((∑ i ∈ range (count n), s i) / count n) * ((count n : ℝ) / n) = _
  rw [← mul_div_assoc, div_mul_cancel₀ _ hn']

/-- One-unit counts of an exogenous homogeneous Poisson stream are i.i.d.
with mean λ. Starting from these increment laws and the service-mark laws,
the offered *full* authoritative work per time unit tends to λ E[S].
The two strong laws need only hold on the same probability space. -/
theorem full_input_ae {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] (A : ℕ → Ω → ℕ) (S : ℕ → Ω → ℝ)
    (ha : Integrable (fun ω => (A 0 ω : ℝ)) μ)
    (hia : Pairwise (fun i j => IndepFun (fun ω => (A i ω : ℝ)) (fun ω => (A j ω : ℝ)) μ))
    (hda : ∀ i, IdentDistrib (fun ω => (A i ω : ℝ)) (fun ω => (A 0 ω : ℝ)) μ μ)
    (hs : Integrable (S 0) μ) (his : Pairwise (fun i j => IndepFun (S i) (S j) μ))
    (hds : ∀ i, IdentDistrib (S i) (S 0) μ μ)
    (hr : 0 < ∫ ω, (A 0 ω : ℝ) ∂μ) :
    ∀ᵐ ω ∂μ, Tendsto
      (fun n : ℕ => (∑ j ∈ range (∑ i ∈ range n, A i ω), S j ω) / n)
      atTop (𝓝 ((∫ ω, S 0 ω ∂μ) * (∫ ω, (A 0 ω : ℝ) ∂μ))) := by
  filter_upwards [strong_law_ae_real (fun i ω => (A i ω : ℝ)) ha hia hda,
    strong_law_ae_real S hs his hds] with ω haω hsω
  let count (n : ℕ) := ∑ i ∈ range n, A i ω
  have hrate : Tendsto (fun n : ℕ => (count n : ℝ) / n) atTop
      (𝓝 (∫ ω, (A 0 ω : ℝ) ∂μ)) := by simpa [count] using haω
  have hg : Tendsto count atTop atTop := by
    apply (tendsto_natCast_atTop_iff (R := ℝ)).mp
    apply (hrate.pos_mul_atTop hr (tendsto_natCast_atTop_atTop (R := ℝ))).congr'
    filter_upwards [eventually_ge_atTop 1] with n hn
    exact div_mul_cancel₀ _ (by exact_mod_cast Nat.ne_of_gt hn)
  exact offered_work_at_count hsω hg hrate

/-- If cumulative offered service has a long-run average, a single new
job is sublinear in its index. This is a deterministic sample-path result. -/
theorem one_job_sublinear {s : ℕ → ℝ} {a : ℝ}
    (h : Tendsto (fun n : ℕ => (∑ i ∈ range n, s i) / n) atTop (𝓝 a)) :
    Tendsto (fun n : ℕ => s n / ((n : ℝ) + 1)) atTop (𝓝 0) := by
  change Tendsto (avg s) atTop (𝓝 a) at h
  have hnext := h.comp (tendsto_add_atTop_nat 1)
  have hlim := (hnext.sub h).add (h.mul tendsto_one_div_add_atTop_nhds_zero_nat)
  simp only [sub_self, mul_zero, add_zero] at hlim
  apply hlim.congr'
  filter_upwards [eventually_ge_atTop 1] with n hn
  change avg s (n + 1) - avg s n + avg s n * (1 / ((n : ℝ) + 1)) = _
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast Nat.ne_of_gt hn
  have hs : (n : ℝ) + 1 ≠ 0 := by positivity
  simp only [avg, sum_range_succ, Nat.cast_succ]
  field_simp
  ring

/-- On a horizon containing at most C*n new jobs, every service is
eventually smaller than ε*n. This controls any policy-selected subset. -/
theorem uniform_on_linear_prefix {s : ℕ → ℝ}
    (hs : Tendsto (fun n : ℕ => s n / ((n : ℝ) + 1)) atTop (𝓝 0))
    (C : ℕ) {ε : ℝ} (hε : 0 < ε) :
    ∀ᶠ n : ℕ in atTop, ∀ i < C * n, s i < ε * n := by
  let q := ε / ((C : ℝ) + 1)
  have hq : 0 < q := div_pos hε (by positivity)
  obtain ⟨k, hk⟩ := eventually_atTop.1 (hs.eventually_lt_const hq)
  let B := ∑ j ∈ range k, |s j|
  have hsmall := (tendsto_const_div_atTop_nhds_zero_nat B).eventually_lt_const hε
  filter_upwards [hsmall, eventually_ge_atTop 1] with n hB hn i hi
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  by_cases hki : k ≤ i
  · have hi' := (div_lt_iff₀ (by positivity : (0:ℝ) < i + 1)).mp (hk i hki)
    have hbound : (i : ℝ) + 1 ≤ (C : ℝ) * n := by exact_mod_cast hi
    have hrel : q * ((C : ℝ) + 1) = ε := div_mul_cancel₀ _ (by positivity)
    calc
      s i < q * ((i : ℝ) + 1) := hi'
      _ ≤ q * ((C : ℝ) * n) := mul_le_mul_of_nonneg_left hbound hq.le
      _ ≤ (q * ((C : ℝ) + 1)) * n := by nlinarith [mul_nonneg hq.le hn'.le]
      _ = ε * n := by rw [hrel]
  · have his : |s i| ≤ B := single_le_sum (fun j _ => abs_nonneg (s j))
        (mem_range.mpr (Nat.lt_of_not_ge hki))
    exact (le_abs_self _).trans_lt (his.trans_lt ((div_lt_iff₀ hn').mp hB))

/-- A fixed integrable i.i.d. tool-service stream suffices even when
candidate selection is adaptive. No independence from the selection is used. -/
theorem iid_prefix_ae {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] (S : ℕ → Ω → ℝ) (hint : Integrable (S 0) μ)
    (hindep : Pairwise (fun i j => IndepFun (S i) (S j) μ))
    (hid : ∀ i, IdentDistrib (S i) (S 0) μ μ) :
    ∀ᵐ ω ∂μ, ∀ (C : ℕ) (ε : ℝ), 0 < ε →
      ∀ᶠ n : ℕ in atTop, ∀ i < C * n, S i ω < ε * n := by
  filter_upwards [strong_law_ae_real S hint hindep hid] with ω hω C ε hε
  exact uniform_on_linear_prefix (one_job_sublinear hω) C hε

/-- The same bound holds simultaneously for a finite menu of tools.
Each tool may have its own law and the streams of different tools can
be dependent. The choice of which tool to use may depend on the history. -/
theorem finite_menu_ae {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] {k : ℕ} (S : Fin k → ℕ → Ω → ℝ)
    (hint : ∀ j, Integrable (S j 0) μ)
    (hindep : ∀ j, Pairwise (fun i l => IndepFun (S j i) (S j l) μ))
    (hid : ∀ j i, IdentDistrib (S j i) (S j 0) μ μ) :
    ∀ᵐ ω ∂μ, ∀ (C : ℕ) (ε : ℝ), 0 < ε →
      ∀ᶠ n : ℕ in atTop, ∀ (j : Fin k) (i : ℕ), i < C * n → S j i ω < ε * n := by
  have hall := ae_all_iff.2 (fun j => iid_prefix_ae μ (S j) (hint j) (hindep j) (hid j))
  filter_upwards [hall] with ω hω C ε hε
  exact Filter.eventually_all.2 (fun j => hω j C ε hε)

/-- Even a single deterministic tool may have unboundedly growing job
sizes if only finiteness for each individual job is assumed. For size i+1,
the final job among the first n has size n. This tests the maximum-job
inference, not stability of an entire queueing model. -/
theorem growing_jobs_violate_prefix :
    ∀ n : ℕ, 0 < n → ∃ i < n, ¬ ((i : ℝ) + 1 < (1 / 2 : ℝ) * n) := by
  intro n hn
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hn)
  refine ⟨k, Nat.lt_succ_self _, ?_⟩
  push_cast
  linarith [Nat.cast_nonneg (α := ℝ) k]

end QueueSpec.ServiceTails
