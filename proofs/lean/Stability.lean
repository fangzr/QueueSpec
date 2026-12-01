import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Topology.Order.Compact
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith

/-! # Authoritative fluid workload, Proposition 5

Input and service below are in server-seconds. We separate the clearance
of initial jobs, the loss of service to residual low-priority jobs, and the
deterministic draining argument for any continuous fluid limit. -/

namespace QueueSpec.Stability

open Set Filter
open scoped Topology BigOperators

/-- If there are at most `m` jobs, their total unfinished work cannot exceed
`m` times the largest remaining demand. Here all jobs counted are authoritative. -/
theorem many_jobs_of_large_work {n m : ℕ} (job : Fin n → ℝ) {bound : ℝ}
    (hb : 0 ≤ bound) (hjob : ∀ i, job i ≤ bound)
    (hwork : (m : ℝ) * bound < ∑ i, job i) : m < n := by
  have hsum : ∑ i, job i ≤ (n : ℝ) * bound := by
    simpa using Finset.sum_le_sum (fun (i : Fin n) (_ : i ∈ Finset.univ) => hjob i)
  by_contra! hn
  have hcast : (n : ℝ) ≤ (m : ℝ) := Nat.cast_le.mpr hn
  exact (not_lt_of_ge (hsum.trans (mul_le_mul_of_nonneg_right hcast hb))) hwork

/-- On each interval the remaining service charged to authoritative arrivals
is at most the full demand of those same arrivals. Convergence of cumulative
full demand at the two endpoints transfers this bound to the fluid input. -/
theorem input_bound_from_full_demands {s t rate inputAtS inputAtT : ℝ}
    {fullS fullT remS remT : ℕ → ℝ}
    (hfullS : Tendsto fullS atTop (𝓝 (rate * s)))
    (hfullT : Tendsto fullT atTop (𝓝 (rate * t)))
    (hremS : Tendsto remS atTop (𝓝 inputAtS)) (hremT : Tendsto remT atTop (𝓝 inputAtT))
    (hdom : ∀ n, remT n - remS n ≤ fullT n - fullS n) :
    inputAtT - inputAtS ≤ rate * (t - s) := by
  rw [mul_sub]
  exact le_of_tendsto_of_tendsto' (hremT.sub hremS) (hfullT.sub hfullS) hdom

/-- On a continuously backlogged interval, all servers are busy. Each one
can spend at most its entry residual on low-priority work under nonpreemptive
strict priority. `blocked i` is the time spent on this work by server `i`. -/
theorem busy_interval_service {m : ℕ} (blocked : Fin m → ℝ)
    {duration served residual : ℝ} (hcap : served + ∑ i, blocked i = (m : ℝ) * duration)
    (honce : ∀ i, blocked i ≤ residual) :
    (m : ℝ) * duration - (m : ℝ) * residual ≤ served := by
  have hsum : ∑ i, blocked i ≤ (m : ℝ) * residual := by
    simpa using Finset.sum_le_sum (fun (i : Fin m) (_ : i ∈ Finset.univ) => honce i)
  linarith

/-- Along converging fluid-scaled sample paths, the loss to entry residuals
vanishes. Only an eventual service bound is needed on the interval. -/
theorem service_in_fluid_limit {capacity duration service : ℝ}
    {served residual : ℕ → ℝ}
    (hserved : Tendsto served atTop (𝓝 service)) (hresidual : Tendsto residual atTop (𝓝 0))
    (hbusy : ∀ᶠ n in atTop, capacity * duration - capacity * residual n ≤ served n) :
    capacity * duration ≤ service := by
  have hlimit : Tendsto (fun n => capacity * duration - capacity * residual n)
      atTop (𝓝 (capacity * duration)) := by
    simpa using (tendsto_const_nhds (x := capacity * duration)).sub
      ((tendsto_const_nhds (x := capacity)).mul hresidual)
  exact le_of_tendsto_of_tendsto hlimit hserved hbusy

/-- A positive continuous fluid workload is bounded away from zero on a compact
interval. Uniform lower convergence of scaled workloads and a vanishing largest
job then imply more than `m` authoritative jobs *throughout* the interval.
The count itself is an unscaled, integer-valued quantity. -/
theorem eventually_waiting_on_compact {s t : ℝ} (hst : s ≤ t) {work : ℝ → ℝ}
    (hc : Continuous work) (hp : ∀ u ∈ Icc s t, 0 < work u)
    {scaledWork : ℕ → ℝ → ℝ} {jobs : ℕ → ℝ → ℕ} {residual : ℕ → ℝ} (m : ℕ)
    (hclose : ∀ ε : ℝ, 0 < ε → ∀ᶠ n in atTop,
      ∀ u ∈ Icc s t, work u - ε ≤ scaledWork n u)
    (hres : Tendsto residual atTop (𝓝 0)) (hn : ∀ n, 0 ≤ residual n)
    (hsize : ∀ n u, u ∈ Icc s t → scaledWork n u ≤ (jobs n u : ℝ) * residual n) :
    ∀ᶠ n in atTop, ∀ u ∈ Icc s t, m < jobs n u := by
  obtain ⟨v, hv, hvmin⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr hst) hc.continuousOn
  have hhalf := half_pos (hp v hv)
  have hscaled : Tendsto (fun n => (m : ℝ) * residual n) atTop (𝓝 0) := by
    simpa using (tendsto_const_nhds (x := (m : ℝ))).mul hres
  filter_upwards [hclose (work v / 2) hhalf, (tendsto_order.mp hscaled).2 _ hhalf]
    with n hnear hsmall
  intro u hu
  by_contra! hcount
  have hsize' := hsize n u hu
  have hlu := hnear u hu
  have hmin : work v ≤ work u := hvmin hu
  have hle := mul_le_mul_of_nonneg_right (Nat.cast_le.mpr hcount : (jobs n u : ℝ) ≤ m) (hn n)
  linarith

/-- Continuous cumulative service extends a lower bound from closed intervals
strictly inside a positive excursion to the excursion endpoints, including
endpoints where the authoritative fluid workload itself may be zero. -/
theorem service_at_busy_endpoints {served : ℝ → ℝ} (hc : Continuous served)
    {s t cap : ℝ} (hst : s ≤ t)
    (inner : ∀ u v, s < u → u ≤ v → v < t → cap * (v - u) ≤ served v - served u) :
    cap * (t - s) ≤ served t - served s := by
  rcases hst.eq_or_lt with he | hst
  · simp [he]
  have rightEnd (u : ℝ) (hu : u ∈ Ioo s t) : cap * (t - u) ≤ served t - served u := by
    let good := {v : ℝ | cap * (v - u) ≤ served v - served u}
    have closed : IsClosed good :=
      isClosed_le (continuous_const.mul (continuous_id.sub continuous_const)) (hc.sub continuous_const)
    have inc : Ioo u t ⊆ good := fun v hv => inner u v hu.1 hv.1.le hv.2
    have h := closure_minimal inc closed
    rw [closure_Ioo hu.2.ne] at h
    exact h ⟨hu.2.le, le_rfl⟩
  let good := {u : ℝ | cap * (t - u) ≤ served t - served u}
  have closed : IsClosed good :=
    isClosed_le (continuous_const.mul (continuous_const.sub continuous_id)) (continuous_const.sub hc)
  have inc : Ioo s t ⊆ good := fun u hu => rightEnd u hu
  have h := closure_minimal inc closed
  rw [closure_Ioo hst.ne] at h
  exact h ⟨le_rfl, hst.le⟩

/-- While an initial job still waits to start, the capacity devoted to
initial work or authoritative arrivals is at most those jobs' total work.
After the last start, each initial job has at most the total initial work
left on its own unit-speed server. This allows macroscopic initial residuals. -/
theorem initial_clearance_bound {initialWork arrival capacity lastStart lastFinish : ℝ}
    (underload : arrival < capacity)
    (before_last_start : capacity * lastStart ≤ initialWork + arrival * lastStart)
    (after_last_start : lastFinish ≤ lastStart + initialWork) :
    lastFinish ≤ initialWork / (capacity - arrival) + initialWork := by
  have hstart : lastStart ≤ initialWork / (capacity - arrival) := by
    apply (le_div_iff₀ (sub_pos.mpr underload)).2
    linarith only [before_last_start]
  linarith

/-- Once every initial job is gone, any work still present comes from new
authoritative arrivals. This yields a single deadline if the initial work
is bounded uniformly across the scaled systems. -/
theorem common_deadline_bound {start initialBudget rate cap workAtStart : ℝ}
    (hr : 0 ≤ rate) (hc : rate < cap)
    (hstart : start ≤ initialBudget / (cap - rate) + initialBudget)
    (hnew : workAtStart ≤ rate * start) :
    start + workAtStart / (cap - rate) ≤
      (initialBudget / (cap - rate) + initialBudget) +
        rate * (initialBudget / (cap - rate) + initialBudget) / (cap - rate) := by
  apply add_le_add hstart
  exact div_le_div_of_nonneg_right (hnew.trans (mul_le_mul_of_nonneg_left hstart hr))
    (sub_nonneg.mpr hc.le)

/-- Fluid workload conservation, an upper bound on the input over *every*
interval, and full capacity on continuously positive intervals imply that
the workload is zero for all times after the indicated deadline.
`start` can be a finite time by which initial jobs have departed. -/
theorem drained_after {work input served : ℝ → ℝ} {start rate cap : ℝ}
    (hc : Continuous work) (hn : ∀ t, start ≤ t → 0 ≤ work t)
    (hcap : rate < cap)
    (balance : ∀ s t, start ≤ s → s ≤ t →
      work t - work s = (input t - input s) - (served t - served s))
    (input_bound : ∀ s t, start ≤ s → s ≤ t → input t - input s ≤ rate * (t - s))
    (busy : ∀ s t, start ≤ s → s ≤ t → (∀ u ∈ Ioo s t, 0 < work u) →
      cap * (t - s) ≤ served t - served s)
    {t : ℝ} (late : start + work start / (cap - rate) ≤ t) : work t = 0 := by
  have hdrain := sub_pos.mpr hcap
  have hstart : start ≤ t := by
    have := div_nonneg (hn start le_rfl) hdrain.le
    linarith
  by_contra hnonzero
  have hwt := lt_of_le_of_ne (hn t hstart) (Ne.symm hnonzero)
  let zeros : Set ℝ := Icc start t ∩ work ⁻¹' {0}
  have compactZeros : IsCompact zeros :=
    isCompact_Icc.of_isClosed_subset (isClosed_Icc.inter (isClosed_singleton.preimage hc))
      inter_subset_left
  by_cases hex : zeros.Nonempty
  · obtain ⟨z, hz, hlast⟩ := compactZeros.exists_isGreatest hex
    obtain ⟨⟨hzstart, hzt⟩, hz0⟩ := hz
    change work z = 0 at hz0
    have hpos : ∀ u ∈ Ioo z t, 0 < work u := by
      intro u hu
      have hsu := hzstart.trans hu.1.le
      apply lt_of_le_of_ne (hn u hsu)
      intro hzero
      have hmem : u ∈ zeros := ⟨⟨hsu, hu.2.le⟩, hzero.symm⟩
      exact (not_le_of_gt hu.1) (hlast hmem)
    have hb := balance z t hzstart hzt
    have ha := input_bound z t hzstart hzt
    have hs := busy z t hzstart hzt hpos
    have hr := mul_le_mul_of_nonneg_right hcap.le (sub_nonneg.mpr hzt)
    linarith
  · have hpos : ∀ u ∈ Ioo start t, 0 < work u := by
      intro u hu
      apply lt_of_le_of_ne (hn u hu.1.le)
      intro hzero
      exact hex ⟨u, ⟨⟨hu.1.le, hu.2.le⟩, hzero.symm⟩⟩
    have hb := balance start t le_rfl hstart
    have ha := input_bound start t le_rfl hstart
    have hs := busy start t le_rfl hstart hpos
    have htime : work start ≤ (t - start) * (cap - rate) := by
      apply (div_le_iff₀ hdrain).mp
      linarith
    linarith

/-- Scaled sample-path data on one compact interval after the initial jobs
have left. Waiting throughout the interval accounts for all capacity, with
at most one entering low-priority residual per server. `service` is the
interval's authoritative service, already divided by the scaling factor. -/
structure IntervalPaths (m : ℕ) (work served : ℝ → ℝ) (s t : ℝ) where
  scaledWork : ℕ → ℝ → ℝ
  jobs : ℕ → ℝ → ℕ
  largest : ℕ → ℝ
  service : ℕ → ℝ
  blocked : ℕ → Fin m → ℝ
  workClose : ∀ ε : ℝ, 0 < ε → ∀ᶠ n in atTop,
    ∀ u ∈ Icc s t, work u - ε ≤ scaledWork n u
  serviceLimit : Tendsto service atTop (𝓝 (served t - served s))
  largestLimit : Tendsto largest atTop (𝓝 0)
  largestNonneg : ∀ n, 0 ≤ largest n
  workBound : ∀ n u, u ∈ Icc s t → scaledWork n u ≤ (jobs n u : ℝ) * largest n
  priorityAccounting : ∀ n, (∀ u ∈ Icc s t, m < jobs n u) →
    service n + ∑ i, blocked n i = (m : ℝ) * (t - s) ∧ ∀ i, blocked n i ≤ largest n

/-- Assemble the finite-server priority accounting, compact-interval limit,
endpoint extension and finite-time drainage. `start` is after the initial
jobs clear, so the largest remaining jobs in the interval data are new. -/
theorem drains_from_priority_paths {m : ℕ} {work input served : ℝ → ℝ} {start rate : ℝ}
    (hc : Continuous work) (hd : Continuous served) (hn : ∀ t, start ≤ t → 0 ≤ work t)
    (hcap : rate < (m : ℝ))
    (balance : ∀ s t, start ≤ s → s ≤ t →
      work t - work s = (input t - input s) - (served t - served s))
    (input_bound : ∀ s t, start ≤ s → s ≤ t → input t - input s ≤ rate * (t - s))
    (paths : ∀ s t, start ≤ s → s ≤ t → Nonempty (IntervalPaths m work served s t))
    {t : ℝ} (late : start + work start / ((m : ℝ) - rate) ≤ t) : work t = 0 := by
  apply drained_after hc hn hcap balance input_bound _ late
  intro x y hs hxy positive
  apply service_at_busy_endpoints hd hxy
  intro u v hxu huv hvy
  obtain ⟨data⟩ := paths u v (hs.trans hxu.le) huv
  have onIcc (w : ℝ) (hw : w ∈ Icc u v) : 0 < work w :=
    positive w ⟨hxu.trans_le hw.1, hw.2.trans_lt hvy⟩
  have waiting := eventually_waiting_on_compact huv hc onIcc m data.workClose
    data.largestLimit data.largestNonneg data.workBound
  apply service_in_fluid_limit data.serviceLimit data.largestLimit
  filter_upwards [waiting] with n hwait
  obtain ⟨account, once⟩ := data.priorityAccounting n hwait
  exact busy_interval_service (data.blocked n) account once

/-- One-server fluid example for the initial transient. A speculative job
already in service has one unit of residual time. New authoritative demand
arrives at half a server. The resulting workload first grows, then drains. -/
noncomputable def initialBlockExample (t : ℝ) : ℝ :=
  if t ≤ 1 then t / 2 else max (1 - t / 2) 0

theorem initial_residual_can_delay_drain :
    initialBlockExample (1 / 4) < initialBlockExample (1 / 2) ∧
    (∀ t, 2 ≤ t → initialBlockExample t = 0) := by
  constructor
  · norm_num [initialBlockExample]
  · intro t ht
    have h : ¬t ≤ 1 := by linarith
    simp [initialBlockExample, h, max_eq_right (show 1 - t / 2 ≤ 0 by linarith)]

end QueueSpec.Stability
