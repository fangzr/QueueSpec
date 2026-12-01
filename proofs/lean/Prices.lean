import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.Integrals
import Mathlib.Probability.Distributions.Poisson
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Reference queue prices, equations (9) and (10)

For (9) we compare two single-server workloads driven by identical arrivals,
one with an extra job inserted when idle. An equivalent way to sum the waits
in the paper's workload-area argument is to group arrivals into the busy
periods of the unperturbed queue: each arrival in one such period sees the
same gap. The independent-mark representation below is the standard
regenerative M/G/1 description on the idle clock. Its identification with a
continuous-time Poisson queue is a queueing input, not a Lean theorem here.
For (10) the input is the stationary Pollaczek–Khinchine mean wait.
-/

namespace QueueSpec.Prices

open MeasureTheory ProbabilityTheory
open scoped BigOperators Interval NNReal

/-- One step of the coupled workload recursion between two arrivals. The same
service demand can be added to both workloads at the next arrival. -/
theorem coupled_gap_step (work gap elapsed : ℝ) (hgap : 0 ≤ gap) :
    max (work + gap - elapsed) 0 - max (work - elapsed) 0 =
      max (gap - max (elapsed - work) 0) 0 := by
  by_cases h : elapsed ≤ work
  · rw [max_eq_left (by linarith : 0 ≤ work + gap - elapsed),
        max_eq_left (sub_nonneg.mpr h), max_eq_right (sub_nonpos.mpr h),
        sub_zero, max_eq_left hgap]
    ring
  · have h' := le_of_not_ge h
    rw [max_eq_right (sub_nonpos.mpr h'), max_eq_left (sub_nonneg.mpr h'), sub_zero]
    congr 1
    ring

/-- Each pair gives the elapsed time to the next arrival and its service
demand. Both executions use exactly the same finite arrival sequence. -/
noncomputable def lastWork (w : ℝ) : List (ℝ × ℝ) → ℝ
  | [] => w
  | (dt,s) :: rest => lastWork (max (w - dt) 0 + s) rest

noncomputable def idleClock (w : ℝ) : List (ℝ × ℝ) → ℝ
  | [] => 0
  | (dt,s) :: rest => max (dt - w) 0 + idleClock (max (w - dt) 0 + s) rest

private theorem idle_nonneg (w : ℝ) (events : List (ℝ × ℝ)) : 0 ≤ idleClock w events := by
  induction events generalizing w with
  | nil => exact le_refl _
  | cons e rest ih => exact add_nonneg (le_max_right _ _) (ih _)

/-- Exact workload gap at every finite arrival prefix. In particular all
arrivals within a baseline busy period see the gap at its opening. -/
theorem coupled_gap_path (w g : ℝ) (hg : 0 ≤ g) (events : List (ℝ × ℝ)) :
    lastWork (w + g) events - lastWork w events = max (g - idleClock w events) 0 := by
  induction events generalizing w g with
  | nil => simp [lastWork, idleClock, max_eq_left hg]
  | cons e rest ih =>
    rcases e with ⟨dt, s⟩
    let next := max (w - dt) 0 + s
    let idle := max (dt - w) 0
    let gap := max (g - idle) 0
    have step : max (w + g - dt) 0 + s = next + gap := by
      dsimp [next, gap, idle]
      linarith only [coupled_gap_step w g dt hg]
    change lastWork (max (w + g - dt) 0 + s) rest - lastWork next rest =
      max (g - (idle + idleClock next rest)) 0
    rw [step, ih _ _ (le_max_right _ _)]
    by_cases h : idle ≤ g
    · simp only [gap, max_eq_left (sub_nonneg.mpr h), sub_add_eq_sub_sub]
    · have h' := le_of_not_ge h
      have ht := idle_nonneg next rest
      simp only [gap, max_eq_right (sub_nonpos.mpr h'), zero_sub,
        max_eq_right (neg_nonpos.mpr ht), max_eq_right (by linarith : g - (idle + idleClock next rest) ≤ 0)]

/-- Triangle area of the gap on the unperturbed idle clock. -/
theorem idle_triangle (x : ℝ) : (∫ u in (0 : ℝ)..x, x - u) = x ^ 2 / 2 := by
  rw [intervalIntegral.integral_sub (f := fun _ : ℝ => x) (g := fun u : ℝ => u)
    (a := 0) (b := x) (μ := volume) (continuous_const.intervalIntegrable _ _)
    (continuous_id.intervalIntegrable _ _), intervalIntegral.integral_const, integral_id]
  simp only [sub_zero, smul_eq_mul, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow]
  ring

/-- In the M/G/1 busy-period branching description the root is one job and
each generation has expected size ρ times that of the preceding generation. -/
theorem mean_busy_size {ρ : ℝ} (hρ : 0 ≤ ρ) (hstable : ρ < 1)
    (gen : ℕ → ℝ) (root : gen 0 = 1) (offspring : ∀ k, gen (k + 1) = ρ * gen k) :
    ∑' k : ℕ, gen k = (1 - ρ)⁻¹ := by
  have hpow (k : ℕ) : gen k = ρ ^ k := by
    induction k with
    | zero => simpa using root
    | succ k ih => rw [offspring, ih, pow_succ, mul_comm]
  exact (tsum_congr hpow).trans (tsum_geometric_of_lt_one hρ hstable)

/-- The explicit Poisson count PMF used on an idle-clock interval has its
parameter as its first moment, including at parameter zero. -/
theorem poisson_mean_count (a : ℝ≥0) :
    HasSum (fun n : ℕ => poissonPMFReal a n * (n : ℝ)) (a : ℝ) := by
  have h (n : ℕ) : poissonPMFReal a (n + 1) * ((n + 1 : ℕ) : ℝ) =
      (a : ℝ) * poissonPMFReal a n := by
    unfold poissonPMFReal
    rw [pow_succ, Nat.factorial_succ, Nat.cast_mul]
    push_cast
    have hn : (n.factorial : ℝ) ≠ 0 := by exact_mod_cast Nat.factorial_ne_zero n
    have hn' : (n : ℝ) + 1 ≠ 0 := by positivity
    field_simp
    ring
  have raw := (poissonPMFRealSum a).mul_left (a : ℝ)
  have shift : HasSum (fun n : ℕ => poissonPMFReal a (n + 1) * ((n + 1 : ℕ) : ℝ)) (a : ℝ) :=
    (by simpa only [mul_one] using raw : HasSum (fun n : ℕ => (a : ℝ) * poissonPMFReal a n) (a : ℝ)).congr_fun h
  simpa using (hasSum_nat_add_iff (f := fun n : ℕ => poissonPMFReal a n * (n : ℝ)) 1).mp shift

/-- A random busy-period start in idle-clock interval [0,x] has uniform
position x·u with u uniform on [0,1]. Each job in that period sees gap
x·(1-u). The independent mean number of jobs is the sum of generation means. -/
noncomputable def waitPerCycle (x : ℝ) (gen : ℕ → ℝ) : ℝ :=
  ∫ u in (0 : ℝ)..1, (x * (1 - u)) * (∑' k : ℕ, gen k)

/-- Conditional on the Poisson count of starts, linearity gives the count
times the one-start mean. This value averages over the actual count PMF. -/
noncomputable def markedWait (rate x : ℝ≥0) (gen : ℕ → ℝ) : ℝ :=
  ∑' n : ℕ, (poissonPMFReal (rate * x) n * (n : ℝ)) * waitPerCycle x gen

theorem marked_wait_formula (rate x : ℝ≥0) {ρ : ℝ} (hρ : 0 ≤ ρ) (hstable : ρ < 1)
    (gen : ℕ → ℝ) (root : gen 0 = 1) (offspring : ∀ k, gen (k + 1) = ρ * gen k) :
    markedWait rate x gen = (rate : ℝ) * (x : ℝ) ^ 2 / (2 * (1 - ρ)) := by
  unfold markedWait
  rw [((poisson_mean_count (rate * x)).mul_right (waitPerCycle x gen)).tsum_eq]
  unfold waitPerCycle
  rw [intervalIntegral.integral_mul_const, intervalIntegral.integral_const_mul, idle_triangle,
      mean_busy_size hρ hstable gen root offspring, NNReal.coe_mul]
  rw [div_mul_eq_div_div]
  ring

/-- Equation (9) after averaging the conditional miss-service law at the
fixed launch state. The product model fixes the background and draws a fresh
mark process independently for each inserted size. -/
theorem edge_price (μ : Measure ℝ≥0) [IsProbabilityMeasure μ] (rate : ℝ≥0)
    (secondMoment : Integrable (fun x : ℝ≥0 => (x : ℝ) ^ 2) μ)
    {ρ : ℝ} (hρ : 0 ≤ ρ) (hstable : ρ < 1)
    (gen : ℕ → ℝ) (root : gen 0 = 1) (offspring : ∀ k, gen (k + 1) = ρ * gen k) :
    Integrable (fun x => markedWait rate x gen) μ ∧
    (∫ x, markedWait rate x gen ∂μ) =
      (rate : ℝ) * (∫ x : ℝ≥0, (x : ℝ) ^ 2 ∂μ) / (2 * (1 - ρ)) := by
  have repr : (fun x => markedWait rate x gen) =
      (fun x : ℝ≥0 => ((rate : ℝ) / (2 * (1 - ρ))) * (x : ℝ) ^ 2) := by
    funext x
    rw [marked_wait_formula rate x hρ hstable gen root offspring]
    ring
  constructor
  · rw [repr]
    exact secondMoment.const_mul _
  · calc
      _ = ∫ x : ℝ≥0, ((rate : ℝ) / (2 * (1 - ρ))) * (x : ℝ) ^ 2 ∂μ :=
        integral_congr_ae (Filter.Eventually.of_forall (fun x => congrFun repr x))
      _ = _ := by rw [integral_const_mul]; ring

/-- Pollaczek–Khinchine's stationary mean waiting time, with service moments
fixed as the Poisson arrival rate varies. -/
noncomputable def pkWait (mean second rate : ℝ) : ℝ :=
  rate * second / (2 * (1 - rate * mean))

/-- First-moment proof of the PK identity from three stationary queue laws.
The work ahead of an arrival consists of the residual job and the waiting
jobs. Little's law counts only waiting jobs. The residual-service reward
per completed service of duration s is s²/2, and PASTA identifies what a
Poisson arrival sees. No second moment of the stationary workload is used. -/
theorem pk_from_stationary_means {mean second rate wait residual queued : ℝ}
    (stable : rate * mean < 1) (ahead : wait = residual + queued * mean)
    (little : queued = rate * wait) (residual_mean : residual = rate * second / 2) :
    wait = pkWait mean second rate := by
  unfold pkWait
  apply (eq_div_iff (by linarith : 2 * (1 - rate * mean) ≠ 0)).2
  rw [little, residual_mean] at ahead
  linarith only [ahead]

theorem pk_derivative (mean second rate : ℝ) (stable : rate * mean < 1) :
    HasDerivAt (pkWait mean second) (second / (2 * (1 - rate * mean) ^ 2)) rate := by
  have d := (hasDerivAt_id rate).mul_const second
  have d' := ((hasDerivAt_const rate (1 : ℝ)).sub ((hasDerivAt_id rate).mul_const mean)).const_mul 2
  have hn : 2 * (1 - rate * mean) ≠ 0 := by linarith
  convert d.div d' hn using 1
  change second / (2 * (1 - rate * mean) ^ 2) =
    ((1 * second) * (2 * (1 - rate * mean)) - rate * second * (2 * (0 - 1 * mean))) /
      (2 * (1 - rate * mean)) ^ 2
  rw [mul_pow]
  field_simp [ne_of_gt (sub_pos.mpr stable)]
  ring

/-- Equation (10) is the per-replica rate times the derivative of mean
waiting time. The formula is evaluated at ρ = (ν/m)·mean. -/
theorem cloud_price (mean second ν m : ℝ) (stable : (ν / m) * mean < 1) :
    (ν / m) * deriv (pkWait mean second) (ν / m) =
      (ν / m) * second / (2 * (1 - (ν / m) * mean) ^ 2) := by
  rw [(pk_derivative mean second (ν / m) stable).deriv]
  ring

end QueueSpec.Prices
