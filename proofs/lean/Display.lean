import Mathlib.Probability.ProbabilityMassFunction.Constructions

/-! Proposition 4, committed canonical requests and the law of the displayed answer.
Reply texts/actions have discrete laws. Calendar time is not part of the committed
transcript. A schedule can keep private state and depend on the entire committed
history. Its route choice uses verified ancestry, before inspecting that request's
reply or response time. This gives a fresh payload-conditioned draw on either route.
-/

namespace QueueSpec.Display

noncomputable section

/-- A canonical state contains the query, frame, verified transcript and tool state.
`tool` returns both the tool result and the staged state update. The same `commit`
applies the update after a verified match or after ordinary execution. -/
structure System (S P Answer Action Out : Type*) where
  payload : S → P
  reply : P → PMF (Answer ⊕ Action)
  tool : S → Action → Out
  commit : S → Action → Out → S
  finish : S → Answer → S
  displayed : S → Option Answer

/-- Scheduling information chosen using verified ancestry may include retained
requests, a reusable action, and private information for future decisions. -/
structure Route (H Action : Type*) where
  retain : Bool
  cachedAction : Option Action
  privateState : H

variable {S P A J O H : Type*} (sys : System S P A J O)

def ordinaryStep (s : S) : A ⊕ J → S
  | .inl a => sys.finish s a
  | .inr j => sys.commit s j (sys.tool s j)

def verifiedStep [DecidableEq J] (s : S) (cached : Option J) : A ⊕ J → S
  | .inl a => sys.finish s a
  | .inr j =>
      match cached with
      | none => sys.commit s j (sys.tool s j)
      | some k =>
          if k = j then sys.commit s j (sys.tool s k)
          else sys.commit s j (sys.tool s j)

theorem verifiedStep_eq [DecidableEq J] (s : S) (cached : Option J) (r : A ⊕ J) :
    verifiedStep sys s cached r = ordinaryStep sys s r := by
  cases r with
  | inl a => rfl
  | inr j =>
    cases cached with
    | none => rfl
    | some k => by_cases h : k = j <;> simp [verifiedStep, ordinaryStep, h]

/-- Draw a tentative reply from the canonical payload law. If it is discarded,
the ordinary request draws independently from that same law. The choice `keep`
is fixed before reading the tentative reply and its response time. -/
def routedReply {R : Type*} (law : PMF R) (keep : Bool) : PMF R :=
  law.bind fun tentative => if keep then PMF.pure tentative else law

theorem routedReply_eq {R : Type*} (law : PMF R) (keep : Bool) :
    routedReply law keep = law := by
  cases keep <;> simp [routedReply]

def cloudTrace : ℕ → S → PMF (List S)
  | 0, s => PMF.pure [s]
  | n+1, s =>
      if (sys.displayed s).isSome then PMF.pure [s] else
        (sys.reply (sys.payload s)).bind fun r =>
          (cloudTrace n (ordinaryStep sys s r)).map (List.cons s)

variable (choose : H → S → PMF (Route H J)) (update : H → S → (A ⊕ J) → H)

def specTrace [DecidableEq J] : ℕ → H → S → PMF (List S)
  | 0, _, s => PMF.pure [s]
  | n+1, h, s =>
      if (sys.displayed s).isSome then PMF.pure [s] else
        (choose h s).bind fun mode =>
          (routedReply (sys.reply (sys.payload s)) mode.retain).bind fun r =>
            (specTrace n (update mode.privateState s r)
              (verifiedStep sys s mode.cachedAction r)).map (List.cons s)

/-- The full distribution of the committed state trace agrees at every turn
horizon, including when one of the replies ends the query early. -/
theorem trace_law [DecidableEq J] (n : ℕ) (h : H) (s : S) :
    specTrace sys choose update n h s = cloudTrace sys n s := by
  induction n generalizing h s with
  | zero => rfl
  | succ n ih =>
    simp only [specTrace, cloudTrace, routedReply_eq, verifiedStep_eq, ih, PMF.bind_const]

/-- A joint distribution for both committed traces has the required marginals
and is supported on identical pairs. Projecting each state to its canonical
payload therefore gives identical committed request sequences in this coupling. -/
theorem diagonal_coupling [DecidableEq J] (n : ℕ) (h : H) (s : S) :
    ∃ joint : PMF (List S × List S),
      joint.map Prod.fst = specTrace sys choose update n h s ∧
      joint.map Prod.snd = cloudTrace sys n s ∧
      ∀ pair ∈ joint.support, pair.1 = pair.2 := by
  refine ⟨(cloudTrace sys n s).map (fun path => (path, path)), ?_, ?_, ?_⟩
  · rw [PMF.map_comp, trace_law]
    exact PMF.map_id _
  · rw [PMF.map_comp]
    exact PMF.map_id _
  · intro pair hpair
    obtain ⟨path, _, rfl⟩ := (PMF.mem_support_map_iff _ _ _).mp hpair
    rfl

/-- State zero is the shared initial state. Since simulation stops at the first
displayed answer, `firstDisplayAt k` observes an answer exactly at turn k.
After an earlier display, position k does not exist. -/
def firstDisplayAt (k : ℕ) (path : List S) : Option A :=
  (path[k]?).bind sys.displayed

/-- Sum the masses of first displaying the given answer at turn k, over all
finite k. This also covers runs with no deterministic turn bound; equality of
these masses does not require almost-sure termination. -/
theorem eventual_answer_mass [DecidableEq J] (h : H) (s : S) (a : A) :
    (∑' k : ℕ, ((specTrace sys choose update k h s).map (firstDisplayAt sys k)) (some a)) =
      ∑' k : ℕ, ((cloudTrace sys k s).map (firstDisplayAt sys k)) (some a) := by
  exact tsum_congr fun k => by rw [trace_law]

def deterministicTrace (answer : P → A ⊕ J) : ℕ → S → List S
  | 0, s => [s]
  | n+1, s =>
      if (sys.displayed s).isSome then [s] else
        s :: deterministicTrace answer n (ordinaryStep sys s (answer (sys.payload s)))

/-- Under deterministic replies, even an independently realized run has all
its probability on this single canonical trace. -/
theorem deterministic_trace [DecidableEq J] (answer : P → A ⊕ J)
    (det : ∀ p, sys.reply p = PMF.pure (answer p)) (n : ℕ) (h : H) (s : S) :
    specTrace sys choose update n h s = PMF.pure (deterministicTrace sys answer n s) ∧
      cloudTrace sys n s = PMF.pure (deterministicTrace sys answer n s) := by
  have cloud (k : ℕ) (state : S) :
      cloudTrace sys k state = PMF.pure (deterministicTrace sys answer k state) := by
    induction k generalizing state with
    | zero => rfl
    | succ k ih =>
      by_cases stop : (sys.displayed state).isSome <;>
        simp [cloudTrace, deterministicTrace, stop, det, ih, PMF.pure_map]
  exact ⟨(trace_law sys choose update n h s).trans (cloud n s), cloud n s⟩

end
end QueueSpec.Display
