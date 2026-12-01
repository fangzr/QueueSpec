# Lean 4 proofs of the QueueSpec theory

This Lake project checks the queue prices, Lemma 1, Propositions 1 to 5, the launch and pre-issue thresholds and
Eq. (22) of the paper with Lean 4.19.0 and mathlib v4.19.0. `lean-toolchain` pins the compiler and
`lake-manifest.json` pins every library commit. [`Verification.txt`](Verification.txt) is the build and axiom log from
a clean checkout: all 62 theorems depend only on `propext`, `Classical.choice` and `Quot.sound`, and no file contains
`sorry`, `admit` or a new axiom.

| Paper | File | Theorems | Statement and conditions |
|---|---|---|---|
| Eq. (9), edge queue price | `Prices.lean` | `coupled_gap_step`, `coupled_gap_path`, `idle_triangle`, `mean_busy_size`, `poisson_mean_count`, `marked_wait_formula`, `edge_price` | A wrong job inserted into an idle single-server queue with the same background arrivals delays the other jobs by `rate · E[S²] / (2(1 − ρ))` in expectation. The proof follows the exact workload gap along every arrival sequence and uses the M/G/1 busy-period structure as its queueing input. |
| Eq. (10), cloud queue price | `Prices.lean` | `pk_from_stationary_means`, `pk_derivative`, `cloud_price` | The Pollaczek–Khinchine mean wait follows from Little's law, the mean residual service and PASTA. Its derivative in the arrival rate, times the per-replica rate, gives the price `(ν/m) E[S²] / (2(1 − ρ)²)` of one more request to an FCFS replica. |
| Lemma 1, Appendix A | `Timing.lean` | `exact_overlap`, `overlap_bounds`, `mean_overlap_le_hit_credit` | If the ancestor turns are confirmed and sending early does not change the next turn's response time, a correct pre-issue makes the reply available `min(lead, duration)` earlier. Under any probability law of a fixed launch state, the mean saving is at most the hit probability times the mean lead on a hit, including when hits and pre-issues are dependent. |
| Eqs. (12), (14), (15) | `Admission.lean` | `score_affine`, `threshold_ratio`, `threshold_both_zero`, `score_pos_iff`, `score_at_threshold`, `threshold_le_one` | For fixed nonnegative credit and loss, the score is positive if and only if the confidence strictly exceeds the threshold, and it is zero at the threshold. With zero credit and zero loss the threshold is 1, as in the paper. |
| Proposition 1, Appendix B | `Admission.lean`, `Cloud.lean` | `antitone_credit`, `monotone_loss`, `price_mono`, `threshold_mono_load`, `price_diverges`, `threshold_tends_to_one` | With the cloud price of Eq. (10), a higher load cannot lower the pre-issue threshold at a fixed lead, and a larger lead cannot raise it at a fixed loss. For a self-hosted cloud with a positive queue weight, the threshold tends to 1 as the load tends to 1 from below. |
| Proposition 2, Appendix C | `Admission.lean` | `twohop_credit_decomposition`, `launch_after_close`, `launch_antitone_window`, `launch_monotone_delay`, `launch_monotone_load` | With deterministic service times and the other inputs fixed, a longer window cannot raise the launch threshold, and a longer start delay or a higher authoritative load cannot lower it, with pre-issue enabled or disabled and at the boundary where the window has just closed. |
| Proposition 3, Eqs. (16) and (17), Appendix D | `Prefix.lean` | `prefixCost_eq_neg_sum`, `lastPositiveWidth_le`, `width_zero_of_nonpositive`, `positive_iff_before`, `prefix_unimodal`, `smallest_optimal_prefix` | When the incremental scores of the feasible prefix are nonincreasing, the last strictly positive score gives the smallest optimal launch width, and the width is zero when no score is positive. Zero scores after it give tied optima. |
| Proposition 4, Appendix E | `Display.lean` | `verifiedStep_eq`, `routedReply_eq`, `trace_law`, `diagonal_coupling`, `eventual_answer_mass`, `deterministic_trace` | When a retained request is chosen before its own reply is seen and tools read the same state, the committed request trace has the same distribution as in cloud-only execution for every finite number of turns. A coupling makes the two traces equal turn by turn, every answer is displayed with the same probability, and deterministic replies give one identical trace. |
| Proposition 5, Appendix F | `ServiceTails.lean`, `Stability.lean` | `offered_work_at_count`, `full_input_ae`, `one_job_sublinear`, `uniform_on_linear_prefix`, `iid_prefix_ae`, `finite_menu_ae`, `growing_jobs_violate_prefix`, `many_jobs_of_large_work`, `input_bound_from_full_demands`, `busy_interval_service`, `service_in_fluid_limit`, `eventually_waiting_on_compact`, `service_at_busy_endpoints`, `initial_clearance_bound`, `common_deadline_bound`, `drained_after`, `drains_from_priority_paths`, `initial_residual_can_delay_drain` | With i.i.d. integrable service per tool, the largest new job vanishes under fluid scaling, for adaptively chosen jobs and a finite tool menu. On converging fluid paths with nonpreemptive strict priority, an authoritative load below the pool capacity drains the authoritative fluid workload in finite time, after which it stays at zero. |
| Eq. (22) | `Admission.lean` | `calibration_lipschitz`, `calibration_margin` | For fixed credit and loss, a probability error of at most ζ changes the score by at most ζ(credit + loss), and an estimated confidence above the threshold plus ζ guarantees a positive true score. |

## Reading the proofs

- In `Timing.lean`, `parent` is the time at which the current turn can be verified, `finish` is when the candidate
  branch completes and `duration` is the next turn's response time. A branch that is not issued or misses saves zero.
- In `Admission.lean`, `credit` and `loss` are the gain of a correct decision and the cost of a wrong one, in seconds.
  The same `threshold` serves tool launch and cloud pre-issue. Eq. (22) takes the estimation error bound as an input.
- `Prices.lean` derives Eqs. (9) and (10) in their single-server and single-replica reference models, with the
  classical M/G/1 relations as inputs. Propositions 1 and 2 start from these prices.
- In `Display.lean`, a `System` holds the canonical request payload, the reply law, the tools and the state updates,
  and a `Route` is the scheduler's decision for one request.
- `Stability.lean` works in server-seconds and proves the drainage step for any continuous fluid limit.

## Build

Install [elan](https://leanprover-community.github.io/get_started.html), then run in this directory:

```bash
lake exe cache get       # downloads the prebuilt mathlib for the pinned commit
lake build
lake env lean -DwarningAsError=true Audit.lean
```

`Audit.lean` prints the axioms used by every theorem. The GitHub workflow `.github/workflows/lean.yml` runs the same
three steps and fails if any theorem uses another axiom. A Chinese version of this note is in
[README_zh.md](README_zh.md).
