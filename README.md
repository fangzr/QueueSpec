<div align="center">

<h1><img src="docs/assets/queuespec_icon.png" height="64" align="absmiddle" alt="QueueSpec icon">&nbsp;QueueSpec</h1>

**Seeing Sooner: Speculative Action Execution in Edge-Cloud Collaboration for AI Glasses**

<p>
  <img src="docs/assets/logo_hkust.png" height="48" alt="HKUST">&nbsp;&nbsp;
  <img src="docs/assets/logo_icomai.png" height="48" alt="iComAI Lab">&nbsp;&nbsp;
  <img src="docs/assets/logo_cityu.png" height="48" alt="City University of Hong Kong">&nbsp;&nbsp;
  <img src="docs/assets/logo_rayneo.png" height="48" alt="RayNeo">
</p>

[![Paper](https://img.shields.io/badge/Paper-Preprint-b31b1b)](https://doi.org/10.13140/RG.2.2.23559.43681)
[![DOI](https://img.shields.io/badge/DOI-10.13140%2FRG.2.2.23559.43681-blue)](https://doi.org/10.13140/RG.2.2.23559.43681)
[![Lean proofs](https://github.com/fangzr/QueueSpec/actions/workflows/lean.yml/badge.svg)](https://github.com/fangzr/QueueSpec/actions/workflows/lean.yml)
[![Smoke test](https://github.com/fangzr/QueueSpec/actions/workflows/smoke.yml/badge.svg)](https://github.com/fangzr/QueueSpec/actions/workflows/smoke.yml)
[![Lean 4.19](https://img.shields.io/badge/Lean-4.19.0%20%2B%20mathlib-blue)](proofs/lean)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

</div>

AI glasses answer questions about what the wearer sees, and many of these answers, such as walking guidance or the next
move in a board game, are useful only if they arrive within seconds. A query typically takes several turns between a
cloud vision-language model (VLM) and perception tools on a nearby edge server, and **waiting for cloud replies takes
73% to 99% of the latency**. QueueSpec hides that waiting: while the cloud is still thinking, the edge runs the tools
the VLM is likely to call next and, when such a tool finishes early, **pre-issues the next cloud turn**. Every decision
is priced by the queueing delay it imposes on other wearers sharing the edge and the cloud, and a
**verify-before-display** barrier releases an answer only after the cloud has confirmed every action it depends on.

<p align="center">
  <img src="docs/demo/demo_timeline.gif" width="88%" alt="One Go query under cloud-only execution and under QueueSpec">
</p>

<p align="center"><sub>
One Go query replayed by the simulator in this repository. QueueSpec reads the board and runs the Go engine during
the first cloud turn, pre-issues turns 1 and 2, and shows the same verified answer earlier. Timings come from the
synthetic traces of <code>examples/</code> and illustrate the mechanism; paper results are summarized below.
</sub></p>

<p align="center">
  <img src="docs/demo/demo_wearers.gif" width="88%" alt="Eight wearers sharing one edge">
</p>

<p align="center"><sub>
Eight wearers share one edge with the same query arrivals under both policies. Each bar is one query from question
to answer (MP4 versions: <a href="docs/demo/demo_timeline.mp4">timeline</a>,
<a href="docs/demo/demo_wearers.mp4">wearers</a>).
</sub></p>

## Highlights

- **Queue-aware admission.** Two confidence thresholds decide separately whether to launch a predicted tool on the
  edge and whether to pre-issue the next cloud turn. They weigh the overlap a correct guess buys against the work and
  the queueing delay a wrong guess imposes on other wearers (queue prices for the edge GPU/CPU pools and the cloud).
- **Verify-before-display.** Speculative results are matched against the cloud's canonical tool call (name and
  arguments) before reuse, so the wearer always sees an answer the cloud-only agent could have produced.
- **Formally checked theory.** The two queue prices, Lemma 1, Propositions 1 to 5, both admission thresholds and the
  calibration bound of Eq. (22) are proved in Lean 4 with mathlib ([proofs/lean](proofs/lean)): 62 theorems, no
  `sorry`, and only Lean's three standard axioms.
- **Real system.** The same admission, verification and cancellation code drives a trace-driven multi-wearer
  simulator and a live runtime on a Jetson Orin NX that serves RayNeo X3 Pro glasses.

## System

<p align="center"><img src="docs/figures/system.png" width="95%" alt="System model and one measured Go query"></p>

Wearers send frames and questions over Wi-Fi to an edge server (Jetson Orin NX) that runs perception tools in a GPU
pool and a CPU pool. The cloud VLM acts as the agent and asks for one tool per turn. QueueSpec sits on the edge between
the two, as shown below.

<p align="center"><img src="docs/figures/architecture.png" width="95%" alt="QueueSpec architecture"></p>

| Task | Edge tools (pool) |
|---|---|
| Object finding | `detect_objects` YOLO11s (GPU), `estimate_depth` Depth-Anything-V2-Small (GPU) |
| Gomoku | `read_board` OpenCV board reader (CPU), `gomoku_best_move` search (CPU) |
| Go | `read_board` (CPU), `go_analyze` KataGo v1.18.2, b18c384 network, 400 visits (GPU) |
| Walking navigation | `estimate_depth` (GPU), `detect_objects` (GPU), `plan_path` (CPU) |

## Results reported in the paper

- Trace replay with **8 wearers** sharing a Jetson Orin NX: mean latency **43.5% to 58.2% lower** than cloud-only
  execution across four cloud VLMs (GLM-5.3-Flash, Gemini-2.5-Flash, Gemini-2.5-Flash-Lite, MiMo-V2.6-Flash).
- **28 wearers** with a 20% error-injection probability: **6.9% to 8.9% lower** mean latency than the fastest
  baseline, DSP, on GLM-5.3-Flash and Gemini-2.5-Flash.
- **RayNeo X3 Pro testbed**, 398 paired queries: mean edge-to-answer latency falls from **13.23 s to 7.38 s** (44.2%).

<p align="center"><img src="docs/figures/scaling.png" width="95%" alt="Latency as the number of wearers grows"></p>

<p align="center">
  <img src="docs/figures/testbed.png" width="47%" alt="RayNeo X3 Pro and Jetson Orin NX testbed">
  <img src="docs/figures/testbed_latency.png" width="47%" alt="Mean latency per task on RayNeo X3 Pro frames">
</p>

## Repository layout

```
sim/              trace-driven multi-wearer simulator, next-call predictor, QueueSpec and baseline policies
tools/            edge tools: detection, depth, board reader, Gomoku search, KataGo wrapper, path planner
agent/            cloud VLM agent (ReAct and LLMCompiler-style plan mode) that records traces
tasks/            builders for the task datasets (rendered Gomoku/Go boards, COCO frames, corridor frames)
runtime/          live QueueSpec runtime for the Jetson and HTTP endpoint for the glasses
jetson/           on-device tool profiling
plots/            matplotlib style used by the demos
glasses_client/   Android client for RayNeo X3 Pro glasses
examples/         synthetic traces, CPU quickstart and the demo renderer
proofs/lean/      Lean 4 proofs of the admission theory
```

Policies in `sim/policies.py` and their names on the command line:

| Name | Policy |
|---|---|
| `Cloud-only` | cloud-only execution: every tool runs after the cloud asks for it |
| `QueueSpec+2hop` | **QueueSpec** as evaluated in the paper: queue-aware tool launch and cloud-turn pre-issue |
| `QueueSpec` | QueueSpec with tool launch only |
| `SpecActions-top1`, `SpecActions-top3`, `ISP`, `DSP`, `PASTE`, `SPAgent`, `SMC`, `LLMCompiler` | baselines, each keeping the decision rule of its paper on the shared predictor and verification path |
| `QS2-noCalib`, `QS2-noQueueTerm`, `QS2-noFloor`, `QS2-noCloudCost`, `QS2-samePrio`, `QS2-kc*` | ablations and the token-cost sweep |

## Quick start (CPU, no API key, about one minute)

```bash
git clone https://github.com/fangzr/QueueSpec.git && cd QueueSpec
pip install -r requirements.txt
bash examples/quickstart.sh                # synthetic traces -> simulator -> latency table
python examples/make_demo_videos.py        # re-render the two demos into docs/demo (needs ffmpeg)
```

The quickstart writes synthetic traces in the same format as real ones, runs six policies with 4, 8 and 16 wearers
and prints mean and 95th-percentile latency, edge utilization, hit rate and wasted tokens. The synthetic latencies are
illustrative, so the table checks the installation rather than the paper's numbers.

## How the pieces fit together

Task data, recorded traces, frames and logs are not part of this repository. The workflow of the paper has four
stages, and each one maps to a folder:

1. **Tasks.** `tasks/` builds query sets for the four tasks from rendered Gomoku and Go positions, COCO images and
   corridor frames of your own.
2. **Agent traces.** `agent/` runs a cloud VLM as a ReAct agent, or as an LLMCompiler-style planner, with the real
   edge tools of `tools/`, and logs every turn: cloud latency, tokens, the canonical tool call and the tool's service
   time. Cloud endpoints and keys are read from a file outside the repository (`configs/api.env.example`).
3. **Edge timing.** `jetson/` replays recorded tool calls on the edge device to measure their service times there.
4. **Evaluation.** `sim/` replays traces with many wearers sharing one edge and compares QueueSpec with the baselines
   under different loads, prediction errors and cloud capacities. `runtime/live.py` subclasses the simulator, so the
   live edge server runs the same admission, verification and cancellation code with real cloud calls and serves the
   glasses client in `glasses_client/`.

The edge tools need PyTorch, Ultralytics, Transformers and OpenCV (`requirements-edge.txt`) and a CUDA build of
[KataGo](https://github.com/lightvector/KataGo). The live endpoint has no authentication and spends your API quota,
so bind it to a private network only.

## Formal verification

The theory of Sections V and VI is checked in Lean 4.19.0 with mathlib v4.19.0. All 62 theorems build and depend
only on `propext`, `Classical.choice` and `Quot.sound`, with no `sorry` and no added axioms
([verification log](proofs/lean/Verification.txt), [theorem list](proofs/lean/README.md)).

| Paper | Lean file | Statement checked |
|---|---|---|
| Eqs. (9) and (10) | `Prices.lean` | The edge price `rate · E[S²] / (2(1 − ρ))` of a wrong job inserted into an idle server, and the cloud price `(ν/m) E[S²] / (2(1 − ρ)²)` as the rate derivative of the Pollaczek–Khinchine wait, in their M/G/1 reference models. |
| Lemma 1, Appendix A | `Timing.lean` | With the parent verified and an unchanged next-turn duration, a correct pre-issue makes the reply available `min(lead, duration)` earlier; the mean saving is at most the hit probability times the mean lead on a hit, also when hits and pre-issues are correlated. |
| Eqs. (12), (14), (15) | `Admission.lean` | With nonnegative credit and loss, a decision's score is positive exactly when the confidence strictly exceeds the threshold; the score is zero at the threshold. |
| Proposition 1, Appendix B | `Admission.lean`, `Cloud.lean` | With the cloud queue price of Eq. (10), higher load cannot lower the pre-issue threshold, and with a positive queue weight the threshold tends to one as the load tends to one. |
| Proposition 2, Appendix C | `Admission.lean` | A longer window cannot raise the launch threshold; a longer start delay or a higher authoritative load cannot lower it, with and without pre-issue and at the window boundary. |
| Proposition 3, Eqs. (16) and (17), Appendix D | `Prefix.lean` | With nonincreasing incremental scores, the last strictly positive score gives the smallest optimal launch width; zero scores produce tied optima above it. |
| Proposition 4, Appendix E | `Display.lean` | When a retained request is chosen before its own reply is seen and tools read the same state, the committed request trace has the cloud-only distribution at every finite horizon, with a coupling that makes both traces equal turn by turn. |
| Proposition 5, Appendix F | `ServiceTails.lean`, `Stability.lean` | The largest new job vanishes under fluid scaling, and with nonpreemptive strict priority an authoritative load below capacity drains the authoritative fluid workload in finite time and keeps it at zero. |
| Eq. (22) | `Admission.lean` | A probability error of at most ζ changes the score by at most ζ(credit + loss), and an estimate above threshold + ζ guarantees a positive true score. |

```bash
cd proofs/lean
lake exe cache get        # prebuilt mathlib
lake build
lake env lean -DwarningAsError=true Audit.lean   # prints the axioms of every theorem
```

## Citation

Z. Fang†, X. Zhu†, Y. Ma, E. Zhao, C. Bian, Y. Sun, Y. Fang, J. Zhang, "Seeing Sooner: Speculative Action Execution
in Edge-Cloud Collaboration for AI Glasses", 2026 (Preprint).
[[PDF]](https://doi.org/10.13140/RG.2.2.23559.43681)
[[Code]](https://github.com/fangzr/QueueSpec)
[[Lean Proofs]](https://github.com/fangzr/QueueSpec/tree/main/proofs/lean)

† Equal contribution.

```bibtex
@misc{fang2026seeing,
  title  = {Seeing Sooner: Speculative Action Execution in Edge-Cloud Collaboration for {AI} Glasses},
  author = {Fang, Zhengru and Zhu, Xuanrui and Ma, Yanan and Zhao, Enqi and Bian, Chenghong and Sun, Yuanliang
            and Fang, Yuguang and Zhang, Jun},
  year   = {2026},
  note   = {Preprint},
  doi    = {10.13140/RG.2.2.23559.43681},
  url    = {https://doi.org/10.13140/RG.2.2.23559.43681}
}
```

## License

The code in this repository is released under the [MIT License](LICENSE). The edge tools call third-party software
under their own licenses: Ultralytics YOLO11 (AGPL-3.0), Depth-Anything-V2-Small (Apache-2.0) and KataGo (MIT).
