#!/usr/bin/env bash
# CPU-only smoke test: synthetic traces -> trace-driven simulator -> latency table. No GPU, API key or data needed.
# The numbers it prints come from synthetic traces and only show that the pipeline runs end to end.
#   bash examples/quickstart.sh
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-python}
$PY examples/synthetic_traces.py --out examples/traces --model synthetic --episodes 120
$PY -m sim.run_experiments --traces examples/traces --model synthetic --out examples/results \
  --wearers 4,8,16 --seeds 2 --scale 1 --horizon 900 --procs "${PROCS:-4}" --tag quickstart \
  --policies Cloud-only,SpecActions-top3,ISP,DSP,QueueSpec,QueueSpec+2hop
