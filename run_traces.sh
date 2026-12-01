#!/usr/bin/env bash
# Collect agent traces for one cloud model. Usage:
#   bash run_traces.sh <model-spec> <gpu> <limit> [mode] [extra-json] [workers]
set -u
cd "$(dirname "$0")"
MODEL="$1"; GPU="$2"; LIMIT="$3"; MODE="${4:-react}"; EXTRA="${5:-{\}}"; WORKERS="${6:-4}"
# Optional: point NVIDIA_SP at site-packages/nvidia when KataGo needs the pip CUDA libraries.
[ -n "${NVIDIA_SP:-}" ] && export LD_LIBRARY_PATH=$(ls -d "$NVIDIA_SP"/*/lib | tr '\n' ':')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export HF_HOME=${HF_HOME:-$PWD/.cache/hf}
export YOLO_CONFIG_DIR=${YOLO_CONFIG_DIR:-$PWD/.cache/ultralytics}
KG=${KATAGO_DIR:-$PWD/third_party/katago}
CFG="$PWD/tools/katago_gpu$GPU.cfg"
sed "s/^cudaDeviceToUse = .*/cudaDeviceToUse = $GPU/" tools/katago_glasses.cfg > "$CFG"
KATAGO="{\"binary\": \"$KG/katago\", \"model\": \"$KG/b18.bin.gz\", \"config\": \"$CFG\", \"visits\": 400}"
mkdir -p weights && cd weights
exec ${PY:-python} ../agent/run_agent.py --model "$MODEL" --device "cuda:$GPU" \
  --data "${QS_DATA:-$PWD/../data}" --out ../traces --limit "$LIMIT" --mode "$MODE" \
  --extra "$EXTRA" --workers "$WORKERS" --katago "$KATAGO"
