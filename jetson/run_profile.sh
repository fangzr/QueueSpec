#!/usr/bin/env bash
# Run the on-device tool profile on the Jetson Orin NX (MAXN_SUPER). Usage: bash run_profile.sh [limit]
# Env: OUT (output JSONL), EXTRA (extra profiler flags, e.g. "--tasks go --clear-cache"), TSLOG (tegrastats log).
set -u
G=${QS_HOME:-$HOME/queuespec}
cd "${QS_CODE:-$G/code}"
export HF_HOME=$G/hf HF_HUB_OFFLINE=1 YOLO_CONFIG_DIR=$G/logs/yolo USE_TF=0 USE_TORCH=1
KG=$G/third_party/KataGo/cpp/katago
sed "s/^cudaDeviceToUse = .*/cudaDeviceToUse = 0/; s#^logDir = .*#logDir = $G/logs/katago#" tools/katago_glasses.cfg > "$G/katago_jetson.cfg"
KATAGO="{\"binary\": \"$KG\", \"model\": \"$G/third_party/b18.bin.gz\", \"config\": \"$G/katago_jetson.cfg\", \"visits\": 400}"
LIMIT=${1:-0}
OUT=${OUT:-$G/jetson_profile.jsonl}
[ "$LIMIT" != 0 ] && OUT=$G/jetson_profile_test.jsonl
EXTRA=${EXTRA:-}
tegrastats --interval 500 --logfile "${TSLOG:-$G/logs/tegrastats.log}" &
TS=$!
# shellcheck disable=SC2086
"$G/venv/bin/python" jetson_profile.py --katago "$KATAGO" --out "$OUT" --limit "$LIMIT" $EXTRA
kill $TS 2>/dev/null
