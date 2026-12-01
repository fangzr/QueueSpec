#!/usr/bin/env bash
# Launch the live QueueSpec runtime on the Jetson Orin NX. Arguments go to runtime.live, for example:
#   bash runtime/run_live.sh --policy QueueSpec+2hop --single go_048
#   bash runtime/run_live.sh --policy Cloud-only --wearers 8 --duration 300 --out ../live/co_n8.jsonl
#   bash runtime/run_live.sh --policy QueueSpec+2hop --http 8765
set -u
# QS_HOME holds venv/, hf/, third_party/ (KataGo and its b18 network) and this repository as code/.
G=${QS_HOME:-$HOME/queuespec}
cd "${QS_CODE:-$G/code}"
export HF_HOME=$G/hf HF_HUB_OFFLINE=1 YOLO_CONFIG_DIR=$G/logs/yolo USE_TF=0 USE_TORCH=1 PYTHONUNBUFFERED=1
KATAGO="{\"binary\": \"$G/third_party/KataGo/cpp/katago\", \"model\": \"$G/third_party/b18.bin.gz\", \"config\": \"$G/katago_jetson.cfg\", \"visits\": 400}"
exec "$G/venv/bin/python" -m runtime.live --katago "$KATAGO" "$@"
