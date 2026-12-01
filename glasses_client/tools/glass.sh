#!/usr/bin/env bash
# Helper for the QueueSpec glasses client, run on the Jetson. See glasses_client/README.md.
set -u
G=${QS_HOME:-$HOME/queuespec}
C=$G/glasses_client
PKG=io.queuespec.glass
FILES=/sdcard/Android/data/$PKG/files
INDEX=$G/data_real/index.json
adb_() { adb ${SERIAL:+-s "$SERIAL"} "$@"; }

need_device() {
  [ -n "${SERIAL:-}" ] && return 0
  n=$(adb devices | awk 'NR>1 && $2=="device"' | wc -l)
  if [ "$n" -eq 0 ]; then
    adb connect ${GLASS_ADB:-10.42.0.79:5555} >/dev/null 2>&1
    sleep 1
    n=$(adb devices | awk 'NR>1 && $2=="device"' | wc -l)
  fi
  if [ "$n" -ne 1 ]; then
    echo "Expected one glasses device over ADB, found $n. Check the USB cable or the Jetson hotspot."
    echo "If several are listed, run: SERIAL=<id> bash glass.sh ..."
    exit 1
  fi
}

case "${1:-}" in
  install)
    need_device
    adb_ install -r -g "$C/queuespec-glass.apk" || {
      echo "Install failed. Check that the glasses allow ADB installs."
      exit 1
    }
    adb_ shell am start -n "$PKG/.MainActivity"
    ;;
  frame)
    need_device
    adb_ shell rm -f "$FILES/test_frame.jpg" "$FILES/test_frame.json"
    adb_ shell am start -n "$PKG/.AdbControl" --es cmd frame
    # The app waits for the camera to reopen and settle, so poll for the file for up to 15 s.
    for _ in $(seq 30); do
      sleep 0.5
      adb_ shell ls "$FILES/test_frame.jpg" >/dev/null 2>&1 && break
    done
    sleep 0.5
    adb_ pull "$FILES/test_frame.jpg" "$C/test_frame.jpg"
    adb_ pull "$FILES/test_frame.json" "$C/test_frame.json" >/dev/null && cat "$C/test_frame.json"
    ;;
  camera)  # glass.sh camera <id> <rotation>
    need_device
    adb_ shell am start -n "$PKG/.AdbControl" --es camera "${2:?camera id}" --es rotation "${3:?0, 90, 180 or 270}"
    ;;
  ask)     # glass.sh ask <preset> [run label]
    need_device
    adb_ shell am start -n "$PKG/.AdbControl" --es preset "${2:?preset}" --es run "${3:-manual}" --es cmd ask
    ;;
  edge)    # glass.sh edge <policy> <run label> [emulated wearers] [seconds]
    P=${2:?policy: Cloud-only, ISP, DSP or QueueSpec+2hop}
    R=${3:?run label}
    W=${4:-0}
    D=${5:-1200}
    # GLM-5.3-Flash through OpenRouter, with the predictor trained on the GLM-5.3-Flash traces of the paper.
    M=${GLASS_MODEL:-openrouter:z-ai/glm-5.3-flash}
    TM=${GLASS_TRACE_MODEL:-tokenhub:glm-5.3-flash}
    mkdir -p "$G/live_glass"
    export GLASS_REAL_BOARD=1
    EXTRA=()
    [ "$W" -gt 0 ] && EXTRA=(--wearers "$W" --duration "$D")
    exec bash "$G/code/runtime/run_live.sh" --model "$M" --trace-model "$TM" --policy "$P" --http 8765 \
      --http-host ${GLASS_EDGE_HOST:-10.42.0.1} --real-index "$INDEX" --out "../live_glass/$R.jsonl" "${EXTRA[@]}"
    ;;
  pull)
    need_device
    mkdir -p "$G/live_glass"
    adb_ pull "$FILES/queuespec_log.jsonl" "$G/live_glass/client_$(date +%Y%m%d_%H%M%S).jsonl"
    ;;
  *)
    echo "usage: glass.sh install|frame|camera <id> <rotation>|ask <preset> [run]|edge <policy> <run> [wearers] [seconds]|pull"
    ;;
esac
