#!/usr/bin/env bash
# Copy the newest photos from the glasses into $QS_HOME/rayneo/<task>/ (run on the Jetson).
# Usage: bash glasses_pull.sh <object|gomoku|go|navigation|misc> <count> [folder on glasses]
#   folder defaults to /sdcard/DCIM/Camera; files already copied are skipped.
# After copying, label by batch: bash glasses_label.sh <task> --index (see the guide).
set -u
TASK=${1:?task}; N=${2:?count}; SRC=${3:-/sdcard/DCIM/Camera}
A="adb ${SERIAL:+-s $SERIAL}"
DST=${QS_HOME:-$HOME/queuespec}/rayneo/$TASK
mkdir -p "$DST"
FREE=$(df --output=avail -BM / | tail -1 | tr -dc 0-9)
if [ "$FREE" -lt 3000 ]; then echo "only ${FREE} MB free on the Jetson disk; stop and tell the teacher"; exit 1; fi
n=0
for f in $($A shell ls -t "$SRC" | tr -d '\r' | grep -iE '\.(jpg|jpeg|png|heic)$' | head -n "$N"); do
  if [ -e "$DST/$f" ]; then continue; fi
  $A pull "$SRC/$f" "$DST/$f" >/dev/null && n=$((n + 1))
done
[ -f "$DST/labels.csv" ] || echo "file,task,detail,note" > "$DST/labels.csv"
echo "copied $n new photos to $DST ($(ls "$DST" | grep -ciE '\.(jpg|jpeg|png|heic)$') photos in total)"
