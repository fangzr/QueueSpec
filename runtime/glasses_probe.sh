#!/usr/bin/env bash
# Collect facts about the connected RayNeo glasses over ADB (run on the Jetson after `adb devices` shows them).
# Output: $QS_HOME/rayneo/probe_<time>/probe.txt and screen.png. Reads only; changes nothing on the glasses.
# Usage: bash glasses_probe.sh            (one device connected)
#        SERIAL=<id> bash glasses_probe.sh (several devices)
set -u
OUT=${QS_HOME:-$HOME/queuespec}/rayneo/probe_$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
A="adb ${SERIAL:+-s $SERIAL}"
sh_() { $A shell "$@" 2>&1 | tr -d '\r'; }
{
  echo "== probe time: $(date -Iseconds)"
  echo "== adb devices"; adb devices -l
  echo "== identity"
  for p in ro.product.brand ro.product.manufacturer ro.product.model ro.product.name ro.product.device \
           ro.build.version.release ro.build.version.sdk ro.build.display.id ro.build.version.incremental \
           ro.soc.manufacturer ro.soc.model ro.hardware; do
    printf "%s=%s\n" "$p" "$(sh_ getprop "$p")"
  done
  echo "== display"; sh_ wm size; sh_ wm density
  sh_ dumpsys display | grep -iE "DisplayDeviceInfo|mBaseDisplayInfo" | head -8
  echo "== cameras"
  sh_ dumpsys media.camera | grep -iE "Camera [0-9]+ information|Device [0-9]+ is|Facing|Orientation|android.sensor.info.pixelArraySize|Number of camera devices" | head -40
  echo "== third-party packages"; sh_ pm list packages -3
  echo "== RayNeo / FFalcon / TCL packages"; sh_ pm list packages | grep -iE "ffalcon|rayneo|mercury|tcl|camera"
  echo "== text-to-speech"; sh_ settings get secure tts_default_synth
  echo "== install permission flag (X2 firmware)"; sh_ settings get global mercury_install_allowed
  echo "== glasses network"; sh_ ip -4 addr show wlan0
  echo "== jetson addresses"; hostname -I
  echo "== battery"; sh_ dumpsys battery | head -12
  echo "== storage"; sh_ df -h /sdcard | tail -1
  echo "== camera photo folders (newest first)"
  for d in /sdcard/DCIM/Camera /sdcard/DCIM /sdcard/Pictures; do echo "-- $d"; sh_ ls -t "$d" | head -5; done
  echo "== EgoGlasses recorder sessions"
  sh_ 'ls -d /sdcard/Android/data/com.ffalcon.mercury.android.sdk*/files/Movies/EgoGlasses/* 2>/dev/null | tail -5'
  echo "== ping from glasses to each Jetson address"
  for ip in $(hostname -I); do
    case "$ip" in 172.17.*|*:*) continue;; esac
    echo "-- $ip"; sh_ ping -c 5 -W 1 "$ip" | tail -2
  done
} > "$OUT/probe.txt" 2>&1
$A exec-out screencap -p > "$OUT/screen.png" 2>/dev/null || rm -f "$OUT/screen.png"
echo "probe written to $OUT"
grep -E "ro.product.model|ro.build.version.release|Physical size" "$OUT/probe.txt"
