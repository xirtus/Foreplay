#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
# Unattended x17 Vulkan run for Tessera T-01 clause T01-13 (second, non-Apple backend).
# On the Ventoy stick as /x17vk/autorun.sh; started as root by the injected runit service
# (x17vk-inject.tar.gz) in a live Linux. Runs the Tessera second-backend probe (1M-triangle
# GPU-driven DAG view) on NVK (RTX 3070), ANV (Tiger Lake iGPU) and lavapipe (CPU control),
# writes everything to /x17vk/results/<stamp>/ on the stick, puts ventoy.json back, reboots.
# Nothing on the NVMe is touched. Hard limit: reboot after 12 minutes whatever happens.
STICK="${1:-/mnt/x17stick}"; S="$STICK/x17vk"
STAMP=$(date -u +%Y%m%dT%H%M%SZ); R="$S/results/$STAMP"; mkdir -p "$R"
exec >"$R/autorun.log" 2>&1
set -x
( sleep 720; echo "[x17vk] 12-minute limit"; sync; reboot -f ) &
restore() {
  if [ -f "$STICK/ventoy/ventoy.json.x17-backup" ]; then mv -f "$STICK/ventoy/ventoy.json.x17-backup" "$STICK/ventoy/ventoy.json"
  elif [ -f "$STICK/ventoy/ventoy.json.x17-none" ]; then rm -f "$STICK/ventoy/ventoy.json" "$STICK/ventoy/ventoy.json.x17-none"; fi
  sync
}
finish() { dmesg > "$R/dmesg.txt" 2>&1; echo "[x17vk] done"; restore; sync; reboot -f; }
trap finish EXIT
sleep "${SETTLE_S:-30}"
W=/tmp/x17vk-run; rm -rf "$W"; mkdir -p "$W"
cp -r "$S/bin" "$S/lib" "$S/icd" "$W/" && chmod +x "$W/bin/"*
PROBE="$W/bin/tessera-second-backend-probe"
export LD_LIBRARY_PATH="$W/lib"
{ uname -a; cat /etc/os-release; lsmod | grep -E 'nouveau|i915|nvidia'; ls -l /dev/dri;
  for n in /sys/class/drm/renderD*; do echo "$n $(cat $n/device/vendor 2>/dev/null) $(basename "$(readlink $n/device/driver)")"; done
  ls -l /lib/firmware/nvidia/ga104 /lib/firmware/nvidia/ga104/gsp 2>&1; } > "$R/system.txt" 2>&1

run() { # label icd extra-args...
  local label=$1 icd=$2; shift 2
  mkdir -p "$R/$label"
  VK_DRIVER_FILES="$W/icd/$icd" timeout 180 "$PROBE" --out "$R/$label" --backend vulkan --label "$label" "$@" \
    > "$R/$label/run.log" 2>&1
  local rc=$?
  local oc ad
  oc=$(grep -o '"outcome": *"[^"]*"' "$R/$label/receipt.json" 2>/dev/null | head -1)
  ad=$(grep -o '"driver_info": *"[^"]*"' "$R/$label/receipt.json" 2>/dev/null | head -1)
  echo "$label exit=$rc $oc $ad" >> "$R/summary.txt"
}
FULL=(--stacks 700 --slices 720 --width 1024 --height 576 --warmup 1)

run nvk-min nouveau_icd.json --skip-dag
V7=no; grep -q ' x17.vk.auto=1' /proc/cmdline && V7=yes   # v7: kernel already has GSP + R535 fw
cat /proc/cmdline > "$R/cmdline.txt"
if [ $V7 = no ] && ! grep -q '"minimal_ok": *true' "$R/nvk-min/receipt.json" 2>/dev/null; then
  # NVK needs nouveau with GSP firmware on Ampere. Add the firmware from the stick and reload
  # nouveau with GSP on (stop any display server holding it first).
  echo "nvk-min failed: reloading nouveau with GSP" >> "$R/summary.txt"
  mkdir -p /lib/firmware/nvidia && cp -rn "$S/firmware/ga104" /lib/firmware/nvidia/
  for sv in lightdm lxdm sddm gdm slim; do sv stop "$sv" 2>/dev/null; done
  pkill -x Xorg; sleep 3
  modprobe -r nouveau; modprobe nouveau config=NvGspRm=1; sleep 10
  dmesg | grep -i nouveau | tail -40 > "$R/nouveau-reload.txt"
  run nvk-min-gsp nouveau_icd.json --skip-dag
fi
run nvk-1m-a nouveau_icd.json "${FULL[@]}"
run nvk-1m-b nouveau_icd.json "${FULL[@]}"
run nvk-1m-c nouveau_icd.json "${FULL[@]}"
# The live system's own NVK (v6 ISO pins Mesa 25.0.3), with its own loader: a second driver build.
SYS_ICD=$(ls /usr/share/vulkan/icd.d/nouveau_icd*.json 2>/dev/null | head -1)
if [ -n "$SYS_ICD" ] && [ -e /usr/lib/libvulkan.so.1 ]; then
  mkdir -p "$R/nvk-sys-1m"
  env -u LD_LIBRARY_PATH VK_DRIVER_FILES="$SYS_ICD" timeout 180 "$PROBE" --out "$R/nvk-sys-1m" \
    --backend vulkan --label nvk-sys-1m "${FULL[@]}" > "$R/nvk-sys-1m/run.log" 2>&1
  echo "nvk-sys-1m exit=$? $(grep -o '"outcome": *"[^"]*"' "$R/nvk-sys-1m/receipt.json" 2>/dev/null | head -1)" >> "$R/summary.txt"
fi
run anv-1m   intel_icd.json   "${FULL[@]}"
run lvp-1m   lvp_icd.json     "${FULL[@]}"
# Keep the stick small: logs are mostly naga debug lines.
for f in "$R"/*/run.log; do grep -v DEBUG "$f" | tail -400 > "$f.tail"; rm -f "$f"; done
