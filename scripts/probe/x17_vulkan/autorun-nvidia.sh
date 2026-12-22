#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
# Unattended x17 run on NVIDIA's own Linux driver: Tessera speed/correctness reference plus
# read-only driver facts for SexOS's RTX work (list from "Bring full Vulkan and 3D to the
# RTX 3070", 12-22). Started like autorun.sh: autorun-nvidia.sh STICK. Results:
# x17vk/results-nvidia/<stamp>/. Puts ventoy.json back and reboots; hard limit 15 minutes.
STICK="${1:-/mnt/x17stick}"; S="$STICK/x17vk"
STAMP=$(date -u +%Y%m%dT%H%M%SZ); R="$S/results-nvidia/$STAMP"; mkdir -p "$R"
exec >"$R/autorun.log" 2>&1
set -x
( sleep 900; echo "[x17vk-nv] 15-minute limit"; sync; reboot -f ) &
restore() {
  if [ -f "$STICK/ventoy/ventoy.json.x17-backup" ]; then mv -f "$STICK/ventoy/ventoy.json.x17-backup" "$STICK/ventoy/ventoy.json"
  elif [ -f "$STICK/ventoy/ventoy.json.x17-none" ]; then rm -f "$STICK/ventoy/ventoy.json" "$STICK/ventoy/ventoy.json.x17-none"; fi
  sync
}
finish() { dmesg > "$R/dmesg.txt" 2>&1; (cd "$R/.." && tar czf "$STAMP.tar.gz" "$STAMP"); echo done; restore; sync; reboot -f; }
trap finish EXIT
sleep "${SETTLE_S:-30}"
# Big files may be split into x17part pieces on the stick (exFAT copies over the tether).
for p in $(find "$S" -name '*.x17part000' 2>/dev/null); do f=${p%.x17part000}; [ -f "$f" ] || cat "$f".x17part* > "$f"; done
W=/tmp/x17vk-run; rm -rf "$W"; mkdir -p "$W/bin"; cp "$S/bin/tessera-second-backend-probe" "$W/bin/"; chmod +x "$W/bin/"*
PROBE="$W/bin/tessera-second-backend-probe"
cat /proc/cmdline > "$R/cmdline.txt"
{ uname -a; cat /etc/os-release; lsmod | grep -E 'nvidia|nouveau|i915'; ls /usr/share/vulkan/icd.d; } > "$R/system.txt" 2>&1
pci=/sys/bus/pci/devices/0000:01:00.0
# 5. runtime power while idle (before anything opens the GPU)
for i in 1 2 3 4 5; do echo "$(date +%T) $(cat $pci/power/runtime_status 2>&1) $(cat $pci/power_state 2>&1)"; sleep 2; done > "$R/runtime-power-idle.txt"
# 1. Vulkan capabilities
NV_ICD=$(ls /usr/share/vulkan/icd.d/nvidia_icd*.json 2>/dev/null | head -1)
VK_DRIVER_FILES="$NV_ICD" timeout 60 vulkaninfo --json=0 -o "$R/vulkaninfo.json" > /dev/null 2>&1 || \
  VK_DRIVER_FILES="$NV_ICD" timeout 60 vulkaninfo --json > "$R/vulkaninfo.json" 2>&1
VK_DRIVER_FILES="$NV_ICD" timeout 60 vulkaninfo > "$R/vulkaninfo.txt" 2>&1
# 3. PCI config
lspci -vvvxxxx -s 01:00.0 > "$R/lspci-01.00.0.txt" 2>&1
lspci -vvvxxxx -s 01:00.1 > "$R/lspci-01.00.1.txt" 2>&1
# 4. nvidia-smi idle
nvidia-smi -q > "$R/nvidia-smi-idle.txt" 2>&1
nvidia-smi -q -d CLOCK,POWER,PERFORMANCE,PCIE > "$R/nvidia-smi-idle-clocks.txt" 2>&1
# Tessera 1M on NVIDIA, three times, with nvidia-smi sampled under load
FULL=(--stacks 700 --slices 720 --width 1024 --height 576 --warmup 1)
for run in a b c; do
  mkdir -p "$R/nv-1m-$run"
  ( sleep 4; nvidia-smi -q -d CLOCK,POWER,PERFORMANCE,PCIE > "$R/nv-1m-$run/nvidia-smi-load.txt" 2>&1 ) &
  VK_DRIVER_FILES="$NV_ICD" timeout 180 "$PROBE" --out "$R/nv-1m-$run" --backend vulkan --label "nvidia-1m-$run" "${FULL[@]}" \
    > "$R/nv-1m-$run/run.log" 2>&1
  echo "nv-1m-$run exit=$? $(grep -o '"outcome": *"[^"]*"' "$R/nv-1m-$run/receipt.json" 2>/dev/null | head -1)" >> "$R/summary.txt"
  wait
done
for f in "$R"/*/run.log; do grep -v DEBUG "$f" | tail -400 > "$f.tail"; rm -f "$f"; done
# 6. ray-tracing baseline: optional binary on the stick (x17vk/rt/run.sh), if another thread supplies one
[ -x "$S/rt/run.sh" ] && timeout 240 "$S/rt/run.sh" "$R/rt" > "$R/rt.log" 2>&1
# 7. kernel log lines + 2. bug report (last: slow)
dmesg | grep -i -E "nvidia|NVRM|gsp|xid" > "$R/dmesg-nvidia.txt"
(cd "$R" && timeout 240 nvidia-bug-report.sh > /dev/null 2>&1)
for i in 1 2 3 4 5; do echo "$(date +%T) $(cat $pci/power/runtime_status 2>&1) $(cat $pci/power_state 2>&1)"; sleep 2; done > "$R/runtime-power-after.txt"
