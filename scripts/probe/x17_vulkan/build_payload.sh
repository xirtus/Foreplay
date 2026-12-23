#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
# Build the x17 Vulkan payload (see README.md) on Ubuntu 24.04 x86_64.
# Needs: apt mesa-vulkan-drivers, python3 with zstandard. Output: $OUT (default /tmp/x17vk-payload.tar.gz).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../../.." && pwd)
OUT=${OUT:-/tmp/x17vk-payload.tar.gz}; WORK=$(mktemp -d); P=$WORK/x17vk
mkdir -p "$P/bin" "$P/lib" "$P/icd" "$P/firmware"
CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-/tmp/tsb-target} cargo build --release \
  --manifest-path "$ROOT/scripts/probe/tessera_second_backend/Cargo.toml"
cp "${CARGO_TARGET_DIR:-/tmp/tsb-target}/release/tessera-second-backend-probe" "$P/bin/"
L=/usr/lib/x86_64-linux-gnu
cp -L $L/libvulkan.so.1 $L/libvulkan_nouveau.so $L/libvulkan_intel.so $L/libvulkan_lvp.so "$P/lib/"
for f in libvulkan_nouveau.so libvulkan_intel.so libvulkan_lvp.so; do
  ldd "$L/$f" | awk '{print $3}' | grep / | grep -v -E 'libc.so|libm.so|ld-linux'
done | sort -u | xargs -I{} cp -L {} "$P/lib/"
for n in nouveau intel lvp; do
  printf '{"file_format_version":"1.0.1","ICD":{"library_path":"../lib/libvulkan_%s.so","api_version":"1.4.318"}}\n' $n > "$P/icd/${n}_icd.json"
done
# RTX 3070 (GA104) firmware from Ubuntu's linux-firmware-nvidia-graphics, decompressed (exFAT: no links).
(cd "$WORK" && apt-get download linux-firmware-nvidia-graphics >/dev/null && dpkg-deb -x linux-firmware-nvidia-graphics_*.deb fw)
cp -rL "$WORK/fw/lib/firmware/nvidia/ga104" "$P/firmware/"
python3 - "$P/firmware" <<'PY'
import sys, glob, os, zstandard
for f in glob.glob(sys.argv[1] + '/**/*.zst', recursive=True):
    with open(f, 'rb') as i, open(f[:-4], 'wb') as o: zstandard.ZstdDecompressor().copy_stream(i, o)
    os.remove(f)
PY
cp "$HERE/autorun.sh" "$P/"
(cd "$HERE/inject" && mkdir -p "$WORK/inj/usr" && cp -r lib "$WORK/inj/" && cp -r lib "$WORK/inj/usr/" \
  && cd "$WORK/inj" && tar czf "$P/x17vk-inject.tar.gz" --owner=0 --group=0 lib usr)
(cd "$HERE/v7/inject" && tar czf "$P/x17vk-inject-v7.tar.gz" --owner=0 --group=0 usr)
mkdir -p "$P/v7" && cp "$HERE/v7/kernels.cfg" "$P/v7/"
cp "$HERE/ventoy.json.x17vk" "$HERE/ventoy.json.x17vk-v7" "$WORK/"
(cd "$WORK" && tar czf "$OUT" x17vk ventoy.json.x17vk ventoy.json.x17vk-v7)
sha256sum "$OUT"; rm -rf "$WORK"
