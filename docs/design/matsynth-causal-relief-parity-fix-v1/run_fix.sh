#!/usr/bin/env bash
# Reproduce the MatSynth causal-relief slope-heuristic fix capture (R3 / G1).
#
# Builds fernbank_island into an isolated CARGO_TARGET_DIR, runs the same 24-lobe
# matched HoloPrism/Gaussian capture as the parity sweep's lobes-24 point (identical
# camera, light, tile, height amplitude), then recomputes ffmpeg metrics against both
# the new HoloPrism capture and the stored sweep baseline.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
target="${CARGO_TARGET_DIR:-/tmp/foreplay-relief-bound-target}"

CARGO_TARGET_DIR="$target" cargo build --manifest-path "$repo/Cargo.toml" \
  -p foreplay-player --bin fernbank_island
binary="$target/debug/fernbank_island"

mkdir -p "$here/lobes-24"
echo "== lobes-24: shader slope-heuristic fix, height_amp=0.045 =="
FOREPLAY_GAUSSIAN_RELIEF_LOBES=24 \
FOREPLAY_GAUSSIAN_RELIEF_HEIGHT_AMP_M=0.045 \
  "$binary" --rt-gaussian-relief "$here/lobes-24" >"$here/lobes-24/stdout.log" 2>"$here/lobes-24/stderr.log"

python3 "$here/measure_fix.py" "$here"
