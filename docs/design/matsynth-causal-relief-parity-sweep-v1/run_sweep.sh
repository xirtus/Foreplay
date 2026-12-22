#!/usr/bin/env bash
# Reproduce the MatSynth causal-relief parity sweep (R3).
#
# Builds fernbank_island into an isolated CARGO_TARGET_DIR, runs the matched
# HoloPrism/Gaussian capture for each parameter point into its own directory
# (the capture overwrites fixed filenames), then recomputes the ffmpeg metrics.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
target="${CARGO_TARGET_DIR:-/tmp/foreplay-relief-parity-target}"

CARGO_TARGET_DIR="$target" cargo build --manifest-path "$repo/Cargo.toml" \
  -p foreplay-player --bin fernbank_island
binary="$target/debug/fernbank_island"

capture() {
  local dir="$1" lobes="$2" amp="$3"
  mkdir -p "$here/$dir"
  echo "== $dir: lobes=$lobes height_amp=$amp =="
  FOREPLAY_GAUSSIAN_RELIEF_LOBES="$lobes" \
  FOREPLAY_GAUSSIAN_RELIEF_HEIGHT_AMP_M="$amp" \
    "$binary" --rt-gaussian-relief "$here/$dir" >"$here/$dir/stdout.log" 2>"$here/$dir/stderr.log"
}

# Primary sweep: lobe budget at the corrected-baseline height amplitude (0.045 m).
for lobes in 24 48 64 96 192; do
  capture "lobes-$lobes" "$lobes" 0.045
done

# Secondary sweep: capture height amplitude at the best lobe budget (24).
for amp in 0.06 0.09 0.18; do
  capture "amp-$amp" 24 "$amp"
done

python3 "$here/measure_parity.py" "$here"
