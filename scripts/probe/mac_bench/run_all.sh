#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
# One unattended Mac benchmark pass for every Foreplay thread that needs Mac numbers:
#   1. Continuum C-02 contract + full render record (skipped if fresh results exist)
#   2. Snow:      foreplay-snow snowfield --bench
#   3. Raindrops: raindrop_macro --bench 120 at 1920x1080, garden and studio
#   4. Tessera 1M view on Metal (cross-checks the cluster DAG against Linux)
#   5. Neptune shoreline bench, calm sea and default surf
#   6. Matsynth's light memory on the graphics card (its own repository)
# Each step waits for an idle Mac (1-min load < 3) and is killed after 40 minutes.
# Own worktree, Matsynth clone and target dir next to fp-engine (never DeepSeek's tree); all deleted at the end.
# Results: ~/Projects/deluxeSoftware/bench-results/<stamp>/
set -uo pipefail
BRANCH=${BRANCH:-master}
FP=${FP:-$HOME/Projects/deluxeSoftware/fp-engine}
BASE=$HOME/Projects/deluxeSoftware
WT=$BASE/fp-bench-worktree
TGT=$BASE/fp-bench-target
MS=$BASE/fp-bench-matsynth
OUT=$BASE/bench-results/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"; exec > >(tee "$OUT/run.log") 2>&1
echo "bench start $(date -u)  branch $BRANCH"

load() { sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1}'; }
wait_idle() {
  for _ in $(seq 1 120); do   # up to 2 hours
    l=$(load); awk "BEGIN{exit !($l < 3.0)}" && { echo "idle (load $l)"; return 0; }
    echo "waiting for idle Mac, load $l"; sleep 60
  done
  echo "Mac never went idle; running anyway (results marked by load)"
}
limit() { perl -e '$t=shift; alarm $t; exec @ARGV or die "exec: $!"' "$@"; }
step() {  # step NAME CMD...  -> $OUT/NAME.txt, exit code in summary
  local name=$1; shift
  wait_idle
  echo "=== $name: $* (load $(load))"
  limit 2400 "$@" > "$OUT/$name.txt" 2>&1; local rc=$?
  tail -n 40 "$OUT/$name.txt"
  echo "$name exit=$rc load_before=$(load)" >> "$OUT/summary.txt"
}
checkout() {  # checkout REF
  git -C "$FP" fetch origin "$1" || return 1
  git -C "$FP" worktree remove --force "$WT" 2>/dev/null || true
  git -C "$FP" worktree add --detach "$WT" FETCH_HEAD
  echo "worktree at $1 = $(git -C "$WT" rev-parse --short HEAD)" | tee -a "$OUT/summary.txt"
}
export CARGO_TARGET_DIR="$TGT"

# --- trunk work (C-02, snow, shoreline) ---
checkout "$BRANCH" && cd "$WT" || exit 1

fresh=$(find "$BASE/c02-results" "$BASE/bench-results" -name 'c02-full-receipt.json' -mmin -720 2>/dev/null | head -1)
if [ -n "$fresh" ]; then
  echo "C-02: fresh results at $(dirname "$fresh"), skipping" | tee -a "$OUT/summary.txt"
else
  cargo build --release -p foreplay-player --bin continuum_c02_contract || echo "c02 build failed" >> "$OUT/summary.txt"
  mkdir -p "$OUT/c02"
  step c02-contract "$TGT/release/continuum_c02_contract" --out "$OUT/c02" --mode contract
  step c02-full     "$TGT/release/continuum_c02_contract" --out "$OUT/c02" --mode full
fi

cargo build --release -p foreplay-snow --features app --bin snowfield || echo "snow build failed" >> "$OUT/summary.txt"
step snow-cold "$TGT/release/snowfield" --bench --temp -3
step snow-thaw "$TGT/release/snowfield" --bench --temp 4 --weather 4,60

# Tessera 1M on Metal: the cluster DAG and coverage must now match Linux exactly
# (docs/design/tessera-second-backend-linux-vulkan-v1, deterministic sin/cos mesh).
( cd scripts/probe/tessera_second_backend && cargo build --release ) || echo "tessera probe build failed" >> "$OUT/summary.txt"
mkdir -p "$OUT/tessera"
step tessera-metal "$TGT/release/tessera-second-backend-probe" --out "$OUT/tessera" --backend metal \
  --stacks 700 --slices 720 --width 1024 --height 576 --warmup 1 --label metal-det-mesh

# Neptune shoreline (rocky shore, calm and default surf).
# Headless, prints median/p95/worst per stage and per GPU pass, exits on its own.
cargo build --release -p foreplay-player --bin fernbank_island || echo "shore build failed" >> "$OUT/summary.txt"
step shoreline-calm "$TGT/release/fernbank_island" --rocky-shore-bench 240 1920x1080 --calm
step shoreline-surf "$TGT/release/fernbank_island" --rocky-shore-bench 240 1920x1080

# --- raindrops live on master ---
cd /
if checkout master; then
  cd "$WT"
  cargo build --release -p foreplay-raindrops --bin raindrop_macro || echo "raindrops build failed" >> "$OUT/summary.txt"
  for set in garden studio; do
    step "raindrops-$set" "$TGT/release/raindrop_macro" --bench 120 --size 1920x1080 --set "$set"
  done
fi

# --- Matsynth: goals are under 2 ms to update a hole and under 0.5 ms for the sun ---
cd /; rm -rf "$MS"
if git clone --depth 1 https://github.com/xirtus/mapsynth.git "$MS"; then
  cd "$MS"
  echo "matsynth at $(git rev-parse --short HEAD)" | tee -a "$OUT/summary.txt"
  cargo build --release --features gpu --example horizon_gpu || echo "matsynth build failed" >> "$OUT/summary.txt"
  for m in cobblestone_square bark_brown_02; do
    step "matsynth-light-$m" "$TGT/release/examples/horizon_gpu" "$m" 1024
  done
else
  echo "matsynth clone failed" >> "$OUT/summary.txt"
fi

cd /; rm -rf "$MS"; git -C "$FP" worktree remove --force "$WT"; git -C "$FP" worktree prune; rm -rf "$TGT"
echo "bench done $(date -u). results in $OUT"; cat "$OUT/summary.txt"
