#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-only
# Continuum C-02 contract run on the Mac (approved contract, see
# docs/design/continuum-c02-contract-v1/README.md). Unattended once started:
#   bash run_mac.sh            # waits for an idle Mac (1-min load < 3), then runs
# Uses its own worktree and target dir next to fp-engine, never DeepSeek's tree, and
# deletes its build afterwards. Results: ~/Projects/deluxeSoftware/c02-results/<stamp>/.
set -euo pipefail
BRANCH=${BRANCH:-claude/project-thread-1s8961}
FP=${FP:-$HOME/Projects/deluxeSoftware/fp-engine}
WT=$HOME/Projects/deluxeSoftware/fp-c02-worktree
TGT=$HOME/Projects/deluxeSoftware/fp-c02-target
OUT=$HOME/Projects/deluxeSoftware/c02-results/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"; exec > >(tee "$OUT/run.log") 2>&1
git -C "$FP" fetch origin "$BRANCH"
git -C "$FP" worktree remove --force "$WT" 2>/dev/null || true
git -C "$FP" worktree add --detach "$WT" FETCH_HEAD
cd "$WT"
CARGO_TARGET_DIR="$TGT" cargo build --release -p foreplay-player --bin continuum_c02_contract
BIN="$TGT/release/continuum_c02_contract"
load() { sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1}'; }
for i in $(seq 1 120); do   # up to 2 hours
  l=$(load); echo "load $l"
  awk "BEGIN{exit !($l < 3.0)}" && break
  sleep 60
done
"$BIN" --out "$OUT" --mode contract       # 3 runs, 1280x720 window, refuses if load >= 3
"$BIN" --out "$OUT" --mode full            # record: full render path, per-pass times
cd /; git -C "$FP" worktree remove --force "$WT"; rm -rf "$TGT"
echo "results in $OUT"
