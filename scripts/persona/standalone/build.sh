#!/usr/bin/env bash
# Builds foreplay-persona on its own, outside the main workspace.
# Why: on master, foreplay-core lacks metahuman_contextual / console_symbolic_math
# (they still live only in Gemini's local fp-engine tree). This kit carries copies
# of those two modules as a small foreplay-core stand-in.
#
# Usage: scripts/persona/standalone/build.sh [WORKDIR]   (default /tmp/persona-ws)
# Then:  cd WORKDIR && cargo test --release -p foreplay-persona
set -euo pipefail
KIT="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$KIT/../../.." && pwd)"
WS="${1:-/tmp/persona-ws}"
mkdir -p "$WS/crates/foreplay-persona" "$WS/assets"
rm -rf "$WS/crates/foreplay-core" "$WS/crates/foreplay-persona/src" "$WS/crates/foreplay-persona/examples"
cp "$KIT/workspace.Cargo.toml" "$WS/Cargo.toml"
cp -r "$KIT/foreplay-core" "$WS/crates/foreplay-core"
cp "$KIT/persona.Cargo.toml" "$WS/crates/foreplay-persona/Cargo.toml"
cp -r "$REPO/crates/foreplay-persona/src" "$REPO/crates/foreplay-persona/examples" "$WS/crates/foreplay-persona/"
# tests/gpu_parity.rs needs wgpu + a GPU; run it from the main workspace on a GPU machine.
ln -sfn "$REPO/assets/persona" "$WS/assets/persona"
cd "$WS" && cargo build --release -p foreplay-persona --examples
echo "Built in $WS. Data files: bash $REPO/scripts/persona/fetch_mhr.sh (and 'lod0' for faces)."
