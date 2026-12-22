#!/usr/bin/env bash
# Runs the Persona tests on the Mac with the git-ignored port_mounts/ fixtures.
# Any test whose fixture is missing FAILS here instead of skipping.
set -euo pipefail
cd "$(dirname "$0")/../.."
export FOREPLAY_REQUIRE_FIXTURES=1
cargo test --release -p foreplay-persona -p super-persona "$@"
cargo test --release -p foreplay-editor -- persona hair_contact hair_lod dna_v28 "$@"
cargo test --release -p foreplay-player -- portable_persona "$@"
