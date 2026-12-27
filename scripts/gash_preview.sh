#!/usr/bin/env bash
# A wound of play/gash.rs on a plain cylinder of skin, without building the game: 10 seconds.
#
#   scripts/gash_preview.sh slash|bite DAYS OUT.ppm TILT_DEGREES
#   scripts/gash_preview.sh bite 0.02 /tmp/bite.ppm 50
#
# For the shape only. How it looks on somebody: scripts/wound_pictures.sh.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd); at=${GASH_DIR:-/tmp/gash_preview}
mkdir -p "$at"
cat > "$at/Cargo.toml" <<P
[package]
name = "gashx"
version = "0.1.0"
edition = "2024"
[workspace]
[lib]
path = "$repo/crates/foreplay-showcase/src/play/gash.rs"
[dependencies]
bevy_math = "*"
foreplay-rive = { path = "$repo/crates/foreplay-rive" }
[[bin]]
name = "gash_preview"
path = "$repo/scripts/gash_preview/main.rs"
P
cargo run -q --release --manifest-path "$at/Cargo.toml" --target-dir "$at/target" --bin gash_preview -- "$@"
