#!/bin/sh
# Builds the browser game into the folder given (default: web/out beside this file). Needs the target
# wasm32-unknown-unknown and wasm-bindgen of the version in Cargo.lock:
#   rustup target add wasm32-unknown-unknown
#   cargo install wasm-bindgen-cli --version "$(cargo pkgid wasm-bindgen | sed 's/.*@//')" --locked
# Then serve the folder, for example with `python3 -m http.server`, and open it with WebGPU.
set -e
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/out}
cd "$here/../../.."
cargo build --release -p foreplay-sand --features web --bin sandways-web --target wasm32-unknown-unknown
mkdir -p "$out"
wasm-bindgen --target web --no-typescript --out-dir "$out" --out-name sandways "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/sandways-web.wasm"
cp "$here/index.html" "$here/turner.js" "$out/"
# dunes after years of wind, ripples, and the walker
[ -f "$out/sandways.bin" ] || cargo run --release -p foreplay-sand --features app,live --example sandways -- pack "$out/sandways.bin"
