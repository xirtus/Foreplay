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
RUSTFLAGS="-C target-feature=+simd128" cargo build --release -p foreplay-sand --features web --bin sandways-web --target wasm32-unknown-unknown
mkdir -p "$out"
wasm-bindgen --target web --no-typescript --out-dir "$out" --out-name sandways "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/sandways-web.wasm"
cp "$here/index.html" "$here/turner.js" "$out/"
# dunes after years of wind, ripples, the walker, and the camels with their riders
[ -f "$out/sandways.bin" ] || cargo run --release -p foreplay-sand --features app,live --example sandways -- pack "$out/sandways.bin"
[ -f "$out/quicksand.bin" ] || { cargo run --release -p foreplay-sand --features app,live --example quicksand -- pack "$out/quicksand.raw" && gzip -9 -c "$out/quicksand.raw" > "$out/quicksand.bin" && rm "$out/quicksand.raw"; }
[ -f "$out/race.bin" ] || cargo run --release -p foreplay-sand --features app,live --example camel_race -- pack "$out/race.bin"
