#!/bin/sh
# Builds the page into the folder given (default: web/out beside this file). Needs the target
# wasm32-unknown-unknown and wasm-bindgen of the version in Cargo.lock, see foreplay-sand/web/build.sh.
# Then serve the folder, for example with `python3 -m http.server`, and open it with WebGPU.
set -e
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/out}
cd "$here/../../.."
RUSTFLAGS="-C target-feature=+simd128" cargo build --release -p foreplay-giza --bin giza-web --target wasm32-unknown-unknown
mkdir -p "$out"
wasm-bindgen --target web --no-typescript --out-dir "$out" --out-name giza "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/giza-web.wasm"
cp "$here/index.html" "$here/keeper.js" "$out/"
# every stone, the Sphinx, and the sand of all ages: about seven minutes
if [ ! -f "$out/valley.gz.bin" ]; then
  raw=$(mktemp -d)
  cargo run --release -p foreplay-giza --example giza_bake -- "$raw"
  for f in valley sands; do gzip -9 -c "$raw/$f.bin" > "$out/$f.gz.bin"; done
  rm "$raw/valley.bin" "$raw/sands.bin" && rmdir "$raw"
fi
