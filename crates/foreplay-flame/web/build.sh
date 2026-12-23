#!/bin/sh
# Builds the browser page into the folder given (default: web/out beside this file). Needs the
# target wasm32-unknown-unknown and wasm-bindgen of the version in Cargo.lock:
#   rustup target add wasm32-unknown-unknown
#   cargo install wasm-bindgen-cli --version "$(cargo pkgid wasm-bindgen | sed 's/.*@//')" --locked
# Then serve the folder, for example with `python3 -m http.server`, and open it in a browser with
# WebGPU.
set -e
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/out}
cd "$here/../../.."
cargo build --release -p foreplay-flame --features web --bin flame-web --target wasm32-unknown-unknown
mkdir -p "$out"
wasm-bindgen --target web --no-typescript --out-dir "$out" --out-name flame "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/flame-web.wasm"
cp "$here/index.html" "$out/"
# the Eiffel Tower and the houses round it
cargo run --release -p foreplay-polyamour --example eiffel_bake -- "$out/eiffel.bin"
