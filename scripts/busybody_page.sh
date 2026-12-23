#!/bin/sh
# Builds the living town's browser map into the folder given (default target/busybody-page).
# Needs: rustup target add wasm32-unknown-unknown; cargo install wasm-bindgen-cli (same version as Cargo.lock).
set -e
cd "$(dirname "$0")/.."
out=${1:-target/busybody-page}
cargo build --release --target wasm32-unknown-unknown -p foreplay-busybody --example busybody_page
mkdir -p "$out"
wasm-bindgen --target web --no-typescript --out-dir "$out" "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/examples/busybody_page.wasm"
cp crates/foreplay-busybody/examples/page/site/* "$out/"
ls -la "$out"
