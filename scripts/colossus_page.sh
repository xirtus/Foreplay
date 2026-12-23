#!/bin/sh
# Builds the giant's browser page into the folder given (default target/colossus-page).
# Needs: rustup target add wasm32-unknown-unknown; cargo install wasm-bindgen-cli (same version as Cargo.lock).
set -e
cd "$(dirname "$0")/.."
out=${1:-target/colossus-page}
RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-unknown-unknown -p foreplay-colossus --features live --example colossus_page
mkdir -p "$out"
wasm-bindgen --target web --no-typescript --out-dir "$out" "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/examples/colossus_page.wasm"
cp crates/foreplay-colossus/examples/page/site/* "$out/"
ls -la "$out"
