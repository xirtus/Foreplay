#!/bin/sh
# Builds Eris's browser pages: the living town, and the first life.
# Usage: scripts/eris_page.sh [folder], by default target/eris-pages.
# Needs: rustup target add wasm32-unknown-unknown; cargo install wasm-bindgen-cli (same version as Cargo.lock).
set -e
cd "$(dirname "$0")/.."
out=${1:-target/eris-pages}
page() {
    mkdir -p "$out/$1"
    wasm-bindgen --target web --no-typescript --out-dir "$out/$1" "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/examples/$2.wasm"
    cp "crates/foreplay-eris/examples/$1/site/"* "$out/$1/"
}
cargo build --release --target wasm32-unknown-unknown -p foreplay-eris --example eris_page --example first_life_page
page page eris_page
page first_life first_life_page
ls -la "$out"/*
