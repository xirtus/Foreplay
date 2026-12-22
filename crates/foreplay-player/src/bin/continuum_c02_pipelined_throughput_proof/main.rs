// SPDX-License-Identifier: MPL-2.0
//! `continuum_c02_pipelined_throughput_proof`: a Metal-only proof. The proof itself is in `macos.rs`; on other
//! platforms this binary still builds and exits with a clear message instead of
//! failing the whole workspace build with "main not found".
#![recursion_limit = "256"]

#[cfg(target_os = "macos")]
mod macos;

#[cfg(target_os = "macos")]
fn main() {
    macos::main();
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("continuum_c02_pipelined_throughput_proof measures Metal command buffers and runs only on macOS");
    std::process::exit(2);
}
