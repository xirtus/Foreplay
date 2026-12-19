//! Rust port of **Ultra Water**, the Gelatin WebGPU island showcase
//! (<https://github.com/IanCadle/gelatin-ultra-water-native>, MIT, (c) 2026 Humpalumps,
//! built on Gelatin, MIT, (c) 2026 Ian Cadle).
//!
//! The port is faithful first: WGSL is taken from the running JS (see
//! `tools/extract-shaders.mjs`), host code is translated module by module and
//! every view is judged against the live demo. Once it matches, the better
//! pieces move into Neptune (Foreplay's water system).
//!
//! Module map (JS -> Rust):
//! - `src/engine/mipgen.js` -> [`gpu::mipgen`]
//! - `src/water/OceanSim.js` -> [`water::ocean_sim`]
//! - `src/water/waterWgsl.js` -> [`water::water_wgsl`]
//! - `packSharedUniforms` (src/main.js) + `src/water/JetWake.js` -> [`water::water_shared`]
//! - `@gelatin/engine` `mat4` (reversed-Z camera maths) -> [`water::camera_math`]
//! - `src/water/OceanSurface.js` -> [`water::ocean_surface`]

#![allow(missing_debug_implementations)]

pub mod gpu;
pub mod water;
