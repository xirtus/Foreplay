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
//! - `src/scene/atmosphere.js` -> [`scene::atmosphere`]
//! - `src/scene/sky.js` -> [`scene::sky`]
//! - `src/scene/noise.js`, `islandHeight.js` -> [`scene::noise`], [`scene::island_height`]
//! - `src/water/shoreMap.js` (+ worker) -> [`water::shore_map`]
//! - `src/water/bakeTextures.js` -> [`water::bake_textures`]
//! - `src/water/rockField.js` -> [`water::rock_field`]
//! - `src/water/CoastalMemory.js` -> [`water::coastal_memory`]
//! - `src/engine/PostFX.js` -> [`engine::post_fx`]
//! - `src/engine/PlanarReflection.js` -> [`engine::planar_reflection`]
//! - `src/engine/frustum.js` -> [`engine::frustum`]
//! - `src/scene/floaterShadow.js` -> [`scene::floater_shadow`]
//! - `src/scene/terrain.js` and its land builders -> [`scene::terrain`]
//! - `src/water/UnderwaterPass.js` -> [`water::underwater_pass`]
//! - `@gelatin/engine/core` `mat4` (subset) -> [`engine::mat4`]
//! - `src/water/waterWgsl.js` -> [`water::water_wgsl`]
//! - `packSharedUniforms` (src/main.js) + `src/water/JetWake.js` -> [`water::water_shared`]
//! - `@gelatin/engine` camera state (`getCameraState`) -> [`engine::mat4::CameraState`] (re-exported as `water::camera_math`)
//! - `src/water/OceanSurface.js` -> [`water::ocean_surface`]
//! - `src/main.js` setup / `registerFrameGraphPasses` / `renderFrame` + Gelatin `mountViewer` frame graph -> [`app::frame`]
//! - `src/scene/composition.js`, `showcaseTour.js`, main.js views (`selectView`, `sceneSun`, `WATER_PRESETS`) -> [`app::views`]

#![allow(missing_debug_implementations)]

pub mod app;
pub mod build; // uw4-live
pub mod engine;
pub mod gpu;
pub mod scene;
pub mod ultra;
pub mod water;
