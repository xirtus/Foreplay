//! Port of `src/water/waterWgsl.js`: the `WaterShared` uniform block size and
//! the shared WGSL library. Every string is the exact upstream text, written to
//! `shaders/water_*.wgsl` by `tools/extract-shaders.mjs` (with the generator's
//! two-line header comment in front, which is harmless when concatenated).
//!
//! Layout of `WaterShared` (float offsets, vec4-aligned, 532 floats = 2128 bytes):
//! see [`crate::water::water_shared`] for the typed packer.

/// `WAKE_OFFSET` (JetWake.js): first float of the jet-ski wake block.
pub const WAKE_OFFSET: usize = 260;
/// `TRACK_SEGMENTS` (JetWake.js).
pub const TRACK_SEGMENTS: usize = 32;
/// `SPRAY_HZ` (JetWake.js).
pub const SPRAY_HZ: usize = 16;
/// `WAKE_FLOATS` (JetWake.js): jet + track[33] + nozzle[17] + attitude[17] vec4s.
pub const WAKE_FLOATS: usize = 4 * (1 + TRACK_SEGMENTS + 1 + 2 * (SPRAY_HZ + 1));
/// `WATER_SHARED_FLOATS`.
pub const WATER_SHARED_FLOATS: usize = WAKE_OFFSET + WAKE_FLOATS;
/// `WATER_SHARED_BYTES`.
pub const WATER_SHARED_BYTES: usize = WATER_SHARED_FLOATS * 4;

/// `LIT_WATER_WGSL`: Gelatin `LIGHTING_HELPERS_WGSL` + the `WaterShared` struct and helpers.
pub const LIT_WATER_WGSL: &str = include_str!("../../shaders/water_lit.wgsl");
/// `WATER_UNIFORMS_WGSL`: PI/TWO_PI + the `WaterShared` struct and helpers (no lighting).
pub const WATER_UNIFORMS_WGSL: &str = include_str!("../../shaders/water_uniforms.wgsl");
/// `SHORE_FUNCS_WGSL`. Caller declares `u_w`, `shoreTex`, `travelTex`, `surfTex`, `linClampSmp`.
pub const SHORE_FUNCS_WGSL: &str = include_str!("../../shaders/water_shore_funcs.wgsl");
/// `SWASH_FUNCS_WGSL`.
pub const SWASH_FUNCS_WGSL: &str = include_str!("../../shaders/water_swash_funcs.wgsl");
/// `SHORE_WAVES_WGSL` (also part of `WATER_FUNCS_WGSL`; used alone by the coastal history sim).
pub const SHORE_WAVES_WGSL: &str = include_str!("../../shaders/water_shore_waves.wgsl");
/// `ROCK_PATHS_WGSL` (also part of `WATER_FUNCS_WGSL`).
pub const ROCK_PATHS_WGSL: &str = include_str!("../../shaders/water_rock_paths.wgsl");
/// `WATER_FUNCS_WGSL`: displacement, jet wake, shore waves, rock paths, boundary waves.
/// Caller declares `dispArray`, `linRepSmp`, `rockField` and `SHORE_FUNCS_WGSL`.
pub const WATER_FUNCS_WGSL: &str = include_str!("../../shaders/water_funcs.wgsl");
/// `CAUSTICS_SAMPLE_WGSL`. Caller declares `causticsNearTex`, `causticsDeepTex`, `linRepSmp`.
pub const CAUSTICS_SAMPLE_WGSL: &str = include_str!("../../shaders/water_caustics_sample.wgsl");
/// `SHADOW_SAMPLING_WGSL`. Caller declares `sunShadowTex`, `floatShadowTex`, `cmpSmp`.
pub const SHADOW_SAMPLING_WGSL: &str = include_str!("../../shaders/water_shadow_sampling.wgsl");
/// `OCEAN_SURFACE_WGSL` (OceanSurface.js), fully composed, including `coastalSampleWGSL(14)`.
pub const OCEAN_SURFACE_WGSL: &str = include_str!("../../shaders/ocean_surface.wgsl");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_block_size_matches_upstream() {
        // WATER_SHARED_BYTES from node: 2128.
        assert_eq!(WAKE_FLOATS, 272);
        assert_eq!(WATER_SHARED_FLOATS, 532);
        assert_eq!(WATER_SHARED_BYTES, 2128);
    }
}
