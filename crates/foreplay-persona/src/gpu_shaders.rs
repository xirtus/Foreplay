// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! WGSL ports of Persona's face shading, for the GPU renderer.
//!
//! [`PERSONA_FACE_WGSL`] is a function library (no entry points): skin
//! relief, albedo, cavity and roughness, the shared skin lighting, the eye
//! with cornea refraction, the mouth interior, hair fibres, the head atlas
//! projection and the tone map. Renderers prepend it to their own stages.
//! `tests/gpu_parity.rs` checks every function against the CPU reference on
//! a GPU (any Vulkan/Metal/DX12 adapter, including software Vulkan).

#![forbid(unsafe_code)]

/// The face shading library (see the module docs).
pub const PERSONA_FACE_WGSL: &str = include_str!("shaders/persona_face.wgsl");

/// Floats per light in a packed `Lights` uniform: dir.xyz, vis_sharp,
/// colour.rgb, vis_wide.
pub const LIGHT_FLOATS: usize = 8;

/// Packs lights (direction toward the light, colour, sharp and wide shadow
/// visibility) into the WGSL `Lights` layout: 4 lights then the count
/// (padded to 16 bytes).
#[must_use]
pub fn pack_lights(lights: &[([f32; 3], [f32; 3], f32, f32)]) -> Vec<f32> {
    let mut out = vec![0.0_f32; 4 * LIGHT_FLOATS + 4];
    for (i, (dir, colour, sharp, wide)) in lights.iter().take(4).enumerate() {
        let o = i * LIGHT_FLOATS;
        out[o..o + 3].copy_from_slice(dir);
        out[o + 3] = *sharp;
        out[o + 4..o + 7].copy_from_slice(colour);
        out[o + 7] = *wide;
    }
    out[4 * LIGHT_FLOATS] = f32::from_bits(lights.len().min(4) as u32);
    out
}
