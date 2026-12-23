// SPDX-License-Identifier: MPL-2.0
// Knotted carpets baked from Matsynth, one page each (carpet.rs). A cloth piece with tint
// 100 + k is carpet k; its uv is metres on the rug as slab() lays it, u across, v along the warp
// from the foot. RUG_SIZE (written by carpet.rs in front of this file) is each page's rug in metres.
@group(3) @binding(4) var rug_pages: texture_2d_array<f32>;
@group(3) @binding(5) var rug_smooth: sampler;

// The page texel at uv, `px` metres to the screen pixel.
fn carpet_texel(rug: u32, uv: vec2f, px: f32) -> vec4f {
    let size = RUG_SIZE[min(rug, arrayLength_rugs() - 1u)];
    let texel = max(size.x, size.y) / f32(textureDimensions(rug_pages).x);
    let level = max(log2(max(px / texel, 1.0)) - 0.5, 0.0);
    return textureSampleLevel(rug_pages, rug_smooth, clamp(uv / size, vec2f(0.0), vec2f(1.0)), i32(rug), level);
}

fn arrayLength_rugs() -> u32 { return u32(textureNumLayers(rug_pages)); }

// Linear colour of the wool at uv, sharp: for the pile's tufts, which look from their foot.
fn carpet_dye(rug: u32, uv: vec2f) -> vec3f { return carpet_texel(rug, uv, 0.0).rgb; }

// 1 on wool, 0 between the threads of the fringe and past the edge.
fn carpet_cover(rug: u32, uv: vec2f) -> f32 { return carpet_texel(rug, uv, 0.0).a; }
