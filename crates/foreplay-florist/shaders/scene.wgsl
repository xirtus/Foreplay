// SPDX-License-Identifier: MPL-2.0
// What every pass of Florist's picture knows.
struct Scene {
    view_proj: mat4x4f,
    inv_view_proj: mat4x4f,
    sun_vp: array<mat4x4f, 3>,  // near, far, and straight from above for the sky
    eye: vec4f,                 // w: width of a pixel one metre away
    sun_dir: vec4f,             // w: time in seconds
    sun: vec4f,                 // w: exposure
    sky: vec4f,                 // w: haze a metre
    horizon: vec4f,             // w: height of the water, or far below everything
    size: vec4f,                // picture in pixels; half widths of the near and far sun map
    map: vec4f,                 // corner x z, metres a cell, cells a side
    brush: vec4f,               // middle x z, radius, 0 hidden 1 paint 2 erase
    mask: vec4f,                // corner x z, metres a cell, cells a side (0: nothing chosen)
    areas: vec4f,               // the same for the areas
};
fn hash2(p: vec2i) -> f32 {
    var h = bitcast<u32>(p.x) * 0x8da6b343u ^ bitcast<u32>(p.y) * 0xd8163841u;
    h ^= h >> 13u; h *= 0x5bd1e995u; h ^= h >> 15u;
    return f32(h & 0xffffffu) / 16777215.0;
}
fn noise2(p: vec2f) -> f32 {
    let c = vec2i(floor(p)); let t = fract(p); let f = t * t * (3.0 - 2.0 * t);
    return mix(mix(hash2(c), hash2(c + vec2i(1, 0)), f.x), mix(hash2(c + vec2i(0, 1)), hash2(c + vec2i(1, 1)), f.x), f.y);
}
fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
