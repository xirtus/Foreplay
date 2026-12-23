// SPDX-License-Identifier: MPL-2.0
// For the shaders that draw walls and ground: what smoke and fire do to the light on them.
// Bind Drawn::surface() (layout Veil::surface_layout()) as group VEIL_GROUP.

struct VeilBox { origin: vec4f, size: vec4f, sun: vec4f };
struct VeilLamp { at: vec4f, colour: vec4f };
@group(VEIL_GROUP) @binding(0) var<uniform> veil_box: VeilBox;
@group(VEIL_GROUP) @binding(1) var veil_lin: sampler;
@group(VEIL_GROUP) @binding(2) var veil_sun_tex: texture_3d<f32>;
@group(VEIL_GROUP) @binding(3) var<storage, read> veil_lamps: array<VeilLamp>;
@group(VEIL_GROUP) @binding(4) var<storage, read> veil_lamp_count: u32;

/// Share of the sun that gets through the smoke to `q`.
fn veil_sun(q: vec3f) -> f32 {
    let d = select(veil_box.sun.xyz, vec3f(1e-5), abs(veil_box.sun.xyz) < vec3f(1e-5));
    let a = (veil_box.origin.xyz - q) / d; let b = (veil_box.origin.xyz + veil_box.size.xyz - q) / d;
    let lo = min(a, b); let hi = max(a, b);
    let near = max(max(lo.x, max(lo.y, lo.z)), 0.0);
    if (min(hi.x, min(hi.y, hi.z)) <= near) { return 1.0; }
    let u = (q + d * near - veil_box.origin.xyz) / veil_box.size.xyz;
    return exp(-textureSampleLevel(veil_sun_tex, veil_lin, u, 0.0).x);
}
/// Share of the sky light that gets through.
fn veil_sky(q: vec3f) -> f32 {
    let u = (q - veil_box.origin.xyz) / veil_box.size.xyz;
    if (any(u < vec3f(0.0)) || any(u > vec3f(1.0))) { return 1.0; }
    return textureSampleLevel(veil_sun_tex, veil_lin, u, 0.0).y;
}
/// Fire light on a white surface at `q` that faces `n`: multiply by its colour.
fn veil_fire(q: vec3f, n: vec3f) -> vec3f {
    var sum = vec3f(0.0);
    for (var i = 0u; i < min(veil_lamp_count, 256u); i++) {
        let d = veil_lamps[i].at.xyz - q;
        let r2 = dot(d, d);
        // a lamp is a block of flame, so it also lights what is turned away a little
        let c = clamp((dot(n, d) / sqrt(r2 + 1e-4) + 0.15) / 1.15, 0.0, 1.0);
        sum += veil_lamps[i].colour.rgb * c / (r2 + veil_lamps[i].at.w * veil_lamps[i].at.w * 0.25);
    }
    return sum * 0.3183;
}
