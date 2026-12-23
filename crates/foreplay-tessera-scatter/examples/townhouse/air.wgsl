// SPDX-License-Identifier: MPL-2.0
// Dust in the air: walks each view ray through a box of dust, lit by sun and sky.

struct Air {
    inv: mat4x4f, sun_vp: mat4x4f,
    eye: vec4f,
    lo: vec4f,              // lowest corner, w = extinction of a full texel
    size: vec4f,            // size in metres, w = weight of the second set of noise coordinates
    sun: vec4f, sun_col: vec4f,
};
@group(0) @binding(0) var<uniform> air: Air;
@group(0) @binding(1) var depths: texture_depth_2d;
@group(0) @binding(2) var dust: texture_3d<f32>;
@group(0) @binding(3) var drift_a: texture_3d<f32>;
@group(0) @binding(4) var drift_b: texture_3d<f32>;
@group(0) @binding(5) var noise: texture_3d<f32>;
@group(0) @binding(6) var clamped: sampler;
@group(0) @binding(7) var tiled: sampler;
@group(0) @binding(8) var sun_map: texture_depth_2d;
@group(0) @binding(9) var cmp: sampler_comparison;

@vertex
fn vs_air(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
fn lumps(q: vec3f) -> f32 {
    let a = textureSampleLevel(noise, tiled, q * 0.13, 0.0).r;
    let b = textureSampleLevel(noise, tiled, q * vec3f(0.47, 0.45, 0.49) + 0.37, 0.0).r;
    return a * 0.6 + b * 0.4;
}
@fragment
fn fs_dust(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    SUN = air.sun.xyz; SUN_COL = air.sun_col.xyz; DRIFT = air.sun.w;
    let full = vec2f(textureDimensions(depths));
    let part = full.x / air.eye.w;                    // depth texels for each of ours
    let q = clamp(vec2i(pos.xy * part), vec2i(0), vec2i(full) - 1);
    let d = textureLoad(depths, q, 0);
    let uv = pos.xy * part / full;
    let far4 = air.inv * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, min(d, 0.99999), 1.0);
    let eye = air.eye.xyz;
    let to = far4.xyz / far4.w - eye;
    let dir = normalize(to);
    let hi = air.lo.xyz + air.size.xyz;
    let inv_d = 1.0 / select(dir, vec3f(1e-5), abs(dir) < vec3f(1e-5));
    let a = (air.lo.xyz - eye) * inv_d; let b = (hi - eye) * inv_d;
    let near = max(max(max(min(a.x, b.x), min(a.y, b.y)), min(a.z, b.z)), 0.05);
    var stop = min(min(max(a.x, b.x), max(a.y, b.y)), max(a.z, b.z));
    if (d < 1.0) { stop = min(stop, length(to)); }
    if (stop <= near) { return vec4f(0.0, 0.0, 0.0, 1.0); }
    let pace = 0.26;
    let grain = fract(52.9829189 * fract(dot(pos.xy, vec2f(0.06711056, 0.00583715))));
    let c = dot(dir, normalize(SUN));
    let hg = 0.51 / pow(max(1.49 - 1.4 * c, 1e-3), 1.5);       // one lobe forward
    let phase = 0.62 + 0.38 * min(hg, 3.0);
    let up = sky(vec3f(0.0, 1.0, 0.0)) * 0.42 + sky(normalize(vec3f(0.6, 0.35, 0.5))) * 0.32 + sky(normalize(vec3f(-0.6, 0.35, 0.5))) * 0.2;
    var light = vec3f(0.0); var clear = 1.0;
    var t = near + pace * grain;
    for (var i = 0; i < 150; i = i + 1) {
        if (t > stop || clear < 0.015) { break; }
        let p = eye + dir * t;
        let w = (p - air.lo.xyz) / air.size.xyz;
        let v = textureSampleLevel(dust, clamped, w, 0.0);
        if (v.r < 0.012) { t += pace * 1.6; continue; }
        let step = min(pace, stop - t + 0.02);
        let raw = v.r * v.r * air.lo.w;
        let pa = p + textureSampleLevel(drift_a, clamped, w, 0.0).xyz * 4.0;
        let pb = p + textureSampleLevel(drift_b, clamped, w, 0.0).xyz * 4.0;
        let na = lumps(pa); let nb = lumps(pb);
        // a lump is bright on the side of the sun and shades what is behind it
        let toward = normalize(normalize(SUN) - dir * 0.35) * 0.55;
        let rise = mix(na - lumps(pa + toward), nb - lumps(pb + toward), air.size.w);
        let relief = clamp(1.0 + 2.1 * rise, 0.35, 1.7);
        // the blend of two noises is flatter than one: stretch it back
        let k = air.size.w;
        let n = clamp(0.5 + (mix(na, nb, k) - 0.5) / sqrt(k * k + (1.0 - k) * (1.0 - k)), 0.0, 1.0);
        // thin dust frays, thick dust only gets lumps
        let cut = (1.0 - n) * (0.10 + 1.05 * sqrt(min(raw, 2.0)));
        let rho = max(raw - cut, 0.0) * (0.6 + 1.4 * n) + raw * 0.05;
        let s = exp(-rho * step);
        var lit = 1.0;
        let h = air.sun_vp * vec4f(p, 1.0);
        if (max(abs(h.x), abs(h.y)) < 1.0) { lit = textureSampleCompareLevel(sun_map, cmp, h.xy * vec2f(0.5, -0.5) + 0.5, h.z); }
        // hollows between lumps get less light
        let hollow = mix(1.0, 0.28 + 1.05 * n, min(raw * 0.9, 1.0));
        let tone = mix(vec3f(0.74, 0.69, 0.62), vec3f(0.62, 0.45, 0.36), v.a * 0.75);
        let sun = SUN_COL * (lit * (v.g * phase * 0.62 * relief + 0.10 * sqrt(v.g)));
        let glow = (up * v.b + vec3f(0.22, 0.17, 0.13)) * 0.62 * mix(1.0, relief, 0.45);
        light += clear * (1.0 - s) * tone * hollow * (sun + glow);
        clear *= s;
        t += pace;
    }
    return vec4f(light, clear);
}
