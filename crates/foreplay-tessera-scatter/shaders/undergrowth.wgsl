// SPDX-License-Identifier: MPL-2.0
// Tessera scatter: what the meshes of `undergrowth` are made of. Goes after scatter.wgsl.

fn h1(x: u32) -> f32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return f32((h >> 22u) ^ h) / 4294967295.0;
}
fn h3(p: vec3i) -> f32 {
    var h = bitcast<u32>(p.x) * 0x8da6b343u ^ bitcast<u32>(p.y) * 0xd8163841u ^ bitcast<u32>(p.z) * 0xcb1ab31fu;
    h ^= h >> 13u; h *= 0x5bd1e995u; h ^= h >> 15u;
    return f32(h & 0xffffffu) / 16777215.0;
}
fn vnoise3(p: vec3f) -> f32 {
    let c = vec3i(floor(p)); let t = fract(p); let f = t * t * (3.0 - 2.0 * t);
    let a = mix(mix(h3(c), h3(c + vec3i(1, 0, 0)), f.x), mix(h3(c + vec3i(0, 1, 0)), h3(c + vec3i(1, 1, 0)), f.x), f.y);
    let b = mix(mix(h3(c + vec3i(0, 0, 1)), h3(c + vec3i(1, 0, 1)), f.x), mix(h3(c + vec3i(0, 1, 1)), h3(c + vec3i(1, 1, 1)), f.x), f.y);
    return mix(a, b, f.z);
}
fn fbm3(p: vec3f) -> f32 {
    return 0.5 * vnoise3(p) + 0.25 * vnoise3(p * 2.03 + 11.0) + 0.15 * vnoise3(p * 4.1 + 5.0) + 0.1 * vnoise3(p * 8.3 + 2.0);
}

fn moss_colour(tone: f32, tip: f32, r: f32) -> vec3f {
    let deep = mix(vec3f(0.012, 0.030, 0.006), vec3f(0.022, 0.040, 0.006), tone);
    let bright = mix(vec3f(0.085, 0.170, 0.016), vec3f(0.215, 0.250, 0.022), tone);
    return mix(deep, bright, tip * tip) * (0.75 + 0.5 * r);
}

// rgb = albedo (linear), a = ambient occlusion.
fn undergrowth_colour(s: ScatterSurface) -> vec4f {
    let r = h1(s.seed);
    let area = vnoise3(s.world_pos * 1.7 + 3.0);
    switch s.material {
        case 1u: { return vec4f(moss_colour(clamp(area * 1.3 - 0.1 + (r - 0.5) * 0.35, 0.0, 1.0), s.aux, r), 0.12 + 0.88 * s.aux * s.aux); }
        case 2u: {                                             // fallen leaves, russet to straw
            var c = mix(vec3f(0.30, 0.095, 0.022), vec3f(0.44, 0.235, 0.060), smoothstep(0.2, 0.8, r));
            c = mix(c, vec3f(0.55, 0.36, 0.05), smoothstep(0.86, 0.94, s.a));
            c = mix(c, vec3f(0.095, 0.050, 0.026), smoothstep(0.55, 0.0, s.a) * 0.85);
            let across = abs(s.uv.x - 0.5) * 2.0;
            let mid = smoothstep(0.07, 0.02, across);
            let ribs = smoothstep(0.30, 0.0, abs(fract(s.uv.y * 9.0 - across * 1.6) - 0.5)) * 0.25;
            let spots = smoothstep(0.62, 0.78, vnoise3(s.local_pos * 260.0 + r * 50.0));
            c = c * (1.0 - ribs) * (1.0 - 0.55 * spots) + mid * vec3f(0.10, 0.06, 0.02);
            return vec4f(c * (0.8 + 0.4 * vnoise3(s.local_pos * 90.0)), 0.75);
        }
        case 5u: {                                             // ferns
            let rib = 1.0 - 0.35 * smoothstep(0.18, 0.0, abs(s.uv.x - 0.5));
            let c = mix(vec3f(0.045, 0.115, 0.014), vec3f(0.130, 0.215, 0.026), s.aux) * mix(0.8, 1.25, r);
            return vec4f(mix(c, vec3f(0.33, 0.22, 0.045), smoothstep(0.90, 1.0, s.a) * 0.8) * rib, 0.35 + 0.65 * s.aux);
        }
        case 6u: {                                             // wood sorrel
            let rib = 1.0 + 0.45 * smoothstep(0.07, 0.0, abs(s.uv.x - 0.5));
            return vec4f(mix(vec3f(0.075, 0.185, 0.022), vec3f(0.150, 0.270, 0.036), r) * rib, 0.3 + 0.7 * s.aux);
        }
        case 7u: { return vec4f(mix(vec3f(0.045, 0.085, 0.012), vec3f(0.180, 0.260, 0.045), s.aux) * (0.75 + 0.5 * r), 0.25 + 0.75 * s.aux); }
        case 8u: {                                             // mushrooms
            if (s.aux < 0.95) { return vec4f(mix(vec3f(0.30, 0.17, 0.07), vec3f(0.62, 0.47, 0.27), s.aux), 0.6); }
            let t = clamp(s.aux - 1.05, 0.0, 1.0);
            return vec4f(mix(vec3f(0.86, 0.42, 0.09), vec3f(0.72, 0.14, 0.018), smoothstep(0.05, 0.8, t)), 0.95);
        }
        case 9u: { return vec4f(vec3f(0.115, 0.075, 0.048) * (0.6 + 0.8 * vnoise3(s.local_pos * vec3f(600.0, 600.0, 90.0))), s.aux); }
        default: { return vec4f(mix(vec3f(0.050, 0.120, 0.016), vec3f(0.170, 0.235, 0.028), s.a), 0.9); }
    }
}
