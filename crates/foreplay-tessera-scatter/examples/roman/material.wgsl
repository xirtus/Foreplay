// SPDX-License-Identifier: MPL-2.0
// What the Roman buildings and their grounds are made of, and their light: sun with soft shadows, sky light with real
// shadows from SKY_VIEWS directions, light off the ground, and reflections.

struct Env {
    sun_vp: mat4x4f,
    sky_vp: array<mat4x4f, SKY_VIEWS>,
    sky_dir: array<vec4f, SKY_VIEWS>,
    streaks: array<vec4f, 64>,
    misc: vec4f,            // streak count, sun penumbra (uv), sun offset (m)
    sun: vec4f,
    sun_col: vec4f,
};
// streaks[0]: light inside a room, haze per metre, 1 = inside; from [1] on: bright spots that light the
// room, with their strength
@group(3) @binding(0) var<uniform> env: Env;
@group(3) @binding(1) var sun_map: texture_depth_2d;
@group(3) @binding(2) var sky_maps: texture_depth_2d_array;
@group(3) @binding(3) var cmp: sampler_comparison;

struct GBufferOut { @location(0) color: vec4f, @location(1) nrm: vec4f };

fn h1(x: u32) -> f32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return f32((h >> 22u) ^ h) / 4294967295.0;
}
struct Look { albedo: vec3f, rough: f32, f0: f32, metal: f32, occ: f32, n: vec3f, glow: vec3f, mirror: f32 };

fn bump(p: vec3f, n: vec3f, freq: f32, amount: f32) -> vec3f {
    let e = 0.35;
    let q = p * freq;
    let c = vnoise(q);
    let g = vec3f(vnoise(q + vec3f(e, 0.0, 0.0)) - c, vnoise(q + vec3f(0.0, e, 0.0)) - c, vnoise(q + vec3f(0.0, 0.0, e)) - c) / e;
    return normalize(n - (g - n * dot(g, n)) * amount);
}

// what a pane or water sees: sky, a line of trees, lawn
fn outside(d: vec3f) -> vec3f {
    let c = sky(d);
    let along = atan2(d.x, d.z) * 9.0;
    let top = 0.13 + 0.09 * fbm3(vec3f(along, 0.0, 1.0)) + 0.03 * vnoise(vec3f(along * 6.0, 2.0, 1.0));
    let leaf = vec3f(0.055, 0.075, 0.030) * (0.6 + 0.8 * vnoise(vec3f(along * 9.0, d.y * 60.0, 3.0)));
    var o = mix(c, leaf, smoothstep(top + 0.012, top - 0.012, d.y));
    return mix(o, vec3f(0.12, 0.15, 0.055), smoothstep(0.02, -0.02, d.y));
}

// warm porous stone: beds, pits, soot where rain does not reach (see `soot`)
fn travertine(s: ScatterSurface, o0: Look, w: vec3f, n0: vec3f, dist: f32) -> Look {
    var o = o0;
    let r = h1(s.seed); let r2 = h1(s.seed + 3u);
    var c = mix(vec3f(0.300, 0.236, 0.162), vec3f(0.465, 0.378, 0.268), r * 0.6 + 0.4 * r2);
    c = mix(c, vec3f(0.47, 0.30, 0.17), smoothstep(0.80, 1.0, r2) * 0.5);
    let bed = vnoise(vec3f(w.x * 0.7, w.y * 9.0 + 2.0 * vnoise(w * 0.9) + r * 30.0, w.z * 0.7));
    c *= 0.86 + 0.26 * bed;
    c *= 0.74 + 0.48 * fbm3(w * 1.3 + r * 5.0);
    c = mix(c, vec3f(0.45, 0.27, 0.145), smoothstep(0.50, 0.75, fbm3(w * vec3f(0.35, 0.16, 0.35) + 11.0)) * 0.45);
    c = mix(c, vec3f(0.20, 0.175, 0.14), smoothstep(0.42, 0.68, fbm3(w * vec3f(0.22, 0.08, 0.22) + 27.0)) * 0.58 * (1.0 - abs(n0.y)));
    // rain runs
    let run = vnoise(vec3f(w.x * 2.6, w.y * 0.16, w.z * 2.6)) * 0.6 + 0.4 * vnoise(vec3f(w.x * 7.0, w.y * 0.35, w.z * 7.0));
    c *= 1.0 - 0.55 * smoothstep(0.50, 0.78, run) * (1.0 - abs(n0.y));
    c = mix(c, vec3f(0.23, 0.215, 0.165), smoothstep(0.6, 1.0, n0.y) * smoothstep(0.30, 0.6, fbm3(w * 0.9 + 2.0)) * 0.75);
    c = mix(c, vec3f(0.10, 0.088, 0.072), smoothstep(0.1, -0.7, n0.y) * 0.55);
    // pits lie along the beds
    let q = w * vec3f(7.0, 26.0, 7.0);
    let near = smoothstep(60.0, 12.0, dist);
    let pit = smoothstep(0.66, 0.76, vnoise(q)) * smoothstep(0.35, 0.6, vnoise(w * vec3f(1.3, 5.0, 1.3) + 4.0));
    c *= 1.0 - 0.55 * pit * near;
    // clamp holes the scrap hunters left
    let hole = smoothstep(0.80, 0.87, vnoise(w * 4.6 + 31.0)) * (1.0 - abs(n0.y));
    c *= 1.0 - 0.50 * hole * step(s.a, 0.5);
    o.albedo = c; o.rough = 0.88;
    o.n = bump(w, n0, 9.0, 0.16 * smoothstep(90.0, 10.0, dist));
    return o;
}

// a: 0 white, 1 yellow, 2 porphyry, 3 grey granite, 4 white with purple veins, 5 aged white outside, 6 pink granite
fn marble(s: ScatterSurface, o0: Look, w: vec3f, n0: vec3f, dist: f32) -> Look {
    var o = o0;
    let r = h1(s.seed);
    let q = w + 3.0 * vec3f(vnoise(w * 0.7 + r * 9.0), vnoise(w * 0.7 + 5.0 + r * 9.0), vnoise(w * 0.7 + 9.0));
    let vein = smoothstep(0.045, 0.0, abs(vnoise(q * vec3f(1.6, 2.6, 1.6) + r * 40.0) - 0.5)) * smoothstep(0.35, 0.6, vnoise(w * 0.9 + 7.0));
    let fine = fbm3(w * 2.4 + r * 11.0);
    var c = vec3f(0.60, 0.565, 0.49) * (0.86 + 0.24 * fine) * (1.0 - 0.20 * vein);
    o.rough = 0.28;
    if (s.a > 0.5) { c = mix(vec3f(0.53, 0.36, 0.155), vec3f(0.62, 0.48, 0.265), fine) * (1.0 - 0.35 * vein); }
    if (s.a > 1.5) { c = mix(vec3f(0.165, 0.045, 0.045), vec3f(0.24, 0.085, 0.075), fine); c = mix(c, vec3f(0.42, 0.30, 0.27), smoothstep(0.76, 0.82, vnoise(w * 55.0)) * smoothstep(20.0, 4.0, dist)); }
    if (s.a > 2.5) { c = mix(vec3f(0.24, 0.25, 0.255), vec3f(0.36, 0.365, 0.36), fine); c *= 0.8 + 0.4 * vnoise(w * 40.0); }
    if (s.a > 3.5) { c = mix(vec3f(0.60, 0.55, 0.47), vec3f(0.34, 0.19, 0.20), smoothstep(0.45, 0.72, fbm3(q * 3.1)) * 0.60); }
    if (s.a > 4.5) {
        c = mix(vec3f(0.50, 0.44, 0.345), vec3f(0.66, 0.605, 0.51), r) * (0.78 + 0.42 * fine);
        let run = vnoise(vec3f(w.x * 4.0, w.y * 0.35, w.z * 4.0));
        c *= 1.0 - 0.40 * smoothstep(0.55, 0.82, run) * (1.0 - abs(n0.y));
        c = mix(c, vec3f(0.13, 0.12, 0.10), smoothstep(0.1, -0.7, n0.y) * 0.45);
        c = mix(c, vec3f(0.26, 0.245, 0.20), smoothstep(0.7, 1.0, n0.y) * 0.5);
        o.rough = 0.75;
        o.n = bump(w, n0, 14.0, 0.06 * smoothstep(60.0, 8.0, dist));
    }
    if (s.a > 5.5) { c = mix(vec3f(0.33, 0.255, 0.22), vec3f(0.46, 0.38, 0.33), fine) * (0.75 + 0.5 * vnoise(w * 34.0)); o.rough = 0.6; }
    o.albedo = c;
    return o;
}

// aux: 0 skin, 1 hair, 2 top, 3 trousers, 4 shoes
fn cloth(s: ScatterSurface) -> vec3f {
    let r = h1(s.seed + 17u); let k = u32(s.aux + 0.5);
    if (k == 0u) { return mix(vec3f(0.10, 0.050, 0.030), vec3f(0.55, 0.33, 0.23), r); }
    if (k == 1u) { return mix(vec3f(0.01), vec3f(0.35, 0.22, 0.06), step(0.7, r)); }
    if (k == 4u) { return vec3f(0.55); }
    let h = select(h1(s.seed + 5u), 0.55 + 0.15 * h1(s.seed + 9u), k == 3u);
    let c = clamp(abs(fract(vec3f(h) + vec3f(0.0, 0.6667, 0.3333)) * 6.0 - 3.0) - 1.0, vec3f(0.0), vec3f(1.0));
    return select(mix(vec3f(0.75), c * 0.75 + 0.02, step(0.25, r)), c * 0.12 + 0.02, k == 3u);
}

// a: 0 forum, 1 rocky valley, 2 town square
fn earth(s: ScatterSurface, o0: Look, w: vec3f, n0: vec3f, dist: f32) -> Look {
    var o = o0;
    o.rough = 0.95;
    let fine = mix(1.0, 0.60 + 0.8 * vnoise(w * vec3f(31.0, 3.0, 31.0)), smoothstep(70.0, 10.0, dist));
    var g = mix(vec3f(0.27, 0.215, 0.145), vec3f(0.37, 0.305, 0.215), fbm3(w * 0.35)) * (0.7 + 0.55 * fbm3(w * 2.7)) * fine;
    var t = mix(vec3f(0.180, 0.170, 0.062), vec3f(0.285, 0.235, 0.110), fbm3(w * 0.4 + 3.0)) * (0.62 + 0.76 * fbm3(w * 5.0)) * fine;
    if (s.a < 0.5) {
        // dark basalt road round the building, dusty at the edges
        let far = (length(vec2f(w.x / 94.0, w.z / 78.0)) - 1.0) * 80.0;
        let lawn = smoothstep(0.42, 0.50, noise2(w)) * smoothstep(9.0, 14.0, far);
        let cell = w.xz / vec2f(1.05, 0.75);
        let id = floor(cell + vec2f(0.5 * floor(cell.y), 0.0));
        let f = abs(fract(cell + vec2f(0.5 * floor(cell.y), 0.0)) - 0.5);
        let joint = smoothstep(0.42, 0.485, max(f.x, f.y));
        var b = mix(vec3f(0.20, 0.19, 0.175), vec3f(0.34, 0.32, 0.285), h3(vec3i(vec2i(id), 4))) * (0.75 + 0.5 * fbm3(w * 1.9));
        b = mix(b, g * 0.75, joint * smoothstep(90.0, 20.0, dist));
        g = mix(g, b, smoothstep(0.62, 0.42, fbm3(w * 0.22 + 40.0)) * smoothstep(34.0, 20.0, far));
        o.albedo = mix(g, t, lawn);
        if (w.y < -2.0) { o.albedo = g * 0.75; }
        o.n = bump(w, n0, 5.0, 0.30 * smoothstep(90.0, 10.0, dist));
        return o;
    }
    if (s.a > 1.5) {
        // setts in lines
        let cell = w.xz / 0.13;
        let sh = cell + vec2f(0.5 * floor(cell.y), 0.0);
        let f = abs(fract(sh) - 0.5);
        let near = smoothstep(26.0, 7.0, dist);
        var b = mix(vec3f(0.115, 0.11, 0.105), vec3f(0.215, 0.205, 0.19), mix(0.5, h3(vec3i(vec2i(floor(sh)), 4)), near)) * (0.72 + 0.55 * fbm3(w * 0.8));
        b = mix(b, vec3f(0.10, 0.09, 0.075), smoothstep(0.36, 0.47, max(f.x, f.y)) * near);
        o.albedo = b * 1.25; o.rough = 0.62;
        o.n = bump(w, n0, 7.0, 0.22 * near);
        return o;
    }
    // valley of white limestone, scrub and gravel
    let steep = smoothstep(0.93, 0.76, n0.y);
    var k = mix(vec3f(0.42, 0.385, 0.32), vec3f(0.56, 0.52, 0.435), fbm3(w * 0.45));
    let bed = vnoise(vec3f(w.x * 0.16, w.y * 2.6 + 1.5 * vnoise(w * 0.5), w.z * 0.16));
    k *= 1.0 - steep * 0.45 * smoothstep(0.50, 0.80, bed);
    k *= 0.66 + 0.65 * fbm3(w * vec3f(3.0, 5.0, 3.0));
    k = mix(k, vec3f(0.24, 0.235, 0.21), smoothstep(0.50, 0.70, fbm3(w * 0.6 + 14.0)) * 0.55);
    let turf = (1.0 - steep) * smoothstep(0.38, 0.50, fbm3(w * 0.16 + 30.0)) * smoothstep(1.2, 3.0, w.y);
    o.albedo = mix(k, t * 0.9, turf * 0.9);
    // wet line at the river
    o.albedo *= mix(0.45, 1.0, smoothstep(0.05, 0.50, w.y));
    o.n = bump(w, n0, 1.3, 0.55 * smoothstep(260.0, 30.0, dist));
    o.n = bump(w, o.n, 5.5, 0.50 * smoothstep(110.0, 15.0, dist));
    return o;
}
// the same patches as ground.rs draws its lawns in, near enough
fn noise2(w: vec3f) -> f32 { return fbm3(vec3f(w.x * 0.05 + 3.0, 0.0, w.z * 0.05)); }

fn look(s: ScatterSurface, n0: vec3f, v: vec3f, dist: f32) -> Look {
    let w = s.world_pos;
    let r = h1(s.seed); let r2 = h1(s.seed + 3u); let r3 = h1(s.seed + 7u);
    let near = smoothstep(30.0, 6.0, dist);
    var o = Look(vec3f(0.4), 0.8, 0.04, 0.0, 1.0, n0, vec3f(0.0), 0.0);
    switch s.material {
        case 2u: {                                             // basalt slabs, polished by wheels
            let c = mix(vec3f(0.105, 0.100, 0.095), vec3f(0.20, 0.19, 0.175), r) * (0.70 + 0.6 * fbm3(w * 3.0));
            o.albedo = mix(c, vec3f(0.27, 0.22, 0.155), smoothstep(0.42, 0.70, fbm3(w * 0.9 + 4.0)) * 0.65); o.rough = 0.55;
            o.n = bump(w, n0, 6.0, 0.18 * near);
        }
        case 8u: {                                             // lead
            o.albedo = mix(vec3f(0.16, 0.17, 0.18), vec3f(0.26, 0.27, 0.28), fbm3(w * 2.0)) * (0.92 + 0.16 * r); o.rough = 0.5; o.f0 = 0.08;
        }
        case 9u: { o.albedo = vec3f(0.55, 0.36, 0.14); o.rough = 0.3; o.metal = 1.0; }
        case 10u: {                                            // terracotta
            var c = mix(vec3f(0.33, 0.135, 0.065), vec3f(0.44, 0.23, 0.13), r);
            c *= 0.75 + 0.45 * fbm3(w * 3.0);
            c = mix(c, vec3f(0.16, 0.14, 0.09), smoothstep(0.5, 0.75, fbm3(w * 1.3 + 4.0)) * 0.5);
            o.albedo = c; o.rough = 0.85;
        }
        case 11u: {                                            // light paving
            var c = mix(vec3f(0.40, 0.375, 0.325), vec3f(0.52, 0.49, 0.43), r);
            c *= 0.80 + 0.36 * fbm3(w * 2.2);
            c *= mix(1.0, 0.86 + 0.28 * vnoise(w * 70.0), near);
            o.albedo = c * (1.0 - 0.15 * s.aux); o.rough = 0.8;
        }
        case 17u: {                                            // leaves; a: 0 broad tree, 1 dark shrub, 2 box hedge, 3 olive and dry scrub
            var c = mix(vec3f(0.050, 0.088, 0.018), vec3f(0.115, 0.150, 0.034), r);
            if (s.a > 0.5) { c = mix(vec3f(0.026, 0.056, 0.016), vec3f(0.055, 0.090, 0.024), r); }
            if (s.a > 1.5) { c = mix(vec3f(0.055, 0.092, 0.020), vec3f(0.085, 0.125, 0.032), r); }
            if (s.a > 2.5) { c = mix(vec3f(0.115, 0.125, 0.066), vec3f(0.21, 0.185, 0.095), r); }
            c *= 0.65 + 0.7 * vnoise(s.local_pos * 9.0 + r * 40.0);
            o.albedo = c * (0.55 + 0.45 * smoothstep(0.5, 1.0, s.aux)); o.rough = 0.5; o.f0 = 0.03;
            o.occ = 0.35 + 0.65 * smoothstep(0.45, 1.0, s.aux);
        }
        case 18u: {                                            // dry summer grass
            var c = mix(vec3f(0.150, 0.150, 0.052), vec3f(0.260, 0.220, 0.095), smoothstep(0.35, 0.65, fbm3(w * 0.5 + 3.0)));
            c *= (0.60 + 0.65 * s.aux) * (0.80 + 0.4 * r);
            o.albedo = c; o.rough = 0.6; o.occ = 0.6 + 0.4 * s.aux;
        }
        case 19u: { o = earth(s, o, w, n0, dist); }
        case 20u: { o = travertine(s, o, w, n0, dist); }
        case 30u: {                                            // Roman brick: thin, wide joints, patched
            var c = mix(vec3f(0.275, 0.150, 0.092), vec3f(0.315, 0.185, 0.118), r);
            c = mix(c, vec3f(0.36, 0.265, 0.17), smoothstep(0.42, 0.72, fbm3(w * 0.5 + 17.0)) * 0.7);
            c *= 0.72 + 0.5 * fbm3(w * 2.3 + r * 5.0);
            let row = w.y / 0.062;
            let along = dot(w, normalize(vec3f(n0.z, 0.0, -n0.x) + vec3f(1e-4, 0.0, 0.0))) / 0.27 + 0.5 * floor(row);
            let clear = smoothstep(46.0, 14.0, dist) * (1.0 - abs(n0.y));
            let j = max(smoothstep(0.30, 0.42, abs(fract(row) - 0.5)), smoothstep(0.44, 0.48, abs(fract(along) - 0.5)));
            c *= mix(1.0, 0.72 + 0.6 * h3(vec3i(i32(floor(along)), i32(floor(row)), 3)), clear);
            c = mix(c, vec3f(0.44, 0.37, 0.28), j * 0.62 * clear);
            if (s.a > 0.5) { c *= 0.80; }
            // rows of bigger tiles bind the core
            c *= 1.0 - 0.16 * smoothstep(0.40, 0.47, abs(fract(w.y / 1.45) - 0.5)) * (1.0 - abs(n0.y));
            c = mix(c, vec3f(0.16, 0.135, 0.10), smoothstep(0.45, 0.80, fbm3(w * vec3f(1.6, 0.3, 1.6) + 5.0)) * 0.50);
            c = mix(c, vec3f(0.27, 0.25, 0.16), smoothstep(0.7, 1.0, n0.y) * 0.6);
            o.albedo = c; o.rough = 0.92;
            o.n = bump(w, n0, 7.0, 0.22 * smoothstep(120.0, 10.0, dist));
        }
        case 31u: {                                            // concrete and rubble core
            var c = mix(vec3f(0.225, 0.170, 0.115), vec3f(0.35, 0.275, 0.190), fbm3(w * 0.7 + r * 3.0));
            c *= 0.62 + 0.75 * fbm3(w * 3.1);
            c = mix(c, vec3f(0.42, 0.21, 0.12), smoothstep(0.62, 0.70, vnoise(w * vec3f(5.0, 9.0, 5.0))) * 0.45);
            c = mix(c, vec3f(0.25, 0.24, 0.14), smoothstep(0.7, 1.0, n0.y) * smoothstep(0.35, 0.6, fbm3(w * 0.8 + 9.0)) * 0.7);
            if (s.a > 2.5) { c = vec3f(0.50, 0.46, 0.39) * (0.72 + 0.42 * fbm3(w * vec3f(0.9, 0.5, 0.9))) * (0.94 + 0.12 * r); }
            o.albedo = c; o.rough = 0.95;
            o.n = bump(w, n0, 4.0, select(0.42, 0.06, s.a > 2.5) * smoothstep(140.0, 10.0, dist));
        }
        case 32u: {
            let g = fbm3(w * vec3f(14.0, 2.0, 1.2));
            o.albedo = mix(vec3f(0.15, 0.105, 0.07), vec3f(0.27, 0.205, 0.14), g) * (0.85 + 0.3 * r); o.rough = 0.8;
        }
        case 33u: { o = marble(s, o, w, n0, dist); }
        case 35u: {                                            // Roman house plaster; a picks the colour
            var c = mix(vec3f(0.50, 0.27, 0.12), vec3f(0.56, 0.38, 0.18), fract(s.a * 0.37));
            if (s.a > 2.5) { c = mix(vec3f(0.52, 0.22, 0.13), vec3f(0.50, 0.42, 0.30), fract(s.a * 0.61)); }
            if (s.a < 0.5) { c = vec3f(0.12, 0.17, 0.14); }
            c *= 0.72 + 0.5 * fbm3(w * vec3f(0.6, 0.25, 0.6));
            o.albedo = c; o.rough = 0.9;
        }
        case 34u: { o.albedo = cloth(s); o.rough = 0.85; }
        case 21u, 24u: {                                       // loose rock and limestone; a = 1 clean
            var c = mix(vec3f(0.38, 0.345, 0.285), vec3f(0.56, 0.51, 0.42), r) * select(1.0, 0.66, s.material == 21u);
            c *= 0.74 + 0.5 * fbm3(w * 3.0 + r * 9.0);
            c = mix(c, vec3f(0.22, 0.21, 0.185), smoothstep(0.45, 0.70, fbm3(w * 2.1 + 6.0)) * 0.55 * step(s.a, 0.5));
            c = mix(c, vec3f(0.16, 0.14, 0.115), smoothstep(0.1, -0.7, n0.y) * 0.35);
            let run = vnoise(vec3f(w.x * 7.0, w.y * 0.6, w.z * 7.0));
            c *= 1.0 - 0.22 * smoothstep(0.6, 0.85, run) * (1.0 - abs(n0.y));
            o.albedo = c; o.rough = 0.88;
            o.n = bump(w, n0, select(24.0, 5.0, s.material == 21u), select(0.05, 0.40, s.material == 21u));
        }
        case 22u: {                                            // river
            let q = w * vec3f(1.0, 0.0, 1.0);
            let e = 0.08; let k0 = 1.0 / (1.0 + dist * 0.02);
            let f = vec3f(1.4, 1.0, 0.8);
            let h0 = fbm3(q * f); let hx = fbm3((q + vec3f(e, 0.0, 0.0)) * f); let hz = fbm3((q + vec3f(0.0, 0.0, e)) * f);
            o.n = normalize(vec3f(-(hx - h0) / e * 0.045 * k0, 1.0, -(hz - h0) / e * 0.045 * k0));
            let calm = smoothstep(0.35, 0.65, fbm3(q * 0.12));
            o.albedo = mix(vec3f(0.030, 0.055, 0.045), vec3f(0.050, 0.085, 0.062), calm); o.rough = 0.05; o.f0 = 0.04; o.mirror = 1.0;
        }
        case 26u: {
            let g = fbm3(w * vec3f(9.0, 2.0, 9.0));
            o.albedo = mix(vec3f(0.075, 0.060, 0.045), vec3f(0.19, 0.16, 0.125), g); o.rough = 0.9;
            o.n = bump(w, n0, 12.0, 0.4);
        }
        default: { o.albedo = vec3f(0.02); o.rough = 0.9; }
    }
    return o;
}

fn sun_at(p: vec3f, n: vec3f, turn: f32) -> f32 {
    let q = env.sun_vp * vec4f(p + n * env.misc.z + normalize(SUN) * env.misc.z, 1.0);
    let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
    if (max(abs(q.x), abs(q.y)) >= 1.0) { return 1.0; }
    var lit = 0.0;
    for (var i = 0; i < 14; i = i + 1) {
        let r = sqrt((f32(i) + 0.5) / 14.0) * env.misc.y;
        let a = f32(i) * 2.3999632 + turn;
        lit += textureSampleCompareLevel(sun_map, cmp, uv + r * vec2f(cos(a), sin(a)), q.z);
    }
    return lit / 14.0;
}

fn scatter_gbuffer(s: ScatterSurface, n0: vec3f) -> GBufferOut {
    SUN = env.sun.xyz; SUN_COL = env.sun_col.xyz; DRIFT = env.sun.w;
    let mode = env.streaks[0];
    let cam = frame.cam_pos_proj_scale.xyz;
    let dist = distance(cam, s.world_pos);
    let v = (cam - s.world_pos) / dist;
    var k = look(s, n0, v, dist);
    let n = k.n;
    let p = s.world_pos;
    let turn = 6.2831853 * h3(vec3i(floor(p * 1931.0)));
    let l = normalize(SUN);
    let ndl = max(dot(n, l), 0.0) * smoothstep(-0.02, 0.06, dot(n0, l));
    var sun = 0.0;
    if (ndl > 0.0) { sun = sun_at(p, n0, turn); }
    // sky light, each direction with its own shadow map
    // the maps get coarser with the size of the view
    let gap = max(0.050, 0.010 + 0.0000078 / env.misc.y);
    var amb = vec3f(0.0); var open = 0.0; var total = 0.0;
    let soft = max(1.3 / SKY_SIZE, 0.16 / (0.01456 / env.misc.y));
    for (var i = 0u; i < SKY_VIEWS_U; i = i + 1u) {
        let d = env.sky_dir[i].xyz;
        let c = dot(n, d);
        let c0 = dot(n0, d);
        total += max(c0, 0.0);
        if (c <= 0.0 || c0 <= 0.0) { continue; }
        let q = env.sky_vp[i] * vec4f(p + n0 * gap + d * gap * 0.5, 1.0);
        var vis = 1.0;
        if (max(abs(q.x), abs(q.y)) < 0.995) {
            // three taps over a patch, turned per pixel, melt the edges of the 24 shadows together
            let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
            vis = 0.0;
            for (var t = 0; t < 3; t = t + 1) {
                let a = turn + f32(t) * 2.0943951 + f32(i) * 1.7;
                vis += textureSampleCompareLevel(sky_maps, cmp, uv + soft * (0.35 + 0.32 * f32(t)) * vec2f(cos(a), sin(a)), i, q.z) / 3.0;
            }
        }
        amb += sky(d) * (c * vis); open += c0 * vis;
    }
    amb *= 2.0 / f32(SKY_VIEWS_U) * 0.86;
    open = open / max(total, 1e-3);
    // soot where the rain does not reach
    if (s.material == 20u || (s.material == 33u && s.a > 4.5) || s.material == 30u) {
        let soot = smoothstep(0.75, 0.25, open) * smoothstep(0.30, 0.62, fbm3(p * vec3f(0.8, 0.45, 0.8) + 50.0));
        k.albedo *= mix(vec3f(1.0), vec3f(0.33, 0.31, 0.295), soot * (1.0 - mode.z) * select(1.0, 0.45, s.material == 30u));
    }
    // light off the sunny ground, dimmer the deeper a place is
    let down = clamp(0.5 - 0.5 * n.y, 0.0, 1.0);
    amb += vec3f(0.50, 0.41, 0.28) * down * mix(0.30, 1.0, open) * (1.0 - mode.z);
    amb += vec3f(0.150, 0.122, 0.085) * (1.0 - open) * (1.0 - mode.z);
    // inside: what the walls and the bright spots give back
    amb += vec3f(1.0, 0.86, 0.66) * mode.x * (0.85 - 0.25 * n.y) * (0.55 + 0.45 * open);
    for (var i = 1u; i < u32(env.misc.x); i = i + 1u) {
        let to = env.streaks[i].xyz - p;
        let d2 = dot(to, to);
        amb += vec3f(1.0, 0.80, 0.55) * env.streaks[i].w * (0.25 + 0.75 * max(dot(n, to / sqrt(d2 + 1e-4)), 0.0)) / (d2 + 16.0);
    }
    amb *= k.occ;

    let ndv = max(dot(n, v), 1e-3);
    let hv = normalize(l + v);
    let ndh = max(dot(n, hv), 0.0);
    let f0 = mix(vec3f(k.f0), k.albedo, k.metal);
    let a = k.rough * k.rough;
    let den = ndh * ndh * (a * a - 1.0) + 1.0;
    let D = a * a / (3.14159 * den * den + 1e-6);
    let V = 0.25 / (mix(ndv, 1.0, a) * mix(max(ndl, 0.02), 1.0, a) + 0.05);
    let Fs = f0 + (1.0 - f0) * pow(1.0 - max(dot(hv, v), 0.0), 5.0);
    let spec = min(D * V, 60.0) * Fs * ndl;
    let gloss = 1.0 - k.rough;
    let F = f0 + (max(vec3f(gloss), f0) - f0) * pow(1.0 - ndv, 5.0);
    let r = reflect(-v, n);
    var mirror = outside(r);
    if (s.material == 22u) { mirror = sky(vec3f(r.x, abs(r.y) + 0.001, r.z)); }
    let blur = smoothstep(0.12, 0.6, k.rough);
    if (mode.z > 0.5) { mirror = amb * 0.9; }
    let env_spec = mix(mirror, amb * 0.9 + 0.03, blur) * F * mix(open, 1.0, 0.35 * (1.0 - blur));
    var c = k.albedo * (1.0 - k.metal) * (SUN_COL * ndl * sun + amb);
    c += SUN_COL * spec * sun + env_spec;
    // sun through leaves and grass
    if (s.material == 17u || s.material == 18u) {
        let back = max(dot(-n0, l), 0.0) * 0.55 + 0.10;
        c += k.albedo * vec3f(1.15, 1.25, 0.55) * SUN_COL * back * sun_at(p, l, turn) * k.occ;
    }
    // dust in the beam that falls through a round opening of the radius `mode.w` over the origin
    if (mode.w > 0.0) {
        let o1 = cam - vec3f(0.0, 42.8, 0.0);
        let d1 = -v;
        let oc = o1 - l * dot(o1, l); let dc = d1 - l * dot(d1, l);
        let A = dot(dc, dc); let B = dot(oc, dc); let C = dot(oc, oc) - mode.w * mode.w;
        let disc = B * B - A * C;
        if (disc > 0.0) {
            var t0 = max((-B - sqrt(disc)) / A, 0.0); var t1 = min((-B + sqrt(disc)) / A, dist);
            // only below the opening
            let top = (42.8 - cam.y) / d1.y;
            if (d1.y > 0.0) { t1 = min(t1, top); }
            c += SUN_COL * 0.0030 * max(t1 - t0, 0.0);
        }
    }
    // the finishing pass hazes for a street; undo most of it for a big view
    let was = exp(-max(dist - 6.0, 0.0) * 0.0018);
    let now = exp(-max(dist - 6.0, 0.0) * mode.y);
    let haze = vec3f(0.95, 0.80, 0.66);
    c = (mix(haze * vec3f(0.80, 0.95, 1.20), c, now) - haze * (1.0 - was)) / was;
    var o: GBufferOut;
    o.color = vec4f(c, 1.0);
    // mirror weight for wet ground, resolved on screen afterwards
    o.nrm = vec4f(n, k.mirror * F.x * mix(open, 1.0, 0.35));
    return o;
}
