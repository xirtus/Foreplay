// SPDX-License-Identifier: MPL-2.0
// What the great domes and their towns are made of, and their light: sun with soft shadows, sky light with real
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

// a wall's own coordinate along itself
fn along(w: vec3f, n: vec3f) -> f32 { return dot(w, normalize(vec3f(n.z, 0.0, -n.x) + vec3f(1e-4, 0.0, 0.0))); }

// streaks that rain draws down a wall
fn runs(w: vec3f) -> f32 {
    return vnoise(vec3f(w.x * 2.3, w.y * 0.13, w.z * 2.3)) * 0.6 + 0.4 * vnoise(vec3f(w.x * 6.0, w.y * 0.30, w.z * 6.0));
}

// Portland stone: nearly white where rain washes it, grey to black in the shelter of ledges (see `soot`)
fn portland(s: ScatterSurface, o0: Look, w: vec3f, n0: vec3f, dist: f32) -> Look {
    var o = o0;
    let r = h1(s.seed);
    var c = mix(vec3f(0.545, 0.515, 0.450), vec3f(0.665, 0.640, 0.575), r);
    c *= 0.86 + 0.24 * fbm3(w * 0.9 + r * 7.0);
    c *= 1.0 - 0.30 * smoothstep(0.50, 0.80, runs(w)) * (1.0 - abs(n0.y));
    c = mix(c, vec3f(0.20, 0.195, 0.175), smoothstep(0.1, -0.7, n0.y) * 0.45);
    c = mix(c, vec3f(0.36, 0.355, 0.32), smoothstep(0.75, 1.0, n0.y) * 0.45);
    // sooty street houses
    c *= select(1.0, 0.62 + 0.25 * r, s.a > 0.5);
    o.albedo = c; o.rough = 0.85;
    o.n = bump(w, n0, 11.0, 0.05 * smoothstep(60.0, 8.0, dist));
    return o;
}
// Silesian sandstone of Berlin: grey-buff, darkened
fn sandstone(s: ScatterSurface, o0: Look, w: vec3f, n0: vec3f, dist: f32) -> Look {
    var o = o0;
    let r = h1(s.seed);
    var c = mix(vec3f(0.415, 0.375, 0.305), vec3f(0.560, 0.515, 0.430), r);
    c = mix(c, vec3f(0.27, 0.25, 0.215), smoothstep(0.42, 0.72, fbm3(w * vec3f(0.20, 0.10, 0.20) + 9.0)) * 0.45);
    c *= 0.80 + 0.36 * fbm3(w * 1.1 + r * 5.0);
    c *= 1.0 - 0.45 * smoothstep(0.48, 0.80, runs(w)) * (1.0 - abs(n0.y));
    c = mix(c, vec3f(0.10, 0.095, 0.085), smoothstep(0.1, -0.7, n0.y) * 0.5);
    o.albedo = c; o.rough = 0.9;
    o.n = bump(w, n0, 10.0, 0.08 * smoothstep(60.0, 8.0, dist));
    return o;
}
// copper after a hundred years: pale green, brown where the water does not run
fn copper(s: ScatterSurface, o0: Look, w: vec3f, n0: vec3f) -> Look {
    var o = o0;
    let r = h1(s.seed);
    var c = mix(vec3f(0.150, 0.305, 0.240), vec3f(0.250, 0.415, 0.330), r * 0.7 + 0.3 * fbm3(w * 1.7));
    let run = vnoise(vec3f(w.x * 1.9, w.y * 0.10, w.z * 1.9)) * 0.55 + 0.45 * vnoise(vec3f(w.x * 6.0, w.y * 0.22, w.z * 6.0));
    c = mix(c, vec3f(0.095, 0.125, 0.095), smoothstep(0.50, 0.80, run) * 0.60);
    c = mix(c, vec3f(0.41, 0.56, 0.47), smoothstep(0.42, 0.20, run) * 0.35);
    c = mix(c, vec3f(0.085, 0.075, 0.055), smoothstep(0.15, -0.5, n0.y) * 0.5);
    o.albedo = c; o.rough = 0.62; o.f0 = 0.05;
    return o;
}
// a: 0 churchyard and London streets, 1 park in Berlin, 2 Florence and its hills
fn earth(s: ScatterSurface, o0: Look, w: vec3f, n0: vec3f, dist: f32) -> Look {
    var o = o0;
    o.rough = 0.9;
    let near = smoothstep(60.0, 12.0, dist);
    let turf = mix(vec3f(0.070, 0.115, 0.030), vec3f(0.125, 0.170, 0.050), fbm3(w * 0.5 + 3.0)) * (0.65 + 0.7 * mix(0.5, vnoise(w * vec3f(23.0, 3.0, 23.0)), near));
    if (s.a < 0.5) {
        // big flags in the yard, asphalt further out
        let cell = w.xz / vec2f(1.35, 0.90);
        let sh = cell + vec2f(0.5 * floor(cell.y), 0.0);
        let f = abs(fract(sh) - 0.5);
        var b = mix(vec3f(0.235, 0.225, 0.20), vec3f(0.36, 0.345, 0.31), h3(vec3i(vec2i(floor(sh)), 4))) * (0.78 + 0.44 * fbm3(w * 0.8));
        b *= 1.0 - 0.55 * smoothstep(0.47, 0.492, max(f.x, f.y)) * smoothstep(80.0, 15.0, dist);
        let yard = smoothstep(68.0, 64.0, abs(w.x)) * smoothstep(-112.0, -108.0, w.z) * smoothstep(141.0, 139.5, w.z);
        let road = vec3f(0.095, 0.094, 0.092) * (0.75 + 0.5 * fbm3(w * 0.7)) * mix(1.0, 0.7 + 0.6 * vnoise(w * 60.0), near);
        o.albedo = mix(road, b, yard);
        let grass = smoothstep(44.0, 45.0, abs(w.x)) * smoothstep(63.0, 62.0, abs(w.x)) * smoothstep(66.0, 65.0, w.z) * yard;
        o.albedo = mix(o.albedo, turf, grass);
        o.albedo = mix(o.albedo, vec3f(0.16, 0.14, 0.11), smoothstep(-15.5, -16.5, w.y));
        o.rough = 0.75;
        o.n = bump(w, n0, 6.0, 0.10 * near);
        return o;
    }
    if (s.a < 1.5) {
        // raked gravel and flags; the lawns lie 7 cm higher
        var g = mix(vec3f(0.34, 0.295, 0.225), vec3f(0.44, 0.39, 0.305), fbm3(w * 0.3)) * (0.75 + 0.45 * fbm3(w * 2.3)) * mix(1.0, 0.65 + 0.7 * vnoise(w * 45.0), near);
        let ax = abs(w.x); let zz = w.z - 26.28;
        let lawn = max(smoothstep(5.05, 5.15, ax) * smoothstep(41.95, 41.85, ax) * max(smoothstep(34.0, 34.1, zz) * smoothstep(62.0, 61.9, zz), smoothstep(68.0, 68.1, zz) * smoothstep(128.0, 127.9, zz)), 0.0);
        let stripe = 0.93 + 0.14 * step(0.5, fract(w.x / 3.4));
        o.albedo = mix(g, turf * stripe, lawn);
        let town = smoothstep(75.0, 78.0, ax);
        o.albedo = mix(o.albedo, vec3f(0.12, 0.118, 0.112) * (0.75 + 0.5 * fbm3(w * 0.7)), town);
        o.n = bump(w, n0, 7.0, 0.22 * near);
        return o;
    }
    let far = length(w.xz);
    let street = vec3f(0.24, 0.225, 0.195) * (0.75 + 0.5 * fbm3(w * 0.4));
    var field = mix(vec3f(0.085, 0.100, 0.040), vec3f(0.24, 0.215, 0.100), smoothstep(0.35, 0.65, vnoise(w * vec3f(0.011, 0.0, 0.017) + 8.0)));
    field = mix(field, vec3f(0.030, 0.050, 0.020), smoothstep(0.42, 0.58, fbm3(w * vec3f(0.006, 0.0, 0.006))));
    field *= 0.7 + 0.6 * fbm3(w * 0.05);
    o.albedo = mix(street, field, smoothstep(520.0, 640.0, far));
    return o;
}

fn look(s: ScatterSurface, n0: vec3f, v: vec3f, dist: f32) -> Look {
    let w = s.world_pos;
    let r = h1(s.seed); let r2 = h1(s.seed + 3u); let r3 = h1(s.seed + 7u);
    let near = smoothstep(30.0, 6.0, dist);
    var o = Look(vec3f(0.4), 0.8, 0.04, 0.0, 1.0, n0, vec3f(0.0), 0.0);
    switch s.material {
        case 8u: {                                             // lead: pale grey, streaked white and dark by rain
            var c = mix(vec3f(0.225, 0.240, 0.255), vec3f(0.335, 0.350, 0.365), r * 0.55 + 0.45 * fbm3(w * 1.6));
            let run = vnoise(vec3f(w.x * 1.7, w.y * 0.09, w.z * 1.7)) * 0.5 + 0.5 * vnoise(vec3f(w.x * 6.5, w.y * 0.2, w.z * 6.5));
            c = mix(c, vec3f(0.125, 0.130, 0.135), smoothstep(0.52, 0.82, run) * 0.60);
            c = mix(c, vec3f(0.47, 0.485, 0.49), smoothstep(0.42, 0.18, run) * 0.45);
            o.albedo = c; o.rough = 0.55; o.f0 = 0.07;
        }
        case 10u: {                                            // tiles in rows, brown-red with lichen
            var c = mix(vec3f(0.165, 0.072, 0.044), vec3f(0.262, 0.132, 0.080), r * 0.22 + 0.78 * fbm3(w * 0.7));
            let side = along(w, n0) / 0.30; let row = w.y / 0.36;
            let clear = smoothstep(130.0, 30.0, dist);
            // from afar single tiles melt, but the courses still differ
            c *= 0.90 + 0.20 * h3(vec3i(i32(floor(row / 3.0)), i32(floor(side / 11.0 + 0.37 * floor(row / 3.0))), 3));
            c *= 1.0 - 0.13 * smoothstep(0.30, 0.48, abs(fract(row / 3.0) - 0.5)) * smoothstep(420.0, 160.0, dist);
            c *= mix(1.0, 0.72 + 0.56 * h3(vec3i(i32(floor(side + 0.5 * floor(row))), i32(floor(row)), 7)), clear);
            c *= 1.0 - 0.45 * smoothstep(0.36, 0.48, abs(fract(side + 0.5 * floor(row)) - 0.5)) * clear;
            c = mix(c, vec3f(0.165, 0.130, 0.085), smoothstep(0.46, 0.72, fbm3(w * vec3f(0.35, 0.12, 0.35) + 4.0)) * 0.55);
            o.albedo = c; o.rough = 0.88;
        }
        case 11u: {                                            // light paving
            var c = mix(vec3f(0.36, 0.345, 0.305), vec3f(0.47, 0.450, 0.400), r);
            c *= 0.80 + 0.36 * fbm3(w * 2.2);
            c *= mix(1.0, 0.86 + 0.28 * vnoise(w * 70.0), near);
            o.albedo = c * (1.0 - 0.15 * s.aux); o.rough = 0.8;
        }
        case 30u: {                                            // London stock brick
            var c = mix(vec3f(0.215, 0.160, 0.105), vec3f(0.150, 0.088, 0.066), step(3.5, s.a)) * (0.78 + 0.4 * r);
            c *= 0.72 + 0.5 * fbm3(w * 1.3 + r * 5.0);
            let row = w.y / 0.075; let q = along(w, n0) / 0.225 + 0.5 * floor(row);
            let clear = smoothstep(60.0, 18.0, dist) * (1.0 - abs(n0.y));
            c = mix(c, vec3f(0.36, 0.33, 0.28), max(smoothstep(0.38, 0.46, abs(fract(row) - 0.5)), smoothstep(0.46, 0.485, abs(fract(q) - 0.5))) * 0.5 * clear);
            o.albedo = c; o.rough = 0.92;
        }
        case 36u: { o = portland(s, o, w, n0, dist); }
        case 37u: { o = sandstone(s, o, w, n0, dist); }
        case 38u: { o = copper(s, o, w, n0); }
        case 39u: { o.albedo = vec3f(0.018, 0.021, 0.024); o.rough = 0.08; o.f0 = 0.05; }
        case 40u: {                                            // marbles of Tuscany: white, green, rose
            var c = mix(vec3f(0.50, 0.47, 0.40), vec3f(0.63, 0.60, 0.53), r);
            if (s.a > 0.5) { c = mix(vec3f(0.060, 0.095, 0.075), vec3f(0.115, 0.150, 0.120), r); }
            if (s.a > 1.5) { c = mix(vec3f(0.36, 0.180, 0.140), vec3f(0.43, 0.255, 0.205), r); }
            c *= 0.80 + 0.36 * fbm3(w * 0.8 + r * 5.0);
            c *= 1.0 - 0.28 * smoothstep(0.50, 0.80, runs(w)) * (1.0 - abs(n0.y));
            o.albedo = c; o.rough = 0.6;
        }
        case 43u: {                                            // slates of the town roofs
            let c = mix(vec3f(0.085, 0.090, 0.100), vec3f(0.150, 0.152, 0.158), r * 0.6 + 0.4 * fbm3(w * 0.8));
            o.albedo = c * (0.85 + 0.3 * vnoise(vec3f(w.x * 3.0, w.y * 5.0, w.z * 3.0))); o.rough = 0.6;
        }
        case 41u: { o.albedo = vec3f(0.035, 0.037, 0.038); o.rough = 0.45; }
        case 42u: { o.albedo = mix(vec3f(0.27, 0.265, 0.26), vec3f(0.36, 0.35, 0.34), r) * (0.8 + 0.4 * vnoise(w * 38.0)); o.rough = 0.7; }
        case 9u: { o.albedo = vec3f(0.55, 0.36, 0.14); o.rough = 0.3; o.metal = 1.0; }
        case 17u: {                                            // leaves; a: 0 broad tree, 1 dark shrub, 2 box hedge, 3 olive and dry scrub
            var c = mix(vec3f(0.050, 0.088, 0.018), vec3f(0.115, 0.150, 0.034), r);
            if (s.a > 0.5) { c = mix(vec3f(0.026, 0.056, 0.016), vec3f(0.055, 0.090, 0.024), r); }
            if (s.a > 1.5) { c = mix(vec3f(0.055, 0.092, 0.020), vec3f(0.085, 0.125, 0.032), r); }
            if (s.a > 2.5) { c = mix(vec3f(0.115, 0.125, 0.066), vec3f(0.21, 0.185, 0.095), r); }
            c *= 0.65 + 0.7 * vnoise(s.local_pos * 9.0 + r * 40.0);
            o.albedo = c * (0.55 + 0.45 * smoothstep(0.5, 1.0, s.aux)); o.rough = 0.5; o.f0 = 0.03;
            o.occ = 0.35 + 0.65 * smoothstep(0.45, 1.0, s.aux);
        }
        case 18u: {                                            // mown grass
            var c = mix(vec3f(0.075, 0.120, 0.030), vec3f(0.130, 0.175, 0.050), smoothstep(0.35, 0.65, fbm3(w * 0.5 + 3.0)));
            c *= (0.60 + 0.65 * s.aux) * (0.80 + 0.4 * r);
            o.albedo = c; o.rough = 0.6; o.occ = 0.6 + 0.4 * s.aux;
        }
        case 19u: { o = earth(s, o, w, n0, dist); }
        case 35u: {                                            // Roman house plaster; a picks the colour
            var c = mix(vec3f(0.50, 0.27, 0.12), vec3f(0.56, 0.38, 0.18), fract(s.a * 0.37));
            if (s.a > 2.5) { c = mix(vec3f(0.52, 0.22, 0.13), vec3f(0.50, 0.42, 0.30), fract(s.a * 0.61)); }
            if (s.a < 0.5) { c = vec3f(0.12, 0.17, 0.14); }
            c *= 0.72 + 0.5 * fbm3(w * vec3f(0.6, 0.25, 0.6));
            o.albedo = c; o.rough = 0.9;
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
    if (s.material == 36u || s.material == 37u || s.material == 40u) {
        let soot = smoothstep(0.62, 0.18, open) * smoothstep(0.30, 0.62, fbm3(p * vec3f(0.8, 0.45, 0.8) + 50.0));
        k.albedo *= mix(vec3f(1.0), vec3f(0.33, 0.31, 0.295), soot * (1.0 - mode.z) * select(select(0.95, 0.40, s.material == 40u), 0.62, s.material == 37u));
    }
    // light off the sunny ground, dimmer the deeper a place is
    let down = clamp(0.5 - 0.5 * n.y, 0.0, 1.0);
    amb += vec3f(0.44, 0.40, 0.33) * down * mix(0.30, 1.0, open) * (1.0 - mode.z);
    amb += vec3f(0.115, 0.108, 0.095) * (1.0 - open) * (1.0 - mode.z);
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
    // this scene hazes itself: the finishing pass is told to add none
    let now = exp(-max(dist - 6.0, 0.0) * mode.y);
    let haze = vec3f(0.95, 0.80, 0.66);
    c = mix(haze * vec3f(0.80, 0.95, 1.20), c, now);
    var o: GBufferOut;
    o.color = vec4f(c, 1.0);
    // mirror weight for wet ground, resolved on screen afterwards
    o.nrm = vec4f(n, k.mirror * F.x * mix(open, 1.0, 0.35));
    return o;
}
