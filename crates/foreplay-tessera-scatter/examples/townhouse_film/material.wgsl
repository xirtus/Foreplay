// SPDX-License-Identifier: MPL-2.0
// What the street in the film is made of, and its light: sun with soft shadows, sky light with real
// shadows from SKY_VIEWS directions, light off the pavement, and reflections.

struct Env {
    sun_vp: mat4x4f,
    sky_vp: array<mat4x4f, SKY_VIEWS>,
    sky_dir: array<vec4f, SKY_VIEWS>,
    streaks: array<vec4f, 64>,
    misc: vec4f,            // streak count, sun penumbra (uv), sun offset (m)
    sun: vec4f,             // towards the sun, w = how far the clouds have moved
    sun_col: vec4f,
    lying: vec4f,           // dust on the ground around the main house, 0 to 1
};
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
// soot and rain marks under sills, bands and the gutter
fn dirt(w: vec3f) -> f32 {
    if (w.z < -0.2 || w.z > 0.2) { return 0.0; }
    var d = 0.0;
    for (var i = 0; i < i32(env.misc.x); i = i + 1) {
        let s = env.streaks[i];
        let below = s.z - w.y;
        if (below < -0.02 || below > 2.4 || w.x < s.x || w.x > s.y) { continue; }
        let end = min(w.x - s.x, s.y - w.x);
        let run = vnoise(vec3f(w.x * 21.0, w.y * 0.45, s.x)) * 0.65 + vnoise(vec3f(w.x * 64.0, w.y * 0.9, 3.0)) * 0.35;
        let corner = 0.55 + 0.9 * exp(-end * 14.0);
        let reach = 0.35 + 1.5 * run * run * corner;
        d += s.w * corner * smoothstep(0.22, 0.62, run + 0.12 * corner) * exp(-max(below, 0.0) / reach) * smoothstep(0.0, 0.03, end + 0.01);
    }
    return min(d * 1.35, 1.4);
}

fn room(s: ScatterSurface, v: vec3f) -> vec3f {
    // looks through the pane into a made-up room: curtains, a blind, walls, sometimes a lamp
    let p = vec3f(s.uv, 0.0);
    let d = -v;                                    // into the house along -z
    let r0 = h1(s.seed); let r1 = h1(s.seed + 5u); let r2 = h1(s.seed + 9u);
    let dz = max(-d.z, 0.08);
    let day = 0.55;
    let c = p + d * (0.16 / dz);
    let lit = select(0.0, 1.0, r2 > 0.62);
    let warm = vec3f(1.55, 0.86, 0.36) * lit;
    // drapes at both sides
    let open = 0.30 + 0.16 * r0 + 0.03 * sin(c.y * 2.1 + r1 * 6.0) + 0.05 * smoothstep(1.4, 0.2, c.y);
    if (abs(c.x) > open && r1 > 0.12) {
        let fold = 0.5 + 0.5 * sin(c.x * 95.0 + 2.5 * sin(c.y * 1.3 + r0 * 9.0) + 1.5 * vnoise(vec3f(c.x * 12.0, c.y * 2.0, r0 * 40.0)));
        var cloth = mix(vec3f(0.62, 0.56, 0.46), vec3f(0.42, 0.10, 0.08), step(0.72, r0));
        cloth = mix(cloth, vec3f(0.20, 0.27, 0.24), step(0.86, r1));
        return cloth * (0.18 + 0.82 * fold) * (vec3f(0.55, 0.58, 0.62) * day * 1.9 + warm * 0.16);
    }
    // net or roller blind over the upper part
    let blind = 1.05 + 0.8 * r2;
    if (c.y > blind && r0 < 0.55) {
        let hem = smoothstep(0.03, 0.0, abs(c.y - blind - 0.025)) * 0.25;
        return vec3f(0.60, 0.55, 0.45) * (0.42 - hem) * (0.9 + 0.1 * sin(c.y * 260.0)) + warm * 0.10;
    }
    let t_back = 4.2 / dz;
    let t_side = (select(-1.9, 2.3, d.x > 0.0) - p.x) / select(-1e-3 + min(d.x, 0.0), 1e-3 + max(d.x, 0.0), d.x > 0.0);
    let t_ceil = (select(-0.75, 2.45, d.y > 0.0) - p.y) / select(-1e-3 + min(d.y, 0.0), 1e-3 + max(d.y, 0.0), d.y > 0.0);
    let t = min(t_back, min(t_side, t_ceil));
    let q = p + d * t;
    var wall = mix(vec3f(0.33, 0.30, 0.25), vec3f(0.20, 0.26, 0.27), r0);
    if (t == t_ceil) { wall = select(vec3f(0.12, 0.07, 0.04), vec3f(0.55, 0.53, 0.50), d.y > 0.0); }
    else {
        wall *= 0.85 + 0.15 * step(0.5, fract(q.x * 4.0 + q.z * 4.0));
        let pic = max(abs(q.x - 0.35 * (r1 - 0.5) * 4.0) - 0.38, abs(q.y - 1.25) - 0.30);
        if (t == t_back && pic < 0.0) { wall = select(vec3f(0.30, 0.20, 0.07), vec3f(0.08, 0.10, 0.09), pic < -0.05); }
    }
    let fall = 1.0 / (1.0 + 0.55 * t * t * dz * dz);
    let lamp = vec3f(-0.7 + 1.6 * r1, 1.75, -3.0);
    let near_lamp = 1.0 / (0.35 + dot(q - lamp, q - lamp));
    var col = wall * (vec3f(0.62, 0.66, 0.72) * day * (0.12 + fall) + warm * (0.25 + 0.9 * near_lamp));
    // the shade itself
    let tl = dot(lamp - p, d); let miss = length(p + d * tl - lamp);
    col += warm * smoothstep(0.17, 0.13, miss) * 1.6;
    return col;
}

// size of a part inside in metres, and its paint
fn size_of(s: ScatterSurface) -> vec3f {
    return vec3f(f32(s.seed & 1023u), f32((s.seed >> 10u) & 1023u), f32((s.seed >> 20u) & 1023u)) / 500.0;
}
fn paint_of(s: ScatterSurface) -> vec3f {
    let c = u32(max(s.a, 0.0));
    return vec3f(f32(c >> 16u), f32((c >> 8u) & 255u), f32(c & 255u)) / 255.0;
}

fn look(s: ScatterSurface, n0: vec3f, v: vec3f, dist: f32) -> Look {
    var w = s.world_pos;
    if (SMASH && s.material < 17u && s.material != 6u && s.material != 11u && s.material != 12u && floor(s.a + 0.01) == 0.0 && w.x > -6.0 && w.x < 14.0) {
        // pieces that fly keep their stains
        w = s.local_pos + vec3f(f32(s.seed & 255u), 0.0, f32((s.seed >> 8u) & 255u)) * 0.37;
        w.y += 3.0;
    }
    let r = h1(s.seed); let r2 = h1(s.seed + 3u); let r3 = h1(s.seed + 7u);
    let near = smoothstep(14.0, 4.0, dist);
    let house = floor(s.a + 0.01);
    var o = Look(vec3f(0.4), 0.8, 0.04, 0.0, 1.0, n0, vec3f(0.0), 0.0);
    let grime = dirt(s.world_pos);
    let area = fbm3(w * 0.55 + 7.0);
    switch s.material {
        case 0u, 16u: {                                             // brick
            var a = vec3f(0.128, 0.050, 0.038); var b = vec3f(0.208, 0.090, 0.063); var k = vec3f(0.058, 0.034, 0.033);
            if (house == 1.0) { a = vec3f(0.270, 0.205, 0.125); b = vec3f(0.360, 0.285, 0.180); k = vec3f(0.130, 0.095, 0.066); }
            if (house == 2.0) { a = vec3f(0.150, 0.058, 0.045); b = vec3f(0.215, 0.092, 0.066); k = vec3f(0.070, 0.038, 0.036); }
            var c = mix(a, b, smoothstep(0.1, 0.95, r));
            c = mix(c, k, smoothstep(0.80, 0.97, r2) * 0.85);
            c = mix(c, b * vec3f(1.12, 1.22, 1.25), smoothstep(0.90, 1.0, r3) * 0.6);
            if (s.material == 16u) { c = mix(a, b, 0.35 + 0.4 * r) * vec3f(1.08, 0.96, 0.92); }
            let q = s.local_pos + r * 31.0;
            // clouding from the kiln, sand creases, pits
            c *= 0.80 + 0.42 * fbm3(q * vec3f(17.0, 34.0, 17.0));
            c *= mix(1.0, 0.82 + 0.36 * vnoise(q * vec3f(130.0, 420.0, 130.0)), near);
            let pit = smoothstep(0.73, 0.82, vnoise(q * 210.0)) * near;
            c *= 1.0 - 0.45 * pit;
            c = mix(c, vec3f(0.34, 0.22, 0.16), pow(s.aux, 3.0) * 0.24);
            let salt = smoothstep(0.60, 0.78, fbm3(w * 1.7 + 3.0)) * smoothstep(0.35, 0.7, vnoise(q * 40.0));
            c = mix(c, vec3f(0.42, 0.37, 0.33), salt * 0.16);
            c *= 1.0 - 0.34 * smoothstep(0.40, 0.68, area);
            c = mix(c, vec3f(0.045, 0.040, 0.036), clamp(grime * 0.85, 0.0, 0.85));
            o.albedo = c; o.rough = 0.85;
            o.n = bump(q, n0, 160.0, 0.30 * near);
            o.n = bump(q, o.n, 38.0, 0.16);
        }
        case 1u: {                                             // mortar
            var c = mix(vec3f(0.235, 0.21, 0.175), vec3f(0.33, 0.30, 0.255), vnoise(w * 9.0));
            c *= 0.72 + 0.5 * vnoise(w * 330.0) * near + 0.25 * (1.0 - near);
            c *= 1.0 - 0.35 * smoothstep(0.40, 0.68, area);
            c = mix(c, vec3f(0.045, 0.04, 0.035), clamp(grime * 0.85, 0.0, 0.85));
            if (s.a > 8.0) { c = vec3f(0.055, 0.05, 0.042); }
            o.albedo = c; o.rough = 0.95; o.occ = 0.72;
            o.n = bump(w, n0, 260.0, 0.45 * near);
        }
        case 2u: {                                             // slate
            var c = mix(vec3f(0.036, 0.043, 0.056), vec3f(0.082, 0.090, 0.105), r);
            c = mix(c, vec3f(0.064, 0.052, 0.066), smoothstep(0.70, 0.98, r2) * 0.7);
            c = mix(c, vec3f(0.050, 0.062, 0.057), smoothstep(0.80, 1.0, r3) * 0.7);
            let q = s.local_pos + r * 17.0;
            c *= 0.72 + 0.55 * fbm3(q * vec3f(22.0, 7.0, 22.0));
            c = mix(c, vec3f(0.20, 0.21, 0.22), pow(s.aux, 4.0) * 0.35);
            let lichen = smoothstep(0.72, 0.82, 0.6 * vnoise(w * 70.0) + 0.4 * vnoise(w * 23.0)) * smoothstep(0.46, 0.66, fbm3(w * 1.3));
            c = mix(c, mix(vec3f(0.26, 0.26, 0.20), vec3f(0.30, 0.19, 0.05), step(0.80, r2)), lichen * 0.6);
            c *= 1.0 - 0.35 * smoothstep(0.45, 0.75, fbm3(vec3f(w.x * 3.0, w.y * 0.5, w.z * 3.0)));
            o.albedo = c; o.rough = 0.36 + 0.2 * r2; o.f0 = 0.055;
            o.n = bump(q * vec3f(1.0, 0.45, 1.0), n0, 48.0, 0.16);
        }
        case 3u: {                                             // stone and stucco
            var c = vec3f(0.415, 0.380, 0.315);
            if (house == 1.0) { c = vec3f(0.44, 0.42, 0.375); }
            if (house == 2.0) { c = vec3f(0.36, 0.33, 0.28); }
            if (s.a > 4.0) { c = mix(vec3f(0.27, 0.255, 0.23), vec3f(0.33, 0.315, 0.29), r); }
            if (s.a > 5.5) { c = mix(vec3f(0.25, 0.245, 0.24), vec3f(0.33, 0.32, 0.31), r); o.mirror = 0.6; }
            if (fract(s.a) > 0.4) { c *= 0.86 + 0.2 * r; }
            c *= 0.84 + 0.30 * fbm3(w * 5.0);
            c *= mix(1.0, 0.86 + 0.28 * vnoise(w * 150.0), near);
            // rain washes tops, soot stays under edges
            let under = smoothstep(0.25, -0.5, n0.y);
            c = mix(c, vec3f(0.10, 0.09, 0.078), under * 0.42 * (0.5 + vnoise(w * 7.0)));
            let run = vnoise(vec3f(w.x * 34.0, w.y * 1.4, w.z * 34.0));
            c *= 1.0 - 0.30 * smoothstep(0.55, 0.85, run) * (1.0 - abs(n0.y));
            c = mix(c, vec3f(0.06, 0.055, 0.045), clamp(grime * 0.5, 0.0, 0.7));
            // green damp near the ground
            c = mix(c, vec3f(0.10, 0.12, 0.055), smoothstep(0.55, -0.6, w.y) * smoothstep(0.40, 0.66, fbm3(w * 4.0)) * 0.55);
            o.albedo = c * 0.92; o.rough = 0.78;
            o.n = bump(w, n0, 90.0, 0.10 * near);
        }
        case 4u: {                                             // white painted wood
            var c = vec3f(0.56, 0.545, 0.50);
            if (house == 1.0) { c = vec3f(0.60, 0.60, 0.585); }
            let q = s.local_pos;
            let flake = smoothstep(0.76, 0.80, fbm3(w * vec3f(85.0, 40.0, 85.0)) + 0.05 * s.aux) * smoothstep(0.45, 0.6, vnoise(w * 3.0));
            c *= 0.90 + 0.14 * vnoise(w * vec3f(60.0, 12.0, 60.0));
            c = mix(c, vec3f(0.27, 0.21, 0.15), flake * 0.8);
            c *= 1.0 - 0.28 * smoothstep(0.25, -0.4, n0.y);
            o.albedo = c; o.rough = 0.45; o.f0 = 0.045;
        }
        case 5u: {                                             // gloss paint
            var c = vec3f(0.006, 0.017, 0.040);
            if (house == 1.0) { c = vec3f(0.085, 0.012, 0.010); }
            if (house == 2.0) { c = vec3f(0.012, 0.050, 0.030); }
            c = mix(c, vec3f(0.10, 0.09, 0.075), smoothstep(1.35, 0.92, w.y) * fbm3(w * 26.0) * 0.22);
            o.albedo = c; o.rough = 0.24; o.f0 = 0.05; o.mirror = 0.0;
        }
        case 6u: {                                             // old glass
            o.n = bump(w, n0, 2.6, 0.010);
            // a pane that is not in its wall yet has no room behind it
            o.glow = mix(room(s, v), vec3f(0.34, 0.42, 0.50) * (0.8 + 0.4 * h1(s.seed)), clamp(s.sat, 0.0, 1.0));
            let dust = 0.004 + 0.006 * vnoise(w * 3.0);
            o.albedo = vec3f(dust); o.rough = 0.02; o.f0 = 0.17; o.metal = 0.0;
        }
        case 7u: {                                             // black ironwork; a = 1 for rainwater goods
            var c = vec3f(0.020, 0.021, 0.023);
            let rust = smoothstep(0.62, 0.80, fbm3(w * 38.0) + 0.06 * s.aux) * smoothstep(0.42, 0.62, vnoise(w * 3.5));
            c = mix(c, vec3f(0.095, 0.040, 0.018), rust * 0.7);
            o.albedo = c; o.rough = 0.34 + 0.4 * rust; o.f0 = 0.05;
            o.n = bump(w, n0, 80.0, 0.06 * near);
        }
        case 8u: {                                             // lead
            var c = mix(vec3f(0.095, 0.105, 0.118), vec3f(0.175, 0.186, 0.20), fbm3(w * 5.0));
            c = mix(c, vec3f(0.30, 0.31, 0.31), smoothstep(0.6, 0.85, vnoise(vec3f(w.x * 25.0, w.y * 3.0, w.z * 25.0))) * 0.4);
            o.albedo = c; o.rough = 0.5; o.f0 = 0.08;
            o.n = bump(w, n0, 11.0, 0.10);
        }
        case 9u: {                                             // brass
            let t = fbm3(w * 45.0);
            o.albedo = mix(vec3f(0.80, 0.53, 0.20), vec3f(0.24, 0.15, 0.06), smoothstep(0.42, 0.75, t) * 0.7);
            o.rough = 0.22; o.metal = 1.0;
        }
        case 10u: {                                            // chimney pots
            var c = mix(vec3f(0.30, 0.125, 0.066), vec3f(0.36, 0.24, 0.145), s.a);
            c *= 0.75 + 0.4 * fbm3(w * 9.0);
            c = mix(c, vec3f(0.028), smoothstep(0.42, 0.72, s.local_pos.y + 0.25 * vnoise(w * 8.0)) * 0.75);
            o.albedo = c; o.rough = 0.8;
        }
        case 11u, 12u: {                                       // wet paving and setts
            var c = mix(vec3f(0.24, 0.215, 0.18), vec3f(0.35, 0.325, 0.285), s.a);
            if (s.material == 12u) { c = mix(vec3f(0.115, 0.115, 0.12), vec3f(0.24, 0.225, 0.21), s.a); }
            c *= 0.75 + 0.45 * fbm3(w * 6.0 + r * 9.0);
            c *= mix(1.0, 0.8 + 0.4 * vnoise(w * 170.0), near);
            let wet = smoothstep(0.32, 0.54, fbm3(vec3f(w.x * 0.85, 1.0, w.z * 1.25)) + 0.10 * (r - 0.5) + 0.05 * s.aux);
            c *= mix(1.0, 0.36, wet);
            o.albedo = c;
            o.rough = mix(0.62, 0.10, wet);
            o.f0 = mix(0.03, 0.028, wet);
            o.mirror = wet * smoothstep(0.8, 0.98, n0.y);
            o.n = bump(w, n0, mix(60.0, 9.0, wet), mix(0.12, 0.007, wet));
        }
        case 15u: {                                            // old gate boards
            let g = fbm3(w * vec3f(60.0, 3.0, 60.0));
            o.albedo = mix(vec3f(0.035, 0.055, 0.045), vec3f(0.10, 0.13, 0.10), g) * (0.7 + 0.6 * r); o.rough = 0.6;
        }
        case 13u: {                                            // roof boards and floors
            if (s.sat < 0.5 && n0.y < 0.5) { o.albedo = vec3f(0.05, 0.045, 0.04); o.rough = 0.95; }
            else {
                let across = select(select(w.x, w.z, abs(n0.x) > 0.6), w.y, abs(n0.y) < 0.9 && s.sat > 0.5);
                let b = across / 0.19; let id = u32(i32(floor(b)) + 400);
                let g = fbm3(vec3f(w.x * 3.0, w.y * 30.0, w.z * 3.0) + f32(id));
                o.albedo = mix(vec3f(0.36, 0.235, 0.12), vec3f(0.52, 0.385, 0.22), g) * (0.75 + 0.45 * h1(id));
                let gap = abs(fract(b) - 0.5);
                o.albedo *= 1.0 - 0.75 * smoothstep(0.47, 0.495, gap); o.rough = 0.75;
            }
        }
        case 30u: {                                            // plaster on boards or bricks, papered on some walls
            let e = size_of(s); let q = s.local_pos * e; let k = h1(s.seed ^ u32(max(s.a, 0.0)));
            let thin = min(e.x, min(e.y, e.z));
            // the broad sides are finished, edges show the raw plaster
            let face = select(select(abs(s.local_pos.z), abs(s.local_pos.y), e.y == thin), abs(s.local_pos.x), e.x == thin) > 0.49;
            var c = vec3f(0.60, 0.565, 0.50) * (0.8 + 0.3 * fbm3(q * 9.0 + k * 40.0));
            if (face) {
                c = paint_of(s);
                if (s.sat > 0.95) {
                    let u = select(q.x + q.z, q.y, e.y > max(e.x, e.z) * 9.0);
                    c *= 0.86 + 0.28 * step(0.5, fract(u * 9.0));
                }
                c *= 0.72 + 0.45 * fbm3(q * 4.0 + k * 30.0);
                let bare = smoothstep(0.56, 0.62, fbm3(q * 5.0 + k * 11.0) + 0.12 * smoothstep(0.4, 0.5, max(max(abs(s.local_pos.x), abs(s.local_pos.y)) * step(thin, min(e.x, e.y) - 1e-4), 0.0)));
                c = mix(c, vec3f(0.55, 0.52, 0.46), bare);
            }
            o.albedo = c; o.rough = 0.9;
        }
        case 31u: {                                            // joists, floor boards, old wood
            let e = size_of(s); let q = s.local_pos * e; let k = h1(s.seed + u32(s.sat * 9999.0));
            var g = q.yxz;
            if (e.y > e.x && e.y > e.z) { g = q.xyz; } else if (e.z > e.x) { g = q.xzy; }
            // g.y runs along the grain
            let ring = fbm3(vec3f(g.x * 38.0, g.y * 1.6, g.z * 38.0) + k * 50.0);
            var c = paint_of(s) * (0.35 + 1.05 * ring) * (0.65 + 0.6 * k);
            c = mix(c, vec3f(0.36, 0.31, 0.26), 0.45 * smoothstep(0.35, 0.65, fbm3(q * 4.5 + k * 13.0)));   // dust and old dirt
            c = mix(c, vec3f(0.10, 0.075, 0.05), smoothstep(0.55, 0.8, fbm3(q * 3.0 + k * 20.0)) * 0.6);
            if (max(abs(s.local_pos.x) * step(e.y, e.x) * step(e.z, e.x), max(abs(s.local_pos.y) * step(e.x, e.y) * step(e.z, e.y), abs(s.local_pos.z) * step(e.x, e.z) * step(e.y, e.z))) > 0.4995) {
                c = vec3f(0.42, 0.30, 0.17) * (0.7 + 0.5 * vnoise(q * 90.0));       // fresh break across the grain
            }
            o.albedo = c; o.rough = 0.8;
        }
        case 32u: {                                            // concrete, tiles
            let q = s.local_pos * size_of(s);
            o.albedo = paint_of(s) * (0.65 + 0.6 * fbm3(q * 8.0 + h1(s.seed) * 30.0)); o.rough = 0.9;
        }
        case 33u: {                                            // painted and scraped steel; a < 0: ball and cable
            if (s.a < 0.0) {
                let q = s.local_pos;
                let worn = smoothstep(0.50, 0.66, fbm3(q * vec3f(5.0, 3.0, 5.0)) + 0.25 * smoothstep(0.2, -0.7, q.y));
                var c = mix(vec3f(0.045, 0.042, 0.040), vec3f(0.13, 0.062, 0.030), smoothstep(0.40, 0.70, fbm3(q * 9.0 + 4.0)));
                c = mix(c, vec3f(0.24, 0.225, 0.21), worn * 0.55);
                c *= 0.75 + 0.5 * vnoise(q * 60.0);
                o.albedo = c; o.rough = 0.52; o.f0 = 0.16;
                o.n = bump(q, n0, 7.0, 0.10);
            } else { o.albedo = paint_of(s) * 0.8; o.rough = 0.5; o.f0 = 0.06; }
        }
        case 34u: {                                            // the inner leaf of the walls: common bricks and old plaster
            let e = size_of(s); let q = s.local_pos * e + vec3f(h1(s.seed) * 7.0, 0.0, h1(s.seed + 1u) * 5.0);
            // each part is a few courses high; the matrix of the physics has its own z up
            let row = floor(q.z / 0.075);
            let u = select(q.x, q.y, e.y > e.x) / 0.235 + 0.5 * (row - 2.0 * floor(row * 0.5));
            let cell = vec2f(fract(u), fract(q.z / 0.075));
            let id = u32(i32(floor(u)) * 71 + i32(row) * 131 + 90000);
            var c = mix(vec3f(0.150, 0.062, 0.045), vec3f(0.235, 0.115, 0.080), h1(id + s.seed));
            c *= 0.75 + 0.5 * fbm3(q * 30.0);
            let joint = max(smoothstep(0.075, 0.03, min(cell.y, 1.0 - cell.y)), smoothstep(0.028, 0.012, min(cell.x, 1.0 - cell.x)));
            c = mix(c, vec3f(0.36, 0.33, 0.28), joint * 0.9);
            c = mix(c, vec3f(0.48, 0.45, 0.40), smoothstep(0.50, 0.60, fbm3(q * 2.2 + 9.0)) * 0.75);
            o.albedo = c; o.rough = 0.95; o.n = bump(q, n0, 60.0, 0.25);
        }
        case 35u: {                                            // boards of the barriers
            let k = step(0.5, fract((s.local_pos.x + s.local_pos.y * 0.8) / 0.62));
            o.albedo = mix(vec3f(0.72, 0.70, 0.66), vec3f(0.55, 0.030, 0.020), k) * (0.85 + 0.2 * fbm3(s.local_pos * 6.0)); o.rough = 0.4;
        }
        case 20u: {                                            // earth, grown over with grass
            let g0 = fbm3(w * vec3f(1.1, 1.0, 1.1)); let g1 = fbm3(w * 7.0); let g2 = vnoise(w * vec3f(60.0, 20.0, 60.0));
            var c = mix(vec3f(0.17, 0.115, 0.070), vec3f(0.30, 0.225, 0.150), g1);
            c = mix(c, vec3f(0.40, 0.36, 0.30), smoothstep(0.80, 0.86, vnoise(w * 21.0)));
            c = mix(c, vec3f(0.33, 0.20, 0.11), (1.0 - smoothstep(0.5, 0.9, n0.y)) * 0.6);
            c *= 0.75 + 0.5 * g2 * near + 0.25 * (1.0 - near);
            let green = smoothstep(0.35, 0.65, s.aux + 0.5 * (g1 - 0.5) + 0.25 * (g2 - 0.5)) * smoothstep(0.5, 0.75, n0.y);
            var turf = mix(vec3f(0.036, 0.080, 0.016), vec3f(0.080, 0.135, 0.030), g0);
            turf = mix(turf, vec3f(0.145, 0.150, 0.055), smoothstep(0.55, 0.8, fbm3(w * vec3f(0.35, 1.0, 0.35) + 3.0)) * 0.6);
            turf *= 0.62 + 0.75 * g2;
            // far meadows: hedges and fields
            o.albedo = mix(c, turf, green); o.rough = 0.92; o.f0 = 0.02;
            o.n = bump(w, n0, 26.0, 0.35 * near + 0.12);
        }
        case 21u: {                                            // grass blades and flowers
            if (s.uv.x > 0.5) {
                let k = h1(s.seed + 2u);
                var c = vec3f(0.85, 0.80, 0.78);
                if (k < 0.35) { c = vec3f(0.85, 0.09, 0.05); } else if (k < 0.6) { c = vec3f(0.95, 0.62, 0.03); } else if (k < 0.8) { c = vec3f(0.45, 0.12, 0.72); }
                o.albedo = mix(vec3f(0.80, 0.50, 0.04), c, smoothstep(0.12, 0.3, s.uv.y));
            } else {
                o.albedo = mix(vec3f(0.020, 0.045, 0.010), mix(vec3f(0.075, 0.150, 0.028), vec3f(0.16, 0.18, 0.06), s.a * s.a), s.aux);
            }
            o.rough = 0.6; o.f0 = 0.03;
        }
        case 22u: {                                            // bark
            let g = fbm3(w * vec3f(26.0, 5.0, 26.0));
            o.albedo = mix(vec3f(0.085, 0.078, 0.066), vec3f(0.235, 0.225, 0.200), g); o.rough = 0.9;
            o.n = bump(w * vec3f(1.0, 0.25, 1.0), n0, 40.0, 0.35);
        }
        case 23u: {                                            // leaves
            var c = mix(vec3f(0.028, 0.075, 0.012), vec3f(0.070, 0.140, 0.022), s.aux);
            c = mix(c, vec3f(0.13, 0.17, 0.030), smoothstep(0.85, 1.0, s.aux) * 0.7);
            c *= 1.0 + 0.35 * smoothstep(0.07, 0.0, abs(s.uv.x - 0.5)) * near;
            o.albedo = c; o.rough = 0.48; o.f0 = 0.04;
        }
        case 24u: {                                            // people: skin, hair cap, top, trousers, shoes, eyes
            let kind = i32(s.aux + 0.5);
            if (kind == 5) { o.albedo = vec3f(0.62, 0.60, 0.57); o.rough = 0.1; }
            else if (kind == 6) { o.albedo = vec3f(0.05, 0.035, 0.03); o.rough = 0.08; }
            else {
                var c = PEOPLE[u32(s.a + 0.1) * 5u + u32(kind)];
                o.rough = 0.85; o.f0 = 0.03;
                if (kind == 0) {
                    let q = s.local_pos;
                    c = mix(c, c * vec3f(1.12, 0.78, 0.74), 0.5 * smoothstep(0.45, 0.75, fbm3(q * 16.0)));
                    o.rough = 0.48; o.f0 = 0.035;
                } else if (kind == 2 || kind == 3) {
                    let q = s.local_pos;
                    let weave = vnoise(q * vec3f(420.0, 420.0, 420.0));
                    c *= 0.86 + 0.22 * weave;
                    let fold = select(vec3f(16.0, 30.0, 16.0), vec3f(34.0, 12.0, 34.0), kind == 3);
                    o.n = bump(q * fold / 20.0, n0, 20.0, 0.32);
                } else if (kind == 1) { c *= 0.55; }
                o.albedo = c;
            }
        }
        case 25u: {                                            // hair
            let c = PEOPLE[u32(s.a + 0.1) * 5u + 1u];
            o.albedo = c * (0.55 + 0.8 * s.aux) * (0.7 + 0.5 * s.uv.x); o.rough = 0.38; o.f0 = 0.05;
        }
        default: { o.albedo = vec3f(0.02); o.rough = 0.9; }
    }
    if (SMASH && env.lying.x > 0.0 && s.material != 6u && s.material < 36u) {
        // dust comes down on everything that looks up, thickest at the foot of the house
        let q = s.world_pos;
        let off = length(max(max(vec2f(0.0, -6.0) - q.xz, q.xz - vec2f(7.3, 2.5)), vec2f(0.0)));
        let far = exp(-off * 0.17) * smoothstep(24.0, 10.0, off);
        let thick = env.lying.x * far * smoothstep(0.15, 0.85, n0.y) * (0.55 + 0.9 * fbm3(vec3f(q.x, 2.0, q.z) * 2.1));
        let on = clamp(thick * 1.25, 0.0, 0.88);
        o.albedo = mix(o.albedo, vec3f(0.42, 0.355, 0.295), on);
        o.rough = mix(o.rough, 0.95, on); o.mirror *= 1.0 - on; o.f0 = mix(o.f0, 0.03, on);
    }
    return o;
}

fn sun_at(p: vec3f, n: vec3f, turn: f32) -> f32 {
    let q = env.sun_vp * vec4f(p + n * env.misc.z + normalize(SUN) * env.misc.z, 1.0);
    let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
    if (max(abs(q.x), abs(q.y)) >= 1.0) { return 1.0; }
    var lit = 0.0;
    for (var i = 0; i < 9; i = i + 1) {
        let r = sqrt((f32(i) + 0.5) / 9.0) * env.misc.y;
        let a = f32(i) * 2.3999632 + turn;
        lit += textureSampleCompareLevel(sun_map, cmp, uv + r * vec2f(cos(a), sin(a)), q.z);
    }
    return lit / 9.0;
}

fn scatter_gbuffer(s: ScatterSurface, smooth_n: vec3f) -> GBufferOut {
    let side = cross(dpdx(s.world_pos), dpdy(s.world_pos));
    SUN = env.sun.xyz; SUN_COL = env.sun_col.xyz; DRIFT = env.sun.w;
    if (s.material == 6u && s.sat > 0.02) {
        // a loose pane lets the picture behind it through: it is drawn in one sample of four
        let h = frame.view_proj * vec4f(s.world_pos, 1.0);
        let at = vec2i((h.xy / h.w * vec2f(0.5, -0.5) + 0.5) * vec2f(floor(env.misc.w / 4096.0), env.misc.w - 4096.0 * floor(env.misc.w / 4096.0)));
        let k = (at.x & 1) + 2 * (at.y & 1);
        if (f32(k) + 1.0 < 4.0 * s.sat) { discard; }
    }
    let cam = frame.cam_pos_proj_scale.xyz;
    let dist = distance(cam, s.world_pos);
    let v = (cam - s.world_pos) / dist;
    // loose stone blocks show their flat faces, whatever the detail they are drawn at
    var facet = smooth_n;
    if (s.material == 3u && s.sat > 0.001 && dot(side, side) > 0.0) {
        facet = normalize(mix(smooth_n, normalize(side) * sign(dot(side, v)), min(s.sat * 2.0, 1.0)));
    }
    let n0 = facet;
    let k = look(s, facet, v, dist);
    let n = k.n;
    let p = s.world_pos;
    let turn = 6.2831853 * h3(vec3i(floor(p * 1931.0)));
    let l = normalize(SUN);
    let ndl = max(dot(n, l), 0.0) * smoothstep(-0.02, 0.06, dot(n0, l));
    var sun = 0.0;
    if (ndl > 0.0) { sun = sun_at(p, n0, turn); }
    // sky light, each direction with its own shadow map
    var amb = vec3f(0.0); var open = 0.0; var total = 0.0;
    let jit = vec2f(cos(turn), sin(turn)) * 1.3 / SKY_SIZE;
    for (var i = 0u; i < SKY_VIEWS_U; i = i + 1u) {
        let d = env.sky_dir[i].xyz;
        let c = dot(n, d);
        let c0 = dot(n0, d);
        total += max(c0, 0.0);
        if (c <= 0.0 || c0 <= 0.0) { continue; }
        let q = env.sky_vp[i] * vec4f(p + (n0 * 1.1 + d * 0.6) * env.sun_col.w, 1.0);
        var vis = 1.0;
        if (max(abs(q.x), abs(q.y)) < 0.995) {
            vis = textureSampleCompareLevel(sky_maps, cmp, q.xy * vec2f(0.5, -0.5) + 0.5 + jit, i, q.z);
        }
        amb += sky(d) * (c * vis); open += c0 * vis;
    }
    amb *= 2.0 / f32(SKY_VIEWS_U) * 0.86;
    open = open / max(total, 1e-3);
    // light off the sunny street and the houses opposite
    let front = clamp(n.z * 0.5 + 0.5, 0.0, 1.0);
    let down = clamp(0.5 - 0.5 * n.y, 0.0, 1.0);
    let depth_in = smoothstep(-1.2, 0.1, p.z);
    amb += vec3f(0.27, 0.205, 0.155) * down * mix(0.35, 1.0, depth_in) * smoothstep(-2.8, 0.6, p.y);
    amb += vec3f(0.12, 0.10, 0.085) * front * depth_in * mix(0.45, 1.0, open);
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
    var mirror = surroundings(normalize(vec3f(r.x, abs(r.y) + 0.001, r.z)));
    if (r.y < 0.0) { mirror = vec3f(0.20, 0.165, 0.13); }
    let blur = smoothstep(0.12, 0.6, k.rough);
    let env_spec = mix(mirror, amb * 0.9 + 0.03, blur) * F * mix(open, 1.0, 0.35 * (1.0 - blur));
    var c = k.albedo * (1.0 - k.metal) * (SUN_COL * ndl * sun + amb);
    if (s.material == 23u || s.material == 21u) {
        // light through the blade from behind
        let back = max(-dot(n0, l), 0.0);
        if (back > 0.0) { c += k.albedo * vec3f(1.35, 1.25, 0.45) * SUN_COL * back * 0.62 * sun_at(p, -n0, turn); }
        c += k.albedo * vec3f(1.2, 1.15, 0.5) * amb * 0.35;
    }
    if (s.material == 24u && s.aux < 0.5) {
        // skin lets light in: softer and redder where it turns away from the sun
        c += k.albedo * SUN_COL * vec3f(0.16, 0.05, 0.03) * smoothstep(-0.45, 0.25, dot(n, l)) * (1.0 - smoothstep(0.0, 0.6, dot(n, l)));
    }
    c += SUN_COL * spec * sun + env_spec;
    if (s.material == 6u) { c = c + k.glow * (1.0 - F.x); }
    var o: GBufferOut;
    o.color = vec4f(c, 1.0);
    // mirror weight for wet ground, resolved on screen afterwards
    o.nrm = vec4f(n, k.mirror * F.x * mix(open, 1.0, 0.35));
    return o;
}
