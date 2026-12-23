// SPDX-License-Identifier: MPL-2.0
// What San Francisco is made of: the row houses and their paint, City Hall and the Civic Center plazas, streets, sidewalks, yards and parks, and their light (after golden_gate/material.wgsl and iron_glass/material.wgsl): sun with soft shadows that is dimmed
// where it came through glass, sky light with real shadows from SKY_VIEWS directions, light off
// floors and water. Materials 20 and 21 are the clear layer: they hand over what they add to the
// picture behind them and how much of it they let through.

struct Env {
    sun_vp: mat4x4f,
    sky_vp: array<mat4x4f, SKY_VIEWS>,
    sky_dir: array<vec4f, SKY_VIEWS>,
    misc: vec4f,            // radius of the maps (m), sun penumbra (uv), sun offset (m), water level
    lo: vec4f,              // hall box; w = 1 in the mirror picture
    hi: vec4f,
};
@group(3) @binding(0) var<uniform> env: Env;
@group(3) @binding(1) var sun_map: texture_depth_2d;
@group(3) @binding(2) var sky_maps: texture_depth_2d_array;
@group(3) @binding(3) var cmp: sampler_comparison;
@group(3) @binding(4) var pane_map: texture_depth_2d;

struct GBufferOut { @location(0) color: vec4f, @location(1) nrm: vec4f };

fn h1(x: u32) -> f32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return f32((h >> 22u) ^ h) / 4294967295.0;
}
struct Look { albedo: vec3f, rough: f32, f0: f32, occ: f32, n: vec3f, through: vec3f };

fn bump(p: vec3f, n: vec3f, freq: f32, amount: f32) -> vec3f {
    let e = 0.35;
    let q = p * freq;
    let c = vnoise(q);
    let g = vec3f(vnoise(q + vec3f(e, 0.0, 0.0)) - c, vnoise(q + vec3f(0.0, e, 0.0)) - c, vnoise(q + vec3f(0.0, 0.0, e)) - c) / e;
    return normalize(n - (g - n * dot(g, n)) * amount);
}

fn sun_at(p: vec3f, n: vec3f, turn: f32) -> vec2f {
    let q = env.sun_vp * vec4f(p + n * env.misc.z + normalize(SUN) * env.misc.z, 1.0);
    let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
    if (max(max(abs(q.x), abs(q.y)), q.z) >= 1.0) { return vec2f(1.0); }
    var lit = 0.0;
    for (var i = 0; i < 12; i = i + 1) {
        let r = sqrt((f32(i) + 0.5) / 12.0) * env.misc.y;
        let a = f32(i) * 2.3999632 + turn;
        lit += textureSampleCompareLevel(sun_map, cmp, uv + r * vec2f(cos(a), sin(a)), q.z);
    }
    return vec2f(lit / 12.0, textureSampleCompareLevel(pane_map, cmp, uv, q.z - 0.0002));
}
fn inside(p: vec3f) -> f32 {
    let e = min(p - env.lo.xyz, env.hi.xyz - p);
    return smoothstep(-0.05, 0.05, min(e.x, e.z)) * smoothstep(-14.0, 0.0, e.y);
}
// bright net that small waves draw on the bed
fn net(p: vec2f) -> f32 {
    var q = p; var c = 0.0;
    for (var i = 0; i < 3; i = i + 1) {
        let w = vec2f(vnoise(vec3f(q * 0.9, f32(i) * 7.0)), vnoise(vec3f(q * 0.9 + 19.0, f32(i) * 5.0)));
        let n = vnoise(vec3f((q + w * 1.9) * 1.55, f32(i)));
        c += pow(1.0 - abs(2.0 * n - 1.0), 7.0);
        q = q * 1.37 + 5.1;
    }
    return c;
}
fn grout(q: vec2f, t: f32, w: f32) -> f32 {
    let e = abs(fract(q / t) - 0.5) * t;
    return smoothstep(t * 0.5 - w, t * 0.5 - w * 0.4, max(e.x, e.y));
}

// Paint of a row house: the scheme is floor(a / 8), the role a mod 8 (sf_victorian::role).
fn scheme_body(k: i32) -> vec3f {
    var c = array<vec3f, 16>(
        vec3f(0.70, 0.68, 0.62), vec3f(0.36, 0.48, 0.30), vec3f(0.24, 0.40, 0.62), vec3f(0.82, 0.47, 0.55),
        vec3f(0.80, 0.68, 0.34), vec3f(0.45, 0.33, 0.58), vec3f(0.26, 0.50, 0.52), vec3f(0.62, 0.30, 0.24),
        vec3f(0.55, 0.60, 0.46), vec3f(0.72, 0.56, 0.36), vec3f(0.30, 0.36, 0.48), vec3f(0.66, 0.62, 0.52),
        vec3f(0.42, 0.20, 0.22), vec3f(0.48, 0.58, 0.64), vec3f(0.74, 0.66, 0.50), vec3f(0.33, 0.42, 0.33));
    return c[clamp(k, 0, 15)];
}
fn scheme_accent(k: i32) -> vec3f {
    var c = array<vec3f, 16>(
        vec3f(0.10, 0.12, 0.10), vec3f(0.08, 0.16, 0.08), vec3f(0.04, 0.07, 0.17), vec3f(0.30, 0.06, 0.12),
        vec3f(0.30, 0.13, 0.05), vec3f(0.14, 0.06, 0.20), vec3f(0.04, 0.14, 0.15), vec3f(0.08, 0.12, 0.10),
        vec3f(0.24, 0.07, 0.06), vec3f(0.08, 0.14, 0.10), vec3f(0.30, 0.10, 0.06), vec3f(0.06, 0.10, 0.20),
        vec3f(0.10, 0.12, 0.08), vec3f(0.06, 0.08, 0.14), vec3f(0.20, 0.08, 0.06), vec3f(0.20, 0.10, 0.04));
    return c[clamp(k, 0, 15)];
}
fn scheme_shingle(k: i32) -> vec3f {
    var c = array<vec3f, 16>(
        vec3f(0.60, 0.58, 0.52), vec3f(0.62, 0.55, 0.30), vec3f(0.56, 0.60, 0.70), vec3f(0.62, 0.26, 0.36),
        vec3f(0.42, 0.56, 0.38), vec3f(0.62, 0.50, 0.70), vec3f(0.70, 0.52, 0.30), vec3f(0.80, 0.66, 0.40),
        vec3f(0.70, 0.62, 0.40), vec3f(0.40, 0.30, 0.22), vec3f(0.60, 0.50, 0.30), vec3f(0.40, 0.46, 0.36),
        vec3f(0.66, 0.56, 0.40), vec3f(0.30, 0.38, 0.50), vec3f(0.50, 0.30, 0.24), vec3f(0.62, 0.56, 0.36));
    return c[clamp(k, 0, 15)];
}
fn paint(a: f32) -> vec3f {
    let k = i32(floor((a + 0.1) / 8.0));
    let role = i32(floor(a + 0.1)) - 8 * k;
    let cream = vec3f(0.84, 0.80, 0.68);
    switch role {
        case 0: { let b = scheme_body(k); let g = dot(b, vec3f(0.3, 0.55, 0.15)); return max(mix(vec3f(g), b, 1.35), vec3f(0.0)); }
        case 1: { return cream; }
        case 2: { return scheme_accent(k); }
        case 3: { return scheme_shingle(k); }
        case 4: { return scheme_accent(k) * 0.8 + vec3f(0.05, 0.03, 0.02); }
        case 5: { return mix(scheme_body(k), vec3f(0.55, 0.52, 0.46), 0.5); }
        case 6: { return vec3f(0.13, 0.13, 0.14); }
        default: { return scheme_body(k) * 0.78; }
    }
}

/// Coast-redwood bark around a trunk at angle `ang` (radians) and `along` (circumferences up):
/// x = height of the ridges (0 in a furrow), y = weathering, z = fibre streaks. Seamless round
/// the trunk because the noise is read on a circle.
fn redwood_bark(ang: f32, along: f32, seed: u32) -> vec3f {
    let o = vec3f(f32(seed % 97u) * 3.1, 0.0, 0.0);
    let ring = vec2f(cos(ang), sin(ang));
    // ridges many times longer than wide: they run up the trunk, split and join
    let p = vec3f(ring * 4.5, along * 0.45) + o;
    let warp = vnoise(vec3f(ring * 1.2, along * 0.25) + o.yxz) - 0.5;
    let n = vnoise(p + vec3f(warp * 0.8, warp * 0.8, 0.0)) * 0.75 + vnoise(p * vec3f(2.3, 2.3, 1.6) + 9.0) * 0.25;
    let ridge = smoothstep(0.0, 0.13, abs(n - 0.5));
    let weather = vnoise(vec3f(ring * 1.6, along * 0.35) + 31.0 + o);
    let fibre = vnoise(vec3f(ring * 30.0, along * 1.2) + o);
    return vec3f(ridge, weather, fibre);
}

fn look(s: ScatterSurface, n0: vec3f, v: vec3f, dist: f32) -> Look {
    let w = s.world_pos;
    let r = h1(s.seed); let r2 = h1(s.seed + 3u);
    let near = smoothstep(26.0, 6.0, dist);
    let tone = floor(s.a + 0.1);
    var o = Look(vec3f(0.4), 0.8, 0.04, 1.0, n0, vec3f(0.0));
    switch s.material {
        case 0u: {                                             // concrete, wet round the pools
            var c = mix(vec3f(0.30, 0.285, 0.255), vec3f(0.40, 0.38, 0.34), r);
            c *= 0.70 + 0.55 * fbm3(w * vec3f(1.4, 1.4, 1.4));
            c *= mix(1.0, 0.85 + 0.3 * vnoise(w * 60.0), near);
            let deck = smoothstep(0.8, 0.95, n0.y) * inside(w);
            let wet = deck * smoothstep(0.40, 0.56, fbm3(vec3f(w.x * 0.38, 2.0, w.z * 0.5)) + 0.04 * (r - 0.5));
            c *= mix(1.0, 0.52, wet);
            if (w.y < -0.5) {                                  // the sea wall: weed and rust runs
                c = mix(c, vec3f(0.045, 0.060, 0.025), smoothstep(-3.6, -6.0, w.y + 1.6 * vnoise(w * 0.7)) * 0.9);
                c *= 1.0 - 0.45 * smoothstep(0.45, 0.8, vnoise(vec3f(w.x * 1.8, w.y * 0.12, w.z)));
            }
            o.albedo = c; o.rough = mix(0.80, 0.13, wet); o.f0 = mix(0.04, 0.03, wet);
            o.n = bump(w, n0, mix(40.0, 5.0, wet), mix(0.12 * near, 0.012, wet));
        }
        case 1u: {                                             // Madera granite: pale grey, salt and pepper; 4 = black granite
            let speck = h3(vec3i(floor(w * 160.0)));
            var c = vec3f(0.53, 0.53, 0.51) * (0.90 + 0.10 * r) * (0.86 + 0.22 * fbm3(w * 0.8));
            c *= mix(1.0, 0.55 + 0.6 * step(0.25, speck), smoothstep(30.0, 6.0, dist));
            // weather: darker runs under ledges and in the joints
            c *= 1.0 - 0.18 * smoothstep(0.55, 0.85, vnoise(vec3f(w.x * 2.5, w.y * 0.3, w.z * 2.5))) * (1.0 - abs(n0.y));
            c *= 1.0 - 0.25 * smoothstep(0.0, -0.9, n0.y);
            if (tone == 4.0) { c = vec3f(0.035, 0.035, 0.038) * (0.9 + 0.2 * fbm3(w * 3.0)); o.rough = 0.25; o.f0 = 0.05; }
            else { o.rough = 0.66; }
            o.albedo = c;
            o.n = bump(w, n0, 30.0, 0.05 * near);
        }
        case 2u: {                                             // floor boards and benches
            var q = w; if (abs(n0.y) < 0.5) { q = vec3f(w.x + w.z, w.y, w.y); }
            let b = 0.14; let k = floor(q.z / b); let j = floor(q.x / 3.6 + h3(vec3i(i32(k), 7, 1)));
            let tn = h3(vec3i(i32(k), i32(j), 3));
            var c = mix(vec3f(0.190, 0.130, 0.082), vec3f(0.30, 0.215, 0.140), 0.25 + 0.35 * tn + 0.3 * r);
            c *= 0.72 + 0.5 * fbm3(vec3f(q.x * 2.5, q.z * 40.0, tn * 30.0));
            let gap = smoothstep(b * 0.5 - 0.007, b * 0.5 - 0.002, abs(fract(q.z / b) - 0.5) * b);
            c *= 1.0 - 0.75 * gap * smoothstep(60.0, 12.0, dist);
            c = mix(c, vec3f(0.30, 0.25, 0.20), smoothstep(0.45, 0.75, fbm3(w * 0.7)) * 0.35);
            o.albedo = c; o.rough = 0.42 + 0.2 * tn; o.f0 = 0.04;
        }
        case 3u: {                                             // painted wood: cream; 2 = green doors
            var c = vec3f(0.66, 0.625, 0.53);
            if (tone == 2.0) { c = mix(vec3f(0.115, 0.20, 0.165), vec3f(0.16, 0.255, 0.205), r); }
            if (tone == 1.0) { c = vec3f(0.36, 0.13, 0.09); }
            c *= 0.90 + 0.16 * fbm3(w * vec3f(9.0, 2.0, 9.0));
            c *= 1.0 - 0.22 * smoothstep(0.52, 0.8, vnoise(vec3f(w.x * 7.0, w.y * 0.6, w.z * 7.0))) * (1.0 - abs(n0.y));
            if (inside(w) < 0.5) { c *= 0.92; }
            o.albedo = c; o.rough = 0.42; o.f0 = 0.045;
        }
        case 4u: {                                             // castings: deep green, worn
            var c = vec3f(0.060, 0.125, 0.100);
            let rust = smoothstep(0.60, 0.80, fbm3(w * 14.0)) * smoothstep(0.45, 0.68, vnoise(w * 1.3));
            c = mix(c, vec3f(0.17, 0.075, 0.035), rust * 0.75);
            o.albedo = c; o.rough = 0.30 + 0.35 * rust; o.f0 = 0.05;
        }
        case 5u: {                                             // girders: pale sage paint, rust at joints
            var c = vec3f(0.44, 0.49, 0.43) * (0.85 + 0.25 * fbm3(w * 2.0));
            let rust = smoothstep(0.55, 0.76, fbm3(w * vec3f(6.0, 4.0, 6.0))) * smoothstep(0.42, 0.66, vnoise(w * 0.8));
            c = mix(c, vec3f(0.23, 0.105, 0.050), rust * 0.65);
            o.albedo = c; o.rough = 0.42 + 0.3 * rust; o.f0 = 0.045;
        }
        case 7u: {                                             // tiles of the pools
            var q = w.xz; if (abs(n0.x) > 0.5) { q = w.zy; } else if (abs(n0.z) > 0.5) { q = w.xy; }
            let id = vec3i(vec3f(floor(q / 0.15), 4.0));
            var c = mix(vec3f(0.50, 0.66, 0.64), vec3f(0.62, 0.75, 0.71), h3(id));
            // dark guide lines along the pool and a band under the rim
            let lane = abs(fract(w.z / 3.0) - 0.5) * 3.0;
            if (n0.y > 0.5 && lane < 0.15) { c = vec3f(0.08, 0.20, 0.26); }
            if (n0.y < 0.5 && w.y > -0.62) { c = select(vec3f(0.10, 0.26, 0.32), vec3f(0.70, 0.70, 0.62), (id.x + id.y) % 2 == 0); }
            c *= 1.0 - 0.55 * grout(q, 0.15, 0.008) * smoothstep(45.0, 10.0, dist);
            c *= 0.80 + 0.3 * fbm3(w * 0.9);
            o.albedo = c; o.rough = 0.35;
        }
        case 8u: {                                             // the dome's copper under its dark coat, roofs of lead
            var c = mix(vec3f(0.016, 0.019, 0.019), vec3f(0.036, 0.040, 0.037), fbm3(w * vec3f(0.6, 0.3, 0.6)));
            // a faint green where the coat has worn, streaked downwards
            let worn = smoothstep(0.62, 0.9, vnoise(vec3f(w.x * 1.6, w.y * 0.15, w.z * 1.6)));
            c = mix(c, vec3f(0.06, 0.09, 0.075), worn * 0.35);
            o.albedo = c; o.rough = 0.6; o.f0 = 0.035;
            o.n = bump(w, n0, 6.0, 0.03 * near);
        }
        case 9u: {                                             // cloth, sun shows through
            var c = vec3f(0.42, 0.035, 0.030);
            if (tone == 2.0) { c = vec3f(0.62, 0.58, 0.48); }
            if (tone == 3.0) { c = vec3f(0.045, 0.085, 0.26); }
            if (tone >= 4.0) {                                 // striped canopies
                var k = vec3f(0.36, 0.075, 0.055);
                if (tone == 5.0) { k = vec3f(0.075, 0.20, 0.150); }
                if (tone == 6.0) { k = vec3f(0.080, 0.130, 0.260); }
                c = mix(k, vec3f(0.60, 0.56, 0.46), step(0.5, fract(s.local_pos.z / 0.86)));
            }
            c *= 0.85 + 0.3 * vnoise(vec3f(s.local_pos.xy * vec2f(9.0, 1.2), r * 9.0));
            o.albedo = c; o.rough = 0.9; o.through = c * 0.8;
            o.n = bump(s.local_pos * vec3f(1.0, 0.2, 1.0) + r * 9.0, n0, 5.0, select(0.35, 0.08, tone >= 4.0));
        }
        case 10u: {                                            // 0 = rock and turf, 1 = palm leaves
            if (tone == 1.0) {
                let c = mix(vec3f(0.035, 0.085, 0.020), vec3f(0.085, 0.150, 0.035), r);
                o.albedo = c; o.rough = 0.45; o.through = c * 1.2;
                break;
            }
            let big = fbm3(w * vec3f(0.35, 0.9, 0.35)); let fine = fbm3(w * vec3f(2.4, 4.5, 2.4));
            var c = mix(vec3f(0.060, 0.050, 0.040), vec3f(0.235, 0.190, 0.140), big * 0.6 + fine * 0.5);
            let bed = smoothstep(0.42, 0.62, vnoise(vec3f(w.x * 0.12, w.y * 1.7 + w.x * 0.25, w.z * 0.12)));
            c *= mix(0.78, 1.08, bed);
            o.n = bump(w, n0, 1.7, 0.32); o.n = bump(w, o.n, 6.5, 0.22 * smoothstep(140.0, 30.0, dist));
            let turf = smoothstep(0.72, 0.88, n0.y + 0.22 * (fbm3(w * 0.5) - 0.5)) * smoothstep(-2.0, 3.0, w.y);
            let g = mix(vec3f(0.036, 0.050, 0.016), vec3f(0.110, 0.100, 0.040), fbm3(w * 0.33 + 9.0)) * (0.6 + 0.8 * vnoise(w * 5.0));
            c = mix(c, g, turf);
            let wet = smoothstep(-4.2, -5.6, w.y + 1.5 * (vnoise(w * 0.6) - 0.5));
            c *= 0.78 + 0.44 * fbm3(w * 9.0);
            c = mix(c, vec3f(0.050, 0.046, 0.030), wet * 0.85);
            o.n = bump(w, o.n, 21.0, 0.30 * smoothstep(110.0, 25.0, dist));
            o.albedo = c; o.rough = mix(0.90, 0.48, wet);
        }
        case 12u: {                                            // gold leaf
            var c = vec3f(0.95, 0.70, 0.30) * (0.88 + 0.18 * fbm3(w * 4.0));
            o.albedo = c; o.rough = 0.30 + 0.12 * fbm3(w * 9.0); o.f0 = 0.75;
        }
        case 33u: {                                            // brick laid in herringbone
            let q = w.xz / 0.1;
            let i = floor(q.x); let j = floor(q.y);
            let o2 = (i32(floor((i - j) * 0.5)) % 2 + 2) % 2;
            var id = vec3i(0); var g = 0.0;
            if (o2 == 0) {
                let a = (q.x + j) * 0.5;
                id = vec3i(i32(floor(a)), i32(j), 1);
                g = min(abs(fract(a) - 0.5) * 2.0, abs(fract(q.y) - 0.5) * 1.0);
            } else {
                let b = (q.y + i) * 0.5;
                id = vec3i(i32(i), i32(floor(b)), 2);
                g = min(abs(fract(b) - 0.5) * 2.0, abs(fract(q.x) - 0.5) * 1.0);
            }
            let e = 1.0 - smoothstep(0.40, 0.46, 0.5 - g);
            var c = mix(vec3f(0.34, 0.15, 0.10), vec3f(0.48, 0.24, 0.15), h3(id));
            c *= 0.8 + 0.3 * fbm3(w * 1.3);
            c = mix(c, vec3f(0.30, 0.28, 0.25), (1.0 - e) * smoothstep(40.0, 8.0, dist) * 0.8);
            c = mix(c, vec3f(0.36, 0.22, 0.17), smoothstep(40.0, 120.0, dist) * 0.3);
            o.albedo = c; o.rough = 0.82;
        }
        case 34u: {                                            // lawn; soil without the lawn tint
            if (tone == 3.0) {
                var c = mix(vec3f(0.07, 0.13, 0.035), vec3f(0.14, 0.20, 0.06), fbm3(w * 0.4));
                c *= 0.75 + 0.5 * vnoise(w * 7.0);
                o.albedo = c; o.rough = 0.9; o.n = bump(w, n0, 18.0, 0.25 * near);
            } else {
                o.albedo = vec3f(0.18, 0.13, 0.09) * (0.8 + 0.4 * fbm3(w)); o.rough = 0.95;
            }
        }
        case 35u: { o.albedo = vec3f(0.012, 0.012, 0.014); o.rough = 0.6; }
        case 36u: {                                            // dark bronze and iron
            var c = vec3f(0.11, 0.08, 0.05) * (0.8 + 0.4 * fbm3(w * 3.0));
            if (tone == 2.0) { c *= 0.6; }
            o.albedo = c; o.rough = 0.45; o.f0 = 0.25;
        }
        case 37u: {                                            // asphalt
            o.albedo = vec3f(0.07, 0.068, 0.065) * (0.8 + 0.4 * fbm3(w * vec3f(0.3, 1.0, 0.3))); o.rough = 0.85;
        }
        case 38u: {                                            // leaves of the plane trees
            let c = mix(vec3f(0.05, 0.10, 0.03), vec3f(0.13, 0.19, 0.06), fbm3(w * 1.7) * 0.7 + r * 0.3);
            o.albedo = c; o.rough = 0.7; o.through = c * 0.5;
            o.n = bump(w, n0, 3.5, 0.5);
        }
        case 39u: {                                            // bark: 0 smooth grey hornbeam, 1 fibrous red-brown redwood, 2 plated pine and cypress
            var c = vec3f(0.16, 0.155, 0.14) * (0.75 + 0.45 * fbm3(w * vec3f(4.0, 0.6, 4.0)));
            if (tone == 1.0) {
                // coast redwood: broad fibrous ridges that split and join, narrow deep furrows,
                // cinnamon where fresh, grey where weathered, black-brown in the furrows
                let ang = s.uv.x * 6.2831853;
                let along = s.uv.y * 3.4;
                let rid = redwood_bark(ang, along, s.seed);
                let e = 0.02;
                let du = redwood_bark(ang + e, along, s.seed).x - rid.x;
                let dv = redwood_bark(ang, along + e, s.seed).x - rid.x;
                let up = normalize(vec3f(0.0, 1.0, 0.0) - n0 * n0.y + vec3f(1e-4, 0.0, 0.0));
                let round = cross(up, n0);
                o.n = normalize(n0 - (round * du + up * dv * 0.3) / e * 0.05 * (0.35 + 0.65 * near));
                let fresh = vec3f(0.33, 0.15, 0.085);
                let grey = vec3f(0.26, 0.21, 0.18);
                let furrow = vec3f(0.055, 0.028, 0.018);
                c = mix(fresh, grey, smoothstep(0.3, 0.7, rid.y) * 0.8);
                c = mix(furrow, c, smoothstep(0.05, 0.42, rid.x));
                c *= 0.78 + 0.32 * rid.z;
                // moss and green algae on the shaded foot
                let foot = smoothstep(2.5, 0.2, s.local_pos.y * s.scale) * smoothstep(0.2, 0.7, rid.y);
                c = mix(c, vec3f(0.07, 0.09, 0.03), foot * 0.5);
            }
            if (tone == 2.0) {
                let plates = fbm3(w * vec3f(3.0, 1.2, 3.0));
                c = mix(vec3f(0.07, 0.055, 0.045), vec3f(0.17, 0.12, 0.09), smoothstep(0.35, 0.6, plates));
                o.n = bump(w, n0, 5.0, 0.5 * near);
            }
            o.albedo = c; o.rough = 0.85;
        }
        case 11u: { o.albedo = vec3f(0.33, 0.135, 0.070) * (0.8 + 0.4 * fbm3(w * 8.0)); }
        case 30u: {                                            // the ground: yards in the city (aux < 1.5), parks (aux >= 2)
            let park = s.aux >= 1.5;
            let dell = s.aux >= 5.5;
            var c = vec3f(s.uv, s.aux - select(select(0.0, 2.0, park), 6.0, dell));
            let lum = dot(c, vec3f(0.3, 0.55, 0.15));
            let big = fbm3(w * vec3f(0.05, 0.12, 0.05)); let fine = fbm3(w * vec3f(0.9, 1.6, 0.9));
            if (dell) {
                // the floor of the Grove: rust-brown redwood litter, moss and clover in patches
                let duff = vec3f(0.16, 0.085, 0.045) * (0.75 + 0.5 * fine);
                let moss = mix(vec3f(0.05, 0.09, 0.025), vec3f(0.09, 0.13, 0.04), fine);
                c = mix(duff, moss, 0.45 * smoothstep(0.45, 0.7, fbm3(w * 0.21)));
                o.n = bump(w, n0, 6.0, 0.35 * smoothstep(120.0, 15.0, dist));
                o.albedo = c; o.rough = 0.95;
            } else if (park) {
                // fog-fed lawns and meadows, darker under the groves, sand where it is steep
                let meadow = mix(vec3f(0.055, 0.105, 0.030), vec3f(0.115, 0.150, 0.045), big);
                let dry = vec3f(0.30, 0.25, 0.13) * (0.8 + 0.4 * fine);
                let steep = 1.0 - smoothstep(0.55, 0.85, n0.y);
                c = mix(meadow, dry, 0.25 * smoothstep(0.55, 0.8, fbm3(w * 0.03)));
                c = mix(c, vec3f(0.24, 0.20, 0.14) * (0.7 + 0.5 * fine), steep * 0.7);
                c *= 0.80 + 0.35 * fine;
                o.n = bump(w, n0, 2.2, 0.25 * smoothstep(300.0, 30.0, dist));
                o.albedo = c; o.rough = 0.95;
            } else {
                // back yards: patches of lawn, beds, paving and bare earth
                let lawn = mix(vec3f(0.07, 0.11, 0.035), vec3f(0.13, 0.15, 0.06), fine);
                let earth = vec3f(0.20, 0.16, 0.11) * (0.8 + 0.4 * fine);
                let paved = vec3f(0.36, 0.35, 0.33) * (0.85 + 0.2 * fine);
                let k = fbm3(w * vec3f(0.08, 0.2, 0.08));
                c = mix(lawn, earth, smoothstep(0.45, 0.6, k));
                c = mix(c, paved, smoothstep(0.62, 0.72, k));
                c *= 0.6 + 0.6 * lum + 0.0 * big;
                o.n = bump(w, n0, 2.2, 0.15 * smoothstep(200.0, 30.0, dist));
                o.albedo = c; o.rough = 0.9;
            }
        }
        case 40u: {                                            // painted wood of the row houses
            var c = paint(s.a);
            c *= 0.94 + 0.08 * r + 0.06 * fbm3(w * vec3f(6.0, 1.5, 6.0));
            c *= 1.0 - 0.10 * smoothstep(0.55, 0.85, vnoise(vec3f(w.x * 3.0, w.y * 0.4, w.z * 3.0))) * (1.0 - abs(n0.y));
            o.albedo = c; o.rough = 0.5; o.f0 = 0.045;
            o.n = bump(w, n0, 40.0, 0.03 * near);
        }
        case 41u: {                                            // roof strips: dark grit, tar and gravel on the flats
            var c = vec3f(0.085, 0.085, 0.09) * (0.75 + 0.5 * r) * (0.85 + 0.3 * fbm3(w * 1.5));
            if (n0.y > 0.97) { c = vec3f(0.20, 0.19, 0.18) * (0.75 + 0.4 * fbm3(w * 0.7)); }
            o.albedo = c; o.rough = 0.88; o.n = bump(w, n0, 60.0, 0.15 * near);
        }
        case 42u: {                                            // concrete sidewalk in 5 ft squares; aux = 1 on the kerb face
            var c = vec3f(0.50, 0.49, 0.46) * (0.85 + 0.25 * fbm3(w * 0.8));
            c *= 1.0 - 0.5 * grout(vec2f(w.x, w.z), 1.524, 0.006) * smoothstep(60.0, 8.0, dist) * step(s.aux, 0.5);
            c *= 1.0 - 0.25 * smoothstep(0.6, 0.85, fbm3(w * vec3f(0.3, 1.0, 0.3)));
            if (s.aux > 0.5) { c = vec3f(0.52, 0.51, 0.49) * (0.8 + 0.3 * fbm3(w * 6.0)); }
            o.albedo = c; o.rough = 0.85;
        }
        case 43u: {                                            // footings and retaining walls: board-formed concrete
            var c = vec3f(0.40, 0.385, 0.36) * (0.8 + 0.3 * fbm3(w * vec3f(0.6, 3.0, 0.6)));
            c *= 1.0 - 0.15 * step(0.85, fract(w.y / 0.15));
            o.albedo = c; o.rough = 0.9;
        }
        case 44u: {                                            // pine and cypress needles: dark, blue-green
            let c = mix(vec3f(0.025, 0.055, 0.030), vec3f(0.060, 0.095, 0.045), fbm3(w * 1.3) * 0.7 + r * 0.3);
            o.albedo = c; o.rough = 0.75; o.through = c * 0.35;
            o.n = bump(w, n0, 4.5, 0.6);
        }
        case 48u: {                                            // coast redwood sprays: deep green, a little yellow at the tips
            let c = mix(vec3f(0.030, 0.060, 0.025), vec3f(0.075, 0.110, 0.040), fbm3(w * 1.1) * 0.6 + r * 0.4);
            o.albedo = c; o.rough = 0.72; o.through = c * 0.4;
            o.n = bump(w, n0, 5.0, 0.5);
        }
        case 49u: {                                            // tree-fern and sword-fern fronds: fresh green, lit through
            let c = mix(vec3f(0.06, 0.13, 0.035), vec3f(0.13, 0.22, 0.06), fbm3(w * 2.0) * 0.6 + r * 0.4);
            o.albedo = c; o.rough = 0.6; o.through = c * 0.7;
        }
        case 45u: {                                            // street asphalt: patched, oil down the middle of each lane, double yellow line
            let off = s.uv.y;
            var c = vec3f(0.075, 0.074, 0.072) * (0.8 + 0.4 * fbm3(w * vec3f(0.3, 1.0, 0.3)));
            c *= 1.0 - 0.18 * smoothstep(0.62, 0.8, fbm3(w * 0.09));
            c *= 1.0 - 0.15 * smoothstep(0.9, 0.2, abs(abs(off) - 2.9));
            let yl = smoothstep(0.08, 0.05, abs(abs(off) - 0.12));
            c = mix(c, vec3f(0.70, 0.55, 0.12), yl * 0.85 * step(fract(s.uv.x / 300.0), 0.98));
            o.albedo = c; o.rough = 0.82; o.n = bump(w, n0, 20.0, 0.06 * near);
        }
        case 46u: {                                            // the grove path: Causeway's gravel bed, trodden, litter at the edges
            // uv = (metres along, metres across); aux = half width here
            let q = vec2f(s.uv.y, s.uv.x);
            let edge = abs(q.x) / max(s.aux, 0.3);
            let px = max(dist, 0.3) * 0.0011;
            // decomposed granite: tan fines with grey and rusty chips, rolled hard where walked
            let earth = vec3f(0.30, 0.235, 0.165) * (0.85 + 0.3 * fbm3(w * vec3f(0.6, 0.6, 0.6)));
            let line = 0.25 * s.aux * vnoise(vec3f(q.y * 0.15, 3.0, 1.0));
            let tread = exp(-pow((q.x - line) / (0.45 * s.aux), 2.0));
            let stony = clamp(0.25 + 0.45 * smoothstep(0.55, 1.0, edge) + 0.2 * smoothstep(0.45, 0.75, fbm3(w * 0.8)), 0.0, 0.85);
            let p2 = vec2f(w.x, w.z);
            let bed = gravel_bed(p2, px, 0.036, stony, 0.3 + 0.6 * tread, earth * (1.0 + 0.22 * tread), 7u);
            var c = bed.c;
            // shoe prints, faint, over each other in the walked line
            let step = floor(q.y / 0.36);
            let sid = rh(vec2<i32>(i32(step), 3), 41u);
            let side = select(-0.11, 0.11, (i32(step) & 1) == 0);
            let d = vec2f(q.x - line - side - 0.05 * (rf(sid, 1u) - 0.5), (fract(q.y / 0.36) - 0.5) * 0.36) / vec2f(0.055, 0.13);
            let shoe = ss(1.0, 0.75, length(d)) * tread * rf(sid, 2u) * keep(0.03, px);
            c *= 1.0 - 0.10 * shoe;
            // redwood needles and fronds drift in from the edges and lie along the dips
            let ragged = edge + 0.35 * (fbm3(w * vec3f(1.3, 1.3, 1.3)) - 0.5) + 0.12 * (vnoise(w * 7.0) - 0.5);
            let litter = smoothstep(0.62, 0.95, ragged) + 0.35 * smoothstep(0.6, 0.85, fbm3(w * 2.2)) * (1.0 - tread);
            let needles = vnoise(vec3f(w.x * 38.0 + w.z * 11.0, 0.0, w.z * 38.0 - w.x * 13.0));
            let duff = vec3f(0.17, 0.085, 0.045) * (0.7 + 0.6 * needles);
            c = mix(c, duff, clamp(litter, 0.0, 1.0));
            // the slope of that height tips the normal
            let e = max(px * 2.0, 0.004);
            let hx = gravel_bed(p2 + vec2f(e, 0.0), px, 0.036, stony, 0.3 + 0.6 * tread, earth, 7u).h;
            let hz = gravel_bed(p2 + vec2f(0.0, e), px, 0.036, stony, 0.3 + 0.6 * tread, earth, 7u).h;
            let g = vec2f(hx - bed.h, hz - bed.h) / e * smoothstep(30.0, 4.0, dist);
            o.n = normalize(n0 - vec3f(g.x, 0.0, g.y) * 0.9);
            o.albedo = c; o.rough = mix(bed.rough, 0.95, clamp(litter, 0.0, 1.0));
        }
        case 47u: {                                            // flagstone (Circle of Friends) and boulders: buff and grey sandstone
            var c = mix(vec3f(0.40, 0.36, 0.30), vec3f(0.30, 0.29, 0.27), fbm3(w * 0.7));
            c *= 0.8 + 0.3 * fbm3(w * 6.0);
            if (tone == 1.0) { c = mix(vec3f(0.27, 0.26, 0.24), vec3f(0.16, 0.18, 0.12), smoothstep(0.4, 0.8, fbm3(w * 1.5))); }
            o.albedo = c; o.rough = 0.8; o.n = bump(w, n0, 9.0, 0.3 * near);
        }
        case 31u: {                                            // painted bridge steel: International Orange
            // the paint chip (CMYK 0/69/100/6, about #F04A00), a little dulled by fog and salt
            var c = vec3f(0.62, 0.062, 0.020);
            if (tone == 1.0) { c = vec3f(0.80, 0.78, 0.62); }   // lamp glass
            c *= 0.90 + 0.16 * fbm3(w * vec3f(1.5, 0.6, 1.5));
            var n = n0;
            if (tone == 7.0) {
                // tower plate: flat plates on 3.5 ft cells, butt seams with double rows of rivets
                // every 4 in, the courses staggered up the leg
                let a = abs(n0);
                var u = w.x;
                var vv = w.y;
                var tu = vec3f(1.0, 0.0, 0.0);
                var tv = vec3f(0.0, 1.0, 0.0);
                if (a.x > a.z && a.x > a.y) { u = w.z; tu = vec3f(0.0, 0.0, 1.0); }
                if (a.y > a.x && a.y > a.z) { vv = w.z; tv = vec3f(0.0, 0.0, 1.0); }
                let cw = 1.0668;
                let ch = 3.2004;
                let row = floor(vv / ch);
                let uu = u / cw + 0.5 * (row - 2.0 * floor(row * 0.5));
                let su = abs(fract(uu + 0.5) - 0.5) * cw;           // to the nearest upright seam
                let sv = abs(fract(vv / ch + 0.5) - 0.5) * ch;       // to the nearest course seam
                let seam_fade = smoothstep(260.0, 40.0, dist);
                let seam = (1.0 - smoothstep(0.004, 0.012, min(su, sv))) * seam_fade;
                c *= 1.0 - 0.45 * seam;
                // rivets: two rows 2.5 in either side of every seam, 4 in apart
                let rv_fade = smoothstep(45.0, 8.0, dist);
                if (rv_fade > 0.0) {
                    let pitch = 0.1016;
                    var best = 1.0;
                    var off = vec2f(0.0);
                    // upright seams
                    let du = (fract(uu + 0.5) - 0.5) * cw;
                    for (var k = -1; k <= 1; k = k + 2) {
                        let ru = du - f32(k) * 0.0635;
                        let rvv = (fract(vv / pitch) - 0.5) * pitch;
                        let d = length(vec2f(ru, rvv));
                        if (d < best) { best = d; off = vec2f(ru, rvv); }
                    }
                    // course seams
                    let dv = (fract(vv / ch + 0.5) - 0.5) * ch;
                    for (var k = -1; k <= 1; k = k + 2) {
                        let rvv = dv - f32(k) * 0.0635;
                        let ru = (fract(u / pitch) - 0.5) * pitch;
                        let d = length(vec2f(ru, rvv));
                        if (d < best) { best = d; off = vec2f(ru, rvv); }
                    }
                    let head = 0.019;
                    if (best < head) {
                        let tilt = off / head * 0.8 * rv_fade;
                        n = normalize(n0 + tu * tilt.x + tv * tilt.y);
                        c *= 1.0 + 0.10 * rv_fade;
                    }
                    if (best < head * 1.25 && best >= head) { c *= 1.0 - 0.35 * rv_fade; }
                }
                // each plate is a touch out of flat, and paint runs dark from the seams
                c *= 1.0 - 0.06 * vnoise(vec3f(floor(uu) * 3.1, row * 1.7, 4.0));
                c *= 1.0 - 0.10 * smoothstep(0.08, 0.0, sv) * step(fract(vv / ch), 0.5) * seam_fade;
            }
            if (tone == 8.0) {
                // suspender rope: six strands laid round a core, paint filling the valleys
                let th = atan2(n0.z, n0.x);
                let lay = 0.44;
                let sp = fract(w.y / lay * 6.0 + th * 6.0 / 6.2831853);
                let valley = smoothstep(0.30, 0.0, abs(sp - 0.5) - 0.2);
                let rope_fade = smoothstep(60.0, 6.0, dist);
                c *= 1.0 - 0.40 * valley * rope_fade;
                let side = normalize(cross(vec3f(0.0, 1.0, 0.0), n0) + vec3f(1e-4, 0.0, 0.0));
                n = normalize(n0 + side * (sp - 0.5) * 0.9 * rope_fade);
            }
            // paint chalks where the sun and fog work on it, grime gathers under ledges
            let chalk = smoothstep(0.45, 0.85, fbm3(w * vec3f(0.9, 0.25, 0.9) + r * 5.0));
            c = mix(c, c * vec3f(1.12, 1.25, 1.30), chalk * 0.30);
            c *= 1.0 - 0.22 * smoothstep(0.0, -0.8, n0.y) - 0.15 * smoothstep(0.55, 0.85, vnoise(vec3f(w.x * 2.0, w.y * 0.15, w.z * 2.0)));
            o.albedo = c; o.rough = 0.48 + 0.18 * chalk; o.f0 = 0.045;
            o.n = bump(w, n, 18.0, 0.05 * near);
        }
        case 32u: {                                            // road: asphalt, lane lines, wheel tracks
            var c = vec3f(0.050, 0.048, 0.046) * (0.85 + 0.3 * fbm3(w * vec3f(0.4, 1.0, 1.6)));
            let lane = 62.0 * 0.3048 / 6.0;
            let k = w.z / lane + 3.0;
            let edge = abs(fract(k + 0.5) - 0.5) * lane;
            let dash = step(0.62, fract(w.x / 12.2));
            let inner = abs(k - 3.0) > 0.5 && abs(k) > 0.4 && abs(k - 6.0) > 0.4;
            if (inner && edge < 0.07 && dash > 0.5) { c = vec3f(0.62, 0.60, 0.55); }
            let track = abs(fract(k) - 0.5);
            c *= 1.0 - 0.18 * smoothstep(0.3, 0.2, abs(track - 0.25));
            o.albedo = c; o.rough = 0.78; o.n = bump(w, n0, 30.0, 0.05 * near);
        }
        default: { o.albedo = vec3f(0.03); }
    }
    return o;
}

fn pool_normal(w: vec3f) -> vec3f {
    let q = vec3f(w.x, 0.0, w.z);
    let e = 0.12;
    let f = vec2f(vnoise(q * 1.3 + 2.0), vnoise(q * 1.3 + 40.0)) - 0.5;
    let g = vec2f(vnoise(q * 4.2 + 7.0), vnoise(q * 4.2 + 80.0)) - 0.5;
    return normalize(vec3f(f.x * 0.030 + g.x * 0.020, 1.0, f.y * 0.030 + g.y * 0.020)) + 0.0 * e;
}
fn sea_normal(w: vec3f, n0: vec3f, dist: f32) -> vec3f {
    var g = vec2f(0.0); var a = 0.07; var f = 0.42;
    for (var i = 0; i < 6; i = i + 1) {
        let q = vec3f((w.x * 0.8 + w.z * 0.45) * f, f32(i) * 3.0, (w.z - w.x * 0.3) * f * 1.5);
        g += (vec2f(vnoise(q), vnoise(q + 53.0)) - 0.5) * a * smoothstep(300.0 / f, 25.0 / f, dist);
        a *= 0.86; f *= 1.95;
    }
    return normalize(n0 + vec3f(g.x, 0.0, g.y) * 1.5);
}

fn scatter_gbuffer(s: ScatterSurface, n0: vec3f) -> GBufferOut {
    let cam = frame.cam_pos_proj_scale.xyz;
    let p = s.world_pos;
    if (env.lo.w > 0.5 && p.y < env.misc.w - 0.01) { discard; }
    let dist = distance(cam, p);
    let v = (cam - p) / dist;
    let l = normalize(SUN);
    let turn = 6.2831853 * h3(vec3i(floor(p * 1931.0)));
    var o: GBufferOut;
    if (s.material == 20u) {                                   // a pane
        let r = h1(s.seed);
        // rolled glass: a little lens in every pane
        let n = bump(p + r * 40.0, n0, 1.4, 0.012);
        let ndv = max(dot(n, v), 1e-3);
        let F = 0.05 + 0.90 * pow(1.0 - ndv, 5.0);
        let grime = clamp(0.10 + 0.16 * r * r + 0.40 * smoothstep(0.45, 0.8, fbm3(vec3f(p.x * 2.1, p.y * 0.35, p.z * 0.7) + r * 7.0))
            + 0.30 * smoothstep(0.62, 0.9, vnoise(p * vec3f(0.35, 0.2, 0.35))), 0.0, 0.8);
        let home = inside(cam);
        let d = reflect(-v, n);
        var seen = sky(normalize(vec3f(d.x, abs(d.y) + 0.002, d.z)));
        if (d.y < 0.0) { seen = mix(vec3f(0.11, 0.15, 0.16), vec3f(0.30, 0.33, 0.34), pow(1.0 - abs(d.y), 3.0)); }
        // seen from the hall the pane reflects the dimmer room
        seen = mix(seen, vec3f(0.30, 0.29, 0.26), home);
        let sun = sun_at(p + n0 * 0.05, n0, turn).x;
        let face = abs(dot(n0, l));
        // dust glows with the light that falls on it, more so towards the sun
        let glow = SUN_COL * sun * face * (0.10 + 0.55 * pow(max(dot(-v, l), 0.0), 6.0)) + sky(vec3f(0.0, 1.0, 0.0)) * 0.42;
        let hv = normalize(l + v);
        let spark = pow(max(dot(n, hv), 0.0), 2600.0) * 26.0 * sun * (1.0 - home);
        o.color = vec4f(seen * F * mix(1.0, 0.75, grime) + glow * grime * vec3f(0.55, 0.56, 0.50) + SUN_COL * spark, 1.0);
        o.nrm = vec4f(n, (1.0 - F) * (1.0 - 0.72 * grime));
        return o;
    }
    if (s.material == 21u) {                                   // water
        let sea = s.a > 0.5;
        var n = pool_normal(p);
        if (sea) { n = sea_normal(p, n0, dist); }
        let sun = sun_at(p, vec3f(0.0, 1.0, 0.0), turn);
        let hv = normalize(l + v);
        let soft = select(900.0, 260.0, sea);
        let spark = pow(max(dot(n, hv), 0.0), soft) * select(34.0, 9.0, sea) * sun.x * mix(0.6, 1.0, sun.y);
        let F = 0.02 + 0.98 * pow(1.0 - max(dot(n, v), 0.02), 5.0);
        var add = SUN_COL * spark * max(F, 0.04);
        var kind = 2.0; var body = 0.0;
        if (sea) {
            kind = 3.0;
            let crest = n0.y;
            let lit = 0.55 + 0.45 * sun.x;
            var c = mix(vec3f(0.012, 0.040, 0.050), vec3f(0.035, 0.115, 0.110), smoothstep(-0.35, 0.45, p.y - env.misc.w)) * lit;
            // foam: a lacy edge along the shore and streaks behind breaking crests
            let shore = 0.0;
            let lace = 1.0 - abs(2.0 * fbm3(vec3f(p.x * 0.55, 3.0, p.z * 0.8) + 2.0 * vnoise(p * 0.3)) - 1.0);
            let fine = fbm3(p * 3.1);
            let band = smoothstep(0.55, 0.95, sin(p.z * 0.42 + 4.0 * vnoise(vec3f(p.x * 0.05, 1.0, p.z * 0.05))) * 0.5 + 0.5);
            var foam = shore * (0.35 + 0.65 * band) * smoothstep(0.80, 0.97, lace + 0.16 * fine + 0.18 * shore);
            foam = max(foam, smoothstep(0.93, 1.0, lace) * smoothstep(0.60, 0.72, vnoise(vec3f(p.x * 0.05, 0.0, p.z * 0.16))) * 0.5 * smoothstep(300.0, 60.0, dist));
            body = clamp(foam, 0.0, 1.0);
            let white = vec3f(0.70, 0.73, 0.72) * (SUN_COL * 0.16 * sun.x + vec3f(0.42, 0.48, 0.55));
            add = add * (1.0 - body) + mix(c * (1.0 - F), white, body);
        }
        o.color = vec4f(add, kind);
        o.nrm = vec4f(n, body);
        return o;
    }
    let k = look(s, n0, v, dist);
    let n = k.n;
    let home = inside(p);
    var back = 0.0;
    var ndl = max(dot(n, l), 0.0) * smoothstep(-0.02, 0.06, dot(n0, l));
    if (k.through.g + k.through.r > 0.0) { back = max(-dot(n0, l), 0.0); }
    var sun = 0.0;
    if (ndl > 0.0 || back > 0.0) {
        let q = sun_at(p, select(n0, -n0, back > 0.0), turn);
        // a third of the sun is lost in dusty glass
        sun = q.x * mix(0.64, 1.0, q.y);
    }
    let under = smoothstep(0.0, -0.05, p.y - -0.22) * home;
    if (under > 0.0) {
        let depth = -0.22 - p.y;
        sun *= mix(1.0, 0.45 + 1.15 * net((p.xz - l.xz / l.y * depth) * 1.1), smoothstep(0.0, 0.5, depth));
    }
    // sky light, each direction with its own shadow map
    var amb = vec3f(0.0); var open = 0.0; var total = 0.0;
    let texel = 2.24 * env.misc.x / SKY_SIZE;
    let jit = vec2f(cos(turn), sin(turn)) * 1.2 / SKY_SIZE;
    for (var i = 0u; i < SKY_VIEWS_U; i = i + 1u) {
        let d = env.sky_dir[i].xyz;
        let c = dot(n, d);
        let c0 = dot(n0, d);
        total += max(c0, 0.0);
        if (c <= 0.0 || c0 <= 0.0) { continue; }
        let q = env.sky_vp[i] * vec4f(p + n0 * texel * 1.3 + d * texel * 0.6, 1.0);
        var vis = 1.0;
        if (max(max(abs(q.x), abs(q.y)), q.z) < 0.995) {
            vis = textureSampleCompareLevel(sky_maps, cmp, q.xy * vec2f(0.5, -0.5) + 0.5 + jit, i, q.z);
        }
        amb += sky(d) * (c * vis); open += c0 * vis;
    }
    amb *= 2.0 / f32(SKY_VIEWS_U) * 0.86 * mix(1.0, 0.80, home);
    open = open / max(total, 1e-3);
    // light thrown back by floors, water and walls: warm and plentiful in the hall
    let down = clamp(0.5 - 0.5 * n.y, 0.0, 1.0);
    let side = 1.0 - abs(n.y);
    amb += mix(vec3f(0.17, 0.165, 0.15) * (0.6 + down), vec3f(0.33, 0.315, 0.27) * (0.70 * down + 0.42 * side + 0.22), home);
    amb *= k.occ * (1.0 + 0.9 * under);

    let ndv = max(dot(n, v), 1e-3);
    let hv = normalize(l + v);
    let ndh = max(dot(n, hv), 0.0);
    let a = k.rough * k.rough;
    let den = ndh * ndh * (a * a - 1.0) + 1.0;
    let D = a * a / (3.14159 * den * den + 1e-6);
    let V = 0.25 / (mix(ndv, 1.0, a) * mix(max(ndl, 0.02), 1.0, a) + 0.05);
    let Fs = k.f0 + (1.0 - k.f0) * pow(1.0 - max(dot(hv, v), 0.0), 5.0);
    let spec = min(D * V, 60.0) * Fs * ndl;
    let gloss = 1.0 - k.rough;
    let F = k.f0 + (max(gloss, k.f0) - k.f0) * pow(1.0 - ndv, 5.0);
    let r = reflect(-v, n);
    var mirror = sky(normalize(vec3f(r.x, abs(r.y) + 0.001, r.z)));
    if (r.y < 0.0) { mirror = vec3f(0.20, 0.20, 0.18); }
    mirror = mix(mirror, mix(vec3f(0.34, 0.33, 0.29), mirror * 0.8, open), home);
    let env_spec = mix(mirror, amb * 0.9 + 0.03, smoothstep(0.12, 0.6, k.rough)) * F * mix(open, 1.0, 0.35);
    var c = k.albedo * (SUN_COL * ndl * sun + amb) + k.through * SUN_COL * back * sun * 0.7 + k.through * 0.25 * amb;
    let metal = select(vec3f(1.0), k.albedo / max(k.albedo.r, 1e-3), s.material == 12u);
    c += (SUN_COL * spec * sun + env_spec) * metal;
    o.color = vec4f(c, 1.0);
    o.nrm = vec4f(n, 0.0);
    return o;
}
