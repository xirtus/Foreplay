// SPDX-License-Identifier: MPL-2.0
// Painted row houses of San Francisco and their street, and their light (after golden_gate/material.wgsl): sun with soft shadows that is dimmed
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

fn look(s: ScatterSurface, n0: vec3f, v: vec3f, dist: f32) -> Look {
    let w = s.world_pos;
    let r = h1(s.seed);
    let near = smoothstep(26.0, 6.0, dist);
    var o = Look(vec3f(0.4), 0.8, 0.04, 1.0, n0, vec3f(0.0));
    switch s.material {
        case 3u: {                                             // painted wood
            var c = paint(s.a);
            c *= 0.94 + 0.08 * r + 0.06 * fbm3(w * vec3f(6.0, 1.5, 6.0));
            c *= 1.0 - 0.10 * smoothstep(0.55, 0.85, vnoise(vec3f(w.x * 3.0, w.y * 0.4, w.z * 3.0))) * (1.0 - abs(n0.y));
            o.albedo = c; o.rough = 0.5; o.f0 = 0.045;
            o.n = bump(w, n0, 40.0, 0.03 * near);
        }
        case 2u: {                                             // raw timber: deck, floors
            o.albedo = vec3f(0.30, 0.22, 0.15) * (0.8 + 0.4 * fbm3(w * 3.0)); o.rough = 0.8;
        }
        case 6u: {                                             // roof strips: dark grit
            var c = vec3f(0.085, 0.085, 0.09) * (0.75 + 0.5 * r) * (0.85 + 0.3 * fbm3(w * 1.5));
            o.albedo = c; o.rough = 0.88; o.n = bump(w, n0, 60.0, 0.15 * near);
        }
        case 8u: {                                             // lead and tin
            o.albedo = vec3f(0.22, 0.23, 0.24) * (0.8 + 0.3 * fbm3(w * 2.0)); o.rough = 0.5; o.f0 = 0.06;
        }
        case 4u: {                                             // brass, iron finials
            o.albedo = vec3f(0.55, 0.40, 0.16); o.rough = 0.35; o.f0 = 0.5;
        }
        case 5u: {                                             // cast iron
            o.albedo = vec3f(0.05, 0.05, 0.05); o.rough = 0.5; o.f0 = 0.1;
        }
        case 11u: {                                            // brick
            let q = vec2f(w.x + w.z, w.y);
            let row = floor(q.y / 0.075);
            let bx = fract(q.x / 0.215 + 0.5 * (row - 2.0 * floor(row * 0.5)));
            var c = vec3f(0.40, 0.16, 0.10) * (0.8 + 0.3 * h3(vec3i(i32(row), i32(floor(q.x / 0.215)), 3)));
            if (fract(q.y / 0.075) < 0.13 || bx < 0.05) { c = vec3f(0.45, 0.43, 0.40); }
            o.albedo = c; o.rough = 0.85;
        }
        case 12u: {                                            // concrete sidewalk in 5 ft squares
            var c = vec3f(0.50, 0.49, 0.46) * (0.85 + 0.25 * fbm3(w * 0.8));
            c *= 1.0 - 0.5 * grout(w.xz, 1.524, 0.006) * smoothstep(60.0, 8.0, dist);
            o.albedo = c; o.rough = 0.85;
        }
        case 13u: {                                            // asphalt
            var c = vec3f(0.07, 0.07, 0.072) * (0.8 + 0.4 * fbm3(w * vec3f(0.6, 1.0, 0.6)));
            if (abs(w.z - s.a) < 0.06 && fract(w.x / 9.0) < 0.45) { c = vec3f(0.65, 0.58, 0.30); }
            o.albedo = c; o.rough = 0.8;
        }
        case 14u: {                                            // lawn of the square
            var c = mix(vec3f(0.06, 0.12, 0.03), vec3f(0.14, 0.20, 0.05), fbm3(w * 0.4));
            c *= 0.8 + 0.4 * vnoise(w * 6.0);
            o.albedo = c; o.rough = 0.9; o.n = bump(w, n0, 9.0, 0.3);
        }
        case 15u: {                                            // granite kerb
            o.albedo = vec3f(0.55, 0.54, 0.52) * (0.8 + 0.3 * fbm3(w * 6.0)); o.rough = 0.7;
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
    c += SUN_COL * spec * sun + env_spec;
    o.color = vec4f(c, 1.0);
    o.nrm = vec4f(n, 0.0);
    return o;
}
