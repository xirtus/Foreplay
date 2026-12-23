// SPDX-License-Identifier: MPL-2.0
// The concrete, plaster, planting and lagoon of the Palace of Fine Arts, and their light (after iron_glass/material.wgsl): sun with soft shadows that is dimmed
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

fn look(s: ScatterSurface, n0: vec3f, v: vec3f, dist: f32) -> Look {
    let w = s.world_pos;
    let r = h1(s.seed); let r2 = h1(s.seed + 3u);
    let near = smoothstep(26.0, 6.0, dist);
    let tone = floor(s.a + 0.1);
    var o = Look(vec3f(0.4), 0.8, 0.04, 1.0, n0, vec3f(0.0));
    switch s.material {
        case 0u: {                                             // cast concrete, blasted to look like travertine
            // 0 buff, 1 russet columns, 2 pale and rain-washed, 3 grey with age
            var c = mix(vec3f(0.355, 0.252, 0.176), vec3f(0.420, 0.312, 0.226), r);
            if (tone == 1.0) { c = mix(vec3f(0.310, 0.142, 0.120), vec3f(0.375, 0.182, 0.156), r2); }
            if (tone == 2.0) { c = vec3f(0.385, 0.350, 0.290); }
            if (tone == 3.0) { c = vec3f(0.36, 0.33, 0.275); }
            if (tone == 4.0) { c = mix(vec3f(0.400, 0.278, 0.165), vec3f(0.460, 0.332, 0.210), r); }
            // clouds in the mix and the beds it was poured in
            c *= 0.78 + 0.40 * fbm3(w * vec3f(0.9, 1.6, 0.9));
            let bed = vnoise(vec3f(w.x * 0.7, w.y * 9.0, w.z * 0.7));
            c *= 0.93 + 0.13 * bed;
            // pits, longer than high
            let q = w * vec3f(48.0, 96.0, 48.0);
            let pit = smoothstep(0.70, 0.86, vnoise(q)) * smoothstep(0.40, 0.62, vnoise(w * vec3f(2.0, 7.0, 2.0)));
            let pitted = pit * smoothstep(30.0, 7.0, dist);
            c *= 1.0 - 0.45 * pitted;
            // rain: pale crowns, grey runs under the ledges, black growth where it stays damp
            let up = smoothstep(0.35, 0.9, n0.y);
            let wall = 1.0 - abs(n0.y);
            let run = smoothstep(0.52, 0.80, vnoise(vec3f(w.x * 1.9, w.y * 0.13, w.z * 1.9)) * 0.72 + 0.28 * vnoise(vec3f(w.x * 6.5, w.y * 0.4, w.z * 6.5)));
            c = mix(c, vec3f(dot(c, vec3f(0.33))) * vec3f(0.60, 0.53, 0.44), run * wall * select(0.62, 0.25, tone == 1.0));
            c = mix(c, vec3f(0.17, 0.16, 0.13), up * smoothstep(0.42, 0.72, fbm3(w * 1.3)) * select(0.60, 0.30, tone == 2.0));
            let damp = smoothstep(1.3, -0.2, w.y + 0.9 * vnoise(w * 1.1)) * wall;
            c = mix(c, c * vec3f(0.50, 0.52, 0.42), damp * 0.7);
            o.albedo = c; o.rough = 0.80; o.f0 = 0.035;
            o.n = bump(w, n0, 34.0, 0.10 * near);
            o.n = bump(w, o.n, 7.0, 0.05 * smoothstep(60.0, 15.0, dist));
        }
        case 1u: {                                             // plaster inside the dome: 0 umber ribs, 1 cream fields
            // sides of the steps keep the dust and get little light
            let face = dot(n0, normalize(vec3f(0.0, 24.9, 0.0) - w));
            var c = vec3f(0.185, 0.112, 0.064) * (0.72 + 0.5 * fbm3(w * vec3f(1.3, 1.3, 1.3))) * mix(0.35, 1.15, smoothstep(0.2, 0.95, face));
            if (tone == 1.0) { c = vec3f(0.47, 0.435, 0.37) * (0.90 + 0.14 * fbm3(w * 0.5)); }
            o.albedo = c; o.rough = 0.66;
        }
        case 2u: {                                             // stucco of the hall
            var c = vec3f(0.36, 0.29, 0.205) * (0.82 + 0.3 * fbm3(w * 0.8));
            if (tone == 2.0) { c = vec3f(0.20, 0.205, 0.20) * (0.8 + 0.4 * fbm3(w * vec3f(0.4, 1.0, 0.4))); }
            o.albedo = c; o.rough = 0.8;
        }
        case 3u: {                                             // rubble of the bank
            var c = mix(vec3f(0.15, 0.135, 0.112), vec3f(0.30, 0.265, 0.215), r) * (0.62 + 0.7 * fbm3(s.local_pos * 5.0 + r * 9.0));
            c = mix(c, vec3f(0.055, 0.065, 0.030), smoothstep(-0.55, -0.98, w.y + 0.25 * vnoise(w * 4.0)));
            o.albedo = c; o.rough = 0.85; o.n = bump(s.local_pos + r * 7.0, n0, 9.0, 0.25);
        }
        case 40u: {                                            // bark
            var c = mix(vec3f(0.115, 0.075, 0.050), vec3f(0.21, 0.155, 0.115), r) * (0.55 + 0.9 * vnoise(vec3f(s.uv.x * 26.0, s.uv.y * 3.0, r * 9.0)));
            o.albedo = c; o.rough = 0.92;
        }
        case 41u: {                                            // leaves; s.a says which plant
            var c = vec3f(0.055, 0.115, 0.030);                 // 0 broad leaves
            if (tone == 1.0) { c = vec3f(0.030, 0.066, 0.026); } // redwood and pine
            if (tone == 2.0) { c = vec3f(0.080, 0.112, 0.040); } // willow
            if (tone == 3.0) { c = vec3f(0.075, 0.032, 0.030); } // purple plum
            if (tone == 4.0) { c = vec3f(0.040, 0.072, 0.024); } // hedge and beds
            if (tone == 5.0) { c = vec3f(0.46, 0.40, 0.30); }    // plumes of pampas grass
            c *= 0.60 + 0.85 * s.aux; c *= 0.85 + 0.3 * r;
            o.albedo = c; o.rough = 0.55; o.through = c * vec3f(0.9, 1.0, 0.45);
        }
        case 42u: {                                            // grass
            let c = mix(vec3f(0.060, 0.105, 0.026), vec3f(0.135, 0.165, 0.050), r) * (0.45 + 0.75 * s.uv.y);
            o.albedo = c; o.rough = 0.6; o.through = c;
            o.n = normalize(n0 + vec3f(0.0, 1.2, 0.0));
        }
        case 11u: { o.albedo = vec3f(0.30, 0.29, 0.27) * (0.8 + 0.4 * fbm3(w * 8.0)); }
        case 30u: {                                            // ground: lawn, beds, paths, mud under the water
            // uv.x: share of path, uv.y: share of bed, the rest is lawn
            let fine = vnoise(w * 23.0); let big = fbm3(w * vec3f(0.35, 0.35, 0.35));
            var lawn = mix(vec3f(0.060, 0.098, 0.026), vec3f(0.130, 0.140, 0.048), big) * (0.62 + 0.7 * fine);
            var path = vec3f(0.30, 0.265, 0.215) * (0.78 + 0.28 * big + 0.16 * fine);
            let bed = vec3f(0.070, 0.048, 0.030) * (0.5 + 1.0 * fine);
            let e = 0.22 * (fbm3(w * 2.6) - 0.5);
            var c = mix(lawn, bed, smoothstep(0.42, 0.58, s.uv.y + e));
            c = mix(c, path, smoothstep(0.45, 0.55, s.uv.x + e * 0.35));
            if (s.aux > 0.5) {                                  // paved floor under the dome: big slabs
                let g = abs(fract(w.xz / 1.52) - 0.5) * 1.52;
                let line = smoothstep(0.745, 0.756, max(g.x, g.y));
                let id = h3(vec3i(vec3f(floor(w.xz / 1.52), 3.0)));
                c = mix(vec3f(0.29, 0.255, 0.205), vec3f(0.36, 0.32, 0.265), id) * (0.80 + 0.35 * fbm3(w * 1.4)) * (1.0 - 0.45 * line * smoothstep(60.0, 20.0, dist));
            }
            let wet = smoothstep(-0.55, -1.0, w.y);
            c = mix(c, vec3f(0.040, 0.042, 0.022), wet);
            o.n = bump(w, n0, 9.0, 0.16 * near * (1.0 - s.aux));
            o.albedo = c; o.rough = 0.92;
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
