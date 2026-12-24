// SPDX-License-Identifier: MPL-2.0
// What the monuments of Giza and their desert are made of, and their light (after iron_glass/material.wgsl): sun with soft shadows that is dimmed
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

// Stones that lie about on a grid of `cell` metres: how much of one is here, which way its side
// leans, and a number of its own.
fn pebble(p: vec2f, cell: f32, share: f32) -> vec4f {
    let q = p / cell;
    let id = floor(q);
    let k = bitcast<u32>(i32(id.x)) * 73856093u ^ bitcast<u32>(i32(id.y)) * 19349663u;
    if (h1(k) > share) { return vec4f(0.0); }
    let r = 0.16 + 0.20 * h1(k + 1u);
    let d = q - id - vec2f(mix(r, 1.0 - r, h1(k + 2u)), mix(r, 1.0 - r, h1(k + 3u)));
    let turn = 6.2831853 * h1(k + 4u);
    let e = vec2f(d.x * cos(turn) + d.y * sin(turn), (d.y * cos(turn) - d.x * sin(turn)) * (1.0 + h1(k + 5u)));
    // five broken sides
    let a = atan2(e.y, e.x);
    let far = length(e) / r * (1.0 + 0.16 * cos(a * 5.0 + turn) + 0.10 * cos(a * 3.0 - turn));
    let lean = normalize(d + 1e-5) * smoothstep(0.35, 0.95, far);
    return vec4f(smoothstep(1.0, 0.86, far), lean.x, lean.y, h1(k + 6u));
}

// 1 where the stones have stood in the open since the casing went, 0 for the new pyramid and cuts.
const WEATHERED: f32 = WEATHERED_HERE;

fn look(s: ScatterSurface, n0: vec3f, v: vec3f, dist: f32) -> Look {
    let w = s.world_pos;
    let near = smoothstep(26.0, 6.0, dist);
    let tone = floor(s.a + 0.1);
    // living rock is one stone, however it is cut
    let r = select(h1(s.seed), 0.45, tone == 3.0);
    let r2 = select(h1(s.seed + 3u), 0.5, tone == 3.0);
    var o = Look(vec3f(0.4), 0.8, 0.04, 1.0, n0, vec3f(0.0));
    switch s.material {
        case 1u, 3u: {                                         // limestone; a: 0 core, 1 casing, 2 lining, 3 rock
            // Mokattam stone: buff to ochre, full of coin-sized fossils, laid down in thin beds
            let bed = vnoise(vec3f(w.x * 0.05, w.y * 5.5 + r * 60.0, w.z * 0.05));
            var c = mix(vec3f(0.36, 0.275, 0.185), vec3f(0.53, 0.435, 0.32), clamp(0.25 + 0.55 * r + 0.35 * (bed - 0.5), 0.0, 1.0));
            var rough = 0.92;
            if (tone == 1.0) {
                // Tura casing: fine white stone, rubbed smooth, every block a shade of its own
                c = mix(vec3f(0.70, 0.665, 0.585), vec3f(0.80, 0.775, 0.71), r) * (0.94 + 0.10 * fbm3(w * 0.7));
                c *= 1.0 - 0.10 * smoothstep(0.55, 0.8, vnoise(vec3f(w.x * 1.6, w.y * 0.10, w.z * 1.6)));
                rough = 0.52;
                o.n = bump(w, n0, 3.0, 0.012);
                if (fract(s.a + 0.1) > 0.4) {
                    // four and a half thousand years of sun and blown sand: buff, streaked, flaked
                    let flake = smoothstep(0.48, 0.70, fbm3(w * vec3f(0.9, 1.5, 0.9) + r * 5.0));
                    let run = smoothstep(0.45, 0.75, vnoise(vec3f(w.x * 1.1, w.y * 0.16, w.z * 1.1)));
                    c = mix(c * vec3f(0.70, 0.62, 0.49), vec3f(0.38, 0.30, 0.20), 0.65 * flake);
                    c *= 1.0 - 0.28 * run;
                    rough = 0.85;
                    o.n = bump(w, n0, 2.2, 0.16 * smoothstep(220.0, 30.0, dist));
                    o.n = bump(w, o.n, 11.0, 0.16 * smoothstep(50.0, 10.0, dist));
                }
            } else if (tone == 2.0) {
                c = mix(vec3f(0.52, 0.445, 0.34), vec3f(0.64, 0.565, 0.45), r) * (0.88 + 0.2 * fbm3(w * 2.0));
                rough = 0.75;
                if (fract(s.a + 0.1) > 0.4) {
                    c = mix(vec3f(0.36, 0.275, 0.175), vec3f(0.53, 0.43, 0.295), r) * (0.72 + 0.5 * fbm3(w * 2.6 + r * 7.0));
                    rough = 0.9;
                }
                o.n = bump(w, n0, 9.0, 0.05 * near);
            } else {
                // The skin of old limestone: a dark crust where rain and dust have baked for ages,
                // pale yellow where a piece broke off since, streaks where water runs down, dust on
                // every ledge. Inside the pyramid there is no crust.
                let open = f32(tone == 0.0 || tone == 5.0) * WEATHERED;
                let mid = smoothstep(190.0, 25.0, dist);
                let own = mix(vec3f(0.385, 0.300, 0.215), vec3f(0.56, 0.465, 0.345), clamp(0.15 + 0.6 * r + 0.5 * (bed - 0.5), 0.0, 1.0));
                let fresh = mix(vec3f(0.60, 0.485, 0.325), vec3f(0.63, 0.545, 0.43), r2);
                let crust = mix(vec3f(0.150, 0.106, 0.077), vec3f(0.265, 0.197, 0.146), fbm3(w * 2.3 + r * 9.0));
                let side = 1.0 - smoothstep(0.45, 0.85, abs(n0.y));
                let grown = fbm3(w * vec3f(0.85, 1.3, 0.85) + r * 31.0) + 0.30 * (r2 - 0.5) + 0.10 * vnoise(w * 9.0);
                c = mix(own, crust, open * side * 0.90 * smoothstep(0.30, 0.50, grown));
                // flakes with sharp borders
                let flake = smoothstep(0.60, 0.63, fbm3(w * vec3f(1.5, 2.2, 1.5) + r * 17.0));
                c = mix(c, fresh, open * flake * 0.85);
                c = mix(c, fresh * 0.95, open * 0.75 * smoothstep(0.30, 0.85, s.aux + 0.25 * (vnoise(w * 7.0) - 0.5)));
                // pale runs of lime from the joint above
                let run = smoothstep(0.62, 0.80, vnoise(vec3f(w.x * 5.5 + w.z * 5.5, w.y * 0.45, r * 40.0)));
                c = mix(c, fresh * 1.05, open * side * run * 0.40);
                c *= mix(1.0, 0.80 + 0.36 * vnoise(vec3f(w.x * 1.5, w.y * 14.0, w.z * 1.5)), 0.8);
                c *= mix(1.0, 0.74 + 0.5 * vnoise(w * 24.0), near);
                // dust and sand
                let dust = smoothstep(0.55, 0.92, n0.y);
                c = mix(c, vec3f(0.60, 0.48, 0.33), open * dust * 0.65);
                let pit = smoothstep(0.58, 0.88, vnoise(w * vec3f(13.0, 21.0, 13.0) + r * 9.0) * 0.6 + 0.4 * fbm3(w * vec3f(4.0, 9.0, 4.0)));
                c *= 1.0 - 0.5 * pit * smoothstep(60.0, 10.0, dist);
                o.n = bump(vec3f(w.x, w.y * 3.0, w.z), n0, 4.5, 0.22 * mid);
                o.n = bump(w, o.n, 14.0, 0.30 * smoothstep(60.0, 12.0, dist));
                o.n = bump(w, o.n, 42.0, 0.30 * near);
                if (tone == 3.0) { c *= 0.92; }
                if (tone == 5.0) { c = mix(c, vec3f(0.55, 0.47, 0.37), 0.55); }
            }
            if (tone == 6.0) {
                c = vec3f(0.485, 0.380, 0.262) * (0.80 + 0.40 * fbm3(w * 2.7)) * mix(1.0, 0.86 + 0.28 * vnoise(w * 60.0), near);
                rough = 0.95;
                o.n = bump(w, bump(w, n0, 5.0, 0.25), 26.0, 0.25 * near);
            }
            o.albedo = c; o.rough = rough;
        }
        case 2u: {                                             // Aswan granite: pink feldspar, quartz, black mica
            let g1 = vnoise(w * 95.0 + r * 30.0); let g2 = vnoise(w * 150.0 + 9.0);
            var c = mix(vec3f(0.30, 0.205, 0.175), vec3f(0.46, 0.335, 0.29), g1);
            let fine = smoothstep(30.0, 4.0, dist);
            c = mix(c, vec3f(0.045, 0.040, 0.040), smoothstep(0.62, 0.72, g2) * mix(0.35, 1.0, fine));
            c = mix(c, vec3f(0.62, 0.58, 0.55), smoothstep(0.66, 0.74, vnoise(w * 120.0 + 70.0)) * 0.7 * fine);
            c *= 0.80 + 0.35 * fbm3(w * 1.5 + r * 9.0);
            o.albedo = c; o.rough = 0.55; o.f0 = 0.045;
            o.n = bump(w, n0, 7.0, 0.12 * smoothstep(80.0, 10.0, dist));
        }
        case 30u: {                                            // desert: sand over limestone shelves and chips
            let c0 = vec3f(s.uv, s.aux);
            let lum = dot(c0, vec3f(0.3, 0.55, 0.15));
            let sand = mix(vec3f(0.43, 0.32, 0.20), vec3f(0.53, 0.41, 0.275), fbm3(w * 0.035));
            let stone = mix(vec3f(0.40, 0.32, 0.225), vec3f(0.56, 0.47, 0.345), vnoise(vec3f(w.x * 0.06, w.y * 1.2, w.z * 0.06)));
            let bare = clamp(smoothstep(0.965, 0.86, n0.y) + smoothstep(0.55, 0.72, fbm3(w * 0.06 + 11.0)) * 0.75, 0.0, 1.0);
            var c = mix(sand, stone, bare) * (0.72 + 0.7 * clamp(lum * 1.6, 0.0, 0.5));
            c *= 0.86 + 0.26 * fbm3(w * 1.4);
            o.n = bump(w, n0, 0.5, 0.22 * smoothstep(900.0, 80.0, dist));
            // flakes and pebbles of limestone, thick on the shelves and thin on the sand
            let much = mix(0.10, 0.55, bare);
            for (var i = 0; i < 3; i = i + 1) {
                let size = 0.055 * pow(3.1, f32(i));
                let k = pebble(w.xz + f32(i) * 7.3, size, much * (1.0 - 0.28 * f32(i)));
                let seen = k.x * smoothstep(240.0 * size, 50.0 * size, dist);
                c = mix(c, stone * (0.75 + 0.5 * k.w), seen);
                o.n = normalize(mix(o.n, normalize(vec3f(k.y, 0.62, k.z)), seen * 0.8));
            }
            // wind ripples a hand apart
            let q = w.x * 0.8 + w.z * 0.6 + 0.9 * vnoise(w * 0.8);
            let fade = smoothstep(45.0, 8.0, dist) * (1.0 - bare);
            o.n = normalize(o.n + vec3f(0.8, 0.0, 0.6) * cos(q * 52.0) * 0.11 * fade);
            o.n = bump(w, o.n, 5.0, 0.10 * smoothstep(150.0, 20.0, dist));
            o.albedo = c; o.rough = 0.95;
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
