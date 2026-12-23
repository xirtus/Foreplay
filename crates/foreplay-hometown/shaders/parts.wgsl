// SPDX-License-Identifier: MPL-2.0
// Hometown materials: once per pixel, after Tessera has written which part is there, the solid
// material inside that part's board is worked out from the place in the board. Nothing hidden is
// ever shaded. Comes after matsynth's solid.wgsl and scene.wgsl.

struct PartLook {
    paint: vec3f, material: u32,        // low byte material, bits 8.. flags
    half: vec3f, seed: u32,
    offset: vec3f, burn: f32,
    size: vec3f, wet: f32,
    turn: vec4f,                        // part to building space
    center: vec3f, wear: f32,
    home: vec3f, pad: f32,
    home_turn: vec4f,                   // part to building space while the building stood
};
struct Streak { ends: vec4f, low: vec4f };
struct Streaks { count: vec4u, at: array<Streak> };
@group(0) @binding(0) var<uniform> sc: Scene;
@group(0) @binding(1) var<storage, read> looks: array<PartLook>;
@group(0) @binding(2) var t_id: texture_2d<u32>;
@group(0) @binding(3) var t_normal: texture_2d<f32>;
@group(0) @binding(4) var t_depth: texture_depth_2d;
@group(0) @binding(5) var<storage, read> streaks: Streaks;
/// How thick dust and grit lie on the land, 0 to 1, in square cells from `corner`.
struct Litter { corner: vec2f, cell: f32, pad: f32, at: array<f32> };
@group(0) @binding(6) var<storage, read> litter: Litter;

struct Surface { seed: u32, material: u32, aux: f32, glow: f32, world_pos: vec3f, px: f32 };

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

struct Out {
    @location(0) albedo: vec4f,         // rgb linear (above 1: glowing), a roughness
    @location(1) normal: vec4f,         // world normal, w metalness (2 + for foliage)
};

fn hash1(n: u32) -> f32 {
    var h = n * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return f32((h >> 22u) ^ h) / 4294967295.0;
}
fn hash3i(p: vec3i, s: u32) -> f32 {
    return hash1(u32(p.x) * 73856093u ^ u32(p.y) * 19349663u ^ u32(p.z) * 83492791u ^ s);
}
fn noise(p: vec3f, s: u32) -> f32 {
    let i = vec3i(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let e = vec2i(0, 1);
    return mix(
        mix(mix(hash3i(i, s), hash3i(i + e.yxx, s), u.x), mix(hash3i(i + e.xyx, s), hash3i(i + e.yyx, s), u.x), u.y),
        mix(mix(hash3i(i + e.xxy, s), hash3i(i + e.yxy, s), u.x), mix(hash3i(i + e.xyy, s), hash3i(i + e.yyy, s), u.x), u.y), u.z);
}
fn fbm(p: vec3f, s: u32) -> f32 {
    return noise(p, s) * 0.5 + noise(p * 2.03, s + 1u) * 0.27 + noise(p * 4.1, s + 2u) * 0.15 + noise(p * 8.3, s + 3u) * 0.08;
}
/// Growth rings around an axis beside the board, x along the grain.
fn wood(p: vec3f, s: u32, pale: vec3f, dark: vec3f, rings: f32) -> vec3f {
    let c = vec2f(hash1(s) * 0.12 + 0.03, hash1(s + 9u) * 0.1 - 0.05);
    let w = fbm(vec3f(p.x * 1.3, p.yz * 9.0), s) * 0.012;
    let r = length(p.yz - c) + w;
    let ring = fract(r * rings);
    let late = smoothstep(0.55, 0.95, ring) * (1.0 - smoothstep(0.95, 1.0, ring));
    let fibre = noise(vec3f(p.x * 14.0, p.yz * 900.0), s) * 0.16 - 0.08;
    let tone = 0.88 + 0.24 * hash1(s + 4u);
    // knots
    let k = vec3f(floor(p.x * 1.6), 0.0, 0.0);
    let kx = (k.x + 0.2 + 0.6 * hash1(u32(i32(k.x) + 50) ^ s)) / 1.6;
    let ky = (hash1(u32(i32(k.x) + 90) ^ s) - 0.5) * 0.09;
    let kd = length(vec2f((p.x - kx) * 0.6, p.y - ky));
    let knot = 1.0 - smoothstep(0.006, 0.013, kd);
    let col = mix(pale, dark, late * 0.75) * (1.0 + fibre) * tone;
    return mix(col, dark * 0.45, knot * step(hash1(u32(i32(k.x) + 7) ^ s), 0.5));
}

struct Skin { albedo: vec3f, rough: f32, metal: f32, bump: vec3f };

/// One brick by itself: its place in the kiln, creases from the sand mould, pits.
fn brick_skin(p: vec3f, h: vec3f, seed: u32, px: f32, broken: bool) -> Skin {
    let r = hash1(seed); let r2 = hash1(seed + 3u); let r3 = hash1(seed + 7u);
    let near = 1.0 - smoothstep(0.001, 0.006, px);
    let a = vec3f(0.150, 0.054, 0.038); let b = vec3f(0.245, 0.100, 0.066);
    var c = mix(a, b, smoothstep(0.1, 0.95, r));
    c = mix(c, vec3f(0.066, 0.038, 0.036), smoothstep(0.80, 0.97, r2) * 0.8);
    c = mix(c, b * vec3f(1.12, 1.22, 1.25), smoothstep(0.90, 1.0, r3) * 0.6);
    let q = p + r * 31.0;
    c *= 0.80 + 0.42 * fbm(q * vec3f(17.0, 17.0, 34.0), 51u);
    c *= mix(1.0, 0.82 + 0.36 * noise(q * vec3f(130.0, 130.0, 420.0), 52u), near);
    c *= 1.0 - 0.45 * near * smoothstep(0.73, 0.82, noise(q * 210.0, 53u));
    // salts come out in patches over the wall
    let salt = smoothstep(0.60, 0.78, fbm(h * 1.7 + 3.0, 54u)) * smoothstep(0.35, 0.7, noise(q * 40.0, 55u));
    c = mix(c, vec3f(0.42, 0.37, 0.33), salt * 0.16);
    if (broken) { c = mix(c, vec3f(0.30, 0.115, 0.066) * (0.75 + 0.5 * noise(q * 120.0, 56u)), 0.8); }
    var k: Skin;
    k.albedo = c; k.rough = select(0.85, 0.95, broken); k.metal = 0.0;
    k.bump = (vec3f(noise(q * 160.0, 57u), noise(q * 160.0 + 7.0, 57u), noise(q * 160.0 + 17.0, 57u)) - 0.5) * select(0.6, 1.4, broken) * near;
    return k;
}

fn skin_of(m: u32, q: vec3f, n: vec3f, size: vec3f, s: u32, painted: bool, paint: vec3f, broken: bool, px: f32) -> Skin {
    // q: metres in the board, x longest, y middle, z thinnest side
    var k: Skin;
    k.rough = 0.8; k.metal = 0.0; k.bump = vec3f(0.0);
    let face = abs(n.z) > 0.7;
    var base = vec3f(0.5);
    var shade_ = 1.0;
    switch m {
        case 0u: { base = wood(q, s, vec3f(0.66, 0.46, 0.27), vec3f(0.42, 0.23, 0.10), 160.0); }            // framing pine
        case 1u: {                                                                                             // OSB flakes
            var c = vec3f(0.55, 0.37, 0.19);
            for (var l = 0u; l < 3u; l++) {
                let a = f32(l) * 1.1 + 0.3;
                let r = mat2x2f(cos(a), sin(a), -sin(a), cos(a)) * (q.xy + 0.013 * vec2f(noise(vec3f(q.xy * 31.0, 1.0), s), noise(vec3f(q.xy * 31.0, 5.0), s)));
                let cell = floor(r * vec2f(9.0, 38.0));
                let h = hash3i(vec3i(vec2i(cell), i32(l)), s);
                if (h > 0.45) { c = mix(vec3f(0.36, 0.21, 0.09), vec3f(0.74, 0.54, 0.30), fract(h * 7.0)) * (0.9 + 0.2 * noise(vec3f(r.x * 20.0, r.y * 400.0, 0.0), s)); }
            }
            base = select(c * 0.75, c, face);
        }
        case 2u: {                                                                                             // drywall: paper over gypsum
            base = vec3f(0.80, 0.79, 0.76) * (0.94 + 0.1 * noise(q * 220.0, s));
            if (face) { base = vec3f(0.62, 0.61, 0.57) * (0.97 + 0.05 * noise(q * 60.0, s)); }
            k.rough = 0.95;
        }
        case 3u: {                                                                                             // glass wool batt
            let f = fbm(q * vec3f(28.0, 28.0, 60.0), s);
            base = mix(vec3f(0.62, 0.30, 0.34), vec3f(0.92, 0.60, 0.62), f) * (0.85 + 0.3 * noise(q * 300.0, s));
            k.bump = vec3f(noise(q * 60.0, s) - 0.5, noise(q * 60.0 + 9.0, s) - 0.5, noise(q * 60.0 + 19.0, s) - 0.5) * 1.6;
            k.rough = 1.0;
        }
        case 4u: { base = vec3f(0.78, 0.80, 0.82); k.rough = 0.5; }                                            // housewrap
        case 5u, 18u: {
            var w = q; var id = s;
            var gap = 1.0;
            if (m == 18u && size.y > 0.3 && size.z < 0.03) {                                                   // floor boards
                let row = floor(q.y / 0.095);
                let u = q.x / 1.45 + hash1(u32(i32(row) + 4096)) * 7.0;
                id = s ^ u32(i32(row) * 7919 + i32(floor(u)) * 104729);
                w = vec3f(q.x + hash1(id) * 9.0, (fract(q.y / 0.095) - 0.5) * 0.095 + 0.02 * (hash1(id + 5u) - 0.5), q.z);
                let e = min(min(fract(q.y / 0.095), 1.0 - fract(q.y / 0.095)) * 0.095, min(fract(u), 1.0 - fract(u)) * 1.45);
                gap = mix(1.0, smoothstep(0.0002, 0.0016, e), 1.0 - smoothstep(0.002, 0.008, px));
            }
            base = wood(w, id, vec3f(0.60, 0.38, 0.20), vec3f(0.34, 0.18, 0.08), 210.0) * (0.35 + 0.65 * gap);
            if (m == 18u && size.y > 0.3) { base *= 0.80 + 0.4 * hash1(id + 77u); }
            k.rough = 0.42;
            if (m == 5u && face) {                                                                             // lapped boards lean out at the foot
                let up = q.y + size.y * 0.5;
                k.bump = vec3f(0.0, 0.16, 0.0);
                let butt = 1.0 - smoothstep(0.007, 0.012 + px, up);
                base *= 1.0 - 0.6 * butt;
                shade_ = 1.0 - 0.62 * butt;
            }
        }
        case 6u: {                                                                                             // asphalt shingles
            let row = floor(q.y / 0.14);
            let u = q.x / 0.24 + fract(row * 0.5) + hash1(u32(i32(row) + 64)) * 0.2;
            let tab = floor(u);
            let gap = smoothstep(0.0, 0.03, min(fract(u), 1.0 - fract(u)));
            let step_ = smoothstep(0.0, 0.08, fract(q.y / 0.14));
            let t = hash3i(vec3i(i32(tab), i32(row), 3), s);
            base = mix(vec3f(0.055, 0.055, 0.060), vec3f(0.14, 0.13, 0.125), t) * (0.65 + 0.7 * noise(q * 700.0, s)) * (0.45 + 0.55 * gap * step_);
            k.rough = 0.95;
            k.bump = vec3f(0.0, -0.25 * (1.0 - step_), 0.0);
        }
        case 7u, 22u: { base = vec3f(0.05, 0.05, 0.055); k.rough = 0.8; }
        case 8u: {                                                                                             // concrete, stones where broken
            let f = fbm(q * 5.0, s);
            base = mix(vec3f(0.36, 0.355, 0.34), vec3f(0.52, 0.51, 0.49), f) * (0.92 + 0.12 * noise(q * 260.0, s));
            let pore = smoothstep(0.80, 0.86, noise(q * 90.0, s + 5u));
            base *= 1.0 - 0.5 * pore;
            if (broken) {
                let g = noise(q * 55.0, s);
                base = mix(base * 0.95, vec3f(0.33, 0.29, 0.25) * (0.6 + 0.9 * hash3i(vec3i(floor(q * 40.0)), s)), smoothstep(0.55, 0.62, g));
                k.bump = (vec3f(noise(q * 45.0, s), noise(q * 45.0 + 7.0, s), noise(q * 45.0 + 17.0, s)) - 0.5) * 1.8;
            }
            k.rough = 0.9;
        }
        case 9u: { base = vec3f(0.23, 0.10, 0.07) * (0.8 + 0.4 * fbm(q * 9.0, s)); k.rough = 0.55; k.metal = 0.2; } // primed steel
        case 10u: { base = vec3f(0.60, 0.61, 0.62) * (0.9 + 0.2 * noise(q * vec3f(8.0, 90.0, 90.0), s)); k.rough = 0.35; k.metal = 0.8; }
        case 11u: {                                                                                            // brick in running bond
            let u0 = q.x; let v0 = q.y;
            let row = floor(v0 / 0.075);
            let u = u0 / 0.225 + 0.5 * f32(i32(row) & 1);
            let cx = fract(u) * 0.225; let cy = fract(v0 / 0.075) * 0.075;
            let edge = min(min(cx, 0.225 - cx), min(cy, 0.075 - cy)) + (noise(q * 150.0, s) - 0.5) * 0.004;
            let mortar = 1.0 - smoothstep(0.0045, 0.0065, edge);
            let t = hash3i(vec3i(i32(floor(u)), i32(row), 1), s);
            let clay = mix(vec3f(0.30, 0.09, 0.05), vec3f(0.48, 0.19, 0.11), t) * (0.75 + 0.45 * fbm(q * 40.0, s));
            base = mix(clay, vec3f(0.46, 0.44, 0.40) * (0.9 + 0.2 * noise(q * 300.0, s)), mortar);
            k.bump = vec3f(0.0, 0.0, 0.0);
            k.rough = 0.92;
        }
        case 12u: { base = vec3f(0.02, 0.03, 0.03); k.rough = 0.05; }
        case 13u: { base = vec3f(0.55); k.rough = 0.35; k.metal = 0.7; }
        case 14u: { base = vec3f(0.75, 0.36, 0.20); k.rough = 0.3; k.metal = 0.9; }
        case 15u: { base = vec3f(0.80); k.rough = 0.4; }
        case 16u: { base = vec3f(0.58, 0.60, 0.61) * (0.85 + 0.25 * step(0.1, fract(q.x / 0.6))); k.rough = 0.35; k.metal = 0.7; }
        case 17u: {                                                                                            // mineral ceiling tile
            let e = min(0.6 - abs(fract((q.x + size.x * 0.5) / 0.6) - 0.5) * 1.2, 0.6 - abs(fract((q.y + size.y * 0.5) / 0.6) - 0.5) * 1.2);
            base = vec3f(0.80, 0.80, 0.78) * (1.0 - 0.35 * smoothstep(0.70, 0.78, noise(q * 160.0, s))) * mix(0.55, 1.0, smoothstep(0.0, 0.02, e));
        }
        case 19u: {                                                                                            // carpet
            base = mix(vec3f(0.13, 0.15, 0.18), vec3f(0.22, 0.23, 0.26), hash1(s)) * (0.6 + 0.8 * noise(q * 420.0, s));
            k.rough = 1.0;
        }
        case 20u: {                                                                                            // floor tile 300 mm
            let g = abs(fract((q.xy + size.xy * 0.5) / 0.3) - 0.5) * 0.3;
            let grout = smoothstep(0.1475, 0.1485, max(g.x, g.y));
            let id = vec3i(vec2i(floor((q.xy + size.xy * 0.5) / 0.3)), 0);
            base = mix(vec3f(0.62, 0.61, 0.58) * (0.94 + 0.1 * hash3i(id, s)), vec3f(0.30), grout);
            k.rough = mix(0.18, 0.9, grout);
        }
        case 21u: { base = vec3f(0.42, 0.41, 0.38) * (0.93 + 0.12 * noise(q * 130.0, s)); k.rough = 0.4; }
        case 23u: { base = vec3f(0.4) ; k.rough = 1.0; }
        case 24u: { base = vec3f(0.78); k.rough = 0.15; }
        case 25u: { base = vec3f(0.2); k.rough = 0.5; }
        case 26u: { base = vec3f(0.01); k.rough = 0.12; }
        case 27u: { base = vec3f(0.5); k.rough = 0.4; k.metal = 0.1; }
        case 28u: { base = vec3f(0.70, 0.57, 0.40) * (0.85 + 0.3 * noise(q * 500.0, s)); k.rough = 0.6; }
        case 29u: { base = vec3f(0.75, 0.73, 0.68) * (0.85 + 0.2 * step(0.5, fract(q.z * 600.0))); k.rough = 0.9; }
        case 30u: { base = vec3f(0.10, 0.22, 0.06) * (0.7 + 0.6 * hash1(s)); k.rough = 0.6; }
        case 31u: {                                                                                            // roofing slate
            let r = hash1(s); let r2 = hash1(s + 3u); let r3 = hash1(s + 7u);
            base = mix(vec3f(0.036, 0.043, 0.056), vec3f(0.082, 0.090, 0.105), r);
            base = mix(base, vec3f(0.064, 0.052, 0.066), smoothstep(0.70, 0.98, r2) * 0.7);
            base = mix(base, vec3f(0.050, 0.062, 0.057), smoothstep(0.80, 1.0, r3) * 0.7);
            // split along the bed: soft ripples on the face, fine leaves on the edge
            base *= 0.72 + 0.55 * fbm(q * vec3f(7.0, 22.0, 22.0) + 17.0 * r, s);
            if (!face) { base *= 0.8 + 0.5 * noise(vec3f(q.xy * 20.0, q.z * 1500.0), s); }
            if (broken) { base *= 1.35; }
            k.rough = 0.36 + 0.2 * r2;
        }
        default: {}
    }
    k.albedo = base;
    if (painted) {
        // paint covers finished faces; the material shows where it broke
        let through = broken || (m == 2u && !face);
        if (!through) {
            k.albedo = paint * (0.97 + 0.05 * noise(q * 240.0, s)) * shade_;
            k.rough = min(k.rough, 0.65);
            if (m == 27u || m == 24u) { k.rough = 0.25; }
            if (m == 23u) { k.albedo = paint * (0.75 + 0.45 * noise(q * 500.0, s)); k.rough = 1.0; }
            if (m == 9u) { k.rough = 0.4; }
            if (m == 28u) { k.albedo = paint * (0.86 + 0.28 * noise(vec3f(q.x * 6.0, q.yz * 160.0), s)); k.rough = 0.42; }
            if (m == 18u || m == 5u) { k.rough = 0.5; }
        }
    }
    return k;
}

fn turned(q: vec4f, v: vec3f) -> vec3f { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
fn y_up(v: vec3f) -> vec3f { return vec3f(v.x, v.z, -v.y); }
fn z_up(v: vec3f) -> vec3f { return vec3f(v.x, -v.z, v.y); }

/// Number of the solid material, or 99 for those worked out here.
fn solid_of(m: u32, painted: bool, metal_paint: bool) -> u32 {
    switch m {
        case 0u: { return select(0u, 3u, painted); }
        case 1u: { return 5u; }
        case 2u: { return 6u; }
        case 3u: { return 12u; }
        case 4u: { return 24u; }
        case 5u: { return 4u; }
        case 6u: { return 10u; }
        case 7u, 22u: { return 23u; }
        case 8u: { return 9u; }
        case 9u: { return select(22u, 99u, painted); }
        case 11u: { return 7u; }
        case 13u: { return select(21u, 99u, painted); }
        case 18u: { return select(1u, 3u, painted); }
        case 19u: { return 13u; }
        case 20u: { return 11u; }
        case 23u: { return 14u; }
        case 24u: { return 18u; }
        default: { return 99u; }
    }
}
fn solid_tint(m: u32, s: u32) -> vec3f {
    switch m {
        case 2u: { return vec3f(0.72, 0.69, 0.63); }
        case 3u: { return vec3f(0.80, 0.33, 0.40); }
        case 4u: { return vec3f(0.80, 0.81, 0.82); }
        case 5u: { return vec3f(0.42, 0.47, 0.50); }
        case 6u: { return vec3f(0.095, 0.090, 0.088); }
        case 11u: { return vec3f(0.29, 0.105, 0.062); }
        case 19u: { return vec3f(0.20, 0.215, 0.24); }
        case 20u: { return vec3f(0.66, 0.65, 0.62); }
        case 23u: { return vec3f(0.5, 0.47, 0.42); }
        case 24u: { return vec3f(0.80, 0.80, 0.78); }
        default: { return vec3f(1.0); }
    }
}

struct Shown { k: Skin, n: vec3f, local: vec3f, broken: bool, np: vec3f };

fn part_skin(s: Surface, l: PartLook, m: u32, n0: vec3f) -> Shown {
    let back = vec4f(-l.turn.xyz, l.turn.w);
    let n = turned(back, z_up(n0));
    let p = turned(back, z_up(s.world_pos) - l.center);
    let b = p + l.offset;
    // rows of the turn from the part's axes to: x longest, z thinnest
    var order = vec3u(0u, 1u, 2u);
    if ((l.material & 0x800u) == 0u) {
        if (m == 11u) { order = vec3u(0u, 2u, 1u); }
        else {
            if (l.size[order.x] < l.size[order.y]) { order = order.yxz; }
            if (l.size[order.y] < l.size[order.z]) { order = order.xzy; }
            if (l.size[order.x] < l.size[order.y]) { order = order.yxz; }
        }
    }
    var q = vec3f(b[order.x], b[order.y], b[order.z]);
    var nq = vec3f(n[order.x], n[order.y], n[order.z]);
    let sz = vec3f(l.size[order.x], l.size[order.y], l.size[order.z]);
    // a face inside the board is a break, and so is what the broken shapes mark as one
    let an = abs(nq);
    let inside = dot(abs(q) - sz * 0.5, an) < -0.002 && max(an.x, max(an.y, an.z)) > 0.95;
    let made = s.material == 0u || s.material == 5u || s.material >= 6u;
    let broken = (made && inside && s.material != 5u && s.material != 7u) || (s.material >= 6u && s.aux < 0.5);
    let painted = l.paint.x >= 0.0;
    let px = s.px;
    let id = solid_of(m, painted, false);
    var o: Shown;
    o.local = p / l.half; o.broken = broken; o.np = n;
    if (m == 11u && !painted && l.half.x < 0.13 && l.half.y < 0.13 && l.half.z < 0.13) {
        o.k = brick_skin(p, l.home + turned(l.home_turn, p), l.seed, px, broken);
        o.n = normalize(n0 + o.k.bump * 0.35);
        return o;
    }
    if (id == 99u) {
        o.k = skin_of(m, q, select(nq, vec3f(0.0), broken), sz, l.seed, painted, l.paint, broken, px);
        o.n = normalize(n0 + o.k.bump * 0.35);
        return o;
    }
    var a: SolidAt;
    a.p = q; a.n = nq; a.half_ = sz * 0.5;
    a.tint = select(solid_tint(m, l.seed), l.paint, painted);
    a.matter = id; a.seed = l.seed; a.face = select(0u, 2u, broken);
    a.px = px; a.burn = l.burn; a.wet = l.wet;
    var dim = 1.0;
    // both sides of boards count as the good one
    let flip = (m == 2u || m == 5u || m == 1u || m == 3u) && nq.z < 0.0;
    if (flip) { a.p.z = -a.p.z; a.n.z = -a.n.z; }
    let low = q + sz * 0.5;
    if (m == 11u) {
        let row = floor(low.y / 0.075);
        let u = low.x / 0.225 + 0.5 * f32(i32(row) & 1);
        let c = vec2f((fract(u) - 0.5) * 0.225, (fract(low.y / 0.075) - 0.5) * 0.075);
        let d = vec2f(0.1075, 0.0325) - abs(c);
        a.seed = l.seed ^ (u32(i32(floor(u)) + 77) * 7919u + u32(i32(row) + 33) * 104729u);
        a.p = vec3f(c, q.z); a.half_ = vec3f(0.1075, 0.0325, sz.z * 0.5);
        if (min(d.x, d.y) + (noise(q * 130.0, 3u) - 0.5) * 0.002 < 0.0) { a.matter = 8u; dim = 0.8; }
        a.tint *= 0.75 + 0.5 * hash1(a.seed);
    } else if (m == 6u && sz.y > 0.3) {
        let row = floor(low.y / 0.14);
        let u = low.x / 0.333 + fract(row * 0.5) + hash1(u32(i32(row) + 64)) * 0.3;
        a.seed = l.seed ^ (u32(i32(floor(u)) + 77) * 7919u + u32(i32(row) + 33) * 104729u);
        a.p = vec3f((fract(u) - 0.5) * 0.333, low.y - (row + 0.5) * 0.14, q.z);
        a.half_ = vec3f(0.1665, 0.16, sz.z * 0.5);
        let e = min(fract(u), 1.0 - fract(u)) * 0.333;
        dim = (0.5 + 0.5 * smoothstep(0.001, 0.004 + px, e)) * (0.45 + 0.55 * smoothstep(0.0, 0.016 + px, fract(low.y / 0.14) * 0.14));
        a.tint *= 0.6 + 0.9 * hash1(a.seed);
    } else if (m == 18u && sz.y > 0.3 && sz.z < 0.03) {
        let row = floor(low.y / 0.095);
        let u = low.x / 1.45 + hash1(u32(i32(row) + 4096)) * 7.0;
        a.seed = l.seed ^ (u32(i32(floor(u)) + 77) * 7919u + u32(i32(row) + 33) * 104729u);
        a.p = vec3f((fract(u) - 0.5) * 1.45, (fract(low.y / 0.095) - 0.5) * 0.095, q.z);
        a.half_ = vec3f(0.725, 0.0475, sz.z * 0.5);
        let e = min(0.0475 - abs(a.p.y), 0.725 - abs(a.p.x));
        dim = mix(1.0, 0.35 + 0.65 * smoothstep(0.0002, 0.0016, e), 1.0 - smoothstep(0.002, 0.008, px)) * (0.8 + 0.4 * hash1(a.seed + 77u));
    } else if (m == 20u) {
        let c = (fract(low.xy / 0.3) - 0.5) * 0.3;
        let d = 0.1485 - max(abs(c.x), abs(c.y));
        a.seed = l.seed ^ (u32(i32(floor(low.x / 0.3)) + 77) * 7919u + u32(i32(floor(low.y / 0.3)) + 33) * 104729u);
        a.p = vec3f(c, q.z); a.half_ = vec3f(0.1485, 0.1485, sz.z * 0.5);
        if (d < 0.0) { a.matter = 8u; dim = 0.75; }
    }
    var look: SolidLook;
    if (px < 0.006) { look = solid_look(a); }
    else {
        let r = solid_raw(a, a.p);
        look = SolidLook(clamp(r.c, vec3f(0.003), vec3f(0.92)), a.n, clamp(r.r, 0.04, 1.0), r.h, solid_metalness(a));
    }
    if (m == 5u && an.z > 0.7 && !broken) {
        // lapped boards lean out at the foot and throw a line of shade
        dim = 1.0 - 0.62 * (1.0 - smoothstep(0.007, 0.012 + px, low.y));
    }
    o.k.albedo = look.albedo * dim; o.k.rough = look.rough; o.k.metal = look.metal;
    var ln = look.normal;
    if (flip) { ln.z = -ln.z; }
    var np = vec3f(0.0);
    np[order.x] = ln.x; np[order.y] = ln.y; np[order.z] = ln.z;
    o.n = normalize(y_up(turned(l.turn, np)));
    if (m == 5u && an.z > 0.7) { o.n = normalize(o.n + vec3f(0.0, 0.06, 0.0)); }
    return o;
}

/// Rain marks under sills: how dirty the wall is at `h`, a place in the standing building.
fn rain_marks(h: vec3f) -> f32 {
    var d = 0.0;
    for (var i = 0u; i < streaks.count.x; i++) {
        let s = streaks.at[i];
        let below = s.low.x - h.z;
        if (below < -0.02 || below > 2.4) { continue; }
        let run = s.ends.zw - s.ends.xy;
        let len = length(run);
        let v = h.xy - s.ends.xy;
        let along = dot(v, run) / len;
        let off = abs(v.x * run.y - v.y * run.x) / len;
        if (along < 0.0 || along > len || off > 0.12) { continue; }
        let end = min(along, len - along);
        let w = noise(vec3f(along * 21.0, h.z * 0.45, f32(i)), 41u) * 0.65 + noise(vec3f(along * 64.0, h.z * 0.9, 3.0), 42u) * 0.35;
        let corner = 0.55 + 0.9 * exp(-end * 14.0);
        let reach = 0.35 + 1.5 * w * w * corner;
        d += s.low.y * corner * smoothstep(0.22, 0.62, w + 0.12 * corner) * exp(-max(below, 0.0) / reach) * smoothstep(0.0, 0.03, end + 0.01);
    }
    return min(d * 1.2, 1.3);
}

/// Years outdoors: splashes at the foot, rain marks, soot under edges, flaking paint.
fn weather(k0: Skin, l: PartLook, m: u32, p: vec3f, n_part: vec3f, px: f32, broken: bool) -> Skin {
    var k = k0;
    let h = l.home + turned(l.home_turn, p);
    let n = turned(l.home_turn, n_part);
    let near = 1.0 - smoothstep(0.002, 0.012, px);
    if (broken) { return k; }
    let board = hash1(l.seed + 11u);
    let upright = 1.0 - abs(n.z);
    let painted = l.paint.x >= 0.0;
    if (m == 5u) {
        // every board aged on its own
        k.albedo *= 0.90 + 0.17 * board;
        k.albedo = mix(k.albedo, vec3f(dot(k.albedo, vec3f(0.33))) * 1.12, 0.10 + 0.16 * hash1(l.seed + 12u));
        let b = p + l.offset;
        // nail heads, one line of them at every stud
        let nail = length(vec2f((fract(b.x / 0.406) - 0.5) * 0.406, b.z + l.size.z * 0.5 - 0.032));
        k.albedo *= 1.0 - 0.45 * near * smoothstep(0.0055, 0.0035, nail);
        k.albedo = mix(k.albedo, vec3f(0.12, 0.05, 0.02), 0.30 * near * smoothstep(0.35, 0.8, hash1(u32(i32(floor(b.x / 0.406)) + 512) ^ l.seed)) * smoothstep(0.03, 0.0, abs(fract(b.x / 0.406) - 0.5) * 0.406 * 6.0) * smoothstep(0.05, 0.0, abs(b.z + l.size.z * 0.5 - 0.012)));
    }
    if (painted && (m == 5u || m == 18u || m == 0u)) {
        // paint lets go first at the foot of a board and at its ends
        let b = p + l.offset;
        let foot = smoothstep(0.045, 0.0, b.z + l.size.z * 0.5);
        let ends = smoothstep(0.06, 0.0, l.size.x * 0.5 - abs(b.x));
        let where_ = fbm(h * vec3f(1.1, 1.1, 1.6), 71u);
        let flake = fbm(vec3f(b.x * 26.0, b.y * 60.0, b.z * 70.0) + 7.0 * board, 72u) + 0.10 * foot + 0.10 * ends;
        let bare = smoothstep(0.655, 0.675, flake + 0.22 * (where_ - 0.5)) * near;
        k.albedo = mix(k.albedo, vec3f(0.25, 0.215, 0.18) * (0.7 + 0.6 * noise(vec3f(b.x * 9.0, b.yz * 420.0), l.seed)), bare * 0.9);
        k.rough = mix(max(k.rough, 0.55), 0.92, bare);
    }
    // clouds of grime, and drier runs down upright faces
    let cloud = smoothstep(0.42, 0.70, fbm(h * 0.55 + 7.0, 73u));
    let run = noise(vec3f(h.xy * 30.0, h.z * 1.3), 74u);
    k.albedo *= 1.0 - 0.17 * cloud - 0.13 * smoothstep(0.55, 0.85, run) * upright;
    // what faces down never gets washed
    k.albedo *= 1.0 - 0.35 * smoothstep(0.1, -0.6, n.z);
    if (upright > 0.4) {
        let soot = rain_marks(h);
        k.albedo = mix(k.albedo, vec3f(0.050, 0.045, 0.038), clamp(soot * 0.62, 0.0, 0.78));
        // soil thrown up by rain, green where it stays damp
        let foot = h.z + 0.25 * (fbm(vec3f(h.xy * 3.0, 0.0), 75u) - 0.5);
        let splash = smoothstep(0.75, 0.05, foot) * (0.35 + 0.65 * noise(h * vec3f(16.0, 16.0, 9.0), 76u));
        k.albedo = mix(k.albedo, vec3f(0.115, 0.085, 0.055), 0.62 * splash);
        let moss = smoothstep(0.62, 0.0, foot) * smoothstep(0.46, 0.66, fbm(h * 4.0, 77u));
        k.albedo = mix(k.albedo, vec3f(0.060, 0.085, 0.030), 0.55 * moss);
        k.rough = max(k.rough, 0.6 * splash + 0.4);
    }
    if (m == 6u || m == 31u) {
        let lichen = smoothstep(0.70, 0.80, 0.6 * noise(h * 60.0, 78u) + 0.4 * noise(h * 21.0, 79u)) * smoothstep(0.46, 0.66, fbm(h * 1.3, 80u));
        k.albedo = mix(k.albedo, vec3f(0.20, 0.205, 0.15), lichen * 0.6);
        k.albedo *= 0.86 + 0.3 * fbm(vec3f(h.x * 2.2, h.y * 0.5, h.z * 0.5), 81u);
    }
    return k;
}

/// What a fall does: chipped edges, scrapes to the bare material, plaster dust, soil.
/// Height of a rough break in stone, mortar or brick, metres.
fn rough_break(b: vec3f, near: f32) -> f32 {
    return 0.060 * fbm(b * 5.0, 51u) + 0.016 * fbm(b * 24.0, 52u) + 0.004 * near * noise(b * 120.0, 53u);
}
/// Slope of [`rough_break`], to lean the normal with.
fn rough_slope(b: vec3f, px: f32) -> vec3f {
    let near = 1.0 - smoothstep(0.002, 0.012, px);
    let e = max(0.004, px);
    let h = rough_break(b, near);
    return vec3f(rough_break(b + vec3f(e, 0.0, 0.0), near), rough_break(b + vec3f(0.0, e, 0.0), near), rough_break(b + vec3f(0.0, 0.0, e), near)) / e - h / e;
}

fn battered(k0: Skin, l: PartLook, m: u32, p: vec3f, n: vec3f, n_world: vec3f, px: f32, broken: bool) -> Skin {
    var k = k0;
    let b = p + l.offset + 13.0 * hash1(l.seed + 21u);
    let near = 1.0 - smoothstep(0.003, 0.02, px);
    let room = l.half - abs(p) + step(vec3f(0.6), abs(n)) * 9.0;
    let edge = min(room.x, min(room.y, room.z));
    // the bare inside
    var raw = vec3f(0.0);
    switch m {
        case 0u, 5u, 18u, 28u: { raw = mix(vec3f(0.40, 0.27, 0.155), vec3f(0.60, 0.43, 0.26), noise(vec3f(b.x * 8.0, b.yz * 260.0), 31u)); }
        case 1u: { raw = vec3f(0.50, 0.35, 0.19) * (0.7 + 0.6 * noise(b * 90.0, 32u)); }
        case 2u: { raw = vec3f(0.44, 0.415, 0.37) * (0.80 + 0.25 * noise(b * 140.0, 33u)); }
        case 6u, 7u, 22u: { raw = vec3f(0.030, 0.029, 0.028); }
        case 31u: { raw = vec3f(0.13, 0.14, 0.155); }
        case 11u: { raw = vec3f(0.40, 0.155, 0.085); }
        case 8u, 21u, 20u: { raw = vec3f(0.42, 0.40, 0.37); }
        default: { raw = k.albedo * 0.7; }
    }
    if (!broken && m != 3u) {
        let tooth = 0.004 + 0.030 * pow(fbm(b * 11.0, 34u), 2.0) * l.wear;
        let chip = smoothstep(tooth + px, tooth * 0.6, edge);
        // scrapes run one way for each piece
        let a = 6.2831853 * hash1(l.seed + 22u);
        let u = b.x * cos(a) + (b.y + b.z) * sin(a);
        let v = (b.y + b.z) * cos(a) - b.x * sin(a);
        let lines_ = noise(vec3f(u * 3.0, v * 170.0, 1.0), 35u);
        let gate = smoothstep(0.48, 0.62, fbm(vec3f(u * 1.8, v * 5.0, 2.0), 36u));
        let scrape = smoothstep(0.62, 0.74, lines_) * gate * near;
        k.albedo = mix(k.albedo, raw, clamp(chip + 0.75 * scrape, 0.0, 1.0));
        k.rough = mix(k.rough, 0.95, max(chip, scrape));
        // dents hold shadow
        k.albedo *= 1.0 - 0.35 * smoothstep(0.66, 0.74, noise(b * 24.0, 37u)) * near;
    }
    let far_from_fire = 1.0 - 0.75 * smoothstep(0.1, 0.5, l.burn);
    // every piece came from another corner of the house
    k.albedo *= 0.72 + 0.42 * hash1(l.seed + 23u);
    if (m == 11u && l.half.x < 0.16 && l.half.y < 0.16 && l.half.z < 0.16 && !broken) {
        // old lime mortar still sits on the beds and the ends, in cakes that broke off
        let bed = select(0.30, 1.0, min(l.half.x, min(l.half.y, l.half.z)) == dot(l.half, step(vec3f(0.7), abs(n))));
        let cake = smoothstep(0.50, 0.54, fbm(b * 15.0, 41u) + 0.10 * bed + 0.10 * (hash1(l.seed + 24u) - 0.5));
        let lime = vec3f(0.27, 0.245, 0.205) * (0.62 + 0.6 * noise(b * 190.0, 42u)) * (0.8 + 0.4 * noise(b * 45.0, 43u));
        k.albedo = mix(k.albedo, lime, cake * (0.35 + 0.65 * bed));
    }
    // hollows of a break hold shadow and dirt
    if (broken) {
        if (m == 8u || m == 20u || m == 21u) {
            // sand and cement, with gravel that stayed in or fell out
            let stone = noise(b * 55.0, 47u);
            let mine = 0.10 + 0.24 * noise(b * 21.0, 48u);
            k.albedo = mix(vec3f(0.215, 0.195, 0.165) * (0.75 + 0.5 * noise(b * 260.0, 49u)), vec3f(mine, mine * 0.93, mine * 0.84), smoothstep(0.60, 0.66, stone));
            k.albedo *= 1.0 - 0.6 * smoothstep(0.30, 0.22, stone);
        }
        if (m == 2u) { k.albedo = vec3f(0.36, 0.335, 0.29) * (0.75 + 0.5 * noise(b * 180.0, 49u)); }
        k.albedo *= 0.40 + 1.05 * fbm(b * 24.0, 52u);
    }
    let soil = smoothstep(0.40, 0.64, fbm(b * 3.4, 38u)) * (0.55 + 0.7 * noise(b * 38.0, 39u));
    k.albedo = mix(k.albedo, vec3f(0.072, 0.054, 0.037), clamp(0.80 * soil * l.wear, 0.0, 0.85));
    // a hundred years of chimney soot, smeared by the fall
    let smear = smoothstep(0.52, 0.72, fbm(vec3f(b.x * 2.2, b.yz * 7.0) + 11.0, 45u) + 0.16 * (hash1(l.seed + 25u) - 0.5));
    k.albedo = mix(k.albedo, vec3f(0.022, 0.020, 0.019), 0.72 * smear * l.wear);
    if (m == 2u) {
        // white plaster takes the red of the bricks and the grey of the street from all it rolled over
        let rub = smoothstep(0.30, 0.62, fbm(vec3f(b.x * 3.1, b.y * 3.7, b.z * 3.4) + 19.0, 50u));
        let red = smoothstep(0.45, 0.60, fbm(b * 6.5 + 31.0, 54u));
        let grime = mix(vec3f(0.205, 0.175, 0.140), vec3f(0.235, 0.118, 0.080), red) * (0.7 + 0.6 * noise(b * 70.0, 55u));
        k.albedo = mix(k.albedo * 0.80, grime, (0.22 + 0.62 * rub) * l.wear);
    }
    // plaster dust settles on what looks up and hardly clings elsewhere
    let powder = smoothstep(0.42, 0.78, fbm(b * 5.0 + 3.0, 40u) + 0.26 * n_world.y) * (0.6 + 0.5 * noise(b * 120.0, 46u));
    k.albedo = mix(k.albedo, vec3f(0.33, 0.305, 0.265), (0.03 + 0.34 * powder * smoothstep(-0.2, 0.7, n_world.y)) * l.wear * far_from_fire);
    k.rough = mix(k.rough, 0.95, 0.7 * l.wear);
    return k;
}

fn litter_cell(i: vec2i) -> f32 {
    let n = i32(sqrt(f32(arrayLength(&litter.at))));
    if (any(i < vec2i(0)) || any(i >= vec2i(n))) { return 0.0; }
    return litter.at[u32(i.x + n * i.y)];
}
/// Dust and grit at a place on the land: colour, and how much of it covers.
fn grit(q: vec2f, px: f32) -> vec4f {
    let p = (q - litter.corner) / litter.cell - 0.5;
    let i = vec2i(floor(p));
    let f = p - floor(p);
    let v = mix(mix(litter_cell(i), litter_cell(i + vec2i(1, 0)), f.x), mix(litter_cell(i + vec2i(0, 1)), litter_cell(i + vec2i(1, 1)), f.x), f.y);
    if (v < 0.01) { return vec4f(0.0); }
    let near = 1.0 - smoothstep(0.002, 0.02, px);
    let clay = smoothstep(0.45, 0.65, fbm(vec3f(q * 2.3, 1.0), 91u));
    var c = mix(vec3f(0.200, 0.178, 0.148), vec3f(0.165, 0.088, 0.062), 0.75 * clay);
    c *= 0.55 + 0.9 * fbm(vec3f(q * 9.0, 2.0), 92u);
    c *= mix(1.0, 0.55 + 0.9 * noise(vec3f(q * 210.0, 3.0), 93u), near);
    let w = smoothstep(0.18, 0.72, v + 0.55 * (fbm(vec3f(q * 3.1, 5.0), 94u) - 0.5) + 0.12 * (noise(vec3f(q * 60.0, 5.0), 95u) - 0.5));
    return vec4f(c, w);
}

/// Lawn, road and grass; `t` is the height along a blade.
fn land(s: Surface, n0: vec3f, t: f32) -> Out {
    let q = vec3f(s.world_pos.x, -s.world_pos.z, 0.0);
    var o: Out;
    var c: vec3f;
    var n = n0;
    var rough = 1.0;
    let near = 1.0 - smoothstep(0.002, 0.02, s.px);
    // where the lawn is lush, dry or clover
    let lush = fbm(vec3f(q.xy * 0.35, 0.0), 3u);
    let dry = smoothstep(0.52, 0.75, fbm(vec3f(q.xy * 0.9, 4.0), 13u));
    let blade = mix(mix(vec3f(0.060, 0.115, 0.022), vec3f(0.105, 0.165, 0.040), lush), vec3f(0.17, 0.16, 0.065), dry * 0.3) * 0.62;
    if (s.material >= 106u) {
        // crumbs of mortar, brick and wood
        let own = noise(q * 26.0, 96u);
        c = array(vec3f(0.27, 0.245, 0.205), vec3f(0.235, 0.088, 0.055), vec3f(0.27, 0.185, 0.11))[s.material - 106u];
        c *= (0.45 + 0.85 * own) * (0.8 + 0.4 * noise(s.world_pos * 300.0, 97u));
        o.albedo = vec4f(c, 0.95);
        o.normal = vec4f(n, 0.0);
        return o;
    }
    if (s.material >= 103u) {
        // a creature's hide, horn and heart; `t` is the crack between plates
        let p = s.world_pos * 0.5;
        let mottle = fbm(p * 0.9, 31u);
        if (s.material == 103u) {
            c = mix(vec3f(0.050, 0.075, 0.105), vec3f(0.135, 0.115, 0.150), smoothstep(0.35, 0.7, mottle));
            c = mix(c * (0.8 + 0.4 * noise(p * 40.0, 3u)), vec3f(0.018, 0.014, 0.020), t);
            // the belly is paler
            c = mix(c, vec3f(0.24, 0.19, 0.18), 0.35 * smoothstep(0.1, 0.9, -n.y));
            rough = mix(0.48, 0.9, t);
        } else if (s.material == 104u) {
            c = mix(vec3f(0.42, 0.35, 0.25), vec3f(0.12, 0.085, 0.06), t * 0.7 + 0.3 * mottle);
            rough = 0.38;
        } else {
            c = vec3f(9.0, 0.7, 3.2) * (0.6 + 0.8 * noise(p * 5.0, 2u));
        }
        o.normal = vec4f(n, 0.0);
    } else if (s.material == 102u) {
        let own = noise(q * 30.0, 6u);
        c = mix(blade * 0.40, blade * (1.25 + 0.5 * own), t);
        rough = 0.62;
        // blades let light through, so both sides are as bright as the tuft's top
        o.normal = vec4f(normalize(vec3f(n.x * sign(n.y), abs(n.y), n.z * sign(n.y)) + vec3f(0.0, 0.6, 0.0)), 0.0);
    } else if (s.material == 101u) {
        // tar, stones, a sealed crack here and there
        let stone = noise(q * 150.0, 2u);
        let wear = fbm(vec3f(q.xy * vec2f(0.12, 1.1), 0.0), 6u);
        c = vec3f(0.062, 0.061, 0.060) * (0.75 + 0.5 * wear) * mix(1.0, 0.55 + 0.9 * stone, near);
        let line = abs(fbm(vec3f(q.xy * 0.33, 0.0), 21u) - 0.5);
        c *= mix(0.35, 1.0, smoothstep(0.0, 0.004 + s.px * 0.1, line));
        n = normalize(n + (vec3f(stone, 0.0, noise(q * 150.0, 8u)) - vec3f(0.5, 0.0, 0.5)) * 0.5 * near);
        rough = 0.9;
        o.normal = vec4f(n, 0.0);
    } else {
        let g = noise(q * 55.0, 4u);
        let soil = vec3f(0.085, 0.060, 0.036) * (0.6 + 0.8 * noise(q * 90.0, 9u));
        let far = blade * (0.62 + 0.55 * mix(0.5, g, near));
        // close by the tufts stand in front, so what shows between them is thatch and soil
        c = mix(far, mix(soil, blade * 0.55, 0.45 + 0.4 * g), near * 0.8);
        n = normalize(n + (vec3f(g, 0.0, noise(q * 55.0, 5u)) - vec3f(0.5, 0.0, 0.5)) * 0.9 * near);
        o.normal = vec4f(n, 0.0);
    }
    if (s.material < 103u) {
        let g = grit(q.xy, s.px);
        // blades stick out of thin dust and are only greyed by thick
        let w = g.w * select(0.94, 0.80, s.material == 102u);
        c = mix(c, g.rgb, w);
        rough = mix(rough, 0.96, w);
    }
    o.albedo = vec4f(c, rough);
    return o;
}

@fragment fn fs(@builtin(position) pos: vec4f) -> Out {
    let at = vec2i(pos.xy);
    let id = textureLoad(t_id, at, 0).xy;
    var o: Out;
    if (id.x == 0u) { return o; }
    let g = textureLoad(t_normal, at, 0);
    let n0 = normalize(g.xyz);
    let ndc = vec4f(pos.xy / sc.size.xy * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), textureLoad(t_depth, at, 0), 1.0);
    let w4 = sc.inv_view_proj * ndc;
    var s: Surface;
    s.seed = id.x - 1u; s.material = id.y & 255u; s.aux = f32(id.y >> 8u & 1u); s.glow = g.w;
    s.world_pos = w4.xyz / w4.w;
    let ray = s.world_pos - sc.eye.xyz;
    let dist = length(ray);
    s.px = max(dist * sc.eye.w / max(abs(dot(ray / dist, n0)), 0.25), 0.0001);
    if (s.material >= 100u) { return land(s, n0, g.w); }
    let l = looks[s.seed];
    let m = l.material & 0xffu;
    let shown = part_skin(s, l, m, n0);
    var k = shown.k;
    var n = shown.n;
    let at_part = shown.local * l.half;
    if ((l.material & 0x1000u) != 0u) {
        // the side of a window frame that faces the room stays dry
        let home = sc.ball.xyz - s.world_pos;
        let indoors = smoothstep(0.35, 0.6, dot(n0.xz, home.xz) / max(length(home.xz), 0.01)) * step(0.0, l.paint.x);
        let worn = weather(k, l, m, at_part, shown.np, s.px, shown.broken);
        k.albedo = mix(worn.albedo, k.albedo, indoors);
        k.rough = mix(worn.rough, k.rough, indoors);
        k.metal = mix(worn.metal, k.metal, indoors);
    }
    if (l.wear <= 0.02 && n0.y > 0.6 && s.world_pos.y < 0.6 && (l.material & 0x1000u) != 0u) {
        // paths and steps that still lie where they were
        let g = grit(vec2f(s.world_pos.x, -s.world_pos.z), s.px);
        k.albedo = mix(k.albedo, g.rgb, 0.9 * g.w);
        k.rough = mix(k.rough, 0.96, g.w);
    }
    if (l.wear > 0.02) { k = battered(k, l, m, at_part, shown.np, n0, s.px, shown.broken); }
    if (l.wear > 0.02 && (m == 8u || m == 20u || m == 21u || m == 11u)) {
        let g = rough_slope(at_part + l.offset + 13.0 * hash1(l.seed + 21u), s.px) * select(0.16, 1.0, shown.broken) * l.wear;
        n = normalize(n - y_up(turned(l.turn, g - shown.np * dot(g, shown.np))));
    }
    if (l.burn > 0.35) {
        // ash lies on the char, thickest where nothing touched it
        let ash = smoothstep(0.50, 0.68, fbm(at_part * 9.0 + 5.0, l.seed) + 0.12 * n0.y) * smoothstep(0.5, 0.95, l.burn);
        k.albedo = mix(k.albedo, vec3f(0.27, 0.26, 0.25), 0.55 * ash);
    }
    // worn arrises: the last millimetres of a box edge turn towards the light
    if (s.material == 0u) {
        let d = max(1.0 - abs(shown.local), vec3f(0.0)) * l.half;
        let w = min(0.004, min(l.half.x, min(l.half.y, l.half.z)) * 0.3);
        let far = s.px;
        let sheet = m == 2u || m == 18u || m == 19u || m == 20u || m == 17u || m == 11u || m == 8u || m == 4u || m == 6u;
        let e = (vec3f(1.0) - smoothstep(vec3f(0.0), vec3f(w), d)) * select(smoothstep(w * 1.4, w * 0.5, far), 0.0, sheet);
        n = normalize(n + y_up(turned(l.turn, e * sign(shown.local))) * 0.7);
    }
    if (s.material == 4u) {
        k.rough = 0.55;
        k.albedo *= 0.75 + 0.5 * noise(s.world_pos * 23.0, 5u);
    }
    if (l.burn > 0.0 && solid_of(m, l.paint.x >= 0.0, false) == 99u) {
        let c = fbm((shown.local * l.half + l.offset) * 14.0, l.seed);
        let black = smoothstep(0.1, 0.6, l.burn + (c - 0.5) * 0.4);
        k.albedo = mix(k.albedo, vec3f(0.014, 0.012, 0.011) * (0.6 + c), black);
        k.rough = mix(k.rough, 0.85, black);
        k.metal *= 1.0 - black;
    }
    if (s.glow > 0.0) {
        let c = fbm((shown.local * l.half + l.offset) * 22.0 + vec3f(0.0), l.seed + 3u);
        k.albedo += vec3f(5.0, 0.85, 0.07) * s.glow * smoothstep(0.56, 0.80, c + 0.12 * s.glow);
    }
    if ((l.material & 0x400u) != 0u) {
        // a bright line around what is selected and hardly a tint, so its own colours can be judged
        let wide = max(i32(sc.size.y / 420.0), 1);
        var edge = false;
        for (var i = 0; i < 8; i++) {
            let a = f32(i) * 0.7853982;
            let q = at + vec2i(round(vec2f(cos(a), sin(a)) * f32(wide)));
            let other = textureLoad(t_id, clamp(q, vec2i(0), vec2i(sc.size.xy) - 1), 0).xy;
            edge = edge || other.x == 0u || (other.y & 255u) >= 100u || (looks[other.x - 1u].material & 0x400u) == 0u;
        }
        k.albedo = select(mix(k.albedo, vec3f(1.0, 0.10, 0.60), 0.07), vec3f(1.9, 0.25, 1.25), edge);
    }
    o.albedo = vec4f(k.albedo, k.rough);
    o.normal = vec4f(n, k.metal);
    return o;
}
