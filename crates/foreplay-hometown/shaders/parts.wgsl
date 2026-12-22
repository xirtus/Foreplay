// SPDX-License-Identifier: MPL-2.0
// Hometown parts: the solid material inside every board, worked out from the place in the board.

struct PartLook {
    paint: vec3f, material: u32,        // low byte material, bits 8.. flags
    half: vec3f, seed: u32,
    offset: vec3f, burn: f32,
    size: vec3f, wet: f32,
};
@group(3) @binding(0) var<storage, read> looks: array<PartLook>;

struct GBufferOut {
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
        case 100u: {                                                                                           // the ground: lawn
            let f = fbm(vec3f(q.xy * 0.5, 0.0), 3u);
            let g = noise(vec3f(q.xy * 60.0, 0.0), 4u);
            base = mix(vec3f(0.07, 0.11, 0.03), vec3f(0.16, 0.19, 0.06), f) * (0.45 + 1.0 * g);
            k.rough = 1.0;
            k.bump = vec3f(noise(vec3f(q.xy * 70.0, 2.0), 5u) - 0.5, noise(vec3f(q.xy * 70.0, 9.0), 5u) - 0.5, 0.0) * 0.8;
        }
        case 101u: {                                                                                           // paving slabs
            let g = abs(fract(q.xy / vec2f(0.9, 0.6)) - 0.5) * vec2f(0.9, 0.6);
            let gap = 1.0 - smoothstep(0.0, 0.006, min(0.45 - g.x, 0.30 - g.y));
            let id = vec3i(vec2i(floor(q.xy / vec2f(0.9, 0.6))), 0);
            base = vec3f(0.34, 0.33, 0.315) * (0.85 + 0.25 * hash3i(id, 7u)) * (0.85 + 0.3 * fbm(vec3f(q.xy * 6.0, 0.0), 9u)) * (1.0 - 0.6 * gap);
            k.rough = 0.9;
        }
        case 102u: {                                                                                           // asphalt road
            base = vec3f(0.075) * (0.6 + 0.8 * noise(vec3f(q.xy * 190.0, 0.0), 2u)) * (0.85 + 0.3 * fbm(vec3f(q.xy * 0.8, 0.0), 6u));
            k.rough = 0.95;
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

fn part_skin(s: ScatterSurface, n: vec3f, l: PartLook, m: u32) -> Skin {
    let p = s.local_pos * l.half;
    let b = p + l.offset;
    // order the axes: x longest, z thinnest
    var q = b; var sz = l.size;
    var ln = s.local_pos;
    let a = abs(ln);
    // object space face normal
    var fnl = vec3f(0.0);
    if (a.x >= a.y && a.x >= a.z) { fnl.x = sign(ln.x); } else if (a.y >= a.z) { fnl.y = sign(ln.y); } else { fnl.z = sign(ln.z); }
    // a face that is not the board's own outer face is a break
    let out_ = abs(b * fnl) - l.size * 0.5 * abs(fnl);
    let broken = (out_.x + out_.y + out_.z) < -0.002 && (s.material == 0u || s.material == 5u);
    if ((l.material & 0x800u) == 0u && m != 11u) {
    if (sz.x < sz.y) { let t = q.x; q.x = q.y; q.y = t; let u = sz.x; sz.x = sz.y; sz.y = u; let v = fnl.x; fnl.x = fnl.y; fnl.y = v; }
    if (sz.y < sz.z) { let t = q.y; q.y = q.z; q.z = t; let u = sz.y; sz.y = sz.z; sz.z = u; let v = fnl.y; fnl.y = fnl.z; fnl.z = v; }
    if (sz.x < sz.y) { let t = q.x; q.x = q.y; q.y = t; let u = sz.x; sz.x = sz.y; sz.y = u; let v = fnl.x; fnl.x = fnl.y; fnl.y = v; }
    }
    if (m == 11u) {
        // courses are laid along the wall, from the corner of the board
        q = b.xzy + sz.xzy * 0.5;
        fnl = fnl.xzy;
    }
    let px = length(fwidth(p));
    return skin_of(m, q, fnl, sz, l.seed, l.paint.x >= 0.0, l.paint, broken, px);
}

fn scatter_gbuffer(s: ScatterSurface, n0: vec3f) -> GBufferOut {
    let l = looks[s.seed];
    let m = l.material & 0xffu;
    var o: GBufferOut;
    var k = part_skin(s, n0, l, m);
    var n = normalize(n0 + k.bump * 0.35);
    // worn arrises: the last 2 mm of a box edge turn towards the light
    if (s.material == 0u && m < 100u) {
        let d = (1.0 - abs(s.local_pos)) * l.half;
        let w = min(0.004, min(l.half.x, min(l.half.y, l.half.z)) * 0.3);
        let far = length(fwidth(s.local_pos * l.half));
        let sheet = m == 2u || m == 18u || m == 19u || m == 20u || m == 17u || m == 11u || m == 8u || m == 4u || m == 6u;
        let e = (vec3f(1.0) - smoothstep(vec3f(0.0), vec3f(w), d)) * select(smoothstep(w * 1.4, w * 0.5, far), 0.0, sheet);
        let i = instances_axis(s, e * sign(s.local_pos));
        n = normalize(n + i * 0.7);
    }
    if (s.material == 4u) {
        // leaves: cut the cards into blades
        k.rough = 0.55;
        k.albedo *= 0.7 + 0.6 * hash1(s.seed ^ u32(s.uv.x * 37.0));
    }
    // fire: brown, then black and cracked, glowing while hot
    if (l.burn > 0.0) {
        let c = fbm((s.local_pos * l.half + l.offset) * 14.0, l.seed);
        let brown = smoothstep(0.02, 0.35, l.burn + (c - 0.5) * 0.25);
        let black = smoothstep(0.25, 0.6, l.burn + (c - 0.5) * 0.5);
        k.albedo = mix(k.albedo, k.albedo * vec3f(0.42, 0.28, 0.18), brown);
        k.albedo = mix(k.albedo, vec3f(0.012, 0.011, 0.010) * (0.6 + c), black);
        k.rough = mix(k.rough, 0.85, brown);
        k.metal *= 1.0 - black;
    }
    if (s.a > 0.0) {
        let c = fbm((s.local_pos * l.half + l.offset) * 22.0 + vec3f(0.0, 0.0, s.sat), l.seed + 3u);
        k.albedo += vec3f(5.0, 1.25, 0.14) * s.a * smoothstep(0.42, 0.75, c + 0.18 * s.a);
    }
    if ((l.material & 0x400u) != 0u) {
        // selected
        k.albedo = mix(k.albedo, vec3f(1.6, 0.10, 0.85), 0.28);
    }
    k.albedo = mix(k.albedo, k.albedo * 0.55, l.wet);
    k.rough = mix(k.rough, 0.15, l.wet * 0.8);
    o.albedo = vec4f(k.albedo, k.rough);
    o.normal = vec4f(n, k.metal);
    return o;
}

/// Turns an object-space direction to world space with the axes the hardware derivatives know.
fn instances_axis(s: ScatterSurface, v: vec3f) -> vec3f {
    let dx = dpdx(s.world_pos); let dy = dpdy(s.world_pos);
    let l = looks[s.seed].half;
    let ax = dpdx(s.local_pos * l); let ay = dpdy(s.local_pos * l);
    // least squares inside the face plane: express v by the two screen steps
    let g11 = dot(ax, ax); let g12 = dot(ax, ay); let g22 = dot(ay, ay);
    let det = g11 * g22 - g12 * g12;
    if (abs(det) < 1e-20) { return vec3f(0.0); }
    let b1 = dot(v, ax); let b2 = dot(v, ay);
    let c1 = (g22 * b1 - g12 * b2) / det; let c2 = (g11 * b2 - g12 * b1) / det;
    return dx * c1 + dy * c2;
}
