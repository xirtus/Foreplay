// SPDX-License-Identifier: MPL-2.0
// The surface of a RockForge rock. No textures and no uv unwrapping: the look is worked out
// at the point, in the rock's own space, from what the cook stored on the mesh.
//
//   rock_look(RockAt) -> RockSkin
//
// Every name starts with `rock_`, so the file can be pasted beside any other shader.

struct RockAt {
    p: vec3f,        // place in the rock's own space, metres
    n: vec3f,        // surface normal, same space
    up: vec3f,       // the world's up, same space
    height: f32,     // metres above the ground
    bed: f32,        // vertex uv.x
    fresh: f32,      // vertex uv.y
    open: f32,       // vertex aux
    kind: u32,       // Lithology: granite sandstone limestone basalt slate gneiss
    seed: u32,
    px: f32,         // width of a pixel there, metres
    lichen: f32,     // 0 none .. 1 old and crusted
    moss: f32,       // 0 dry open place .. 1 damp wood
    soil: vec3f,     // colour of the ground it stands in
};

struct RockSkin {
    albedo: vec3f,   // linear
    normal: vec3f,   // same space as the input
    rough: f32,
    moss: f32,       // how much moss covers the point
};

fn rock_h(q: vec3i) -> u32 {
    var h = u32(q.x) * 0x8da6b343u + u32(q.y) * 0xd8163841u + u32(q.z) * 0xcb1ab31fu;
    h ^= h >> 15u; h *= 0x2c1b3c6du; h ^= h >> 12u; h *= 0x297a2d39u;
    return h ^ (h >> 15u);
}
fn rock_f(h: u32) -> f32 { return f32(h >> 8u) / 16777216.0; }
fn rock_f3(h: u32) -> vec3f {
    return vec3f(f32(h & 1023u), f32((h >> 10u) & 1023u), f32((h >> 20u) & 1023u)) / 1023.0;
}
fn rock_ss(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
// Gradient noise with its slope: xyz slope, w value about -1..1.
// The eight corners of a cell are worked out four at a time and without arrays: many cards keep those in slow memory.
fn rock_h4(z: u32, i: vec3u) -> vec4u {
    let x = i.x * 0x8da6b343u + vec4u(0u, 0x8da6b343u, 0u, 0x8da6b343u);
    var h = x + (i.y * 0xd8163841u + vec4u(0u, 0u, 0xd8163841u, 0xd8163841u)) + (i.z + z) * 0xcb1ab31fu;
    h ^= h >> vec4u(15u); h *= 0x2c1b3c6du; h ^= h >> vec4u(12u); h *= 0x297a2d39u;
    return h ^ (h >> vec4u(15u));
}
struct RockFour { x: vec4f, y: vec4f, z: vec4f, v: vec4f }; // slopes and values at the four corners of one side
fn rock_four(z: u32, i: vec3u, f: vec3f) -> RockFour {
    let h = rock_h4(z, i); let m = 2.8 / 1023.0;
    var o: RockFour;
    o.x = vec4f(h & vec4u(1023u)) * m - 1.4;
    o.y = vec4f((h >> vec4u(10u)) & vec4u(1023u)) * m - 1.4;
    o.z = vec4f((h >> vec4u(20u)) & vec4u(1023u)) * m - 1.4;
    o.v = o.x * (f.x - vec4f(0.0, 1.0, 0.0, 1.0)) + o.y * (f.y - vec4f(0.0, 0.0, 1.0, 1.0)) + o.z * (f.z - f32(z));
    return o;
}
fn rock_nd(p: vec3f) -> vec4f {
    let i = vec3u(vec3i(floor(p)));
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let d = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    let a = rock_four(0u, i, f); let b = rock_four(1u, i, f);
    let wx = vec2f(1.0 - u.x, u.x); let wy = vec2f(1.0 - u.y, u.y);
    let w = vec4f(wx * wy.x, wx * wy.y);
    let v = mix(a.v, b.v, u.z);
    let g = vec3f(dot(mix(a.x, b.x, u.z), w), dot(mix(a.y, b.y, u.z), w), dot(mix(a.z, b.z, u.z), w));
    let s = vec3f(dot(v.yw - v.xz, wy), dot(v.zw - v.xy, wx), dot(b.v - a.v, w));
    return vec4f(g + d * s, dot(v, w));
}
fn rock_n(p: vec3f) -> f32 {
    let i = vec3u(vec3i(floor(p)));
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let v = mix(rock_four(0u, i, f).v, rock_four(1u, i, f).v, u.z);
    let w = mix(v.xz, v.yw, u.x);
    return mix(w.x, w.y, u.y);
}
fn rock_turn(p: vec3f) -> vec3f {
    return vec3f(1.6 * p.y + 1.2 * p.z, -1.6 * p.x + 0.72 * p.y - 0.96 * p.z,
                 -1.2 * p.x - 0.96 * p.y + 1.28 * p.z) + 17.3;
}
fn rock_fbm(p0: vec3f, octaves: i32) -> f32 {
    var p = p0; var a = 1.0; var s = 0.0;
    for (var i = 0; i < octaves; i++) { s += a * rock_n(p); a *= 0.5; p = rock_turn(p); }
    return s;
}
// Fades detail of wavelength `w` out before it gets finer than the pixels.
fn rock_keep(w: f32, px: f32) -> f32 { return rock_ss(1.2, 3.5, w / px); }

// The nearest and the next nearest of the points strewn one to a cell, each `from_ + span * random`
// into its own; squares of how far they are, and the nearest one's number.
struct RockNear { a: f32, b: f32, id: u32 };
fn rock_near(i: vec3i, f: vec3f, from_: f32, span: f32) -> RockNear {
    var o = RockNear(81.0, 81.0, 0u);
    let hz = (vec3u(u32(i.z)) + vec3u(0xffffffffu, 0u, 1u)) * 0xcb1ab31fu;
    let m = span / 1023.0;
    for (var y = -1; y < 2; y++) {
        for (var x = -1; x < 2; x++) {
            // three cells at a time, one behind the other
            var h = u32(i.x + x) * 0x8da6b343u + u32(i.y + y) * 0xd8163841u + hz;
            h ^= h >> vec3u(15u); h *= 0x2c1b3c6du; h ^= h >> vec3u(12u); h *= 0x297a2d39u; h ^= h >> vec3u(15u);
            let qx = f32(x) + from_ - f.x + m * vec3f(h & vec3u(1023u));
            let qy = f32(y) + from_ - f.y + m * vec3f((h >> vec3u(10u)) & vec3u(1023u));
            let qz = vec3f(-1.0, 0.0, 1.0) + from_ - f.z + m * vec3f((h >> vec3u(20u)) & vec3u(1023u));
            let d = qx * qx + qy * qy + qz * qz;
            if (d.x < o.a) { o = RockNear(d.x, o.a, h.x); } else { o.b = min(o.b, d.x); }
            if (d.y < o.a) { o = RockNear(d.y, o.a, h.y); } else { o.b = min(o.b, d.y); }
            if (d.z < o.a) { o = RockNear(d.z, o.a, h.z); } else { o.b = min(o.b, d.z); }
        }
    }
    return o;
}

// Crystals packed tight: x distance to the nearest border (cells), y,z,w random per crystal.
fn rock_grains(p: vec3f) -> vec4f {
    let n = rock_near(vec3i(floor(p)), fract(p), 0.0, 1.0);
    let r = rock_f3(n.id * 0x9e3779b1u ^ (n.id >> 13u));
    return vec4f(sqrt(n.b) - sqrt(n.a), r);
}

// Crusts of lichen: round patches with a ragged lobed rim, older in the middle.
// x cover, y place from rim to middle, z which kind.
fn rock_crust(p: vec3f, size: f32, share: f32, seed: f32) -> vec3f {
    let q = p / size + seed;
    let wob = vec3f(rock_n(q * 2.3), rock_n(q * 2.3 + 40.0), rock_n(q * 2.3 + 80.0)) * 0.34
        + vec3f(rock_n(q * 7.0), rock_n(q * 7.0 + 40.0), rock_n(q * 7.0 + 80.0)) * 0.13;
    let w = q + wob;
    let i = vec3i(floor(w));
    let f = fract(w);
    var best = vec3f(0.0);
    for (var k = 0; k < 27; k++) {
        let c = vec3i(k % 3, (k / 3) % 3, k / 9) - 1;
        let h = rock_h(i + c + 1000);
        if (rock_f(h) > share) { continue; }
        let r3 = rock_f3(h * 0x9e3779b1u);
        let r = 0.28 + 0.55 * r3.z;
        let d = length(vec3f(c) + 0.2 + 0.6 * rock_f3(h * 0x85ebca6bu) - f);
        let e = 1.0 - d / r;
        if (e > best.y) { best = vec3f(rock_ss(0.0, 0.05, e), e, r3.x); }
    }
    return best;
}

// Marks of water on the steep sides of a rock. Worked out in the rock's own space, so nothing
// stretches or repeats.
//
// x: 1 where water runs down and leaves its dark film. y: 1 along the rim of a run, where it
// dries and leaves a pale line.
fn rock_runs(p: vec3f, n: vec3f, up: vec3f, old: f32) -> vec2f {
    let steep = rock_ss(0.80, 0.35, abs(dot(n, up))) * old;
    if (steep <= 0.0) { return vec2f(0.0); }
    // some stretches of the edge above shed water, most do not
    let y = dot(p, up);
    let gate = rock_ss(-0.12, 0.30, rock_n((p - up * y * 0.75) * 7.0 + 91.0)) * steep;
    if (gate <= 0.0) { return vec2f(0.0); }
    // narrow across, long down, wandering a little, each with its own length
    let side = p - up * y + vec3f(rock_n(p * 11.0 + 3.0), 0.0, rock_n(p * 11.0 + 9.0)) * 0.009;
    let q = side * 42.0 + up * y * 1.9;
    let v = rock_n(q) + 0.45 * rock_n(q * 2.7 + 11.0) + 0.10 * rock_n(p * 160.0);
    return vec2f(rock_ss(0.10, 0.34, v), rock_ss(-0.02, 0.05, v) * rock_ss(0.14, 0.07, v)) * gate;
}

fn rock_look(a: RockAt) -> RockSkin {
    let s = vec3f(rock_f(rock_h(vec3i(i32(a.seed), 1, 7))), rock_f(rock_h(vec3i(i32(a.seed), 2, 7))),
                  rock_f(rock_h(vec3i(i32(a.seed), 3, 7))));
    let p = a.p + s * 23.0;
    // A scar has a border: the mesh only knows it to a few millimetres, so roughen and sharpen it.
    let ragged = a.fresh + 0.16 * rock_n(p * 60.0) + 0.10 * rock_n(p * 190.0) * rock_keep(0.005, a.px);
    let old = 1.0 - 0.62 * rock_ss(0.30, 0.48, ragged) * a.fresh;
    var c: vec3f;          // the rock inside
    var skin: vec3f;       // the weathered rind
    var bump_mm = 0.35;    // height of the grain
    var bump_w = 0.004;    // its wavelength
    var rough = 0.85;
    let broad = rock_fbm(p * 3.1, 3);
    let blot = rock_fbm(p * 17.0 + 5.0, 3);
    if (a.kind == 0u || a.kind == 5u) {
        // granite and gneiss: feldspar, quartz and mica, in bands when gneiss
        let k = rock_keep(0.0032, a.px);
        let pink = s.y * s.y;
        let feld = mix(vec3f(0.42, 0.40, 0.37), vec3f(0.44, 0.31, 0.25), pink);
        let quartz = vec3f(0.27, 0.265, 0.26);
        let mica = vec3f(0.028, 0.027, 0.029);
        var share = vec3f(0.50, 0.32, 0.18);
        if (a.kind == 5u) {
            let dark = rock_ss(0.35, 0.65, a.bed + 0.25 * blot);
            share = mix(vec3f(0.55, 0.36, 0.09), vec3f(0.22, 0.26, 0.52), dark);
        }
        let mean = feld * share.x + quartz * share.y + mica * share.z;
        c = mean;
        if (k > 0.0) {
            let g = rock_grains(p / 0.0030 + 0.45 * vec3f(blot, broad, -blot) + 0.30 * rock_n(p / 0.0019));
            var one = feld * (0.85 + 0.3 * g.z);
            if (g.y > share.x) { one = quartz * (0.8 + 0.4 * g.z); }
            if (g.y > share.x + share.y) { one = mica * (0.6 + 1.2 * g.z); }
            c = mix(mean, one, k * mix(0.38, 0.55, a.fresh));
        }
        skin = mix(c * 0.38, mean * vec3f(0.315, 0.255, 0.20), 0.70);
        bump_mm = 0.80;
        bump_w = 0.0055;
    } else if (a.kind == 1u) {
        // sandstone: iron in the beds
        let iron = mix(vec3f(0.40, 0.31, 0.20), vec3f(0.36, 0.20, 0.12), s.y);
        c = mix(iron, vec3f(0.44, 0.38, 0.29), a.bed) * (1.0 + 0.20 * blot);
        c *= 1.0 + 0.16 * rock_n(p / 0.0011) * rock_keep(0.0011, a.px);
        skin = c * vec3f(0.44, 0.40, 0.36);
        // laid down in thin layers, some darker with iron
        let lam = rock_n(vec3f(p.x * 6.0, p.y * 210.0 + 1.5 * broad * 8.0, p.z * 6.0));
        skin *= 1.0 + 0.22 * lam * rock_keep(0.006, a.px);
        bump_mm = 0.24;
        bump_w = 0.0022;
        rough = 0.92;
    } else if (a.kind == 2u) {
        // limestone: pale, grey where rain has worked it
        c = mix(vec3f(0.33, 0.31, 0.265), vec3f(0.28, 0.25, 0.20), s.y) * (0.9 + 0.2 * a.bed);
        c *= 1.0 + 0.10 * blot;
        skin = mix(c * 0.42, vec3f(0.135, 0.134, 0.125), 0.55);
        bump_mm = 0.30;
        bump_w = 0.0060;
    } else if (a.kind == 3u) {
        // basalt: near black inside, a brown-grey rind
        c = vec3f(0.058, 0.058, 0.060) * (1.0 + 0.25 * blot);
        c += vec3f(0.05) * rock_ss(0.55, 0.75, rock_n(p / 0.0035)) * rock_keep(0.0035, a.px);
        skin = mix(vec3f(0.082, 0.074, 0.065), vec3f(0.100, 0.078, 0.056), s.y);
        bump_mm = 0.28;
        bump_w = 0.0045;
    } else {
        // slate: blue, green or purple grey, rust along the partings
        c = mix(vec3f(0.066, 0.073, 0.082), vec3f(0.074, 0.080, 0.068), s.y);
        c = mix(c, vec3f(0.072, 0.066, 0.070), rock_ss(0.6, 0.9, s.z)) * (0.8 + 0.4 * a.bed);
        skin = mix(c * 1.05, vec3f(0.115, 0.076, 0.044), 0.55 * rock_ss(0.1, 0.6, broad + 0.4 * blot));
        bump_mm = 0.08;
        bump_w = 0.0040;
        rough = 0.62;
    }

    // Weather: the rind, water stains down the sides, dirt in the hollows.
    c = mix(c, skin, clamp(old * (0.80 + 0.35 * broad), 0.0, 1.0));
    c *= max(0.35, 1.0 + 0.42 * broad + 0.26 * blot);
    let level = dot(a.n, a.up);
    let side = a.p - a.up * dot(a.p, a.up);
    let run = rock_fbm(vec3f(side.x, side.z, side.y) * 21.0 + a.up * dot(a.p, a.up) * 1.6 + s * 9.0, 3);
    c *= 1.0 - 0.38 * rock_ss(0.05, 0.55, run) * old * rock_ss(0.75, 0.25, abs(level));
    let runs = rock_runs(p, a.n, a.up, old);
    c *= mix(vec3f(1.0), vec3f(0.46, 0.43, 0.41), runs.x);
    c = mix(c, vec3f(0.30, 0.29, 0.26), 0.20 * runs.y);
    let hollow = rock_ss(0.88, 0.45, a.open);
    c *= mix(vec3f(1.0), vec3f(0.50, 0.45, 0.38), hollow * 0.85);

    var n = a.n;
    // the grain stands up from the face
    let k1 = rock_keep(bump_w, a.px);
    let k2 = rock_keep(bump_w * 4.0, a.px);
    let k3 = rock_keep(0.022, a.px);
    var slope = vec3f(0.0);
    if (k1 > 0.0) { slope += rock_nd(p / bump_w).xyz * (bump_mm * 0.001 / bump_w) * k1; }
    if (k2 > 0.0) { slope += rock_nd(p / (bump_w * 4.0) + 7.0).xyz * (bump_mm * 0.0022 / (bump_w * 4.0)) * k2; }
    // and the face is uneven at a finger's width, more than the mesh can hold
    if (k3 > 0.0) {
        let q = p / 0.022;
        let a1 = rock_nd(q);
        let a2 = rock_nd(rock_turn(q));
        let a3 = rock_nd(rock_turn(rock_turn(q)));
        slope += (a1.xyz + 1.1 * a2.xyz + 1.0 * a3.xyz * rock_keep(0.0055, a.px)) * 0.075 * old * k3;
        c *= 1.0 + 0.16 * a2.w + 0.14 * a3.w;
    }
    // little broken facets, each tipped its own way
    let kf = rock_keep(0.006, a.px);
    if (kf > 0.0) {
        let q = p / 0.0065;
        let g = rock_grains(q + 0.35 * vec3f(rock_n(q * 1.7), rock_n(q * 1.7 + 30.0), rock_n(q * 1.7 + 60.0)));
        let rugged = 0.35 + 0.65 * rock_ss(-0.3, 0.4, rock_n(p * 11.0 + 3.0));
        slope += (g.yzw - 0.5) * 0.42 * rugged * kf;
        c *= 1.0 + 0.24 * (g.y - 0.5) * rugged * kf;
    }
    // Weathered skin crumbles: knobs and hollows from a finger's width down to a grain. The
    // hollows keep dust and shade, the knobs are rubbed pale.
    let kc = rock_keep(0.012, a.px);
    if (kc > 0.0) {
        let q = p / 0.012;
        let h1 = rock_nd(q);
        let h2 = rock_nd(rock_turn(q));
        let h3 = rock_nd(rock_turn(rock_turn(q)));
        let k3b = rock_keep(0.003, a.px);
        let k4b = rock_keep(0.0015, a.px);
        let h4 = rock_nd(rock_turn(rock_turn(rock_turn(q))));
        let much = old * (0.45 + 0.75 * rock_ss(-0.4, 0.4, rock_n(p * 9.0 + 71.0)));
        slope += (h1.xyz + 1.15 * h2.xyz + 1.25 * h3.xyz * k3b + 1.2 * h4.xyz * k4b) * 0.18 * much * kc;
        let h = h1.w + 0.6 * h2.w + 0.5 * h3.w * k3b + 0.4 * h4.w * k4b;
        c *= 1.0 + much * kc * (0.42 * rock_ss(0.0, 0.7, h) - 0.52 * rock_ss(0.0, -0.6, h));
    }
    // sockets where a grain or a pebble fell out
    let k4 = rock_keep(0.0045, a.px);
    if (k4 > 0.0) {
        let q = p / 0.0085;
        let h = rock_nd(q);
        let where_ = rock_ss(-0.2, 0.4, rock_n(p * 14.0 + 21.0));
        let socket = rock_ss(0.34, 0.52, h.w) * where_ * k4;
        c *= 1.0 - 0.55 * socket;
        slope -= h.xyz * 0.45 * rock_ss(0.26, 0.38, h.w) * rock_ss(0.62, 0.44, h.w) * where_ * k4;
    }

    // Lichen likes old open faces with light.
    if (a.lichen > 0.0) {
        let place = old * rock_ss(0.55, 0.85, a.open) * rock_ss(-0.45, 0.25, level) * rock_ss(0.01, 0.06, a.height);
        let patchy = rock_ss(-0.10, 0.55, rock_fbm(p * 3.7 + 60.0, 3));
        let share = a.lichen * place * patchy;
        let big = rock_crust(p, 0.042, 0.62 * share, s.x * 70.0);
        let small = rock_crust(p, 0.013, 0.42 * share, s.y * 90.0);
        let grit = 1.0 + 0.35 * rock_n(p / 0.0016) * rock_keep(0.0016, a.px);
        // map lichen pale green-grey, a dark grey crust, a little orange
        var lc = mix(vec3f(0.205, 0.225, 0.165), vec3f(0.265, 0.275, 0.225), rock_ss(0.1, 0.6, big.y));
        if (big.z > 0.62) { lc = mix(vec3f(0.050, 0.050, 0.047), vec3f(0.105, 0.105, 0.098), rock_ss(0.0, 0.5, big.y)); }
        c = mix(c, lc * grit, big.x * (0.45 + 0.35 * rock_ss(-0.4, 0.4, blot)));
        var sc = vec3f(0.245, 0.255, 0.215);
        if (small.z > 0.45) { sc = vec3f(0.060, 0.058, 0.052); }
        if (small.z > 0.95) { sc = vec3f(0.30, 0.155, 0.040); }
        c = mix(c, sc * grit, small.x * 0.60);
        let k = max(big.x, small.x) * rock_keep(0.0016, a.px);
        slope += rock_nd(p / 0.0028 + 30.0).xyz * 0.16 * k;
        rough = mix(rough, 0.95, max(big.x, small.x));
    }

    // Splashed earth round the foot.
    let foot = rock_ss(0.055, 0.0, a.height + 0.030 * blot + 0.016 * rock_n(p * 90.0));
    c = mix(c, a.soil * (0.9 + 0.3 * blot), foot * 0.75);

    // Moss starts in the hollows and on level shoulders near the ground.
    var moss = 0.0;
    if (a.moss > 0.0) {
        let want = 0.62 * rock_ss(0.0, 0.85, level) + 0.55 * hollow + 0.35 * rock_ss(0.20, 0.0, a.height)
            - 0.35 * a.fresh + 0.42 * broad + 0.30 * blot + 0.10 * rock_n(p * 130.0);
        moss = rock_ss(1.12 - 0.85 * a.moss, 1.22 - 0.85 * a.moss, want) * rock_ss(-0.35, 0.1, level);
        let tuft = rock_nd(p / 0.0065 + 11.0);
        let fine = rock_nd(p / 0.0021 + 3.0);
        let tk = rock_keep(0.0065, a.px);
        let fk = rock_keep(0.0021, a.px);
        var mc = mix(vec3f(0.014, 0.022, 0.005), vec3f(0.055, 0.068, 0.015), 0.5 + 0.5 * tuft.w * tk);
        mc *= 1.0 + 0.45 * fine.w * fk;
        mc = mix(mc, vec3f(0.075, 0.066, 0.022), rock_ss(0.1, 0.7, blot) * 0.5);
        c = mix(c, mc, moss);
        slope = mix(slope, tuft.xyz * 0.65 * tk + fine.xyz * 0.40 * fk, moss);
        rough = mix(rough, 0.97, moss);
    }
    n = normalize(n - (slope - n * dot(slope, n)));
    return RockSkin(max(c, vec3f(0.004)), n, rough, moss);
}
