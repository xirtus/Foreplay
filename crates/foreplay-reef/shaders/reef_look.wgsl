// SPDX-License-Identifier: MPL-2.0
// The surface of a piece of reef. No textures and no bindings. Paste rock_look.wgsl before it.
//
//   reef_look(ReefAt) -> ReefSkin
//
// Colour only knows white light: the game's water takes the red away and adds caustics.

struct ReefAt {
    p: vec3f,        // place in the piece's own space, metres
    n: vec3f,        // surface normal, same space
    up: vec3f,       // the world's up, same space
    own: f32,        // vertex uv.x
    light: f32,      // vertex uv.y: share of the light from above
    open: f32,       // vertex aux
    kind: u32,       // Piece::kind
    seed: u32,
    px: f32,         // width of a pixel there, metres
    life: f32,       // 0 bare dead rock .. 1 a healthy reef
    sand: vec3f,     // colour of the sea floor, linear
};

struct ReefSkin {
    albedo: vec3f,   // linear
    normal: vec3f,   // same space as the input
    rough: f32,
    cover: f32,      // below one half there is a hole: discard
};

// One layer of something that spreads over rock in patches: x cover, y way in from its rim,
// z a random number for the patch.
fn reef_patch(p: vec3f, size: f32, share: f32, seed: f32, px: f32) -> vec3f {
    if (share <= 0.0) { return vec3f(0.0); }
    // too far to see one: as much of its colour as there is on the whole
    let mean = vec3f(0.85 * min(share, 1.0), 0.15, 0.5);
    let keep = rock_keep(size, px);
    if (keep <= 0.0) { return mean; }
    let q = p / size + seed;
    let w = q + vec3f(rock_n(q * 1.7), rock_n(q * 1.7 + 40.0), rock_n(q * 1.7 + 80.0)) * 0.42
        + vec3f(rock_n(q * 5.0), rock_n(q * 5.0 + 40.0), rock_n(q * 5.0 + 80.0)) * 0.12;
    let c = rock_near(vec3i(floor(w)) + 500, fract(w), 0.15, 0.7);
    let r = rock_f3(c.id * 0x9e3779b1u ^ (c.id >> 13u));
    let e = (sqrt(c.b) - sqrt(c.a)) * 0.5;
    let on = select(0.0, 1.0, r.x < share);
    return mix(mean, vec3f(on * rock_ss(0.0, 0.03, e), e, r.y), keep);
}

// Reef rock, kind 0, and rubble, kind 1.
fn reef_rock_look(a: ReefAt) -> ReefSkin {
    let s = vec3f(rock_f(rock_h(vec3i(i32(a.seed), 11, 7))), rock_f(rock_h(vec3i(i32(a.seed), 12, 7))),
                  rock_f(rock_h(vec3i(i32(a.seed), 13, 7))));
    let p = a.p + s * 31.0;
    let level = dot(a.n, a.up);
    let broad = rock_fbm(p * 1.9, 3);
    let blot = rock_fbm(p * 13.0 + 5.0, 3);
    let hollow = rock_ss(0.86, 0.35, a.open);
    let lit = clamp(a.light + 0.10 * broad, 0.0, 1.0);
    let loose = select(0.0, 1.0, a.kind == 1u);

    // Old limestone under a felt of short algae, browner in the light, greyer in the shade.
    let stone = vec3f(0.20, 0.175, 0.13) * (1.0 + 0.25 * blot);
    let turf_c = mix(vec3f(0.092, 0.068, 0.036), vec3f(0.056, 0.058, 0.024), rock_ss(-0.3, 0.5, broad + 0.5 * blot));
    let felt = clamp(0.62 + 0.5 * rock_fbm(p * 5.0 + 9.0, 3) + 0.25 * rock_n(p * 60.0), 0.0, 1.0);
    var c = mix(stone, turf_c, felt * mix(0.45, 0.95, lit) * mix(1.0, 0.75, loose));
    var rough = 0.95;
    var slope = vec3f(0.0);

    // Relief too small for the mesh: pits, grains, the skeletons of the corals that built it.
    let k0 = rock_keep(0.030, a.px);
    let k1 = rock_keep(0.009, a.px);
    let k2 = rock_keep(0.0026, a.px);
    if (k0 > 0.0) {
        let g = rock_nd(p / 0.030);
        slope += g.xyz * 0.26 * k0;
        c *= 1.0 + 0.30 * g.w * k0;
    }
    if (k1 > 0.0) {
        let g = rock_nd(p / 0.009 + 7.0);
        let g2 = rock_nd(rock_turn(p / 0.009));
        slope += (g.xyz + 0.8 * g2.xyz) * 0.24 * k1;
        c *= 1.0 + (0.34 * g.w + 0.22 * g2.w) * k1;
        // bored pits, dark inside
        let h = rock_nd(p / 0.016 + 3.0);
        let pit = rock_ss(0.30, 0.50, h.w) * rock_ss(-0.2, 0.3, rock_n(p * 9.0 + 21.0)) * k1;
        c *= 1.0 - 0.72 * pit;
        slope -= h.xyz * 0.5 * rock_ss(0.22, 0.34, h.w) * rock_ss(0.56, 0.40, h.w) * k1;
    }
    if (k2 > 0.0) {
        let g = rock_nd(p / 0.0026 + 17.0);
        slope += g.xyz * 0.30 * k2;
        c *= 1.0 + 0.32 * g.w * k2;
    }

    // Crust of pink stony algae: thin plates with a pale growing rim, most of it off the very
    // top and out of the deep shade.
    let want = a.life * rock_ss(0.10, 0.30, lit) * mix(1.0, 0.65, rock_ss(0.75, 1.0, lit)) * rock_ss(0.15, 0.55, a.open);
    for (var i = 0; i < 2; i++) {
        let size = select(0.034, 0.115, i == 0);
        let m = reef_patch(p, size, 0.40 * want * (0.35 + 0.9 * rock_ss(-0.3, 0.4, rock_n(p * 2.7 + 50.0))), s.x * 40.0 + f32(i) * 9.0, a.px);
        if (m.x <= 0.0) { continue; }
        var pink = mix(vec3f(0.180, 0.072, 0.082), vec3f(0.112, 0.048, 0.066), m.z);
        pink = mix(pink, vec3f(0.225, 0.130, 0.105), rock_ss(0.75, 0.95, m.z));
        pink *= 1.0 + 0.28 * blot + 0.18 * rock_n(p * 210.0) * k2;
        pink = mix(pink, vec3f(0.34, 0.25, 0.23), 0.55 * rock_ss(0.06, 0.0, m.y));
        c = mix(c, pink, m.x * (0.82 - 0.2 * hollow));
        slope *= 1.0 - 0.45 * m.x;
        rough = mix(rough, 0.72, m.x);
    }

    // Sponges and sea squirts live where weed cannot: under ledges and in hollows. One kind rules
    // a stretch of rock, with a few others among it.
    let shade = a.life * (1.0 - loose) * rock_ss(0.45, 0.12, lit) * rock_ss(0.03, 0.12, a.open);
    if (shade > 0.0) {
        let rule = 0.5 + 0.9 * rock_n(p * 1.3 + 33.0);
        for (var i = 0; i < 2; i++) {
            let size = select(0.040, 0.21, i == 0);
            let where_ = rock_ss(-0.05, 0.40, rock_n(p * 2.1 + 12.0 + f32(i) * 7.0));
            let m = reef_patch(p + 5.0, size, select(0.30, 0.42, i == 0) * shade * where_, s.y * 40.0 + f32(i) * 17.0, a.px);
            if (m.x <= 0.0) { continue; }
            let kind = clamp(mix(rule, m.z, 0.30), 0.0, 1.0);
            var sp = vec3f(0.34, 0.088, 0.016);                                 // orange
            if (kind > 0.36) { sp = vec3f(0.155, 0.022, 0.018); }               // dark red
            if (kind > 0.54) { sp = vec3f(0.31, 0.175, 0.036); }                // ochre
            if (kind > 0.70) { sp = vec3f(0.085, 0.045, 0.110); }               // purple
            if (kind > 0.86) { sp = vec3f(0.24, 0.225, 0.185); }                // off white
            // swollen, with ridges and its breathing holes
            let g = rock_nd(p / 0.021 + 4.0);
            let g2 = rock_nd(p / 0.0052);
            let hv = rock_n(p / 0.024 + 60.0);
            let hole = rock_ss(0.36, 0.46, hv) * k1;
            sp *= (1.0 + 0.30 * blot + 0.50 * g.w * k1 + 0.25 * g2.w * k2) * (1.0 - 0.85 * hole);
            sp *= mix(0.45, 1.0, rock_ss(0.0, 0.16, m.y));
            let on = m.x * rock_ss(0.0, 0.05, m.y + 0.05 * blot);
            c = mix(c, sp, on * 0.95);
            slope = mix(slope, g.xyz * 0.50 * k1 + g2.xyz * 0.22 * k2, 0.85 * on);
            rough = mix(rough, 0.60, on);
        }
    }

    // Small stony corals spread flat over the rock, brown to green gold, studded with cups.
    let place = a.life * (1.0 - loose) * rock_ss(0.35, 0.65, lit) * rock_ss(0.55, 0.85, a.open);
    if (place > 0.0) {
        let m = reef_patch(p + 11.0, 0.19, 0.09 * place, s.z * 40.0, a.px);
        if (m.x > 0.0) {
            var cc = mix(vec3f(0.110, 0.062, 0.022), vec3f(0.092, 0.086, 0.026), rock_ss(0.3, 0.6, m.z));
            cc = mix(cc, vec3f(0.170, 0.108, 0.036), rock_ss(0.75, 0.9, m.z));
            let kp = rock_keep(0.0050, a.px);
            var v = vec4f(0.2, 0.5, 0.5, 0.5);
            if (kp > 0.0) { v = rock_grains(p / 0.0062); }
            cc *= mix(1.0, 0.62 + 0.75 * rock_ss(0.05, 0.42, v.x), kp);
            cc = mix(cc, vec3f(0.42, 0.36, 0.22), 0.5 * rock_ss(0.05, 0.0, m.y));
            c = mix(c, cc, m.x);
            slope = mix(slope, (v.yzw - 0.5) * 0.25 * kp, m.x);
            rough = mix(rough, 0.80, m.x);
        }
    }

    // Shade in the holes, and sand lying wherever it can.
    c *= mix(vec3f(1.0), vec3f(0.40, 0.42, 0.44), hollow * 0.9);
    let dust = rock_ss(0.62, 0.92, level + 0.22 * hollow + 0.20 * blot + 0.12 * broad) * mix(0.42, 0.40, loose);
    let grit = 1.0 + 0.30 * rock_n(p / 0.0014) * rock_keep(0.0014, a.px);
    c = mix(c, a.sand * grit * 0.85, dust * (0.35 + 0.65 * rock_ss(-0.2, 0.35, rock_n(p * 17.0 + 71.0))));
    slope *= 1.0 - 0.5 * dust;

    let n = normalize(a.n - (slope - a.n * dot(slope, a.n)));
    return ReefSkin(max(c, vec3f(0.003)), n, rough, 1.0);
}

// What lives in the cells of a coral colours it. Three steps from the shade to the light.
fn reef_tone(s: vec3f, which: u32) -> vec3f {
    let brown = vec3f(0.135, 0.078, 0.030);
    let gold = vec3f(0.215, 0.140, 0.040);
    let green = vec3f(0.085, 0.120, 0.045);
    let cream = vec3f(0.270, 0.205, 0.115);
    let mauve = vec3f(0.150, 0.092, 0.135);
    if (which == 10u) { return mix(select(brown, gold, s.x > 0.4), cream, 0.45 * s.y); }
    if (which == 11u) { return mix(select(brown, green, s.x > 0.6), gold, 0.5 * s.y); }
    if (which == 12u) { return mix(brown, select(gold, green, s.x > 0.5), 0.35 + 0.4 * s.y); }
    return mix(mauve, gold, s.y);
}

// Winding valleys of one width. Every cell of space lends the point a ripple with a direction of
// its own along the surface; what counts is only the phase they add up to, so the ridges stay
// even while they turn, end and fork. xyz the way the phase grows, w the phase.
fn reef_ripple(p: vec3f, n: vec3f, wave: f32) -> vec4f {
    let q = p / (wave * 1.55);
    let i = vec3i(floor(q));
    let f = fract(q);
    var sum = vec2f(0.0);
    var dir = vec3f(0.0);
    var all = 1e-5;
    for (var k = 0; k < 27; k++) {
        let c = vec3i(k % 3, (k / 3) % 3, k / 9) - 1;
        let h = rock_h(i + c + 300);
        let r = rock_f3(h);
        let d = f - vec3f(c) - r;
        let w = max(0.0, 1.0 - dot(d, d) * 0.72);
        if (w <= 0.0) { continue; }
        // neighbours nearly agree about the direction, so valleys run on for a while
        let at = (vec3f(i + c) + r) * 0.40;
        var v = vec3f(rock_n(at), rock_n(at + 40.0), rock_n(at + 80.0)) + 0.30 * (rock_f3(h * 0x9e3779b1u) - 0.5);
        v = normalize(v - n * dot(v, n) + vec3f(1e-4, 0.0, 0.0));
        let a = 6.2831853 * (dot(d, v) * 1.55 + rock_f(h * 0x85ebca6bu));
        let ww = w * w * w;
        sum += ww * vec2f(cos(a), sin(a));
        // signs differ between cells: keep the axis
        dir += ww * v;
        all += ww;
    }
    return vec4f(dir / all, atan2(sum.y, sum.x));
}

fn reef_coral_look(a: ReefAt) -> ReefSkin {
    let s = vec3f(rock_f(rock_h(vec3i(i32(a.seed), 21, 7))), rock_f(rock_h(vec3i(i32(a.seed), 22, 7))),
                  rock_f(rock_h(vec3i(i32(a.seed), 23, 7))));
    let p = a.p + s * 13.0;
    let blot = rock_fbm(p * 14.0, 3);
    let live = reef_tone(s, a.kind);
    var c = live * (1.0 + 0.26 * blot);
    var slope = vec3f(0.0);
    var rough = 0.75;
    // old skeleton under turf, where the colony has died from below
    let dead_c = mix(vec3f(0.105, 0.082, 0.050), vec3f(0.120, 0.062, 0.068), rock_ss(0.0, 0.3, rock_n(p * 19.0)))
        * (1.0 + 0.4 * rock_n(p * 120.0) * rock_keep(0.008, a.px));
    var dead = 0.0;

    if (a.kind == 10u || a.kind == 11u) {
        // little cups stand out of the branches; the growing ends are pale and bare of colour
        let size = select(0.0030, 0.0042, a.kind == 10u);
        let k = rock_keep(size, a.px);
        // the mean of them where they are too small to see
        var g = vec4f(0.21, 0.5, 0.5, 0.5);
        if (k > 0.0) { g = rock_grains(p / size); }
        let cup = rock_ss(0.04, 0.38, g.x);
        c *= mix(1.0, 0.52 + 0.80 * cup, k);
        slope += (g.yzw - 0.5) * 0.85 * k;
        let kf = rock_keep(0.0019, a.px);
        if (kf > 0.0) { slope += rock_nd(p / 0.0019).xyz * 0.20 * kf; }
        let tip = rock_ss(0.80, 1.0, a.own + 0.05 * blot);
        let pale = mix(vec3f(0.62, 0.56, 0.46), vec3f(0.34, 0.33, 0.47), rock_ss(0.55, 0.75, s.z));
        let edge = select(rock_ss(0.86, 1.0, a.own), tip, a.kind == 10u);
        c = mix(c, pale * (0.75 + 0.35 * cup), 0.85 * edge);
        dead = rock_ss(0.10, 0.0, a.own + 0.08 * blot) * rock_ss(0.60, 0.25, a.light);
        if (a.kind == 11u) { dead = max(dead, rock_ss(-0.45, -0.8, dot(a.n, a.up)) * 0.6); }
    } else if (a.kind == 12u) {
        // broad ridges with a fine groove along them, and valleys where the mouths are
        let wave = mix(0.013, 0.021, s.z);
        let k = rock_keep(wave * 0.6, a.px);
        var r = vec4f(0.0, 0.0, 0.0, 1.5707963);
        if (k > 0.0) { r = reef_ripple(p, a.n, wave); }
        let h = cos(r.w);
        let ridge = rock_ss(-0.45, 0.35, h);
        let groove = rock_ss(0.955, 0.995, h) * rock_keep(wave * 0.12, a.px);
        let valley = mix(vec3f(0.036, 0.052, 0.020), vec3f(0.062, 0.090, 0.042), s.y);
        let top_c = live * 1.18;
        c = mix(mix(valley, top_c, 0.5), mix(valley, top_c, ridge), k) * (1.0 + 0.18 * blot);
        c *= 1.0 - 0.35 * groove * k;
        c *= mix(1.0, 0.62 + 0.38 * rock_ss(-1.0, -0.1, h), k);
        slope += -r.xyz * sin(r.w) * 1.25 * k * rock_ss(1.0, 0.75, abs(h));
        // fine blades cross the ridges
        let kb = rock_keep(0.0016, a.px);
        if (kb > 0.0) {
            let b = rock_nd(p / 0.0021);
            slope += b.xyz * 0.24 * kb;
            c *= 1.0 + 0.22 * b.w * kb;
        }
        dead = rock_ss(0.55, 0.30, a.own);
    } else if (a.kind >= 14u && a.kind <= 16u) {
        // small polyps set close, and folds that follow them
        let size = select(0.0024, 0.0052, a.kind == 16u);
        let k = rock_keep(size, a.px);
        var g = vec4f(0.185, 0.5, 0.5, 0.5);
        if (k > 0.0) { g = rock_grains(p / size + 0.25 * rock_n(p / (size * 2.3))); }
        let cup = rock_ss(0.03, 0.34, g.x);
        c = mix(vec3f(0.200, 0.145, 0.058), vec3f(0.128, 0.112, 0.052), rock_ss(0.4, 0.6, s.x));
        if (a.kind == 14u) { c = mix(c, vec3f(0.150, 0.098, 0.120), rock_ss(0.72, 0.78, s.x)); }
        if (a.kind == 15u) { c = mix(vec3f(0.160, 0.085, 0.040), vec3f(0.125, 0.130, 0.060), rock_ss(0.45, 0.55, s.x)); }
        c *= (1.0 + 0.24 * blot) * mix(1.0, 0.62 + 0.58 * cup, k);
        slope += (g.yzw - 0.5) * 0.42 * k;
        let kn = rock_keep(0.012, a.px);
        let b = rock_nd(p / 0.016);
        slope += b.xyz * 0.22 * kn;
        c *= 1.0 + 0.22 * b.w * kn;
        if (a.kind == 15u) {
            // the rim is where a plate grows; its underside is bare
            c = mix(c, vec3f(0.42, 0.36, 0.27), 0.80 * rock_ss(0.90, 1.0, a.own + 0.03 * blot));
            let under = rock_ss(-0.10, -0.55, dot(a.n, a.up));
            c = mix(c, c * vec3f(0.85, 0.55, 0.60) + vec3f(0.012, 0.004, 0.006), under);
            dead = rock_ss(0.20, 0.05, a.own);
        } else if (a.kind == 14u) {
            dead = rock_ss(0.55, 0.30, a.own);
        } else {
            // furry with open polyps
            c *= mix(1.0, 0.75 + 0.35 * rock_n(p / 0.0021 + 9.0), rock_keep(0.0021, a.px));
            dead = rock_ss(0.16, 0.04, a.own + 0.05 * blot);
        }
    } else if (a.kind >= 18u) {
        // sponges: a felted skin with pores, dark inside
        if (a.kind == 18u) {
            c = mix(vec3f(0.150, 0.070, 0.175), vec3f(0.420, 0.250, 0.030), rock_ss(0.50, 0.56, s.x));
            c = mix(c, vec3f(0.360, 0.130, 0.060), rock_ss(0.80, 0.86, s.x));
        } else {
            c = mix(vec3f(0.175, 0.078, 0.052), vec3f(0.150, 0.105, 0.070), s.x);
        }
        let g = rock_nd(p / 0.010 + 4.0);
        let g2 = rock_nd(p / 0.0032);
        let ka = rock_keep(0.010, a.px);
        let kb = rock_keep(0.0032, a.px);
        c *= (1.0 + 0.24 * blot) * (1.0 + 0.34 * g.w * ka + 0.26 * g2.w * kb);
        c *= 1.0 - 0.70 * rock_ss(0.38, 0.50, rock_n(p / 0.0058 + 60.0)) * rock_keep(0.0058, a.px);
        c *= mix(0.80, 1.25, rock_ss(0.55, 1.0, a.own));
        slope += g.xyz * 0.34 * ka + g2.xyz * 0.24 * kb;
        rough = 0.92;
    } else {
        // sea fan and plume: a horny skeleton in a thin living bark
        c = mix(vec3f(0.150, 0.040, 0.135), vec3f(0.300, 0.150, 0.030), rock_ss(0.55, 0.65, s.x));
        c = mix(c, vec3f(0.210, 0.040, 0.042), rock_ss(0.82, 0.86, s.x));
        if (a.kind == 17u) { c = mix(vec3f(0.165, 0.130, 0.115), vec3f(0.150, 0.095, 0.150), s.x); }
        c *= (0.60 + 0.60 * a.own) * (1.0 + 0.25 * blot);
        c *= 1.0 + 0.35 * rock_n(p / 0.0016) * rock_keep(0.0016, a.px);
    }
    c = mix(c, dead_c, dead);
    let hollow = rock_ss(0.92, 0.40, a.open);
    c *= mix(vec3f(1.0), vec3f(0.36, 0.38, 0.40), hollow * 0.85);
    // bleached when the reef is not well
    c = mix(c, vec3f(0.62, 0.60, 0.55) * (0.8 + 0.4 * dot(c, vec3f(2.0))), (1.0 - a.life) * (1.0 - dead));
    let n = normalize(a.n - (slope - a.n * dot(slope, a.n)));
    return ReefSkin(max(c, vec3f(0.003)), n, rough, 1.0);
}

// Granite in cold water, kind 2. Bare where sand scours its foot; above, pink crust, brown turf,
// barnacles in the open, and gardens of little anemones on the shaded sides.
fn reef_cold_look(a: ReefAt) -> ReefSkin {
    let s = vec3f(rock_f(rock_h(vec3i(i32(a.seed), 31, 7))), rock_f(rock_h(vec3i(i32(a.seed), 32, 7))),
                  rock_f(rock_h(vec3i(i32(a.seed), 33, 7))));
    let p = a.p + s * 31.0;
    let bare = rock_look(RockAt(a.p, a.n, a.up, max(a.p.y, 0.0) + 1.0, 0.5, 0.0, a.open, 0u, a.seed, a.px, 0.0, 0.0, a.sand));
    let level = dot(a.n, a.up);
    let broad = rock_fbm(p * 1.4, 3);
    let blot = rock_fbm(p * 11.0 + 5.0, 3);
    let k1 = rock_keep(0.008, a.px);
    let k2 = rock_keep(0.0024, a.px);
    let g1 = rock_nd(p / 0.008);
    let g2 = rock_nd(p / 0.0024 + 7.0);
    var c = bare.albedo * 0.80;
    var n = bare.normal;
    var rough = 0.9;
    let grown = a.life * rock_ss(0.10, 0.75, a.own + 0.35 * broad + 0.12 * blot);
    let lit = clamp(a.light + 0.12 * broad, 0.0, 1.0);

    // brown and olive turf, trapped silt between its threads
    let turf = grown * rock_ss(-0.25, 0.30, rock_fbm(p * 3.1 + 17.0, 4) + 0.5 * (lit - 0.45));
    let tc = mix(vec3f(0.062, 0.040, 0.020), vec3f(0.050, 0.054, 0.022), rock_ss(-0.3, 0.4, blot)) * (1.0 + 0.45 * g1.w * k1 + 0.45 * g2.w * k2);
    c = mix(c, tc, 0.88 * turf);
    n = normalize(n - (g1.xyz * 0.26 * k1 + g2.xyz * 0.34 * k2) * turf);

    // pink stony algae: wide plates that meet and grow over each other
    for (var i = 0; i < 2; i++) {
        let size = select(0.045, 0.16, i == 0);
        let m = reef_patch(p, size, 0.72 * grown * rock_ss(-0.45, 0.25, rock_n(p * 1.7 + 50.0) + 0.25 * (0.6 - lit)), s.x * 40.0 + f32(i) * 9.0, a.px);
        if (m.x <= 0.0) { continue; }
        var pink = mix(vec3f(0.235, 0.082, 0.112), vec3f(0.150, 0.050, 0.085), m.z);
        pink *= 1.0 + 0.30 * blot + 0.20 * g2.w * k2;
        pink = mix(pink, vec3f(0.42, 0.30, 0.30), 0.55 * rock_ss(0.05, 0.0, m.y));
        c = mix(c, pink, 0.90 * m.x);
        n = normalize(mix(n, a.n - g1.xyz * 0.16 * k1, 0.7 * m.x));
        rough = mix(rough, 0.72, m.x);
    }

    // strawberry anemones crowd the steep, shaded faces: one colour to a garden
    let steep = rock_ss(0.70, 0.25, level);
    let garden = grown * steep * rock_ss(0.00, 0.22, rock_fbm(p * 1.9 + 70.0, 3) + 0.10);
    if (garden > 0.0) {
        let size = 0.021;
        let ka = rock_keep(size, a.px);
        let v = rock_grains(p / size);
        let hue = rock_n(p * 0.9 + 90.0) + 0.12 * (v.y - 0.5);
        var ac = mix(vec3f(0.340, 0.050, 0.075), vec3f(0.400, 0.120, 0.035), rock_ss(-0.05, 0.05, hue));
        ac = mix(ac, vec3f(0.260, 0.070, 0.190), rock_ss(0.22, 0.30, hue));
        let disc = rock_ss(0.05, 0.20, v.x);
        // pale beads on the arms round each disc
        let bead = rock_ss(0.10, 0.16, v.x) * rock_ss(0.26, 0.18, v.x) * rock_ss(0.0, 0.35, rock_n(p / 0.0026)) * k2;
        ac = ac * mix(0.75, 0.30 + 0.95 * disc, ka) + vec3f(0.30, 0.24, 0.24) * bead;
        let on = rock_ss(0.40, 0.55, garden + 0.35 * (v.z - 0.5));
        c = mix(c, ac, on);
        n = normalize(mix(n, a.n - (v.yzw - 0.5) * 0.55 * ka, on));
        rough = mix(rough, 0.55, on);
    }

    // barnacles, white cones in crowds on the open tops
    let crowd = grown * rock_ss(0.35, 0.7, lit) * rock_ss(0.10, 0.30, rock_n(p * 2.3 + 120.0));
    if (crowd > 0.0) {
        let q = p / 0.013;
        let i = vec3i(floor(q));
        var d = 9.0; var off = vec3f(0.0); var id = 0u;
        for (var k = 0; k < 27; k++) {
            let cc = vec3i(k % 3, (k / 3) % 3, k / 9) - 1;
            let h = rock_h(i + cc + 900);
            let e = vec3f(cc) + 0.2 + 0.6 * rock_f3(h) - fract(q);
            let l = length(e - a.n * dot(e, a.n)) + abs(dot(e, a.n)) * 0.35;
            if (l < d) { d = l; off = e; id = h; }
        }
        let big = 0.26 + 0.20 * rock_f(id * 0x9e3779b1u);
        let on = step(rock_f(id), 0.75 * crowd) * rock_ss(big, big - 0.05, d) * rock_keep(0.010, a.px);
        let mouth = rock_ss(0.10, 0.06, d);
        let rib = 0.85 + 0.25 * rock_n(p / 0.0021);
        c = mix(c, mix(vec3f(0.46, 0.43, 0.38) * rib, vec3f(0.05, 0.045, 0.04), mouth), on);
        n = normalize(mix(n, a.n - off * 1.4 * (1.0 - mouth), on));
        c = mix(c, c * 1.0 + vec3f(0.05), crowd * 0.6 * (1.0 - rock_keep(0.010, a.px)));
    }

    let hollow = rock_ss(0.86, 0.35, a.open);
    c *= mix(1.0, 0.42, hollow * 0.9);
    let dust = rock_ss(0.72, 0.95, level + 0.22 * hollow + 0.20 * blot) * 0.35;
    c = mix(c, a.sand * 0.8, dust * rock_ss(-0.1, 0.35, rock_n(p * 17.0 + 71.0)));
    return ReefSkin(max(c, vec3f(0.003)), n, rough, 1.0);
}

fn reef_look(a: ReefAt) -> ReefSkin {
    if (a.kind == 2u) { return reef_cold_look(a); }
    if (a.kind >= 10u) { return reef_coral_look(a); }
    return reef_rock_look(a);
}
