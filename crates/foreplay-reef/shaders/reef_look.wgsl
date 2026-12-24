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
fn reef_patch(p: vec3f, size: f32, share: f32, seed: f32) -> vec3f {
    if (share <= 0.0) { return vec3f(0.0); }
    let q = p / size + seed;
    let w = q + vec3f(rock_n(q * 1.7), rock_n(q * 1.7 + 40.0), rock_n(q * 1.7 + 80.0)) * 0.42
        + vec3f(rock_n(q * 5.0), rock_n(q * 5.0 + 40.0), rock_n(q * 5.0 + 80.0)) * 0.12;
    let i = vec3i(floor(w));
    let f = fract(w);
    var a = 9.0; var b = 9.0; var id = 0u;
    for (var k = 0; k < 27; k++) {
        let c = vec3i(k % 3, (k / 3) % 3, k / 9) - 1;
        let h = rock_h(i + c + 500);
        let d = length(vec3f(c) + 0.15 + 0.7 * rock_f3(h) - f);
        if (d < a) { b = a; a = d; id = h; } else if (d < b) { b = d; }
    }
    let r = rock_f3(id * 0x9e3779b1u ^ (id >> 13u));
    let e = (b - a) * 0.5;
    let on = select(0.0, 1.0, r.x < share);
    return vec3f(on * rock_ss(0.0, 0.03, e), e, r.y);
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
        let m = reef_patch(p, size, 0.40 * want * (0.35 + 0.9 * rock_ss(-0.3, 0.4, rock_n(p * 2.7 + 50.0))), s.x * 40.0 + f32(i) * 9.0);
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
            let m = reef_patch(p + 5.0, size, select(0.30, 0.42, i == 0) * shade * where_, s.y * 40.0 + f32(i) * 17.0);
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
        let m = reef_patch(p + 11.0, 0.19, 0.09 * place, s.z * 40.0);
        if (m.x > 0.0) {
            var cc = mix(vec3f(0.110, 0.062, 0.022), vec3f(0.092, 0.086, 0.026), rock_ss(0.3, 0.6, m.z));
            cc = mix(cc, vec3f(0.170, 0.108, 0.036), rock_ss(0.75, 0.9, m.z));
            let kp = rock_keep(0.0050, a.px);
            let v = rock_grains(p / 0.0062);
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

fn reef_look(a: ReefAt) -> ReefSkin {
    return reef_rock_look(a);
}
