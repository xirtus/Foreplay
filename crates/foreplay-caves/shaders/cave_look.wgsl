// SPDX-License-Identifier: MPL-2.0
// The surface of a CaveForge cave. No textures: worked out at the point from the channels the
// cook stored. Paste rock_look.wgsl before this file. Every name starts with `cave_`.

struct CaveAt {
    p: vec3f,        // place, metres
    n: vec3f,        // surface normal
    bed_up: vec3f,   // the beds' upward normal
    bed: f32, fresh: f32, open: f32, calcite: f32, wet: f32, dirt: f32,
    kind: u32,       // CaveKind: karst, lava tube, slot, hewn
    rock: u32,       // Lithology
    growth: u32,     // 1 on dripstone pieces; bed is then how far out of the folds the point is.
                     // 2 on timber, 3 on iron: bed, fresh, calcite and dirt hold the member's frame
    seed: u32,
    px: f32,         // width of a pixel there, metres
};
struct CaveSkin {
    albedo: vec3f,   // linear
    normal: vec3f,
    rough: f32,
    wet: f32,        // clear film of water over it
    through: f32,    // share of light from behind that comes out here, 0..1
};

// Broken rock: chips of every shape, each a flat of its own. xyz slope, w shade -0.5..0.5.
fn cave_chip(p: vec3f) -> vec4f {
    let g = rock_grains(p);
    // edges are rounded a little, or they would sparkle
    return vec4f(g.yzw - 0.5, fract(g.y * 7.0 + g.z) - 0.5) * rock_ss(0.0, 0.09, g.x);
}

fn cave_look(at: CaveAt) -> CaveSkin {
    var a = at;
    // a mined tunnel has no calcite: there the channel says how much of the rock was blasted
    var blast = 0.0;
    if (a.kind == 3u && a.growth == 0u) { blast = clamp(a.calcite, 0.0, 1.0); a.calcite = 0.0; }
    let up = vec3f(0.0, 1.0, 0.0);
    let s = vec3f(f32(a.seed % 97u), f32(a.seed % 89u), f32(a.seed % 83u)) * 0.37;
    let p = a.p + s;
    let base = rock_look(RockAt(a.p, a.n, up, 9.0, a.bed, mix(a.fresh * 0.6, 0.95, blast), max(a.open, 0.55), a.rock, a.seed, a.px,
        0.0, 0.0, vec3f(0.1)));
    var c = base.albedo;
    var rough = base.rough;
    var slope = vec3f(0.0);
    var wet = a.wet;
    var through = 0.0;
    let broad = rock_fbm(p * 0.45, 3);
    let blot = rock_fbm(p * 2.7 + 5.0, 4);
    let fine = rock_fbm(p * 19.0 + 9.0, 3);
    let lay = dot(p, normalize(a.bed_up));
    let k5 = rock_keep(0.05, a.px);
    let k15 = rock_keep(0.015, a.px);
    let k4 = rock_keep(0.004, a.px);

    if (a.kind == 0u && a.rock != 2u) {
        // a cave dissolved or broken out of another rock keeps that rock's colour
        slope += (rock_nd(p * 20.0).xyz * 0.22 + rock_nd(p * 47.0 + 3.0).xyz * 0.20) * k5;
    } else if (a.kind == 0u) {
        // limestone underground keeps its buff colour, with iron along the beds
        let buff = mix(vec3f(0.34, 0.27, 0.185), vec3f(0.25, 0.215, 0.17), rock_ss(-0.5, 0.5, broad));
        let iron = rock_ss(0.05, 0.75, blot + 0.7 * rock_n(vec3f(p.x * 0.7, lay * 5.0, p.z * 0.7)));
        c = mix(c * 1.3, buff * (1.0 + 0.30 * blot + 0.18 * fine), 0.75);
        c = mix(c, vec3f(0.30, 0.150, 0.060), iron * 0.42);
        // black manganese in patches
        c *= mix(vec3f(1.0), vec3f(0.36, 0.33, 0.31), rock_ss(0.35, 0.85, rock_fbm(p * 1.3 + 50.0, 4)) * 0.8);
        slope += (rock_nd(p * 20.0).xyz * 0.22 + rock_nd(p * 47.0 + 3.0).xyz * 0.20) * k5;
        slope += rock_nd(p * 130.0).xyz * 0.16 * k15;
    } else if (a.kind == 1u) {
        // lava lining: charcoal glaze, brick red where air got to it hot, ochre and pale crusts later
        let rust = rock_ss(-0.05, 0.70, broad + 0.7 * blot + 0.3 * rock_n(p * 6.0));
        let small = rock_fbm(p * 60.0 + 17.0, 3);
        c = mix(vec3f(0.058, 0.056, 0.057), vec3f(0.150, 0.066, 0.040), rust * 0.62);
        c = mix(c, vec3f(0.21, 0.145, 0.070), rock_ss(0.40, 0.85, rock_fbm(p * 1.9 + 70.0, 4)) * 0.40);
        c = mix(c, vec3f(0.30, 0.29, 0.27), rock_ss(0.22, 0.85, rock_fbm(p * vec3f(1.6, 0.8, 1.6) + 25.0, 5)) * 0.42);
        c *= 1.0 + 0.35 * fine + 0.35 * small * k15;
        // lines the lava drew as its level fell
        let lines = rock_nd(vec3f(p.x * 0.8, p.y * 9.0 + 0.8 * broad, p.z * 0.8));
        let wall = 1.0 - abs(a.n.y);
        slope += up * lines.y * 0.10 * k15 * wall;
        c *= 1.0 + 0.30 * lines.w * wall;
        // clinker: crumbs and froth down to a few millimetres
        slope += rock_nd(p * 13.0).xyz * 0.24 * k5 + rock_nd(p * 37.0).xyz * 0.34 * k15;
        slope += rock_nd(p * 95.0).xyz * 0.36 * k4 + rock_nd(p * 240.0).xyz * 0.28 * rock_keep(0.003, a.px);
        rough = mix(0.44, 0.92, max(rust, rock_ss(-0.2, 0.3, small)));
        // it shrank as it cooled: cracks a hand apart, and finer ones in between
        let w1 = p + 0.05 * vec3f(rock_n(p * 5.0), rock_n(p * 5.0 + 20.0), rock_n(p * 5.0 + 40.0));
        let net = rock_grains(w1 * 3.3);
        let net2 = rock_grains(w1 * 10.0 + 6.0);
        let crack = rock_ss(0.035, 0.0, net.x) * k15 + 0.55 * rock_ss(0.055, 0.0, net2.x) * step(0.45, net.y) * k4;
        c *= 1.0 - 0.75 * min(crack, 1.0);
        c *= 0.86 + 0.28 * net.z;
        // gas bubbles, open at the surface
        let g = rock_grains(p * 70.0);
        c *= mix(1.0, rock_ss(0.0, 0.30, g.x) * 0.6 + 0.4, k15 * step(0.55, g.y));
    } else if (a.kind == 2u) {
        // dune sandstone: every storm left a layer
        let bend = lay + 0.35 * rock_n(p * 0.35) + 0.05 * rock_n(p * 1.1);
        let l1 = rock_n(vec3f(bend * 7.0, 2.0, 7.0));
        let l2 = rock_n(vec3f(bend * 23.0, 4.0, 1.0)) * rock_keep(0.04, a.px);
        let l3 = rock_n(vec3f(bend * 90.0, 8.0, 3.0)) * rock_keep(0.011, a.px);
        c = mix(vec3f(0.61, 0.300, 0.155), vec3f(0.74, 0.485, 0.290), rock_ss(-0.6, 0.6, l1 + 0.5 * l2));
        c *= 1.0 + 0.16 * l2 + 0.13 * l3 + 0.10 * blot;
        // desert varnish runs down from above
        let run = rock_fbm(vec3f(p.x * 1.7, p.y * 0.16, p.z * 1.7), 3);
        c = mix(c, vec3f(0.27, 0.135, 0.090), rock_ss(0.30, 0.95, run) * 0.55);
        let bu = normalize(a.bed_up);
        slope += bu * (l2 * 0.16 + l3 * 0.13) + rock_nd(p * 300.0).xyz * 0.12 * k4;
        rough = 0.92;
    } else {
        let c0 = c;
        if (blast < 1.0) {
            // fresh broken rock is greyer than a weathered face, with rust where water found a seam
            c = mix(c, vec3f(dot(c, vec3f(0.30, 0.55, 0.15))) * vec3f(0.98, 1.0, 1.03), 0.65);
            c *= 1.0 + 0.3 * blot;
            let seam = rock_fbm(vec3f(p.x * 1.1, p.y * 0.35, p.z * 1.1) + 33.0, 4);
            // crystals: pale feldspar, grey quartz, black mica, down to a few millimetres
            if (a.rock == 0u || a.rock == 5u) {
                let big = rock_grains(p * 150.0);
                let small = rock_grains(p * 330.0 + 4.0);
                let pale = step(0.62, big.y) * rock_keep(0.007, a.px);
                let dark = step(0.80, small.y) * rock_ss(0.0, 0.2, small.x) * k4;
                c *= 1.0 + 0.55 * pale + 0.35 * (small.z - 0.5) * k4;
                c *= 1.0 - 0.72 * dark;
            }
            c = mix(c, c * vec3f(1.25, 0.80, 0.50), rock_ss(0.18, 0.62, seam) * 0.7);
            slope += (rock_nd(p * 21.0).xyz * 0.22 + rock_nd(p * 60.0).xyz * 0.26) * k5;
            slope += rock_nd(p * 170.0).xyz * 0.24 * k15;
            // grooves left by the pick, a finger wide and all one way in each patch
            let f = rock_grains(p * 2.4);
            let w = normalize(vec3f(f.y - 0.5, 0.25 * (f.w - 0.5), f.z - 0.5));
            let run = dot(p, w) * 150.0 + 2.0 * rock_n(p * 6.0);
            let cut = rock_ss(-0.2, 0.5, f.w - 0.4 + 0.5 * rock_n(p * 5.0)) * rock_keep(0.042, a.px);
            slope += w * cos(run) * 0.22 * cut;
            c *= 1.0 + 0.10 * sin(run) * cut;
        }
        if (blast > 0.0) {
            let pick = CaveSkin(c, slope, rough, wet, 0.0);
            c = c0;
            slope = vec3f(0.0);
            wet = a.wet;
            // Blasted rock: every chip is a flat of its own that catches the lamp its own way.
            let g1 = cave_chip(p * vec3f(12.0, 17.0, 12.0) + 0.25 * rock_n(p * 9.0));
            let g2 = cave_chip(p * vec3f(37.0, 45.0, 37.0) + 0.3 * rock_n(p * 23.0));
            let g3 = cave_chip(p * 105.0);
            let some = rock_ss(-0.35, 0.25, rock_n(p * 1.6 + 12.0));
            slope += g1.xyz * 0.60 * k5;
            slope += g2.xyz * 0.55 * mix(0.4, 1.0, some) * k15;
            slope += g3.xyz * 0.45 * mix(0.4, 1.0, some) * k4;
            // the break goes around the crystals and tears some out: the same rough, open grain as
            // under the pick, from a finger's width down
            slope += (rock_nd(p * 21.0).xyz * 0.26 + rock_nd(p * 60.0).xyz * 0.34) * k5;
            slope += rock_nd(p * 170.0).xyz * 0.30 * k15;
            let pit = rock_n(p * 34.0 + 71.0) + 0.7 * rock_n(p * 83.0 + 13.0) * k15 + 0.35 * blot;
            let pore = rock_ss(0.22, 0.75, pit) * k5;
            slope += (rock_nd(p * 34.0 + 71.0).xyz * 0.30 + rock_nd(p * 83.0 + 13.0).xyz * 0.24 * k15) * pore;
            c = mix(c, vec3f(dot(c, vec3f(0.30, 0.55, 0.15))) * vec3f(0.95, 1.0, 1.04), 0.60);
            c *= 0.78 * (1.0 + 0.24 * blot) * (1.0 + 0.12 * g1.w * k5) * (1.0 + 0.16 * g2.w * k15);
            c *= (1.0 + 0.34 * rock_n(p * 60.0) * k5) * mix(1.0, 0.42, pore);
            if (a.rock == 0u || a.rock == 5u) {
                let big = rock_grains(p * 150.0);
                let small = rock_grains(p * 330.0 + 4.0);
                c *= 1.0 + 0.55 * step(0.62, big.y) * rock_keep(0.007, a.px) + 0.35 * (small.z - 0.5) * k4;
                c *= 1.0 - 0.72 * step(0.80, small.y) * rock_ss(0.0, 0.2, small.x) * k4;
            }
            // seams run through the rock in planes; iron bled out of them and ran down the wall
            let w = p + 0.10 * vec3f(rock_n(p * 1.5), rock_n(p * 1.5 + 20.0), rock_n(p * 1.5 + 40.0));
            let s1 = dot(w, normalize(vec3f(0.55, 0.80, 0.25))) * 0.62;
            let s2 = dot(w, normalize(vec3f(-0.70, 0.35, 0.62))) * 0.47 + 0.3;
            let vein = min(abs(fract(s1) - 0.5) / 0.62, abs(fract(s2) - 0.5) / 0.47);
            let where_ = rock_ss(-0.25, 0.35, rock_fbm(p * 0.55 + 33.0, 3));
            let bleed = rock_fbm(vec3f(p.x * 5.5, p.y * 0.7, p.z * 5.5) + 13.0, 4);
            let halo = rock_ss(0.22, 0.0, vein + 0.10 * blot);
            let rust = clamp(halo * where_ * 0.9 + rock_ss(0.10, 0.62, bleed) * where_ * 0.55, 0.0, 1.0);
            c = mix(c, mix(vec3f(0.23, 0.105, 0.040), vec3f(0.33, 0.20, 0.085), rock_ss(-0.4, 0.5, fine + blot)), rust * 0.62);
            let line = rock_ss(0.006, 0.001, vein + 0.004 * fine) * where_ * rock_ss(-0.1, 0.3, rock_n(p * 4.0)) * k4;
            c = mix(c, vec3f(0.035, 0.026, 0.020), line * 0.6);
            // it seeps where the seams are, and leaves a pale crust as it dries
            let seep = rock_ss(0.10, 0.55, rock_fbm(vec3f(p.x * 2.1, p.y * 0.30, p.z * 2.1) + 51.0, 4) + 0.25 * halo);
            wet = max(wet, seep * where_ * 0.85);
            c = mix(c, vec3f(0.44, 0.42, 0.37), rock_ss(0.42, 0.80, bleed + 0.3 * fine) * (1.0 - where_) * 0.45);
            // dust of the drilling and blasting lies on every ledge
            let dust = rock_ss(0.35, 0.85, a.n.y + 0.25 * fine);
            c = mix(c, vec3f(0.20, 0.185, 0.160) * (0.9 + 0.3 * blot), dust * 0.65);
            rough = mix(0.80, 0.95, dust);
            c = mix(pick.albedo, c, blast);
            slope = mix(pick.normal, slope, blast);
            rough = mix(pick.rough, rough, blast);
            wet = mix(pick.wet, wet, blast);
        }
    }

    if (a.growth >= 2u) {
        // Things the miners left. The channels hold the place in the thing itself.
        let across = vec2f(a.bed, a.fresh) - 0.5;
        let along = a.calcite * 16.0;
        var axis = vec3f(0.0, 1.0, 0.0);
        if (a.dirt < 0.95) { let h = a.dirt / 0.9 * 3.14159265; axis = vec3f(cos(h), 0.0, sin(h)); }
        // each member has its own shade
        let own = rock_n(vec3f(floor(p.x * 0.9) * 3.7, floor(p.y * 0.8) * 2.3, floor(p.z * 0.9) * 5.1));
        let q = vec3f(across * 90.0, along * 1.6) + s;
        let end = rock_ss(0.75, 0.95, abs(dot(a.n, axis)));
        if (a.growth == 2u) {
            // old mine timber: grey brown, dark lines of grain, black where it is damp
            let ring = length(across + 0.004 * vec2f(broad, blot)) * 420.0;
            let grain = mix(rock_fbm(q, 4), 0.55 * sin(ring), end);
            let hair = rock_n(vec3f(across * 520.0, along * 7.0)) * k4;
            c = mix(vec3f(0.150, 0.098, 0.058), vec3f(0.285, 0.215, 0.145), rock_ss(-0.55, 0.55, grain + 0.35 * own));
            c = mix(c, vec3f(0.235, 0.215, 0.190), rock_ss(-0.2, 0.6, blot + 0.5 * broad) * 0.55);
            c *= 1.0 + 0.22 * hair + 0.12 * fine;
            c *= mix(1.0, 0.45, rock_ss(-0.30, -0.62, grain));
            // A century of lamp soot, hands and drips: dirt sits in broad stains that follow
            // the grain, thickest at the ends and where the air is still.
            let grime = rock_fbm(vec3f(across * 9.0, along * 0.9) + s + 40.0, 4) + 0.45 * rock_fbm(p * 7.0 + 21.0, 3);
            c = mix(c, vec3f(0.060, 0.045, 0.034), rock_ss(-0.30, 0.55, grime) * 0.80);
            let drip = rock_fbm(vec3f(p.x * 16.0, p.y * 0.8, p.z * 16.0) + 60.0, 4);
            c *= mix(1.0, 0.38, rock_ss(0.12, 0.50, drip));
            // mould in spots, rust from old nails, rock dust and mud on whatever looks up
            let spots = rock_ss(0.10, 0.55, rock_fbm(p * 26.0 + 80.0, 3)) * rock_ss(0.10, 0.50, rock_fbm(p * 2.2 + 90.0, 3));
            c = mix(c, vec3f(0.27, 0.27, 0.23), spots * 0.6);
            c = mix(c, vec3f(0.150, 0.062, 0.024), rock_ss(0.38, 0.75, drip + 0.4 * blot) * 0.6);
            c = mix(c, vec3f(0.150, 0.128, 0.100) * (0.8 + 0.4 * fine), rock_ss(0.30, 0.90, a.n.y + 0.3 * blot) * 0.8);
            let side = normalize(cross(axis, a.n) + vec3f(1e-4, 0.0, 0.0));
            slope = side * (rock_n(q * vec3f(2.0, 2.0, 1.0)) * 0.42 * k5 + hair * 0.40);
            slope += rock_nd(p * 60.0).xyz * 0.10 * k15;
            rough = 0.86;
            wet = max(a.wet, 0.0) * 0.8;
        } else {
            // rail: flaking rust, the head rubbed bright by wheels
            let flake = rock_fbm(p * vec3f(38.0, 38.0, 38.0) + 7.0, 4);
            c = mix(vec3f(0.105, 0.045, 0.022), vec3f(0.250, 0.110, 0.042), rock_ss(-0.45, 0.45, flake + 0.4 * blot));
            c = mix(c, vec3f(0.045, 0.030, 0.026), rock_ss(0.25, 0.6, rock_fbm(p * 14.0 + 30.0, 3)) * 0.6);
            slope = rock_nd(p * 55.0).xyz * 0.26 * k15 + rock_nd(p * 160.0).xyz * 0.24 * k4;
            let worn = rock_ss(0.0655, 0.0700, a.fresh - 0.5) * rock_ss(-0.35, 0.25, flake + 0.7 * broad + 0.35);
            c = mix(c, vec3f(0.34, 0.31, 0.28), worn * 0.7);
            slope *= 1.0 - 0.8 * worn;
            rough = mix(0.82, 0.34, worn);
            wet = 0.25 * a.wet;
        }
        // mud thrown up from the floor
        let mud = rock_ss(0.15, 0.60, a.wet + 0.40 * blot + 0.10 * fine) * 0.62;
        c = mix(c, vec3f(0.115, 0.092, 0.068), mud);
        c *= mix(0.30, 1.0, rock_ss(0.05, 0.75, a.open));
        let film = rock_ss(0.45, 0.9, wet);
        c *= mix(1.0, 0.6, film);
        let n = normalize(a.n - (slope - a.n * dot(slope, a.n)));
        return CaveSkin(max(c, vec3f(0.003)), n, mix(rough, 0.25, film), film * 0.6, 0.0);
    }

    // calcite: cream, honey where iron came with it, white where it still grows
    if (a.calcite > 0.0 || (a.growth == 1u && a.kind != 1u)) {
        let grown = a.growth == 1u;
        // films run down in streaks a finger wide, and each carries its own iron
        let bent = p + 0.02 * vec3f(rock_n(p * 6.0), 0.0, rock_n(p * 6.0 + 40.0));
        let streak = rock_fbm(vec3f(bent.x * 13.0, p.y * 0.7, bent.z * 13.0), 3);
        let thread = rock_n(vec3f(bent.x * 55.0, p.y * 1.6, bent.z * 55.0)) * k15;
        let ring = rock_n(vec3f(p.y * 8.0 + 1.2 * rock_n(p * 5.0), 3.0 + broad * 2.0, 1.0));
        let honey = rock_ss(-0.30, 0.60, broad + 0.75 * streak + 0.30 * ring + 0.18 * thread);
        var k = mix(vec3f(0.62, 0.55, 0.44), vec3f(0.47, 0.265, 0.115), honey * 0.85);
        // rust where the water came through a seam, chalk white where it is pure
        k = mix(k, vec3f(0.30, 0.120, 0.045), rock_ss(0.35, 0.95, streak + 0.5 * blot + 0.3 * thread) * 0.6);
        k = mix(k, vec3f(0.74, 0.71, 0.65), rock_ss(0.25, 0.8, rock_fbm(p * 0.8 + 21.0, 3)) * 0.65);
        k *= 1.0 + 0.16 * streak + 0.16 * fine + 0.10 * thread;
        k *= mix(vec3f(0.60, 0.50, 0.42), vec3f(1.0), rock_ss(0.10, 0.75, a.open));
        if (grown) {
            // clay and soot stay in the folds, ribs are washed clean, tips are new
            let clean = rock_ss(-0.10, 1.0, a.bed + 0.12 * fine);
            k *= mix(vec3f(0.42, 0.30, 0.21), vec3f(1.0), clean);
            let old = (1.0 - rock_ss(0.10, 0.75, a.fresh)) * rock_ss(-0.5, 0.7, broad + 0.5 * streak);
            k = mix(k, k * vec3f(0.56, 0.52, 0.49), old * 0.6);
            k = mix(k, vec3f(0.78, 0.72, 0.62), rock_ss(0.80, 1.0, a.fresh) * 0.6);
        }
        // little rims about a centimetre apart; they wander, split and fade out around the shaft
        let drift = 2.2 * rock_n(p * 9.0) + 1.1 * rock_n(p * 23.0);
        let some = rock_ss(-0.15, 0.45, rock_n(p * vec3f(15.0, 7.0, 15.0) + 60.0));
        let y = (p.y * 105.0 + drift) * 6.2831853;
        let y2 = (p.y * 235.0 + 1.7 * drift) * 6.2831853;
        let stand = 1.0 - abs(a.n.y);
        let crimp = (cos(y) * 0.27 * some * k4 + cos(y2) * 0.20 * (1.0 - some) * rock_keep(0.002, a.px)) * stand;
        k *= 1.0 + (0.10 * sin(y) * some * k4) * stand;
        var ks = up * crimp + rock_nd(p * 42.0).xyz * 0.20 * k15 + rock_nd(p * 115.0).xyz * 0.14 * k4;
        ks += rock_nd(p * 330.0).xyz * 0.10 * rock_keep(0.002, a.px);
        let edge = select(rock_ss(0.18, 0.62, a.calcite + 0.22 * fine + 0.18 * blot), 1.0, grown);
        c = mix(c, k, edge);
        slope = mix(slope, ks, edge);
        rough = mix(rough, mix(0.62, 0.40, rock_ss(-0.2, 0.4, streak)), edge);
        // thin calcite lets light through, most at the tips
        through = edge * select(0.16, mix(0.18, 0.70, a.fresh * a.fresh), grown);
    }

    // the floor
    if (a.dirt > 0.0) {
        var clay = vec3f(0.235, 0.158, 0.096);
        if (a.kind == 1u) { clay = vec3f(0.105, 0.082, 0.066); }
        if (a.kind == 2u) { clay = vec3f(0.66, 0.43, 0.26); }
        if (a.kind == 3u) { clay = mix(vec3f(0.120, 0.105, 0.088), vec3f(0.150, 0.130, 0.105), blast); }
        let g = rock_grains(p * select(34.0, 24.0, blast > 0.5));
        let g2 = rock_grains(p * 95.0 + 7.0);
        // dark and damp in the dips, pale where it dried
        var d = clay * (0.9 + 0.35 * blot + 0.25 * fine) * mix(0.62, 1.30, rock_ss(-0.45, 0.45, rock_fbm(p * 0.9 + 61.0, 3)));
        // grit and chips of the wall in it
        let chip = step(select(0.72, 0.42, blast > 0.5), g.y) * rock_ss(0.10, 0.22, g.x) * k15;
        d = mix(d, base.albedo * (0.6 + 0.9 * g.z), chip * select(0.8, 0.45, blast > 0.5));
        d *= 1.0 + 0.45 * (g2.y - 0.5) * k15;
        var ds = rock_nd(p * 9.0).xyz * 0.22 * k5 + rock_nd(p * 24.0).xyz * 0.30 * k5 + rock_nd(p * 75.0).xyz * 0.30 * k15 + rock_nd(p * 260.0).xyz * 0.22 * k4;
        // sharp splinters from the blasting
        if (blast > 0.5) { ds = ds * 0.7 + (g.yzw - 0.5) * 1.1 * chip; }
        let e = rock_ss(0.25, 0.60, a.dirt + 0.20 * fine + 0.15 * blot);
        c = mix(c, d, e);
        slope = mix(slope, ds, e);
        rough = mix(rough, 0.95, e);
        wet *= mix(1.0, 0.55, e);
        through *= 1.0 - e;
    }

    // dust and shade gather in the hollows
    c *= mix(0.45, 1.0, rock_ss(0.05, 0.75, a.open));
    let film = rock_ss(0.30, 0.75, wet + 0.25 * blot);
    c = mix(c, c * mix(vec3f(0.62), vec3f(0.80), rock_ss(0.2, 0.6, c.g)), film);
    slope *= mix(1.0, 0.62, film);
    let b = base.normal - a.n;
    let turn = select(0.6, 0.0, a.growth == 1u || a.calcite > 0.5);
    let n = normalize(a.n + b * turn - (slope - a.n * dot(slope, a.n)));
    return CaveSkin(max(c, vec3f(0.003)), n, mix(rough, 0.16, film), film, through);
}
