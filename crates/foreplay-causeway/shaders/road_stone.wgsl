// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// foreplay-causeway: what a road is made of, with no bindings and no field, so any renderer with
// a metric road chart can use it. `stone_colour`: one crushed stone, the same for those in the
// road and those that came loose. `asphalt` and `gravel_bed`: a layer of them seen from above,
// dry: height against the rolled level, colour and roughness. Needs piece_look.wgsl's noise
// (vn, fb, ss, keep).

fn rh(i: vec2<i32>, s: u32) -> u32 {
    var h = u32(i.x) * 374761393u + u32(i.y) * 668265263u + s * 2246822519u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = (h ^ (h >> 15u)) * 2654435761u;
    return h ^ (h >> 16u);
}
fn rf(h: u32, k: u32) -> f32 {
    var x = (h + k * 2654435769u) * 747796405u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return f32((x >> 22u) ^ x) / 4294967296.0;
}

fn stone_colour(id: u32, q: vec2<f32>, px: f32) -> vec3<f32> {
    let k = rf(id, 20u);
    var c = vec3<f32>(0.150, 0.144, 0.134);
    if (k < 0.22) { c = vec3<f32>(0.232, 0.218, 0.192); }
    else if (k < 0.42) { c = vec3<f32>(0.088, 0.088, 0.090); }
    else if (k < 0.54) { c = vec3<f32>(0.190, 0.148, 0.112); }
    else if (k < 0.63) { c = vec3<f32>(0.330, 0.300, 0.248); }
    else if (k < 0.70) { c = vec3<f32>(0.150, 0.098, 0.074); }
    c *= 0.78 + 0.44 * rf(id, 21u);
    // crystals and a vein now and then
    let g = vn(vec3<f32>(q * 1500.0, rf(id, 22u) * 60.0)) * keep(0.0007, px);
    let m = vn(vec3<f32>(q * 420.0, rf(id, 23u) * 60.0)) * keep(0.0024, px);
    c *= 1.0 + 0.34 * g + 0.22 * m;
    return c;
}
const STONE_MEAN = vec3<f32>(0.160, 0.146, 0.127);
const DUST = vec3<f32>(0.255, 0.212, 0.158);

// One size of crushed stone, `s` metres apart, `cov` of the places taken.
struct Chip {
    d: f32,         // inside its edge (m), below 0 outside
    h: f32,         // top face against the rolled level (m), its slope included
    id: u32,
    q: vec2<f32>,   // from its middle
}
fn chips(p: vec2<f32>, s: f32, cov: f32, salt: u32) -> Chip {
    let g = floor(p / s);
    var best = Chip(-s, 0.0, 0u, vec2<f32>(0.0));
    var next = -s;
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            let c = vec2<i32>(g) + vec2<i32>(i, j);
            let id = rh(c, salt);
            if (rf(id, 0u) > cov) { continue; }
            let q = p - (vec2<f32>(c) + 0.5 + 0.42 * (vec2<f32>(rf(id, 1u), rf(id, 2u)) * 2.0 - 1.0)) * s;
            let r = s * (0.36 + 0.30 * rf(id, 3u));
            if (dot(q, q) > r * r * 1.7) { continue; }
            // an uneven six-sided outline
            let a = rf(id, 4u) * 6.2831853;
            let cs = cos(a);
            let sn = sin(a);
            let u = vec2<f32>(cs * q.x + sn * q.y, cs * q.y - sn * q.x);
            let v = vec2<f32>(u.x + (rf(id, 5u) - 0.5) * 0.7 * u.y, u.y);
            var d = 1e9;
            d = min(d, r * (0.62 + 0.38 * rf(id, 6u)) - v.x);
            d = min(d, r * (0.62 + 0.38 * rf(id, 7u)) + v.x);
            let e = 0.866 * v.y + 0.5 * v.x;
            d = min(d, r * (0.60 + 0.40 * rf(id, 8u)) - e);
            d = min(d, r * (0.60 + 0.40 * rf(id, 9u)) + e);
            let f = 0.866 * v.y - 0.5 * v.x;
            d = min(d, r * (0.60 + 0.40 * rf(id, 10u)) - f);
            d = min(d, r * (0.60 + 0.40 * rf(id, 11u)) + f);
            if (d > best.d) {
                next = best.d;
                let tilt = (vec2<f32>(rf(id, 12u), rf(id, 13u)) - 0.5);
                best = Chip(d, dot(q, tilt), id, q);
            } else { next = max(next, d); }
        }
    }
    // two that would overlap share a border with a hair of bitumen in it
    best.d = min(best.d, (best.d - next) * 0.6 - s * 0.02);
    return best;
}

// How a road was laid: its largest stone and texture depth (m), its age 0..1.
struct Laid { stone: f32, depth: f32, age: f32, seed: u32 }
struct Bed { h: f32, c: vec3<f32>, rough: f32, kind: f32 }

// Rolled asphalt: big stones lying flat, smaller ones between them, bitumen between those.
fn asphalt(p: vec2<f32>, px: f32, load: f32, ravel: f32, laid: Laid) -> Bed {
    let s0 = laid.stone;
    let depth = laid.depth;
    let age = laid.age;
    let seed = laid.seed * 16u;
    let fine = vn(vec3<f32>(p * 700.0, 1.0)) * keep(0.0014, px);
    let grain = vn(vec3<f32>(p * 1900.0, 7.0)) * keep(0.0006, px);
    var h = -depth * (1.05 + 0.45 * vn(vec3<f32>(p * 160.0, 3.0))) + 0.00018 * fine + 0.00008 * grain;
    let floor_ = h;
    let tar = mix(vec3<f32>(0.0155, 0.0150, 0.0150), vec3<f32>(0.070, 0.065, 0.057), age);
    var c = tar * (1.0 + 0.25 * fine + 0.2 * grain);
    var rough = mix(0.50, 0.80, age);
    var kind = 1.0;
    // what the road averages to when no stone can be told from the next (measured; see the test
    // `a_road_keeps_its_colour_from_near_to_far`)
    let bare_mean = 0.645 * ss(0.23, 1.24, 0.55 * age + 0.50 * load);
    var gap = 1.0;      // no stone here yet
    for (var k = 0u; k < 4u; k++) {
        let s = s0 * array<f32, 4>(1.0, 0.60, 0.35, 0.20)[k];
        let see = keep(s * 0.8, px);
        let cov = array<f32, 4>(0.60, 0.62, 0.70, 0.85)[k];
        // stones too fine to see are only a colour and a height between the larger ones
        let fill = mix(tar, STONE_MEAN, bare_mean * array<f32, 4>(1.0, 0.95, 0.80, 0.60)[k]);
        let fill_h = -depth * (0.62 + 0.13 * load) * array<f32, 4>(1.0, 1.2, 1.35, 1.45)[k];
        let far_c = mix(c, fill, gap);
        let far_h = mix(h, fill_h, gap);
        if (see <= 0.0) { c = far_c; h = far_h; break; }   // the average holds every smaller stone too
        let t = chips(p + f32(k) * 3.7, s, cov, seed + k);
        if (t.d <= -0.15 * s) { c = mix(far_c, c, see); h = mix(far_h, h, see); gap *= see; continue; }
        // how deep the roller left it below the level; polished ones are the proud ones
        let sink = pow(rf(t.id, 14u), 2.2) * depth * 1.7 + f32(k) * depth * 0.16;
        if (rf(t.id, 15u) < ravel * array<f32, 4>(0.9, 1.1, 0.8, 0.6)[k]) {
            // plucked out: its bed is left
            let hole = sqrt(clamp(t.d / (0.35 * s), 0.0, 1.0));
            let low = floor_ - 0.42 * s * hole;
            if (t.d > 0.0) { h = min(h, low); c = mix(c, tar * 0.8, hole); kind = 1.0; }
            c = mix(far_c, c, see);
            h = mix(far_h, h, see);
            gap *= see;
            continue;
        }
        let round_ = s * mix(0.14, 0.26, load);
        let b = 1.0 - clamp(t.d / round_, 0.0, 1.0);
        let edge = round_ * 0.9 * (1.0 - sqrt(max(1.0 - b * b, 0.0)));
        let face = 0.00010 * vn(vec3<f32>(t.q * 900.0, rf(t.id, 16u) * 40.0)) * keep(0.001, px);
        let top = -sink + clamp(t.h, -0.6 * depth, 0.6 * depth) * (1.0 - 0.5 * load) + face * (1.0 - 0.7 * load) - edge;
        let over = top - h;
        let on = ss(-0.00004, 0.00010, over) * ss(-0.02 * s, 0.03 * s, t.d);
        if (on > 0.0) {
            h = mix(h, top, on);
            // bitumen wears off the tops first, and stays in the lee of the edges
            let bare = ss(0.30, 0.62, 0.55 * age + 0.50 * load + 0.30 * ss(0.0, 0.35 * s, t.d) + 0.38 * (rf(t.id, 17u) - 0.5)
                + 0.22 * vn(vec3<f32>(p * 330.0, 11.0)) - 0.20 - 0.9 * sink / (depth * 1.7));
            let cs = mix(tar * (1.05 + 0.3 * fine), stone_colour(t.id, t.q, px), bare);
            c = mix(c, cs, on);
            rough = mix(rough, mix(rough, mix(0.72, 0.42, load), bare), on);
            kind = select(kind, 0.0, on > 0.5);
            gap *= 1.0 - on;
        }
        c = mix(far_c, c, see);
        h = mix(far_h, h, see);
        gap *= see;
    }
    return Bed(h, c, rough, kind);
}

// Broken stone in fines, never bound: shoulders, the bed under asphalt, gravel roads.
// `stony` 0 earth .. 1 all stone, `flat_` how hard it is rolled.
fn gravel_bed(p: vec2<f32>, px: f32, s0: f32, stony: f32, flat_: f32, earth: vec3<f32>, road: u32) -> Bed {
    let seed = road * 16u + 8u;
    let lump = fb(vec3<f32>(p * 46.0, 2.0)) * keep(0.02, px);
    let crumb = fb(vec3<f32>(p * 260.0, 5.0)) * keep(0.003, px);
    let sand = vn(vec3<f32>(p * 1300.0, 9.0)) * keep(0.0008, px);
    var h = (0.0045 * lump + 0.0020 * crumb) * (1.0 - 0.72 * flat_) + 0.00025 * sand;
    var c = earth * (1.0 + 0.34 * crumb + 0.22 * sand + 0.22 * lump);
    c = mix(c, vec3<f32>(0.36, 0.32, 0.26), ss(0.55, 0.8, sand) * 0.35);
    var rough = 0.92;
    for (var k = 0u; k < 4u; k++) {
        let s = s0 * array<f32, 4>(1.0, 0.52, 0.27, 0.14)[k];
        let see = keep(s * 0.8, px);
        let cov = clamp(stony * array<f32, 4>(0.30, 0.55, 0.75, 0.95)[k] + array<f32, 4>(0.02, 0.05, 0.10, 0.16)[k], 0.0, 0.95);
        if (see <= 0.0) { c = mix(c, mix(STONE_MEAN * 1.25, earth * 1.12, 0.55), 0.5 * cov); continue; }
        let t = chips(p + f32(k) * 5.1 + 0.4, s, cov, seed + k);
        if (t.d <= 0.0) { continue; }
        let up = s * (0.16 * (rf(t.id, 14u) - 0.35) + 0.05) * (1.0 - 0.55 * flat_);
        let round_ = s * 0.20;
        let b = 1.0 - clamp(t.d / round_, 0.0, 1.0);
        let top = h * 0.25 + up + 0.7 * t.h * (1.0 - 0.6 * flat_) - round_ * (1.0 - sqrt(max(1.0 - b * b, 0.0)))
            + 0.00018 * vn(vec3<f32>(t.q * 600.0, rf(t.id, 16u) * 40.0)) * keep(0.0016, px);
        let on = ss(-0.0001, 0.0003, top - h);
        // dusty in the corners, cleaner on top
        let film = 0.30 + 0.45 * b + 0.25 * vn(vec3<f32>(p * 210.0, 4.0));
        let cs = mix(stone_colour(t.id, t.q, px) * 1.15, earth * 1.05, clamp(film, 0.0, 0.85));
        h = mix(h, top, on * see);
        c = mix(c, cs, on * see);
        rough = mix(rough, 0.80, on);
    }
    return Bed(h, c, rough, 3.0);
}

// ---- tyre prints, for any road that knows where its wheel ruts are
// One tyre: `w` m from its middle, `s` m along. x: height (m), 0 where nothing pressed; y: how
// clearly it is printed. Ribs run along, lugs lie across them in a chevron.
fn tyre_print(w: f32, s: f32, seed: f32, px: f32) -> vec2<f32> {
    let half = 0.105;
    let a = abs(w);
    if (a > half + 0.04) { return vec2<f32>(0.0); }
    let on = 1.0 - ss(half - 0.006, half + 0.006, a);
    // it bites where the ground was soft
    let bite = ss(0.20, 0.56, 0.5 + 0.375 * vn(vec3<f32>(s * 0.55, seed * 3.1, 7.3)) + 0.125 * vn(vec3<f32>(s * 4.1, w * 9.0, seed)));
    let lug = abs(fract((s - 0.45 * a + 0.024 * sign(w)) / 0.052) - 0.5) * 2.0;
    let lugs = ss(0.34, 0.52, lug) * ss(0.012, 0.020, abs(a - 0.052));
    let rib = 1.0 - ss(0.010, 0.018, a);
    // edges crumble, and here and there a whole lug has fallen in
    let crumble = 0.5 + 0.275 * vn(vec3<f32>(s * 31.0, w * 37.0, seed)) + 0.225 * vn(vec3<f32>(s * 9.0, w * 14.0, seed * 2.0));
    let seen = 1.0 - ss(0.006, 0.020, px);
    let block = mix(0.55, max(lugs, rib * 0.9) * ss(0.16, 0.46, crumble), seen);
    // mud squeezed up along both sides
    let lip = 1.0 - ss(0.0, 0.022, abs(a - half - 0.014));
    return vec2<f32>((-0.015 * on * mix(0.45, 1.0, block) + 0.011 * lip) * bite, bite * on * mix(0.5, 1.0, block));
}
// A car that does not keep to the ruts: how far `x` is from its nearer wheel, for one whose
// middle runs at `mid` and turns by `turn` (m across per m along).
fn off_line(x: f32, mid: f32, turn: f32, track: f32) -> f32 {
    return (abs(x - mid) - track) / sqrt(1.0 + turn * turn);
}
// All that lie at `p` (across, along): the last car in the ruts, one that swerved round the
// holes, and one that pulled over and back. `wheel`: m from the middle of the nearer rut, outward.
fn wheel_prints(p: vec2<f32>, wheel: f32, px: f32) -> vec2<f32> {
    let s = p.y;
    let side = select(-1.0, 1.0, p.x >= 0.0);
    let one = tyre_print(wheel + 0.05 * sin(s * 0.83 + side) + 0.03 * sin(s * 2.1), s, 1.0 + side, px);
    // the amplitudes and beats share no measure, so no two bends are alike
    let a = 0.50 * sin(s * 0.31 + 1.1 * sin(s * 0.13)) + 0.22 * sin(s * 0.71 + 2.0);
    let da = 0.155 * cos(s * 0.31 + 1.1 * sin(s * 0.13)) + 0.156 * cos(s * 0.71 + 2.0);
    let b = 1.05 * sin(s * 0.173 + 1.6 * sin(s * 0.071 + 1.0)) + 0.30 * sin(s * 0.47);
    let db = 0.182 * cos(s * 0.173 + 1.6 * sin(s * 0.071 + 1.0)) + 0.141 * cos(s * 0.47);
    let two = tyre_print(off_line(p.x, a, da, 0.76), s * 1.03, 4.0 + sign(p.x - a), px);
    let three = tyre_print(off_line(p.x, b, db, 0.71), s * 0.98, 8.0 + sign(p.x - b), px);
    // they come and go: gone where the ground was hard or a later rain washed them out
    let k2 = ss(-0.40, 0.05, vn(vec3<f32>(s * 0.21, 4.0, 60.0)));
    let k3 = ss(-0.25, 0.15, vn(vec3<f32>(s * 0.17, 9.0, 61.0)));
    return vec2<f32>(one.x + (0.85 * k2 * two.x + 0.7 * k3 * three.x) * (1.0 - one.y), max(one.y, max(0.85 * k2 * two.y, 0.7 * k3 * three.y)));
}
