// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// foreplay-causeway: the road down to its single stones. `road_skin(p, px)` gives height, colour
// and roughness at a place (x across, z along, metres), DRY; `px` is the width of what one
// sample stands for, and stones finer than that fade into their average.
// Comes after foreplay-soil's piece_look.wgsl (hu, vn, fb, ss, keep) and road_stone.wgsl. The caller declares
// `R: Road` and the storage buffers `cells`, `crack_start`, `crack_list`, `cracks`.

struct Road {
    size: vec4<u32>,        // cells across, cells along, crack squares across, along
    dims: vec4<f32>,        // cell (m), reach (m), length (m), crack square (m)
    build: vec4<f32>,       // half width, stone, texture depth, age
    more: vec4<f32>,        // class, seed, -, -
}
struct Cell {
    h: f32, inside: f32, base: f32, load: f32,
    ravel: f32, dust: f32, water: f32, sat: f32,
    stain: f32, green: f32, gravel: f32, print: f32,
}
// a Cell as it is stored: heights in full, shares in a byte each
struct PackedCell { h: f32, inside: f32, base: f32, water: f32, one: u32, two: u32 }
fn cell_at(k: u32) -> Cell {
    let q = cells[k];
    let a = unpack4x8unorm(q.one);
    let b = unpack4x8unorm(q.two);
    return Cell(q.h, q.inside, q.base, a.x, a.y, a.z, q.water, a.w, b.x, b.y, b.z, b.w);
}
struct CrackLine { ab: vec4<f32>, open: vec4<f32> }   // open: at a, at b, sealed, -

struct Skin {
    h: f32,
    c: vec3<f32>,
    rough: f32,
    water: f32,     // height of standing water (absolute)
    sat: f32,
    kind: f32,      // 0 bound stone, 1 bitumen, 2 paint, 3 earth, 4 concrete
}

fn cell_mix(a: Cell, b: Cell, t: f32) -> Cell {
    return Cell(mix(a.h, b.h, t), mix(a.inside, b.inside, t), mix(a.base, b.base, t), mix(a.load, b.load, t),
        mix(a.ravel, b.ravel, t), mix(a.dust, b.dust, t), mix(a.water, b.water, t), mix(a.sat, b.sat, t),
        mix(a.stain, b.stain, t), mix(a.green, b.green, t), mix(a.gravel, b.gravel, t), mix(a.print, b.print, t));
}
fn road_fold(z: f32) -> f32 {
    let l = R.dims.z;
    let m = z - floor(z / (2.0 * l)) * 2.0 * l;
    return select(m, 2.0 * l - m, m > l);
}
fn road_cell(p: vec2<f32>) -> Cell {
    let f = clamp(vec2<f32>(p.x + R.dims.y, road_fold(p.y)) / R.dims.x - 0.5, vec2<f32>(0.0), vec2<f32>(R.size.xy) - 1.001);
    let i = vec2<u32>(f);
    let t = f - vec2<f32>(i);
    let k = i.y * R.size.x + i.x;
    return cell_mix(cell_mix(cell_at(k), cell_at(k + 1u), t.x), cell_mix(cell_at(k + R.size.x), cell_at(k + R.size.x + 1u), t.x), t.y);
}

// far off, grass is only its colour
const PAVED = 2.6;          // width of a street's pavement (m), as in src/pieces.rs
fn meadow(p: vec2<f32>) -> vec3<f32> {
    // green to straw in patches, tufts and their shade: what the real grass averages to
    let straw = clamp(0.42 + 0.9 * fb(vec3<f32>(p * 0.6, 5.0)), 0.0, 1.0);
    let c = mix(vec3<f32>(0.066, 0.080, 0.024), vec3<f32>(0.190, 0.158, 0.066), straw);
    return c * (0.92 + 0.5 * fb(vec3<f32>(p * 1.7, 2.0)) + 0.55 * fb(vec3<f32>(p * 7.0, 3.0)));
}

// Concrete for walking on: broomed across, tooled joints, worn to its sand.
fn concrete(p: vec2<f32>, px: f32) -> Bed {
    let slab = 1.5;
    let u = vec2<f32>(p.x - R.build.x - 0.60, p.y);
    let id = rh(vec2<i32>(floor(u / slab)), 77u);
    let e = min(abs(fract(u.x / slab + 0.5) - 0.5), abs(fract(u.y / slab + 0.5) - 0.5)) * slab;   // to the nearest joint
    let kerb = p.x < R.build.x + 0.60;
    // a slow age: bare sand grains in patches
    let worn = ss(-0.25, 0.35, fb(vec3<f32>(p * 1.9, 31.0)));
    let line = vn(vec3<f32>(p.x * 6.0, p.y * 420.0, 3.0)) * keep(0.0024, px) + 0.5 * vn(vec3<f32>(p.x * 14.0, p.y * 900.0, 8.0)) * keep(0.0012, px);
    let sand = vn(vec3<f32>(p * 1100.0, 5.0)) * keep(0.001, px);
    let grit = vn(vec3<f32>(p * 480.0, 15.0)) * keep(0.002, px);
    var h = 0.00055 * line * (1.0 - 0.7 * worn) * select(1.0, 0.0, kerb) + 0.00013 * sand + 0.00022 * grit * worn;
    var c = vec3<f32>(0.262, 0.245, 0.214) * (0.78 + 0.40 * rf(id, 1u));
    c *= 1.0 + 0.16 * fb(vec3<f32>(p * 2.6, 12.0)) + 0.10 * fb(vec3<f32>(p * 21.0, 13.0)) + 0.07 * sand + 0.05 * line;
    let grains = ss(0.35, 0.7, grit) * worn;
    c = mix(c, stone_colour(rh(vec2<i32>(floor(p * 480.0)), 5u), p, px) * 1.3, 0.55 * grains);
    // air holes
    let t = chips(p, 0.021, 0.30, 90u);
    let hole = ss(0.0060, 0.0085, t.d) * keep(0.003, px);
    h -= 0.0016 * hole;
    c *= 1.0 - 0.45 * hole;
    // chewing gum, trodden flat
    let g = chips(p + 9.0, 0.55, 0.42, 91u);
    let gum = ss(0.0, 0.0025, 0.012 + 0.004 * rf(g.id, 3u) + 0.003 * vn(vec3<f32>(p * 90.0, 2.0)) - length(g.q));
    if (g.d > 0.0 && !kerb) {
        h += 0.0007 * gum;
        c = mix(c, vec3<f32>(0.060, 0.056, 0.052) * (1.0 + rf(g.id, 5u)), gum * 0.85);
    }
    // streaks where water ran and people walk, black crust that grows where it stays damp
    c *= mix(vec3<f32>(1.0), vec3<f32>(0.60, 0.585, 0.55), 0.85 * ss(-0.10, 0.40, fb(vec3<f32>(p * vec2<f32>(1.1, 0.45), 21.0))));
    let crust = ss(-0.12, 0.50, fb(vec3<f32>(p * 3.1, 25.0)) + 0.55 * fb(vec3<f32>(p * 17.0, 26.0)) + 0.25 * vn(vec3<f32>(p * 95.0, 27.0)) + 0.10 * ss(0.12, 0.0, e));
    c = mix(c, c * vec3<f32>(0.50, 0.49, 0.45), 0.40 * crust);
    // lichen in round grey-green spots
    let li = chips(p + 4.0, 0.19, 0.30, 92u);
    let spot = ss(0.0, 0.004, 0.010 + 0.022 * rf(li.id, 3u) + 0.007 * vn(vec3<f32>(p * 75.0, 5.0)) - length(li.q));
    if (li.d > 0.0) { c = mix(c, vec3<f32>(0.290, 0.300, 0.235) * (0.8 + 0.4 * vn(vec3<f32>(p * 260.0, 6.0))), 0.55 * spot); }
    // one slab in four has broken across
    if (!kerb && rf(id, 9u) < 0.28) {
        let s = (fract(u / slab) - 0.5) * slab;
        let dir = normalize(vec2<f32>((rf(id, 10u) - 0.5) * 1.6, 1.0));
        let off = dot(s, dir) - (rf(id, 11u) - 0.5) * 0.5 + 0.030 * fb(vec3<f32>(p * 5.0, 40.0)) + 0.006 * fb(vec3<f32>(p * 60.0, 41.0));
        let gap = ss(0.0016, 0.0004, abs(off) - 0.0006 * vn(vec3<f32>(p * 130.0, 42.0)));
        h -= 0.0035 * gap + 0.0010 * ss(0.006, 0.0, abs(off)) - 0.0016 * step(0.0, off) * rf(id, 12u);
        c = mix(c, vec3<f32>(0.040, 0.034, 0.026), gap * 0.9);
        c *= 1.0 - 0.18 * ss(0.03, 0.0, abs(off));
    }
    if (!kerb) {
        let lip = ss(0.016, 0.004, e);
        h -= 0.0042 * lip * lip;
        let gap = ss(0.0032, 0.0018, e + 0.0009 * vn(vec3<f32>(p * 210.0, 6.0)));
        h -= 0.0085 * gap;
        c = mix(c * (1.0 - 0.28 * lip), vec3<f32>(0.050, 0.041, 0.030), gap);
        h += (vec2<f32>(rf(id, 6u), rf(id, 7u)) - 0.5).x * 0.004 * (fract(u.x / slab) - 0.5);
    }
    return Bed(h, c, 0.80, 4.0);
}

struct Near { d: f32, w: f32, seal: f32 }
fn crack_near(p0: vec2<f32>) -> Near {
    let s = R.dims.w;
    let p = vec2<f32>(p0.x, road_fold(p0.y));
    let g = vec2<i32>(floor(vec2<f32>(p.x + R.dims.y, p.y) / s));
    var o = Near(1.0, 0.0, 1.0);
    if (g.x < 0 || g.y < 0 || g.x >= i32(R.size.z) || g.y >= i32(R.size.w)) { return o; }
    let k = u32(g.y) * R.size.z + u32(g.x);
    for (var q = crack_start[k]; q < crack_start[k + 1u]; q++) {
        let c = cracks[crack_list[q]];
        let e = c.ab.zw - c.ab.xy;
        let t = clamp(dot(p - c.ab.xy, e) / max(dot(e, e), 1e-12), 0.0, 1.0);
        let r = length(p - c.ab.xy - e * t);
        if (c.open.z > 0.5) { o.seal = min(o.seal, r); continue; }
        let w = 0.5 * mix(c.open.x, c.open.y, t);
        if (r - w < o.d) { o.d = r - w; o.w = w; }
    }
    return o;
}

// 1 where paint was laid: edge lines, and dashes along the middle.
fn markings(p: vec2<f32>) -> vec2<f32> {
    let half = R.build.x;
    let wob = 0.004 * vn(vec3<f32>(p.y * 1.3, p.x, 1.0));
    let class_ = R.more.x;
    var d = -1.0;
    if (class_ < 0.5) { d = 0.055 - abs(abs(p.x + wob) - (half - 0.32)); }
    let along = abs(fract(p.y / 7.5) - 0.5) * 7.5;
    let dash = min(0.055 - abs(p.x + wob - 0.0), 1.5 - along);
    return vec2<f32>(d, dash);
}

// How far this is from the middle of the nearer carved wheel rut, outward (m); over 5 where the
// land carved none and the road's own field says where wheels ran.
var<private> ROAD_WHEEL: f32 = 9.0;

fn road_skin(p: vec2<f32>, px: f32) -> Skin {
    var o: Skin;
    let class_ = R.more.x;
    let half = R.build.x;
    let cell = road_cell(p);
    let clay = vec3<f32>(0.200, 0.148, 0.098);
    o.sat = cell.sat * (1.0 - ss(5.0, 7.0, abs(p.x)));
    // beyond the field nothing is known of puddles
    let known = abs(p.x) < R.dims.y - 0.05;
    o.water = select(-9.0, cell.h + cell.water, known);
    // stones turn cracks and edges aside
    let warp = vec2<f32>(vn(vec3<f32>(p * 85.0, 41.0)), vn(vec3<f32>(p * 85.0, 47.0))) * 0.0030
        + vec2<f32>(vn(vec3<f32>(p * 320.0, 43.0)), vn(vec3<f32>(p * 320.0, 49.0))) * 0.0011;
    let near = crack_near(p + warp);

    if (class_ > 1.5) {
        // ---- earth and gravel
        let tint = mix(vec3<f32>(0.205, 0.150, 0.098), vec3<f32>(0.262, 0.214, 0.155), cell.dust);
        let damp = 0.80 + 0.35 * fb(vec3<f32>(p * 1.3, 8.0));
        let packed = clamp(cell.load * 1.1, 0.0, 1.0);
        var b = gravel_bed(p, px, R.build.y, cell.gravel, packed, tint * damp, u32(R.more.y));
        // tyre prints: bars leaning either way from the middle of the tread
        if (ROAD_WHEEL < 5.0) {
            let t = wheel_prints(p, ROAD_WHEEL, px);
            let edge = ss(half, half - 0.35, abs(p.x));
            b.h = b.h * (1.0 - 0.75 * t.y * edge) + t.x * edge;
            b.c = mix(b.c, tint * damp * 0.60, 0.65 * t.y * edge);
        } else if (cell.print > 0.0) {
            let pw = 0.5 + 0.5 * vn(vec3<f32>(p * vec2<f32>(3.0, 0.9), 55.0));
            let u = p.x + 0.10 * vn(vec3<f32>(p.y * 0.35, 0.0, 9.0));
            let across = abs(fract(u / 0.21) - 0.5) * 0.21;
            let bar = abs(fract((p.y + across * 0.65) / 0.034) - 0.5) * 2.0;
            let groove = max(ss(0.36, 0.56, bar) , ss(0.010, 0.006, abs(across - 0.045)));
            let k = cell.print * ss(0.25, 0.75, pw) * ss(0.105, 0.095, across) * keep(0.02, px);
            b.h += 0.0042 * k * (groove - 0.5);
            b.c *= 1.0 + 0.10 * k * (groove - 0.5);
        }
        o.h = cell.h + b.h;
        // dried mud lifts at the edges of its plates
        let curl = ss(0.020, 0.0, near.d);
        o.h += 0.0016 * curl;
        let deep = ss(0.0006, -0.0010, near.d) * ss(0.0, 0.0006, near.w);
        o.h -= 0.012 * deep;
        o.c = mix(b.c, vec3<f32>(0.055, 0.037, 0.022), 0.8 * deep);
        o.c = mix(o.c, vec3<f32>(0.060, 0.043, 0.026) * (1.0 + 0.5 * vn(vec3<f32>(p * 120.0, 2.0))), 0.88 * cell.green);
        o.c = mix(o.c, meadow(p), ss(5.5, 11.0, abs(p.x)));
        o.h += 0.006 * cell.green * fb(vec3<f32>(p * 90.0, 6.0));
        o.rough = b.rough;
        o.kind = 3.0;
        return o;
    }

    // ---- what lies under and beside the asphalt
    let kerb_x = half + 0.30;            // gutter, then the kerb's face
    if (class_ > 0.5 && p.x > half + 0.30 + PAVED) {
        // a lawn behind the pavement
        let soil = vec3<f32>(0.090, 0.066, 0.042) * (1.0 + 0.5 * fb(vec3<f32>(p * 60.0, 4.0)));
        o.h = -0.022 * half + 0.150 + 0.012 * PAVED + 0.012 * fb(vec3<f32>(p * 14.0, 6.0));
        o.c = mix(soil, meadow(p), ss(half + 0.30 + PAVED, half + 3.0 + PAVED, p.x));
        o.rough = 0.9;
        o.kind = 3.0;
        return o;
    }
    if (class_ > 0.5 && p.x > half + 0.02) {
        let b = concrete(p, px);
        let face = ss(-0.012, 0.010, p.x - kerb_x - 0.0030 * vn(vec3<f32>(p * 30.0, 3.0)));
        let nose = ss(0.020, 0.0, p.x - kerb_x - 0.010);
        let gutter = -0.022 * half - 0.030 * ss(half, kerb_x, p.x) * 0.6;
        o.h = mix(gutter, -0.022 * half + 0.150 - 0.006 * nose * nose + 0.012 * (p.x - kerb_x), face) + b.h;
        o.c = b.c;
        // dirt gathers in the gutter and at the foot of the kerb
        let foot = (1.0 - face) * ss(half + 0.02, kerb_x, p.x);
        let muck = clamp(1.25 * ss(0.25, 0.95, foot + 0.55 * fb(vec3<f32>(p * vec2<f32>(9.0, 2.2), 3.0))) + 0.25 * foot, 0.0, 0.96);
        o.c = mix(o.c, vec3<f32>(0.075, 0.060, 0.044) * (1.0 + 0.5 * vn(vec3<f32>(p * 500.0, 1.0)) * keep(0.002, px)), muck);
        o.h += muck * (0.009 * foot + 0.004 * fb(vec3<f32>(p * vec2<f32>(26.0, 11.0), 8.0)) + 0.0015 * vn(vec3<f32>(p * 300.0, 6.0)));
        if (face > 0.02 && face < 0.98) { o.c *= vec3<f32>(0.80, 0.79, 0.76); }
        // between kerb and slabs, and between the 1 m kerb stones
        let seam = min(1.0, select(1.0, abs(fract(p.y / 1.0) - 0.5), p.x > half + 0.02 && p.x < half + 0.60));
        let gap = ss(0.0045, 0.0020, seam);
        o.h -= 0.010 * gap;
        o.c = mix(o.c, vec3<f32>(0.045, 0.038, 0.029), gap);
        let j = abs(p.x - half - 0.02);
        o.h -= 0.008 * ss(0.006, 0.002, j);
        o.rough = 0.82;
        o.kind = 4.0;
        o.water = max(o.water, -0.022 * half - 0.012 + select(-9.0, 0.0, cell.sat > 0.4));
        return o;
    }
    let verge = cell.green;
    var earth = mix(vec3<f32>(0.215, 0.178, 0.132), vec3<f32>(0.062, 0.044, 0.027), verge);
    earth = mix(earth, meadow(p), ss(5.5, 11.0, abs(p.x)));
    let edge = cell.inside + (vn(vec3<f32>(p * 110.0, 61.0)) + 0.6 * vn(vec3<f32>(p * 290.0, 63.0))) * 0.0040;
    var under: Bed;
    if (edge < 0.006) {
        under = gravel_bed(p, px, 0.024, mix(0.85, 0.12, verge), 0.35, earth, u32(R.more.y));
        under.h += cell.base + 0.008 * verge * fb(vec3<f32>(p * 70.0, 6.0));
    }
    if (edge < -0.004) {
        o.h = under.h;
        o.c = under.c;
        o.rough = under.rough;
        o.kind = 3.0;
        return o;
    }
    // ---- asphalt
    var b = asphalt(p, px, cell.load, cell.ravel, Laid(R.build.y, R.build.z, R.build.w, u32(R.more.y)));
    var h = b.h;
    var c = b.c;
    var rough = b.rough;
    o.kind = b.kind;
    // rubber and oil darken, summers bleach unevenly
    c *= 1.0 + 0.20 * fb(vec3<f32>(p * vec2<f32>(1.6, 0.7), 3.0)) + 0.14 * fb(vec3<f32>(p * vec2<f32>(9.0, 5.0), 5.0));
    c = mix(c, c * vec3<f32>(0.42, 0.41, 0.41), 0.75 * cell.stain * (0.75 + 0.5 * fb(vec3<f32>(p * 24.0, 4.0))));
    rough = mix(rough, 0.52, 0.4 * cell.stain);
    let drip = chips(p + 2.0, 0.23, 0.22 * ss(0.35, 0.6, cell.stain), 33u);
    let spot = ss(0.0, 0.010, 0.6 * drip.d - 0.025 + 0.012 * vn(vec3<f32>(p * 60.0, 14.0)));
    c = mix(c, c * 0.42, spot);
    // paint: runs over the stones, wears off their tops
    let mk = markings(p + warp * 0.4);
    let laid = max(mk.x, mk.y);
    if (laid > -0.004) {
        let worn = 0.40 + 0.30 * cell.load + 0.42 * fb(vec3<f32>(p * vec2<f32>(14.0, 5.0), 71.0)) + 0.30 * fb(vec3<f32>(p * 70.0, 73.0)) + 0.8 * cell.ravel;
        let high = clamp(1.0 + h / R.build.z, 0.0, 1.0);
        let left = ss(0.12, -0.10, worn + 0.32 * high - 0.72) * ss(-0.0012, 0.0012, laid);
        let coat = mix(h, -0.35 * R.build.z, 0.55) + 0.0009;
        h = mix(h, max(h, coat), left);
        var pc = vec3<f32>(0.560, 0.545, 0.500) * (0.90 + 0.25 * fb(vec3<f32>(p * 33.0, 5.0)));
        pc *= mix(vec3<f32>(1.0), vec3<f32>(0.62, 0.60, 0.56), ss(-0.1, 0.5, fb(vec3<f32>(p * vec2<f32>(26.0, 7.0), 9.0)) + 0.35 * cell.load));
        c = mix(c, pc, left * 0.96);
        rough = mix(rough, 0.62, left);
        o.kind = select(o.kind, 2.0, left > 0.5);
    }
    // the unseen hollows between stones fill with dust
    let low = ss(0.15, 1.1, -h / R.build.z);
    let dusty = clamp(cell.dust * (0.03 + 0.95 * low) * (0.8 + 0.6 * vn(vec3<f32>(p * 45.0, 77.0))), 0.0, 0.92);
    c = mix(c, DUST * (0.85 + 0.3 * vn(vec3<f32>(p * 1200.0, 2.0)) * keep(0.0008, px)), dusty * 0.80);
    rough = mix(rough, 0.92, dusty);
    // cracks: broken edges, grit at the bottom
    let spall = ss(0.0060, 0.0, near.d) * ss(0.0, 0.0022, near.w);
    h -= 0.0024 * spall * spall * (0.7 + 0.8 * vn(vec3<f32>(p * 190.0, 81.0)));
    if (near.w > 0.00015) {
        let open = ss(0.00035, -0.0004, near.d);
        let deep = min(near.w * 7.0, 0.020) * (0.8 + 0.5 * vn(vec3<f32>(p * 60.0, 83.0)));
        h -= deep * open;
        let grit = mix(vec3<f32>(0.022, 0.019, 0.016), vec3<f32>(0.105, 0.082, 0.056), ss(0.003, 0.006, near.w) * (0.6 + 0.4 * vn(vec3<f32>(p * 700.0, 3.0))));
        c = mix(c, grit, open * 0.95);
        rough = mix(rough, 0.9, open);
    }
    // sealed ones: a black band poured over and squeegeed flat
    if (near.seal < 0.08) {
        let band = 0.027 + 0.008 * vn(vec3<f32>(p * 9.0, 91.0)) + 0.005 * vn(vec3<f32>(p * 41.0, 93.0)) - near.seal;
        let on = ss(-0.0008, 0.0012, band);
        if (on > 0.0) {
            let coat = 0.0017 * sqrt(clamp(band / 0.010, 0.0, 1.0)) + 0.25 * max(h, -0.0012) + 0.00025 * vn(vec3<f32>(p * vec2<f32>(60.0, 60.0), 95.0));
            h = mix(h, max(coat, h * 0.4), on);
            let grey = clamp(0.30 + 0.45 * fb(vec3<f32>(p * 13.0, 97.0)) + 0.35 * cell.load, 0.0, 1.0);
            let tar = mix(vec3<f32>(0.010, 0.0098, 0.0098), vec3<f32>(0.042, 0.039, 0.035), grey);
            c = mix(c, tar * (1.0 + 0.3 * vn(vec3<f32>(p * 900.0, 1.0)) * keep(0.001, px)), on);
            rough = mix(rough, mix(0.34, 0.60, grey), on);
            o.kind = select(o.kind, 1.0, on > 0.5);
        }
    }
    o.h = cell.h + h;
    o.c = c;
    o.rough = rough;
    // the broken edge: a cut face of stones, rounded on top
    let lip = ss(0.022, 0.0, edge);
    o.h -= 0.0075 * lip * lip;
    if (edge < 0.004) {
        let t = ss(-0.004, 0.004, edge);
        o.h = mix(under.h, o.h, t);
        o.c = mix(under.c, mix(o.c, STONE_MEAN * 0.5, 0.5), t);
    }
    return o;
}
