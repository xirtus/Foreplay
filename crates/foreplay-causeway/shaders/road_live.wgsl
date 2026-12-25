// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// foreplay-causeway: a finished old asphalt road for live renderers, with no bindings and no
// field: `live_road` at a place on the road's metre chart (across, along), dry. Stones, plucked
// ones, cracks open and sealed, repairs, worn paint, dust, a bitten edge and its gravel shoulder.
// The mesh and its chart come from src/ribbon.rs. Needs piece_look.wgsl's noise and road_stone.wgsl.

struct LiveRoad {
    half: f32,      // half the asphalt's width (m)
    middle: f32,    // paint down the middle, along the edges: 0..1
    edges: f32,
    tired: f32,     // 0 new .. 1 patched, cracked and rutted
    seed: u32,
}
const LIVE_TRACK = 0.78;    // TRACK in src/ribbon.rs
const LIVE_EARTH = vec3<f32>(0.150, 0.124, 0.092);

// Fine patterns need small numbers: the road is mirrored every so many metres.
fn live_fold(s: f32) -> f32 {
    let m = s - floor(s / 96.0) * 96.0;
    return select(m, 96.0 - m, m > 48.0);
}
// A crack `w` wide whose middle is `d` away. x: how open it is seen, y: the crumbled rim.
fn live_gap(d: f32, w: f32, px: f32) -> vec2<f32> {
    let e = max(0.0006, 0.7 * px);
    let open = (1.0 - ss(-e, e, abs(d) - 0.5 * w)) * min(1.0, w / px + 0.15);
    return vec2<f32>(open, 1.0 - ss(0.0, 0.012 + 1.5 * w, abs(d)));
}

fn live_road(p: vec2<f32>, px: f32, r: LiveRoad) -> Bed {
    let a = abs(p.x);
    let q = vec2<f32>(p.x, live_fold(p.y));
    let side = select(0, 1, p.x > 0.0);
    // the edge breaks off in bites
    let edge = r.half - 0.03 + 0.030 * vn(vec3<f32>(p * vec2<f32>(5.0, 3.1), 11.0)) + 0.014 * vn(vec3<f32>(q * 17.0, 12.0)) * keep(0.06, px)
        - 0.30 * r.tired * ss(0.30, 0.85, vn(vec3<f32>(p * vec2<f32>(0.5, 0.75), 13.0)));
    let in_ = edge - a;
    if (in_ < -0.05) {
        // broken stone, thinning into earth
        let out = -in_;
        var g = gravel_bed(q, px, 0.024, 0.66 - 0.35 * ss(0.3, 1.1, out), 0.30, LIVE_EARTH * (1.0 + 0.3 * vn(vec3<f32>(p * 1.9, 14.0))), r.seed + 1u);
        g.h -= 0.030;
        // grass has come up between the stones, furthest out first
        let green = ss(0.35, 0.95, out + 0.45 * vn(vec3<f32>(p * vec2<f32>(3.3, 2.3), 15.0)));
        g.c = mix(g.c, vec3<f32>(0.088, 0.094, 0.040) * (1.0 + 0.6 * vn(vec3<f32>(q * 38.0, 16.0)) * keep(0.03, px)), 0.75 * green);
        return g;
    }

    let lane = 0.5 * r.half;
    let track = min(LIVE_TRACK, lane - 0.35);
    let wheel = (abs(a - lane) - track) / 0.23;
    let worn_track = ss(-0.5, 0.3, vn(vec3<f32>(p.x * 0.7, p.y * 0.11, 21.0)));
    let load = exp(-wheel * wheel) * (0.65 + 0.35 * worn_track);

    // ---- repairs: a bay per lane every so far, and where it was cut out
    let bay_ = floor(p.y / 14.0);
    let bid = rh(vec2<i32>(i32(bay_), side), r.seed + 61u);
    var fix = -1.0;                                 // how far inside a repair (m)
    if (rf(bid, 0u) < 0.55 * r.tired) {
        let size = vec2<f32>(0.40 + 0.75 * rf(bid, 1u), 0.7 + 2.6 * rf(bid, 2u) * rf(bid, 2u));
        let mid = vec2<f32>(lane + (rf(bid, 3u) - 0.5) * 1.3, (bay_ + 0.5 + 0.45 * (rf(bid, 4u) - 0.5)) * 14.0);
        let o = vec2<f32>(a, p.y) - mid;
        let turn = (rf(bid, 5u) - 0.5) * 0.12;
        let u = abs(vec2<f32>(o.x + turn * o.y, o.y - turn * o.x)) - size;
        fix = -(length(max(u, vec2<f32>(0.0))) + min(max(u.x, u.y), 0.0)) + 0.012 * vn(vec3<f32>(q * 9.0, 22.0));
    }
    let mended = fix > 0.0;
    // near the edge and in tired spots stones have come out
    let sore = ss(0.10, 0.55, vn(vec3<f32>(p * vec2<f32>(0.45, 0.17), 23.0))) * r.tired;
    var ravel = 0.03 + 0.34 * sore * (0.4 + 0.6 * load) + 0.45 * (1.0 - ss(0.0, 0.16, in_));
    var laid = Laid(0.0125, 0.0014, 0.62 + 0.34 * r.tired, r.seed + 5u);
    if (mended) {
        laid = Laid(0.0085, 0.0010, 0.22 + 0.5 * rf(bid, 6u), r.seed + 9u);
        ravel = 0.02;
    }
    var b = asphalt(q, px, load, ravel, laid);
    // slow changes of tone: each truck load of asphalt, rain streaks, oil down the middle of a lane
    let tone = 0.13 * vn(vec3<f32>(p * vec2<f32>(0.35, 0.09), 24.0)) + 0.10 * vn(vec3<f32>(p * vec2<f32>(2.3, 0.6), 25.0));
    let oil = exp(-pow((a - lane) / 0.30, 2.0)) * (0.55 + 0.45 * vn(vec3<f32>(p.x * 2.0, p.y * 0.4, 26.0)));
    b.c *= 1.22 * (1.0 + tone) * (1.0 - 0.20 * oil);
    if (mended) { b.h += 0.004 * ss(0.0, 0.05, fix); }

    // ---- cracks: across, along the joint between the lanes, and a net where wheels broke it up
    var open = vec2<f32>(0.0);
    var seal = 0.0;
    if (px < 0.035 && !mended) {
        let wig = 0.035 * vn(vec3<f32>(q * 5.0, 31.0)) + 0.010 * vn(vec3<f32>(q * 27.0, 32.0)) + 0.003 * vn(vec3<f32>(q * 110.0, 33.0)) * keep(0.01, px);
        let k = floor(p.y / 8.5);
        for (var j = -1; j <= 1; j++) {
            let id = rh(vec2<i32>(i32(k) + j, 7), r.seed + 71u);
            if (rf(id, 0u) > 0.25 + 0.55 * r.tired) { continue; }
            // some stop in the middle of the road
            if (rf(id, 1u) < 0.4 && (p.x > 0.0) == (rf(id, 2u) < 0.5) && a > 0.4 + 0.3 * wig) { continue; }
            let line = (k + f32(j) + rf(id, 3u)) * 8.5 + 0.30 * vn(vec3<f32>(p.x * 0.7, f32(id & 255u), 34.0));
            let d = p.y - line + wig;
            if (rf(id, 4u) < 0.5) {
                seal = max(seal, 1.0 - ss(-0.003, 0.003 + px, abs(d) - 0.030 - 0.010 * vn(vec3<f32>(q * 13.0, 35.0))));
            } else {
                open = max(open, live_gap(d, 0.003 + 0.006 * rf(id, 5u), px));
            }
        }
        let joint = ss(-0.25, 0.10, vn(vec3<f32>(p.y * 0.07, 3.0, f32(r.seed))));
        let dj = p.x + 0.09 + 0.6 * wig;
        if (vn(vec3<f32>(p.y * 0.031, 9.0, f32(r.seed))) > 0.1) {
            seal = max(seal, joint * (1.0 - ss(-0.003, 0.003 + px, abs(dj) - 0.026)));
        } else {
            open = max(open, joint * live_gap(dj, 0.005, px));
        }
        // the net: borders between scattered points
        let net = ss(0.30, 0.62, vn(vec3<f32>(p * vec2<f32>(0.33, 0.21), 36.0)) + 0.55 * load - 0.25) * ss(0.45, 0.8, r.tired);
        if (net > 0.0 && px < 0.012) {
            let c = (q + vec2<f32>(wig, 0.6 * wig)) / 0.17;
            let g = floor(c);
            var d1 = 9.0;
            var d2 = 9.0;
            for (var y = -1; y <= 1; y++) {
                for (var x = -1; x <= 1; x++) {
                    let cell = vec2<i32>(g) + vec2<i32>(x, y);
                    let h = rh(cell, 81u);
                    let v = c - vec2<f32>(cell) - 0.15 - 0.7 * vec2<f32>(rf(h, 0u), rf(h, 1u));
                    let d = length(v);
                    if (d < d1) { d2 = d1; d1 = d; } else { d2 = min(d2, d); }
                }
            }
            open = max(open, net * live_gap((d2 - d1) * 0.085, 0.0035 * net, px));
        }
    }
    if (r.tired > 0.0 && fix > -0.05) {
        // hot bitumen was run round the repair
        seal = max(seal, 1.0 - ss(-0.003, 0.003 + px, abs(fix) - 0.020 - 0.008 * vn(vec3<f32>(q * 11.0, 37.0))));
    }
    b.h -= 0.007 * open.x + 0.0008 * open.y;
    b.c = mix(b.c * (1.0 - 0.16 * open.y), vec3<f32>(0.020, 0.018, 0.015), 0.92 * open.x);

    // ---- paint lies on the stones and wears off their tops first
    let line_w = max(0.0015, 0.8 * px);
    let sway = 0.006 * vn(vec3<f32>(p.y * 0.9, 2.0, 41.0));
    let rim = (1.0 - ss(-line_w, line_w, abs(a + sway - (r.half - 0.36)) - 0.05)) * r.edges;
    let beat = abs(fract(p.y / 9.0) - 0.5) * 9.0;
    let dash = (1.0 - ss(-line_w, line_w, abs(p.x + sway) - 0.055)) * (1.0 - ss(-line_w, line_w, beat - 1.6)) * r.middle;
    let wear = 0.5 + 0.34 * vn(vec3<f32>(p * vec2<f32>(3.1, 1.3), 42.0)) + 0.24 * vn(vec3<f32>(q * vec2<f32>(23.0, 17.0), 43.0)) * keep(0.05, px);
    let proud = clamp(1.0 + b.h / 0.0014, 0.0, 1.0) * keep(0.010, px);
    let paint = max(rim, dash) * (1.0 - ss(0.52, 0.80, wear + 0.18 * proud - 0.10 + 0.12 * r.tired)) * (1.0 - open.x) * select(1.0, 0.25, mended);
    b.c = mix(b.c, vec3<f32>(0.46, 0.45, 0.41) * (0.72 + 0.35 * (1.0 - wear)), 0.93 * paint);
    b.h += 0.0004 * paint;

    // ---- sealing bitumen flows into the stones and shines a little
    b.c = mix(b.c, vec3<f32>(0.022, 0.021, 0.021) * (1.0 + 0.5 * vn(vec3<f32>(q * 60.0, 44.0)) * keep(0.02, px)), 0.90 * seal);
    b.h = mix(b.h, 0.0010, 0.75 * seal);
    b.rough = mix(b.rough, 0.42, 0.8 * seal);

    // ---- dust where no wheel runs, and off the shoulder
    let dust = ((0.03 + 0.20 * ss(-0.1, 0.6, vn(vec3<f32>(p * vec2<f32>(1.1, 0.31), 45.0)))) * (1.0 - 0.8 * load) + 0.38 * (1.0 - ss(0.0, 0.42, in_ + 0.12 * vn(vec3<f32>(q * 4.0, 46.0)))))
        * (1.0 - 0.6 * seal);
    b.c = mix(b.c, DUST * 0.80, clamp(dust, 0.0, 0.7));
    b.h += 0.0006 * dust;
    // the broken edge itself
    let rim_h = ss(-0.05, 0.004, in_);
    if (in_ < 0.004) {
        b.h -= 0.030 * (1.0 - rim_h);
        b.c = mix(LIVE_EARTH * 0.8, b.c, rim_h);
    }
    return b;
}

// A dirt road or trail, from Dirt in src/ribbon.rs: `sway` is how far its wheels have wandered from
// the middle, `track` from there to a rut, 0 for a trail with one worn line.
fn live_dirt(p: vec2<f32>, px: f32, half: f32, sway: f32, track: f32, seed: u32) -> Bed {
    let q = vec2<f32>(p.x, live_fold(p.y));
    let x = p.x - sway;
    let two = track > 0.1;
    let wheel = abs(x) - track;                     // outward from the nearer rut
    let rut = exp(-pow(wheel / select(0.26, 0.17, two), 2.0));
    let rim = ss(half - 0.75, half + 0.1, abs(p.x) + 0.35 * vn(vec3<f32>(p * vec2<f32>(1.7, 1.3), 51.0)));
    let lay = 0.5 + 0.5 * vn(vec3<f32>(p * vec2<f32>(2.1, 0.8), 52.0));
    let fine = 0.5 + 0.5 * vn(vec3<f32>(q * vec2<f32>(8.0, 5.0), 53.0));
    // wheels press the stones in and throw loose ones aside
    let stony = clamp((1.0 - rut) * (0.12 + 0.55 * lay * fine) + 0.18 * rim, 0.03, 0.85);
    let earth = mix(vec3<f32>(0.200, 0.126, 0.072), vec3<f32>(0.305, 0.212, 0.132), 0.65 * lay + 0.35 * fine) * (1.0 - 0.20 * rut);
    var b = gravel_bed(q, px, select(0.020, 0.034, two), stony, 0.75 * rut, earth, seed + 3u);
    if (two) {
        let t = wheel_prints(vec2<f32>(x, p.y), wheel, px);
        let on = 1.0 - rim;
        b.h = b.h * (1.0 - 0.75 * t.y * on) + t.x * on;
        b.c = mix(b.c, earth * 0.62, 0.70 * t.y * on);
    } else {
        // bicycle tyres: narrow, winding about the worn line
        for (var k = 0; k < 2; k++) {
            let f = f32(k);
            let d = abs(x - 0.13 * sin(p.y * (0.9 + 0.23 * f) + f * 2.0) - 0.06 * sin(p.y * 2.3 + f));
            let on = (1.0 - ss(0.018, 0.026, d)) * ss(0.35, 0.6, 0.5 + 0.5 * vn(vec3<f32>(p.y * 0.4, f, 54.0))) * keep(0.03, px);
            let lug = ss(0.3, 0.6, abs(fract((p.y + 0.5 * d) / 0.024) - 0.5) * 2.0);
            b.h -= 0.006 * on * (0.5 + 0.5 * lug);
            b.c *= 1.0 - 0.22 * on;
        }
    }
    // the middle and the sides keep some low grass, dry leaves and twigs
    let tuft = ss(0.30, 0.62, vn(vec3<f32>(p * vec2<f32>(2.7, 1.9), 55.0)) + 0.35 * vn(vec3<f32>(q * 14.0, 56.0)) + 0.45 * rim - 0.75 * rut);
    let blade = 0.75 + 0.5 * vn(vec3<f32>(q * 70.0, 57.0)) * keep(0.015, px);
    b.c = mix(b.c, mix(vec3<f32>(0.150, 0.130, 0.058), vec3<f32>(0.070, 0.082, 0.030), lay) * blade, 0.62 * tuft);
    b.h += 0.008 * tuft * vn(vec3<f32>(q * 60.0, 58.0)) * keep(0.02, px);
    return b;
}
