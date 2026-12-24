// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// foreplay-causeway: a road on real land (src/land.rs). `land_skin(p, px)` gives the height of
// the land at a place in the world and what lies on it: the road in its own bent frame, and
// beside it grass, bare earth, loose stones or the beds of rock that a cut laid open.
// Goes with road_light.wgsl, whose `V` holds the grid: V.lie = low corner x, z, cell (m), -;
// V.right.w = points a side, 0 where there is no land.

struct Plot { h: f32, u: f32, s: f32, water: f32, share: u32, bare: u32, path: u32, worn: u32 }  // share: hard, tone, green, loose; path: across, along; worn: half width, wear, pressed, who; bare: bare rock, and how far from the middle of a wheel rut, in 2 m; between them which 64 m of the tape of rides, from 1
@group(0) @binding(7) var<storage, read> plots: array<Plot>;
// The last four riders, a place every 0.25 m: both tyres across in 2 m; press in 4, brakes, skid.
@group(0) @binding(8) var<storage, read> tape: array<vec2<u32>>;

struct Wheels { front: f32, rear: f32, press: f32, brake: f32, skid: f32 }
fn wheels_at(ride: f32, rider: u32) -> Wheels {
    let last = arrayLength(&tape) / 4u - 1u;
    let i = min(u32(ride), last);
    let a = tape[i * 4u + rider];
    let b = tape[min(i + 1u, last) * 4u + rider];
    let t = fract(ride);
    let x = mix(unpack2x16snorm(a.x), unpack2x16snorm(b.x), t) * 2.0;
    let y = mix(unpack4x8unorm(a.y), unpack4x8unorm(b.y), t);
    return Wheels(x.x, x.y, y.x * 4.0, y.y, y.z);
}

// One knobbly tyre `v` m beside its middle, `s` m along: x how deep the ground is pressed, 0..1
// with the knobs at 1, y how much of the width it covers. `kind`: which pattern it has.
fn bike_tyre(v: f32, s: f32, kind: u32, px: f32) -> vec2<f32> {
    let pitch = select(0.0135, 0.0118, kind % 2u == 1u);
    let row = floor(abs(v) / pitch + 0.5);
    // rows set off by half, or arrows that point ahead
    let shift = select(0.5 * (row % 2.0), abs(v) * 17.0, kind % 2u == 1u);
    let along = fract(s / (0.029 + 0.003 * f32(kind)) + shift) - 0.5;
    let near = keep(0.010, px);
    let knob = ss(0.34, 0.20, abs(along)) * ss(0.43, 0.27, abs(abs(v) / pitch - row));
    let wide = ss(0.031, 0.025, abs(v));
    return vec2<f32>(wide * mix(0.55, 0.22 + 0.78 * knob, near), wide);
}

// A small path at `q` (across, along): what bikes, animals and climbers leave in the earth.
// `worn`: half width, wear, pressed, who.
fn trail_skin(p: vec2<f32>, q: vec2<f32>, worn: vec4<f32>, px: f32, earth: vec3<f32>, ride: f32) -> Skin {
    let bike = worn.w > 0.5 && worn.w < 1.5;
    let animal = worn.w > 1.5 && worn.w < 2.5;
    let edge = abs(q.x) / max(worn.x, 0.1);
    let press = clamp(max(worn.y, worn.z), 0.0, 1.0);
    let patchy = fb(vec3<f32>(p * 1.7, 71.0));
    // stones that lie bedded in it come up in stretches
    let stony = clamp(select(0.22, 0.07, bike) + 0.35 * ss(0.05, 0.45, patchy) + select(0.0, 0.40 * ss(0.55, 1.0, edge), bike), 0.0, 0.8);
    let dust = 0.5 + 0.5 * fb(vec3<f32>(p * vec2<f32>(2.3, 2.3), 72.0));
    // packed earth dries paler than the soil beside it, and darker where it stays damp
    var c = earth * mix(1.0, 1.42, press * dust);
    c *= 1.0 - 0.28 * ss(0.10, 0.45, fb(vec3<f32>(p * 0.7, 73.0)));
    var b = gravel_bed(p, px, select(0.030, 0.042, bike), stony, 0.35 + 0.5 * press, c, 9u);
    var h = 0.016 * fb(vec3<f32>(p * 3.1, 74.0)) + 0.006 * fb(vec3<f32>(p * 13.0, 75.0)) * keep(0.05, px);
    if (bike && ride >= 0.0) {
        let s = ride * 0.25;
        // where nobody rolled for a while the wind has been: the older the ride, the more is gone
        var press4 = 0.0;
        var brakes = 0.0;
        var groove = 0.0;
        var landed = 0.0;
        for (var k = 0u; k < 4u; k++) {
            let w = wheels_at(ride, k);
            let down = min(w.press, 1.0);
            press4 += 0.25 * down;
            brakes += 0.25 * w.brake * down;
            let u = (q.x - w.rear) / 0.055;
            groove += 0.25 * down * exp(-u * u);
            landed += 0.25 * max(w.press - 1.0, 0.0) * exp(-0.3 * u * u);
        }
        // the rut that all of them share, polished at its bottom, with a soft rim
        h -= press * (0.052 * groove + 0.030 * landed) - 0.006 * press * ss(0.05, 0.25, groove) * ss(0.6, 0.3, groove);
        b.h *= 1.0 - 0.75 * press * clamp(groove * 1.6 + landed, 0.0, 1.0);
        b.c = mix(b.c, c * (1.0 + 0.12 * dust), 0.7 * press * clamp(groove * 1.5 + landed, 0.0, 1.0));
        // washboard where they brake, short waves with sharp crests
        let wave = sin(s * 12.5 + 1.6 * vn(vec3<f32>(p * 1.3, 4.0)));
        h += 0.026 * brakes * press * (wave + 0.25 * wave * wave) * ss(1.1, 0.5, edge);
        for (var k = 3; k >= 0; k--) {
            let w = wheels_at(ride, u32(k));
            let f = f32(k);
            let old = f / 4.0;
            let left = ss(-0.45 + 0.60 * old, -0.10 + 0.75 * old, vn(vec3<f32>(s * 0.55, f * 7.0, 78.0)) + 0.35 * vn(vec3<f32>(p * 5.0, 79.0 + f)));
            let there = left * ss(0.0, 0.4, w.press) * mix(1.0, 0.55, old) * (0.35 + 0.65 * press);
            let deep = 0.0050 + 0.0045 * min(w.press, 2.5);
            // small wobbles of the bars
            let v1 = q.x - w.front - 0.012 * vn(vec3<f32>(s * 1.9, f * 5.0, 80.0));
            let v2 = q.x - w.rear - 0.007 * vn(vec3<f32>(s * 1.9, f * 5.0, 80.0));
            // earth crumbles: no knob leaves the same mark twice
            let rough = vec2<f32>(vn(vec3<f32>(p * 95.0, 83.0 + f)), vn(vec3<f32>(p * 95.0, 93.0 + f))) * 0.0026;
            let held = clamp(0.72 + 0.75 * vn(vec3<f32>(p * 34.0, 84.0 + f)) + 0.4 * vn(vec3<f32>(p * 7.0, 85.0)), 0.12, 1.1);
            // a sliding wheel digs a wide smooth trough and throws the dirt to both sides
            let wide = 1.0 + 0.9 * w.skid;
            let rear = bike_tyre(v2 / wide + rough.x, s + rough.y, u32(k), px);
            let front = bike_tyre(v1 + rough.x, s + 0.4 + rough.y, u32(k), px) * (1.0 - rear.y);
            let slide = w.skid * rear.y;
            let dug = front.x * (1.0 - 0.8 * w.skid) + mix(rear.x, 0.9 * rear.y, w.skid) * (1.0 + 1.6 * w.skid);
            h -= there * dug * deep * held;
            let scratch = fb(vec3<f32>(v2 * 260.0, s * 3.0, 81.0 + f)) * keep(0.004, px);
            h += there * slide * 0.0016 * scratch;
            // a lip of pushed dirt along each edge
            let lip = max(ss(0.016, 0.0, abs(abs(v2) - 0.036 * wide)) * (1.0 + 2.5 * w.skid), 0.7 * ss(0.014, 0.0, abs(abs(v1) - 0.036)) * (1.0 - rear.y));
            h += there * lip * 0.0022 * min(w.press, 2.0) * keep(0.012, px);
            // freshly turned earth is darker, the dust between the knobs stays pale
            b.c *= 1.0 - there * held * (0.21 - 0.15 * old) * max(max(front.x, rear.x), slide);
        }
        // clods that skids and landings threw aside
        let thrown = clamp(landed * 1.5 + brakes * 0.8, 0.0, 1.0) * press;
        let crumb = ss(0.42, 0.75, vn(vec3<f32>(p * 38.0, 82.0)) * 0.5 + 0.5) * keep(0.02, px);
        h += 0.007 * thrown * crumb * ss(1.6, 0.4, edge) * (1.0 - clamp(groove * 2.0, 0.0, 1.0));
    } else if (bike) {
        // the line everyone rides, a finger deep, wanders from side to side
        let line = 0.45 * worn.x * vn(vec3<f32>(q.y * 0.42, 1.0, 76.0));
        let u = (q.x - line) / (0.30 * worn.x + 0.03);
        h -= 0.022 * press * exp(-u * u);
        b.c *= 1.0 + 0.10 * press * exp(-u * u) * dust;
        // brakes shake it into low ripples
        let shaken = ss(0.10, 0.40, fb(vec3<f32>(q.y * 0.09, 3.0, 77.0))) * ss(1.0, 0.4, edge);
        h += 0.013 * shaken * sin(q.y * 11.0 + 1.4 * vn(vec3<f32>(p * 1.4, 4.0)));
        // knobbly tyres: rows of blocks, the outer ones set off by half; several riders
        for (var k = 0; k < 3; k++) {
            let f = f32(k);
            let there = ss(-0.10, 0.25, vn(vec3<f32>(q.y * 0.55, f * 7.0, 78.0)) + 0.4 * vn(vec3<f32>(p * 5.0, 79.0 + f)));
            let v = q.x - line * (0.6 + 0.4 * f) - 0.16 * vn(vec3<f32>(q.y * 0.6, f * 5.0, 80.0));
            let row = floor(abs(v) / 0.0135 + 0.5);
            let along = fract(q.y / 0.031 + 0.5 * (row % 2.0) + 0.37 * f) - 0.5;
            let block = ss(0.33, 0.20, abs(along)) * ss(0.42, 0.26, abs(abs(v) / 0.0135 - row));
            let tyre = ss(0.031, 0.026, abs(v)) * there * press * keep(0.010, px);
            h -= tyre * (0.0022 + 0.0050 * block);
            b.c *= 1.0 - 0.16 * tyre * block;
        }
    } else if (animal) {
        // cloven hooves, left and right in turn, over each other for years
        for (var k = 0; k < 4; k++) {
            let f = f32(k);
            let pace = 0.31 + 0.05 * f;
            let step = floor(q.y / pace + 0.23 * f);
            let id = rh(vec2<i32>(i32(step), k), 95u);
            let side = select(-1.0, 1.0, (i32(step) & 1) == 0);
            let at = vec2<f32>(side * (0.035 + 0.05 * rf(id, 1u)) + 0.05 * (rf(id, 2u) - 0.5), (step + 0.5 - 0.23 * f + 0.4 * (rf(id, 3u) - 0.5)) * pace);
            let way = select(-1.0, 1.0, rf(id, 4u) > 0.4);
            let turn = 0.5 * (rf(id, 5u) - 0.5);
            let d0 = q - at;
            let d = vec2<f32>(d0.x + turn * d0.y, (d0.y - turn * d0.x) * way);
            let toe = clamp(d.y / 0.036, -1.0, 1.0);
            // two halves that close toward the toe
            let lobe = vec2<f32>((abs(d.x) - 0.0125 + 0.0035 * toe) / (0.0105 - 0.0035 * toe), d.y / 0.036);
            let r = length(lobe);
            let fresh = 0.35 + 0.65 * rf(id, 6u);
            h -= 0.013 * fresh * ss(1.10, 0.70, r) * keep(0.012, px);
            h += 0.004 * fresh * ss(1.05, 1.30, r) * ss(2.1, 1.4, r) * keep(0.012, px);
            b.c *= 1.0 - 0.30 * fresh * ss(1.10, 0.80, r) * keep(0.012, px);
        }
    }
    var o: Skin;
    o.h = h + b.h;
    o.c = b.c;
    o.rough = b.rough;
    o.water = -9.0;
    o.sat = 0.75;
    o.kind = 3.0;
    return o;
}

fn trail_at(v: u32) -> vec2<f32> { return vec2<f32>(unpack2x16snorm(v).x * 4.0, unpack2x16unorm(v).y * 256.0); }

struct Lay { skin: Skin, land: f32 }

fn land_skin(p: vec2<f32>, px: f32) -> Lay {
    let n = i32(V.right.w);
    // past its edge the land goes on as its own mirror image
    let wide = V.right.w - 1.0;
    let turn = (p - V.lie.xy) / V.lie.z / (2.0 * wide);
    let g = clamp(wide - abs(wide - (turn - floor(turn)) * 2.0 * wide), vec2<f32>(1.0), vec2<f32>(V.right.w - 2.0));
    let m = min(floor(g + 0.5), vec2<f32>(V.right.w - 2.0));
    let t = g - m;
    var wx = array<f32, 3>(0.5 * (0.5 - t.x) * (0.5 - t.x), 0.75 - t.x * t.x, 0.5 * (0.5 + t.x) * (0.5 + t.x));
    var wz = array<f32, 3>(0.5 * (0.5 - t.y) * (0.5 - t.y), 0.75 - t.y * t.y, 0.5 * (0.5 + t.y) * (0.5 + t.y));
    var dx = array<f32, 3>(t.x - 0.5, -2.0 * t.x, t.x + 0.5);
    var dz = array<f32, 3>(t.y - 0.5, -2.0 * t.y, t.y + 0.5);
    var land = 0.0;
    var fall = vec2<f32>(0.0);
    var share = vec4<f32>(0.0);
    var wet = vec2<f32>(0.0);
    var way = vec2<f32>(0.0);
    var bare = 0.0;
    var wheel = 0.0;
    var path = vec2<f32>(0.0);
    var worn = vec4<f32>(0.0);
    var close = 1e9;
    var wide_ = -1e9;
    var lo = 1e9;
    var hi = -1e9;
    let mid = plots[i32(m.y) * n + i32(m.x)];
    for (var j = 0; j < 3; j++) {
        for (var i = 0; i < 3; i++) {
            let q = plots[(i32(m.y) + j - 1) * n + i32(m.x) + i - 1];
            let w = wx[i] * wz[j];
            land += q.h * w;
            bare += unpack4x8unorm(q.bare).x * w;
            wheel += f32(bitcast<i32>(q.bare) >> 20u) / 2047.0 * 2.0 * w;
            fall += q.h * vec2<f32>(dx[i] * wz[j], wx[i] * dz[j]);
            share += unpack4x8unorm(q.share) * w;
            if (q.water > -50.0) { wet += vec2<f32>(q.water, 1.0) * w; }
            way += vec2<f32>(q.u, q.s) * w;
            let here = trail_at(q.path);
            path += here * w;
            worn += unpack4x8unorm(q.worn) * w;
            close = min(close, here.y + abs(here.x));
            wide_ = max(wide_, here.y + abs(here.x));
            lo = min(lo, q.s + abs(q.u));
            hi = max(hi, q.s + abs(q.u));
        }
    }
    // where two parts of a bend are equally near, the nearest point decides
    if (hi - lo > 1.0) { way = vec2<f32>(mid.u, mid.s); }
    let own = unpack4x8unorm(mid.worn);
    if (wide_ - close > 0.7) { path = trail_at(mid.path); }
    let lengths = (mid.bare >> 8u) & 4095u;
    let mark = trail_at(mid.path).y;
    let ride = select(-1.0, max((f32(lengths) - 1.0) * 256.0 + (fract(mark / 64.0) * 64.0 + path.y - mark) * 4.0, 0.0), lengths > 0u);
    worn = vec4<f32>(own.x * 2.0, worn.y, worn.z, round(own.w * 4.0));
    let steep = length(fall) / V.lie.z;
    let hard = share.x;
    let tone = share.y;

    // ---- the ground beside the road
    let earth = mix(vec3<f32>(0.108, 0.075, 0.046), vec3<f32>(0.190, 0.140, 0.090), clamp(tone + 0.35 * fb(vec3<f32>(p * 0.9, 14.0)), 0.0, 1.0));
    var o: Skin;
    let b = gravel_bed(p, px, 0.034, mix(0.16, 0.85, share.w), 0.1, earth, 5u);
    o.h = b.h + 0.022 * fb(vec3<f32>(p * 2.6, 3.0)) + 0.008 * fb(vec3<f32>(p * 11.0, 4.0));
    o.c = b.c;
    o.rough = b.rough;
    o.kind = 3.0;
    o.sat = 0.85;
    // beds of rock where it is too steep for soil to stay
    let rock = bare;
    if (rock > 0.0) {
        let y = land + 0.25 * fb(vec3<f32>(p * 0.35, 6.0));
        let q = vec3<f32>(p.x, y * 3.2, p.y);
        // one texel of a steep face is a long way up it
        let pr = px * sqrt(1.0 + steep * steep);
        // the blocks themselves are a volume of their own (src/bank.rs); this is the
        // washed earth where that ends, else well behind it
        let out = -0.54 * ss(70.0, 64.0, length(p - V.eye.xz)) + 0.050 * fb(q * 1.9) + 0.024 * fb(q * 7.0) * keep(0.06, pr) + 0.010 * fb(q * 31.0) * keep(0.015, pr) + 0.0012 * vn(q * 420.0) * keep(0.002, pr);
        var c = mix(vec3<f32>(0.085, 0.066, 0.047), vec3<f32>(0.150, 0.112, 0.074), clamp(tone + 0.5 * fb(q * 1.1), 0.0, 1.0));
        c *= 1.0 + 0.30 * fb(q * 3.1 + 5.0) + 0.25 * fb(q * 21.0) * keep(0.03, pr) + 0.14 * vn(q * 380.0) * keep(0.002, pr);
        o.h = mix(o.h, out * min(sqrt(1.0 + steep * steep), 3.0), rock);
        o.c = mix(o.c, c, rock);
        o.rough = mix(o.rough, 0.90, rock);
    }
    // under the grass it is dark and matted; from afar only the grass is seen
    let sod = ss(0.12, 0.65, share.z + 0.22 * fb(vec3<f32>(p * 6.0, 17.0)));
    let near = mix(vec3<f32>(0.062, 0.050, 0.028), vec3<f32>(0.085, 0.082, 0.032), 0.5 + 0.5 * fb(vec3<f32>(p * 9.0, 2.0))) * (1.0 + 0.4 * vn(vec3<f32>(p * 130.0, 2.0)) * keep(0.008, px));
    o.c = mix(o.c, mix(near, meadow(p), ss(3.0, 16.0, length(p - V.eye.xz))), sod);
    o.h += sod * 0.012 * fb(vec3<f32>(p * 22.0, 6.0));

    // ---- a small path, frayed where the grass creeps in
    let press = max(worn.y, worn.z);
    let fray = 0.16 * fb(vec3<f32>(p * 5.0, 81.0)) + 0.10 * fb(vec3<f32>(p * 23.0, 82.0)) * keep(0.03, px);
    let trail = ss(0.10, 0.42, press + fray * ss(0.0, 0.1, press)) * step(0.01, worn.x) * ss(1.9, 1.4, abs(path.x) / max(worn.x, 0.1)) * (1.0 - ss(0.1, 0.4, bare)) * (1.0 - 0.75 * sod);
    if (trail > 0.0) {
        let r = trail_skin(p, path, worn, px, earth, ride);
        o.h = mix(o.h, r.h, trail);
        o.c = mix(o.c, r.c, trail);
        o.rough = mix(o.rough, r.rough, trail);
    }

    // ---- the road
    let half = R.build.x;
    let on = ss(half + 0.40, half - 0.10, abs(way.x) + 0.30 * fb(vec3<f32>(p * 1.9, 12.0)) + 0.10 * fb(vec3<f32>(p * 9.0, 13.0)));
    if (on > 0.0) {
        ROAD_WHEEL = select(wheel, 9.0, wheel > 1.9);
        var r = road_skin(way, px);
        // a road is made of the ground it runs over
        r.c *= mix(vec3<f32>(1.0), earth / vec3<f32>(0.190, 0.146, 0.100), 0.7);
        o.h = mix(o.h, r.h, on);
        o.c = mix(o.c, r.c, on);
        o.rough = mix(o.rough, r.rough, on);
        o.sat = mix(o.sat, r.sat, on);
        o.kind = select(o.kind, r.kind, on > 0.5);
    }
    // where the known level ends the water runs off over a lip
    o.water = select(-9.0, wet.x / max(wet.y, 0.05) - land - 0.2 * ss(1.0, 0.5, wet.y), wet.y > 0.05);
    return Lay(o, land);
}
