// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// foreplay-causeway: a road on real land (src/land.rs). `land_skin(p, px)` gives the height of
// the land at a place in the world and what lies on it: the road in its own bent frame, and
// beside it grass, bare earth, loose stones or the beds of rock that a cut laid open.
// Goes with road_light.wgsl, whose `V` holds the grid: V.lie = low corner x, z, cell (m), -;
// V.right.w = points a side, 0 where there is no land.

struct Plot { h: f32, u: f32, s: f32, water: f32, share: u32 }  // share: hard, tone, green, loose
@group(0) @binding(7) var<storage, read> plots: array<Plot>;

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
    var lo = 1e9;
    var hi = -1e9;
    let mid = plots[i32(m.y) * n + i32(m.x)];
    for (var j = 0; j < 3; j++) {
        for (var i = 0; i < 3; i++) {
            let q = plots[(i32(m.y) + j - 1) * n + i32(m.x) + i - 1];
            let w = wx[i] * wz[j];
            land += q.h * w;
            fall += q.h * vec2<f32>(dx[i] * wz[j], wx[i] * dz[j]);
            share += unpack4x8unorm(q.share) * w;
            if (q.water > -50.0) { wet += vec2<f32>(q.water, 1.0) * w; }
            way += vec2<f32>(q.u, q.s) * w;
            lo = min(lo, q.s + abs(q.u));
            hi = max(hi, q.s + abs(q.u));
        }
    }
    // where two parts of a bend are equally near, the nearest point decides
    if (hi - lo > 1.0) { way = vec2<f32>(mid.u, mid.s); }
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
    let rock = ss(0.80, 1.25, steep + 0.55 * fb(vec3<f32>(p * 1.3, 8.0)) + 0.7 * (hard - 0.6)) * ss(0.02, 0.0, share.z * 0.02);
    if (rock > 0.0) {
        let y = land + 0.25 * fb(vec3<f32>(p * 0.35, 6.0));
        let q = vec3<f32>(p.x, y * 3.2, p.y);
        // one texel of a steep face is a long way up it
        let pr = px * sqrt(1.0 + steep * steep);
        // it breaks into blocks between beds and joints, seen from the side it faces
        let side = select(p.x, p.y, abs(fall.x) > abs(fall.y)) + 0.4 * y;
        let bed = vn(vec3<f32>(3.0, y * 2.3, 7.0)) + 0.55 * vn(vec3<f32>(5.0, y * 9.3, 2.0)) * keep(0.05, pr);
        let a = chips(vec2<f32>(side * 0.62, y * 1.5) + 0.05 * vec2<f32>(vn(q * 6.0), vn(q * 6.0 + 9.0)), 0.42, 0.97, 60u);
        let b2 = chips(vec2<f32>(side * 0.7, y * 1.3), 0.13, 0.95, 61u);
        let gap = ss(0.030, 0.0, a.d) * keep(0.03, pr);
        let gap2 = ss(0.010, 0.0, b2.d) * keep(0.012, pr);
        let out = 0.075 * ss(-0.25, 0.25, bed) + 0.10 * (rf(a.id, 3u) - 0.5) * keep(0.4, pr) + 0.045 * (rf(b2.id, 4u) - 0.5) * keep(0.12, pr)
            + 0.050 * fb(q * 1.9) + 0.020 * fb(q * 8.0) * keep(0.06, pr) + 0.006 * fb(q * 37.0) * keep(0.013, pr)
            + 0.0009 * vn(q * 420.0) * keep(0.002, pr) - 0.060 * gap - 0.012 * gap2;
        var c = mix(vec3<f32>(0.128, 0.112, 0.094), vec3<f32>(0.226, 0.176, 0.120), clamp(tone + 0.35 * bed, 0.0, 1.0));
        c *= 0.84 + 0.32 * rf(a.id, 7u) + 0.14 * (rf(b2.id, 8u) - 0.5) + 0.26 * fb(q * 3.1 + 5.0) + 0.20 * fb(q * 21.0) + 0.14 * vn(q * 380.0) * keep(0.002, pr);
        c = mix(c, vec3<f32>(0.190, 0.108, 0.058), 0.55 * ss(0.10, 0.45, fb(vec3<f32>(p * 0.8, y * 2.0 + 31.0))));
        c = mix(c, vec3<f32>(0.035, 0.029, 0.021), 0.75 * gap + 0.45 * gap2 * (1.0 - gap));
        // soil washed down from above
        c = mix(c, earth, 0.45 * ss(0.0, 0.35, fb(vec3<f32>(side * 2.4, y * 0.5, 9.0)) + 0.4 * fb(q * 6.0)));
        o.h = mix(o.h, out * min(sqrt(1.0 + steep * steep), 1.7), rock);
        o.c = mix(o.c, c, rock);
        o.rough = mix(o.rough, 0.86, rock);
    }
    // under the grass it is dark and matted; from afar only the grass is seen
    let sod = ss(0.12, 0.65, share.z + 0.22 * fb(vec3<f32>(p * 6.0, 17.0)));
    let near = mix(vec3<f32>(0.062, 0.050, 0.028), vec3<f32>(0.085, 0.082, 0.032), 0.5 + 0.5 * fb(vec3<f32>(p * 9.0, 2.0))) * (1.0 + 0.4 * vn(vec3<f32>(p * 130.0, 2.0)) * keep(0.008, px));
    o.c = mix(o.c, mix(near, meadow(p), ss(3.0, 16.0, length(p - V.eye.xz))), sod);
    o.h += sod * 0.012 * fb(vec3<f32>(p * 22.0, 6.0));

    // ---- the road
    let half = R.build.x;
    let on = ss(half + 0.40, half - 0.10, abs(way.x) + 0.30 * fb(vec3<f32>(p * 1.9, 12.0)) + 0.10 * fb(vec3<f32>(p * 9.0, 13.0)));
    if (on > 0.0) {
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
