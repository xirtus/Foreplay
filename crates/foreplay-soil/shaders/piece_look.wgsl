// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// foreplay-soil: what each piece of the forest floor looks like, dry. Shared by the still
// renderer (pieces.wgsl) and the live one (live.wgsl); needs no bindings.

// One visible point of a piece.
struct Bit {
    world: vec3<f32>,
    normal: vec3<f32>,
    uv: vec2<f32>,
    aux: f32,
    local: vec3<f32>,        // metres, in the piece's own frame
    mat: vec2<f32>,          // layer or decay, water
    ids: vec2<u32>,          // kind, seed
    scale: f32,
}

// ---- noise
fn hu(q: vec3<i32>) -> f32 {
    var h = u32(q.x) * 374761393u + u32(q.y) * 668265263u + u32(q.z) * 2147483647u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return f32(h >> 8u) / 16777216.0;
}
fn hs(s: u32, k: u32) -> f32 { return hu(vec3<i32>(i32(s & 0xffffu), i32(s >> 16u), i32(k))); }
fn vn(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let q = vec3<i32>(i);
    let a = mix(mix(hu(q), hu(q + vec3<i32>(1, 0, 0)), u.x), mix(hu(q + vec3<i32>(0, 1, 0)), hu(q + vec3<i32>(1, 1, 0)), u.x), u.y);
    let b = mix(mix(hu(q + vec3<i32>(0, 0, 1)), hu(q + vec3<i32>(1, 0, 1)), u.x), mix(hu(q + vec3<i32>(0, 1, 1)), hu(q + vec3<i32>(1, 1, 1)), u.x), u.y);
    return mix(a, b, u.z) * 2.0 - 1.0;
}
fn fb(p: vec3<f32>) -> f32 {
    return 0.5 * vn(p) + 0.25 * vn(p * 2.03 + 3.1) + 0.125 * vn(p * 4.1 + 7.7) + 0.0625 * vn(p * 8.3 + 1.7);
}
fn ss(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
// detail of wavelength `w` metres fades before it is finer than a pixel
fn keep(w: f32, px: f32) -> f32 { return clamp(w / (px * 2.2) - 0.6, 0.0, 1.0); }

struct Surf {
    c: vec3<f32>,
    n: vec3<f32>,
    rough: f32,
    trans: f32,     // share of light let through from behind
    sheen: f32,
}

// Dry soil by layer (2 humus, 3 topsoil, 4 subsoil), the chips in src/horizon.rs.
fn soil_colour(layer: f32, p: vec3<f32>, px: f32) -> vec3<f32> {
    let hum = vec3<f32>(0.0395, 0.0273, 0.0176);
    let top = vec3<f32>(0.0860, 0.0560, 0.0350);
    let sub = vec3<f32>(0.1500, 0.0910, 0.0500);
    let l = layer + 0.22 * vn(p * 170.0) * keep(0.006, px) + 0.16 * vn(p * 60.0);
    var c = mix(hum, top, ss(2.0, 3.0, l));
    c = mix(c, sub, ss(3.15, 4.1, l));
    // crumbs differ: some dark with humus, some pale with grit
    let v = fb(p * 95.0);
    c *= 1.0 + 0.55 * v;
    let grit = ss(0.62, 0.80, vn(p * 900.0)) * keep(0.0011, px);
    c = mix(c, vec3<f32>(0.30, 0.25, 0.19), grit * 0.55 * ss(2.4, 3.4, layer));
    let bits = ss(0.55, 0.75, vn(p * vec3<f32>(420.0, 700.0, 420.0) + 9.0)) * keep(0.002, px);
    c = mix(c, vec3<f32>(0.050, 0.030, 0.017), bits * 0.6);
    return c;
}
fn bump(n: vec3<f32>, p: vec3<f32>, f: f32, amp: f32) -> vec3<f32> {
    let e = 0.35;
    let q = p * f;
    let o = vn(q);
    let g = vec3<f32>(vn(q + vec3<f32>(e, 0.0, 0.0)) - o, vn(q + vec3<f32>(0.0, e, 0.0)) - o, vn(q + vec3<f32>(0.0, 0.0, e)) - o) / e;
    return n - (g - n * dot(g, n)) * amp;
}

fn soil_surf(v: Bit, n0: vec3<f32>, px: f32, p: vec3<f32>, crease: f32) -> Surf {
    var s: Surf;
    s.c = soil_colour(v.mat.x, p, px) * mix(1.12, 0.55, crease);
    var n = bump(n0, p, 420.0, 0.42 * keep(0.0024, px));
    n = bump(n, p, 1100.0, 0.45 * keep(0.0010, px));
    s.n = normalize(n);
    s.rough = 0.92;
    return s;
}

fn leaf_surf(v: Bit, n0: vec3<f32>, upper: bool, px: f32) -> Surf {
    var s: Surf;
    let id = v.ids.y;
    let decay = clamp(v.mat.x, 0.0, 1.0);
    let t = v.uv.x;
    let a = abs(v.uv.y);
    // colours of beech, oak and birch litter: tan, copper, chestnut, a little ochre
    let pick = hs(id, 1u);
    var c = vec3<f32>(0.300, 0.165, 0.072);
    if (pick < 0.30) { c = vec3<f32>(0.260, 0.112, 0.040); }
    else if (pick < 0.52) { c = vec3<f32>(0.185, 0.086, 0.038); }
    else if (pick < 0.72) { c = vec3<f32>(0.390, 0.255, 0.135); }
    else if (pick < 0.78 && decay < 0.35) { c = vec3<f32>(0.470, 0.290, 0.050); }
    c *= 0.80 + 0.45 * hs(id, 2u);
    // rot: first blotches, then a dark grey-brown all over
    let q = vec3<f32>(v.uv.x * 5.0, v.uv.y * 2.2, hs(id, 3u) * 90.0);
    let blot = fb(q * 1.4) + 0.4 * fb(q * 5.0);
    let rot = vec3<f32>(0.066, 0.043, 0.027) * (0.7 + 0.7 * hs(id, 4u));
    c = mix(c, rot, clamp(ss(0.55, 0.0, blot + 0.9 - 1.25 * decay) * 0.85 + ss(0.55, 0.95, decay) * 0.6, 0.0, 0.95));
    c *= 1.0 + 0.20 * fb(q * 3.0 + 4.0);
    let fleck = fb(v.local * 900.0 + hs(id, 6u) * 50.0) * keep(0.002, px);
    c *= 1.0 + 0.45 * fleck;
    c = mix(c, rot, ss(0.30, 0.42, fleck + 0.12 * decay) * 0.6);
    let edge = ss(0.72, 1.0, a) + ss(0.93, 1.0, t);
    c *= 1.0 - 0.35 * edge;
    // veins: midrib and side veins running out and forward
    let side = abs(fract((t - a * 0.27) * 8.5 + select(0.0, 0.5, v.uv.y > 0.0)) - 0.5) * 2.0;
    let w = px / max(v.scale * 0.11, 1e-4);
    let rib = (1.0 - ss(0.02, 0.06 + w * 0.4, a)) * (1.0 - v.aux);
    let vein = ss(0.86 - w, 1.0, side) * (1.0 - ss(0.75, 1.0, a)) * (1.0 - v.aux);
    c = mix(c, c * 1.55 + 0.012, clamp(rib * 0.8 + vein * 0.40, 0.0, 1.0) * (1.0 - 0.6 * decay));
    let net = vn(vec3<f32>(v.uv.x * 120.0, v.uv.y * 34.0, 3.0)) * keep(v.scale / 120.0, px);
    c *= 1.0 + 0.16 * net;
    if (!upper) { c = mix(c, vec3<f32>(dot(c, vec3<f32>(0.33))) * vec3<f32>(1.25, 1.05, 0.80), 0.35) * 1.25; }
    if (v.aux > 0.5) { c = vec3<f32>(0.15, 0.075, 0.035); }
    s.c = c;
    let bend = (side - 0.5) * 0.16 * keep(v.scale * 0.1, px);
    s.n = normalize(bump(n0 + vec3<f32>(bend, 0.0, bend * 0.6), v.local, 260.0, 0.07 * keep(0.004, px)));
    s.rough = mix(0.50, 0.85, decay);
    s.trans = 0.38 * (1.0 - 0.8 * decay);
    return s;
}

fn moss_surf(v: Bit, n0: vec3<f32>, px: f32) -> Surf {
    var s: Surf;
    let id = v.ids.y;
    let old = clamp(v.mat.x, 0.0, 1.0);
    let up = v.aux;
    // tips new and yellow-green, the middle deeper, the feet dead and brown
    var tip = mix(vec3<f32>(0.118, 0.130, 0.030), vec3<f32>(0.180, 0.148, 0.046), ss(0.25, 0.9, old));
    var mid = mix(vec3<f32>(0.048, 0.063, 0.014), vec3<f32>(0.098, 0.078, 0.024), ss(0.3, 1.0, old));
    let foot = vec3<f32>(0.060, 0.038, 0.016);
    let shade = 0.75 + 0.5 * hs(id, 1u);
    let cool = hs(id, 2u);
    tip = tip * mix(vec3<f32>(1.0), vec3<f32>(0.78, 1.0, 1.25), cool * cool * 0.8);
    var c = mix(foot, mid, ss(0.02, 0.38, up));
    c = mix(c, tip, ss(0.40, 1.0, up));
    c *= shade;
    // single dead leaves
    s.c = c;
    s.n = n0;
    s.rough = 0.55;
    s.trans = 0.42;
    s.sheen = 1.0;
    return s;
}

fn wood_surf(v: Bit, n0: vec3<f32>, root: bool, px: f32) -> Surf {
    var s: Surf;
    let id = v.ids.y;
    let along = v.uv.x * v.scale;
    let q = vec3<f32>(along * 60.0, v.uv.y * 9.0, hs(id, 5u) * 40.0);
    if (root) {
        let pale = hs(id, 1u);
        s.c = mix(vec3<f32>(0.115, 0.058, 0.028), vec3<f32>(0.290, 0.190, 0.105), pale * pale);
        s.c *= 1.0 + 0.5 * fb(q * 2.0);
        s.trans = 0.05;
    } else {
        let g = hs(id, 1u);
        s.c = mix(vec3<f32>(0.082, 0.056, 0.038), vec3<f32>(0.205, 0.165, 0.125), g);
        s.c *= 1.0 + 0.7 * fb(q * vec3<f32>(1.0, 2.5, 1.0));
        // bark flaked off here and there, a crust of lichen
        s.c = mix(s.c, vec3<f32>(0.36, 0.25, 0.15), ss(0.22, 0.30, fb(q * 0.7 + 5.0)) * 0.8);
        s.c = mix(s.c, vec3<f32>(0.21, 0.215, 0.165), ss(0.20, 0.26, fb(q * vec3<f32>(1.3, 0.6, 1.0) + 17.0)) * 0.7);
    }
    s.n = normalize(bump(n0, v.local * vec3<f32>(0.35, 1.0, 1.0), 700.0, 0.5 * keep(0.002, px)));
    s.rough = 0.8;
    return s;
}

fn stone_surf(v: Bit, n0: vec3<f32>, px: f32) -> Surf {
    var s: Surf;
    let id = v.ids.y;
    let p = v.local + vec3<f32>(hs(id, 7u) * 3.0);
    let warm = hs(id, 1u);
    var c = mix(vec3<f32>(0.100, 0.094, 0.085), vec3<f32>(0.150, 0.115, 0.080), warm) * (0.65 + 0.6 * hs(id, 2u));
    c *= 1.0 + 0.55 * fb(p * 38.0);
    c *= 1.0 + 0.45 * vn(p * 620.0) * keep(0.0016, px);
    c = mix(c, vec3<f32>(0.28, 0.27, 0.24), ss(0.60, 0.72, vn(p * 340.0)) * 0.35 * keep(0.003, px));
    // lichen crusts, ragged, and soil stain at the foot
    let li = fb(p * 26.0 + 12.0) + 0.35 * vn(p * 190.0);
    c = mix(c, vec3<f32>(0.170, 0.185, 0.130), ss(0.20, 0.30, li) * 0.75 * ss(-0.1, 0.4, n0.y));
    c = mix(c, vec3<f32>(0.030, 0.028, 0.022), ss(0.26, 0.34, fb(p * 31.0 + 40.0)) * 0.6);
    c *= mix(1.0, 0.62, v.aux);
    s.c = c;
    var n = bump(n0, p, 150.0, 0.30);
    n = bump(n, p, 520.0, 0.35 * keep(0.002, px));
    s.n = normalize(n);
    s.rough = 0.78;
    return s;
}

// Hands and tools: worn steel, an ash handle, skin; `aux` is a nail on skin, soil on the rest.
fn gear_surf(v: Bit, n0: vec3<f32>, px: f32) -> Surf {
    var s: Surf;
    let p = v.local;
    let soil = vec3<f32>(0.060, 0.040, 0.026) * (0.8 + 0.5 * vn(p * 700.0) * keep(0.0015, px));
    if (v.mat.x < 0.5) {
        let scratch = vn(p * vec3<f32>(1800.0, 60.0, 900.0)) * keep(0.0008, px);
        s.c = vec3<f32>(0.115, 0.118, 0.120) * (1.0 + 0.35 * fb(p * 45.0) + 0.25 * scratch);
        s.c = mix(s.c, vec3<f32>(0.120, 0.055, 0.025), ss(0.24, 0.42, fb(p * 38.0 + 3.0)) * 0.6);
        s.rough = 0.38;
        s.n = normalize(bump(n0, p, 160.0, 0.05));
        let dirt = ss(0.05, 0.40, v.aux + 0.55 * fb(p * 60.0 + 9.0) - 0.10);
        s.c = mix(s.c, soil, dirt * 0.92);
        s.rough = mix(s.rough, 0.92, dirt);
        s.n = normalize(bump(s.n, p, 420.0, 0.5 * dirt * keep(0.0024, px)));
        return s;
    }
    if (v.mat.x < 1.5) {
        let grain = fb(vec3<f32>(p.x * 420.0, p.y * 9.0, p.z * 420.0));
        s.c = vec3<f32>(0.330, 0.205, 0.105) * (0.85 + 0.45 * grain);
        s.c = mix(s.c, soil, ss(0.10, 0.45, fb(p * 24.0) + 0.2 * v.aux) * 0.55);
        s.rough = 0.55;
        s.n = normalize(bump(n0, p * vec3<f32>(1.0, 0.05, 1.0), 900.0, 0.12 * keep(0.0011, px)));
        return s;
    }
    // skin, with soil in its creases and on what touched the ground
    s.c = vec3<f32>(0.330, 0.165, 0.098) * (1.0 + 0.22 * fb(p * 60.0) + 0.12 * vn(p * 900.0) * keep(0.0012, px));
    s.c = mix(s.c, vec3<f32>(0.430, 0.250, 0.180), step(0.5, v.aux) * 0.7);
    let grime = ss(0.02, 0.36, fb(p * 34.0 + 5.0) + 0.30 * vn(p * 210.0) + 1.6 * v.uv.x - 0.12);
    s.c = mix(s.c, soil, grime * 0.75);
    s.rough = mix(0.46, 0.85, grime);
    s.trans = 0.06;
    s.n = normalize(bump(bump(n0, p, 330.0, 0.10), p, 1300.0, 0.22 * keep(0.0009, px)));
    return s;
}

struct GOut {
    @location(0) albedo: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) mat: vec4<f32>,
}
// Colour, normal and gloss of one point; `eye` is where it is seen from.
fn piece_look(v: Bit, eye: vec3<f32>) -> GOut {
    let kind = v.ids.x;
    let view = normalize(eye - v.world);
    var n = normalize(v.normal);
    let thin = kind == 2u || kind == 3u || kind == 7u;
    let upper = dot(n, view) > 0.0;
    if (thin && !upper) { n = -n; }
    // width of a pixel out there
    let px = max(length(dpdx(v.world)), length(dpdy(v.world))) * 0.7 + 1e-6;
    var s: Surf;
    if (kind == 0u) {
        var g = v;
        g.mat.x = v.uv.x;
        s = soil_surf(g, n, px, v.world, 0.3);
    } else if (kind == 1u) {
        s = soil_surf(v, n, px, v.local + vec3<f32>(hs(v.ids.y, 1u), hs(v.ids.y, 2u), 0.0) * 3.0, v.aux);
        s.c *= 0.80 + 0.40 * hs(v.ids.y, 3u);
    } else if (kind == 2u) {
        s = leaf_surf(v, n, upper, px);
        // the oldest are eaten to lace between their veins
        let decay = v.mat.x;
        let hole = vn(vec3<f32>(v.uv.x * 11.0, v.uv.y * 4.0, hs(v.ids.y, 9u) * 70.0)) + 0.5 * vn(vec3<f32>(v.uv.x * 34.0, v.uv.y * 12.0, 5.0));
        if (v.aux < 0.5 && abs(v.uv.y) > 0.05 && hole > 1.45 - 1.05 * decay) { discard; }
    } else if (kind == 3u) {
        s = moss_surf(v, n, px);
    } else if (kind == 4u) {
        s = wood_surf(v, n, false, px);
    } else if (kind == 5u) {
        s = wood_surf(v, n, true, px);
    } else if (kind == 6u) {
        s = stone_surf(v, n, px);
    } else if (kind == 8u) {
        s = gear_surf(v, n, px);
    } else {
        s.c = mix(vec3<f32>(0.075, 0.150, 0.022), vec3<f32>(0.120, 0.185, 0.030), hs(v.ids.y, 1u));
        s.c *= 1.0 + 0.30 * (1.0 - ss(0.0, 0.10, abs(v.uv.y))) * (1.0 - v.aux);
        if (v.aux > 0.5) { s.c = vec3<f32>(0.16, 0.13, 0.05); }
        s.n = n;
        s.rough = 0.45;
        s.trans = 0.6;
    }
    var sat = v.mat.y;
    if (kind == 0u) { sat = v.uv.y; }
    var o: GOut;
    o.albedo = vec4<f32>(max(s.c, vec3<f32>(0.0)), s.trans);
    o.normal = vec4<f32>(s.n, sat);
    o.mat = vec4<f32>(s.rough, f32(kind) / 8.0, s.sheen, 1.0);
    return o;
}
