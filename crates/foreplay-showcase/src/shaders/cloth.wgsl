// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// The clothes people wear; the same as `play::cloth::look`, where it is explained.

struct WornLook { albedo: vec3f, slope: vec2f, open: f32, rough: f32, sheen: f32, gloss: f32 };

fn worn_lattice(x: i32, y: i32) -> f32 {
    var h = (u32(x) * 0x9E3779B1u) ^ (u32(y) * 0x85EBCA77u);
    h = (h ^ (h >> 15u)) * 0x2C1B3C6Du;
    h = h ^ (h >> 13u);
    return f32(h & 0xFFFFu) / 32767.5 - 1.0;
}

fn worn_soft(p: vec2f) -> f32 {
    let c = floor(p);
    let f = p - c;
    let t = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let x = i32(c.x);
    let y = i32(c.y);
    return mix(mix(worn_lattice(x, y), worn_lattice(x + 1, y), t.x), mix(worn_lattice(x, y + 1), worn_lattice(x + 1, y + 1), t.x), t.y);
}

fn worn_ridge(v: f32) -> f32 {
    let r = 1.0 - sqrt(v * v + 0.02);
    return r * r;
}

fn worn_creased(p: vec2f) -> f32 {
    let q = p + 0.55 * vec2f(worn_soft(p * 0.6 + 7.1), worn_soft(p * 0.6 + 31.7));
    let many = clamp(0.55 + 0.75 * worn_soft(p * 0.31 + 3.3), 0.0, 1.0);
    return many * (0.68 * worn_ridge(worn_soft(vec2f(q.x * 0.42, q.y))) + 0.32 * worn_ridge(worn_soft(vec2f(q.x * 0.9 + q.y * 0.8, q.y * 1.9 - q.x * 0.7))));
}

fn worn_threads(like: u32, uv: vec2f, px: f32) -> ClothLook {
    return cloth_look(like, ClothSpot(uv, px, 1u, 0.0, 0.0, 0.0));
}

// The drawing on a cloth; the same as `Print::dye` of foreplay-people, where it is explained.
fn worn_over(c: vec3f, on_top: vec3f, how: f32) -> vec3f { return mix(c, on_top, clamp(how, 0.0, 1.0)); }

fn worn_ink(inside: f32, px: f32) -> f32 { return clamp(inside / max(px, 0.0004) + 0.5, 0.0, 1.0); }

fn worn_chance(i: i32, j: i32, k: u32) -> f32 {
    var h = (u32(i) * 0x9E3779B1u) ^ (u32(j) * 0x85EBCA77u) ^ (k * 0xC2B2AE3Du);
    h = (h ^ (h >> 15u)) * 0x2C1B3C6Du;
    h = (h ^ (h >> 12u)) * 0x297A2D39u;
    return f32(h ^ (h >> 15u)) / 4294967295.0;
}

fn worn_wrap(x: f32, by: f32) -> f32 { return x - floor(x / by) * by; }

fn worn_palm(p: vec2f, long: f32) -> vec2f {
    let t = p.y / long;
    if (t < -0.05 || t > 1.1) { return vec2f(-1.0, 0.0); }
    let bend = p.x - 0.18 * long * t * t;
    let s = (p.y - abs(bend) * 0.85) / long;
    let f = worn_wrap(s * 13.0, 1.0) - 0.5;
    let reach = 0.42 * long * pow(max(s * (1.02 - s) * 4.0, 0.0), 0.6);
    let u = abs(bend) / max(reach, 1e-4);
    var finger = -1.0;
    if (s >= 0.0 && s < 1.02) { finger = (0.40 * (1.0 - u * u * u) - abs(f)) * long / 13.0 * 0.76; }
    return vec2f(max(0.0011 - abs(bend), finger), u);
}

fn worn_turned(d: vec2f, by: f32) -> vec2f {
    return vec2f(cos(by) * d.x - sin(by) * d.y, sin(by) * d.x + cos(by) * d.y);
}

fn worn_flower(q: vec2f, r: f32) -> vec3f {
    let d = length(q) / r;
    let part = worn_wrap(atan2(q.y, q.x) / 6.2831853 * 5.0 + 0.12 * d, 1.0) - 0.5;
    let ruffle = 0.030 * sin(part * 34.0) + 0.018 * sin(part * 71.0 + 1.0);
    let edge = 0.60 + 0.40 * (1.0 - pow(abs(part) * 2.0, 3.2)) + ruffle;
    let vein = max(1.0 - abs(worn_wrap(part * 9.0, 1.0) - 0.5) * 5.0, 0.0) * max(d * (1.15 - d) * 3.0, 0.0);
    let fold = (abs(part) - 0.5) * 16.0 * d;
    return vec3f((edge - d) * r, d, max(vein, exp(-fold * fold)));
}

const WORN_STEP = 0.135;

fn worn_spot(p: vec2f, k: i32) -> vec4f {
    let a = i32(floor(p.x / WORN_STEP)) + k % 5 - 2;
    let b = i32(floor(p.y / WORN_STEP)) + k / 5 - 2;
    let o = vec2f(f32(a) + 0.5 * f32(b & 1) + 0.30 * worn_chance(a, b, 1u), f32(b) + 0.30 * worn_chance(a, b, 2u));
    return vec4f(p - o * WORN_STEP, f32(a), f32(b));
}

fn worn_aloha(p: vec2f, ground: vec3f, flower: vec3f, leaf: vec3f, px: f32) -> vec3f {
    var tones = array<f32, 3>(0.42, 0.75, 1.15);
    var c = ground;
    for (var layer = 0u; layer < 3u; layer++) {
        for (var k = 0; k < 25; k++) {
            let o = worn_spot(p, k);
            if (dot(o.xy, o.xy) > 0.030) { continue; }
            let a = i32(o.z);
            let b = i32(o.w);
            let turn = 6.2831853 * (worn_chance(a, b, 9u) + f32(layer) / 3.0 + 0.10 * worn_chance(a, b, 20u + layer));
            let l = worn_palm(worn_turned(o.xy, turn), 0.115 + 0.035 * worn_chance(a, b, 30u + layer));
            c = worn_over(c, leaf * (tones[layer] * (0.75 + 0.45 * l.y)), worn_ink(l.x, px));
        }
    }
    for (var k = 0; k < 25; k++) {
        let o = worn_spot(p, k);
        if (dot(o.xy, o.xy) > 0.006) { continue; }
        let a = i32(o.z);
        let b = i32(o.w);
        let r = 0.046 + 0.016 * worn_chance(a, b, 5u);
        let q = worn_turned(o.xy, 6.3 * worn_chance(a, b, 6u)) * vec2f(1.0, 1.0 + 0.25 * worn_chance(a, b, 7u));
        let h = worn_flower(q, r);
        if (h.x < -px) { continue; }
        var petal = flower;
        if (worn_chance(a, b, 8u) > 0.55) { petal = mix(flower, vec3f(0.80, 0.66, 0.42), 0.82); }
        let f = mix(mix(petal, petal * 1.25 + 0.03, h.y), flower * vec3f(0.50, 0.25, 0.4), clamp(1.0 - h.y * 2.6, 0.0, 1.0)) * (1.0 - 0.28 * h.z);
        c = worn_over(c, f, worn_ink(h.x, px));
        let x = abs(q.x - 0.10 * q.y * q.y / r);
        if (q.y > 0.0 && q.y < r * 0.95) {
            c = worn_over(c, vec3f(0.78, 0.45, 0.22), worn_ink(0.0014 - x, px));
            if (q.y > r * 0.5) {
                let dots = max(sin(q.y * 1400.0) * cos((q.x - 0.10 * q.y * q.y / r) * 1500.0 + q.y * 300.0), 0.0);
                c = worn_over(c, vec3f(0.85, 0.58, 0.06), worn_ink(0.0036 - x, px) * (0.4 + 0.6 * dots));
            }
        }
    }
    return c;
}

// `drawn` is what `Print::packed` makes.
fn worn_print(drawn: f32, p: vec2f, ground: vec3f, px: f32) -> vec3f {
    let all = u32(drawn + 0.5);
    let kind = all >> 15u;
    if (kind == 0u || kind > WORN_PRINTS) { return ground; }
    let root = vec3f(f32((all >> 10u) & 31u), f32((all >> 5u) & 31u), f32(all & 31u)) / 31.0;
    let second = root * root;
    var kinds = WORN_DRAWN;
    let k = kinds[kind - 1u];
    if (k.x == 0.0) { return worn_aloha(p, ground, second, k.yzw, px); }
    if (k.x == 1.0) {
        let step = k.y * k.z;
        return worn_over(ground, second, worn_ink(k.y * 0.5 - abs(worn_wrap(p.y, step) - step * 0.5), px));
    }
    let on = abs(vec2f(worn_wrap(p.x, k.y), worn_wrap(p.y, k.y)) - k.y * 0.5);
    return worn_over(ground, second, 0.5 * (worn_ink(k.y * 0.25 - on.x, px) + worn_ink(k.y * 0.25 - on.y, px)));
}

fn worn_uneven(denim: bool, uv: vec2f, px: f32) -> f32 {
    if (denim) {
        let near = clamp(1.6 - 1.2 * px / vec2f(0.0040, 0.0017), vec2f(0.0), vec2f(1.0));
        return 1.0 + 0.17 * near.x * worn_soft(uv / vec2f(0.0040, 0.040)) + 0.12 * near.y * worn_soft(uv / vec2f(0.0017, 0.017) + vec2f(0.0, 9.0)) + 0.06 * worn_soft(uv / vec2f(0.013, 0.09));
    }
    return 1.0 + 0.05 * clamp(1.6 - 1.2 * px / 0.0050, 0.0, 1.0) * worn_soft(uv / 0.0050) + 0.04 * worn_soft(uv / 0.035);
}

fn worn_cloth(which: u32, uv: vec2f, px: f32, dyed: vec3f) -> WornLook {
    var all = WORN_STUFFS;
    let s = all[min(which, WORN_LAST)];
    let denim = cloth_kind(s.like).bind == 3;
    let dye = dyed * WORN_DYED * worn_uneven(denim, uv, px);
    var o = WornLook(dye, vec2f(0.0), 1.0, 0.95 - 0.55 * s.gloss, s.sheen, s.gloss);
    if (s.crease.x > 0.0 && px < 0.02) {
        let e = max(px / s.crease.y, 0.03);
        let p = uv / s.crease.y;
        o.slope = vec2f(worn_creased(p + vec2f(e, 0.0)) - worn_creased(p - vec2f(e, 0.0)), worn_creased(p + vec2f(0.0, e)) - worn_creased(p - vec2f(0.0, e))) * (s.crease.x / s.crease.y / (2.0 * e));
        o.open *= 0.90 + 0.14 * worn_creased(p);
    }
    let fine = px * s.finer;
    let near = 1.0 - clamp((fine - 0.00035) / 0.0007, 0.0, 1.0);
    if (near > 0.0) {
        let c = cloth_kind(s.like);
        let q = uv * s.finer;
        let here = worn_threads(s.like, q, fine);
        var threads = dye * clamp(here.albedo / max(s.mean, vec3f(1e-3)), vec3f(0.0), vec3f(2.0));
        if (denim) {
            let grey = vec3f(0.2126, 0.7152, 0.0722);
            let white = clamp((dot(here.albedo, grey) - dot(c.warp, grey)) / (dot(c.weft, grey) - dot(c.warp, grey)), 0.0, 1.0);
            threads = mix(dye * 0.86, WORN_WEFT, white * 0.55);
        }
        let e = max(0.5 * fine, 0.25 * c.fibre);
        var up = vec2f(worn_threads(s.like, q + vec2f(e, 0.0), fine).height - worn_threads(s.like, q - vec2f(e, 0.0), fine).height,
            worn_threads(s.like, q + vec2f(0.0, e), fine).height - worn_threads(s.like, q - vec2f(0.0, e), fine).height) / (2.0 * e) * near;
        up *= min(1.0, 1.2 / max(length(up), 1e-4));
        o.albedo = mix(dye, threads, near);
        o.slope += up;
        o.open *= 1.0 + (here.open / max(s.open, 0.1) - 1.0) * near;
    }
    return o;
}

// The normal of a cloth that rises by `slope` over its flat piece, from how place and flat place
// change between neighbouring dots of the picture.
fn worn_normal(n: vec3f, slope: vec2f, gx: vec3f, gy: vec3f, duvx: vec2f, duvy: vec2f) -> vec3f {
    let det = duvx.x * duvy.y - duvx.y * duvy.x;
    if (abs(det) < 1e-14) { return n; }
    let u = (gx * duvy.y - gy * duvx.y) / det;
    let v = (gy * duvx.x - gx * duvy.x) / det;
    return normalize(n - normalize(u - n * dot(u, n) + vec3f(1e-9)) * slope.x - normalize(v - n * dot(v, n) + vec3f(1e-9)) * slope.y);
}
