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
    let near = 1.0 - clamp((fine - 0.0008) / 0.0014, 0.0, 1.0);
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
