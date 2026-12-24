// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// A person's skin from near: pores, furrows and lip lines in the sizes of src/face_detail.rs (`skin_height`),
// worked out where the point lies on the body at rest, so that they stay on the skin when it moves.
struct HumanTouch {
    fall: vec3<f32>, // slope of the relief at rest, millimetres to a millimetre
    shade: f32,      // what sits in a pore is darker
    rough: f32,
    gloss: f32,
    fold: f32,       // of the hands: slope along `zones.y`, centimetres of height for all of it
};
fn human_ease(a: f32, b: f32, x: f32) -> f32 { let t = clamp((x - a) / (b - a), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }
fn human_hash(c: vec3<i32>) -> vec4<f32> {
    var h = (bitcast<u32>(c.x) * 0x8DA6B343u) ^ (bitcast<u32>(c.y) * 0xD8163841u) ^ (bitcast<u32>(c.z) * 0xCB1AB31Fu);
    h = (h ^ (h >> 15u)) * 0x2C1B3C6Du; h = (h ^ (h >> 12u)) * 0x297A2D39u; h = h ^ (h >> 15u);
    return vec4(f32(h & 255u), f32((h >> 8u) & 255u), f32((h >> 16u) & 255u), f32(h >> 24u)) / 255.0;
}
// noise and its slope
fn human_noise(p: vec3<f32>) -> vec4<f32> {
    let i = floor(p); let c = vec3<i32>(i); let t = p - i; let s = t * t * (3.0 - 2.0 * t); let ds = 6.0 * t * (1.0 - t);
    var o = vec4(0.0);
    for (var k = 0; k < 8; k++) {
        let d = vec3(k & 1, (k >> 1u) & 1, k >> 2u); let e = vec3<f32>(d);
        let w = 1.0 - s + e * (2.0 * s - 1.0); let g = ds * (2.0 * e - 1.0); let h = human_hash(c + d).x - 0.5;
        o += h * vec4(g.x * w.y * w.z, w.x * g.y * w.z, w.x * w.y * g.z, w.x * w.y * w.z);
    }
    return o;
}
struct HumanCells { near: vec4<f32>, next: vec4<f32>, luck: f32 };
fn human_cells(q: vec3<f32>) -> HumanCells {
    let c = vec3<i32>(floor(q)); var o = HumanCells(vec4(0.0, 0.0, 0.0, 9.0), vec4(0.0, 0.0, 0.0, 9.0), 0.5);
    for (var k = 0; k < 27; k++) {
        let i = c + vec3(k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1); let h = human_hash(i);
        let e = q - (vec3<f32>(i) + h.xyz); let r = length(e);
        if (r < o.near.w) { o.next = o.near; o.near = vec4(e, r); o.luck = h.w; } else if (r < o.next.w) { o.next = vec4(e, r); }
    }
    return o;
}
// how much of something `size` wide is left when a pixel covers `px`
fn human_seen(px: f32, size: f32) -> f32 { return 1.0 - human_ease(0.25, 0.80, px / size); }
// `p` in centimetres on the body at rest; `zones`: lips, nose, cheeks, lids, or places on the fingers (SkinPlace); `face` 0 .. 1; `px` centimetres of skin to a pixel
fn human_touch(p: vec3<f32>, own: vec4<f32>, face: f32, px: f32) -> HumanTouch {
    let zones = own * select(0.0, 1.0, face > 0.001);
    let lips = zones.x; let nose = zones.y; let cheeks = zones.z; let lids = zones.w;
    var o = HumanTouch(vec3(0.0), 1.0, 0.44 - 0.10 * nose - 0.15 * lids * face - 0.18 * lips, 0.028, 0.0);
    if (face < 0.001 && own.z > 0.25 && own.w < 0.40) {
        // a nail: a smooth, glossy plate, a pale moon at its root, a white edge, sunk in a dark groove
        let x = own.w / 0.27; let root = (own.z - 0.38 - 0.13 * x * x) * 2.3; let side = (1.0 - x) * 0.68; // centimetres inside its rim
        let on = min(root, side); let w = max(px, 0.006);
        let plate = human_ease(-w, w, on);
        o.shade = 1.0 - 0.38 * exp(-on * on / 0.0009) - 0.10 * exp(-(on + 0.07) * (on + 0.07) / 0.002);
        if (plate > 0.5) {
            let moon = 1.0 - human_ease(0.10, 0.16, root + 0.10 * x * x); let edge = human_ease(0.93, 0.95, own.z - 0.03 * x * x);
            o.shade *= 1.06 + 0.12 * moon + 0.35 * edge; o.rough = 0.24; o.gloss = 0.045; return o;
        }
    }
    if (face < 0.001 && own.y > 0.55 && own.y < 2.45) {
        // skin folds over a finger's joint: a few lines across it, the deepest in the middle
        let far = (own.y - round(own.y)) * 2.4; let t = abs(far); let seen = human_seen(px, 0.10);
        let w = t + 0.10 * human_noise(p * 3.1).w * human_ease(0.0, 0.2, t);
        for (var k = 0; k < 4; k++) {
            let d = w - 0.17 * f32(k); let deep = (1.0 - 0.24 * f32(k)) * seen; let e = exp(-d * d / 0.0011);
            o.fold += sign(far) * 2.4 * 2.0 * d / 0.0011 * e * 0.0085 * deep; o.shade *= 1.0 - 0.22 * e * deep;
        }
    }
    // uneven flesh, a few millimetres across: without it skin shines like plastic
    let even = human_seen(px, 0.24);
    if (even > 0.0) {
        let a = human_noise(p * 4.2); let b = human_noise(p * 8.7 + 11.0);
        o.fall += (a.xyz * 0.046 + b.xyz * 0.048) * even * (1.0 - lips) * (1.0 - 0.7 * nose);
        o.rough += 0.10 * a.w; o.shade += 0.07 * b.w;
    }
    // the net of fine furrows; wider meshes on the body than on the face
    let mesh = mix(0.085, 0.045, face); let net = human_seen(px, mesh * 0.8) * (1.0 - 0.7 * lips) * (1.0 - 0.6 * nose);
    if (net > 0.0) {
        let c = human_cells(p / mesh); let gap = c.next.w - c.near.w;
        let edge = 1.0 - human_ease(0.0, 0.26, gap);
        o.fall -= (c.near.xyz / max(c.near.w, 1e-3) - c.next.xyz / max(c.next.w, 1e-3)) * edge * -0.07 * net;
        o.shade *= 1.0 - 0.06 * edge * net;
    }
    let open = face * (0.55 + 0.9 * nose + 0.55 * cheeks) * (1.0 - lips) * (1.0 - 0.8 * lids);
    let cell = 0.055 - 0.013 * nose; let pores = open * human_seen(px, cell * 0.7);
    if (pores > 0.0) {
        let c = human_cells(p / cell + 31.0); let wide = 0.18 + 0.16 * c.luck + 0.1 * nose;
        let x = clamp((wide - c.near.w) / (wide * 0.75), 0.0, 1.0); let pit = x * x * (3.0 - 2.0 * x);
        o.fall += c.near.xyz / max(c.near.w, 1e-3) * (6.0 * x * (1.0 - x)) * 0.17 * pores;
        o.shade *= 1.0 - 0.30 * pit * min(pores, 1.2);
    }
    let lines = lips * human_seen(px, 0.085);
    if (lines > 0.0) {
        let w = human_noise(p * 2.5).w; let t = (p.x + 0.12 * w) / 0.085; let d = t - round(t); let x = clamp((0.15 - abs(d)) / 0.15, 0.0, 1.0);
        o.fall.x += sign(d) * 6.0 * x * (1.0 - x) * 0.13 * lines; o.shade *= 1.0 - 0.14 * x * x * lines;
    }
    return o;
}
// the normal of a surface with that relief: `gx`, `gy` are the slopes along the picture (fall · dpdx(rest), fall · dpdy(rest),
// both in the same unit as `ax`, `ay`, which are dpdx and dpdy of the place in the world)
fn human_bent(n: vec3<f32>, ax: vec3<f32>, ay: vec3<f32>, gx: f32, gy: f32) -> vec3<f32> {
    let r1 = cross(ay, n); let r2 = cross(n, ax); let det = dot(ax, r1);
    return normalize(abs(det) * n - sign(det) * (gx * r1 + gy * r2) + n * 1e-12);
}
