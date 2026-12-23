// SPDX-License-Identifier: MPL-2.0
// Moving blobs of wind and the blocks they go round: the twin of blow.rs. Join after wind.wgsl,
// bind `Puff`s and `Block`s as read-only storage and hand their numbers to blow_at.
struct Puff {
    at: vec3f, front: f32,
    size: vec3f, out: f32,
    turn: vec4f,
    push: vec3f, lift: f32,
    spin: vec3f, shell: f32,
    thick: f32, reach: f32, age: f32, life: f32,
}
struct Block { at: vec3f, stops: f32, half: vec3f, pad: f32, turn: vec4f }

fn blow_turn(q: vec4f, v: vec3f) -> vec3f { return v + 2. * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
fn blow_back(q: vec4f, v: vec3f) -> vec3f { return blow_turn(vec4f(-q.xyz, q.w), v); }

fn puff_at(f: Puff, p: vec3f) -> vec3f {
    let d = p - f.at; let far = length(d); let heard = clamp((f.reach - far) * .5 + 1., 0., 1.); if (heard <= 0.) { return vec3f(0.); }
    if (f.shell > 0.) {
        let e = (far - f.shell) / max(f.thick, 1e-3); if (abs(e) > 4.) { return vec3f(0.); }
        let w = exp(-.5 * e * e) * heard; return (f.push + d / max(far, 1e-4) * f.out) * w;
    }
    let q = blow_back(f.turn, d) / f.size; let r2 = dot(q, q); if (r2 > 18.) { return vec3f(0.); }
    let w = exp(-.5 * r2) * heard; var v = f.push * w;
    let s = length(f.spin); var axis = vec3f(0., 1., 0.); if (s > 1e-6) { axis = f.spin / s; }
    v += axis * f.lift * w;
    if (s > 1e-6 || f.out != 0.) {
        // strongest at one radius: 1.6487 = sqrt(e)
        let side = d - axis * dot(d, axis); let r = blow_turn(f.turn, q); let round = r - axis * dot(r, axis); let n = length(side);
        if (n > 1e-5) { let k = length(round) * w * 1.6487213 / n; v += cross(axis, side) * s * k; if (s > 1e-6) { v += side * f.out * k; } }
        if (s <= 1e-6 && far > 1e-5) { v += d / far * f.out * sqrt(r2) * w * 1.6487213; }
    }
    return v;
}

// what a block does to the wind `v` at `p`: nothing goes through, the sides speed up, behind it is calm
fn block_wind(b: Block, p: vec3f, v: vec3f) -> vec3f {
    let q = blow_back(b.turn, p - b.at); let u = blow_back(b.turn, v); let e = abs(q) - b.half; let o = max(e, vec3f(0.)); let far = length(o);
    let near = min(b.half.x, min(b.half.y, b.half.z)); let wide = max(b.half.x, max(b.half.y, b.half.z));
    var n = vec3f(0.); var d = far; if (far > 1e-5) { n = o / far * sign(q); } else {
        d = max(e.x, max(e.y, e.z)); if (d == e.x) { n = vec3f(sign(q.x), 0., 0.); } else if (d == e.y) { n = vec3f(0., sign(q.y), 0.); } else { n = vec3f(0., 0., sign(q.z)); }
    }
    let k = exp(-max(d, 0.) / (.6 * near + .15)) * b.stops; var w = u - n * dot(u, n) * k; w *= 1. + .35 * k * (1. - abs(dot(n, u)) / max(length(u), 1e-4));
    if (d < 0.) { w *= 1. - b.stops; }
    // the calm behind: as wide as the block, some eight of its half heights long
    let s = length(u); if (s > 1e-4) {
        let a = u / s; let x = dot(q, a); let long = dot(b.half, abs(a)); let c = q - a * x; let h = sqrt(max(dot(b.half, b.half) - long * long, near * near)) * .8;
        let after = x - long * .6; if (after > 0.) { w *= 1. - .78 * b.stops * exp(-after / (5. * min(h, wide))) * exp(-dot(c, c) / (h * h)); }
    }
    return blow_turn(b.turn, w);
}
