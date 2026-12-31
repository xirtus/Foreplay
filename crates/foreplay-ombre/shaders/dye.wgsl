// SPDX-License-Identifier: MPL-2.0
// The life of a parcel. Comes after flow.wgsl.
struct Parcel { at: vec3f, amount: f32, wide: vec3f, kind: u32, lean: vec3f, stir: f32 }
@group(0) @binding(3) var<storage, read_write> parcels: array<Parcel>;
@group(0) @binding(4) var<storage, read_write> after: array<Parcel>;
@group(0) @binding(5) var<storage, read_write> given: array<atomic<i32>>;
@group(0) @binding(6) var<storage, read_write> tally: array<atomic<u32>, 24>; // now, next, split, ., calls; from 8 the edges so far, from 16 the edges
@group(0) @binding(7) var<storage, read> births: array<Parcel>;
struct Mover { a: vec4f, b: vec4f, vel: vec4f, more: vec4f } // as in water.wgsl
@group(0) @binding(8) var<uniform> movers: array<Mover, 32>;

@compute @workgroup_size(64)
fn lay(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= atomicLoad(&tally[0])) { return; }
    let p = parcels[id.x]; let q = (p.at - g.origin.xyz) / g.origin.w;
    let c = vec3i(floor(q));
    if (any(c < vec3i(0)) || any(c >= vec3i(g.n.xyz))) { return; }
    let r = q - floor(q) - 0.5;
    var qw = array<vec3f, 3>(0.5 * (0.5 - r) * (0.5 - r), 0.75 - r * r, 0.5 * (0.5 + r) * (0.5 + r));
    let s = g.stuff[p.kind & 3u]; let much = p.amount / (g.origin.w * g.origin.w * g.origin.w) * 1048576.0;
    let luck = chance(id.x * 7u + g.births.y);
    for (var k = 0; k < 3; k++) { for (var j = 0; j < 3; j++) { for (var i = 0; i < 3; i++) {
        let w = much * qw[i].x * qw[j].y * qw[k].z;
        let to = 2u * at(clamp(c + vec3i(i, j, k) - 1, vec3i(0), vec3i(g.n.xyz) - 1));
        if (s.x != 0.0) { atomicAdd(&given[to], i32(floor(w * s.x + luck))); }
        if (s.y != 0.0) { atomicAdd(&given[to + 1u], i32(floor(w * s.y + luck))); }
    } } }
}
@compute @workgroup_size(64)
fn carry(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= atomicLoad(&tally[0])) { return; }
    var p = parcels[id.x]; let dt = g.step.x; let s = g.stuff[p.kind & 3u];
    // the strength of the small eddies here: they flare up at once and die away slowly
    let q = (p.at - g.origin.xyz) / g.origin.w; let h = g.origin.w;
    var fresh = 0.0;
    if (all(q >= vec3f(0.0)) && all(q < vec3f(g.n.xyz))) {
        let l = load[at(vec3i(q))].y;
        fresh = max(l / (g.nature.x * exp(clamp(s.y, 0.0, 9.0))) - 3.0, 0.0) * g.nature.x / (0.12 * h);
    }
    if (g.births.z > 0u) { fresh = max(fresh, 0.22 * length(jets(p.at).v)); }
    p.stir = max(max(p.stir / (1.0 + 0.4 * p.stir * dt / h), min(fresh, 2.0)), g.drift.w);
    let half_ = all_flow(p.at, p.stir);
    let f = all_flow(p.at + half_.v * (0.5 * dt), p.stir);
    p.at += (f.v + g.drift.xyz + vec3f(0.0, s.w, 0.0)) * dt;
    if (p.at.y < g.nature.z) { p.at.y = g.nature.z; }
    // nothing gets into a body
    for (var i = 0u; i < g.more.x; i++) {
        let m = movers[i];
        if (m.more.y < 0.5) { continue; }
        let ab = m.b.xyz - m.a.xyz; let t = clamp(dot(p.at - m.a.xyz, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
        let out = p.at - m.a.xyz - ab * t; let d = length(out); let r = mix(m.a.w, m.b.w, t);
        if (d < r) { p.at += out / max(d, 1e-9) * (r - d); }
    }
    // the way a small ball there is deformed over the step
    let a = f.m * dt; let id3 = mat3x3f(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    var e = id3 + a + (a * a) * 0.5;
    e = e * (1.0 / pow(max(determinant(e), 0.05), 1.0 / 3.0));
    let c = mat3x3f(p.wide.x, p.lean.x, p.lean.y, p.lean.x, p.wide.y, p.lean.z, p.lean.y, p.lean.z, p.wide.z);
    let d = e * c * transpose(e);
    p.wide = vec3f(d[0].x, d[1].y, d[2].z) + 2.0 * s.z * dt; p.lean = vec3f(d[0].y, d[0].z, d[1].z);
    parcels[id.x] = p;
}
fn times(p: Parcel, v: vec3f) -> vec3f {
    return vec3f(p.wide.x * v.x + p.lean.x * v.y + p.lean.y * v.z, p.lean.x * v.x + p.wide.y * v.y + p.lean.z * v.z, p.lean.y * v.x + p.lean.z * v.y + p.wide.z * v.z);
}
fn mark(x: vec3f) {
    let q = bitcast<vec3u>(vec3i(clamp((x - g.origin.xyz) / g.origin.w * 64.0, vec3f(-1e9), vec3f(1e9)))) ^ vec3u(0x80000000u);
    for (var a = 0u; a < 3u; a++) { atomicMin(&tally[8u + a], q[a]); atomicMax(&tally[11u + a], q[a]); }
}
// One picture's housekeeping: long parcels become two, and of many faint ones a few stay for all.
@compute @workgroup_size(64)
fn tidy(@builtin(global_invocation_id) id: vec3u) {
    let many = atomicLoad(&tally[0]);
    if (id.x >= many) { return; }
    var p = parcels[id.x]; let seed = id.x * 3u + g.births.y;
    let det = p.wide.x * (p.wide.y * p.wide.z - p.lean.z * p.lean.z) - p.lean.x * (p.lean.x * p.wide.z - p.lean.z * p.lean.y) + p.lean.y * (p.lean.x * p.lean.z - p.wide.y * p.lean.y);
    let deep = p.amount * g.show[p.kind & 3u] / (6.2832 * pow(max(det, 1e-36), 1.0 / 3.0));
    if (!(p.amount > 0.0)) { return; }
    if (g.step.w > 0.0) {
        let stays = deep / g.step.w;
        if (stays < 1.0) {
            if (chance(seed) > stays) { return; }
            p.amount /= max(stays, 1e-6);
        }
    }
    // where thousands share a cell, some speak for the rest
    let own = g.stuff[p.kind & 3u].x; let c0 = vec3i(floor((p.at - g.origin.xyz) / g.origin.w));
    if (own != 0.0 && all(c0 >= vec3i(0)) && all(c0 < vec3i(g.n.xyz))) {
        let share = abs(load[at(c0)].x / (g.nature.y * own)) * g.origin.w * g.origin.w * g.origin.w / f32(g.births.w);
        if (p.amount < share) {
            if (chance(seed + 1u) * share > p.amount) { return; }
            p.amount = share;
        }
    }
    var v = vec3f(1.0, 0.0, 0.0);
    if (p.wide.y > p.wide.x && p.wide.y > p.wide.z) { v = vec3f(0.0, 1.0, 0.0); } else if (p.wide.z > p.wide.x) { v = vec3f(0.0, 0.0, 1.0); }
    var l = 0.0;
    for (var i = 0; i < 7; i++) { let t = times(p, v); l = length(t); v = t / max(l, 1e-30); }
    // more than one split at once when it was pulled out fast
    var pieces = 1u; let most = g.step.z * g.step.z;
    if (l > most) { pieces = 2u; }
    if (l > most * 4.0) { pieces = 4u; }
    if (pieces > 1u) {
        let room = g.n.w - min(many + g.births.x, g.n.w);
        if (atomicAdd(&tally[2], pieces - 1u) + pieces - 1u >= room) { pieces = 1u; }
    }
    if (pieces > 1u) {
        // s offsets and what is left of the length, as shares of it
        let sigma = sqrt(l); let step_ = select(0.45, 0.225, pieces == 4u) * 2.0; let left = select(0.36, 0.11, pieces == 4u);
        let cut = v * v * (l * (1.0 - left)); let cross_ = vec3f(v.x * v.y, v.x * v.z, v.y * v.z) * (l * (1.0 - left));
        p.wide -= cut; p.lean -= cross_; p.amount /= f32(pieces);
        let first = p.at - v * (sigma * step_ * 0.5 * f32(pieces - 1u));
        for (var k = 1u; k < pieces; k++) {
            var c = p; c.kind = (p.kind & 3u) | (dice(p.kind + k * 77u + seed) << 2u); c.at = first + v * (sigma * step_ * f32(k));
            let to = atomicAdd(&tally[1], 1u);
            if (to < g.n.w) { after[to] = c; }
        }
        p.at = first;
    }
    p.wide = max(p.wide, vec3f(g.nature.w)); mark(p.at);
    let to = atomicAdd(&tally[1], 1u);
    if (to < g.n.w) { after[to] = p; }
}
@compute @workgroup_size(64)
fn bear(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= g.births.x) { return; }
    let to = atomicAdd(&tally[1], 1u);
    if (to < g.n.w) { after[to] = births[id.x]; mark(births[id.x].at); }
}
@compute @workgroup_size(1)
fn tell() {
    let many = min(atomicLoad(&tally[1]), g.n.w);
    atomicStore(&tally[0], many); atomicStore(&tally[1], 0u); atomicStore(&tally[2], 0u);
    atomicStore(&tally[4], (many + 63u) / 64u); atomicStore(&tally[5], 1u); atomicStore(&tally[6], 1u);
    for (var a = 0u; a < 6u; a++) {
        atomicStore(&tally[16u + a], atomicLoad(&tally[8u + a]));
        atomicStore(&tally[8u + a], select(0u, 0xffffffffu, a < 3u));
    }
}
