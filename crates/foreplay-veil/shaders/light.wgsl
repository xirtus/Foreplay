// SPDX-License-Identifier: MPL-2.0
// Light inside a box of gas, worked out before it is drawn: which blocks hold anything, where the
// fire is, and how much sun, sky and fire light reaches every fourth cell.

@group(0) @binding(0) var<uniform> s: Shot;
@group(0) @binding(1) var lin: sampler;
@group(0) @binding(2) var gas: texture_3d<f32>;
@group(0) @binding(3) var<storage, read_write> lamps: array<Lamp>;
@group(0) @binding(4) var<storage, read_write> lamp_count: atomic<u32>;
@group(0) @binding(5) var full_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var sun_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(7) var fire_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(8) var full: texture_3d<f32>;
const MOST_LAMPS = 256u;

/// Thickest smoke and hottest gas in a block of 8 x 8 x 8 cells and two cells around it, which is
/// as far as the added detail reaches. Every look takes the average of 2 x 2 x 2 cells.
@compute @workgroup_size(4, 4, 4)
fn fullness(@builtin(global_invocation_id) id: vec3u) {
    if (any(id >= textureDimensions(full_out))) { return; }
    let n_cells = max(vec3f(s.n.xyz), vec3f(1.0));
    var m = vec2f(0.0);
    for (var k = 0u; k < 216u; k++) {
        let o = vec3f(vec3u(k % 6u, (k / 6u) % 6u, k / 36u)) * 2.0 - 1.0;
        let q = textureSampleLevel(gas, lin, (vec3f(id * 8u) + o) / n_cells, 0.0);
        let t = thick(q, s.soot.w, s.dust.w);
        m = max(m, vec2f(t.x + t.y + young(q), q.x));
    }
    textureStore(full_out, id, vec4f(m, 0.0, 0.0));
}

/// One lamp for every burning block.
@compute @workgroup_size(4, 4, 4)
fn gather(@builtin(global_invocation_id) id: vec3u) {
    if (any(id >= textureDimensions(full))) { return; }
    let m = textureLoad(full, vec3i(id), 0).xy;
    if (m.y < 0.5 || m.x < 1e-3) { return; }
    let n_cells = max(vec3f(s.n.xyz), vec3f(1.0));
    var mid = vec3f(0.0); var sum = vec3f(0.0); var weight = 0.0; var stop = 0.0;
    for (var k = 0u; k < 64u; k++) {
        let o = vec3u(k & 3u, (k >> 2u) & 3u, k >> 4u) * 2u;
        let q = textureSampleLevel(gas, lin, (vec3f(id * 8u + o) + 1.0) / n_cells, 0.0);
        let t = thick(q, s.soot.w, s.dust.w);
        let a = t.x * (1.0 - s.soot.x) + young(q);
        let e = glowing(q.x + T0, s.fire.y) * a;
        sum += e; mid += (vec3f(id * 8u + o) + 1.0) * e.x; weight += e.x;
        stop += t.x + t.y;
    }
    let h = max(s.origin.w, 1e-4);
    // a thick block only shines from its skin
    let through = stop / 64.0 * 8.0 * h;
    let out = (1.0 - exp(-through)) / max(through, 1e-3);
    let power = sum * s.fire.x * out * 8.0 * h * h * h;
    if (power.x < 1e-3) { return; }
    let i = atomicAdd(&lamp_count, 1u);
    if (i < MOST_LAMPS) { lamps[i] = Lamp(vec4f(s.origin.xyz + mid / max(weight, 1e-6) * h, 4.0 * h), vec4f(power, 0.0)); }
}

fn tau(q: vec4f) -> f32 { let t = thick(q, s.soot.w, s.dust.w); return t.x + t.y; }
/// Smoke between `at_` (0..1 in the box) and the edge of the box.
fn way_out(at_: vec3f, dir: vec3f, first: f32) -> f32 {
    let n_cells = max(vec3f(s.n.xyz), vec3f(1.0));
    let size = n_cells * max(s.origin.w, 1e-4);
    let full_dim = vec3f(textureDimensions(full));
    var sum = 0.0;
    var step = first;
    var t = step * 0.5;
    for (var i = 0; i < 40; i++) {
        let u = at_ + dir * t / size;
        if (any(u < vec3f(0.0)) || any(u > vec3f(1.0))) { break; }
        let block = clamp(floor(u * n_cells / 8.0), vec3f(0.0), full_dim - 1.0);
        if (textureLoad(full, vec3i(block), 0).x > 0.0) { sum += tau(textureSampleLevel(gas, lin, u, 0.0)) * step; }
        t += step * 0.5;
        step *= 1.09;
        t += step * 0.5;
        if (sum > 40.0) { break; }
    }
    return sum;
}

@compute @workgroup_size(4, 4, 4)
fn lights(@builtin(global_invocation_id) id: vec3u) {
    let n = textureDimensions(sun_out);
    if (any(id >= n)) { return; }
    let u = (vec3f(id) + 0.5) / vec3f(n);
    let h = s.origin.w;
    let here = s.origin.xyz + u * vec3f(s.n.xyz) * h;
    let sun = way_out(u, s.sun.xyz, h * 2.0);
    // light from above comes in slanting, too
    var up = exp(-0.3 * way_out(u, vec3f(0.0, 1.0, 0.0), h * 4.0));
    up += exp(-0.3 * way_out(u, vec3f(0.8, 0.6, 0.0), h * 4.0)) + exp(-0.3 * way_out(u, vec3f(-0.8, 0.6, 0.0), h * 4.0));
    up += exp(-0.3 * way_out(u, vec3f(0.0, 0.6, 0.8), h * 4.0)) + exp(-0.3 * way_out(u, vec3f(0.0, 0.6, -0.8), h * 4.0));
    // what gets through, not what is in the way: only that may be blended between cells
    textureStore(sun_out, id, vec4f(exp(-sun), up / 5.0, exp(-sun * 0.32), exp(-sun * 0.09)));

    var light = vec3f(0.0);
    let many = min(atomicLoad(&lamp_count), MOST_LAMPS);
    for (var i = 0u; i < many; i++) {
        let lamp = lamps[i];
        let d = lamp.at.xyz - here;
        let r2 = dot(d, d);
        let e = lamp.colour.xyz / (r2 + lamp.at.w * lamp.at.w);
        if (e.x < 2e-4 * s.fire.x) { continue; }
        // a few looks along the way; the light spreads inside the smoke, so it reaches further
        var stop = 0.0;
        for (var k = 0; k < 5; k++) {
            stop += tau(textureSampleLevel(gas, lin, (here + d * (f32(k) + 0.5) * 0.2 - s.origin.xyz) / (vec3f(s.n.xyz) * h), 0.0));
        }
        light += e * exp(-min(stop * 0.2 * sqrt(r2) * 0.22, 30.0));
    }
    textureStore(fire_out, id, vec4f(light, 0.0));
}
