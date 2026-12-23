// SPDX-License-Identifier: MPL-2.0
// Hot gas around a burning building, on a regular grid. Burning things give off fuel gas; it burns
// where it finds air, heats up, rises, drags the air along and leaves soot. Rooms run out of air,
// so their gas burns when it comes out of the windows. Building axes: metres, Z up.

struct Grid {
    lo: vec4f,          // w = cell size
    n: vec4u,           // w = step number
    wind: vec4f,        // w = time step
    sun: vec4f,         // towards the sun; w = strength of the relaxation
    coarse: vec4u,      // blocks of BLOCK cells; w = red or black cells
};
const BLOCK = 8u;
@group(0) @binding(0) var<uniform> g: Grid;
@group(0) @binding(1) var<storage, read> solid: array<u32>;
@group(0) @binding(2) var<storage, read> fuel: array<f32>;          // MJ per cubic metre and second
@group(0) @binding(3) var<storage, read_write> p: array<f32>;
@group(0) @binding(4) var<storage, read_write> div: array<f32>;
@group(0) @binding(5) var<storage, read_write> curl: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> blocks: array<vec4f>;  // centre of light, power
@group(0) @binding(7) var lin: sampler;
@group(0) @binding(8) var glow_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(9) var sun_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(0) var vel_in: texture_3d<f32>;
@group(1) @binding(1) var vel_out: texture_storage_3d<rgba16float, write>;
// x heat in 1000 K above the air, y soot, z fuel gas in MJ per cubic metre, w share of the oxygen used up
@group(2) @binding(0) var gas_in: texture_3d<f32>;
@group(2) @binding(1) var gas_out: texture_storage_3d<rgba16float, write>;

fn at(c: vec3i) -> u32 { return u32(c.x) + g.n.x * (u32(c.y) + g.n.y * u32(c.z)); }
fn within(c: vec3i) -> bool { return all(c >= vec3i(0)) && all(c < vec3i(g.n.xyz)); }
/// 1 behind walls and under the ground, 0 in the open.
fn wall(c: vec3i) -> bool {
    if (c.z < 0) { return true; }
    return within(c) && solid[at(c)] != 0u;
}
fn vel(c: vec3i) -> vec3f {
    if (wall(c)) { return vec3f(0.0); }
    return textureLoad(vel_in, clamp(c, vec3i(0), vec3i(g.n.xyz) - 1), 0).xyz;
}
/// How much burns in a second, MJ per cubic metre.
fn burning(q: vec4f) -> f32 { return q.z * max(1.0 - q.w, 0.0) * 12.0; }

fn hash3(c: vec3u) -> vec3f {
    var v = c * vec3u(1664525u, 1013904223u, 2654435761u) + vec3u(1u, 7u, 13u);
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> vec3u(16u);
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return vec3f(v & vec3u(0xffffu)) / 65535.0 * 2.0 - 1.0;
}

@compute @workgroup_size(8, 8, 4)
fn curls(@builtin(global_invocation_id) id: vec3u) {
    if (any(id >= g.n.xyz)) { return; }
    let c = vec3i(id);
    let k = 0.5 / g.lo.w;
    let x = vel(c + vec3i(1, 0, 0)) - vel(c - vec3i(1, 0, 0));
    let y = vel(c + vec3i(0, 1, 0)) - vel(c - vec3i(0, 1, 0));
    let z = vel(c + vec3i(0, 0, 1)) - vel(c - vec3i(0, 0, 1));
    let w = vec3f(y.z - z.y, z.x - x.z, x.y - y.x) * k;
    curl[at(c)] = vec4f(w, length(w));
}
fn spin(c: vec3i) -> f32 { return curl[at(clamp(c, vec3i(0), vec3i(g.n.xyz) - 1))].w; }

@compute @workgroup_size(8, 8, 4)
fn advect(@builtin(global_invocation_id) id: vec3u) {
    if (any(id >= g.n.xyz)) { return; }
    let c = vec3i(id);
    if (wall(c)) {
        textureStore(vel_out, c, vec4f(0.0));
        textureStore(gas_out, c, vec4f(0.0));
        return;
    }
    let dt = g.wind.w;
    let n = vec3f(g.n.xyz);
    let here = vec3f(c) + 0.5;
    let k = dt / g.lo.w;
    let half_way = here - vel(c) * k * 0.5;
    let from_ = here - textureSampleLevel(vel_in, lin, half_way / n, 0.0).xyz * k;
    // only the air between the walls counts, or every board would drink heat and soot
    let old = textureSampleLevel(vel_in, lin, from_ / n, 0.0);
    let air = 1.0 / max(old.w, 0.12);
    var v = old.xyz * min(air, 1.6);
    var q = textureSampleLevel(gas_in, lin, from_ / n, 0.0) * air;
    // fire
    q.z += fuel[at(c)] * dt;
    let b = min(burning(q) * dt, min(q.z, (1.0 - q.w) * 1.5));
    q.z -= b;
    q.x += b * 1.25;
    q.w += b / 1.5;
    // bad air makes the most soot
    q.y = min(q.y + b * (0.30 + 1.3 * q.w * q.w) + q.z * 0.05 * dt, 4.0);
    q.x = min(q.x * exp(-dt * (0.25 + 1.3 * q.x * q.x * q.x)), 1.6);
    q.y *= exp(-dt * 0.05);
    q.w *= exp(-dt * 0.12);
    // hot gas is light
    v.z += dt * 12.0 * (q.x / (q.x + 0.293) - 0.006 * min(q.y, 6.0));
    // small eddies that the grid would smear out
    let e = vec3f(spin(c + vec3i(1, 0, 0)) - spin(c - vec3i(1, 0, 0)), spin(c + vec3i(0, 1, 0)) - spin(c - vec3i(0, 1, 0)), spin(c + vec3i(0, 0, 1)) - spin(c - vec3i(0, 0, 1)));
    v += cross(e / (length(e) + 1e-3), curl[at(c)].xyz) * (g.lo.w * dt * 2.6 * clamp(q.x * 3.0 + q.y, 0.0, 1.0));
    v += hash3(vec3u(c / 3) + vec3u(0u, 0u, (g.n.w / 5u) * 977u)) * (dt * 7.0 * clamp(q.x * 1.6, 0.0, 1.0));
    // the wind comes in from the sides
    if (g.n.w <= 1u) { q = vec4f(0.0); }
    let edge = min(vec3f(c), n - 1.0 - vec3f(c));
    let near = 1.0 - smoothstep(0.0, 4.0, min(edge.x, edge.y));
    let high = clamp(here.z * g.lo.w / 9.0, 0.15, 1.3);
    v = mix(v, vec3f(g.wind.xy * high, v.z), max(near, 0.0) * 0.5);
    v += (vec3f(g.wind.xy * high, 0.0) - vec3f(v.xy, 0.0)) * dt * 0.06;
    let top = f32(edge.z < 1.0 && c.z > 2);
    v *= exp(-dt * 0.05);
    let speed = length(v);
    v *= min(1.0, 9.0 / max(speed, 1e-3));
    if (near > 0.99 || top > 0.0) { q *= 0.6; }
    textureStore(vel_out, c, vec4f(v, 1.0));
    textureStore(gas_out, c, q);
}

/// Runs with the new velocity and the new gas as input.
@compute @workgroup_size(8, 8, 4)
fn diverge(@builtin(global_invocation_id) id: vec3u) {
    if (any(id >= g.n.xyz)) { return; }
    let c = vec3i(id);
    let i = at(c);
    if (wall(c)) { div[i] = 0.0; p[i] = 0.0; return; }
    let x = vel(c + vec3i(1, 0, 0)).x - vel(c - vec3i(1, 0, 0)).x;
    let y = vel(c + vec3i(0, 1, 0)).y - vel(c - vec3i(0, 1, 0)).y;
    let z = vel(c + vec3i(0, 0, 1)).z - vel(c - vec3i(0, 0, 1)).z;
    // burning gas swells
    let q = textureLoad(gas_in, c, 0);
    let swell = burning(q) * 0.62 / (q.x + 0.293) * 0.05;
    div[i] = (x + y + z) * 0.5 * g.lo.w - swell * g.lo.w * g.lo.w;
}

fn side(c: vec3i, own: f32) -> f32 {
    if (wall(c)) { return own; }
    if (!within(c)) { return 0.0; }
    return p[at(c)];
}
@compute @workgroup_size(8, 8, 4)
fn relax(@builtin(global_invocation_id) id: vec3u) {
    // every second cell along x, red ones first
    let x = id.x * 2u + ((id.y + id.z + g.coarse.w) & 1u);
    if (x >= g.n.x || id.y >= g.n.y || id.z >= g.n.z) { return; }
    let c = vec3i(vec3u(x, id.yz));
    if (wall(c)) { return; }
    let i = at(c);
    let own = p[i];
    let sum = side(c + vec3i(1, 0, 0), own) + side(c - vec3i(1, 0, 0), own) + side(c + vec3i(0, 1, 0), own)
        + side(c - vec3i(0, 1, 0), own) + side(c + vec3i(0, 0, 1), own) + side(c - vec3i(0, 0, 1), own);
    p[i] = own + ((sum - div[i]) / 6.0 - own) * g.sun.w;
}

@compute @workgroup_size(8, 8, 4)
fn project(@builtin(global_invocation_id) id: vec3u) {
    if (any(id >= g.n.xyz)) { return; }
    let c = vec3i(id);
    if (wall(c)) { textureStore(vel_out, c, vec4f(0.0)); return; }
    let own = p[at(c)];
    let k = 0.5 / g.lo.w;
    var v = vel(c);
    v -= vec3f(side(c + vec3i(1, 0, 0), own) - side(c - vec3i(1, 0, 0), own), side(c + vec3i(0, 1, 0), own) - side(c - vec3i(0, 1, 0), own), side(c + vec3i(0, 0, 1), own) - side(c - vec3i(0, 0, 1), own)) * k;
    if (wall(c + vec3i(1, 0, 0))) { v.x = min(v.x, 0.0); }
    if (wall(c - vec3i(1, 0, 0))) { v.x = max(v.x, 0.0); }
    if (wall(c + vec3i(0, 1, 0))) { v.y = min(v.y, 0.0); }
    if (wall(c - vec3i(0, 1, 0))) { v.y = max(v.y, 0.0); }
    if (wall(c + vec3i(0, 0, 1))) { v.z = min(v.z, 0.0); }
    if (wall(c - vec3i(0, 0, 1))) { v.z = max(v.z, 0.0); }
    textureStore(vel_out, c, vec4f(v, 1.0));
}

/// Light given off by a cell, in the units of the picture.
fn shine(t: f32) -> f32 { let f = smoothstep(0.24, 0.8, t); return f * f; }

@compute @workgroup_size(4, 4, 4)
fn gather(@builtin(global_invocation_id) id: vec3u) {
    if (any(id >= g.coarse.xyz)) { return; }
    var mid = vec3f(0.0);
    var sum = 0.0;
    // every second cell is enough to know how bright a block is
    for (var k = 0u; k < BLOCK * BLOCK * BLOCK / 8u; k++) {
        let o = vec3u(k % 4u, (k / 4u) % 4u, k / 16u) * 2u + ((id + g.n.w) & vec3u(1u));
        let c = id * BLOCK + o;
        if (any(c >= g.n.xyz)) { continue; }
        let e = shine(textureLoad(gas_in, vec3i(c), 0).x);
        mid += vec3f(c) * e;
        sum += e;
    }
    let i = id.x + g.coarse.x * (id.y + g.coarse.y * id.z);
    let k = 1.0 - exp(-g.wind.w * 25.0);
    let new_ = vec4f(g.lo.xyz + (mid / max(sum, 1e-5) + 0.5) * g.lo.w, sum * 8.0 * g.lo.w * g.lo.w * g.lo.w);
    blocks[i] = vec4f(mix(blocks[i].xyz, new_.xyz, select(k, 1.0, blocks[i].w < 1e-4)), mix(blocks[i].w, new_.w, k));
}

/// Fire light and sun at every fourth cell, for smoke and for walls and lawn.
@compute @workgroup_size(4, 4, 4)
fn lights(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(glow_out);
    if (any(id >= size)) { return; }
    let at_ = (vec3f(id) + 0.5) / vec3f(size) * vec3f(g.n.xyz);
    let here = g.lo.xyz + at_ * g.lo.w;
    var way = vec3f(0.0);
    var sum = 0.0;
    let many = g.coarse.x * g.coarse.y * g.coarse.z;
    for (var i = 0u; i < many; i++) {
        let b = blocks[i];
        if (b.w < 0.002) { continue; }
        let d = b.xyz - here;
        let r2 = dot(d, d);
        var open_ = 1.0;
        for (var s = 1; s < 8; s++) {
            let c = vec3i((here + d * (f32(s) / 8.0) - g.lo.xyz) / g.lo.w);
            if (within(c) && distance(vec3f(c), at_) > 2.0 && solid[at(c)] != 0u) { open_ = 0.03; break; }
        }
        // thick smoke keeps the light to itself
        var veil = 0.0;
        for (var s = 0; s < 4; s++) {
            veil += textureSampleLevel(gas_in, lin, (here + d * (f32(s) * 0.25) - g.lo.xyz) / g.lo.w / vec3f(g.n.xyz), 0.0).y;
        }
        let e = b.w * open_ * exp(-veil * 0.25 * min(sqrt(r2), 4.0) * 1.1) / (r2 + 0.8);
        sum += e;
        way += d / sqrt(r2 + 1e-3) * e;
    }
    textureStore(glow_out, vec3i(id), vec4f(way, sum));
    var soot = 0.0;
    var shade = 1.0;
    var q = here;
    for (var s = 0; s < 14; s++) {
        q += g.sun.xyz * 0.6;
        let u = (q - g.lo.xyz) / g.lo.w / vec3f(g.n.xyz);
        if (any(u < vec3f(0.0)) || any(u > vec3f(1.0))) { break; }
        soot += textureSampleLevel(gas_in, lin, u, 0.0).y * 0.6;
        if (s > 0 && wall(vec3i(u * vec3f(g.n.xyz)))) { shade *= 0.55; }
    }
    textureStore(sun_out, vec3i(id), vec4f(exp(-soot * 3.2) * shade, 0.0, 0.0, 0.0));
}
