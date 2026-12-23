// SPDX-License-Identifier: MPL-2.0
// Thousands of small sources, such as falling pieces that shed dust, added up on a grid of cells
// twice as big before the air takes them in; and the numbers of calls for the bricks at work.

struct Put {
    origin: vec4f,      // w = big cell
    n: vec4u,           // big cells; w = puffs
};
struct Puff {
    at: vec4f,          // w = radius
    vel: vec4f,         // w = dust, kg
    more: vec4f,        // heat in 1000 K times kg of air, soot in g, fuel in kg of air it can use up, kg of air it drags along
};
struct Brick { has: atomic<u32>, on: u32, sources: vec2u };
@group(0) @binding(0) var<uniform> g: Put;
@group(0) @binding(1) var<storage, read> puffs: array<Puff>;
@group(0) @binding(2) var<storage, read_write> sums: array<atomic<i32>>;   // 8 a cell
@group(0) @binding(3) var<storage, read_write> bricks: array<Brick>;

const FINE = 1e6;

@compute @workgroup_size(64)
fn put(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= g.n.w) { return; }
    let f = puffs[id.x];
    let q = (f.at.xyz - g.origin.xyz) / g.origin.w - 0.5;
    let r = clamp(f.at.w / g.origin.w, 1.0, 3.0);
    let lo = max(vec3i(ceil(q - r)), vec3i(0));
    let hi = min(vec3i(floor(q + r)), vec3i(g.n.xyz) - 1);
    // the weights are made to add up to one, so no dust is lost
    var sum = 0.0;
    for (var z = lo.z; z <= hi.z; z++) { for (var y = lo.y; y <= hi.y; y++) { for (var x = lo.x; x <= hi.x; x++) {
        let d = distance(vec3f(vec3i(x, y, z)), q) / r;
        sum += max(1.0 - d * d, 0.0);
    } } }
    if (sum <= 0.0) { return; }
    let air = 1.2 * g.origin.w * g.origin.w * g.origin.w;
    for (var z = lo.z; z <= hi.z; z++) { for (var y = lo.y; y <= hi.y; y++) { for (var x = lo.x; x <= hi.x; x++) {
        let c = vec3u(vec3i(x, y, z));
        let d = distance(vec3f(c), q) / r;
        let w = max(1.0 - d * d, 0.0) / (sum * air) * FINE;
        if (w <= 0.0) { continue; }
        let i = (c.x + g.n.x * (c.y + g.n.y * c.z)) * 8u;
        // a fortieth, so that thousands of pieces in one cell still fit the whole numbers
        let load = f.more.w * 0.025 * w;
        atomicAdd(&sums[i], i32(f.vel.w * w));
        atomicAdd(&sums[i + 1u], i32(f.more.x * w * 0.1));
        atomicAdd(&sums[i + 2u], i32(f.more.y * w * 0.1));
        atomicAdd(&sums[i + 3u], i32(f.more.z * w));
        atomicAdd(&sums[i + 4u], i32(f.vel.x * load * 0.1));
        atomicAdd(&sums[i + 5u], i32(f.vel.y * load * 0.1));
        atomicAdd(&sums[i + 6u], i32(f.vel.z * load * 0.1));
        atomicAdd(&sums[i + 7u], i32(load));
        let b = c / 4u; let m = g.n.xyz / 4u;
        atomicStore(&bricks[b.x + m.x * (b.y + m.y * b.z)].has, 1u);
    } } }
}

@group(1) @binding(0) var<storage, read> lists: array<u32>;
@group(1) @binding(1) var<storage, read_write> args: array<u32>;
@compute @workgroup_size(1)
fn count() {
    args[0] = lists[0] * 2u; args[1] = 1u; args[2] = 1u;
    args[4] = lists[1] * 2u; args[5] = 1u; args[6] = 1u;
}
