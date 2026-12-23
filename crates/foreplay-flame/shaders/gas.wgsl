// SPDX-License-Identifier: MPL-2.0
// Moving, burning, dusty air on a staggered grid. Y up, metres, seconds.
//
// Only 8 x 8 x 8 bricks that hold something, and their neighbours, are worked on. Velocities sit on
// the lower faces of a cell and are kept as the difference from the wind, so still air is zero.
//
// gas: x heat, 1000 K above the outside air; y soot, g per kg of gas; z fuel vapour, 1 = burns all
//      the oxygen of the same mass of air; w dust, kg per kg of gas.
// vel.w: share of the oxygen used up.

struct Params {
    origin: vec4f,      // w = cell size
    n: vec4u,           // w = step number
    wind: vec4f,        // x, z in m/s; y = height where it is reached; w = time step
    burn: vec4f,        // rate 1/s, soot g/kg, soot burning off 1/s, heat of a full burn in 1000 K
    cool: vec4f,        // by radiation, by mixing, gravity, drag
    stir: vec4f,        // swirl keeping, stirring, block of stirring in cells, how many blobs of wind
    level: vec4u,       // cells of this level; w = where it starts
    more: vec4u,        // where the next coarser level starts, colour, sources, 1 closed floor, 2 there are puffs
};
struct Source {
    a: vec4f,           // one end; w = radius
    b: vec4f,           // other end; w = radius there
    vel: vec4f,         // m/s; w = how fast the air takes it on, 1/s
    gas: vec4f,         // what the air there is turned into
    more: vec4f,        // how fast, 1/s; swelling, 1/s; raggedness 0..1; size of the rags in metres
    also: vec4f,        // speed away from the axis, m/s; softness of the rim 0..1; oxygen used; unused
};
struct Brick { has: atomic<u32>, on: u32, sources: vec2u };

@group(0) @binding(0) var<uniform> g: Params;
@group(0) @binding(1) var lin: sampler;
@group(0) @binding(2) var<storage, read_write> bricks: array<Brick>;
// 0 = bricks at work, 1 = bricks to wipe, then the two lists
@group(0) @binding(3) var<storage, read_write> lists: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> sources: array<Source>;
@group(0) @binding(5) var<storage, read> solid: array<u32>;
@group(0) @binding(6) var<storage, read_write> kind: array<u32>;    // 0 open air, 1 gas, 2 solid
@group(0) @binding(7) var<storage, read_write> p: array<f32>;
@group(0) @binding(8) var<storage, read_write> rhs: array<f32>;     // swelling, then divergence
@group(0) @binding(9) var<storage, read> puffs: array<i32>;          // see puffs.wgsl
@group(1) @binding(0) var vel_in: texture_3d<f32>;
@group(1) @binding(1) var gas_in: texture_3d<f32>;
@group(1) @binding(2) var vel_mid: texture_3d<f32>;
@group(1) @binding(3) var gas_mid: texture_3d<f32>;
@group(1) @binding(4) var vel_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(5) var gas_out: texture_storage_3d<rgba16float, write>;

const B = 8u;
const T0 = 0.293;       // outside air, 1000 K
const AIR = 1.2;

fn bricks_n() -> vec3u { return g.n.xyz / B; }
fn brick_id(b: vec3u) -> u32 { let m = bricks_n(); return b.x + m.x * (b.y + m.y * b.z); }
fn brick_of(i: u32) -> vec3u { let m = bricks_n(); return vec3u(i % m.x, (i / m.x) % m.y, i / (m.x * m.y)); }
fn at(c: vec3u) -> u32 { return c.x + g.n.x * (c.y + g.n.y * c.z); }
fn within(c: vec3i) -> bool { return all(c >= vec3i(0)) && all(c < vec3i(g.n.xyz)); }
fn wall(c: vec3i) -> bool {
    if (c.y < 0) { return (g.more.w & 1u) != 0u; }
    if (!within(c)) { return false; }
    let i = at(vec3u(c));
    return ((solid[i >> 5u] >> (i & 31u)) & 1u) != 0u;
}
fn wind_at(y: f32) -> vec3f {
    let h = max(y * g.origin.w, 0.0) / max(g.wind.y, 0.1);
    return vec3f(g.wind.x, 0.0, g.wind.z) * clamp(pow(h, 0.2), 0.0, 1.4);
}
/// Speed of the air at `q`, counted in cells, wind included.
fn flow(q: vec3f) -> vec3f {
    let s = vec3f(g.n.xyz);
    return vec3f(
        textureSampleLevel(vel_in, lin, (q + vec3f(0.5, 0.0, 0.0)) / s, 0.0).x,
        textureSampleLevel(vel_in, lin, (q + vec3f(0.0, 0.5, 0.0)) / s, 0.0).y,
        textureSampleLevel(vel_in, lin, (q + vec3f(0.0, 0.0, 0.5)) / s, 0.0).z) + wind_at(q.y);
}
/// Where the air at `q` was `k` (time step over cell size) ago.
fn trace(q: vec3f, k: f32) -> vec3f { return q - flow(q - flow(q) * (0.5 * k)) * k; }

fn hash3(c: vec3u) -> vec3f {
    var v = c * vec3u(1664525u, 1013904223u, 2654435761u) + vec3u(1u, 7u, 13u);
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> vec3u(16u);
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return vec3f(v & vec3u(0xffffu)) / 65535.0;
}
fn noise(q: vec3f) -> f32 {
    let f = floor(q); let c = vec3u(vec3i(f) + vec3i(32768)); let t = fract(q); let s = t * t * (3.0 - 2.0 * t);
    let o = vec2u(0u, 1u);
    let a = mix(mix(hash3(c).x, hash3(c + o.yxx).x, s.x), mix(hash3(c + o.xyx).x, hash3(c + o.yyx).x, s.x), s.y);
    let b = mix(mix(hash3(c + o.xxy).x, hash3(c + o.yxy).x, s.x), mix(hash3(c + o.xyy).x, hash3(c + o.yyy).x, s.x), s.y);
    return mix(a, b, s.z);
}

// ------------------------------------------------------------------ which bricks work

/// Nearest point of a source's axis, and how far along (0..1).
fn on_axis(s: Source, q: vec3f) -> vec4f {
    let d = s.b.xyz - s.a.xyz;
    let t = clamp(dot(q - s.a.xyz, d) / max(dot(d, d), 1e-6), 0.0, 1.0);
    return vec4f(s.a.xyz + d * t, t);
}

@compute @workgroup_size(4, 4, 4)
fn plan(@builtin(global_invocation_id) id: vec3u) {
    let m = bricks_n();
    if (any(id >= m)) { return; }
    let i = brick_id(id);
    let size = f32(B) * g.origin.w;
    let mid = g.origin.xyz + (vec3f(id) + 0.5) * size;
    var mask = vec2u(0u);
    for (var s = 0u; s < g.more.z; s++) {
        let near = on_axis(sources[s], mid);
        let r = max(sources[s].a.w, sources[s].b.w);
        if (all(abs(near.xyz - mid) < vec3f(size * 0.5 + r * 1.3))) { mask[s >> 5u] |= 1u << (s & 31u); }
    }
    var want = any(mask != vec2u(0u));
    for (var k = 0; k < 27 && !want; k++) {
        let o = vec3i(id) + vec3i(k % 3, (k / 3) % 3, k / 9) - 1;
        if (any(o < vec3i(0)) || any(o >= vec3i(m))) { continue; }
        want = atomicLoad(&bricks[brick_id(vec3u(o))].has) != 0u;
    }
    let was = bricks[i].on & 1u;
    // the box has moved: nothing that was in it counts any more
    if ((g.more.w & 4u) != 0u) { want = false; atomicStore(&bricks[i].has, 0u); }
    bricks[i].sources = mask;
    bricks[i].on = select(0u, 1u, want) | (was << 1u);
    let many = m.x * m.y * m.z;
    if (want) { atomicStore(&lists[2u + atomicAdd(&lists[0], 1u)], i); }
    else if (was != 0u) { atomicStore(&lists[2u + many + atomicAdd(&lists[1], 1u)], i); }
}
/// The cell a call works on: two calls of 8 x 8 x 4 a brick.
fn cell_of(group: u32, local: vec3u, list: u32) -> vec3u {
    let m = bricks_n();
    let b = brick_of(atomicLoad(&lists[2u + list * m.x * m.y * m.z + (group >> 1u)]));
    return b * B + local + vec3u(0u, 0u, (group & 1u) * 4u);
}
/// What the puffs bring to a cell: dust, heat, soot, fuel; then their pull on the air.
struct Brought { gas: vec4f, vel: vec4f };
fn brought(c: vec3u) -> Brought {
    let n = vec3i(g.n.xyz / 2u);
    let q = (vec3f(c) + 0.5) * 0.5 - 0.5;
    let b = vec3i(floor(q));
    let t = q - vec3f(b);
    var r = Brought(vec4f(0.0), vec4f(0.0));
    for (var j = 0; j < 8; j++) {
        let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
        // the rim takes what would fall outside, so that nothing is lost
        let e = vec3u(clamp(b + o, vec3i(0), n - 1));
        let w3 = mix(1.0 - t, t, vec3f(o));
        let i = (e.x + u32(n.x) * (e.y + u32(n.y) * e.z)) * 8u;
        if ((puffs[i] | puffs[i + 1u] | puffs[i + 2u] | puffs[i + 3u] | puffs[i + 7u]) == 0) { continue; }
        let w = w3.x * w3.y * w3.z * 1e-6;
        r.gas += w * vec4f(f32(puffs[i]), f32(puffs[i + 1u]) * 10.0, f32(puffs[i + 2u]) * 10.0, f32(puffs[i + 3u]));
        r.vel += w * vec4f(f32(puffs[i + 4u]) * 10.0, f32(puffs[i + 5u]) * 10.0, f32(puffs[i + 6u]) * 10.0, f32(puffs[i + 7u]));
    }
    return r;
}
fn works(c: vec3i) -> bool { return within(c) && (bricks[brick_id(vec3u(c) / B)].on & 1u) != 0u; }

@compute @workgroup_size(8, 8, 4)
fn wipe(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_id) l: vec3u) {
    let c = cell_of(w.x, l, 1u);
    textureStore(vel_out, c, vec4f(0.0));
    textureStore(gas_out, c, vec4f(0.0));
    let i = at(c);
    p[i] = 0.0; rhs[i] = 0.0; kind[i] = 0u;
}
@compute @workgroup_size(8, 8, 4)
fn kinds0(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_id) l: vec3u) {
    let c = cell_of(w.x, l, 0u);
    let q = vec3i(c);
    let i = at(c);
    if (all(c % B == vec3u(0u))) { atomicStore(&bricks[brick_id(c / B)].has, 0u); }
    var k = 1u;
    let rim = vec3i(g.n.xyz) - 1;
    if (wall(q)) { k = 2u; }
    else if (any(q >= rim) || q.x == 0 || q.z == 0 || (q.y == 0 && (g.more.w & 1u) == 0u)) { k = 0u; }
    // the upper faces of a brick belong to the next one
    else if ((l.x == 7u && !works(q + vec3i(1, 0, 0))) || (l.y == 7u && !works(q + vec3i(0, 1, 0)))
        || ((c.z & 7u) == 7u && !works(q + vec3i(0, 0, 1)))) { k = 0u; }
    if (k == 1u) {
        for (var a = 0u; a < 3u; a++) {
            var o = vec3i(0); o[a] = 1;
            if (wall(q + o)) { k |= 256u << (a * 2u); }
            if (wall(q - o)) { k |= 512u << (a * 2u); }
        }
    } else { p[i] = 0.0; }
    kind[i] = k;
}

// ------------------------------------------------------------------ carrying along

@compute @workgroup_size(8, 8, 4)
fn carry(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_id) l: vec3u) {
    let c = cell_of(w.x, l, 0u);
    let k = g.wind.w / g.origin.w;
    let s = vec3f(g.n.xyz);
    let q = vec3f(c) + 0.5;
    let mid = trace(q, k);
    let x = trace(q - vec3f(0.5, 0.0, 0.0), k) + vec3f(0.5, 0.0, 0.0);
    let y = trace(q - vec3f(0.0, 0.5, 0.0), k) + vec3f(0.0, 0.5, 0.0);
    let z = trace(q - vec3f(0.0, 0.0, 0.5), k) + vec3f(0.0, 0.0, 0.5);
    textureStore(vel_out, c, vec4f(
        textureSampleLevel(vel_in, lin, x / s, 0.0).x,
        textureSampleLevel(vel_in, lin, y / s, 0.0).y,
        textureSampleLevel(vel_in, lin, z / s, 0.0).z,
        textureSampleLevel(vel_in, lin, mid / s, 0.0).w));
    textureStore(gas_out, c, textureSampleLevel(gas_in, lin, mid / s, 0.0));
}

struct Range { lo: vec4f, hi: vec4f };
fn range(t: texture_3d<f32>, q: vec3f) -> Range {
    let top = vec3i(g.n.xyz) - 1;
    let c = vec3i(floor(q - 0.5));
    var r = Range(vec4f(1e9), vec4f(-1e9));
    for (var i = 0; i < 8; i++) {
        let v = textureLoad(t, clamp(c + vec3i(i & 1, (i >> 1) & 1, i >> 2), vec3i(0), top), 0);
        r.lo = min(r.lo, v); r.hi = max(r.hi, v);
    }
    return r;
}

/// Takes back what `carry` blurred, then burns, cools, and lets the sources in.
/// Blobs of wind lie behind the sources in the same buffer: both take 96 bytes, and the card may
/// refuse a ninth buffer.
fn blob(i: u32) -> Puff {
    let s = sources[64u + i];
    return Puff(s.a.xyz, s.a.w, s.b.xyz, s.b.w, s.vel, s.gas.xyz, s.gas.w, s.more.xyz, s.more.w, s.also.x, s.also.y, s.also.z, s.also.w);
}
/// Takes the air along with the engine's wind. It only ever hurries it: gas that is already faster
/// that way, such as the jet that made the gust, is left alone.
fn hurried(v: vec3f, u: vec3f, share: f32) -> vec3f {
    let s = length(u);
    if (s < 1e-3) { return v; }
    return v + u / s * max(s - dot(v, u) / s, 0.0) * share;
}
fn blown(at_: vec3f, v: vec3f, dt: f32) -> vec3f {
    var wind = vec3f(0.0); var front = vec3f(0.0);
    for (var i = 0u; i < u32(g.stir.w); i++) {
        let f = blob(i);
        let u = puff_at(f, at_);
        if (f.front > 0.5) { front += u; } else { wind += u; }
    }
    // a front has gone by within a step or two, so it has to take hold at once
    return hurried(hurried(v, wind, 1.0 - exp(-12.0 * dt)), front, 1.0 - exp(-60.0 * dt));
}

@compute @workgroup_size(8, 8, 4)
fn sharpen(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_id) l: vec3u) {
    let c = cell_of(w.x, l, 0u);
    let i = at(c);
    let here = vec3i(c);
    let dt = g.wind.w;
    let k = dt / g.origin.w;
    let s = vec3f(g.n.xyz);
    let q = vec3f(c) + 0.5;
    if (wall(here)) {
        // walls take on what stands in front of them, so that reading near them is not thinned
        var sum = vec4f(0.0); var many = 0.0;
        for (var a = 0u; a < 6u; a++) {
            var o = vec3i(0); o[a / 2u] = select(-1, 1, (a & 1u) == 0u);
            if (within(here + o) && !wall(here + o)) { sum += textureLoad(gas_mid, here + o, 0); many += 1.0; }
        }
        textureStore(gas_out, c, sum / max(many, 1.0));
        textureStore(vel_out, c, vec4f(-wind_at(q.y), 0.0));
        rhs[i] = 0.0;
        return;
    }
    let ox = vec3f(0.5, 0.0, 0.0); let oy = vec3f(0.0, 0.5, 0.0); let oz = vec3f(0.0, 0.0, 0.5);
    let from_ = trace(q, k);
    let to = trace(q, -k);
    let old_v = textureLoad(vel_in, here, 0);
    let old_g = textureLoad(gas_in, here, 0);
    let back = vec4f(
        textureSampleLevel(vel_mid, lin, (trace(q - ox, -k) + ox) / s, 0.0).x,
        textureSampleLevel(vel_mid, lin, (trace(q - oy, -k) + oy) / s, 0.0).y,
        textureSampleLevel(vel_mid, lin, (trace(q - oz, -k) + oz) / s, 0.0).z,
        textureSampleLevel(vel_mid, lin, to / s, 0.0).w);
    let rv = range(vel_in, from_);
    let rg = range(gas_in, from_);
    var v = clamp(textureLoad(vel_mid, here, 0) + 0.5 * (old_v - back), rv.lo, rv.hi);
    var m = clamp(textureLoad(gas_mid, here, 0) + 0.5 * (old_g - textureSampleLevel(gas_mid, lin, to / s, 0.0)), rg.lo, rg.hi);
    m = max(m, vec4f(0.0));
    var used = clamp(v.w, 0.0, 1.0);
    let before = m.x + T0;

    // fire: fuel, air and heat have to meet
    let lit = smoothstep(0.12, 0.45, m.x);
    let b = min(m.z * (1.0 - used) * (1.0 - exp(-g.burn.x * dt)) * lit, 1.0 - used);
    m.z -= b;
    used += b;
    m.x += b * g.burn.w;
    m.y += b * g.burn.y * (0.35 + 1.3 * used * used);
    // soot burns away where it is hot and there is air left
    m.y *= exp(-dt * g.burn.z * (1.0 - used) * smoothstep(0.7, 1.5, m.x));
    let hot = m.x + T0;
    m.x = m.x * exp(-dt * g.cool.y) - dt * g.cool.x * max(hot * hot * hot * hot - T0 * T0 * T0 * T0, 0.0);
    m.x = max(m.x, 0.0);
    used *= exp(-dt * 0.25);
    // heated gas takes more room, cooling gas less
    var swell = (m.x + T0 - before) / (max(dt, 1e-5) * (m.x + T0));

    if ((g.more.w & 2u) != 0u) {
        let f = brought(c);
        m += vec4f(f.gas.y, f.gas.z, f.gas.w, f.gas.x);
        if (f.vel.w > 1e-7) {
                        let pull = 1.0 - exp(-f.vel.w * 40.0); // see puffs.wgsl
            v = vec4f(mix(v.xyz, f.vel.xyz / f.vel.w - wind_at(q.y), pull), v.w);
        }
    }
    let at_ = g.origin.xyz + q * g.origin.w;
    var mask = bricks[brick_id(c / B)].sources;
    for (var h = 0u; h < 2u; h++) {
        while (mask[h] != 0u) {
            let j = firstTrailingBit(mask[h]);
            mask[h] &= mask[h] - 1u;
            let o = sources[h * 32u + j];
            let a = on_axis(o, at_);
            let r = mix(o.a.w, o.b.w, a.w);
            let away = at_ - a.xyz;
            let far = length(away) / max(r, 1e-3);
            let rag = o.more.z * (noise(at_ / max(o.more.w, 1e-3) + vec3f(f32(h * 32u + j) * 17.0, -f32(g.n.w) * dt * 1.7, 3.0)) - 0.5) * 2.0;
            let f = 1.0 - smoothstep(1.0 - o.also.y, 1.0, far + rag * 0.6);
            if (f <= 0.0) { continue; }
            let keep = exp(-o.more.x * dt * f);
            m = mix(max(m, o.gas * step(vec4f(1e-9), o.gas)), m, keep);
            used = max(used, o.also.z * (1.0 - keep));
            let want = o.vel.xyz + away / max(length(away), 1e-3) * o.also.x * far - wind_at(q.y);
            v = vec4f(mix(want, v.xyz, exp(-o.vel.w * dt * f)), v.w);
            swell += o.more.y * f;
        }
    }
    v = vec4f(blown(at_, v.xyz, dt), v.w);
    // the last trace is let go, or no brick would ever rest
    m = select(m, vec4f(0.0), m < vec4f(0.004, 0.004, 0.002, 2e-5));
    let rim = vec3f(g.n.xyz) - q;
    let edge = min(min(min(q.x, q.z), min(rim.x, rim.z)), rim.y);
    let fade = 1.0 - exp(-max(edge - 0.5, 0.0) * 0.9);
    m *= fade;
    v = vec4f(v.xyz * mix(0.8, 1.0, fade) * exp(-dt * g.cool.w), used);
    if (any(m > vec4f(0.0))) { atomicStore(&bricks[brick_id(c / B)].has, 1u); }
    rhs[i] = swell;
    textureStore(vel_out, c, v);
    textureStore(gas_out, c, m);
}

// ------------------------------------------------------------------ forces

fn vload(c: vec3i) -> vec3f { return textureLoad(vel_in, clamp(c, vec3i(0), vec3i(g.n.xyz) - 1), 0).xyz; }
fn centre(c: vec3i) -> vec3f {
    let a = vload(c);
    return 0.5 * vec3f(a.x + vload(c + vec3i(1, 0, 0)).x, a.y + vload(c + vec3i(0, 1, 0)).y, a.z + vload(c + vec3i(0, 0, 1)).z);
}
@compute @workgroup_size(8, 8, 4)
fn spin(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_id) l: vec3u) {
    let c = cell_of(w.x, l, 0u);
    let q = vec3i(c);
    let x = centre(q + vec3i(1, 0, 0)) - centre(q - vec3i(1, 0, 0));
    let y = centre(q + vec3i(0, 1, 0)) - centre(q - vec3i(0, 1, 0));
    let z = centre(q + vec3i(0, 0, 1)) - centre(q - vec3i(0, 0, 1));
    let r = vec3f(y.z - z.y, z.x - x.z, x.y - y.x) * (0.5 / g.origin.w);
    textureStore(gas_out, c, vec4f(r, length(r)));
}
fn spun(c: vec3i) -> vec4f { return textureLoad(gas_mid, clamp(c, vec3i(0), vec3i(g.n.xyz) - 1), 0); }
fn force(c: vec3i) -> vec3f {
    let m = textureLoad(gas_in, clamp(c, vec3i(0), vec3i(g.n.xyz) - 1), 0);
    // hot gas is light, dust is heavy
    var f = vec3f(0.0, g.cool.z * (m.x / (m.x + T0) - m.w / (1.0 + m.w)), 0.0);
    let there = clamp(m.x * 3.0 + m.y * 0.5 + m.w * 20.0, 0.0, 1.0);
    if (there > 0.0) {
        let e = vec3f(spun(c + vec3i(1, 0, 0)).w - spun(c - vec3i(1, 0, 0)).w,
            spun(c + vec3i(0, 1, 0)).w - spun(c - vec3i(0, 1, 0)).w, spun(c + vec3i(0, 0, 1)).w - spun(c - vec3i(0, 0, 1)).w);
        let o = spun(c);
        f += cross(e / (length(e) + 1e-4), o.xyz) * (g.stir.x * g.origin.w * there);
        let block = u32(max(g.stir.z, 1.0));
        let kick = hash3(vec3u(max(c, vec3i(0))) / block + vec3u(0u, (g.n.w / 6u) * 977u, 0u)) - 0.5;
        f += kick * (g.stir.y * (0.15 + 0.35 * m.x) * there);
    }
    return f;
}
@compute @workgroup_size(8, 8, 4)
fn push(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_id) l: vec3u) {
    let c = cell_of(w.x, l, 0u);
    let q = vec3i(c);
    let v = textureLoad(vel_in, q, 0);
    let a = force(q);
    let f = 0.5 * (a + vec3f(force(q - vec3i(1, 0, 0)).x, force(q - vec3i(0, 1, 0)).y, force(q - vec3i(0, 0, 1)).z));
    textureStore(vel_out, c, vec4f(still(q, v.xyz + f * g.wind.w), v.w));
}
/// No air goes through a wall.
fn still(c: vec3i, v: vec3f) -> vec3f {
    let own = wall(c);
    let w = -wind_at(f32(c.y) + 0.5);
    return select(v, w, vec3<bool>(own || wall(c - vec3i(1, 0, 0)), own || wall(c - vec3i(0, 1, 0)), own || wall(c - vec3i(0, 0, 1))));
}

// ------------------------------------------------------------------ pressure

fn leak(c: vec3u) -> f32 {
    let q = vec3i(c);
    let a = vload(q);
    return vload(q + vec3i(1, 0, 0)).x - a.x + vload(q + vec3i(0, 1, 0)).y - a.y + vload(q + vec3i(0, 0, 1)).z - a.z;
}
@compute @workgroup_size(8, 8, 4)
fn diverge(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_id) l: vec3u) {
    let c = cell_of(w.x, l, 0u);
    let i = at(c);
    rhs[i] = select(0.0, leak(c) - rhs[i] * g.origin.w, (kind[i] & 3u) == 1u);
}
fn around(i: u32, k: u32) -> vec2f {
    let y = g.n.x; let z = g.n.x * g.n.y;
    let o = vec4f(1.0) - vec4f((vec4u(k) >> vec4u(8u, 9u, 10u, 11u)) & vec4u(1u));
    let e = vec2f(1.0) - vec2f((vec2u(k) >> vec2u(12u, 13u)) & vec2u(1u));
    var sum = 0.0;
    if (o.x > 0.0) { sum += p[i + 1u]; }
    if (o.y > 0.0) { sum += p[i - 1u]; }
    if (o.z > 0.0) { sum += p[i + y]; }
    if (o.w > 0.0) { sum += p[i - y]; }
    if (e.x > 0.0) { sum += p[i + z]; }
    if (e.y > 0.0) { sum += p[i - z]; }
    return vec2f(sum, dot(o, vec4f(1.0)) + e.x + e.y);
}
@compute @workgroup_size(8, 8, 4)
fn relax0(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_id) l: vec3u) {
    if (((l.x + l.y + l.z + g.more.y) & 1u) != 0u) { return; }
    let i = at(cell_of(w.x, l, 0u));
    let k = kind[i];
    if ((k & 3u) != 1u) { return; }
    let s = around(i, k);
    if (s.y > 0.0) { p[i] = (s.x - rhs[i]) / s.y; }
}
fn error0(c: vec3u) -> f32 {
    if (any(c >= g.n.xyz)) { return 0.0; }
    let i = at(c);
    let k = kind[i];
    if ((k & 3u) != 1u) { return 0.0; }
    let s = around(i, k);
    return rhs[i] - (s.x - s.y * p[i]);
}

fn lat(c: vec3u, n: vec3u, start: u32) -> u32 { return start + c.x + n.x * (c.y + n.y * c.z); }
/// Kind of a cell on a coarser level (3 = outside); this level is `g.level`.
fn kind_at(c: vec3i) -> u32 {
    if (c.y < 0) { return select(0u, 2u, (g.more.w & 1u) != 0u); }
    if (any(c < vec3i(0)) || any(c >= vec3i(g.level.xyz))) { return 0u; }
    return kind[lat(vec3u(c), g.level.xyz, g.level.w)] & 3u;
}
fn p_at(c: vec3i) -> f32 { return p[lat(vec3u(c), g.level.xyz, g.level.w)]; }
fn sides(c: vec3i) -> vec2f {
    var r = vec2f(0.0);
    for (var a = 0u; a < 6u; a++) {
        var o = c; o[a / 2u] += select(-1, 1, (a & 1u) == 0u);
        let k = kind_at(o);
        if (k == 2u) { continue; }
        r.y += 1.0;
        if (k == 1u) { r.x += p_at(o); }
    }
    return r;
}
@compute @workgroup_size(4, 4, 4)
fn relax(@builtin(global_invocation_id) c: vec3u) {
    if (any(c >= g.level.xyz) || ((c.x + c.y + c.z + g.more.y) & 1u) != 0u) { return; }
    let i = lat(c, g.level.xyz, g.level.w);
    if ((kind[i] & 3u) != 1u) { return; }
    let s = sides(vec3i(c));
    if (s.y > 0.0) { p[i] = (s.x - rhs[i]) / s.y; }
}
/// From this level to the next coarser one: what is still wrong, and what each cell is.
@compute @workgroup_size(4, 4, 4)
fn hand_down(@builtin(global_invocation_id) c: vec3u) {
    let n = g.level.xyz / 2u;
    if (any(c >= n)) { return; }
    var sum = 0.0; var open_ = 0u; var hard = 0u;
    for (var j = 0u; j < 8u; j++) {
        let f = c * 2u + vec3u(j & 1u, (j >> 1u) & 1u, j >> 2u);
        let i = lat(f, g.level.xyz, g.level.w);
        let k = kind[i] & 3u;
        if (k == 2u) { hard++; }
        if (k == 0u) { open_++; }
        if (k != 1u) { continue; }
        if (g.level.w == 0u) { sum += error0(f); }
        else { let s = sides(vec3i(f)); sum += rhs[i] - (s.x - s.y * p[i]); }
    }
    let i = lat(c, n, g.more.x);
    // Open air must not move outwards on the coarser levels: a room taken for bigger than it is
    // gives too large a correction, and the rounds would blow up.
    kind[i] = select(select(1u, 0u, open_ > 0u), 2u, hard > 4u);
    rhs[i] = sum * 0.5;
    p[i] = 0.0;
}
fn coarse(c: vec3u) -> f32 {
    let n = g.level.xyz / 2u;
    let q = (vec3f(c) + 0.5) * 0.5 - 0.5;
    let b = vec3i(floor(q));
    let t = q - vec3f(b);
    var sum = 0.0; var all_ = 0.0;
    for (var j = 0; j < 8; j++) {
        let o = vec3i(j & 1, (j >> 1) & 1, j >> 2);
        let e = b + o;
        let w3 = mix(1.0 - t, t, vec3f(o));
        let w = w3.x * w3.y * w3.z;
        if (e.y < 0 && (g.more.w & 1u) != 0u) { continue; }
        if (any(e < vec3i(0)) || any(e >= vec3i(n))) { all_ += w; continue; }
        let i = lat(vec3u(e), n, g.more.x);
        if ((kind[i] & 3u) == 2u) { continue; }
        sum += w * p[i]; all_ += w;
    }
    return sum / max(all_, 1e-3);
}
@compute @workgroup_size(4, 4, 4)
fn refine(@builtin(global_invocation_id) c: vec3u) {
    if (any(c >= g.level.xyz)) { return; }
    let i = lat(c, g.level.xyz, g.level.w);
    if ((kind[i] & 3u) == 1u) { p[i] += coarse(c); }
}
@compute @workgroup_size(8, 8, 4)
fn refine0(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_id) l: vec3u) {
    let c = cell_of(w.x, l, 0u);
    let i = at(c);
    if ((kind[i] & 3u) == 1u) { p[i] += coarse(c); }
}
@compute @workgroup_size(8, 8, 4)
fn project(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_id) l: vec3u) {
    let c = cell_of(w.x, l, 0u);
    let q = vec3i(c);
    let v = textureLoad(vel_in, q, 0);
    let i = at(c);
    let own = p[i];
    var d = vec3f(0.0);
    if (c.x > 0u) { d.x = own - p[i - 1u]; }
    if (c.y > 0u) { d.y = own - p[i - g.n.x]; }
    if (c.z > 0u) { d.z = own - p[i - g.n.x * g.n.y]; }
    textureStore(vel_out, c, vec4f(still(q, v.xyz - d), v.w));
}
