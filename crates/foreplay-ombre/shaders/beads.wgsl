// SPDX-License-Identifier: MPL-2.0
// Drops of fat and oil: they ride the water, go up by themselves, are torn, meet and become one,
// and swing like jelly for a moment afterwards. Comes after flow.wgsl.
struct Bead {
    at: vec3f, size: f32,        // radius, 0 = none
    vel: vec3f, goal: u32,       // into which one it goes
    axis: vec3f, long: f32,      // how much longer than round along this way
    swing: f32, luck: f32, rest: f32, age: f32, // how fast that changes; how long it lies on another
}
// much: (unused, tension/water_density, unused, buoyancy 1 - rho_oil/rho_water)
// more: (surface_y, oil_kinematic_viscosity, dt, surface_spread_rate)
// n: (most, table_size, 0, 0)
struct Oil { much: vec4f, more: vec4f, n: vec4u }

// Storage layout stays within WebGPU's 8 storage buffers/stage limit (2 in group 0 + 4 in group 1):
// - beads_in: canonical bead buffer (read in bin/meet, written in float_/join)
// - beads_out: double-buffer target for meet (written in meet, read in join)
// - atomics: [0] next_bead, [1] max_radius_bits, [2 .. 2+table_size] cell_head, [2+table_size ..] join_head
// - links: [0 .. most] cell_next, [most .. 2*most] join_next
@group(1) @binding(0) var<storage, read_write> beads_in: array<Bead>;
@group(1) @binding(1) var<uniform> oil: Oil;
@group(1) @binding(2) var<storage, read_write> beads_out: array<Bead>;
@group(1) @binding(3) var<storage, read_write> atomics: array<atomic<u32>>;
@group(1) @binding(4) var<storage, read_write> links: array<u32>;

const NONE: u32 = 0xffffffffu;
const MAX_CHAIN: u32 = 256u;

// Bitcast finiteness check safe under Metal MTLMathModeFast.
fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn is_finite_vec3(v: vec3f) -> bool {
    return is_finite_f32(v.x) && is_finite_f32(v.y) && is_finite_f32(v.z);
}

fn cell_size() -> f32 {
    let r = bitcast<f32>(atomicLoad(&atomics[1u]));
    if (!is_finite_f32(r) || r <= 0.0) { return 1e-3; }
    return max(r * 2.1, 1e-4);
}

fn cell_of(at: vec3f, h: f32) -> vec3i {
    return vec3i(clamp(floor(at / h), vec3f(-1e7), vec3f(1e7)));
}

fn cell_hash(c: vec3i, mask: u32) -> u32 {
    let x = bitcast<u32>(c.x) * 73856093u;
    let y = bitcast<u32>(c.y) * 19349663u;
    let z = bitcast<u32>(c.z) * 83492791u;
    return ((x ^ y ^ z) * 0x9e3779b1u) & mask;
}

fn rise(r: f32) -> f32 {
    let nu = max(g.nature.x, 1e-9);
    let d = max(2.0 * r, 1e-9);
    let light = max(oil.much.w * 9.81, 0.0);
    if (light <= 0.0) { return 0.0; }
    var v = 0.2222 * light * r * r / nu;
    for (var i = 0; i < 10; i++) {
        let re = max(v * d / nu, 1e-6);
        let drag = max(24.0 / re * (1.0 + 0.15 * pow(re, 0.687)), 0.44);
        v = 0.5 * (v + sqrt(max(1.3333 * light * d / drag, 0.0)));
    }
    return min(v, sqrt(max(2.14 * max(oil.much.y, 0.0) / d + 0.505 * light * d, 0.0)));
}

@compute @workgroup_size(64)
fn clear(@builtin(global_invocation_id) id: vec3u) {
    if (id.x == 0u) {
        atomicStore(&atomics[1u], 0u);
    }
    if (id.x < oil.n.y) {
        atomicStore(&atomics[2u + id.x], NONE);
    }
    if (id.x < oil.n.x) {
        atomicStore(&atomics[2u + oil.n.y + id.x], NONE);
        links[id.x] = NONE;
        links[oil.n.x + id.x] = NONE;
    }
}

@compute @workgroup_size(64)
fn float_(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= oil.n.x) { return; }
    var b = beads_in[id.x];
    if (!is_finite_f32(b.size) || b.size <= 0.0) {
        if (!is_finite_f32(b.size)) {
            b.size = 0.0;
            beads_in[id.x] = b;
        }
        return;
    }
    if (!is_finite_vec3(b.at) || !is_finite_vec3(b.vel) || !is_finite_vec3(b.axis)) {
        b.size = 0.0;
        beads_in[id.x] = b;
        return;
    }
    let dt = max(oil.more.z, 0.0);
    let r = b.size;
    let nu = max(g.nature.x, 1e-9);
    let tension = max(oil.much.y, 1e-9);
    let oil_nu = max(oil.more.y, 0.0);
    let f = all_flow(b.at, g.drift.w);
    let up = rise(r);
    let re = 2.0 * r * up / nu;
    b.age += dt;
    // big ones sway as they shed eddies
    let t = 6.2832 * (0.18 * up / max(2.0 * r, 1e-9) * b.age + b.luck);
    let sway = 0.25 * up * smoothstep(150.0, 500.0, re) * vec3f(cos(t), 0.0, sin(t * 0.93 + b.luck * 9.0));
    let slow = clamp(2.0 * r * r / (9.0 * nu) * 1.4 / (1.0 + 0.15 * pow(max(re, 1e-3), 0.687)), 1e-4, 2.0);
    let goal = f.v + g.drift.xyz + vec3f(0.0, up, 0.0) + sway;
    b.vel = mix(goal, b.vel, exp(-dt / slow));
    // shape: a spring of skin against the pull of the water
    let w2 = 8.0 * tension / max(r * r * r, 1e-18) * 0.75;
    let w = sqrt(max(w2, 0.0));
    let rub = max(5.0 * (nu + oil_nu) / max(r * r, 1e-12), 0.12 * w);
    let s = 0.5 * (f.m + transpose(f.m));
    let pull = dot(b.axis, s * b.axis);
    let flat_ = -0.25 * smoothstep(0.5, 4.0, max(oil.much.w, 0.0) * 9.81 * 4.0 * r * r / tension);
    var want = clamp(pull * r * nu / tension * 1.2, -0.4, 1.0);
    if (abs(b.long) < 0.06 && flat_ < -0.02) { b.axis = vec3f(0.0, 1.0, 0.0); }
    if (abs(b.axis.y) > 0.9) { want += flat_; }
    b.swing = (b.swing - (b.long - want) * w * w * dt) / (1.0 + 2.0 * rub * dt + w * w * dt * dt);
    b.long = clamp(b.long + b.swing * dt, -0.5, 1.2);
    // torn when the water pulls harder than the skin
    let strain = sqrt(max(2.0 * dot(s[0], s[0]) + 2.0 * dot(s[1], s[1]) + 2.0 * dot(s[2], s[2]), 0.0));
    let shaken = nu * strain * strain;
    let holds = min(0.5 * tension / (nu * max(strain, 1e-3)), 0.3625 * pow(tension, 0.6) * pow(max(shaken, 1e-9), -0.4));
    if (r > holds && r > 2e-4 && b.age > 0.05) {
        let to = atomicAdd(&atomics[0u], 1u) % oil.n.x;
        if (to != id.x && beads_in[to].size <= 0.0) {
            let share = 0.25 + 0.5 * chance(id.x + g.births.y);
            let way_raw = s * b.axis + vec3f(1e-9, 0.0, 0.0);
            let way_len = length(way_raw);
            let way = select(vec3f(1.0, 0.0, 0.0), way_raw / way_len, way_len > 1e-12);
            var c = b;
            c.size = r * pow(1.0 - share, 0.3333);
            b.size = r * pow(share, 0.3333);
            c.at = b.at + way * c.size * 1.05;
            b.at -= way * b.size * 1.05;
            c.luck = fract(b.luck * 7.13 + 0.37);
            b.axis = way;
            c.axis = way;
            b.long = 0.5;
            c.long = 0.5;
            b.age = 0.0;
            c.age = 0.0;
            if (is_finite_vec3(c.at) && is_finite_f32(c.size) && c.size > 0.0) {
                beads_in[to] = c;
                atomicMax(&atomics[1u], bitcast<u32>(c.size));
            }
        }
    }
    b.at += b.vel * dt;
    if (b.at.y > oil.more.x - b.size * 0.8) {
        b.at.y = oil.more.x - b.size * 0.8;
        b.vel.y = min(b.vel.y, 0.0);
        b.size *= exp(-max(oil.more.w, 0.0) * dt);
        if (oil.more.w > 0.0 && b.size < 2e-4) { b.size = 0.0; }
    }
    if (!is_finite_vec3(b.at) || !is_finite_vec3(b.vel) || !is_finite_f32(b.size)) {
        b.size = 0.0;
    } else if (b.size > 0.0) {
        atomicMax(&atomics[1u], bitcast<u32>(b.size));
    }
    beads_in[id.x] = b;
}

@compute @workgroup_size(64)
fn bin(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= oil.n.x) { return; }
    let b = beads_in[id.x];
    if (!is_finite_f32(b.size) || b.size <= 0.0 || !is_finite_vec3(b.at)) { return; }
    let h = cell_size();
    let bucket = cell_hash(cell_of(b.at, h), oil.n.y - 1u);
    links[id.x] = atomicExchange(&atomics[2u + bucket], id.x);
}

struct MeetAcc {
    push: vec3f,
    close: u32,
    best: f32,
    goal: u32,
}

fn consider_neighbor(id_x: u32, b: Bead, j: u32, q: Bead, acc: MeetAcc) -> MeetAcc {
    var out = acc;
    if (!is_finite_f32(q.size) || q.size <= 0.0 || !is_finite_vec3(q.at)) {
        return out;
    }
    let d = b.at - q.at;
    let l = length(d);
    let gap = l - b.size - q.size;
    if (gap <= 0.04 * min(b.size, q.size)) {
        out.close = 1u;
        out.push += d / max(l, 1e-7) * max(-gap, 0.0) * 0.5 * q.size / (b.size + q.size);
        let bigger = q.size > b.size || (q.size == b.size && j < id_x);
        // small ones wait shorter: the film between them is smaller
        let wait = 0.06 + 40.0 * min(b.size, q.size) * (0.4 + 1.2 * b.luck);
        if (bigger && b.rest > wait && (q.size > out.best || (q.size == out.best && j < out.goal))) {
            out.best = q.size;
            out.goal = j;
        }
    }
    return out;
}

// Who lies against whom, and whether the water between them has had time to run out.
// Reads strictly from beads_in and writes strictly to beads_out (zero data race).
@compute @workgroup_size(64)
fn meet(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= oil.n.x) { return; }
    var b = beads_in[id.x];
    b.goal = NONE;
    if (!is_finite_f32(b.size) || b.size <= 0.0 || !is_finite_vec3(b.at)) {
        b.size = 0.0;
        beads_out[id.x] = b;
        return;
    }
    let h = cell_size();
    let c0 = cell_of(b.at, h);
    let mask = oil.n.y - 1u;
    var acc = MeetAcc(vec3f(0.0), 0u, 0.0, NONE);
    var overflow = false;
    for (var dz = -1; dz <= 1 && !overflow; dz++) {
        for (var dy = -1; dy <= 1 && !overflow; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let nc = c0 + vec3i(dx, dy, dz);
                var j = atomicLoad(&atomics[2u + cell_hash(nc, mask)]);
                var steps = 0u;
                while (j != NONE && steps < MAX_CHAIN) {
                    if (j >= oil.n.x) {
                        overflow = true;
                        break;
                    }
                    steps += 1u;
                    if (j != id.x) {
                        let q = beads_in[j];
                        if (is_finite_f32(q.size) && q.size > 0.0 && is_finite_vec3(q.at) && all(cell_of(q.at, h) == nc)) {
                            acc = consider_neighbor(id.x, b, j, q, acc);
                        }
                    }
                    j = links[j];
                }
                if (j != NONE) {
                    overflow = true;
                    break;
                }
            }
        }
    }
    if (overflow) {
        // Fallback to exact exhaustive scan so distant hash collisions never drop contacts.
        acc = MeetAcc(vec3f(0.0), 0u, 0.0, NONE);
        for (var j = 0u; j < oil.n.x; j++) {
            if (j == id.x) { continue; }
            acc = consider_neighbor(id.x, b, j, beads_in[j], acc);
        }
    }
    b.goal = acc.goal;
    b.rest = select(0.0, b.rest + max(oil.more.z, 0.0), acc.close != 0u);
    if (is_finite_vec3(acc.push)) {
        b.at = b.at + acc.push * 0.5;
    }
    beads_out[id.x] = b;
    if (b.goal != NONE) {
        links[oil.n.x + id.x] = atomicExchange(&atomics[2u + oil.n.y + b.goal], id.x);
    }
}

// Absorbs coalescing guests via per-host linked list and retires absorbed beads in one race-free pass.
// Reads strictly from beads_out and writes strictly to beads_in.
@compute @workgroup_size(64)
fn join(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= oil.n.x) { return; }
    var b = beads_out[id.x];
    if (!is_finite_f32(b.size) || b.size <= 0.0) {
        b.size = 0.0;
        beads_in[id.x] = b;
        return;
    }
    if (b.goal != NONE) {
        if (b.goal < oil.n.x) {
            let host = beads_out[b.goal];
            if (is_finite_f32(host.size) && host.size > 0.0 && host.goal == NONE) {
                b.size = 0.0;
            }
        }
        beads_in[id.x] = b;
        return;
    }
    var j = atomicLoad(&atomics[2u + oil.n.y + id.x]);
    if (j == NONE) {
        beads_in[id.x] = b;
        return;
    }
    var v = b.size * b.size * b.size;
    let v0 = v;
    var at = b.at * v;
    var speed = b.vel * v;
    var way = vec3f(0.0);
    var way_size = -1.0;
    var way_idx = NONE;
    var got = 0.0;
    var steps = 0u;
    while (j != NONE && steps < oil.n.x) {
        steps += 1u;
        let c = beads_out[j];
        if (c.goal == id.x && is_finite_f32(c.size) && c.size > 0.0 && is_finite_vec3(c.at) && is_finite_vec3(c.vel)) {
            let w = c.size * c.size * c.size;
            v += w;
            at += c.at * w;
            speed += c.vel * w;
            if (c.size > way_size || (c.size == way_size && j < way_idx)) {
                way_size = c.size;
                way_idx = j;
                way = c.at - b.at;
            }
            got = max(got, c.size / b.size);
        }
        j = links[oil.n.x + j];
    }
    if (v > v0 && is_finite_f32(v)) {
        b.size = pow(v, 0.33333333);
        b.at = at / v;
        b.vel = speed / v;
        let way_len = length(way);
        if (way_len > 1e-7) {
            b.axis = way / way_len;
        }
        b.long = max(b.long, 0.95 * got * got);
        b.swing = 0.0;
        b.rest = 0.0;
    }
    beads_in[id.x] = b;
}
