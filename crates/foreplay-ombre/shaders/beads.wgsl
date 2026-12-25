// SPDX-License-Identifier: MPL-2.0
// Drops of fat and oil: they ride the water, go up by themselves, are torn, meet and become one,
// and swing like jelly for a moment afterwards. Comes after flow.wgsl.
struct Bead {
    at: vec3f, size: f32,        // radius, 0 = none
    vel: vec3f, goal: u32,       // into which one it goes
    axis: vec3f, long: f32,      // how much longer than round along this way
    swing: f32, luck: f32, rest: f32, age: f32, // how fast that changes; how long it lies on another
}
struct Oil { much: vec4f, more: vec4f, n: vec4u } // rises below, tension/water density, drag limit, light; surface y, viscosity of oil, dt, how fast drops become film there; how many
@group(1) @binding(0) var<storage, read_write> beads: array<Bead>;
@group(1) @binding(1) var<uniform> oil: Oil;
@group(1) @binding(2) var<storage, read_write> next_bead: atomic<u32>;

fn rise(r: f32) -> f32 {
    let nu = g.nature.x; let d = 2.0 * r; let light = oil.much.w * 9.81;
    var v = 0.2222 * light * r * r / nu;
    for (var i = 0; i < 10; i++) {
        let re = max(v * d / nu, 1e-6); let drag = max(24.0 / re * (1.0 + 0.15 * pow(re, 0.687)), 0.44);
        v = 0.5 * (v + sqrt(1.3333 * light * d / drag));
    }
    return min(v, sqrt(2.14 * oil.much.y / d + 0.505 * light * d));
}
@compute @workgroup_size(16)
fn float_(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= oil.n.x) { return; }
    var b = beads[id.x];
    if (b.size <= 0.0) { return; }
    let dt = oil.more.z; let r = b.size; let nu = g.nature.x;
    let f = all_flow(b.at, g.drift.w);
    let up = rise(r); let re = 2.0 * r * up / nu;
    b.age += dt;
    // big ones sway as they shed eddies
    let t = 6.2832 * (0.18 * up / (2.0 * r) * b.age + b.luck);
    let sway = 0.25 * up * smoothstep(150.0, 500.0, re) * vec3f(cos(t), 0.0, sin(t * 0.93 + b.luck * 9.0));
    let slow = clamp(2.0 * r * r / (9.0 * nu) * 1.4 / (1.0 + 0.15 * pow(max(re, 1e-3), 0.687)), 1e-4, 2.0);
    let goal = f.v + g.drift.xyz + vec3f(0.0, up, 0.0) + sway;
    b.vel = mix(goal, b.vel, exp(-dt / slow));
    // shape: a spring of skin against the pull of the water
    let w2 = 8.0 * oil.much.y / (r * r * r) * 0.75; let w = sqrt(w2); let rub = max(5.0 * (nu + oil.more.y) / (r * r), 0.12 * w);
    let s = 0.5 * (f.m + transpose(f.m)); let pull = dot(b.axis, s * b.axis);
    let flat_ = -0.25 * smoothstep(0.5, 4.0, oil.much.w * 9.81 * 4.0 * r * r / oil.much.y);
    var want = clamp(pull * r * nu / max(oil.much.y, 1e-9) * 1.2, -0.4, 1.0);
    if (abs(b.long) < 0.06 && flat_ < -0.02) { b.axis = vec3f(0.0, 1.0, 0.0); }
    if (abs(b.axis.y) > 0.9) { want += flat_; }
    b.swing = (b.swing - (b.long - want) * w * w * dt) / (1.0 + 2.0 * rub * dt + w * w * dt * dt);
    b.long = clamp(b.long + b.swing * dt, -0.5, 1.2);
    // torn when the water pulls harder than the skin
    let strain = sqrt(2.0 * dot(s[0], s[0]) + 2.0 * dot(s[1], s[1]) + 2.0 * dot(s[2], s[2]));
    let shaken = nu * strain * strain;
    let holds = min(0.5 * oil.much.y / (nu * max(strain, 1e-3)), 0.3625 * pow(oil.much.y, 0.6) * pow(max(shaken, 1e-9), -0.4));
    if (r > holds && r > 2e-4 && b.age > 0.05) {
        let to = atomicAdd(&next_bead, 1u) % oil.n.x;
        if (beads[to].size <= 0.0) {
            let share = 0.25 + 0.5 * chance(id.x + g.births.y); let way = normalize(s * b.axis + vec3f(1e-9, 0.0, 0.0));
            var c = b; c.size = r * pow(1.0 - share, 0.3333); b.size = r * pow(share, 0.3333);
            c.at = b.at + way * c.size * 1.05; b.at -= way * b.size * 1.05; c.luck = fract(b.luck * 7.13 + 0.37);
            b.axis = way; c.axis = way; b.long = 0.5; c.long = 0.5; b.age = 0.0; c.age = 0.0;
            beads[to] = c;
        }
    }
    b.at += b.vel * dt;
    if (b.at.y > oil.more.x - b.size * 0.8) { b.at.y = oil.more.x - b.size * 0.8; b.vel.y = min(b.vel.y, 0.0); b.size *= exp(-oil.more.w * dt); if (oil.more.w > 0.0 && b.size < 2e-4) { b.size = 0.0; } }
    beads[id.x] = b;
}
// Who lies against whom, and whether the water between them has had time to run out.
@compute @workgroup_size(16)
fn meet(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= oil.n.x) { return; }
    var b = beads[id.x]; b.goal = 0xffffffffu;
    if (b.size <= 0.0) { beads[id.x].goal = b.goal; return; }
    var push = vec3f(0.0); var close = false; var best = 0.0;
    for (var j = 0u; j < oil.n.x; j++) {
        if (j == id.x) { continue; }
        let at = beads[j].at; let size = beads[j].size;
        if (size <= 0.0) { continue; }
        let d = b.at - at; let l = length(d); let gap = l - b.size - size;
        if (gap > 0.04 * min(b.size, size)) { continue; }
        close = true; push += d / max(l, 1e-7) * max(-gap, 0.0) * 0.5 * size / (b.size + size);
        let bigger = size > b.size || (size == b.size && j < id.x);
        // small ones wait shorter: the film between them is smaller
        let wait = 0.06 + 40.0 * min(b.size, size) * (0.4 + 1.2 * b.luck);
        if (bigger && b.rest > wait && size > best) { best = size; b.goal = j; }
    }
    beads[id.x].goal = b.goal; beads[id.x].rest = select(0.0, b.rest + oil.more.z, close);
    beads[id.x].at = b.at + push * 0.5;
}
@compute @workgroup_size(16)
fn join(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= oil.n.x) { return; }
    var b = beads[id.x];
    if (b.size <= 0.0 || b.goal != 0xffffffffu) { return; }
    var v = b.size * b.size * b.size; let v0 = v; var at = b.at * v; var speed = b.vel * v; var way = vec3f(0.0); var got = 0.0;
    for (var j = 0u; j < oil.n.x; j++) {
        if (beads[j].goal != id.x || beads[j].size <= 0.0) { continue; }
        let c = beads[j]; let w = c.size * c.size * c.size;
        v += w; at += c.at * w; speed += c.vel * w; way = (c.at - b.at); got = max(got, c.size / b.size);
    }
    if (v == v0) { return; }
    b.size = pow(v, 0.33333333); b.at = at / v; b.vel = speed / v; b.axis = normalize(way); b.long = max(b.long, 0.95 * got * got); b.swing = 0.0; b.rest = 0.0;
    beads[id.x] = b;
}
@compute @workgroup_size(16)
fn leave(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= oil.n.x) { return; }
    let to = beads[id.x].goal;
    if (to != 0xffffffffu && beads[id.x].size > 0.0 && beads[to].goal == 0xffffffffu) { beads[id.x].size = 0.0; }
}
