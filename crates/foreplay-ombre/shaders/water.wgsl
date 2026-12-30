// SPDX-License-Identifier: MPL-2.0
// Water in a closed box on a staggered grid: x speed on the low x face of a cell, and so on.
// Central differences that neither add nor lose energy, so eddies live as long as viscosity lets them.
struct Numbers {
    n: vec4u,        // cells, all of them
    level: vec4u,    // cells of this level, where it starts
    more: vec4u,     // start of the coarser level, colour, movers, 1 = forget
    cell: vec4f,     // edge m, dt s, weight of the last step's push, gravity
    nature: vec4f,   // viscosity m²/s, small eddies 0..1, share of upwind, rim 1/s
    origin: vec4f,   // lowest corner, the heaviest stuff's share above water's weight
    shift: vec4i,
}
struct Mover { a: vec4f, b: vec4f, vel: vec4f, more: vec4f } // ends + radius; speed + grip; kind, spin
@group(0) @binding(0) var<uniform> g: Numbers;
@group(0) @binding(1) var<storage, read_write> vel: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> next: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> old: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> load: array<vec2f>;      // heaviness, viscosity
@group(0) @binding(5) var<storage, read_write> p: array<f32>;
@group(0) @binding(6) var<storage, read_write> rhs: array<f32>;
@group(0) @binding(7) var<storage, read_write> given: array<atomic<i32>>; // two a cell; then the fastest
@group(0) @binding(8) var<uniform> movers: array<Mover, 32>;

fn at(c: vec3i) -> u32 { return u32(c.x) + g.n.x * (u32(c.y) + g.n.y * u32(c.z)); }
fn cap(c: vec3i) -> vec3i { return clamp(c, vec3i(0), vec3i(g.n.xyz) - 1); }
// Speed across face `a` of cell c. Nothing goes through the walls; along them water slips.
fn u(c: vec3i, a: u32) -> f32 {
    if (c[a] <= 0 || c[a] >= i32(g.n[a])) { return 0.0; }
    return vel[at(cap(c))][a];
}
fn thick(c: vec3i) -> f32 { return load[at(cap(c))].y; }
fn unit(a: u32) -> vec3i { var e = vec3i(0); e[a] = 1; return e; }

// ---- what the parcels laid on the grid
@compute @workgroup_size(64)
fn wipe(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x + id.y * 64u * 1024u;
    if (i < arrayLength(&given)) { atomicStore(&given[i], 0); }
}
@compute @workgroup_size(8, 8, 4)
fn weigh(@builtin(global_invocation_id) id: vec3u) {
    if (any(id >= g.n.xyz)) { return; }
    let c = vec3i(id); let i = at(c);
    let heavy = f32(atomicLoad(&given[2u * i])) / 1048576.0 * g.origin.w;
    let sticky = f32(atomicLoad(&given[2u * i + 1u])) / 1048576.0;
    var nu = g.nature.x * exp(clamp(sticky, -2.0, 9.0));
    if (g.nature.y > 0.0) {
        // Vreman's model of eddies smaller than a cell; none where the flow is smooth at this size
        var m: mat3x3f; // m[i][j] = d u_j / d x_i
        for (var a = 0u; a < 3u; a++) { let ea = unit(a); for (var b = 0u; b < 3u; b++) {
            if (a == b) { m[a][b] = u(c + ea, a) - u(c, a); continue; }
            let eb = unit(b);
            m[a][b] = 0.25 * (u(c + ea, b) + u(c + ea + eb, b) - u(c - ea, b) - u(c - ea + eb, b));
        } }
        m = m * (1.0 / g.cell.x);
        let aa = dot(m[0], m[0]) + dot(m[1], m[1]) + dot(m[2], m[2]);
        let t = transpose(m) ; let h2 = g.cell.x * g.cell.x;
        let b = mat3x3f(vec3f(dot(t[0], t[0]), dot(t[0], t[1]), dot(t[0], t[2])), vec3f(0.0, dot(t[1], t[1]), dot(t[1], t[2])), vec3f(0.0, 0.0, dot(t[2], t[2])));
        let bb = b[0].x * b[1].y - b[0].y * b[0].y + b[0].x * b[2].z - b[0].z * b[0].z + b[1].y * b[2].z - b[1].z * b[1].z;
        let small = select(0.0, 0.07 * h2 * sqrt(max(bb, 0.0) / max(aa, 1e-20)), aa > 1e-12);
        let re = sqrt(aa) * h2 / max(nu, 1e-12);
        nu += g.nature.y * small * smoothstep(1.0, 8.0, re);
    }
    // thicker than this and a push this long would swing back too far; a smaller step allows more
    load[i] = vec2f(heavy, min(nu, 0.065 * g.cell.x * g.cell.x / max(g.cell.y, 1e-6)));
}

// ---- one push: carried along, rubbed, pulled down, moved by bodies
fn push(c: vec3i, a: u32) -> f32 {
    if (c[a] <= 0) { return 0.0; }
    let ea = unit(a); let h = g.cell.x; let own = u(c, a);
    let ahead = u(c + ea, a); let back = u(c - ea, a);
    let f1 = 0.5 * (own + ahead); let f0 = 0.5 * (own + back);
    let up = 0.5 * g.nature.z;
    var flux = f1 * f1 - up * abs(f1) * (ahead - own) - (f0 * f0 - up * abs(f0) * (own - back));
    var rub = 2.0 * (thick(c) * (ahead - own) - thick(c - ea) * (own - back));
    for (var k = 1u; k < 3u; k++) {
        let b = (a + k) % 3u; let eb = unit(b);
        for (var s = 0; s < 2; s++) {
            let q = c + eb * s;                       // the edge between c and c - ea, below q
            let through = 0.5 * (u(q, b) + u(q - ea, b));
            let hi = u(q, a); let lo = u(q - eb, a);
            let carried = through * 0.5 * (hi + lo) - up * abs(through) * (hi - lo);
            let nu = 0.25 * (thick(q) + thick(q - ea) + thick(q - eb) + thick(q - ea - eb));
            var shear = nu * (hi - lo + u(q, b) - u(q - ea, b));
            if (q[b] <= 0 || q[b] >= i32(g.n[b])) { shear = 0.0; }
            let way = f32(2 * s - 1);
            flux += way * carried; rub += way * shear;
        }
    }
    var out = (rub / h - flux) / h;
    if (a == 1u) { out -= 0.5 * (load[at(c)].x + load[at(cap(c - ea))].x) * g.cell.w; }
    return out;
}
fn moved(x: vec3f, v0: vec3f) -> vec3f {
    var v = v0;
    for (var i = 0u; i < g.more.z; i++) {
        let m = movers[i];
        let ab = m.b.xyz - m.a.xyz;
        let t = clamp(dot(x - m.a.xyz, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
        let r = mix(m.a.w, m.b.w, t); let out = x - m.a.xyz - ab * t; let d = length(out);
        if (m.more.x < 0.5) {
            // a body: water makes way for it but slips along its skin, but
            // for the little that rubs off on it (the real skin of slow water is thinner than a cell)
            let hold = 1.0 - exp(-m.vel.w * g.cell.y);
            let near = 1.0 - smoothstep(r - 0.5 * g.cell.x, r + 0.75 * g.cell.x, d);
            let n = out / max(d, 1e-9); let more = m.vel.xyz - v; let into = n * dot(more, n);
            v += (into + (more - into) * select(1.0, 0.05, m.more.y > 0.5)) * near * hold;
        } else {
            // a jet: volume a second times speed, m⁴/s², spread over a soft ball
            let s = max(r, 1.2 * g.cell.x); let q = d / s;
            v += m.vel.xyz * (exp(-0.5 * q * q) / (15.7496 * s * s * s) * m.vel.w * g.cell.y);
        }
    }
    return v;
}
@compute @workgroup_size(8, 8, 4)
fn advance(@builtin(global_invocation_id) id: vec3u) {
    if (any(id >= g.n.xyz)) { return; }
    let c = vec3i(id); let i = at(c);
    let n = vec3f(push(c, 0u), push(c, 1u), push(c, 2u));
    let r = g.cell.z; let dt = g.cell.y;
    var v = vel[i].xyz + dt * ((1.0 + r) * n - r * old[i].xyz);
    old[i] = vec4f(n, 0.0);
    if (g.more.z > 0u) {
        let x = g.origin.xyz + (vec3f(id) + 0.5) * g.cell.x; let h = 0.5 * g.cell.x;
        v = vec3f(moved(x - vec3f(h, 0.0, 0.0), v).x, moved(x - vec3f(0.0, h, 0.0), v).y, moved(x - vec3f(0.0, 0.0, h), v).z);
    }
    if (g.nature.w > 0.0) {
        let e = vec3f(min(c, vec3i(g.n.xyz) - 1 - c)); let rim = min(e.x, min(e.y, e.z));
        v *= exp(-g.nature.w * dt * (1.0 - smoothstep(0.0, 6.0, rim)));
    }
    next[i] = vec4f(select(v, vec3f(0.0), c == vec3i(0)), 0.0);
}

// ---- pressure: what goes in must come out
fn w(c: vec3i, a: u32) -> f32 {
    if (c[a] <= 0 || c[a] >= i32(g.n[a])) { return 0.0; }
    return next[at(c)][a];
}
@compute @workgroup_size(8, 8, 4)
fn diverge(@builtin(global_invocation_id) id: vec3u) {
    if (any(id >= g.n.xyz)) { return; }
    let c = vec3i(id);
    rhs[at(c)] = w(c + vec3i(1, 0, 0), 0u) - w(c, 0u) + w(c + vec3i(0, 1, 0), 1u) - w(c, 1u) + w(c + vec3i(0, 0, 1), 2u) - w(c, 2u);
}
fn lat(c: vec3u) -> u32 { return g.level.w + c.x + g.level.x * (c.y + g.level.y * c.z); }
fn sides(c: vec3u, i: u32) -> vec2f {
    let m = g.level.xyz; let y = m.x; let z = m.x * m.y;
    var s = 0.0; var k = 0.0;
    if (c.x > 0u) { s += p[i - 1u]; k += 1.0; }
    if (c.x + 1u < m.x) { s += p[i + 1u]; k += 1.0; }
    if (c.y > 0u) { s += p[i - y]; k += 1.0; }
    if (c.y + 1u < m.y) { s += p[i + y]; k += 1.0; }
    if (c.z > 0u) { s += p[i - z]; k += 1.0; }
    if (c.z + 1u < m.z) { s += p[i + z]; k += 1.0; }
    return vec2f(s, k);
}
@compute @workgroup_size(4, 8, 4)
fn relax(@builtin(global_invocation_id) id: vec3u) {
    let c = vec3u(id.x * 2u + ((id.y + id.z + g.more.y) & 1u), id.y, id.z);
    if (any(c >= g.level.xyz)) { return; }
    let i = lat(c); let s = sides(c, i);
    p[i] = (s.x - rhs[i]) / s.y;
}
@compute @workgroup_size(4, 4, 4)
fn hand_down(@builtin(global_invocation_id) c: vec3u) {
    let n = g.level.xyz / 2u;
    if (any(c >= n)) { return; }
    var sum = 0.0;
    for (var j = 0u; j < 8u; j++) {
        let f = c * 2u + vec3u(j & 1u, (j >> 1u) & 1u, j >> 2u);
        let i = lat(f); let s = sides(f, i);
        sum += rhs[i] - (s.x - s.y * p[i]);
    }
    let i = g.more.x + c.x + n.x * (c.y + n.y * c.z);
    rhs[i] = sum * 0.5; p[i] = 0.0;
}
@compute @workgroup_size(8, 8, 4)
fn refine(@builtin(global_invocation_id) c: vec3u) {
    if (any(c >= g.level.xyz)) { return; }
    let n = vec3i(g.level.xyz / 2u);
    let b = vec3i(c / 2u); let o = vec3i(c & vec3u(1u)) * 2 - 1;
    var sum = 0.0;
    for (var j = 0; j < 8; j++) {
        let k = vec3i(j & 1, (j >> 1) & 1, j >> 2);
        let e = clamp(b + o * k, vec3i(0), n - 1);
        let w3 = select(vec3f(0.75), vec3f(0.25), k == vec3i(1));
        sum += w3.x * w3.y * w3.z * p[g.more.x + u32(e.x + n.x * (e.y + n.y * e.z))];
    }
    p[lat(c)] += sum;
}
@compute @workgroup_size(8, 8, 4)
fn project(@builtin(global_invocation_id) id: vec3u) {
    if (any(id >= g.n.xyz)) { return; }
    let c = vec3i(id); let i = at(c); let own = p[i];
    var v = next[i].xyz;
    if (c.x > 0) { v.x -= own - p[i - 1u]; }
    if (c.y > 0) { v.y -= own - p[i - g.n.x]; }
    if (c.z > 0) { v.z -= own - p[i - g.n.x * g.n.y]; }
    vel[i] = vec4f(v, 0.0);
    let most = max(abs(v.x), max(abs(v.y), abs(v.z)));
    atomicMax(&given[2u * g.n.w], i32(min(most, 100.0) * 1e6));
}

// ---- the box moves on by whole cells, or everything comes to rest
@compute @workgroup_size(8, 8, 4)
fn slide(@builtin(global_invocation_id) id: vec3u) {
    if (any(id >= g.n.xyz)) { return; }
    let q = vec3i(id) + g.shift.xyz; let i = at(vec3i(id));
    let gone = g.more.w == 1u || any(q < vec3i(0)) || any(q >= vec3i(g.n.xyz));
    if (gone) { next[i] = vec4f(0.0); } else { next[i] = vec4f(vel[at(q)].xyz, 0.0); }
}
@compute @workgroup_size(8, 8, 4)
fn settle(@builtin(global_invocation_id) id: vec3u) {
    if (any(id >= g.n.xyz)) { return; }
    let i = at(vec3i(id)); vel[i] = next[i]; old[i] = vec4f(0.0); p[i] = 0.0;
}
