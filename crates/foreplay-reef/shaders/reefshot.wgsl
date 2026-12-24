// SPDX-License-Identifier: MPL-2.0
// A small path tracer for judging a reef under water. rock_look.wgsl and reef_look.wgsl are
// pasted in front of it.
struct Node { lo: vec3f, first: u32, hi: vec3f, count: u32 };
struct Vert { pos: vec3f, bed: f32, normal: vec3f, fresh: f32, open: f32, thing: u32, a: u32, b: u32 };
struct Thing { r0: vec4f, r1: vec4f, r2: vec4f, kind: u32, seed: u32, life: f32, pad: f32 };
struct View {
    eye: vec4f, right: vec4f, up: vec4f, fwd: vec4f,   // fwd.w tan half fov
    sun: vec4f, sun_c: vec4f, sky_c: vec4f, soil: vec4f,
    size: vec2u, frame: u32, clay: u32,
};
@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<storage, read> nodes: array<Node>;
@group(0) @binding(2) var<storage, read> verts: array<Vert>;
@group(0) @binding(3) var<storage, read> tris: array<vec4u>;
@group(0) @binding(4) var<storage, read> things: array<Thing>;
@group(0) @binding(5) var<storage, read_write> film: array<vec4f>;

var<private> rs: u32;
fn rnd() -> f32 {
    rs = rs * 747796405u + 2891336453u;
    let w = ((rs >> ((rs >> 28u) + 4u)) ^ rs) * 277803737u;
    return f32(((w >> 22u) ^ w) >> 8u) / 16777216.0;
}
struct Hit { t: f32, tri: u32, u: f32, v: f32 };
fn trace(o: vec3f, d: vec3f, far: f32, any: bool) -> Hit {
    var h = Hit(far, 0xffffffffu, 0.0, 0.0);
    let id = 1.0 / d;
    var stack: array<u32, 48>;
    var sp = 0;
    var k = 0u;
    loop {
        let n = nodes[k];
        let a = (n.lo - o) * id;
        let b = (n.hi - o) * id;
        let lo = min(a, b); let hi = max(a, b);
        let t0 = max(max(lo.x, lo.y), max(lo.z, 0.0));
        let t1 = min(min(hi.x, hi.y), min(hi.z, h.t));
        var next = false;
        if (t0 <= t1) {
            if (n.count > 0u) {
                for (var i = n.first; i < n.first + n.count; i++) {
                    let t = tris[i];
                    let p0 = verts[t.x].pos;
                    let e1 = verts[t.y].pos - p0;
                    let e2 = verts[t.z].pos - p0;
                    let q = cross(d, e2);
                    let det = dot(e1, q);
                    if (abs(det) < 1e-20) { continue; }
                    let f = 1.0 / det;
                    let s = o - p0;
                    let u = f * dot(s, q);
                    if (u < 0.0 || u > 1.0) { continue; }
                    let r = cross(s, e1);
                    let v = f * dot(d, r);
                    if (v < 0.0 || u + v > 1.0) { continue; }
                    let tt = f * dot(e2, r);
                    if (tt > 1e-6 && tt < h.t) {
                        h = Hit(tt, i, u, v);
                        if (any) { return h; }
                    }
                }
            } else {
                // children side by side; nearer first by direction along the split axis
                let c = n.first;
                let ax = nodes[c].count >> 16u;
                stack[sp] = c + 1u; sp++;
                k = c;
                next = true;
                _ = ax;
            }
        }
        if (!next) {
            if (sp == 0) { break; }
            sp--;
            k = stack[sp];
        }
    }
    return h;
}
// Clear tropical water: what a metre takes, and what a metre adds.
const TAKE = vec3f(0.20, 0.058, 0.036);
const ADD = vec3f(0.075, 0.062, 0.058);
// Colour of the water looking along d, from depth metres down.
fn sea(d: vec3f, depth: f32) -> vec3f {
    let up = d.y * 0.5 + 0.5;
    let c = mix(vec3f(0.008, 0.062, 0.140), vec3f(0.060, 0.270, 0.470), pow(up, 1.8));
    return V.sky_c.rgb * c * exp(-0.045 * depth);
}
// Light from the surface, all but the sun.
fn sky(d: vec3f, y: f32) -> vec3f {
    let depth = max(V.soil.w - y, 0.0);
    var c = sea(d, depth);
    if (d.y > 0.05) {
        // the bright round window straight up
        let way = depth / d.y;
        c += V.sky_c.rgb * vec3f(0.75, 0.90, 1.0) * rock_ss(0.55, 0.80, d.y) * exp(-TAKE * way);
    }
    return c;
}
// Sunlight gathered and spread by the waves, about 1 on the whole.
fn caustic(p: vec3f, l: vec3f) -> f32 {
    let q = p.xz - l.xz / l.y * p.y;
    let w = vec2f(rock_n(vec3f(q * 0.9, 4.0)), rock_n(vec3f(q * 0.9, 9.0))) * 0.5;
    let a = 1.0 - abs(rock_n(vec3f((q + w) * 2.1, 1.0)));
    let b = 1.0 - abs(rock_n(vec3f((q - w) * 3.3, 6.0)));
    return 0.45 + 1.9 * pow(a, 9.0) + 1.3 * pow(b, 9.0);
}
struct Skin { c: vec3f, n: vec3f, ng: vec3f, rough: f32, cover: f32 };
fn skin(h: Hit, o: vec3f, d: vec3f, px: f32) -> Skin {
    let t = tris[h.tri];
    let a = verts[t.x]; let b = verts[t.y]; let c = verts[t.z];
    let w = 1.0 - h.u - h.v;
    let p = o + d * h.t;
    var ng = normalize(cross(b.pos - a.pos, c.pos - a.pos));
    var n = normalize(a.normal * w + b.normal * h.u + c.normal * h.v);
    let open = a.open * w + b.open * h.u + c.open * h.v;
    var col = vec3f(0.24);
    var rough = 0.9;
    var cover = 1.0;
    if (a.thing == 0u) {
        // white sand with darker grains and shell grit
        let f = rock_fbm(p * 3.0, 3);
        let g = rock_grains(p * 420.0);
        let k = rock_keep(0.0024, px);
        col = V.soil.rgb * (1.0 + 0.12 * f) * mix(1.0, 0.66 + 0.62 * g.y, k);
        let s = rock_nd(p * 420.0).xyz * 0.5 * k + rock_nd(p * 60.0).xyz * 0.20 * rock_keep(0.016, px);
        n = normalize(n - (s - n * dot(s, n)));
    } else if (V.clay == 0u) {
        let q = things[a.thing];
        let l = vec3f(dot(q.r0.xyz, p) + q.r0.w, dot(q.r1.xyz, p) + q.r1.w, dot(q.r2.xyz, p) + q.r2.w);
        let r = reef_look(ReefAt(l, normalize(vec3f(dot(q.r0.xyz, n), dot(q.r1.xyz, n), dot(q.r2.xyz, n))),
            normalize(vec3f(q.r0.y, q.r1.y, q.r2.y)), a.bed * w + b.bed * h.u + c.bed * h.v,
            a.fresh * w + b.fresh * h.u + c.fresh * h.v, open, q.kind, q.seed, px, q.life, V.soil.rgb));
        col = r.albedo;
        n = normalize(r.normal.x * q.r0.xyz + r.normal.y * q.r1.xyz + r.normal.z * q.r2.xyz);
        rough = r.rough;
        cover = r.cover;
    }
    if (dot(ng, d) > 0.0) { ng = -ng; }
    if (dot(n, ng) < 0.05) { n = normalize(n + ng * (0.05 - dot(n, ng))); }
    return Skin(col, n, ng, rough, cover);
}
fn around(n: vec3f, z: f32, phi: f32) -> vec3f {
    let s = sqrt(max(0.0, 1.0 - z * z));
    let u = normalize(select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(n.x) > 0.6));
    let x = normalize(cross(u, n));
    return (x * cos(phi) + cross(n, x) * sin(phi)) * s + n * z;
}
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
    if (g.x >= V.size.x || g.y >= V.size.y) { return; }
    let id = g.x + g.y * V.size.x;
    rs = id * 9781u + V.frame * 6271u + 77u;
    rnd();
    let q = (vec2f(g.xy) + vec2f(rnd(), rnd())) / vec2f(V.size) * 2.0 - 1.0;
    let asp = f32(V.size.x) / f32(V.size.y);
    var d = normalize(V.fwd.xyz + V.right.xyz * (q.x * asp * V.fwd.w) - V.up.xyz * (q.y * V.fwd.w));
    var o = V.eye.xyz;
    var thr = vec3f(1.0);
    var sum = vec3f(0.0);
    let pix = 2.0 * V.fwd.w / f32(V.size.y);
    var run = 0.0;
    for (var b = 0; b < 5; b++) {
        let h = trace(o, d, 60.0, false);
        let depth = max(V.soil.w - o.y, 0.0);
        if (h.tri == 0xffffffffu) { sum += thr * sky(d, o.y); break; }
        let fog = exp(-ADD * h.t);
        sum += thr * sea(d, depth) * (1.0 - fog);
        thr *= exp(-TAKE * h.t);
        run += h.t;
        let s = skin(h, o, d, max(run * pix * select(6.0, 0.7, b == 0), 1e-6));
        o = o + d * h.t;
        if (s.cover < 0.5) { o += d * 2e-4; continue; }
        o += s.ng * 2e-5 * (1.0 + run);
        let l = around(normalize(V.sun.xyz), 1.0 - rnd() * V.sun.w, rnd() * 6.2831853);
        let nl = dot(s.n, l);
        if (nl > 0.0 && dot(s.ng, l) > 0.0) {
            if (trace(o, l, 60.0, true).tri == 0xffffffffu) {
                let hv = normalize(l - d);
                let a2 = pow(s.rough, 4.0);
                let nh = max(dot(s.n, hv), 0.0);
                let dd = nh * nh * (a2 - 1.0) + 1.0;
                let spec = 0.02 * a2 / (3.14159 * dd * dd) * 0.25;
                let come = exp(-TAKE * max(V.soil.w - o.y, 0.0) / l.y) * caustic(o, l);
                sum += thr * V.sun_c.rgb * come * nl * (s.c + spec);
            }
        }
        thr *= s.c;
        d = around(s.n, sqrt(1.0 - rnd()), rnd() * 6.2831853);
        if (dot(d, s.ng) <= 0.0) { break; }
    }
    film[id] += vec4f(min(sum, vec3f(8.0)), 1.0);
}
