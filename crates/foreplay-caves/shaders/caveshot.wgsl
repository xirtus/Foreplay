// SPDX-License-Identifier: MPL-2.0
// A small path tracer for judging caves: lamps, sun, sky through the holes, thin mist, water.
// rock_look.wgsl and cave_look.wgsl are pasted in front of it.
struct Node { lo: vec3f, first: u32, hi: vec3f, count: u32 };
struct Vert { pos: vec3f, bed: f32, normal: vec3f, fresh: f32, open: f32, calcite: f32, wet: f32, dirt: f32 };
struct Lamp { pos: vec3f, radius: f32, color: vec3f, kind: f32, dir: vec3f, pad: f32 };   // kind 0 ball, 1 sky hole
struct View {
    eye: vec4f, right: vec4f, up: vec4f, fwd: vec4f,   // fwd.w tan half fov
    sun: vec4f, sun_c: vec4f, sky_c: vec4f, bed_up: vec4f,  // sun_c.w mist per metre
    size: vec2u, frame: u32, clay: u32,
    kind: u32, rock: u32, seed: u32, lamps: u32,
};
@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<storage, read> nodes: array<Node>;
@group(0) @binding(2) var<storage, read> verts: array<Vert>;
@group(0) @binding(3) var<storage, read> tris: array<vec4u>;   // w: 0 wall 1 dripstone 2 water 3 stone 4 ground 5 timber 6 iron
@group(0) @binding(4) var<storage, read> lamps: array<Lamp>;
@group(0) @binding(5) var<storage, read_write> film: array<vec4f>;  // 3 per pixel: light, albedo, normal+depth
@group(0) @binding(6) var<storage, read_write> mist: array<vec4f>;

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
        if (n.count > 0u) {
            for (var i = n.first; i < n.first + n.count; i++) {
                let t = tris[i];
                if (any && t.w == 2u) { continue; }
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
                if (tt > 1e-5 && tt < h.t) {
                    h = Hit(tt, i, u, v);
                    if (any) { return h; }
                }
            }
        } else {
            // the nearer child first
            let c = n.first;
            let a = nodes[c]; let b = nodes[c + 1u];
            let a0 = (a.lo - o) * id; let a1 = (a.hi - o) * id;
            let b0 = (b.lo - o) * id; let b1 = (b.hi - o) * id;
            let al = min(a0, a1); let ah = max(a0, a1);
            let bl = min(b0, b1); let bh = max(b0, b1);
            let ta = max(max(al.x, al.y), max(al.z, 0.0));
            let tb = max(max(bl.x, bl.y), max(bl.z, 0.0));
            let ha = ta <= min(min(ah.x, ah.y), min(ah.z, h.t));
            let hb = tb <= min(min(bh.x, bh.y), min(bh.z, h.t));
            if (ha && hb) {
                let near_a = ta <= tb;
                stack[sp] = select(c, c + 1u, near_a); sp++;
                k = select(c + 1u, c, near_a);
                continue;
            }
            if (ha) { k = c; continue; }
            if (hb) { k = c + 1u; continue; }
        }
        if (sp == 0) { break; }
        sp--;
        k = stack[sp];
    }
    return h;
}
fn sky(d: vec3f) -> vec3f { return V.sky_c.rgb * mix(1.3, 0.7, sqrt(clamp(d.y, 0.0, 1.0))); }
struct Skin { c: vec3f, n: vec3f, ng: vec3f, rough: f32, wet: f32, soft: f32, water: bool };
fn skin(h: Hit, o: vec3f, d: vec3f, px: f32) -> Skin {
    let t = tris[h.tri];
    let a = verts[t.x]; let b = verts[t.y]; let c = verts[t.z];
    let w = 1.0 - h.u - h.v;
    let p = o + d * h.t;
    var ng = normalize(cross(b.pos - a.pos, c.pos - a.pos));
    if (dot(ng, d) > 0.0) { ng = -ng; }
    var n = normalize(a.normal * w + b.normal * h.u + c.normal * h.v);
    if (dot(n, ng) < 0.0) { n = -n; }
    var s = Skin(vec3f(0.35), n, ng, 0.9, 0.0, 0.0, false);
    if (t.w == 2u) {
        s.water = true;
        let q = rock_nd(p * 1.7).xyz * 0.0016 + rock_nd(p * 7.0).xyz * 0.0010;
        s.n = normalize(ng - vec3f(q.x, 0.0, q.z));
        return s;
    }
    if (V.clay == 1u) { return s; }
    if (t.w == 4u) {
        let g = rock_fbm(p * 1.3, 4);
        s.c = mix(vec3f(0.10, 0.12, 0.05), vec3f(0.20, 0.16, 0.10), rock_ss(-0.4, 0.4, g));
        return s;
    }
    let bed = a.bed * w + b.bed * h.u + c.bed * h.v;
    let fresh = a.fresh * w + b.fresh * h.u + c.fresh * h.v;
    let open = a.open * w + b.open * h.u + c.open * h.v;
    var at = CaveAt(p, n, V.bed_up.xyz, bed, fresh, open, a.calcite * w + b.calcite * h.u + c.calcite * h.v,
        a.wet * w + b.wet * h.u + c.wet * h.v, a.dirt * w + b.dirt * h.u + c.dirt * h.v, V.kind, V.rock, 0u, V.seed, px);
    if (t.w == 1u) { at.growth = 1u; }
    if (t.w >= 5u) { at.growth = t.w - 3u; }
    if (t.w == 3u) { at.dirt = rock_ss(0.35, 0.95, n.y) * 0.45; at.calcite = 0.0; at.wet *= 0.6; }
    let r = cave_look(at);
    s.c = r.albedo; s.n = r.normal; s.rough = r.rough; s.wet = r.wet; s.soft = r.through;
    if (dot(s.n, ng) < 0.05) { s.n = normalize(s.n + ng * (0.05 - dot(s.n, ng))); }
    return s;
}
fn around(n: vec3f, z: f32, phi: f32) -> vec3f {
    let s = sqrt(max(0.0, 1.0 - z * z));
    let u = normalize(select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(n.x) > 0.6));
    let x = normalize(cross(u, n));
    return (x * cos(phi) + cross(n, x) * sin(phi)) * s + n * z;
}
fn ggx(n: vec3f, l: vec3f, v: vec3f, rough: f32) -> f32 {
    let hv = normalize(l + v);
    let a2 = pow(max(rough, 0.08), 4.0);
    let nh = max(dot(n, hv), 0.0);
    let dd = nh * nh * (a2 - 1.0) + 1.0;
    let fr = 0.03 + 0.97 * pow(clamp(1.0 - dot(hv, l), 0.0, 1.0), 5.0);
    return min(fr * a2 / (3.14159 * dd * dd) * 0.25 / max(0.15, dot(n, l) + 0.1), 6.0);
}
// Light arriving at p from one lamp, before the surface has its say. xyz direction in l.
struct Arrive { l: vec3f, c: vec3f, far: f32 };
fn lamp(i: u32, p: vec3f) -> Arrive {
    let q = lamps[i];
    if (q.kind > 0.5) {
        let r = sqrt(rnd()) * q.radius; let f = rnd() * 6.2831853;
        let on = q.pos + normalize(around(q.dir, 0.0, f)) * r;
        let e = on - p; let d2 = max(dot(e, e), 0.3); let l = e / sqrt(d2);
        let face = max(dot(l, -q.dir), 0.0);
        return Arrive(l, sky(l) * face * 3.14159 * q.radius * q.radius / d2 / 3.14159, 1e6);
    }
    let on = q.pos + around(vec3f(0.0, 1.0, 0.0), rnd() * 2.0 - 1.0, rnd() * 6.2831853) * q.radius;
    let e = on - p; let d2 = dot(e, e);
    return Arrive(e / sqrt(d2), q.color / max(d2, 0.09), sqrt(d2) - 0.01);
}
fn lit(s: Skin, p: vec3f, v: vec3f, a: Arrive, shine: bool) -> vec3f {
    let wrap = (dot(s.n, a.l) + s.soft) / (1.0 + s.soft);
    if (wrap <= 0.0 || max(a.c.x, max(a.c.y, a.c.z)) < 1e-5) { return vec3f(0.0); }
    let start = p + s.ng * select(0.004, -0.0, false) + a.l * 0.003;
    if (dot(s.ng, a.l) <= 0.0 && s.soft == 0.0) { return vec3f(0.0); }
    if (trace(start, a.l, a.far, true).tri != 0xffffffffu) { return vec3f(0.0); }
    var spec = 0.0;
    if (shine) { spec = ggx(s.n, a.l, v, s.rough) * mix(0.5, 1.0, s.wet); }
    // what comes through the stone comes out warm
    let front = max(dot(s.n, a.l), 0.0);
    let warm = mix(vec3f(1.0), vec3f(1.0, 0.66, 0.36), clamp((wrap - front) / wrap, 0.0, 1.0) * min(1.0, 2.0 * s.soft));
    return a.c * (wrap * s.c * warm + front * spec);
}
fn direct(s: Skin, p: vec3f, v: vec3f, all: bool) -> vec3f {
    var sum = vec3f(0.0);
    if (V.sun_c.x > 0.0) {
        let l = around(normalize(V.sun.xyz), 1.0 - rnd() * V.sun.w, rnd() * 6.2831853);
        sum += lit(s, p, v, Arrive(l, V.sun_c.rgb, 1e6), all);
    }
    if (V.lamps == 0u) { return sum; }
    if (all) {
        for (var i = 0u; i < V.lamps; i++) { sum += lit(s, p, v, lamp(i, p), true); }
    } else {
        let i = min(u32(rnd() * f32(V.lamps)), V.lamps - 1u);
        sum += lit(s, p, v, lamp(i, p), false) * f32(V.lamps);
    }
    return sum;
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
    var alb = vec3f(1.0);
    var guide = vec4f(0.0, 1.0, 0.0, 1e3);
    var seen = false;
    var fog = vec3f(0.0);
    let pix = 2.0 * V.fwd.w / f32(V.size.y);
    var run = 0.0;
    var clear_ray = true;
    var sunk = 0.0;
    var under = false;
    for (var b = 0; b < 6; b++) {
        let h = trace(o, d, 1e4, false);
        let far = min(h.t, 60.0);
        if (b == 0 && V.sun_c.w > 0.0) {
            // one place in the mist along the first ray
            let t = rnd() * far;
            let p = o + d * t;
            var a = vec3f(0.0);
            if (V.sun_c.x > 0.0) {
                let l = normalize(V.sun.xyz);
                if (trace(p, l, 1e6, true).tri == 0xffffffffu) {
                    let g1 = 0.55; let co = dot(l, d);
                    a += V.sun_c.rgb * (1.0 - g1 * g1) / pow(1.0 + g1 * g1 - 2.0 * g1 * co, 1.5) * 0.25;
                }
            }
            if (V.lamps > 0u) {
                let i = min(u32(rnd() * f32(V.lamps)), V.lamps - 1u);
                let e = lamp(i, p);
                if (trace(p, e.l, e.far, true).tri == 0xffffffffu) { a += min(e.c, vec3f(6.0)) * f32(V.lamps) * 0.25; }
            }
            fog = a * far * V.sun_c.w * exp(-t * V.sun_c.w);
            thr *= exp(-far * V.sun_c.w);
        }
        if (h.tri == 0xffffffffu) {
            // slipped through the bed where the water is a hair deep
            if (under) { if (!seen) { alb = vec3f(0.05); } break; }
            // the holes to the sky are lamps already, so only a straight look counts them here
            if (clear_ray || V.lamps == 0u || V.sky_c.w < 0.5) { sum += thr * sky(d) * select(1.0, 0.30, clear_ray && V.lamps > 0u); }
            break;
        }
        run += h.t;
        if (under) { thr *= exp(-h.t * vec3f(0.62, 0.115, 0.095)); }
        let s = skin(h, o, d, max(run * pix * select(5.0, 0.7, clear_ray), 1e-5));
        let p = o + d * h.t;
        if (s.water) {
            let co = abs(dot(d, s.n));
            let fr = 0.02 + 0.98 * pow(clamp(1.0 - co, 0.0, 1.0), 5.0);
            if (rnd() < fr && !under) {
                d = reflect(d, s.n);
                if (d.y < 0.01) { d.y = 0.01; d = normalize(d); }
                o = p + vec3f(0.0, 0.002, 0.0);
            } else {
                if (!under) { d = normalize(refract(d, s.n, 0.75)); under = true; o = p - vec3f(0.0, 0.002, 0.0); }
                else { under = false; o = p + vec3f(0.0, 0.002, 0.0); }
            }
            if (!seen) { guide = vec4f(0.0, 1.0, 0.0, run); }
            continue;
        }
        if (!seen) { seen = true; alb = max(s.c, vec3f(0.02)); guide = vec4f(s.n, run); }
        let got = direct(s, p, -d, clear_ray);
        sum += thr * select(min(got, vec3f(1.6)), got, clear_ray);
        // a wet film mirrors a little of the room
        let co = max(dot(s.n, -d), 0.0);
        let fr = s.wet * (0.02 + 0.98 * pow(clamp(1.0 - co, 0.0, 1.0), 5.0)) * 0.8;
        if (rnd() < fr) {
            d = normalize(reflect(d, s.n) + (vec3f(rnd(), rnd(), rnd()) - 0.5) * s.rough * 0.6);
        } else {
            thr *= s.c;
            d = around(s.n, sqrt(1.0 - rnd()), rnd() * 6.2831853);
        }
        clear_ray = false;
        if (dot(d, s.ng) <= 0.0) { break; }
        o = p + s.ng * 0.003;
        if (b > 2) {
            let k = max(thr.x, max(thr.y, thr.z));
            let keep = clamp(k * 2.5, 0.08, 1.0);
            if (rnd() > keep) { break; }
            thr /= keep;
        }
    }
    if (!(dot(sum, sum) < 1e20) || !(dot(guide.xyz, guide.xyz) < 4.0)) { sum = vec3f(0.0); guide = vec4f(0.0, 1.0, 0.0, 1.0); }
    film[id * 3u] += vec4f(min(sum / alb, vec3f(30.0)), 1.0);
    film[id * 3u + 1u] += vec4f(alb, 1.0);
    film[id * 3u + 2u] += vec4f(guide.xyz, min(guide.w, 1e3));
    mist[id] += vec4f(min(fog, vec3f(6.0)), 1.0);
}
