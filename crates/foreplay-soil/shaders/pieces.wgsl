// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// foreplay-soil: draws the forest floor piece by piece (src/scatter.rs).
// Passes: surface (what is seen), a sun depth map, one depth map per sky direction gathered
// into soft sky light, then the final lighting.

struct Frame {
    clip: mat4x4<f32>,
    back: mat4x4<f32>,       // clip to world
    eye: vec4<f32>,          // w: exposure
    sun: vec4<f32>,          // direction to the sun, w: strength
    sun_c: vec4<f32>,        // w: canopy openness 0..1
    sky_c: vec4<f32>,        // w: number of sky directions
    size: vec4<f32>,         // wide, high (fine), samples a side, wetness on/off
    sun_clip: mat4x4<f32>,
    sun_map: vec4<f32>,      // texels a side, metres a texel, depth range (m), film (m)
}
struct SkyDir {
    clip: mat4x4<f32>,
    dir: vec4<f32>,          // w: metres a texel
    map: vec4<f32>,          // texels a side, depth range, -, -
}
@group(0) @binding(0) var<uniform> F: Frame;
@group(1) @binding(0) var<uniform> S: SkyDir;

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) aux: f32,
    @location(4) m0: vec4<f32>,
    @location(5) m1: vec4<f32>,
    @location(6) m2: vec4<f32>,
    @location(7) ids: vec2<u32>,
    @location(8) mat: vec2<f32>,
}
struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) aux: f32,
    @location(4) local: vec3<f32>,
    @location(5) mat: vec2<f32>,
    @location(6) @interpolate(flat) ids: vec2<u32>,
    @location(7) scale: f32,
}
fn place(v: VIn) -> vec3<f32> {
    let p = vec4<f32>(v.pos, 1.0);
    return vec3<f32>(dot(v.m0, p), dot(v.m1, p), dot(v.m2, p));
}
@vertex fn vs(v: VIn) -> VOut {
    var o: VOut;
    o.world = place(v);
    o.clip = F.clip * vec4<f32>(o.world, 1.0);
    // normals go by the inverse transpose; the columns are at right angles, so divide by
    // their squared lengths
    let cx = vec3<f32>(v.m0.x, v.m1.x, v.m2.x);
    let cy = vec3<f32>(v.m0.y, v.m1.y, v.m2.y);
    let cz = vec3<f32>(v.m0.z, v.m1.z, v.m2.z);
    o.normal = cx * (v.normal.x / dot(cx, cx)) + cy * (v.normal.y / dot(cy, cy)) + cz * (v.normal.z / dot(cz, cz));
    o.uv = v.uv;
    o.aux = v.aux;
    o.scale = length(cx);
    o.local = v.pos * o.scale;
    o.mat = v.mat;
    o.ids = v.ids;
    return o;
}
@vertex fn vs_sun(v: VIn) -> @builtin(position) vec4<f32> {
    return F.sun_clip * vec4<f32>(place(v), 1.0);
}
@vertex fn vs_sky(v: VIn) -> @builtin(position) vec4<f32> {
    return S.clip * vec4<f32>(place(v), 1.0);
}

// ---- noise
fn hu(q: vec3<i32>) -> f32 {
    var h = u32(q.x) * 374761393u + u32(q.y) * 668265263u + u32(q.z) * 2147483647u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return f32(h >> 8u) / 16777216.0;
}
fn hs(s: u32, k: u32) -> f32 { return hu(vec3<i32>(i32(s & 0xffffu), i32(s >> 16u), i32(k))); }
fn vn(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let q = vec3<i32>(i);
    let a = mix(mix(hu(q), hu(q + vec3<i32>(1, 0, 0)), u.x), mix(hu(q + vec3<i32>(0, 1, 0)), hu(q + vec3<i32>(1, 1, 0)), u.x), u.y);
    let b = mix(mix(hu(q + vec3<i32>(0, 0, 1)), hu(q + vec3<i32>(1, 0, 1)), u.x), mix(hu(q + vec3<i32>(0, 1, 1)), hu(q + vec3<i32>(1, 1, 1)), u.x), u.y);
    return mix(a, b, u.z) * 2.0 - 1.0;
}
fn fb(p: vec3<f32>) -> f32 {
    return 0.5 * vn(p) + 0.25 * vn(p * 2.03 + 3.1) + 0.125 * vn(p * 4.1 + 7.7) + 0.0625 * vn(p * 8.3 + 1.7);
}
fn ss(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
// detail of wavelength `w` metres fades before it is finer than a pixel
fn keep(w: f32, px: f32) -> f32 { return clamp(w / (px * 2.2) - 0.6, 0.0, 1.0); }

struct Surf {
    c: vec3<f32>,
    n: vec3<f32>,
    rough: f32,
    trans: f32,     // share of light let through from behind
    sheen: f32,
}

// Dry soil by layer (2 humus, 3 topsoil, 4 subsoil), the chips in src/horizon.rs.
fn soil_colour(layer: f32, p: vec3<f32>, px: f32) -> vec3<f32> {
    let hum = vec3<f32>(0.0395, 0.0273, 0.0176);
    let top = vec3<f32>(0.0860, 0.0560, 0.0350);
    let sub = vec3<f32>(0.1500, 0.0910, 0.0500);
    let l = layer + 0.22 * vn(p * 170.0) * keep(0.006, px) + 0.16 * vn(p * 60.0);
    var c = mix(hum, top, ss(2.0, 3.0, l));
    c = mix(c, sub, ss(3.15, 4.1, l));
    // crumbs differ: some dark with humus, some pale with grit
    let v = fb(p * 95.0);
    c *= 1.0 + 0.55 * v;
    let grit = ss(0.62, 0.80, vn(p * 900.0)) * keep(0.0011, px);
    c = mix(c, vec3<f32>(0.30, 0.25, 0.19), grit * 0.55 * ss(2.4, 3.4, layer));
    let bits = ss(0.55, 0.75, vn(p * vec3<f32>(420.0, 700.0, 420.0) + 9.0)) * keep(0.002, px);
    c = mix(c, vec3<f32>(0.050, 0.030, 0.017), bits * 0.6);
    return c;
}
fn bump(n: vec3<f32>, p: vec3<f32>, f: f32, amp: f32) -> vec3<f32> {
    let e = 0.35;
    let q = p * f;
    let o = vn(q);
    let g = vec3<f32>(vn(q + vec3<f32>(e, 0.0, 0.0)) - o, vn(q + vec3<f32>(0.0, e, 0.0)) - o, vn(q + vec3<f32>(0.0, 0.0, e)) - o) / e;
    return n - (g - n * dot(g, n)) * amp;
}

fn soil_surf(v: VOut, n0: vec3<f32>, px: f32, p: vec3<f32>, crease: f32) -> Surf {
    var s: Surf;
    s.c = soil_colour(v.mat.x, p, px) * mix(1.12, 0.55, crease);
    var n = bump(n0, p, 420.0, 0.42 * keep(0.0024, px));
    n = bump(n, p, 1100.0, 0.45 * keep(0.0010, px));
    s.n = normalize(n);
    s.rough = 0.92;
    return s;
}

fn leaf_surf(v: VOut, n0: vec3<f32>, upper: bool, px: f32) -> Surf {
    var s: Surf;
    let id = v.ids.y;
    let decay = clamp(v.mat.x, 0.0, 1.0);
    let t = v.uv.x;
    let a = abs(v.uv.y);
    // colours of beech, oak and birch litter: tan, copper, chestnut, a little ochre
    let pick = hs(id, 1u);
    var c = vec3<f32>(0.300, 0.165, 0.072);
    if (pick < 0.30) { c = vec3<f32>(0.260, 0.112, 0.040); }
    else if (pick < 0.52) { c = vec3<f32>(0.185, 0.086, 0.038); }
    else if (pick < 0.72) { c = vec3<f32>(0.390, 0.255, 0.135); }
    else if (pick < 0.78 && decay < 0.35) { c = vec3<f32>(0.470, 0.290, 0.050); }
    c *= 0.80 + 0.45 * hs(id, 2u);
    // rot: first blotches, then a dark grey-brown all over
    let q = vec3<f32>(v.uv.x * 5.0, v.uv.y * 2.2, hs(id, 3u) * 90.0);
    let blot = fb(q * 1.4) + 0.4 * fb(q * 5.0);
    let rot = vec3<f32>(0.066, 0.043, 0.027) * (0.7 + 0.7 * hs(id, 4u));
    c = mix(c, rot, clamp(ss(0.55, 0.0, blot + 0.9 - 1.25 * decay) * 0.85 + ss(0.55, 0.95, decay) * 0.6, 0.0, 0.95));
    c *= 1.0 + 0.20 * fb(q * 3.0 + 4.0);
    let fleck = fb(v.local * 900.0 + hs(id, 6u) * 50.0) * keep(0.002, px);
    c *= 1.0 + 0.45 * fleck;
    c = mix(c, rot, ss(0.30, 0.42, fleck + 0.12 * decay) * 0.6);
    let edge = ss(0.72, 1.0, a) + ss(0.93, 1.0, t);
    c *= 1.0 - 0.35 * edge;
    // veins: midrib and side veins running out and forward
    let side = abs(fract((t - a * 0.27) * 8.5 + select(0.0, 0.5, v.uv.y > 0.0)) - 0.5) * 2.0;
    let w = px / max(v.scale * 0.11, 1e-4);
    let rib = (1.0 - ss(0.02, 0.06 + w * 0.4, a)) * (1.0 - v.aux);
    let vein = ss(0.86 - w, 1.0, side) * (1.0 - ss(0.75, 1.0, a)) * (1.0 - v.aux);
    c = mix(c, c * 1.55 + 0.012, clamp(rib * 0.8 + vein * 0.40, 0.0, 1.0) * (1.0 - 0.6 * decay));
    let net = vn(vec3<f32>(v.uv.x * 120.0, v.uv.y * 34.0, 3.0)) * keep(v.scale / 120.0, px);
    c *= 1.0 + 0.16 * net;
    if (!upper) { c = mix(c, vec3<f32>(dot(c, vec3<f32>(0.33))) * vec3<f32>(1.25, 1.05, 0.80), 0.35) * 1.25; }
    if (v.aux > 0.5) { c = vec3<f32>(0.15, 0.075, 0.035); }
    s.c = c;
    let bend = (side - 0.5) * 0.16 * keep(v.scale * 0.1, px);
    s.n = normalize(bump(n0 + vec3<f32>(bend, 0.0, bend * 0.6), v.local, 260.0, 0.07 * keep(0.004, px)));
    s.rough = mix(0.50, 0.85, decay);
    s.trans = 0.38 * (1.0 - 0.8 * decay);
    return s;
}

fn moss_surf(v: VOut, n0: vec3<f32>, px: f32) -> Surf {
    var s: Surf;
    let id = v.ids.y;
    let old = clamp(v.mat.x, 0.0, 1.0);
    let up = v.aux;
    // tips new and yellow-green, the middle deeper, the feet dead and brown
    var tip = mix(vec3<f32>(0.118, 0.130, 0.030), vec3<f32>(0.180, 0.148, 0.046), ss(0.25, 0.9, old));
    var mid = mix(vec3<f32>(0.048, 0.063, 0.014), vec3<f32>(0.098, 0.078, 0.024), ss(0.3, 1.0, old));
    let foot = vec3<f32>(0.060, 0.038, 0.016);
    let shade = 0.75 + 0.5 * hs(id, 1u);
    let cool = hs(id, 2u);
    tip = tip * mix(vec3<f32>(1.0), vec3<f32>(0.78, 1.0, 1.25), cool * cool * 0.8);
    var c = mix(foot, mid, ss(0.02, 0.38, up));
    c = mix(c, tip, ss(0.40, 1.0, up));
    c *= shade;
    // single dead leaves
    s.c = c;
    s.n = n0;
    s.rough = 0.55;
    s.trans = 0.42;
    s.sheen = 1.0;
    return s;
}

fn wood_surf(v: VOut, n0: vec3<f32>, root: bool, px: f32) -> Surf {
    var s: Surf;
    let id = v.ids.y;
    let along = v.uv.x * v.scale;
    let q = vec3<f32>(along * 60.0, v.uv.y * 9.0, hs(id, 5u) * 40.0);
    if (root) {
        let pale = hs(id, 1u);
        s.c = mix(vec3<f32>(0.115, 0.058, 0.028), vec3<f32>(0.290, 0.190, 0.105), pale * pale);
        s.c *= 1.0 + 0.5 * fb(q * 2.0);
        s.trans = 0.05;
    } else {
        let g = hs(id, 1u);
        s.c = mix(vec3<f32>(0.082, 0.056, 0.038), vec3<f32>(0.205, 0.165, 0.125), g);
        s.c *= 1.0 + 0.7 * fb(q * vec3<f32>(1.0, 2.5, 1.0));
        // bark flaked off here and there, a crust of lichen
        s.c = mix(s.c, vec3<f32>(0.36, 0.25, 0.15), ss(0.22, 0.30, fb(q * 0.7 + 5.0)) * 0.8);
        s.c = mix(s.c, vec3<f32>(0.21, 0.215, 0.165), ss(0.20, 0.26, fb(q * vec3<f32>(1.3, 0.6, 1.0) + 17.0)) * 0.7);
    }
    s.n = normalize(bump(n0, v.local * vec3<f32>(0.35, 1.0, 1.0), 700.0, 0.5 * keep(0.002, px)));
    s.rough = 0.8;
    return s;
}

fn stone_surf(v: VOut, n0: vec3<f32>, px: f32) -> Surf {
    var s: Surf;
    let id = v.ids.y;
    let p = v.local + vec3<f32>(hs(id, 7u) * 3.0);
    let warm = hs(id, 1u);
    var c = mix(vec3<f32>(0.100, 0.094, 0.085), vec3<f32>(0.150, 0.115, 0.080), warm) * (0.65 + 0.6 * hs(id, 2u));
    c *= 1.0 + 0.55 * fb(p * 38.0);
    c *= 1.0 + 0.45 * vn(p * 620.0) * keep(0.0016, px);
    c = mix(c, vec3<f32>(0.28, 0.27, 0.24), ss(0.60, 0.72, vn(p * 340.0)) * 0.35 * keep(0.003, px));
    // lichen crusts, ragged, and soil stain at the foot
    let li = fb(p * 26.0 + 12.0) + 0.35 * vn(p * 190.0);
    c = mix(c, vec3<f32>(0.170, 0.185, 0.130), ss(0.20, 0.30, li) * 0.75 * ss(-0.1, 0.4, n0.y));
    c = mix(c, vec3<f32>(0.030, 0.028, 0.022), ss(0.26, 0.34, fb(p * 31.0 + 40.0)) * 0.6);
    c *= mix(1.0, 0.62, v.aux);
    s.c = c;
    var n = bump(n0, p, 150.0, 0.30);
    n = bump(n, p, 520.0, 0.35 * keep(0.002, px));
    s.n = normalize(n);
    s.rough = 0.78;
    return s;
}

struct GOut {
    @location(0) albedo: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) mat: vec4<f32>,
}
@fragment fn fs(v: VOut) -> GOut {
    let kind = v.ids.x;
    let view = normalize(F.eye.xyz - v.world);
    var n = normalize(v.normal);
    let thin = kind == 2u || kind == 3u || kind == 7u;
    let upper = dot(n, view) > 0.0;
    if (thin && !upper) { n = -n; }
    // width of a pixel out there
    let px = max(length(dpdx(v.world)), length(dpdy(v.world))) * 0.7 + 1e-6;
    var s: Surf;
    if (kind == 0u) {
        var g = v;
        g.mat.x = v.uv.x;
        s = soil_surf(g, n, px, v.world, 0.3);
    } else if (kind == 1u) {
        s = soil_surf(v, n, px, v.local + vec3<f32>(hs(v.ids.y, 1u), hs(v.ids.y, 2u), 0.0) * 3.0, v.aux);
        s.c *= 0.80 + 0.40 * hs(v.ids.y, 3u);
    } else if (kind == 2u) {
        s = leaf_surf(v, n, upper, px);
        // the oldest are eaten to lace between their veins
        let decay = v.mat.x;
        let hole = vn(vec3<f32>(v.uv.x * 11.0, v.uv.y * 4.0, hs(v.ids.y, 9u) * 70.0)) + 0.5 * vn(vec3<f32>(v.uv.x * 34.0, v.uv.y * 12.0, 5.0));
        if (v.aux < 0.5 && abs(v.uv.y) > 0.05 && hole > 1.45 - 1.05 * decay) { discard; }
    } else if (kind == 3u) {
        s = moss_surf(v, n, px);
    } else if (kind == 4u) {
        s = wood_surf(v, n, false, px);
    } else if (kind == 5u) {
        s = wood_surf(v, n, true, px);
    } else if (kind == 6u) {
        s = stone_surf(v, n, px);
    } else {
        s.c = mix(vec3<f32>(0.075, 0.150, 0.022), vec3<f32>(0.120, 0.185, 0.030), hs(v.ids.y, 1u));
        s.c *= 1.0 + 0.30 * (1.0 - ss(0.0, 0.10, abs(v.uv.y))) * (1.0 - v.aux);
        if (v.aux > 0.5) { s.c = vec3<f32>(0.16, 0.13, 0.05); }
        s.n = n;
        s.rough = 0.45;
        s.trans = 0.6;
    }
    var sat = v.mat.y;
    if (kind == 0u) { sat = v.uv.y; }
    var o: GOut;
    o.albedo = vec4<f32>(max(s.c, vec3<f32>(0.0)), s.trans);
    o.normal = vec4<f32>(s.n, sat);
    o.mat = vec4<f32>(s.rough, f32(kind) / 8.0, s.sheen, 1.0);
    return o;
}

// ---- light
@group(2) @binding(0) var g_albedo: texture_2d<f32>;
@group(2) @binding(1) var g_normal: texture_2d<f32>;
@group(2) @binding(2) var g_mat: texture_2d<f32>;
@group(2) @binding(3) var g_depth: texture_depth_2d;
@group(2) @binding(4) var<storage, read_write> sky: array<vec4<f32>>;
@group(2) @binding(5) var depth_map: texture_depth_2d;
@group(2) @binding(6) var picture: texture_storage_2d<rgba8unorm, write>;

fn world_at(p: vec2<i32>, d: f32) -> vec3<f32> {
    let uv = (vec2<f32>(p) + 0.5) / F.size.xy;
    let q = F.back * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    return q.xyz / q.w;
}
// What the canopy lets down from a direction: bright gaps overhead, green-lit leaves around,
// dim trunks and undergrowth toward the horizon.
fn sky_from(d: vec3<f32>) -> vec3<f32> {
    let gap = ss(-0.10, 0.38, fb(d * 3.1 + 2.0)) ;
    let up = ss(0.10, 0.85, d.y);
    let leaves = vec3<f32>(0.20, 0.26, 0.11) * (0.25 + 0.9 * up);
    let open = F.sky_c.rgb * (0.25 + 1.35 * up);
    return mix(leaves, open, gap * 0.85 + 0.15 * up);
}

@compute @workgroup_size(8, 8) fn gather(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = u32(F.size.x);
    if (g.x >= w || g.y >= u32(F.size.y)) { return; }
    let p = vec2<i32>(g.xy);
    let d = textureLoad(g_depth, p, 0);
    if (d >= 1.0) { return; }
    let nn = textureLoad(g_normal, p, 0).xyz;
    let trans = textureLoad(g_albedo, p, 0).w;
    let kind = u32(textureLoad(g_mat, p, 0).y * 8.0 + 0.5);
    let q = world_at(p, d);
    let l = S.dir.xyz;
    let nl = dot(nn, l);
    var lit = max(nl, 0.0) + trans * max(-nl, 0.0);
    if (kind == 3u) { lit = mix(lit, 0.5, 0.35); }
    let side = select(1.0, -1.0, nl < 0.0);
    let o = q + nn * (side * S.dir.w * 1.0) + l * (S.dir.w * 1.1);
    let c = S.clip * vec4<f32>(o, 1.0);
    let tx = vec2<i32>((vec2<f32>(c.x, -c.y) * 0.5 + 0.5) * S.map.x);
    var vis = 1.0;
    if (all(tx >= vec2<i32>(0)) && all(tx < vec2<i32>(i32(S.map.x)))) {
        let gap = (c.z - textureLoad(depth_map, tx, 0)) * S.map.y;
        if (gap > 0.0) {
            // moss and leaves let some through; soil does not
            vis = select(0.0, 0.55 * exp(-gap / 0.0045), thin_kind(kind));
        }
    }
    let i = g.y * w + g.x;
    // where the sky is hidden, the ground around glows a little
    let bounce = vec3<f32>(0.060, 0.050, 0.026);
    sky[i] += vec4<f32>((sky_from(l) * vis + bounce * (1.0 - vis)) * lit, vis);
}
fn thin_kind(k: u32) -> bool { return k == 2u || k == 3u || k == 7u; }

// Dapples: round soft suns through the gaps of the canopy.
fn dapple(q: vec3<f32>) -> f32 {
    let s = F.sun.xyz;
    let x = normalize(cross(s, vec3<f32>(0.0, 0.0, 1.0)));
    let y = cross(x, s);
    let u = vec2<f32>(dot(q, x), dot(q, y));
    let a = vn(vec3<f32>(u * 2.1, 4.0)) + 0.55 * vn(vec3<f32>(u * 5.3, 9.0)) + 0.22 * vn(vec3<f32>(u * 11.0, 2.0));
    let c = 1.0 - 2.0 * F.sun_c.w;
    return ss(c * 0.6 - 0.16, c * 0.6 + 0.24, a);
}
fn ign(p: vec2<f32>) -> f32 { return fract(52.9829189 * fract(0.06711056 * p.x + 0.00583715 * p.y)); }
fn sunlight(q: vec3<f32>, n: vec3<f32>, kind: u32, px: vec2<f32>) -> f32 {
    let c = F.sun_clip * vec4<f32>(q + n * F.sun_map.y * 1.2 + F.sun.xyz * F.sun_map.y * 1.5, 1.0);
    let uv = (vec2<f32>(c.x, -c.y) * 0.5 + 0.5) * F.sun_map.x;
    let top = i32(F.sun_map.x) - 1;
    let spin = ign(px) * 6.2831853;
    // how far the thing is that shades us
    var far = 0.0;
    var hits = 0.0;
    for (var i = 0; i < 10; i++) {
        let r = sqrt((f32(i) + 0.5) / 10.0) * 7.0;
        let a = f32(i) * 2.399963 + spin;
        let t = clamp(vec2<i32>(uv + vec2<f32>(cos(a), sin(a)) * r), vec2<i32>(0), vec2<i32>(top));
        let gap = (c.z - textureLoad(depth_map, t, 0)) * F.sun_map.z;
        if (gap > 0.0) { far += gap; hits += 1.0; }
    }
    if (hits == 0.0) { return 1.0; }
    far /= hits;
    // the sun is half a degree wide, thin leaves up there make it a little softer
    let rad = clamp(far * 0.013 / F.sun_map.y, 0.8, 26.0);
    var s = 0.0;
    for (var i = 0; i < 20; i++) {
        let r = sqrt((f32(i) + 0.5) / 20.0) * rad;
        let a = f32(i) * 2.399963 + spin * 1.7;
        let t = clamp(vec2<i32>(uv + vec2<f32>(cos(a), sin(a)) * r), vec2<i32>(0), vec2<i32>(top));
        let gap = (c.z - textureLoad(depth_map, t, 0)) * F.sun_map.z;
        if (gap <= 0.0) { s += 1.0; }
        else if (thin_kind(kind)) { s += 0.75 * exp(-gap / 0.0035); }
    }
    return s / 20.0;
}

fn tone(c0: vec3<f32>) -> vec3<f32> {
    // a film-like curve: soft toe, long shoulder, colours fade as they brighten
    let c = max(c0, vec3<f32>(0.0));
    let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let d = mix(c, vec3<f32>(l), clamp(l * 0.10, 0.0, 0.5));
    let y = (d * (2.51 * d + 0.03)) / (d * (2.43 * d + 0.59) + 0.14);
    return pow(clamp(y, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

fn light(p: vec2<i32>) -> vec3<f32> {
    let d = textureLoad(g_depth, p, 0);
    if (d >= 1.0) {
        // beyond the patch: the wood behind it, far out of focus
        let r = normalize(world_at(p, 0.5) - F.eye.xyz);
        let trunks = vn(vec3<f32>(normalize(r.xz) * 7.0, r.y * 1.2).xzy);
        let glow = ss(-0.45, 0.25, r.y + 0.10 * fb(r * 4.0));
        return mix(vec3<f32>(0.020, 0.024, 0.012), vec3<f32>(0.110, 0.135, 0.070), glow) * (1.0 + 0.55 * trunks);
    }
    let q = world_at(p, d);
    let ga = textureLoad(g_albedo, p, 0);
    let gn = textureLoad(g_normal, p, 0);
    let gm = textureLoad(g_mat, p, 0);
    let kind = u32(gm.y * 8.0 + 0.5);
    let n = normalize(gn.xyz);
    let v = normalize(F.eye.xyz - q);
    let l = F.sun.xyz;
    let sat = gn.w * F.size.w;
    var alb = ga.rgb;
    var rough = gm.x;
    var film = 0.0;
    if (kind == 3u || kind == 7u) {
        alb = wet_albedo(alb, sat * 0.5, 6.0, 0.85);
    } else if (kind == 6u) {
        alb = wet_albedo(alb, sat, 5.0, 0.75);
    } else {
        alb = wet_albedo(alb, sat, 6.0, 0.70);
    }
    let sk = sky[u32(p.y) * u32(F.size.x) + u32(p.x)] / F.sky_c.w;
    let open = sk.w;
    let spots = dapple(q);
    let sun = F.sun_c.rgb * (F.sun.w * spots) * sunlight(q, n, kind, vec2<f32>(p));
    let nl = dot(n, l);
    // diffuse: front, and through thin things from behind (warmer and more saturated)
    var c = alb * sk.rgb * 2.0;
    c += alb * sun * max(nl, 0.0);
    if (ga.w > 0.0) {
        let through = alb * mix(vec3<f32>(1.0), alb / max(max(alb.r, max(alb.g, alb.b)), 1e-3), 0.6);
        c += through * sun * (ga.w * 1.6 * max(-nl, 0.0));
        if (kind == 3u) { c += through * sun * 0.30; }
    }
    // gloss: a dry sheen, and the water film when wet
    let h = normalize(v + l);
    let nh = max(dot(n, h), 0.0);
    let nv = max(dot(n, v), 0.0);
    let fr = 0.035 + 0.965 * pow(1.0 - max(dot(v, h), 0.0), 5.0);
    let r = max(rough, 0.2);
    let spec = wet_ggx(nh, r) * 0.25 / max(mix(0.25, 1.0, nv), 0.1);
    c += sun * max(nl, 0.0) * spec * fr;
    let rd = reflect(-v, n);
    // a face that mirrors downward sees its neighbours, not the sky
    let up = ss(-0.15, 0.20, rd.y);
    let env = mix(alb * 0.25, sky_from(normalize(vec3<f32>(rd.x, abs(rd.y) + 0.05, rd.z))), up) * open;
    let fe = 0.035 + (1.0 - r) * pow(1.0 - nv, 5.0);
    c += env * fe * (1.0 - r * 0.75);
    if (F.size.w > 0.0) {
        film = F.sun_map.w * wet_ss(0.35, 0.95, sat) * select(1.0, 0.35, kind == 3u);
        c += wet_sheen(n, n, v, l, sat, 0.0, 6.0, 1.0, sun, env);
        let f = wet_film(n, v, film);
        c = c * (1.0 - f) + env * 1.3 * f + sun * max(nl, 0.0) * wet_ggx(nh, 0.13) * 0.012 * wet_film_cover(film);
    }
    return c;
}
@compute @workgroup_size(8, 8) fn finish(@builtin(global_invocation_id) g: vec3<u32>) {
    let k = i32(F.size.z);
    let size = vec2<i32>(F.size.xy) / k;
    let o = vec2<i32>(g.xy);
    if (any(o >= size)) { return; }
    var c = vec3<f32>(0.0);
    for (var j = 0; j < k; j++) {
        for (var i = 0; i < k; i++) {
            // tone each sample, so a bright glint does not eat the pixel
            let s = light(o * k + vec2<i32>(i, j)) * F.eye.w;
            c += s / (1.0 + dot(s, vec3<f32>(0.2, 0.6, 0.1)));
        }
    }
    c /= f32(k * k);
    c = c / max(1.0 - dot(c, vec3<f32>(0.2, 0.6, 0.1)), 0.02);
    let u = (vec2<f32>(o) + 0.5) / vec2<f32>(size) - 0.5;
    c *= 1.0 - 0.45 * dot(u, u);
    textureStore(picture, o, vec4<f32>(tone(c), 1.0));
}
