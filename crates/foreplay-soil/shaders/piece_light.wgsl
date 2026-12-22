// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// foreplay-soil: how light falls on the pieces. Shared by the still renderer (pieces.wgsl) and
// the live one (live.wgsl), which declare what it reads: `g_albedo`, `g_normal`, `g_mat`,
// `g_depth` and `depth_map` (the sun's). Needs wet_look.wgsl and piece_look.wgsl before it.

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

// Light arriving at pixel `p`; `sk` is its sky light, w: how open it is.
fn light(p: vec2<i32>, sk: vec4<f32>) -> vec3<f32> {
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
