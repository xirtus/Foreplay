// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// foreplay-causeway: draws a road. `bake` works the surface out on nested squares of ground, the
// finest under the lens; `raise` lays Tessera's stones on top as heights; `light` finds the
// ground along each ray and lights it with a soft sun, the sky over the horizon each point
// really sees, and light from its neighbours; `finish` is the lens and the film.
// Comes after wet_look, piece_look, road_stone and road_surface.

const LEVELS = 8;
struct View {
    eye: vec4<f32>,         // w: tan of half the view height
    fwd: vec4<f32>,         // w: width over height
    right: vec4<f32>,       // w: points a side of the land's grid, 0 without land
    up: vec4<f32>,          // w: near plane
    sun: vec4<f32>,         // w: strength
    sun_c: vec4<f32>,       // w: far plane
    sky_c: vec4<f32>,       // w: clouds, 0 clear .. 1 overcast
    size: vec4<f32>,        // fine width, fine height, samples a side, texels a level
    lens: vec4<f32>,        // blur (fine pixels at infinity), focus distance, exposure, haze
    opts: vec4<f32>,        // tree shade 0..1, wetness on/off, clouds of dust, highest piece (m)
    lie: vec4<f32>,         // hills, bends (m), shift along the road (m), where the land starts;
                            // with land: low corner x, z, cell (m), highest point (m)
    thin_clip: mat4x4<f32>,
    level: array<vec4<f32>, 8>,     // low corner x, z, texel (m), -
}
@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var<uniform> R: Road;
@group(0) @binding(2) var<storage, read> cells: array<PackedCell>;
@group(0) @binding(3) var<storage, read> crack_start: array<u32>;
@group(0) @binding(4) var<storage, read> crack_list: array<u32>;
@group(0) @binding(5) var<storage, read> cracks: array<CrackLine>;
struct Puff { at: vec4<f32>, look: vec4<f32> }    // place, radius; thickness, sunlight reaching it
@group(0) @binding(6) var<storage, read> puffs: array<Puff>;

// ---- the ground, level by level
// how the road lies in the land; the same as src/lie.rs
fn lie_middle(z: f32) -> vec2<f32> {
    let t = z + V.lie.z;
    let a = sin(t * 0.085) + 0.35 * sin(t * 0.19 + 1.0);
    let b = sin(V.lie.z * 0.085) + 0.35 * sin(V.lie.z * 0.19 + 1.0);
    return V.lie.y * vec2<f32>(a - b, 0.085 * cos(t * 0.085) + 0.35 * 0.19 * cos(t * 0.19 + 1.0));
}
fn lie_height(u: f32, z: f32) -> f32 {
    let t = z + V.lie.z;
    let road = 1.25 * sin(t * 0.125) + 0.16 * sin(t * 0.47 + 2.0);
    let turn = -V.lie.y * (0.085 * 0.085 * sin(t * 0.085) + 0.35 * 0.19 * 0.19 * sin(t * 0.19 + 1.0));
    let tilt = clamp(turn * 1.6, -0.06, 0.06) * clamp(u, -V.lie.w, V.lie.w);
    let far = ss(V.lie.w, V.lie.w + 9.0, abs(u));
    let land = 1.5 * sin(u * 0.10 + t * 0.06 + 0.6) + 0.7 * sin(u * 0.17 - t * 0.14) + 0.25 * sin(u * 0.41 + 1.3) * sin(t * 0.36);
    return V.lie.x * (road + tilt + far * land);
}
// the land between two edges of a slope, as steep as it gets (m per m)
fn lie_steep(p: vec2<f32>) -> f32 {
    return length(vec2<f32>(lie_height(p.x + 0.2, p.y) - lie_height(p.x - 0.2, p.y), lie_height(p.x, p.y + 0.2) - lie_height(p.x, p.y - 0.2))) / 0.4;
}

struct Which { level: vec4<u32> }
@group(1) @binding(0) var<uniform> W: Which;
@group(1) @binding(1) var bake_h: texture_storage_2d<r32float, write>;
@group(1) @binding(2) var bake_c: texture_storage_2d<rgba16float, write>;
@group(1) @binding(3) var bake_m: texture_storage_2d<rgba16float, write>;
@group(1) @binding(4) var stones_from_above: texture_depth_2d;
@group(1) @binding(5) var bare_h: texture_2d<f32>;

const TOP = 24.0;           // the maps from above look down from here (m)
const DEEP = 24.0;

@compute @workgroup_size(8, 8)
fn bake(@builtin(global_invocation_id) id: vec3<u32>) {
    let l = V.level[W.level.x];
    if (any(id.xy >= vec2<u32>(u32(V.size.w)))) { return; }
    var h = 0.0;
    var h2 = 0.0;
    var land = 0.0;
    var at_ = vec2<f32>(0.0);
    var c = vec3<f32>(0.0);
    var m = vec4<f32>(0.0);
    var rough = 0.0;
    var water = -9.0;
    for (var k = 0u; k < 4u; k++) {
        let o = vec2<f32>(0.125 + 0.5 * f32(k & 1u) + 0.25 * f32(k >> 1u), 0.125 + 0.5 * f32(k >> 1u) + 0.25 * f32(1u - (k & 1u)));
        var p = l.xy + (vec2<f32>(id.xy) + o) * l.z;
        var s: Skin;
        if (V.right.w > 0.5) {
            let lay = land_skin(p, l.z * 0.7);
            s = lay.skin;
            land += lay.land;
        } else {
            let mid = lie_middle(p.y);
            p.x = (p.x - mid.x) / sqrt(1.0 + mid.y * mid.y);
            s = road_skin(p, l.z * 0.7);
            land += lie_height(p.x, p.y);
            at_ += p;
        }
        h += s.h; h2 += s.h * s.h;
        c += s.c; rough += s.rough;
        m.x += s.sat; m.z += s.kind;
        water = max(water, s.water);
    }
    h *= 0.25;
    // on a slope a hollow runs over its low lip, so less stands in it
    let lip = select(0.07 * lie_steep(at_ * 0.25), 0.0, V.right.w > 0.5);
    let depth = max(water - h - lip, 0.0) * V.opts.y;
    textureStore(bake_h, id.xy, vec4<f32>(h + depth + land * 0.25));
    textureStore(bake_c, id.xy, vec4<f32>(max(c * 0.25, vec3<f32>(0.0)), rough * 0.25));
    // the unevenness inside a texel makes it rougher
    let bumps = sqrt(max(h2 * 0.25 - h * h, 0.0)) / l.z;
    textureStore(bake_m, id.xy, vec4<f32>(m.x * 0.25 * V.opts.y, depth, m.z * 0.25, bumps));
}

@compute @workgroup_size(8, 8)
fn raise(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= vec2<u32>(u32(V.size.w)))) { return; }
    let d = textureLoad(stones_from_above, id.xy, 0);
    let h = textureLoad(bare_h, id.xy, 0).x;
    textureStore(bake_h, id.xy, vec4<f32>(max(h, select(TOP - d * (TOP + DEEP), -99.0, d >= 1.0))));
}

@group(1) @binding(0) var ground_h: texture_2d_array<f32>;
@group(1) @binding(1) var above_h: texture_2d_array<f32>;
@group(1) @binding(2) var ground_c: texture_2d_array<f32>;
@group(1) @binding(3) var ground_m: texture_2d_array<f32>;
@group(1) @binding(4) var g_albedo: texture_2d<f32>;
@group(1) @binding(5) var g_normal: texture_2d<f32>;
@group(1) @binding(6) var g_mat: texture_2d<f32>;
@group(1) @binding(7) var g_depth: texture_depth_2d;
@group(1) @binding(8) var thin_map: texture_depth_2d;
@group(1) @binding(9) var lit_out: texture_storage_2d<rgba16float, write>;

// the finest square of ground that reaches here and is no finer than `px`
fn level_at(p: vec2<f32>, px: f32) -> i32 {
    let n = V.size.w;
    for (var i = 0; i < LEVELS - 1; i++) {
        let l = V.level[i];
        if (l.z * 1.42 < px) { continue; }
        let u = (p - l.xy) / l.z;
        if (all(u > vec2<f32>(2.5)) && all(u < vec2<f32>(n - 3.5))) { return i; }
    }
    return LEVELS - 1;
}
fn height4(t: texture_2d_array<f32>, i: i32, p: vec2<f32>) -> f32 {
    let l = V.level[i];
    let u = clamp((p - l.xy) / l.z - 0.5, vec2<f32>(0.0), vec2<f32>(V.size.w - 1.01));
    let q = vec2<i32>(u);
    let f = u - vec2<f32>(q);
    return mix(mix(textureLoad(t, q, i, 0).x, textureLoad(t, q + vec2<i32>(1, 0), i, 0).x, f.x),
        mix(textureLoad(t, q + vec2<i32>(0, 1), i, 0).x, textureLoad(t, q + vec2<i32>(1, 1), i, 0).x, f.x), f.y);
}
fn above(p: vec2<f32>, px: f32) -> f32 {
    let i = level_at(p, px);
    let l = V.level[i];
    let q = clamp(vec2<i32>((p - l.xy) / l.z), vec2<i32>(0), vec2<i32>(i32(V.size.w) - 1));
    return textureLoad(above_h, q, i, 0).x;
}
fn ground4(t: texture_2d_array<f32>, i: i32, p: vec2<f32>) -> vec4<f32> {
    let l = V.level[i];
    let u = clamp((p - l.xy) / l.z - 0.5, vec2<f32>(0.0), vec2<f32>(V.size.w - 1.01));
    let q = vec2<i32>(u);
    let f = u - vec2<f32>(q);
    return mix(mix(textureLoad(t, q, i, 0), textureLoad(t, q + vec2<i32>(1, 0), i, 0), f.x),
        mix(textureLoad(t, q + vec2<i32>(0, 1), i, 0), textureLoad(t, q + vec2<i32>(1, 1), i, 0), f.x), f.y);
}

// ---- the light around
// a line of trees round the place, seen from far: its height as a sine
fn trees(d: vec3<f32>) -> f32 {
    let a = normalize(d.xz);
    let q = vec3<f32>(a * 5.0, 1.0);
    let gap = ss(0.90, 0.995, abs(a.y)) * select(1.0, 0.0, V.right.w > 0.5);        // the road runs through them
    return (0.115 + 0.060 * fb(q) + 0.030 * fb(q * 5.0) + 0.012 * fb(q * 21.0)) * (1.0 - 0.72 * gap);
}
fn sky(d: vec3<f32>) -> vec3<f32> {
    let up = max(d.y, 0.0);
    var c = V.sky_c.rgb * mix(vec3<f32>(1.9, 1.62, 1.38), vec3<f32>(0.62, 0.80, 1.05), pow(up, 0.42));
    let q = d.xz / (up + 0.14);
    let n = fb(vec3<f32>(q * 0.9, 3.0)) + 0.35 * fb(vec3<f32>(q * 3.7, 9.0));
    let cloud = ss(0.34 - 0.62 * V.sky_c.w, 0.62 - 0.55 * V.sky_c.w, n + 0.22);
    let near_sun = pow(max(dot(d, V.sun.xyz), 0.0), 5.0);
    let grey = V.sky_c.rgb * (1.35 + 0.55 * n) * mix(1.25, 0.95, V.sky_c.w);
    c = mix(c, grey + V.sun_c.rgb * near_sun * 0.9 * (1.0 - V.sky_c.w), cloud);
    return c + V.sun_c.rgb * near_sun * 0.5 * (1.0 - 0.8 * V.sky_c.w);
}
fn around(d: vec3<f32>) -> vec3<f32> {
    let t = trees(d);
    let leaf = 0.55 + 0.9 * fb(vec3<f32>(normalize(d.xz) * 60.0, d.y * 70.0)) + 0.5 * (d.y / max(t, 0.02));
    let facing = 0.6 + 0.4 * dot(normalize(d.xz), normalize(V.sun.xz + 1e-4)) * -1.0;
    let wood = vec3<f32>(0.060, 0.078, 0.028) * leaf * (V.sky_c.rgb * 1.2 + V.sun_c.rgb * V.sun.w * 0.30 * facing);
    let far_haze = V.sky_c.rgb * vec3<f32>(1.1, 1.05, 1.0);
    return mix(mix(wood, far_haze, 0.22), sky(d), ss(-0.004, 0.006, d.y - t));
}
fn ign(p: vec2<f32>) -> f32 { return fract(52.9829189 * fract(0.06711056 * p.x + 0.00583715 * p.y)); }

// shade of a tree beside the road: round soft suns between leaves
fn tree_shade(q: vec3<f32>) -> f32 {
    if (V.opts.x <= 0.0) { return 1.0; }
    let s = V.sun.xyz;
    let x = normalize(cross(s, vec3<f32>(0.0, 0.0, 1.0)));
    let y = cross(x, s);
    let u = vec2<f32>(dot(q, x), dot(q, y));
    let crown = fb(vec3<f32>(u * 0.23, 2.0)) * 1.6;
    let leaves = vn(vec3<f32>(u * 2.6, 4.0)) + 0.8 * vn(vec3<f32>(u * 6.1, 9.0)) + 0.35 * vn(vec3<f32>(u * 13.0, 2.0));
    return 1.0 - V.opts.x * ss(0.10, -0.12, crown + 0.32 * leaves + 0.05);
}
fn thin_shade(q: vec3<f32>, spin: f32) -> f32 {
    let c = V.thin_clip * vec4<f32>(q, 1.0);
    let n = vec2<f32>(textureDimensions(thin_map));
    let uv = (vec2<f32>(c.x, -c.y) * 0.5 + 0.5) * n;
    if (any(uv < vec2<f32>(4.0)) || any(uv > n - 4.0)) { return 1.0; }
    var s = 0.0;
    for (var i = 0; i < 12; i++) {
        let r = sqrt((f32(i) + 0.5) / 12.0) * 2.6;
        let a = f32(i) * 2.399963 + spin;
        s += select(0.0, 1.0, c.z - 0.0006 <= textureLoad(thin_map, vec2<i32>(uv + vec2<f32>(cos(a), sin(a)) * r), 0));
    }
    return s / 12.0;
}
// how much of the sun's disc clears the ground and the stones
fn sun_seen(q: vec3<f32>, px: f32, r0: f32, r1: f32) -> f32 {
    let l0 = V.sun.xyz;
    let x = normalize(cross(l0, vec3<f32>(0.0, 0.0, 1.0)));
    let y = cross(x, l0);
    let a = r1 * 6.2831853;
    let l = normalize(l0 + (x * cos(a) + y * sin(a)) * (0.0060 * sqrt(r0)));
    let flat_ = length(l.xz);
    let texel = V.level[level_at(q.xz, px)].z;
    var t = texel * (0.9 + 0.5 * r0) / max(flat_, 0.2);
    for (var i = 0; i < 44; i++) {
        let p = q + l * t;
        if (p.y > q.y + V.opts.w || t > 2.2) { break; }
        // between texels a steep face would be a stair that shades itself
        let far = max(texel, t * 0.012);
        var h = 0.0;
        if (V.right.w > 0.5) { h = height4(above_h, level_at(p.xz, far), p.xz); } else { h = above(p.xz, far); }
        if (h > p.y) { return 0.0; }
        t += max(texel * 0.75, max(t * 0.09, (p.y - h) * 0.35));
    }
    if (V.right.w > 0.5) {
        // the hills themselves
        t = max(t, max(0.3, texel * 6.0));
        for (var i = 0; i < 48; i++) {
            let p = q + l * t;
            if (p.y > V.lie.w || t > 70.0) { break; }
            let h = height4(ground_h, level_at(p.xz, max(texel, t * 0.008)), p.xz);
            // coarser maps leave out the smaller blocks, so near by they may be a little off
            if (h > p.y + 0.05 + 0.005 * t) { return 0.0; }
            t += max(0.06 + t * 0.04, (p.y - h) * 0.4);
        }
    }
    return 1.0;
}
struct Dome { light: vec3<f32>, open: f32 }
// Sky light: in eight directions, up to which angle the ground hides it. Below that comes the
// light of what hides it.
fn dome(q: vec3<f32>, n: vec3<f32>, alb: vec3<f32>, sunny: f32, px: f32, spin: f32) -> Dome {
    let texel = V.level[level_at(q.xz, px)].z;
    var sum = vec3<f32>(0.0);
    var open = 0.0;
    var all_ = 0.0;
    let ground = alb * (V.sun_c.rgb * V.sun.w * max(V.sun.y, 0.0) * mix(0.35, 0.8, sunny) + V.sky_c.rgb * 1.6) * 0.42;
    for (var k = 0; k < 8; k++) {
        let a = (f32(k) + spin) * 0.78539816;
        let e = vec2<f32>(cos(a), sin(a));
        var t = texel * (1.3 + spin);
        var s = 0.0;
        for (var i = 0; i < 9; i++) {
            let h = above(q.xz + e * t, max(texel, t * 0.10)) - q.y;
            s = max(s, h / sqrt(h * h + t * t) * (1.0 - ss(0.25, 0.9, t)));
            t *= 1.95;
        }
        // three heights of sky in this direction, each weighed by how squarely it falls in
        for (var j = 0; j < 3; j++) {
            let y0 = array<f32, 3>(0.18, 0.52, 0.86)[j];
            let d = vec3<f32>(e * sqrt(1.0 - y0 * y0), y0).xzy;
            let w = max(dot(n, d), 0.0);
            let see = ss(-0.16, 0.16, y0 - s);
            var c = V.sky_c.rgb * mix(vec3<f32>(1.25, 1.12, 1.0), vec3<f32>(0.82, 0.96, 1.15), y0) * mix(1.0, 1.35, V.sky_c.w);
            if (j == 0) { c *= 0.45; }          // trees stand there
            sum += w * mix(ground, c, see);
            open += w * see;
            all_ += w;
        }
    }
    // a face that looks down sees only ground
    return Dome(sum / max(all_, 1.5) * 1.0, open / max(all_, 1.5));
}

struct Spot {
    q: vec3<f32>, n: vec3<f32>, c: vec3<f32>, rough: f32, sat: f32, depth: f32, kind: f32, trans: f32, bumps: f32,
    slope: f32,     // mean square slope of the stones too fine to see from here
}

// `lift` (m): loose things hang over their own feet, which the maps from above cannot tell; light
// is sought from a little outside them
fn shade(s: Spot, z: f32, px: f32, pix: vec2<f32>, lift: f32) -> vec3<f32> {
    let r0 = ign(pix);
    let r1 = ign(pix + vec2<f32>(47.0, 17.0));
    let v = normalize(V.eye.xyz - s.q);
    let l = V.sun.xyz;
    let n = s.n;
    let nl = dot(n, l);
    var sun = tree_shade(s.q) * V.sun.w * (1.0 - 0.93 * V.sky_c.w);
    if (nl > 0.0 || s.trans > 0.0) {
        sun *= thin_shade(s.q + n * 0.002 + l * 0.003, r0 * 6.28);
        // a steep face climbs far within one texel of the map, so start well off it
        let off = select(0.0, 1.2 * V.level[level_at(s.q.xz, px)].z * (1.0 - n.y), V.right.w > 0.5);
        if (sun > 0.0) { sun *= sun_seen(s.q + n * max(max(px * 0.5, lift), off), px, r0, r1); }
    }
    let sunc = V.sun_c.rgb * sun;
    var alb = s.c;
    // water in the pores, then under standing water
    if (s.sat > 0.0) { alb = wet_albedo(alb, s.sat, 6.0, 0.72); }
    let mud = exp(-s.depth * vec3<f32>(38.0, 48.0, 70.0));
    alb = mix(vec3<f32>(0.070, 0.055, 0.038), alb, mud);
    // A rock face under a ledge is open to the side, which the maps from above cannot tell: look
    // from in front of it. The light that comes back to it is that of the ground, not its own.
    let face = select(0.0, 1.0 - abs(n.y), V.right.w > 0.5 && lift > 0.0 && s.trans == 0.0);
    let dm = dome(s.q + n * max(lift, 0.16 * face), n, mix(alb, vec3<f32>(0.17, 0.15, 0.12), 0.7 * face), clamp(sun, 0.0, 1.0), px, r1);
    var c = alb * dm.light * 2.6;
    // rough stone: flatter falloff than a chalk ball
    let front = max(nl, 0.0);
    c += alb * sunc * front * mix(1.0, 1.10 / (0.25 + front), 0.25 * (1.0 - s.sat));
    if (s.trans > 0.0) {
        let through = alb * alb / max(max(alb.r, max(alb.g, alb.b)), 1e-3);
        c += through * sunc * s.trans * 1.5 * max(-nl, 0.0) + through * sunc * s.trans * 0.25;
    }
    let h = normalize(v + l);
    let nv = max(dot(n, v), 0.02);
    let nh = max(dot(n, h), 0.0);
    let spread = clamp(s.bumps * 0.55, 0.0, 0.45);
    let r = clamp(sqrt(s.rough * s.rough + spread * spread), 0.18, 1.0);
    let f = 0.04 + 0.96 * pow(1.0 - max(dot(v, h), 0.0), 5.0);
    let mask = 0.25 / max(mix(nv, 1.0, 0.25 + 0.4 * r) * mix(front, 1.0, 0.25 + 0.4 * r), 0.05);
    c += sunc * front * wet_ggx(nh, r) * mask * f;
    let rd = reflect(-v, n);
    let env = mix(alb * 0.6 * dm.light, around(normalize(vec3<f32>(rd.x, abs(rd.y) + 0.12, rd.z))), ss(-0.1, 0.25, rd.y)) * dm.open;
    c += env * (0.04 + (1.0 - r) * pow(1.0 - nv, 5.0)) * (1.0 - 0.7 * r);
    if (s.sat > 0.05) {
        // a skin of water follows the stones and glints on each of them
        let film = max(s.depth, 0.00045 * wet_ss(0.40, 0.95, s.sat));
        c += wet_sheen(n, n, v, l, s.sat, 0.0, 6.0, 1.0, sunc, env);
        let up = normalize(mix(n, vec3<f32>(0.0, 1.0, 0.0), wet_ss(0.0004, 0.0016, s.depth)));
        // unseen stones still tilt the water towards the eye, so it mirrors less than a flat
        // skin would: the mean Fresnel of a rough water face (Bruneton, Neyret, Holzschuch 2010)
        let tilt = sqrt(s.slope) * (1.0 - wet_ss(0.0004, 0.0016, s.depth));
        let w = (0.025 + 0.975 * pow(1.0 - max(dot(up, v), 0.0), 5.0 * exp(-2.69 * tilt)) / (1.0 + 22.7 * pow(tilt, 1.5))) * wet_film_cover(film);
        var m = reflect(-v, up);
        m.y = abs(m.y) + tilt;
        let mirror = around(normalize(vec3<f32>(m.x, abs(m.y) + 0.004, m.z))) * mix(dm.open, 1.0, wet_ss(0.0004, 0.0016, s.depth));
        c = c * (1.0 - w) + mirror * w;
        c += sunc * wet_ggx(max(dot(up, h), 0.0), sqrt(sqrt(pow(mix(0.20, 0.09, wet_ss(0.0004, 0.0016, s.depth)), 4.0) + 2.0 * tilt * tilt))) * 0.02 / max(nv, 0.12) * 0.25 * wet_film_cover(film)
            / (1.0 + 8.0 * pow(tilt, 1.5));    // the unseen stones also shade each other
    }
    return c;
}

// Clouds of dust between the eye and `far`: soft balls, lumpy inside, lit through and through.
fn dusty_air(behind: vec3<f32>, ray: vec3<f32>, far: f32, cone: f32) -> vec3<f32> {
    let n = u32(V.opts.z);
    if (n == 0u) { return behind; }
    let long = length(ray);
    let r = ray / long;
    var thick = 0.0;
    var glow = vec3<f32>(0.0);
    let c = dot(r, V.sun.xyz);
    let g = 0.62;
    let phase = 0.45 + 0.55 * (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * c, 1.5);
    for (var i = 0u; i < n; i++) {
        let q = puffs[i];
        let o = q.at.xyz - V.eye.xyz;
        let t = dot(o, r);
        let d2 = dot(o, o) - t * t;
        let s = q.at.w * 0.5;
        if (t < 0.0 || d2 > s * s * 9.0) { continue; }
        // the part of the ball in front of what is seen
        let part = clamp(0.5 + (far * long - t) / (s * 2.6), 0.0, 1.0);
        if (part <= 0.0) { continue; }
        let p = V.eye.xyz + r * t;
        let lump = 0.75 + 1.3 * fb(p * 5.5 + f32(i % 7u)) + 0.5 * vn(p * 34.0);
        let k = q.look.x * exp(-0.5 * d2 / (s * s)) * part * max(lump, 0.0);
        thick += k;
        glow += k * (V.sun_c.rgb * V.sun.w * 0.26 * phase * q.look.y + V.sky_c.rgb * 0.85);
    }
    if (thick < 1e-4) { return behind; }
    let through = exp(-thick);
    return behind * through + vec3<f32>(0.52, 0.42, 0.30) * glow / thick * (1.0 - through);
}

@compute @workgroup_size(8, 8)
fn light(@builtin(global_invocation_id) id: vec3<u32>) {
    let pix = vec2<f32>(id.xy) + 0.5;
    if (any(pix > V.size.xy)) { return; }
    let ndc = vec2<f32>(pix.x / V.size.x * 2.0 - 1.0, 1.0 - pix.y / V.size.y * 2.0);
    let ray = V.fwd.xyz + V.right.xyz * (ndc.x * V.eye.w * V.fwd.w) + V.up.xyz * (ndc.y * V.eye.w);
    let cone = 2.0 * V.eye.w / V.size.y;           // a pixel's width at 1 m
    let near = V.up.w;
    let far = V.sun_c.w;
    let d = textureLoad(g_depth, id.xy, 0);
    var z_piece = 1e6;
    if (d < 1.0) { z_piece = near * far / (far - d * (far - near)); }

    // march to the ground
    let on_land = V.right.w > 0.5;
    let top = select(0.34 + 4.1 * V.lie.x, V.lie.w, on_land);
    let slope = select(0.55, 1.15, on_land);        // about as steep as it gets
    var z = near;
    if (V.eye.y > top) { z = select(1e6, (V.eye.y - top) / -ray.y, ray.y < -1e-5); }
    let speed = length(ray.xz);
    var hit = false;
    var back = z;
    var lev = 0;
    if (z < far) {
        for (var i = 0; i < select(260, 480, on_land); i++) {
            let p = V.eye.xyz + ray * z;
            if (z > min(far, z_piece + 0.05) || p.y > top + 0.01 && ray.y > 0.0) { break; }
            lev = level_at(p.xz, z * cone);
            let gap = p.y - height4(ground_h, lev, p.xz);
            if (gap <= 0.0) {
                // past the last map stands the wood
                let e = V.level[LEVELS - 1];
                let u = (p.xz - e.xy) / e.z;
                hit = !on_land || (all(u > vec2<f32>(1.0)) && all(u < vec2<f32>(V.size.w - 1.0)));
                break;
            }
            back = z;
            z += max(gap * 0.75 / (-ray.y + slope * speed), V.level[lev].z * 0.45 / speed);
        }
    }
    if (hit) {
        var a = back;
        for (var i = 0; i < 13; i++) {
            let m = 0.5 * (a + z);
            let p = V.eye.xyz + ray * m;
            if (p.y > height4(ground_h, lev, p.xz)) { a = m; } else { z = m; }
        }
        z = a;      // just outside, or the ground would shade itself
    }
    var out: vec3<f32>;
    var depth = z;
    if (d < 1.0 && z_piece < select(1e6, z, hit) + 0.0004) {
        depth = z_piece;
        var s: Spot;
        s.q = V.eye.xyz + ray * z_piece;
        let ga = textureLoad(g_albedo, id.xy, 0);
        let gn = textureLoad(g_normal, id.xy, 0);
        let gm = textureLoad(g_mat, id.xy, 0);
        s.n = normalize(gn.xyz);
        s.c = ga.rgb;
        s.trans = ga.w;
        s.rough = gm.x;
        s.sat = gn.w * V.opts.y;
        out = shade(s, z_piece, z_piece * cone, pix, 0.005);
    } else if (hit) {
        let px = z * cone;
        var s: Spot;
        s.q = V.eye.xyz + ray * z;
        lev = level_at(s.q.xz, px);
        let e = V.level[lev].z;
        let hx = height4(ground_h, lev, s.q.xz + vec2<f32>(e, 0.0)) - height4(ground_h, lev, s.q.xz - vec2<f32>(e, 0.0));
        let hz = height4(ground_h, lev, s.q.xz + vec2<f32>(0.0, e)) - height4(ground_h, lev, s.q.xz - vec2<f32>(0.0, e));
        s.n = normalize(vec3<f32>(-hx, 2.0 * e, -hz));
        let c = ground4(ground_c, lev, s.q.xz);
        let m = ground4(ground_m, lev, s.q.xz);
        s.c = c.rgb;
        s.rough = c.w;
        s.sat = m.x;
        s.depth = m.y;
        s.kind = m.z;
        s.bumps = m.w;
        // measured on asphalt and gravel; concrete is floated smoother
        s.slope = mix(0.10, 0.04, ss(3.4, 4.0, m.z)) * (1.0 - exp(-e / 0.001));
        out = shade(s, z, px, pix, 0.0);
    } else {
        depth = 1e4;
        out = around(normalize(ray));
    }
    if (depth < 1e3) {
        let r = normalize(ray);
        let air = V.sky_c.rgb * 1.15 + V.sun_c.rgb * 0.35 * pow(max(dot(r, V.sun.xyz), 0.0), 4.0);
        out = mix(air, out, exp(-depth * V.lens.w));
    }
    out = dusty_air(out, ray, depth, cone);
    textureStore(lit_out, id.xy, vec4<f32>(min(out, vec3<f32>(60.0)), depth));
}

// ---- lens and film
@group(1) @binding(0) var lit: texture_2d<f32>;
@group(1) @binding(1) var picture: texture_storage_2d<rgba8unorm, write>;

fn blur_of(z: f32) -> f32 { return V.lens.x * abs(1.0 - V.lens.y / z); }
fn film(c0: vec3<f32>) -> vec3<f32> {
    let c = max(c0, vec3<f32>(0.0));
    let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let d = mix(c, vec3<f32>(l), clamp(l * 0.09, 0.0, 0.5));
    let y = (d * (2.51 * d + 0.03)) / (d * (2.43 * d + 0.59) + 0.14);
    return pow(clamp(y, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}
@compute @workgroup_size(8, 8)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = i32(V.size.z);
    let o = vec2<i32>(id.xy) * n;
    if (any(vec2<f32>(o) >= V.size.xy)) { return; }
    let top = vec2<i32>(V.size.xy) - 1;
    var sum = vec3<f32>(0.0);
    var w = 0.0;
    var mine = 0.0;
    var z = 1e6;
    for (var j = 0; j < n; j++) {
        for (var i = 0; i < n; i++) {
            let t = textureLoad(lit, o + vec2<i32>(i, j), 0);
            // bright specks weigh less, so they do not crawl
            let k = 1.0 / (1.0 + max(t.r, max(t.g, t.b)) * V.lens.z * 0.35);
            sum += t.rgb * k; w += k;
            mine = max(mine, blur_of(t.w));
            z = min(z, t.w);
        }
    }
    let mid = vec2<f32>(o) + 0.5 * f32(n);
    // what is out of focus around here spills over
    var reach = mine;
    for (var i = 0; i < 12; i++) {
        let a = f32(i) * 2.399963;
        let r = V.lens.x * sqrt((f32(i) + 0.5) / 12.0);
        let t = textureLoad(lit, clamp(vec2<i32>(mid + vec2<f32>(cos(a), sin(a)) * r), vec2<i32>(0), top), 0);
        if (t.w < z) { reach = max(reach, min(blur_of(t.w), V.lens.x * 3.0)); }
    }
    if (reach > f32(n) * 0.7) {
        let spin = ign(vec2<f32>(id.xy)) * 6.28;
        for (var i = 0; i < 90; i++) {
            let r = sqrt((f32(i) + 0.5) / 90.0) * reach;
            let a = f32(i) * 2.399963 + spin;
            let t = textureLoad(lit, clamp(vec2<i32>(mid + vec2<f32>(cos(a), sin(a)) * r), vec2<i32>(0), top), 0);
            var b = blur_of(t.w);
            if (t.w > z * 1.02) { b = min(b, mine); }
            if (b + f32(n) * 0.5 < r) { continue; }
            let k = 1.0 / (1.0 + max(t.r, max(t.g, t.b)) * V.lens.z * 0.35) * f32(n * n) / max(b * b, f32(n * n)) * 6.0;
            sum += t.rgb * k; w += k;
        }
    }
    var c = sum / w * V.lens.z;
    let u = (vec2<f32>(o) / V.size.xy - 0.5) * vec2<f32>(V.fwd.w, 1.0);
    c *= 1.0 - 0.16 * dot(u, u);
    let g = (hu(vec3<i32>(vec2<i32>(id.xy), 5)) + hu(vec3<i32>(vec2<i32>(id.xy), 9)) - 1.0) * 0.012;
    textureStore(picture, id.xy, vec4<f32>(film(c) + g, 1.0));
}
