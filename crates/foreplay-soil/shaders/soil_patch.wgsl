// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// foreplay-soil close-up renderer. Prepended with wet_look.wgsl and soil_look.wgsl.
// bake: the field's surface plus soil_relief into a fine height map.
// shade: one ray per sample marched over that height map, sun with soft shadows through a
// canopy of moving leaves, sky light with horizon occlusion, moss translucency and sheen, and
// the field's wetness through foreplay-wetness.

struct Frame {
    eye: vec4<f32>,      // xyz, w = vertical field of view tangent
    fwd: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    sun: vec4<f32>,      // direction to the sun, w = strength
    sun_c: vec4<f32>,
    sky_c: vec4<f32>,
    field: vec4<f32>,    // origin x, origin z, cell, n
    bake: vec4<f32>,     // texels across, texel size (m), aspect, samples per side
    look: vec4<f32>,     // exposure, canopy gaps (0..1), wet strength, time
    size: vec4<f32>,     // width, height, 1/width, 1/height
}

@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var field_t: texture_2d_array<f32>;
@group(0) @binding(2) var height_w: texture_storage_2d<r32float, write>;
@group(0) @binding(3) var height_t: texture_2d<f32>;
@group(0) @binding(4) var out_w: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(5) var<storage, read> stones: array<vec4<f32>>;

// Top of any stone over xz (or -1e6): a lumpy, flattened ellipsoid with a pitted face.
fn stone_h(xz: vec2<f32>) -> f32 {
    var best = -1.0e6;
    let count = arrayLength(&stones) / 2u;
    for (var i = 0u; i < count; i = i + 1u) {
        let s0 = stones[2u * i];
        let s1 = stones[2u * i + 1u];
        let d = xz - s0.xz;
        if (dot(d, d) > s0.w * s0.w * 1.5) { continue; }
        let a = atan2(d.y, d.x);
        let r = s0.w * (1.0 + 0.12 * sin(3.0 * a + s0.x * 9.0) + 0.07 * cos(5.0 * a + s0.z * 7.0) + 0.05 * soil_vn(xz * 45.0 + s0.xz * 3.0));
        let d2 = dot(d, d) / (r * r);
        if (d2 >= 1.0) { continue; }
        let dome = sqrt(1.0 - d2);
        let facets = 0.06 * soil_vn(xz * 18.0 + 4.0) + 0.03 * soil_vn(xz * 55.0) + 0.012 * soil_vn(xz * 160.0);
        let h = s0.y + s0.w * s1.x * (dome + facets * smoothstep(0.0, 0.4, dome));
        best = max(best, h);
    }
    return best;
}

fn field_at(xz: vec2<f32>, layer: i32) -> vec4<f32> {
    let n = i32(F.field.w);
    let f = (xz - F.field.xy) / F.field.z - 0.5;
    let i = clamp(vec2<i32>(floor(f)), vec2<i32>(0), vec2<i32>(n - 2));
    let t = clamp(f - vec2<f32>(i), vec2<f32>(0.0), vec2<f32>(1.0));
    let a = textureLoad(field_t, i, layer, 0);
    let b = textureLoad(field_t, i + vec2<i32>(1, 0), layer, 0);
    let c = textureLoad(field_t, i + vec2<i32>(0, 1), layer, 0);
    let d = textureLoad(field_t, i + vec2<i32>(1, 1), layer, 0);
    return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}
fn field_near(xz: vec2<f32>, layer: i32) -> vec4<f32> {
    let n = i32(F.field.w);
    let i = clamp(vec2<i32>(floor((xz - F.field.xy) / F.field.z)), vec2<i32>(0), vec2<i32>(n - 1));
    return textureLoad(field_t, i, layer, 0);
}

// What lies at height y over xz: the layers in place by their boundaries, turned soil above
// them, a stone where its top is the surface.
fn field_mix(xz: vec2<f32>, y: f32) -> SoilMix {
    var m: SoilMix;
    let a = field_at(xz, 0);   // top, base moss, base litter, base humus
    let b = field_at(xz, 1);   // base topsoil, bed, in-place top, turned organic
    let c = field_at(xz, 2);   // sat, film, stone top, loft
    let wob = 0.006 * soil_vn(xz * 40.0) + 0.003 * soil_vn(vec2<f32>(xz.x + xz.y, y) * 120.0);
    m.moss = 0.0; m.litter = 0.0; m.humus = 0.0; m.topsoil = 0.0; m.subsoil = 0.0; m.turned = 0.0; m.stone = 0.0;
    m.moss_depth = max(a.x - a.y, 0.0);
    m.litter_depth = max(a.y - a.z, 0.0);
    m.organic = b.w;
    m.loft = c.w;
    let st = stone_h(xz);
    if (st > -1.0e5 && st > a.x - 0.06 && st >= a.x - 0.0005 && y <= st + 0.003) {
        m.stone = 1.0;
        return m;
    }
    if (a.x - b.z > 0.002 && y > b.z + 0.003) {
        m.turned = 1.0;
        return m;
    }
    let yy = min(y, b.z - 0.0005) + wob * smoothstep(0.004, 0.02, b.z - y);
    if (yy > a.y && a.x - a.y > 0.002 && m.moss_depth > 0.002) { m.moss = 1.0; }
    else if (yy > a.z - 0.0005 && a.y - a.z > 0.0003) { m.litter = 1.0; }
    else if (yy > a.w) { m.humus = 1.0; }
    else if (yy > b.x) { m.topsoil = 1.0; }
    else { m.subsoil = 1.0; }
    // the edge of a moss patch breaks up into the leaves around it
    if (m.moss > 0.0) {
        let edge = smoothstep(0.002, 0.016, m.moss_depth + 0.006 * soil_vn(xz * 25.0));
        m.moss = edge;
        m.litter = 1.0 - edge;
        m.litter_depth = max(m.litter_depth, 0.004);
    }
    return m;
}

fn bspline_w(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>((1.0 - t) * (1.0 - t) * (1.0 - t), 3.0 * t3 - 6.0 * t2 + 4.0, -3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0, t3) / 6.0;
}
fn top_smooth(xz: vec2<f32>) -> f32 {
    let n = i32(F.field.w);
    let f = (xz - F.field.xy) / F.field.z - 0.5;
    let i = vec2<i32>(floor(f));
    let t = f - floor(f);
    let wx = bspline_w(t.x);
    let wy = bspline_w(t.y);
    var h = 0.0;
    for (var y = 0; y < 4; y = y + 1) {
        var row = 0.0;
        for (var x = 0; x < 4; x = x + 1) {
            let c = clamp(i + vec2<i32>(x - 1, y - 1), vec2<i32>(0), vec2<i32>(n - 1));
            row = row + wx[x] * textureLoad(field_t, c, 0, 0).x;
        }
        h = h + wy[y] * row;
    }
    return h;
}

@compute @workgroup_size(8, 8)
fn bake(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = u32(F.bake.x);
    if (id.x >= n || id.y >= n) { return; }
    let xz = F.field.xy + (vec2<f32>(id.xy) + 0.5) * F.bake.y;
    let top = top_smooth(xz);
    let m = field_mix(xz, top);
    // no relief hanging over the lip of a cut: fade it where the field drops steeply
    let e = F.field.z;
    let drop = max(abs(field_at(xz + vec2<f32>(e, 0.0), 0).x - field_at(xz - vec2<f32>(e, 0.0), 0).x),
                   abs(field_at(xz + vec2<f32>(0.0, e), 0).x - field_at(xz - vec2<f32>(0.0, e), 0).x)) / (2.0 * e);
    var h = top + soil_relief(xz, m, F.bake.y) * smoothstep(2.0, 0.8, drop);
    let st = stone_h(xz);
    if (st > top - 0.06) { h = max(h, st); }
    textureStore(height_w, vec2<i32>(id.xy), vec4<f32>(h, 0.0, 0.0, 0.0));
}

fn H(xz: vec2<f32>) -> f32 {
    let n = i32(F.bake.x);
    let f = (xz - F.field.xy) / F.bake.y - 0.5;
    let i = clamp(vec2<i32>(floor(f)), vec2<i32>(0), vec2<i32>(n - 2));
    let t = clamp(f - vec2<f32>(i), vec2<f32>(0.0), vec2<f32>(1.0));
    let a = textureLoad(height_t, i, 0).x;
    let b = textureLoad(height_t, i + vec2<i32>(1, 0), 0).x;
    let c = textureLoad(height_t, i + vec2<i32>(0, 1), 0).x;
    let d = textureLoad(height_t, i + vec2<i32>(1, 1), 0).x;
    return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}
fn inside(xz: vec2<f32>) -> bool {
    let lo = F.field.xy + F.bake.y;
    let hi = F.field.xy + F.field.z * F.field.w - F.bake.y;
    return all(xz > lo) && all(xz < hi);
}

// March a ray over the height map. Returns distance or -1.
fn march(o: vec3<f32>, d: vec3<f32>) -> f32 {
    var t = 0.0;
    var prev_t = 0.0;
    var prev_gap = 1.0;
    let far = 30.0;
    for (var i = 0; i < 600; i = i + 1) {
        let p = o + d * t;
        if (!inside(p.xz)) {
            if (t > 0.5) { return -1.0; }
        }
        let gap = p.y - H(p.xz);
        if (gap < 0.0) {
            // refine between the last point above and this one
            var lo = prev_t;
            var hi = t;
            for (var k = 0; k < 8; k = k + 1) {
                let mid = 0.5 * (lo + hi);
                let q = o + d * mid;
                if (q.y - H(q.xz) < 0.0) { hi = mid; } else { lo = mid; }
            }
            return 0.5 * (lo + hi);
        }
        prev_t = t;
        prev_gap = gap;
        // steps no longer than a bake texel near the ground, longer high above it
        t = t + max(gap * 0.45, F.bake.y * 0.5 + t * 0.0008);
        if (t > far) { break; }
    }
    return -1.0;
}

fn sun_shadow(p: vec3<f32>, l: vec3<f32>) -> f32 {
    var s = 1.0;
    var t = 0.004;
    for (var i = 0; i < 64; i = i + 1) {
        let q = p + l * t;
        if (!inside(q.xz)) { break; }
        let gap = q.y - H(q.xz);
        s = min(s, 10.0 * gap / t);
        if (s < 0.0) { return 0.0; }
        t = t + max(0.003, gap * 0.6 + t * 0.05);
        if (t > 1.5) { break; }
    }
    return clamp(s, 0.0, 1.0);
}

// Sky light reaching p: how open the horizon is around it, at three reaches.
fn sky_open(p: vec3<f32>, n: vec3<f32>) -> f32 {
    var open = 0.0;
    for (var k = 0; k < 8; k = k + 1) {
        let a = f32(k) * 0.785398 + 0.3;
        let dir = vec2<f32>(cos(a), sin(a));
        var rise = -1.0;
        for (var r = 1; r <= 4; r = r + 1) {
            let dist = 0.006 * pow(2.6, f32(r));
            let q = p.xz + dir * dist;
            rise = max(rise, (H(q) - p.y) / dist);
        }
        let tilt = dot(n.xz, dir);
        open = open + clamp(1.0 - max(rise, -tilt) * 0.9, 0.0, 1.0);
    }
    return open / 8.0;
}

// Sunlight through a moving canopy: soft-edged gaps, a little wind.
fn canopy(p: vec3<f32>) -> f32 {
    let l = F.sun.xyz;
    let at = p.xz - l.xz / max(l.y, 0.2) * (12.0 - p.y);
    let t = F.look.w;
    let gaps = soil_vn(at * 0.35 + vec2<f32>(t * 0.02, 0.0)) * 0.6 + soil_vn(at * 1.1 + 3.0) * 0.3 + soil_vn(at * 3.3 + 7.0) * 0.1;
    return smoothstep(0.25 - F.look.y, 0.40 - F.look.y, gaps);
}

fn sky(d: vec3<f32>) -> vec3<f32> {
    let up = clamp(d.y, 0.0, 1.0);
    return mix(F.sky_c.rgb * 1.3, F.sky_c.rgb * 0.7, up);
}

fn ggx(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32) -> f32 {
    let h = normalize(v + l);
    let a = rough * rough;
    let nh = max(dot(n, h), 0.0);
    let d = nh * nh * (a * a - 1.0) + 1.0;
    let D = a * a / (3.14159 * d * d);
    let k = a * 0.5;
    let nv = max(dot(n, v), 0.001);
    let nl = max(dot(n, l), 0.001);
    let G = nv / (nv * (1.0 - k) + k) * nl / (nl * (1.0 - k) + k);
    let f = 0.04 + 0.96 * pow(1.0 - max(dot(h, v), 0.0), 5.0);
    return D * G * f / (4.0 * nv * nl) * nl;
}

fn shade_ray(o: vec3<f32>, d: vec3<f32>, pixel_angle: f32) -> vec3<f32> {
    let t = march(o, d);
    if (t < 0.0) {
        return sky(d) * 0.15;
    }
    let p = o + d * t;
    let pixel_m = max(t * pixel_angle, 0.0003);
    // geometric normal from the field (coarse), the look adds the fine relief
    let e = F.field.z;
    let fx = field_at(p.xz + vec2<f32>(e, 0.0), 0).x - field_at(p.xz - vec2<f32>(e, 0.0), 0).x;
    let fz = field_at(p.xz + vec2<f32>(0.0, e), 0).x - field_at(p.xz - vec2<f32>(0.0, e), 0).x;
    var n0 = normalize(vec3<f32>(-fx, 2.0 * e, -fz));
    // walls of pits: the bake knows them better than the coarse field
    let eb = F.bake.y * 2.0;
    let bx = H(p.xz + vec2<f32>(eb, 0.0)) - H(p.xz - vec2<f32>(eb, 0.0));
    let bz = H(p.xz + vec2<f32>(0.0, eb)) - H(p.xz - vec2<f32>(0.0, eb));
    let nb = normalize(vec3<f32>(-bx, 2.0 * eb, -bz));
    let m = field_mix(p.xz, p.y);
    // on walls the patterns run across the face, not down it: two side projections blended
    let wall = smoothstep(0.75, 0.45, nb.y);
    var s = soil_look(p, n0, m, pixel_m);
    if (wall > 0.0) {
        let wx = abs(nb.x) / (abs(nb.x) + abs(nb.z) + 1e-4);
        let sx = soil_look(vec3<f32>(p.z, p.y, p.y + 0.37), n0, m, pixel_m);
        let sz = soil_look(vec3<f32>(p.x, p.y, p.y + 0.37), n0, m, pixel_m);
        let side_a = mix(sz.albedo, sx.albedo, smoothstep(0.3, 0.7, wx));
        let side_c = mix(sz.cavity, sx.cavity, smoothstep(0.3, 0.7, wx));
        s.albedo = mix(s.albedo, side_a, wall);
        s.cavity = mix(s.cavity, side_c, wall);
    }
    // where the field is steep (pit walls, heap flanks, stone sides), trust the baked shape
    let steep = smoothstep(0.85, 0.55, n0.y);
    var n = normalize(mix(s.normal, nb, steep * 0.8));
    if (m.stone > 0.0) { n = normalize(mix(nb, s.normal, 0.3)); s = soil_look(p, n, m, pixel_m); n = normalize(mix(nb, s.normal, 0.5)); }
    if (wall > 0.5 && m.stone == 0.0) { n = nb; }

    let v = -d;
    let l = F.sun.xyz;
    // wetness of this spot, by what it is made of
    let wet = field_at(p.xz, 2);
    let sat = wet.x * F.look.z;
    let film = wet.y * F.look.z;
    var dark_k = 18.0;
    var dark_full = 0.62;
    var hold = 0.0008;
    if (s.moss > 0.5) { dark_k = 10.0; dark_full = 0.80; hold = 0.0025; }
    if (m.litter > 0.5) { hold = 0.0012; }
    if (m.stone > 0.5) { dark_k = 14.0; dark_full = 0.70; hold = 0.0002; }
    let film_free = max(film - hold, 0.0);
    var albedo = wet_albedo(s.albedo, sat, dark_k, dark_full);
    // wet moss turns greener as its leaves open
    let wm = wet_damp(sat, dark_k) * s.moss;
    albedo = mix(albedo, albedo * vec3<f32>(0.80, 1.18, 0.75), wm);
    let rough = mix(s.rough, s.rough * 0.7, wet_damp(sat, dark_k));

    let nl = max(dot(n, l), 0.0);
    let shadow = sun_shadow(p + n * 0.0015, l) * canopy(p);
    let sun = F.sun_c.rgb * F.sun.w * shadow;
    let open = sky_open(p, n);
    let amb = F.sky_c.rgb * (0.55 + 0.45 * n.y) * open * s.cavity;
    var c = albedo * (sun * nl + amb) / 3.14159 * 3.14159;
    c = c + sun * ggx(n, v, l, rough) * 0.5;
    // light through thin moss shoots and leaf edges, strongest against the sun
    let back = pow(clamp(dot(-v, l), 0.0, 1.0), 3.0) * 0.6 + 0.25 * (1.0 - nl);
    c = c + s.transmit * s.transmit_c * albedo * 3.0 * sun * back * (1.0 - wm * 0.3);
    // velvet sheen on moss tips at grazing views
    let fr = pow(1.0 - max(dot(n, v), 0.0), 3.0);
    c = c + s.sheen * fr * (amb * 0.35 + sun * nl * 0.25) * vec3<f32>(0.9, 1.0, 0.7) * albedo * 4.0;
    // wet: grainy damp sheen and the film's mirror
    let facet = normalize(n + 0.25 * vec3<f32>(soil_vn(p.xz * 900.0), 0.0, soil_vn(p.xz * 870.0 + 3.0)));
    let cover = wet_film_cover(film_free);
    c = c + wet_sheen(n, facet, v, l, sat, cover, dark_k, 0.9, sun, sky(reflect(-v, n)) * open);
    let flat_n = normalize(mix(n, vec3<f32>(0.0, 1.0, 0.0), cover * 0.8));
    let fw = wet_film(flat_n, v, film_free);
    let r = reflect(-v, flat_n);
    let refl = sky(r) * open * 0.7 + F.sun_c.rgb * F.sun.w * shadow * pow(max(dot(r, l), 0.0), 400.0) * 40.0;
    c = c * (1.0 - fw) + refl * fw;
    // forest air: distance haze toward a dim green-grey
    let haze = 1.0 - exp(-max(t - 2.5, 0.0) * 0.045);
    return mix(c, F.sky_c.rgb * vec3<f32>(0.55, 0.62, 0.50), haze);
}

fn agx_ish(x: vec3<f32>) -> vec3<f32> {
    // a gentle filmic curve that keeps dark soil readable and greens from going neon
    let a = x * F.look.x;
    let lum = dot(a, vec3<f32>(0.2126, 0.7152, 0.0722));
    let c = mix(vec3<f32>(lum), a, 0.92);
    let y = c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14);
    return pow(clamp(y, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

@compute @workgroup_size(8, 8)
fn shade(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = u32(F.size.x);
    let h = u32(F.size.y);
    if (id.x >= w || id.y >= h) { return; }
    let ss = i32(F.bake.w);
    var acc = vec3<f32>(0.0);
    let pixel_angle = 2.0 * F.eye.w * F.size.w;
    for (var sy = 0; sy < ss; sy = sy + 1) {
        for (var sx = 0; sx < ss; sx = sx + 1) {
            let j = (vec2<f32>(f32(sx), f32(sy)) + 0.5) / f32(ss);
            let uv = (vec2<f32>(id.xy) + j) * F.size.zw * 2.0 - 1.0;
            let d = normalize(F.fwd.xyz + F.right.xyz * uv.x * F.eye.w * F.bake.z - F.up.xyz * uv.y * F.eye.w);
            acc = acc + shade_ray(F.eye.xyz, d, pixel_angle);
        }
    }
    let c = acc / f32(ss * ss);
    // a soft vignette, as a lens gives
    let uv = vec2<f32>(id.xy) * F.size.zw * 2.0 - 1.0;
    let vig = 1.0 - 0.22 * dot(uv * vec2<f32>(0.8, 1.0), uv * vec2<f32>(0.8, 1.0));
    textureStore(out_w, vec2<i32>(id.xy), vec4<f32>(agx_ish(c * vig), 1.0));
}
