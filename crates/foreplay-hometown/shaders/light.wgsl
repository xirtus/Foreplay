// SPDX-License-Identifier: MPL-2.0
// Hometown light: sun and sky through depth maps, lamps room by room, glass, haze, tone.

struct RoomLight {
    lo: vec4f, hi: vec4f,       // world box; lo.w lamp height, hi.w strength
    tint: vec4f,
};
@group(0) @binding(0) var<uniform> sc: Scene;
@group(0) @binding(1) var g_albedo: texture_2d<f32>;
@group(0) @binding(2) var g_normal: texture_2d<f32>;
@group(0) @binding(3) var g_depth: texture_depth_2d;
@group(0) @binding(4) var glass_normal: texture_2d<f32>;
@group(0) @binding(5) var glass_depth: texture_depth_2d;
@group(0) @binding(6) var sun_map: texture_depth_2d;
@group(0) @binding(7) var sky_maps: texture_depth_2d_array;
@group(0) @binding(8) var cmp: sampler_comparison;
@group(0) @binding(9) var<storage, read> sky_views: array<SkyView>;
@group(0) @binding(10) var<storage, read> rooms: array<RoomLight>;
struct SkyView { m: mat4x4f, dir: vec4f };       // w = share of the sky
@group(0) @binding(11) var<uniform> sun_vp: mat4x4f;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

fn sky_hash(p: vec2i) -> f32 {
    var h = bitcast<u32>(p.x) * 0x8da6b343u ^ bitcast<u32>(p.y) * 0xd8163841u;
    h ^= h >> 13u; h *= 0x5bd1e995u; h ^= h >> 15u;
    return f32(h & 0xffffffu) / 16777215.0;
}
fn sky_noise(p: vec2f) -> f32 {
    let c = vec2i(floor(p)); let t = fract(p); let f = t * t * (3.0 - 2.0 * t);
    return mix(mix(sky_hash(c), sky_hash(c + vec2i(1, 0)), f.x), mix(sky_hash(c + vec2i(0, 1)), sky_hash(c + vec2i(1, 1)), f.x), f.y);
}
/// The sky without its clouds: enough for what lights a wall.
fn sky_plain(d: vec3f) -> vec3f {
    var c = mix(sc.horizon.rgb, sc.sky.rgb, smoothstep(-0.05, 0.38, max(d.y, 0.0)));
    let s = max(dot(d, sc.sun_dir.xyz), 0.0);
    return c + sc.sun.rgb * vec3f(0.167, 0.151, 0.118) * (0.35 * pow(s, 4.0) + 0.9 * pow(s, 40.0));
}
fn sky_colour(d: vec3f) -> vec3f {
    let c = sky_plain(d);
    let q = d.xz / max(d.y + 0.16, 0.08);
    let p = vec2f(q.x * 1.1 + 3.0, q.y * 2.3);
    let n = 0.5 * sky_noise(p) + 0.25 * sky_noise(p * 2.03 + 11.0) + 0.15 * sky_noise(p * 4.1 + 5.0) + 0.1 * sky_noise(p * 8.3 + 2.0);
    let cloud = smoothstep(0.47, 0.74, n) * smoothstep(0.02, 0.2, d.y);
    let sun = sc.sun.rgb * 4.0 * smoothstep(0.99985, 0.99993, dot(d, sc.sun_dir.xyz));
    return mix(c, (sc.sun.rgb * 0.13 + sc.horizon.rgb * 0.55), cloud * 0.5) + sun;
}
/// What stands around: trees and roofs beyond the road, for panes to mirror.
fn surroundings(d: vec3f) -> vec3f {
    let sky = sky_colour(normalize(vec3f(d.x, max(d.y, 0.0), d.z)));
    let a = atan2(d.z, d.x) * 9.0;
    let crown = 0.10 + 0.14 * sky_noise(vec2f(a, 1.0)) + 0.05 * sky_noise(vec2f(a * 5.0, 2.0)) + 0.02 * sky_noise(vec2f(a * 23.0, 3.0));
    let lit = 0.45 + 0.55 * max(dot(normalize(vec3f(d.x, 0.0, d.z)), -sc.sun_dir.xyz), 0.0);
    let leaf = vec3f(0.060, 0.080, 0.032) * lit * (0.6 + 0.9 * sky_noise(vec2f(a * 19.0, d.y * 60.0)));
    return mix(sky, leaf, smoothstep(crown + 0.012, crown - 0.012, d.y));
}
fn ign(p: vec2f) -> f32 { return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715)))); }

fn sun_light(p: vec3f, n: vec3f, turn: f32) -> f32 {
    let q = sun_vp * vec4f(p + n * sc.sun.w * 2.2, 1.0);
    let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
    if (max(abs(q.x), abs(q.y)) >= 1.0) { return 1.0; }
    // land beyond the far end of the map still sees whatever stands before it
    let z = min(q.z, 0.99999);
    var lit = 0.0;
    for (var i = 0; i < 10; i++) {
        let r = sqrt((f32(i) + 0.5) / 10.0) * sc.sun_dir.w;
        let a = f32(i) * 2.3999632 + turn * 6.2831853;
        lit += textureSampleCompareLevel(sun_map, cmp, uv + r * vec2f(cos(a), sin(a)), z);
    }
    return lit / 10.0;
}

fn world_at(px: vec2f, d: f32) -> vec3f {
    let ndc = vec4f(px / sc.size.xy * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), d, 1.0);
    let w = sc.inv_view_proj * ndc;
    return w.xyz / w.w;
}

fn near_occlusion(px: vec2f, p: vec3f, n: vec3f, dist: f32, turn: f32) -> f32 {
    let reach = 0.45;
    let r = clamp(reach / dist * sc.size.y * 0.9, 3.0, 90.0);
    var occ = 0.0;
    for (var i = 0; i < 10; i++) {
        let t = (f32(i) + 0.6) / 10.0;
        let a = f32(i) * 2.3999632 + turn * 6.2831853;
        let at = px + r * t * vec2f(cos(a), sin(a));
        if (any(at < vec2f(0.0)) || any(at >= sc.size.xy)) { continue; }
        let v = world_at(at, textureLoad(g_depth, vec2i(at), 0)) - p;
        let l = length(v);
        occ += max(dot(n, v) / max(l, 1e-4) - 0.08, 0.0) * smoothstep(reach * 1.6, reach * 0.4, l);
    }
    return clamp(1.0 - occ * 0.22, 0.0, 1.0);
}

fn shade(px: vec2f, p: vec3f, n: vec3f, albedo: vec4f, metal: f32) -> vec3f {
    let v = normalize(sc.eye.xyz - p);
    let turn = ign(px);
    let dist = distance(sc.eye.xyz, p);
    let ao = near_occlusion(px, p, n, dist, turn);
    let l = sc.sun_dir.xyz;
    let ndl = max(dot(n, l), 0.0);
    var sun = 0.0;
    if (ndl > 0.0) { sun = sun_light(p, n, turn); }
    // the sky, from as many sides as there are maps
    var sky = vec3f(0.0);
    var open_ = 0.0; var all_ = 0.0;
    let count = i32(sc.size.z);
    let e = 0.0016 + 0.0024 * fract(turn * 7.13);
    for (var i = 0; i < count; i++) {
        let w = max(dot(n, sky_views[i].dir.xyz), 0.0) * sky_views[i].dir.w;
        all_ += sky_views[i].dir.w;
        if (w <= 0.0) { continue; }
        let q = sky_views[i].m * vec4f(p + n * 0.09, 1.0);
        let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
        let a = 6.2831853 * fract(turn + f32(i) * 0.618034);
        let lit = select(textureSampleCompareLevel(sky_maps, cmp, uv + e * vec2f(cos(a), sin(a)), i, min(q.z, 0.99999)), 1.0, max(abs(q.x), abs(q.y)) >= 1.0);
        sky += lit * w * sky_plain(sky_views[i].dir.xyz) * 1.35;
        open_ += lit * sky_views[i].dir.w;
    }
    // light from the ground outside and from walls the sky reaches
    let seen = open_ / max(all_, 1e-3);
    let bounce = sc.fill.rgb * (0.25 + 0.75 * seen) * (0.7 - 0.3 * n.y);
    var lamps = vec3f(0.0);
    var shine_lamp = vec3f(0.0);
    for (var i = 0; i < i32(sc.size.w); i++) {
        let r = rooms[i];
        if (any(p < r.lo.xyz) || any(p > r.hi.xyz)) { continue; }
        // a ceiling of lamps: strongest on what faces up, some comes back from the floor
        let h = clamp((r.lo.w - p.y) / max(r.lo.w - r.lo.y, 0.5), 0.0, 1.0);
        let mid = 0.5 * (r.lo.xz + r.hi.xz);
        let off = length((p.xz - mid) / max(r.hi.xz - r.lo.xz, vec2f(1.0)));
        let down = 0.42 + 0.58 * n.y;
        lamps += r.tint.rgb * (r.hi.w * sc.fill.w) * (0.42 + 0.75 * max(down, 0.0)) * (1.12 - 0.45 * off) * (0.72 + 0.28 * h);
        let rv = reflect(-v, n);
        shine_lamp += r.tint.rgb * (r.hi.w * sc.fill.w) * smoothstep(0.35, 0.95, rv.y);
        break;
    }
    let diff = albedo.rgb * (1.0 - metal);
    let f0 = mix(vec3f(0.04), albedo.rgb, metal);
    let hv = normalize(l + v);
    let ndh = max(dot(n, hv), 0.0); let ndv = max(dot(n, v), 1e-3);
    let a2 = pow(max(albedo.a, 0.06), 4.0);
    let d = ndh * ndh * (a2 - 1.0) + 1.0;
    let g = 0.5 / (ndl * sqrt(ndv * ndv * (1.0 - a2) + a2) + ndv * sqrt(ndl * ndl * (1.0 - a2) + a2) + 1e-4);
    let fr = f0 + (1.0 - f0) * pow(1.0 - max(dot(v, hv), 0.0), 5.0);
    let spec = fr * g * a2 / (3.14159 * d * d + 1e-6);
    var c = (diff / 3.14159 + spec) * sc.sun.rgb * ndl * sun * 3.14159;
    c += diff * (sky + bounce + lamps) * ao;
    // reflected sky and lamps on smooth things
    let fv = f0 + (max(vec3f(1.0 - albedo.a), f0) - f0) * pow(1.0 - ndv, 5.0);
    let gloss = 1.0 - smoothstep(0.1, 0.75, albedo.a);
    let rv = reflect(-v, n);
    c += fv * ao * mix(0.35, 1.0, gloss) * (sky_plain(rv) * seen * seen + shine_lamp * 0.8 + bounce);
    // glowing things carry colours above one
    c += max(albedo.rgb - vec3f(1.0), vec3f(0.0));
    return c;
}

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let at = vec2i(pos.xy);
    let d = textureLoad(g_depth, at, 0);
    let far = world_at(pos.xy, 0.9999);
    let view = normalize(far - sc.eye.xyz);
    var c: vec3f;
    var dist = 400.0;
    if (d >= 1.0) {
        c = sky_colour(view);
    } else {
        let p = world_at(pos.xy, d);
        let a = textureLoad(g_albedo, at, 0);
        let n = textureLoad(g_normal, at, 0);
        c = shade(pos.xy, p, normalize(n.xyz), a, n.w);
        dist = distance(p, sc.eye.xyz);
        let h = 1.0 - exp(-dist * sc.horizon.w);
        c = mix(c, sky_colour(normalize(vec3f(view.x, max(view.y, 0.02), view.z))), h);
    }
    // the nearest pane in front
    let gd = textureLoad(glass_depth, at, 0);
    if (gd < d) {
        let g = textureLoad(glass_normal, at, 0);
        // old panes are never quite flat
        let w0 = world_at(pos.xy, gd);
        let bend = vec3f(sky_noise(w0.xy * 2.3 + w0.z), sky_noise(w0.zy * 2.1 + 9.0), sky_noise(w0.xz * 1.9 + 4.0)) - 0.5;
        let n = normalize(normalize(g.xyz) + bend * 0.022);
        let cosv = abs(dot(n, view));
        let f = 0.13 + 0.87 * pow(1.0 - cosv, 5.0);
        let p = world_at(pos.xy, gd);
        let r = reflect(view, n);
        let lit = sun_light(p, n * sign(dot(n, sc.sun_dir.xyz)), ign(pos.xy));
        var mirror = surroundings(r);
        if (r.y < 0.02) { mirror = mix(mirror, vec3f(0.10, 0.10, 0.09), smoothstep(0.02, -0.02, r.y)); }
        // indoors a pane mirrors the dim room, not the sky
        var inside = false;
        for (var i = 0; i < i32(sc.size.w); i++) {
            if (all(sc.eye.xyz > rooms[i].lo.xyz) && all(sc.eye.xyz < rooms[i].hi.xyz)) { inside = true; }
        }
        if (inside) { mirror = sc.fill.rgb * 0.6; }
        c = c * (1.0 - f) * vec3f(0.86, 0.92, 0.90) + f * mirror * mix(0.6, 1.0, lit);
        if (g.w > 0.5) { c = mix(c, vec3f(0.020, 0.026, 0.032) * (1.0 + 2.0 * lit) + f * mirror, 0.93); }
    }
    return vec4f(max(c, vec3f(0.0)), min(d, gd));
}
