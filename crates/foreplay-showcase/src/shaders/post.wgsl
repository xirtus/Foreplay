// Underwater medium, bloom and final grade. Prepended with common.wgsl.

@group(1) @binding(0) var t_a: texture_2d<f32>;
@group(1) @binding(1) var t_d: texture_depth_2d;
@group(1) @binding(2) var t_b: texture_2d<f32>;
@group(1) @binding(3) var t_d2: texture_depth_2d;

struct FOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_post(@builtin(vertex_index) vi: u32) -> FOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var o: FOut;
    o.pos = vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2f(x, y);
    return o;
}

// Distance along the ray (o + d t) that stays inside an infinite cylinder
// (axis point c, axis dir a, radius r), starting from t = 0. Returns the exit t.
fn cyl_exit(o: vec3f, d: vec3f, c: vec3f, a: vec3f, r: f32) -> f32 {
    let oc = o - c;
    let dp = d - a * dot(d, a);
    let op = oc - a * dot(oc, a);
    let A = dot(dp, dp);
    let B = 2.0 * dot(dp, op);
    let C = dot(op, op) - r * r;
    if (C > 0.0) { return 0.0; }
    let disc = B * B - 4.0 * A * C;
    if (A < 1e-6) { return 1e9; }
    return (-B + sqrt(max(disc, 0.0))) / (2.0 * A);
}

fn sphere_exit(o: vec3f, d: vec3f, c: vec3f, r: f32) -> f32 {
    let oc = o - c;
    let b = dot(oc, d);
    let cc = dot(oc, oc) - r * r;
    if (cc > 0.0) { return 0.0; }
    return -b + sqrt(max(b * b - cc, 0.0));
}

@fragment
fn fs_medium(i: FOut) -> @location(0) vec4f {
    let dims = vec2f(textureDimensions(t_a));
    let px = vec2i(i.uv * dims);
    var col = textureLoad(t_a, px, 0).rgb;
    let ro = g.cam_pos.xyz;
    if (ro.y > 0.2) {
        return vec4f(col, 1.0);
    }
    let d = textureLoad(t_d, px, 0);
    var p: vec3f;
    if (d <= 0.0) {
        p = world_from_screen(i.uv, 1e-6);
    } else {
        p = world_from_screen(i.uv, d);
    }
    let seg = p - ro;
    var tmax = min(length(seg), 2500.0);
    let rd = normalize(seg);
    // the part of the ray below the sea surface
    var t_under = tmax;
    if (rd.y > 0.0) {
        t_under = min(tmax, -ro.y / rd.y);
    }
    // dry part: inside the tunnel tube / domes near the camera
    var dry = 0.0;
    let tc = g.tunnel.xy;
    let rel = vec2f((ro.x - tc.x) / g.tunnel.z, (ro.z - tc.y) / g.tunnel.w);
    let ang = atan2(rel.y, rel.x);
    let axis = vec3f(tc.x + g.tunnel.z * cos(ang), g.tunnel2.x, tc.y + g.tunnel.w * sin(ang));
    let tang = normalize(vec3f(-g.tunnel.z * sin(ang), 0.0, g.tunnel.w * cos(ang)));
    dry = max(dry, cyl_exit(ro, rd, axis, tang, g.tunnel2.y));
    dry = max(dry, sphere_exit(ro, rd, g.dome0.xyz, g.tunnel2.z));
    dry = max(dry, sphere_exit(ro, rd, g.dome1.xyz, g.tunnel2.z));
    let L = max(min(t_under, tmax) - dry, 0.0);
    if (L <= 0.0) {
        return vec4f(col, 1.0);
    }
    let sigma = SEA_SIGMA * 0.75 + vec3f(0.0, 0.004, 0.006);
    let T = exp(-sigma * L);
    let depth_light = exp(-sigma * max(-ro.y, 0.0) * 0.6);
    let amb = SEA_SCATTER * (sun_radiance() * 0.16 * depth_light + vec3f(0.55, 0.62, 0.7) * 0.8) * 1.9;
    col = col * T + amb * (1.0 - T);
    // god rays: march the water segment, sample caustic shafts projected along the sun
    let s = sun_dir();
    var shafts = 0.0;
    let steps = 14;
    let t0 = dry;
    let t1 = min(t_under, tmax);
    let dt = (t1 - t0) / f32(steps);
    for (var k = 0; k < steps; k++) {
        let tt = t0 + (f32(k) + hash12(i.uv * 913.0 + f32(k))) * dt;
        let q = ro + rd * tt;
        let up = max(-q.y, 0.0);
        let sxz = q.xz + s.xz / max(s.y, 0.2) * up;
        let c = caustic(sxz * 0.35, g.cam_pos.w * 0.5);
        shafts += c * exp(-0.09 * up) * exp(-0.06 * tt) * dt;
    }
    col += sun_radiance() * vec3f(0.25, 0.65, 0.75) * shafts * 0.006;
    return vec4f(col, 1.0);
}

@fragment
fn fs_bright(i: FOut) -> @location(0) vec4f {
    // 4x4 box downsample with threshold
    let dims = vec2f(textureDimensions(t_a));
    var c = vec3f(0.0);
    for (var y = 0; y < 2; y++) {
        for (var x = 0; x < 2; x++) {
            let o = (vec2f(f32(x), f32(y)) - 0.5) * 2.0 / dims;
            c += textureSampleLevel(t_a, s_clamp, i.uv + o, 0.0).rgb;
        }
    }
    c *= 0.25;
    let l = luminance(c);
    let k = smoothstep(2.2, 6.0, l);
    return vec4f(min(c * k, vec3f(60.0)), 1.0);
}

fn blur(uv: vec2f, dir: vec2f) -> vec3f {
    let dims = vec2f(textureDimensions(t_a));
    var c = vec3f(0.0);
    var wsum = 0.0;
    for (var k = -12; k <= 12; k++) {
        let w = exp(-f32(k * k) / 50.0);
        c += textureSampleLevel(t_a, s_clamp, uv + dir * f32(k) / dims * 1.5, 0.0).rgb * w;
        wsum += w;
    }
    return c / wsum;
}

@fragment
fn fs_blur_h(i: FOut) -> @location(0) vec4f {
    return vec4f(blur(i.uv, vec2f(1.0, 0.0)), 1.0);
}

@fragment
fn fs_blur_v(i: FOut) -> @location(0) vec4f {
    return vec4f(blur(i.uv, vec2f(0.0, 1.0)), 1.0);
}

// ================================================================== Hyper screen-space optics
// GTAO + coloured SSGI and screen-space contact shadows, ported from
// foreplay-player hyper_shade.wgsl (screen_space_gtao_ssgi,
// screen_space_contact_shadow). Here they run as a pass over the lit HDR
// image: t_a = HDR colour, t_d = final depth, t_d2 = opaque-only depth (so
// water, glass and spray are left alone). Our depth is reverse-Z infinite
// (0 = sky). The radii scale with distance so the island-scale aerials get
// building/tree contact occlusion as well as the street-level shots.

fn ign(xy: vec2f) -> f32 {
    return fract(52.9829189 * fract(dot(xy, vec2f(0.06711056, 0.00583715))));
}

fn ss_pos(xy: vec2i, dims: vec2i) -> vec3f {
    let q = clamp(xy, vec2i(0), dims - 1);
    let d = textureLoad(t_d2, q, 0);
    let uv = (vec2f(q) + 0.5) / vec2f(dims);
    return world_from_screen(uv, max(d, 1e-7));
}

fn pick_grad(a: vec3f, b: vec3f, c: vec3f) -> vec3f {
    let f = c - b;
    let r = b - a;
    return select(r, f, dot(f, f) < dot(r, r));
}

// vec4(bounce rgb, ao)
fn gtao_ssgi(xy: vec2i, dims: vec2i, p: vec3f, n: vec3f, d: f32) -> vec4f {
    // world radius of the occlusion hemisphere grows with distance
    let rad = clamp(d * 0.018, 0.55, 7.0);
    let rad2 = rad * rad;
    let focal = f32(dims.y) * 0.5 * g.view_proj[1][1];
    let screen_r = clamp(rad * focal / max(d, 0.3), 3.0, 72.0);
    let base_angle = 6.2831853 * ign(vec2f(xy));
    let jitter_r = ign(vec2f(xy) + vec2f(11.7, 23.1));
    var occ = 0.0;
    var bounce = vec3f(0.0);
    let N = 10;
    for (var i = 0; i < N; i++) {
        let a = base_angle + (f32(i) + 0.5) * (6.2831853 / f32(N));
        let step_frac = mix(0.22, 1.0, fract(jitter_r + f32(i) * 0.381966));
        let ofs = vec2i(round(vec2f(cos(a), sin(a)) * screen_r * step_frac));
        let sxy = clamp(xy + ofs, vec2i(0), dims - 1);
        let sz = textureLoad(t_d2, sxy, 0);
        if (sz <= 0.0) { continue; }
        let sp = ss_pos(sxy, dims);
        let delta = sp - p;
        let dist2 = dot(delta, delta) / rad2;
        let dirn = delta * inverseSqrt(max(dot(delta, delta), 1e-6));
        let cos_h = dot(n, dirn);
        let elev = clamp((cos_h - 0.10) / 0.90, 0.0, 1.0);
        let range_falloff = 1.0 - smoothstep(0.35, 1.0, dist2);
        let micro = 1.0 / (1.0 + dist2 * 1.4);
        occ += elev * range_falloff * micro;
        if (elev > 0.0) {
            let s_lin = textureLoad(t_a, sxy, 0).rgb;
            let gi_range = 1.0 - smoothstep(0.3, 1.6, dist2);
            let gi_w = elev * max(cos_h, 0.0) * gi_range / (0.35 + dist2);
            bounce += min(s_lin, vec3f(1.8)) * gi_w;
        }
    }
    let raw_ao = 1.0 - occ / f32(N) * 1.75;
    let ao = clamp(raw_ao, 0.30, 1.0);
    let b = min(bounce / f32(N) * 0.85, vec3f(0.65));
    return vec4f(b, ao);
}

// 0 = fully lit, 1 = occluded toward the sun within a short range
fn contact_occlusion(xy: vec2i, dims: vec2i, p: vec3f, d: f32) -> f32 {
    let s = sun_dir();
    let jit = ign(vec2f(xy) + vec2f(17.3, 31.7));
    let max_dist = clamp(d * 0.035, 0.35, 4.0);
    let min_bias = clamp(d * 0.0016, 0.012, 0.35);
    let max_thick = clamp(d * 0.02, 0.22, 3.0);
    var occluded = 0.0;
    let steps = 8;
    for (var i = 0; i < steps; i++) {
        let frac = (f32(i) + 0.35 + 0.65 * jit) / f32(steps);
        let mp = p + s * (frac * frac * max_dist + 0.02);
        let clip = g.view_proj * vec4f(mp, 1.0);
        if (clip.w <= 1e-4) { break; }
        let ndc = clip.xyz / clip.w;
        let suv = ndc.xy * vec2f(0.5, -0.5) + 0.5;
        if (any(suv < vec2f(0.0)) || any(suv > vec2f(1.0))) { break; }
        let sxy = clamp(vec2i(suv * vec2f(dims)), vec2i(0), dims - 1);
        let sz = textureLoad(t_d2, sxy, 0);
        if (sz <= 0.0) { continue; }
        let sp = ss_pos(sxy, dims);
        let delta = length(mp - g.cam_pos.xyz) - length(sp - g.cam_pos.xyz);
        if (delta > min_bias && delta < max_thick) {
            let hit = smoothstep(min_bias, min_bias * 2.4, delta) * (1.0 - smoothstep(max_thick * 0.55, max_thick, delta));
            let border = smoothstep(0.0, 0.03, min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y)));
            occluded = max(occluded, hit * border);
        }
    }
    return occluded;
}

@fragment
fn fs_ao(i: FOut) -> @location(0) vec4f {
    let dims = vec2i(textureDimensions(t_a));
    let xy = vec2i(i.pos.xy);
    let col = textureLoad(t_a, xy, 0).rgb;
    if (g.post.x + g.post.y <= 0.0) {
        return vec4f(col, 1.0);
    }
    let d = textureLoad(t_d2, xy, 0);
    let dfin = textureLoad(t_d, xy, 0);
    // sky, or something transparent (water, glass, spray) drawn over the opaque surface
    if (d <= 0.0 || abs(dfin - d) > d * 1e-4) {
        return vec4f(col, 1.0);
    }
    let p = ss_pos(xy, dims);
    let ro = g.cam_pos.xyz;
    let dist = length(p - ro);
    if (dist > 1600.0) {
        return vec4f(col, 1.0);
    }
    let u = vec2i(1, 0);
    let v = vec2i(0, 1);
    let dx = pick_grad(ss_pos(xy - u, dims), p, ss_pos(xy + u, dims));
    let dy = pick_grad(ss_pos(xy - v, dims), p, ss_pos(xy + v, dims));
    var n = normalize(cross(dy, dx));
    if (dot(n, p - ro) > 0.0) { n = -n; }
    let gi = gtao_ssgi(xy, dims, p, n, dist);
    // split the pixel into its sun-lit and ambient-lit shares so AO only
    // touches the ambient part and contact shadows only the direct part
    let nl = max(dot(n, sun_dir()), 0.0);
    var sh = 1.0;
    if (ro.y > 0.0 || p.y > -0.5) {
        sh = shadow_at(p, n) * cloud_shadow(p);
    }
    let direct = luminance(sun_radiance()) * nl * sh / PI;
    let amb = 0.55;
    let amb_frac = amb / (amb + direct);
    // fog in front of the surface is not occluded
    var trans = 1.0;
    if (ro.y > 0.0 || p.y > 0.0) {
        trans = fog_term(p).trans;
    }
    var contact = 0.0;
    if (nl > 0.02 && sh > 0.05 && dist < 260.0) {
        contact = contact_occlusion(xy, dims, p, dist) * (1.0 - smoothstep(160.0, 260.0, dist));
    }
    let fade = 1.0 - smoothstep(900.0, 1600.0, dist);
    let ao_k = g.post.x * fade * trans;
    var k = 1.0 - amb_frac * (1.0 - gi.a) * ao_k;
    k *= 1.0 - (1.0 - amb_frac) * contact * g.post.y * 0.85 * trans;
    var out = col * k;
    out += col * gi.rgb * g.post.z * (0.35 + 0.3 * amb_frac) * fade * trans;
    return vec4f(out, 1.0);
}

