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

// Length of the ray ro + rd t (0..tmax) that runs inside the dry tube / domes,
// counted from the start (the camera is either inside or outside them).
fn dry_length(ro: vec3f, rd: vec3f) -> f32 {
    let tc = g.tunnel.xy;
    let rel = vec2f((ro.x - tc.x) / g.tunnel.z, (ro.z - tc.y) / g.tunnel.w);
    let ang = atan2(rel.y, rel.x);
    let axis = vec3f(tc.x + g.tunnel.z * cos(ang), g.tunnel2.x, tc.y + g.tunnel.w * sin(ang));
    let tang = normalize(vec3f(-g.tunnel.z * sin(ang), 0.0, g.tunnel.w * cos(ang)));
    var dry = cyl_exit(ro, rd, axis, tang, g.tunnel2.y);
    dry = max(dry, sphere_exit(ro, rd, g.dome0.xyz, g.tunnel2.z));
    dry = max(dry, sphere_exit(ro, rd, g.dome1.xyz, g.tunnel2.z));
    // out of the ring into the spur and up the passage, or down them into the ring
    return way_exit(ro, rd, dry);
}

// Sunlit tropical water: absorption, blue in-scatter with a bright gradient
// toward the surface, and (optionally) god-ray shafts. `p` is where the ray
// ends (a surface, or a point far along the ray for open water).
fn water_medium(col_in: vec3f, ro: vec3f, p: vec3f, jitter: f32, shafts_on: bool) -> vec3f {
    var col = col_in;
    let seg = p - ro;
    let tmax = min(length(seg), 2500.0);
    let rd = seg / max(length(seg), 1e-4);
    var t_under = tmax;
    if (rd.y > 0.0) {
        t_under = min(tmax, max(-ro.y, 0.0) / rd.y);
    }
    let dry = dry_length(ro, rd);
    let L = max(min(t_under, tmax) - dry, 0.0);
    if (L <= 0.0) {
        return col;
    }
    let sigma = vec3f(0.16, 0.052, 0.036);
    let T = exp(-sigma * L);
    let depth = max(-ro.y, 0.0);
    let up = smoothstep(-0.35, 0.9, rd.y);
    let mu = dot(rd, sun_dir());
    col = col * T + sea_inscatter(rd, depth) * (1.0 - T);
    if (!shafts_on) {
        return col;
    }
    // god rays: march the water segment, sample caustic shafts projected along the sun
    let s = sun_dir();
    var shafts = 0.0;
    let steps = 20;
    let t0 = dry;
    let t1 = min(min(t_under, tmax), dry + 60.0);
    let dt = (t1 - t0) / f32(steps);
    for (var k = 0; k < steps; k++) {
        let tt = t0 + (f32(k) + jitter) * dt;
        let q = ro + rd * tt;
        let upq = max(-q.y, 0.0);
        let sxz = q.xz + s.xz / max(s.y, 0.2) * upq;
        // broad soft shafts: low-frequency caustic sheets, smeared along the light
        let c = caustic(sxz * 0.5, g.cam_pos.w * 0.35) + 0.6 * caustic(sxz * 0.85 + 3.1, g.cam_pos.w * 0.5);
        shafts += c * exp(-0.07 * upq) * exp(-0.045 * (tt - t0)) * dt;
    }
    let toward = 0.6 + 1.6 * pow(max(mu, 0.0), 3.0) + 0.8 * up;
    col += sun_radiance() * vec3f(0.30, 0.80, 1.0) * shafts * 0.035 * toward;
    return col;
}

fn project_uv(q: vec3f) -> vec3f {
    let c = g.view_proj * vec4f(q, 1.0);
    let n = c.xyz / c.w;
    return vec3f(n.x * 0.5 + 0.5, 0.5 - n.y * 0.5, n.z);
}

// Screen-space reflection of the polished walkway. Returns rgb + hit flag.
fn floor_ssr(p: vec3f, r: vec3f, dims: vec2f, jitter: f32) -> vec4f {
    var t_prev = 0.0;
    for (var i = 1; i <= 40; i++) {
        let t = 0.04 + pow(f32(i) + jitter - 0.5, 1.65) * 0.085;
        let q = p + r * t;
        let s = project_uv(q);
        if (s.x < 0.0 || s.y < 0.0 || s.x > 1.0 || s.y > 1.0 || s.z <= 0.0) {
            break;
        }
        let ds = textureLoad(t_d, vec2i(s.xy * dims), 0);
        let lq = linear_depth(s.z);
        let ls = linear_depth(max(ds, 1e-7));
        let thick = max(0.25, (t - t_prev) * 2.0);
        if (lq > ls && lq - ls < thick) {
            // refine
            var a = t_prev;
            var b = t;
            for (var j = 0; j < 6; j++) {
                let m = 0.5 * (a + b);
                let sm = project_uv(p + r * m);
                let dm = textureLoad(t_d, vec2i(sm.xy * dims), 0);
                if (linear_depth(sm.z) > linear_depth(max(dm, 1e-7))) { b = m; } else { a = m; }
            }
            let sh = project_uv(p + r * b);
            let px = vec2i(sh.xy * dims);
            let c = textureLoad(t_a, px, 0).rgb;
            let dh = textureLoad(t_d, px, 0);
            let hp = world_from_screen(sh.xy, max(dh, 1e-7));
            let edge = smoothstep(0.0, 0.06, min(min(sh.x, 1.0 - sh.x), min(sh.y, 1.0 - sh.y)));
            return vec4f(water_medium(c, p, hp, jitter, false), edge);
        }
        t_prev = t;
    }
    return vec4f(0.0);
}

fn sky_over_wave(rd: vec3f) -> vec3f { return vec3f(0.35, 0.75, 0.85) * sun_radiance().g * 0.2 * smoothstep(-0.6, 0.9, rd.y); }
@fragment
fn fs_medium(i: FOut) -> @location(0) vec4f {
    let dims = vec2f(textureDimensions(t_a));
    let px = vec2i(i.uv * dims);
    let src = textureLoad(t_a, px, 0);
    var col = src.rgb;
    let ro = g.cam_pos.xyz;
    let d = textureLoad(t_d, px, 0);
    if (g.dome1.w > 0.0) {
        // a breaking wave rolls over the eye: full of light and of small bubbles
        let q = world_from_screen(i.uv, max(d, 1e-6));
        let rd = normalize(q - ro);
        let far = min(distance(q, ro), 40.0);
        let churn = fbm2(vec2f(dot(rd.xz, vec2f(2.1, 1.3)), rd.y * 2.7) * 1.6 + vec2f(g.cam_pos.w * 0.7, -g.cam_pos.w * 1.1), 4);
        let clear = exp(-vec3f(0.34, 0.16, 0.13) * far * (0.7 + 0.9 * churn));
        let lit = sea_inscatter(rd, g.dome1.w) * 1.1 + sky_over_wave(rd) * (0.10 + 0.22 * churn);
        return vec4f(mix(col, col * clear + lit * (1.0 - clear), smoothstep(0.0, 0.12, g.dome1.w)), 1.0);
    }
    if (ro.y > 0.2) {
        return vec4f(col, 1.0);
    }
    var p: vec3f;
    if (d <= 0.0) {
        p = world_from_screen(i.uv, 1e-6);
    } else {
        p = world_from_screen(i.uv, d);
    }
    // interleaved gradient noise: decorrelated ray-march offsets with little visible grain
    let jitter = fract(52.9829189 * fract(dot(i.pos.xy, vec2f(0.06711056, 0.00583715))));
    if (src.a > 1.5 && d > 0.0) {
        // polished walkway: reflect the arches, LEDs and the bright water
        let gloss = clamp(src.a - 2.0, 0.0, 1.0);
        let rd = normalize(p - ro);
        let wob = vec2f(vnoise(p.xz * 11.0), vnoise(p.xz * 11.0 + 7.3)) - 0.5;
        let n = normalize(vec3f(wob.x * 0.006, 1.0, wob.y * 0.006));
        let r = reflect(rd, n);
        let cosv = clamp(-dot(rd, n), 0.0, 1.0);
        let F = 0.03 + 0.97 * pow(1.0 - cosv, 5.0);
        let env = water_medium(vec3f(0.0), p, p + r * 80.0, jitter, false);
        let h = floor_ssr(p + n * 0.01, r, dims, jitter);
        let refl = mix(env, h.rgb, h.a);
        col += refl * F * gloss;
    }
    let rdv = normalize(p - ro);
    // up through a dome that stands out of the sea: nothing but air
    let air = dry_length(ro, rdv);
    if (ro.y + rdv.y * air > 0.0) {
        return vec4f(col, 1.0);
    }
    if (d <= 0.0 && rdv.y > 0.0) {
        // past the end of the sea mesh: the ray still meets the surface
        p = ro + rdv * (-ro.y / rdv.y);
        col = vec3f(0.1);
    }
    if (p.y > -1.6 && rdv.y > 0.0 && dry_length(ro, rdv) < distance(p, ro) - 0.1) {
        // the sea surface seen from below: outside Snell's window it mirrors the
        // deep water (match the open-water in-scatter so it meets the far haze
        // seamlessly); inside the window it is bright, brightest toward the sun
        let mu = dot(rdv, sun_dir());
        let sw = smoothstep(-1.6, -0.7, p.y);
        let lum = luminance(col);
        var surf = sea_inscatter(rdv, max(-ro.y, 0.0)) * (0.95 + 0.5 * lum / (lum + 0.15));
        surf += vec3f(0.35, 0.80, 0.95) * smoothstep(0.55, 0.85, rdv.y) * (0.5 + 1.5 * pow(max(mu, 0.0), 4.0)) * sun_radiance().g / 5.0 * (0.7 + 0.6 * lum);
        col = mix(col, surf, 0.8 * sw);
    }
    col = water_medium(col, ro, p, jitter, true);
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

