// Underwater medium, bloom and final grade. Prepended with common.wgsl.

@group(1) @binding(0) var t_a: texture_2d<f32>;
@group(1) @binding(1) var t_d: texture_depth_2d;
@group(1) @binding(2) var t_b: texture_2d<f32>;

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
    return dry;
}

// In-scatter colour of the open water along `rd` at `depth`: deep blue below
// and sideways, bright cyan toward the sunlit surface.
fn sea_inscatter(rd: vec3f, depth: f32) -> vec3f {
    let up = smoothstep(-0.35, 0.7, rd.y);
    let deep = vec3f(0.008, 0.085, 0.20);
    let bright = vec3f(0.09, 0.48, 0.76);
    let mu = dot(rd, sun_dir());
    return mix(deep, bright, up) * (0.85 + 0.6 * hg(mu, 0.55)) * exp(-0.03 * depth) * sun_radiance().g / 5.0;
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

@fragment
fn fs_medium(i: FOut) -> @location(0) vec4f {
    let dims = vec2f(textureDimensions(t_a));
    let px = vec2i(i.uv * dims);
    let src = textureLoad(t_a, px, 0);
    var col = src.rgb;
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
    if (d <= 0.0 && rdv.y > 0.0) {
        // past the end of the sea mesh: the ray still meets the surface
        p = ro + rdv * (-ro.y / rdv.y);
        col = vec3f(0.1);
    }
    if (p.y > -1.6 && rdv.y > 0.0) {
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

fn aces(x: vec3f) -> vec3f {
    // Stephen Hill's fitted ACES (RRT+ODT)
    let m1 = mat3x3f(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777);
    let m2 = mat3x3f(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602);
    let v = m1 * x;
    let a = v * (v + 0.0245786) - 0.000090537;
    let b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return clamp(m2 * (a / b), vec3f(0.0), vec3f(1.0));
}

@fragment
fn fs_final(i: FOut) -> @location(0) vec4f {
    var c = textureSampleLevel(t_a, s_clamp, i.uv, 0.0).rgb;
    let bloom = textureSampleLevel(t_b, s_clamp, i.uv, 0.0).rgb;
    c += bloom * 0.06;
    c *= g.sun_color.w;
    // white balance / warmth
    c *= vec3f(1.0 + g.grade.z * 0.04, 1.0, 1.0 - g.grade.z * 0.05);
    var m = aces(c);
    // saturation + contrast in display space
    let l = luminance(m);
    m = mix(vec3f(l), m, g.grade.x);
    m = clamp((m - 0.5) * g.grade.y + 0.5, vec3f(0.0), vec3f(1.0));
    // vignette
    let d = i.uv - 0.5;
    m *= 1.0 - g.grade.w * dot(d, d) * 1.4;
    // encode sRGB
    let srgb = select(1.055 * pow(m, vec3f(1.0 / 2.4)) - 0.055, m * 12.92, m <= vec3f(0.0031308));
    // tiny dither
    let dither = (hash12(i.pos.xy) - 0.5) / 255.0;
    return vec4f(srgb + dither, 1.0);
}
