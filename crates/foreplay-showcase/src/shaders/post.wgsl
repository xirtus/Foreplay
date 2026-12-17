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
