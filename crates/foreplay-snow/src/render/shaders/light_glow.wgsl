// Precomputed dirty-rect snow heightfield light + glow map (Rgba8Unorm):
//   .r = directional self-shadow along sun (0 occluded .. 1 lit)
//   .g = smooth two-ring horizon AO (0 cavity .. 1 open sky)
//   .b = backlit subsurface glow (sunlit thin rim next to shadowed open cavity)
//   .a = 1.0
struct LgParams {
    rect: vec4u, // x0, y0, width, height in texels
    grid: vec4f, // gn, cell, half, reach
    sun: vec4f,  // sun.x, sun.y, sun.z, 0
}
@group(0) @binding(0) var<uniform> p: LgParams;
@group(0) @binding(1) var height_t: texture_2d<f32>;
@group(0) @binding(2) var light_glow_out: texture_storage_2d<rgba8unorm, write>;

fn h_at(x: vec2f) -> f32 {
    let max_c = i32(p.grid.x) - 1;
    let q = clamp((x + p.grid.z) / p.grid.y, vec2f(0.), vec2f(p.grid.x - 1.001));
    let i = vec2i(q);
    let f = fract(q);
    let i1 = min(i + vec2i(1, 0), vec2i(max_c));
    let i2 = min(i + vec2i(0, 1), vec2i(max_c));
    let i3 = min(i + vec2i(1, 1), vec2i(max_c));
    return mix(
        mix(textureLoad(height_t, i, 0).r, textureLoad(height_t, i1, 0).r, f.x),
        mix(textureLoad(height_t, i2, 0).r, textureLoad(height_t, i3, 0).r, f.x),
        f.y,
    );
}

fn ss(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / (b - a), 0., 1.);
    return t * t * (3. - 2. * t);
}

@compute @workgroup_size(8, 8, 1)
fn cs_light_glow(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= p.rect.z || gid.y >= p.rect.w) {
        return;
    }
    let ix = i32(p.rect.x + gid.x);
    let iy = i32(p.rect.y + gid.y);
    let gn = i32(p.grid.x);
    if (ix >= gn || iy >= gn) {
        return;
    }
    let cell = p.grid.y;
    let half_w = p.grid.z;
    let reach = p.grid.w;
    let xz = vec2f(f32(ix) * cell - half_w, f32(iy) * cell - half_w);
    let y0 = textureLoad(height_t, vec2i(ix, iy), 0).r;

    // 1. Directional self-shadow march toward sun (+ near-rim capture for SSS glow).
    var sh = 1.0;
    var rim = 0.0;
    var t = 0.0155;
    let d = p.sun.xz;
    let k = p.sun.y;
    let py = y0 + 0.003;
    for (var i = 0; i < 16; i++) {
        let x = xz + d * t;
        if (max(abs(x.x), abs(x.y)) > half_w - 0.05) {
            break;
        }
        let dh = h_at(x) - (py + k * t);
        sh = min(sh, 1.0 - ss(-0.13 * t - 0.004, 0.07 * t + 0.006, dh));
        if (t <= 0.25) {
            rim = max(rim, dh * exp(-t * 8.0));
        }
        t = t * 1.36 + 0.004;
        if (t > reach || sh <= 0.01) {
            break;
        }
    }

    // 2. Smooth 10-tap two-ring horizon AO (no screen-space jitter, filters cleanly).
    var o = 0.0;
    var a = 0.0;
    for (var i = 0; i < 10; i++) {
        let r = select(0.19, 0.055, i < 5);
        if (i == 5) {
            a += 0.6;
        }
        a += 1.2566;
        let q = vec2f(cos(a), sin(a)) * r * (0.7 + 0.6 * fract(f32(i) * 0.618));
        let e = clamp((h_at(xz + q) - y0) / length(q), 0.0, 3.0);
        o += e / (1.0 + e);
    }
    let ao = pow(max(clamp(1.0 - o / 10.0 * 1.45, 0.0, 1.0), 1e-5), 1.15);

    // 3. Backlit subsurface glow: sunlit thin rim shading a nearby open cavity.
    let glow = clamp(ss(0.008, 0.11, rim) * (1.0 - sh) * ao, 0.0, 1.0);
    textureStore(light_glow_out, vec2i(ix, iy), vec4f(sh, ao, glow, 1.0));
}
