// ================================================================== Fernbank grade
// Final pass, ported from foreplay-player fernbank_grade.rs (FernbankGradePass,
// MPL-2.0, same authors): chromatic aberration, CAS sharpening, peripheral
// softness, aerial perspective, radial god rays, split-tone + AgX filmic
// curve, vibrance, vignette and film grain. Differences from the player
// version: the god rays march toward the projected sun (sky pixels only, from
// the depth buffer) instead of a fixed screen anchor, the aerial tint is
// weighted by real distance, the lens is not barrel-distorted, our bloom is
// added before the curve, and the output is exact sRGB.

fn agx_curve(x: vec3f) -> vec3f {
    let v = max(x, vec3f(0.0));
    let u = pow(v, vec3f(1.18));
    return (u * (2.40 * u + 0.08)) / (u * (2.35 * u + 0.62) + 0.18);
}

fn agx_grade(rgb_in: vec3f) -> vec3f {
    var c = max(rgb_in, vec3f(0.0));
    // split-tone: cool sky-lit shadows, warm sunlit highlights
    let luma_in = luminance(c);
    let shadow_w = 1.0 - smoothstep(0.0, 0.34, luma_in);
    let hi_w = smoothstep(0.30, 0.95, luma_in);
    c *= mix(vec3f(1.0), vec3f(0.95, 0.985, 1.06), shadow_w * 0.55);
    c *= mix(vec3f(1.0), vec3f(1.06, 1.01, 0.94), hi_w * 0.50);
    let inset = mat3x3f(
        vec3f(0.842479, 0.042328, 0.042376),
        vec3f(0.078434, 0.878469, 0.078434),
        vec3f(0.079224, 0.079166, 0.879143),
    );
    let outset = mat3x3f(
        vec3f(1.196879, -0.052897, -0.052972),
        vec3f(-0.098021, 1.151903, -0.098043),
        vec3f(-0.099030, -0.098961, 1.151074),
    );
    c = max(outset * agx_curve(inset * c), vec3f(0.0));
    // vibrance lift, weighted toward unsaturated colours
    let l = luminance(c);
    let sat = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
    let vib = 1.0 + (g.grade.x - 1.0) * (1.0 - sat * 0.35);
    return max(mix(vec3f(l), c, vib), vec3f(0.0));
}

fn cas_5tap(center: vec3f, n: vec3f, s: vec3f, e: vec3f, w: vec3f, sharpness: f32) -> vec3f {
    let mn = min(center, min(min(n, s), min(e, w)));
    let mx = max(center, max(max(n, s), max(e, w)));
    let lmn = luminance(mn);
    let lmx = luminance(mx);
    let peak = max(lmx, 1.0);
    let amp = clamp(min(lmn / peak, max(1.0 - lmx / peak, 0.0)) / max(lmx / peak, 1e-4), 0.0, 1.0);
    let wgt = -sqrt(amp) * mix(0.0, 0.155, clamp(sharpness, 0.0, 1.0));
    let sharpened = (center + (n + s + e + w) * wgt) / max(1.0 + 4.0 * wgt, 0.25);
    return clamp(sharpened, mn, mx);
}

fn god_ray_threshold(rgb: vec3f) -> vec3f {
    let l = luminance(rgb);
    let excess = max(l - 0.9, 0.0);
    return rgb * (excess / (0.25 + excess));
}

fn film_grain(px: vec2f) -> f32 {
    let p = floor(px);
    return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715)))) * 2.0 - 1.0;
}

fn hdr_at(uv: vec2f) -> vec3f {
    return textureSampleLevel(t_a, s_clamp, clamp(uv, vec2f(0.0), vec2f(1.0)), 0.0).rgb;
}

// Pannini's way of drawing a wide room: seen on a cylinder from a little behind its axis. The
// corners of the picture stay corners; what is at the sides is no longer stretched.
fn bent(uv: vec2f, d: f32) -> vec2f {
    let corner = g.inv_view_proj * vec4f(1.0, 0.0, 1.0, 1.0);
    let middle = g.inv_view_proj * vec4f(0.0, 0.0, 1.0, 1.0);
    let half = acos(clamp(dot(normalize(corner.xyz / corner.w - g.cam_pos.xyz), normalize(middle.xyz / middle.w - g.cam_pos.xyz)), 0.0, 1.0));
    let q = uv * 2.0 - 1.0;
    let x = q.x * sin(half) / (d + cos(half));
    // the angle whose sin / (d + cos) is x
    let k = x * x;
    let c = (sqrt(max(1.0 + k * (1.0 - d * d), 0.0)) - k * d) / (1.0 + k);
    let y = q.y * cos(half) / (d + cos(half)) * (d + c) / c;
    return vec2f(x * (d + c) / c / tan(half), y) * 0.5 + 0.5;
}

@fragment
fn fs_final(i: FOut) -> @location(0) vec4f {
    var uv = i.uv;
    if (g.grade.w > 0.0) { uv = bent(uv, g.grade.w); }
    let exposure = g.sun_color.w;
    let centered = i.uv * 2.0 - 1.0;
    let r2 = dot(centered, centered);
    let r = sqrt(r2);
    // radial chromatic aberration toward the frame edges
    let ca = centered * (g.lens.x * r2 * 0.5);
    var lin = vec3f(hdr_at(uv + ca).r, hdr_at(uv).g, hdr_at(uv - ca).b);
    // contrast-adaptive sharpening on the cardinal neighbours
    let dims = vec2f(textureDimensions(t_a));
    let px = 1.0 / dims;
    let n_ = hdr_at(uv + vec2f(0.0, -px.y));
    let s_ = hdr_at(uv + vec2f(0.0, px.y));
    let e_ = hdr_at(uv + vec2f(px.x, 0.0));
    let w_ = hdr_at(uv + vec2f(-px.x, 0.0));
    let edge_soft = smoothstep(0.72, 1.38, r) * 0.18;
    lin = cas_5tap(lin, n_, s_, e_, w_, max(g.post.w * (1.0 - edge_soft * 4.5), 0.0));
    lin = mix(lin, (n_ + s_ + e_ + w_) * 0.25, edge_soft * 0.5);
    // bloom
    lin += textureSampleLevel(t_b, s_clamp, uv, 0.0).rgb * 0.06;
    lin *= exposure;

    // sun position on screen
    let s = sun_dir();
    let sc = g.view_proj * vec4f(g.cam_pos.xyz + s * 10000.0, 1.0);
    let sun_front = sc.w > 0.0;
    var sun_uv = vec2f(0.5, -0.4);
    if (sun_front) {
        sun_uv = vec2f(sc.x / sc.w * 0.5 + 0.5, 0.5 - sc.y / sc.w * 0.5);
    }
    let aspect = dims.x / dims.y;
    let to_sun = (sun_uv - uv) * vec2f(aspect, 1.0);
    let dist_sun = length(to_sun);
    let sun_align = exp(-dist_sun * 2.6);

    // distance-weighted aerial perspective: flat, distant regions pick up a
    // cool Rayleigh tint, warmer toward the sun
    let dims_i = vec2i(dims);
    let dc = textureLoad(t_d, clamp(vec2i(uv * dims), vec2i(0), dims_i - 1), 0);
    let lin_d = select(1e6, linear_depth(dc), dc > 0.0);
    let far = smoothstep(250.0, 3500.0, lin_d) * select(1.0, 0.35, dc <= 0.0);
    let lc = length(max(max(n_, s_), max(e_, w_)) - min(min(n_, s_), min(e_, w_))) * exposure;
    let flatness = 1.0 - smoothstep(0.03, 0.22, lc);
    let aerial_t = far * flatness * g.atmo.w;
    let aerial_tint = mix(vec3f(0.80, 0.90, 1.04), vec3f(1.08, 0.97, 0.82), sun_align);
    lin = mix(lin, aerial_tint * max(luminance(lin), 0.18), aerial_t);

    // radial god rays from bright sky toward the sun (only sky pixels emit)
    if (g.lens.w > 0.0 && g.cam_pos.y > 0.0) {
        let steps = 14;
        let march = (sun_uv - uv) * (0.55 / f32(steps));
        var ray_uv = uv + march * ign(i.pos.xy);
        var acc = vec3f(0.0);
        var decay = 1.0;
        var wsum = 0.0;
        for (var k = 0; k < steps; k++) {
            ray_uv += march;
            let tuv = clamp(ray_uv, vec2f(0.0), vec2f(1.0));
            let td = textureLoad(t_d, clamp(vec2i(tuv * dims), vec2i(0), dims_i - 1), 0);
            if (td <= 0.0) {
                let tap = min(hdr_at(tuv) * exposure, vec3f(6.0));
                acc += god_ray_threshold(tap) * decay;
            }
            wsum += decay;
            decay *= 0.86;
        }
        let radial_fade = mix(1.0, 0.25, smoothstep(0.25, 1.25, dist_sun)) * select(0.35, 1.0, sun_front);
        let shaft_contrast = mix(0.88, 1.24, sun_align);
        lin += (acc / max(wsum, 1e-3)) * vec3f(1.08, 0.97, 0.82) * g.lens.w * radial_fade * shaft_contrast;
    }

    // white balance / warmth, then the AgX-style filmic curve
    lin *= vec3f(1.0 + g.grade.z * 0.04, 1.0, 1.0 - g.grade.z * 0.05);
    var m = agx_grade(lin);
    // contrast as a power around mid grey: deepens shadows without crushing
    // them to zero and leaves the shoulder's roll-off intact
    m = 0.18 * pow(max(m, vec3f(0.0)) / 0.18, vec3f(g.grade.y));
    // optical vignette
    m *= 1.0 - g.lens.y * smoothstep(0.32, 1.85, r2);
    m = clamp(m, vec3f(0.0), vec3f(1.0));
    // exact sRGB encode
    var srgb = select(1.055 * pow(m, vec3f(1.0 / 2.4)) - 0.055, m * 12.92, m <= vec3f(0.0031308));
    // luminance film grain (also kills 8-bit sky banding)
    let gl = luminance(srgb);
    let genv = smoothstep(0.02, 0.18, gl) * (1.0 - 0.35 * smoothstep(0.80, 1.0, gl));
    srgb += vec3f(film_grain(i.pos.xy) * g.lens.z * genv);
    return vec4f(clamp(srgb, vec3f(0.0), vec3f(1.0)), 1.0);
}
