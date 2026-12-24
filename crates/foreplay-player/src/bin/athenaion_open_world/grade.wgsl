// SPDX-License-Identifier: MPL-2.0
// Athenaion Greek Open World — ForeplaySR-Lite Post-Process:
// Edge-Preserving CAS, 4-Tap Highlight Bloom, Screen-Space Sun God-Rays,
// AgX Filmic Tone Curve, Split-Toning, Vignette & Perceptual Micro-Grain.

struct GradeUniforms {
    // x: lens_k1 (0.0 in 3P, subtle ~0.032 in 1P), y: exposure, z: vignette_strength, w: dst_is_srgb
    params0: vec4f,
    // x: bloom_strength, y: cas_strength, z: first_person, w: time_sec
    params1: vec4f,
    // x: sun_uv_x, y: sun_uv_y, z: sun_forward (0..1), w: aspect
    sun_screen: vec4f,
}

@group(0) @binding(0) var<uniform> u: GradeUniforms;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var hdr_sampler: sampler;

struct VertexOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_grade(@builtin(vertex_index) idx: u32) -> VertexOut {
    let uv = vec2f(f32((idx << 1u) & 2u), f32(idx & 2u));
    let pos = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    return VertexOut(pos, uv);
}

// Edge-preserving Brown-Conrady radial barrel curvature (zero black borders)
fn remap_lens(uv: vec2f, k1: f32) -> vec2f {
    let k = max(k1, 0.0);
    if (k <= 0.0001) {
        return uv;
    }
    let p = uv * 2.0 - 1.0;
    let r2 = dot(p, p);
    let scale = 1.0 + 2.0 * k;
    let distorted = p * ((1.0 + k * r2) / scale);
    return clamp(distorted * 0.5 + 0.5, vec2f(0.0), vec2f(1.0));
}

// Edge-preserving FidelityFX-style Contrast Adaptive Sharpening (CAS) in HDR linear space
fn apply_cas_5tap(
    center: vec3f,
    n: vec3f,
    s: vec3f,
    e: vec3f,
    w: vec3f,
    sharpness: f32,
) -> vec3f {
    let mn = min(center, min(min(n, s), min(e, w)));
    let mx = max(center, max(max(n, s), max(e, w)));
    let inv_mx = 1.0 / max(mx, vec3f(1e-4));
    let amp = sqrt(clamp(min(mn, vec3f(2.0) - mx) * inv_mx, vec3f(0.0), vec3f(1.0)));
    let peak = -1.0 / mix(8.0, 5.0, clamp(sharpness, 0.0, 1.0));
    let wt = amp * peak;
    let rcp = 1.0 / (vec3f(1.0) + 4.0 * wt);
    let sharpened = (center + (n + s + e + w) * wt) * rcp;
    // Subtle edge-preserving local contrast micro-lift (clamped to avoid ringing)
    let avg_nbr = (n + s + e + w) * 0.25;
    let detail = clamp(center - avg_nbr, vec3f(-0.12), vec3f(0.12));
    return max(sharpened + detail * (0.14 * clamp(sharpness, 0.0, 1.0)), vec3f(0.0));
}

// AgX-inspired filmic curve + warm Mediterranean highlights / cool Aegean shadow split-toning
fn agx_filmic_grade(hdr_in: vec3f, exposure: f32) -> vec3f {
    let exposed = max(hdr_in * exposure, vec3f(0.0));

    // AgX inset matrix (softens chromaticity roll-off in intense sunlight & water glints)
    let inset = mat3x3f(
        vec3f(0.84247906, 0.04232824, 0.04237565),
        vec3f(0.07843360, 0.87846864, 0.07843360),
        vec3f(0.07922375, 0.07916613, 0.87914297),
    );
    let outset = mat3x3f(
        vec3f(1.19687900, -0.05289685, -0.05297163),
        vec3f(-0.09802088, 1.15190313, -0.09804345),
        vec3f(-0.09902974, -0.09896118, 1.15107367),
    );

    var c = inset * exposed;

    // Crisp AgX filmic rational S-curve preserving bright marble & whitewashed wall highlights
    let a = 2.56;
    let b = 0.022;
    let d = 2.46;
    let e = 0.58;
    let f = 0.14;
    c = clamp((c * (a * c + b)) / (c * (d * c + e) + f), vec3f(0.0), vec3f(1.0));
    c = clamp(outset * c, vec3f(0.0), vec3f(1.0));
    // Crisp AgX punchy toe/shoulder micro-contrast
    c = mix(c, c * c * (3.0 - 2.0 * c), 0.14);

    // Aegean azure shadow / warm amber highlight split-toning
    let luma = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    let shadow_t = 1.0 - smoothstep(0.03, 0.40, luma);
    let high_t = smoothstep(0.42, 0.94, luma);
    let cool_shadow = vec3f(0.90, 0.97, 1.09);
    let warm_highlight = vec3f(1.07, 1.00, 0.91);
    c *= mix(vec3f(1.0), cool_shadow, shadow_t * 0.52);
    c *= mix(vec3f(1.0), warm_highlight, high_t * 0.48);

    // Subtle vibrance lift for Aegean blues & terracotta roofs
    let sat_luma = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    c = mix(vec3f(sat_luma), c, 1.15);

    return clamp(c, vec3f(0.0), vec3f(1.0));
}

fn film_grain(px: vec2f) -> f32 {
    let p = fract(px * vec2f(0.1031, 0.1030));
    let d = dot(p, p.yx + 33.33);
    return fract((p.x + p.y) * d) - 0.5;
}

fn to_output(c: vec3f, dst_is_srgb: f32) -> vec3f {
    let clamped = clamp(c, vec3f(0.0), vec3f(1.0));
    // If the swapchain/offscreen target is already an sRGB texture format, hardware encodes sRGB.
    // Otherwise apply linear -> sRGB gamma encoding manually.
    let srgb = pow(clamped, vec3f(1.0 / 2.2));
    return select(srgb, clamped, dst_is_srgb > 0.5);
}

@fragment
fn fs_grade(in: VertexOut) -> @location(0) vec4f {
    let k1 = u.params0.x;
    let exposure = u.params0.y;
    let vignette_strength = u.params0.z;
    let dst_is_srgb = u.params0.w;
    let bloom_strength = u.params1.x;
    let cas_strength = u.params1.y;

    let uv = remap_lens(in.uv, k1);
    let centered = in.uv * 2.0 - 1.0;
    let r2 = dot(centered, centered);

    let dim = vec2f(textureDimensions(hdr_tex, 0));
    let px = 1.0 / max(dim, vec2f(1.0));

    // Sample HDR scene + 4 cardinal neighbors for edge-preserving CAS
    let c0 = max(textureSampleLevel(hdr_tex, hdr_sampler, uv, 0.0).rgb, vec3f(0.0));
    let cn = max(textureSampleLevel(hdr_tex, hdr_sampler, clamp(uv + vec2f(0.0, -px.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let cs = max(textureSampleLevel(hdr_tex, hdr_sampler, clamp(uv + vec2f(0.0,  px.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let ce = max(textureSampleLevel(hdr_tex, hdr_sampler, clamp(uv + vec2f( px.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let cw = max(textureSampleLevel(hdr_tex, hdr_sampler, clamp(uv + vec2f(-px.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));

    var hdr = apply_cas_5tap(c0, cn, cs, ce, cw, cas_strength);

    // Subtle 4-tap diagonal highlight bloom for sunlit marble, water glints & gilded temple acroteria
    let b_off = px * 2.6;
    let b0 = max(textureSampleLevel(hdr_tex, hdr_sampler, clamp(uv + vec2f( b_off.x,  b_off.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let b1 = max(textureSampleLevel(hdr_tex, hdr_sampler, clamp(uv + vec2f(-b_off.x,  b_off.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let b2 = max(textureSampleLevel(hdr_tex, hdr_sampler, clamp(uv + vec2f( b_off.x, -b_off.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let b3 = max(textureSampleLevel(hdr_tex, hdr_sampler, clamp(uv + vec2f(-b_off.x, -b_off.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let bloom_avg = (b0 + b1 + b2 + b3) * 0.25;
    let bloom_hl = max(bloom_avg - vec3f(1.15), vec3f(0.0)) * vec3f(1.06, 1.00, 0.92);
    hdr += bloom_hl * bloom_strength;

    // Dithered 12-tap screen-space sun god-rays / radial light shafts when facing the Aegean sun
    let sun_forward = u.sun_screen.z;
    if (sun_forward > 0.12) {
        let sun_uv = u.sun_screen.xy;
        let to_sun = sun_uv - uv;
        let ray_dist = length(vec2f(to_sun.x * u.sun_screen.w, to_sun.y));
        let radial_falloff = exp(-ray_dist * 1.65) * smoothstep(0.12, 0.72, sun_forward);
        if (radial_falloff > 0.004) {
            var shaft_acc = 0.0;
            let jitter = film_grain(in.pos.xy) + 0.5;
            let step_uv = to_sun * (0.52 / 12.0);
            var sample_uv = uv + step_uv * jitter;
            for (var i: i32 = 0; i < 12; i = i + 1) {
                sample_uv += step_uv;
                let s_col = textureSampleLevel(hdr_tex, hdr_sampler, clamp(sample_uv, vec2f(0.0), vec2f(1.0)), 0.0).rgb;
                let s_luma = dot(max(s_col, vec3f(0.0)), vec3f(0.2126, 0.7152, 0.0722));
                shaft_acc += max(s_luma - 1.25, 0.0) * (1.0 - f32(i) * 0.065);
            }
            hdr += vec3f(1.16, 0.96, 0.70) * (shaft_acc / 12.0) * radial_falloff * 0.10;
        }
    }

    // AgX filmic tone map + Mediterranean split-toning
    var graded = agx_filmic_grade(hdr, exposure);

    // Subtle optical vignette
    let vignette = 1.0 - vignette_strength * smoothstep(0.36, 1.85, r2);
    graded *= vignette;

    // Deterministic sub-1% perceptual luminance film-grain to prevent 8-bit sky banding
    let luma = dot(graded, vec3f(0.2126, 0.7152, 0.0722));
    let grain_env = smoothstep(0.02, 0.18, luma) * (1.0 - 0.35 * smoothstep(0.80, 1.0, luma));
    graded = max(graded + vec3f(film_grain(in.pos.xy) * 0.0045 * grain_env), vec3f(0.0));

    return vec4f(to_output(graded, dst_is_srgb), 1.0);
}
