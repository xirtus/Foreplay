// SPDX-License-Identifier: MPL-2.0
// Surf Cove camera-lens wet film — full-screen post pass.
//
// One scalar drives everything: `lens.wetness` (0..1), set from Study through
// `IslandRenderer::set_lens_wetness`. At wetness == 0 the renderer never runs
// this pass and the frame is bit-identical to the dry render; if it is run
// with 0 anyway, fs_lens returns the untouched source texel.
//
// Layers, from the wave film to the drops:
//   1. a thin clinging film (0.55 mm class splash: drains, tears into soft
//      rivulets, hazes the glass and fades with wetness),
//   2. a sparse set of mass-bearing drops rasterized as *metaballs*. Their
//      refraction is the averaged slope of a blurred scalar field, so no
//      droplet has a hard bead boundary: only a soft highlight crescent and a
//      darker lower belly give the drop its mass,
//   3. a small out-of-focus haze built from defocused taps, scaled by wetness.
//
// No external textures and no screen-space UI: everything is procedural and
// deterministic from (time_s, wetness, aspect, seed). Colors are linear
// scene-referred: textureLoad linearizes the sRGB scene texture and the sRGB
// render target re-encodes on store.

struct LensUniforms {
    time_s: f32,
    wetness: f32,
    aspect: f32,
    seed: f32,
};

@group(0) @binding(0) var scene_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> lens: LensUniforms;

struct LensOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_lens(@builtin(vertex_index) vid: u32) -> LensOut {
    var tri = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = tri[vid];
    var out: LensOut;
    out.clip = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

// ---------------------------------------------------------------------------
// Hashing / noise
// ---------------------------------------------------------------------------

fn lens_hash22(p: vec2<f32>) -> vec2<f32> {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 += vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));
    return fract((vec2<f32>(p3.x, p3.x) + vec2<f32>(p3.y, p3.z)) * vec2<f32>(p3.z, p3.y));
}

fn lens_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = lens_hash22(i).x;
    let b = lens_hash22(i + vec2<f32>(1.0, 0.0)).x;
    let c = lens_hash22(i + vec2<f32>(0.0, 1.0)).x;
    let d = lens_hash22(i + vec2<f32>(1.0, 1.0)).x;
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn lens_fbm(p: vec2<f32>) -> f32 {
    var value = 0.0;
    var amplitude = 0.5;
    var q = p;
    for (var i = 0; i < 3; i += 1) {
        value += amplitude * lens_noise(q);
        q = q * 2.07 + vec2<f32>(17.3, 9.1);
        amplitude *= 0.5;
    }
    return value / 0.875;
}

// Bilinear scene read from texel loads. Using textureLoad (not a sampler)
// keeps the post pass independent of sampler/filterable-format support, so the
// same pipeline works for both headless Rgba8UnormSrgb and windowed surface
// formats. The scene texture is sRGB; textureLoad returns linear values.
fn lens_load(uv: vec2<f32>) -> vec3<f32> {
    let dims = vec2<i32>(textureDimensions(scene_tex));
    let limit = dims - vec2<i32>(1);
    let coord = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * vec2<f32>(dims) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(coord));
    let f = coord - vec2<f32>(base);
    let p00 = clamp(base, vec2<i32>(0), limit);
    let p10 = clamp(base + vec2<i32>(1, 0), vec2<i32>(0), limit);
    let p01 = clamp(base + vec2<i32>(0, 1), vec2<i32>(0), limit);
    let p11 = clamp(base + vec2<i32>(1, 1), vec2<i32>(0), limit);
    let top = mix(textureLoad(scene_tex, p00, 0).rgb, textureLoad(scene_tex, p10, 0).rgb, f.x);
    let bottom = mix(textureLoad(scene_tex, p01, 0).rgb, textureLoad(scene_tex, p11, 0).rgb, f.x);
    return mix(top, bottom, f.y);
}

// Softly capped vector: small slopes pass almost unchanged, the magnitude
// never exceeds `limit`, so summed metaball slopes cannot fold the lookup.
fn lens_soft_cap(v: vec2<f32>, limit: f32) -> vec2<f32> {
    let len = length(v);
    if len <= 1e-6 {
        return v;
    }
    return v * (limit / (limit + len));
}

// ---------------------------------------------------------------------------
// Thin film: a drifting thickness field used for haze, film refraction and
// the smear highlight. q is aspect-corrected screen space: q.y in 0..1.
// ---------------------------------------------------------------------------

fn lens_film_field(q: vec2<f32>, time_s: f32, seed: f32) -> f32 {
    // Subtracting the flow from q makes the pattern run down the glass.
    let flow = vec2<f32>(0.0, time_s * 0.035);
    let p = (q - flow) * vec2<f32>(2.4, 3.1) + vec2<f32>(seed * 13.7 + 2.1, seed * 4.1 + 8.3);
    let body = lens_fbm(p);
    // A stretched second field leaves soft ridges along the drain direction.
    let ridge = lens_fbm(p * vec2<f32>(1.8, 0.62) + vec2<f32>(5.3, 1.7));
    return body * 0.68 + ridge * 0.32;
}

// ---------------------------------------------------------------------------
// Mass-bearing drops as metaballs.
//
// Returns (blurred-field gradient in q units, accumulated field). Every cell
// contributes a smooth C1 kernel (1 - s^2)^2; the field is summed over the
// 3x3 neighborhood so drops grow into each other and merge where the summed
// field passes the coverage threshold. There is no per-drop binary mask.
// ---------------------------------------------------------------------------

fn lens_drop_field(q: vec2<f32>, time_s: f32, wet: f32, seed: f32) -> vec3<f32> {
    let density = 3.8; // square cells per screen-height
    let grid = vec2<f32>(density, density);
    let g = q * grid - vec2<f32>(0.0, time_s * 0.075); // slow creep down
    let cell = floor(g);
    let local = g - cell;
    var field = 0.0;
    var grad = vec2<f32>(0.0);
    for (var j = -1; j <= 1; j += 1) {
        for (var i = -1; i <= 1; i += 1) {
            let id = cell + vec2<f32>(f32(i), f32(j));
            let rnd = lens_hash22(id + vec2<f32>(seed * 17.3 + 3.1, seed * 9.7 + 7.7));
            let rnd2 = lens_hash22(id + vec2<f32>(seed * 5.1 + 19.9, seed * 3.3 + 1.3));
            // Nucleation: more cells carry a drop as wetness rises.
            let presence = smoothstep(1.18 - 0.70 * wet, 1.30 - 0.70 * wet, rnd2.x);
            // Mass grows with wetness, with a faint organic pulse.
            let breathe = 1.0 + 0.035 * sin(time_s * 0.8 + rnd.x * 6.28318);
            let radius = mix(0.155, 0.335, rnd.y) * mix(0.58, 1.06, wet) * breathe;
            let rx = radius;
            let ry = radius * 1.09; // gravity makes the bead a touch taller
            let center = vec2<f32>(f32(i), f32(j)) + (rnd - vec2<f32>(0.5, 0.5)) * 0.56;
            let d = local - center;
            let s2 = (d.x * d.x) / (rx * rx) + (d.y * d.y) / (ry * ry);
            if (s2 < 1.0) {
                let w = 1.0 - s2;
                field += w * w * presence;
                let f = -4.0 * w * presence;
                grad += vec2<f32>(f * d.x / (rx * rx), f * d.y / (ry * ry));
            }
        }
    }
    return vec3<f32>(grad.x * grid.x, grad.y * grid.y, field);
}

// ---------------------------------------------------------------------------
// Tearing rivulets: strongly elongated metaballs that slide down the glass.
// They share the drop kernel, so streaks also merge and stay edge-soft.
// ---------------------------------------------------------------------------

fn lens_streak_field(q: vec2<f32>, time_s: f32, wet: f32, seed: f32) -> vec3<f32> {
    let grid = vec2<f32>(7.0, 2.0); // narrow columns, tall rows
    let g = q * grid - vec2<f32>(0.0, time_s * 0.30);
    let cell = floor(g);
    let local = g - cell;
    var field = 0.0;
    var grad = vec2<f32>(0.0);
    for (var j = -1; j <= 1; j += 1) {
        for (var i = -1; i <= 1; i += 1) {
            let id = cell + vec2<f32>(f32(i), f32(j));
            let rnd = lens_hash22(id + vec2<f32>(seed * 13.1 + 47.3, seed * 7.9 + 5.1));
            let rnd2 = lens_hash22(id + vec2<f32>(seed * 3.7 + 91.1, seed * 11.3 + 23.9));
            let presence = smoothstep(1.20 - 0.78 * wet, 1.34 - 0.78 * wet, rnd2.x);
            let rx = mix(0.060, 0.115, rnd.x);
            let ry = mix(0.32, 0.56, rnd.y);
            let center = vec2<f32>(f32(i), f32(j))
                + vec2<f32>((rnd.x - 0.5) * 0.44, (rnd.y - 0.5) * 0.30);
            let d = local - center;
            let s2 = (d.x * d.x) / (rx * rx) + (d.y * d.y) / (ry * ry);
            if (s2 < 1.0) {
                let w = 1.0 - s2;
                field += w * w * presence;
                let f = -4.0 * w * presence;
                grad += vec2<f32>(f * d.x / (rx * rx), f * d.y / (ry * ry));
            }
        }
    }
    return vec3<f32>(grad.x * grid.x, grad.y * grid.y, field);
}

// ---------------------------------------------------------------------------
// Fragment: averaged ("out of focus") slopes -> refracted scene -> haze ->
// soft lens shading.
// ---------------------------------------------------------------------------

@fragment
fn fs_lens(in: LensOut) -> @location(0) vec4<f32> {
    let dims_u = textureDimensions(scene_tex);
    let dims = vec2<f32>(dims_u);
    let uv = in.uv;
    let wet = clamp(lens.wetness, 0.0, 1.0);
    if wet <= 0.0 {
        let at = clamp(vec2<i32>(in.clip.xy), vec2<i32>(0), vec2<i32>(dims_u) - vec2<i32>(1));
        return textureLoad(scene_tex, at, 0);
    }

    let aspect = max(lens.aspect, 0.05);
    let time_s = lens.time_s;
    let seed = lens.seed;
    let q = vec2<f32>(uv.x * aspect, uv.y);
    let px = 1.0 / dims;

    // 1. Thin film thickness (soft ridges that drain down) and its slope.
    let film = lens_film_field(q, time_s, seed);
    let film_bias = film + 0.20 * (uv.y - 0.35); // gravity: wetter toward the bottom
    let film_cover = smoothstep(0.28, 0.58, film_bias);
    let eps = 0.006;
    let film_dq = vec2<f32>(
        lens_film_field(q + vec2<f32>(eps, 0.0), time_s, seed) - film,
        lens_film_field(q + vec2<f32>(0.0, eps), time_s, seed) - film,
    ) / eps;

    // 2. Tearing rivulets sliding down the glass.
    let streak = lens_streak_field(q, time_s, wet, seed);
    let streak_cover = smoothstep(0.22, 0.58, streak.z);

    // 3. Mass-bearing drops: the metaball field and its slope are averaged
    //    over a tiny defocus cross. Coverage is thresholded on that averaged
    //    field, which is what makes the lens edge soft rather than a bead.
    let dof = 2.3 * px.y;
    let drop_c = lens_drop_field(q, time_s, wet, seed);
    let drop_xp = lens_drop_field(q + vec2<f32>(dof, 0.0), time_s, wet, seed);
    let drop_yp = lens_drop_field(q + vec2<f32>(0.0, dof), time_s, wet, seed);
    let drop_xn = lens_drop_field(q - vec2<f32>(dof, 0.0), time_s, wet, seed);
    let drop_yn = lens_drop_field(q - vec2<f32>(0.0, dof), time_s, wet, seed);
    let drop = (drop_c * 2.0 + drop_xp + drop_yp + drop_xn + drop_yn) / 6.0;
    let drop_cover = smoothstep(0.22, 0.60, drop.z);

    // Refraction: soft-capped slopes so a merged drop can never fold the lookup
    // over itself. x is divided back by aspect for UV space.
    let slope_drop = lens_soft_cap(drop.xy * (0.00085 * wet), 0.030);
    let slope_streak = lens_soft_cap(streak.xy * (0.00010 * wet), 0.016);
    let slope_film = lens_soft_cap(film_dq * (0.0016 * wet * film_cover), 0.008);
    let slope = slope_drop + slope_streak + slope_film;
    let sample_uv = clamp(uv + vec2<f32>(slope.x / aspect, slope.y), vec2<f32>(0.0), vec2<f32>(1.0));
    var color = lens_load(sample_uv);

    // 4. Overall roughness / haze: two small out-of-focus rings mixed in as
    //    wetness (and film coverage) rises. Never active at wetness zero.
    let soft0 = (
        lens_load(uv + vec2<f32>(2.4 * px.x, 2.4 * px.y))
        + lens_load(uv + vec2<f32>(-2.4 * px.x, 2.4 * px.y))
        + lens_load(uv + vec2<f32>(2.4 * px.x, -2.4 * px.y))
        + lens_load(uv + vec2<f32>(-2.4 * px.x, -2.4 * px.y))
    ) * 0.25;
    let soft1 = (
        lens_load(uv + vec2<f32>(4.8 * px.x, 0.0))
        + lens_load(uv + vec2<f32>(-4.8 * px.x, 0.0))
        + lens_load(uv + vec2<f32>(0.0, 4.8 * px.y))
        + lens_load(uv + vec2<f32>(0.0, -4.8 * px.y))
    ) * 0.25;
    let soft = mix(soft0, soft1, 0.45);
    let haze = clamp(wet * (0.040 + 0.090 * film_cover), 0.0, 0.16);
    color = mix(color, soft, haze);
    // A whisper of veiling scatter from the wet surface.
    color += soft * (0.018 * wet);

    let light_2d = normalize(vec2<f32>(-0.42, -0.86));

    // 5. Clear drop lenses: highlight crescent on the sky-facing rim, darker
    //    belly on the far side (thicker water absorbs more light).
    let drop_n = drop.xy / max(length(drop.xy), 1e-6);
    let drop_rim = 4.0 * drop_cover * (1.0 - drop_cover);
    let drop_facing = clamp(dot(-drop_n, light_2d), 0.0, 1.0);
    let drop_belly = clamp(dot(drop_n, light_2d), 0.0, 1.0);
    color += vec3<f32>(0.76, 0.82, 0.88) * (drop_rim * pow(drop_facing, 4.0) * 0.070 * wet);
    color *= 1.0 - 0.095 * drop_rim * drop_belly * wet;

    // 6. Film rivulets: a thinner, softer version of the same rim cue.
    let streak_n = streak.xy / max(length(streak.xy), 1e-6);
    let streak_rim = 4.0 * streak_cover * (1.0 - streak_cover);
    let streak_facing = clamp(dot(-streak_n, light_2d), 0.0, 1.0);
    let streak_belly = clamp(dot(streak_n, light_2d), 0.0, 1.0);
    color += vec3<f32>(0.72, 0.78, 0.84) * (streak_rim * pow(streak_facing, 3.0) * 0.034 * wet);
    color *= 1.0 - 0.035 * streak_rim * streak_belly * wet;

    // 7. Smear highlight along the thickness contour of the draining film.
    let film_n = film_dq / max(length(film_dq), 1e-6);
    let film_edge = smoothstep(0.28, 0.42, film_bias) * (1.0 - smoothstep(0.42, 0.58, film_bias));
    let film_facing = clamp(dot(-film_n, light_2d), 0.0, 1.0);
    color += vec3<f32>(0.74, 0.79, 0.84) * (film_edge * film_facing * 0.030 * wet);

    return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
