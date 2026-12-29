// SPDX-License-Identifier: MPL-2.0
// Shade and light at a place in the forest. Whoever includes this binds `frame`, `canopy_tex`,
// `lin`, `shadow_tex` and `shadow_cmp`.

fn shadow_tap(layer: i32, uv: vec2<f32>, z: f32, texel: f32) -> f32 {
    var s = 0.0;
    s += textureSampleCompareLevel(shadow_tex, shadow_cmp, uv + vec2<f32>(-0.5, -0.5) * texel, layer, z);
    s += textureSampleCompareLevel(shadow_tex, shadow_cmp, uv + vec2<f32>(0.5, -0.5) * texel, layer, z);
    s += textureSampleCompareLevel(shadow_tex, shadow_cmp, uv + vec2<f32>(-0.5, 0.5) * texel, layer, z);
    s += textureSampleCompareLevel(shadow_tex, shadow_cmp, uv + vec2<f32>(0.5, 0.5) * texel, layer, z);
    return s * 0.25;
}

fn canopy_at(wp: vec3<f32>) -> f32 {
    let uv = wp.xz / frame.terrain.x + 0.5;
    return textureSampleLevel(canopy_tex, lin, uv, 0.0).r;
}

fn shadow_at(wp: vec3<f32>, n: vec3<f32>) -> f32 {
    if (frame.mode.x != 0u) {
        return 1.0;
    }
    let texel = 1.0 / f32(textureDimensions(shadow_tex).x);
    var p = frame.shadow0 * vec4<f32>(wp + n * 0.04, 1.0);
    var uv = p.xy * vec2<f32>(0.5, -0.5) + 0.5;
    if (all(uv > vec2<f32>(0.02)) && all(uv < vec2<f32>(0.98)) && p.z < 1.0) {
        return shadow_tap(0, uv, p.z - 0.0006, texel);
    }
    p = frame.shadow1 * vec4<f32>(wp + n * 0.25, 1.0);
    uv = p.xy * vec2<f32>(0.5, -0.5) + 0.5;
    if (all(uv > vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0)) && p.z < 1.0) {
        let s = shadow_tap(1, uv, p.z - 0.001, texel);
        let edge = smoothstep(0.85, 1.0, max(abs(uv.x - 0.5), abs(uv.y - 0.5)) * 2.0);
        return mix(s, 1.0 - canopy_at(wp) * 0.75, edge);
    }
    // beyond the cascades: shade from the canopy cover map
    return 1.0 - canopy_at(wp) * 0.75;
}

fn wetness() -> f32 {
    return frame.weather.y;
}

// Sun, sky and the light that shines through, for a thin leaf under `cover` of canopy.
fn shade_leaf(albedo: vec3<f32>, n_in: vec3<f32>, wp: vec3<f32>, ao: f32, cover: f32, wet: f32, snow: f32) -> vec3<f32> {
    let v = normalize(frame.cam_pos.xyz - wp);
    var n = n_in;
    let l = frame.sun_dir.xyz;
    let sh = shadow_at(wp, n);
    let ndl = dot(n, l);
    let diff = max(ndl, 0.0);
    // light through the blade: single-lobe Henyey-Greenstein forward scatter + outer-rim
    // attenuation keeps deep crown interiors lush while backlit leaf rims glow golden-green.
    let cos_vl = dot(-v, l);
    let hg_g = 0.62;
    let hg_g2 = hg_g * hg_g;
    let hg = (1.0 - hg_g2) / pow(max(1.0 + hg_g2 - 2.0 * hg_g * cos_vl, 0.05), 1.5);
    let rim = exp(-(1.0 - ao) * 1.4);
    let trans = max(-ndl, 0.0) * 0.58 + min(hg * 0.08, 0.62) * (0.45 + 0.55 * rim);
    let tcol = albedo * vec3<f32>(1.65, 1.75, 0.75);
    let h = normalize(v + l);
    let rough = mix(0.45, 0.12, wet);
    let spec = pow(max(dot(n, h), 0.0), 2.0 / (rough * rough)) * mix(0.04, 0.25, wet) * diff;
    let sun = frame.sun_col.rgb * frame.sun_dir.w;
    var base = albedo * mix(1.0, 0.65, wet);
    base = mix(base, vec3<f32>(0.85, 0.88, 0.92), snow);
    let amb = forest_ambient(n, cover) * ao;
    // skylight passing through the blade from behind: what keeps an overcast
    // canopy green instead of black
    let sky_through = forest_ambient(-n, cover) * ao * 0.5 * (1.0 - snow);
    var c = base * (sun * diff * sh + amb) + tcol * sky_through + tcol * sun * trans * sh * (1.0 - snow) * (0.4 + 0.6 * ao) + sun * spec * sh;
    // rain drops on the blades catch the light (only when actually wet, not dry soil moisture)
    let rain_wet = wetness();
    if (rain_wet > 0.1) {
        let g = hash31(floor(wp * 30.0));
        c += sun * sh * step(0.985, g) * rain_wet * 2.5 * pow(max(dot(reflect(-v, n), l), 0.0), 8.0);
    }
    return c;
}

fn shade_foliage(albedo: vec3<f32>, n: vec3<f32>, wp: vec3<f32>, ao: f32, wet: f32, snow: f32) -> vec3<f32> {
    // a leaf that sees much of the sky is above the cover, not under it
    return shade_leaf(albedo, n, wp, ao, canopy_at(wp) * (1.0 - 0.8 * ao), wet, snow);
}

// Close-up leaf shading with vein thickness modulation and waxy adaxial cuticle Fresnel.
fn shade_leaf_micro(
    albedo: vec3<f32>,
    n_in: vec3<f32>,
    wp: vec3<f32>,
    ao: f32,
    cover: f32,
    wet: f32,
    snow: f32,
    vein_thick: f32,
    is_top: f32,
) -> vec3<f32> {
    let v = normalize(frame.cam_pos.xyz - wp);
    let n = n_in;
    let l = frame.sun_dir.xyz;
    let sh = shadow_at(wp, n);
    let ndl = dot(n, l);
    let diff = max(ndl, 0.0);
    let cos_vl = dot(-v, l);
    let hg_g = 0.62;
    let hg_g2 = hg_g * hg_g;
    let hg = (1.0 - hg_g2) / pow(max(1.0 + hg_g2 - 2.0 * hg_g * cos_vl, 0.05), 1.5);
    let rim = exp(-(1.0 - ao) * 1.4);
    let trans = (max(-ndl, 0.0) * 0.58 + min(hg * 0.08, 0.62) * (0.45 + 0.55 * rim)) * vein_thick;
    let tcol = albedo * vec3<f32>(1.65, 1.75, 0.75);
    let h = normalize(v + l);
    let rough = clamp(mix(0.42, 0.12, wet) + 0.16 * (1.0 - is_top) + 0.12 * (1.0 - vein_thick), 0.08, 0.85);
    let om = 1.0 - clamp(dot(n, v), 0.0, 1.0);
    let om2 = om * om;
    let fres = 0.035 + 0.11 * om2 * om2 * is_top;
    let spec = pow(max(dot(n, h), 0.0), 2.0 / (rough * rough)) * mix(fres, 0.28, wet) * diff;
    let sun = frame.sun_col.rgb * frame.sun_dir.w;
    var base = albedo * mix(1.0, 0.65, wet);
    base = mix(base, vec3<f32>(0.85, 0.88, 0.92), snow);
    let amb = forest_ambient(n, cover) * ao;
    let sky_through = forest_ambient(-n, cover) * ao * 0.5 * (1.0 - snow) * (0.65 + 0.35 * vein_thick);
    var c = base * (sun * diff * sh + amb) + tcol * sky_through + tcol * sun * trans * sh * (1.0 - snow) * (0.4 + 0.6 * ao) + sun * spec * sh;
    let rain_wet = wetness();
    if (rain_wet > 0.1) {
        let g = hash31(floor(wp * 30.0));
        c += sun * sh * step(0.985, g) * rain_wet * 2.5 * pow(max(dot(reflect(-v, n), l), 0.0), 8.0);
    }
    return c;
}

fn shade_foliage_micro(
    albedo: vec3<f32>,
    n: vec3<f32>,
    wp: vec3<f32>,
    ao: f32,
    wet: f32,
    snow: f32,
    vein_thick: f32,
    is_top: f32,
) -> vec3<f32> {
    return shade_leaf_micro(albedo, n, wp, ao, canopy_at(wp) * (1.0 - 0.8 * ao), wet, snow, vein_thick, is_top);
}

// Sun and sky on wood, stone and earth.
fn shade_solid(albedo: vec3<f32>, n: vec3<f32>, wp: vec3<f32>, ao: f32, wet: f32, snow: f32) -> vec3<f32> {
    let l = frame.sun_dir.xyz;
    let sh = shadow_at(wp, n);
    let diff = max(dot(n, l), 0.0);
    let sun = frame.sun_col.rgb * frame.sun_dir.w;
    let base = mix(albedo * mix(1.0, 0.6, wet), vec3<f32>(0.85, 0.88, 0.92), snow);
    let h = normalize(normalize(frame.cam_pos.xyz - wp) + l);
    let spec = pow(max(dot(n, h), 0.0), mix(12.0, 90.0, wet)) * mix(0.02, 0.25, wet) * diff;
    return base * (sun * diff * sh + forest_ambient(n, canopy_at(wp)) * ao) + sun * spec * sh;
}
