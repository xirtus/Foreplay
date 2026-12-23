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
    // light through the blade: thin leaves glow yellow-green against the sun
    let trans = max(-ndl, 0.0) * 0.65 + pow(max(dot(-v, l), 0.0), 5.0) * 0.45;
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
    // rain drops on the blades catch the light
    if (wet > 0.1) {
        let g = hash31(floor(wp * 30.0));
        c += sun * sh * step(0.985, g) * wet * 2.5 * pow(max(dot(reflect(-v, n), l), 0.0), 8.0);
    }
    return c;
}

fn shade_foliage(albedo: vec3<f32>, n: vec3<f32>, wp: vec3<f32>, ao: f32, wet: f32, snow: f32) -> vec3<f32> {
    // a leaf that sees much of the sky is above the cover, not under it
    return shade_leaf(albedo, n, wp, ao, canopy_at(wp) * (1.0 - 0.8 * ao), wet, snow);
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
