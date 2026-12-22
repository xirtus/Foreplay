// SPDX-License-Identifier: MPL-2.0
// Fernbank Island — AAA Lookdev PBR + 2048px 3x3 PCF Directional Shadows +
// Instanced Wind-Sway & Hero-Parting Grass + FluidFlux Beer-Lambert Optical Water +
// Underwater Glass Tunnel + Rayleigh/Mie Sky + AgX Filmic Tone Mapping.

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,  // xyz = eye, w = time_s
    sun_dir: vec4<f32>,     // xyz = normalized sun dir, w = weather_storm_factor
    sun_color: vec4<f32>,   // rgb = linear sun color, w = intensity
    sky_zenith: vec4<f32>,  // rgb = zenith color
    sky_horizon: vec4<f32>, // rgb = horizon color, w = depth-aware shore optics
    flags: vec4<f32>,       // x = underwater, y = inside_tunnel, z = inside_bunker, w = aspect
    hero_pos: vec4<f32>,    // xyz = hero/camera focus, w = shadow_texel_size
    hearth_light: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

@group(1) @binding(0)
var shadow_map: texture_depth_2d;

@group(1) @binding(1)
var shadow_sampler: sampler_comparison;

// Material IDs matching types.rs
const MAT_SAND: u32 = 0u;
const MAT_GRASS_MOSS: u32 = 1u;
const MAT_BASALT_CLIFF: u32 = 2u;
const MAT_ASPHALT_ROAD: u32 = 3u;
const MAT_LIMESTONE_WALL: u32 = 4u;
const MAT_TERRACOTTA_ROOF: u32 = 5u;
const MAT_TIMBER_DOCK: u32 = 6u;
const MAT_DARK_GUNMETAL: u32 = 7u;
const MAT_EMISSIVE_CYAN: u32 = 8u;
const MAT_EMISSIVE_AMBER: u32 = 9u;
const MAT_EMISSIVE_CRIMSON: u32 = 10u;
const MAT_FOLIAGE_PALM: u32 = 11u;
const MAT_FOLIAGE_PINE: u32 = 12u;
const MAT_COBBLESTONE: u32 = 13u;
const MAT_VEHICLE_PAINT: u32 = 14u;
const MAT_CHARACTER_SKIN: u32 = 15u;
const MAT_SPIDER_CHITIN: u32 = 16u;
const MAT_WEATHERED_ROCK: u32 = 17u;
const MAT_CAUSEWAY_PAVEMENT: u32 = 18u;
const MAT_MOUNTED_VEHICLE: u32 = 19u;
const MAT_INTERTIDAL_ROCK: u32 = 20u;
const MAT_SWASH_BEACH: u32 = 21u;
const MAT_HEARTH_WOOD: u32 = 22u;
const MAT_COVE_DRAGON: u32 = 23u;
const MAT_SHORE_TIMBER: u32 = 24u;
const MAT_HEARTH_CHARCOAL: u32 = 25u;
const MAT_DRAGON_MEMBRANE: u32 = 26u;
const MAT_WILDFLOWER: u32 = 27u;
const MAT_TRAIL_EARTH: u32 = 28u;

const PI: f32 = 3.14159265359;
const SEA_LEVEL_Y: f32 = 0.0;
const TUNNEL_RING_R: f32 = 272.0;
const TUNNEL_RING_Y: f32 = -7.5;

// ============================================================================
// Procedural Noise, FBM & Caustics
// ============================================================================

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 = p3 + dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn hash31(p: vec3<f32>) -> f32 {
    var p3 = fract(p * 0.1031);
    p3 = p3 + dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}

fn noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i + vec2<f32>(0.0, 0.0));
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

fn fbm2(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var v = 0.0;
    var a = 0.5;
    let rot = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);
    for (var i = 0; i < 4; i = i + 1) {
        v = v + a * noise2(p);
        p = rot * p * 2.03 + vec2<f32>(17.1, 31.7);
        a = a * 0.5;
    }
    return v;
}

fn fbm3(p_in: vec3<f32>) -> f32 {
    var p = p_in;
    var v = 0.0;
    var a = 0.5;
    for (var i = 0; i < 3; i = i + 1) {
        v = v + a * noise3(p);
        p = p * 2.05 + vec3<f32>(13.7, 29.3, 41.1);
        a = a * 0.5;
    }
    return v;
}

// Animated underwater caustic web (interference + cellular ridges)
fn caustic_pattern(xz: vec2<f32>, t: f32) -> f32 {
    let p1 = xz * 0.42 + vec2<f32>(t * 0.38, -t * 0.27);
    let p2 = xz * 0.63 + vec2<f32>(-t * 0.31, t * 0.44);
    let w1 = sin(p1.x + sin(p1.y * 1.4 + t * 0.9)) * cos(p1.y + cos(p1.x * 1.3 - t * 0.7));
    let w2 = sin(p2.x * 1.15 - cos(p2.y * 1.2 + t * 1.1)) * cos(p2.y * 1.25 + sin(p2.x - t * 0.8));
    let ridge1 = 1.0 - abs(w1);
    let ridge2 = 1.0 - abs(w2);
    let c = pow(clamp(ridge1 * ridge2, 0.0, 1.0), 3.2);
    return c * 2.4;
}

// ============================================================================
// AgX Filmic Tone Mapping (linear HDR -> linear display for sRGB target)
// ============================================================================

fn agx_default_contrast_approx(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - 0.00232;
}

fn agx_tonemap(hdr_in: vec3<f32>) -> vec3<f32> {
    let agx_mat = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let agx_mat_inv = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );

    let exposed = max(hdr_in * 0.92, vec3<f32>(1e-6));
    var val = agx_mat * exposed;
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    val = clamp(log2(max(val, vec3<f32>(1e-6))), vec3<f32>(min_ev), vec3<f32>(max_ev));
    val = (val - min_ev) / (max_ev - min_ev);
    val = agx_default_contrast_approx(val);
    val = clamp(agx_mat_inv * val, vec3<f32>(0.0), vec3<f32>(1.0));

    // Punchy subtle filmic saturation boost
    let luma = dot(val, vec3<f32>(0.2126, 0.7152, 0.0722));
    // Surf Cove (sky_horizon.w = 1) keeps the colour and contrast of a clear
    // low-sun day; AgX alone washes both out (Swash look-targets, section 3).
    let shore = frame.sky_horizon.w * (1.0 - 0.7 * frame.sun_dir.w);
    val = clamp(mix(vec3<f32>(luma), val, mix(1.10, 1.40, shore)), vec3<f32>(0.0), vec3<f32>(1.0));
    val = mix(val, val * val * (3.0 - 2.0 * val), 0.30 * shore);

    // Convert AgX display-encoded curve back to linear so hardware sRGB target encodes once
    return pow(val, vec3<f32>(2.2));
}

// ============================================================================
// Analytical Atmospheric Sky Helper (shared by Sky Dome + Water Reflections)
// ============================================================================

fn evaluate_sky(dir_in: vec3<f32>) -> vec3<f32> {
    let dir = normalize(dir_in);
    let sun_d = normalize(frame.sun_dir.xyz);
    let storm = clamp(frame.sun_dir.w, 0.0, 1.0);
    let time_s = frame.camera_pos.w;

    let up = clamp(dir.y, 0.0, 1.0);
    // Surf Cove: the pale band stays within about ten degrees of the horizon.
    let horizon_curve = pow(1.0 - up, mix(3.2, 6.0, frame.sky_horizon.w));
    var sky = mix(frame.sky_zenith.rgb, frame.sky_horizon.rgb, horizon_curve);

    // Rayleigh / Mie sun scattering halo
    let sun_cos = max(dot(dir, sun_d), 0.0);
    let mie_wide = pow(sun_cos, 6.0) * 0.35 * (1.0 - storm * 0.75);
    let mie_tight = pow(sun_cos, 64.0) * 0.95 * (1.0 - storm * 0.85);
    let sun_disk = smoothstep(0.99935, 0.99975, sun_cos) * 14.0 * (1.0 - storm * 0.95);
    sky = sky + frame.sun_color.rgb * (mie_wide + mie_tight + sun_disk);

    // Procedural animated FBM volumetric-style cloud deck
    if (dir.y > 0.025) {
        let cloud_t = (180.0 / max(dir.y, 0.08));
        let cloud_uv = dir.xz * cloud_t * 0.0022 + vec2<f32>(time_s * 0.012, time_s * 0.006);
        let c_base = fbm2(cloud_uv);
        let c_detail = fbm2(cloud_uv * 2.7 - vec2<f32>(time_s * 0.018, 0.0));
        // Surf Cove (sky_horizon.w = 1) starts nearly cloudless; the squall
        // still closes the deck.
        let coverage = mix(0.46 + 0.22 * frame.sky_horizon.w, 0.24, storm);
        let cloud_density = smoothstep(coverage, coverage + 0.34, c_base * 0.72 + c_detail * 0.36);

        // Simple silver-lining self-shadow along sun vector
        let c_sun = fbm2(cloud_uv + sun_d.xz * 0.08);
        let light_edge = clamp((c_base - c_sun) * 3.2 + 0.65, 0.15, 1.4);
        let cloud_lit = mix(vec3<f32>(0.96, 0.97, 1.0), frame.sun_color.rgb * 1.15, 0.35) * light_edge;
        let cloud_dark = mix(vec3<f32>(0.36, 0.44, 0.56), vec3<f32>(0.10, 0.13, 0.17), storm);
        let cloud_col = mix(cloud_dark, cloud_lit, (1.0 - storm * 0.62) * (0.45 + 0.55 * light_edge));

        let horizon_fade = smoothstep(0.025, 0.22, dir.y);
        sky = mix(sky, cloud_col, cloud_density * horizon_fade * mix(0.78, 0.94, storm));
    } else if (dir.y < 0.0) {
        // Below-horizon sea bounce tint
        let sea_tint = mix(vec3<f32>(0.02, 0.11, 0.20), vec3<f32>(0.05, 0.08, 0.11), storm);
        sky = mix(frame.sky_horizon.rgb * 0.75, sea_tint, clamp(-dir.y * 4.5, 0.0, 1.0));
    }

    // Underwater teal-blue depth gradient when submerged outside the dry glass tunnel
    if (frame.flags.x > 0.5 && frame.flags.y < 0.5) {
        let uw_top = vec3<f32>(0.04, 0.42, 0.52);
        let uw_deep = vec3<f32>(0.01, 0.09, 0.17);
        let uw_grad = mix(uw_deep, uw_top, smoothstep(-0.45, 0.65, dir.y));
        let snell_window = smoothstep(0.55, 0.92, dir.y) * 0.45;
        sky = mix(uw_grad, sky * vec3<f32>(0.35, 0.85, 0.95), snell_window);
    }

    return sky;
}

// ============================================================================
// Pass 1: Sky Dome (Full-Screen Triangle)
// ============================================================================

struct SkyOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = pos[vid];
    var out: SkyOut;
    out.clip_pos = vec4<f32>(p, 0.99999, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let far_clip = vec4<f32>(in.ndc, 1.0, 1.0);
    let far_world_h = frame.inv_view_proj * far_clip;
    let far_world = far_world_h.xyz / max(abs(far_world_h.w), 1e-5);
    let ray_dir = normalize(far_world - frame.camera_pos.xyz);

    var hdr = evaluate_sky(ray_dir);
    // Darken sky backdrop when deep inside the dark-ops bunker
    if (frame.flags.z > 0.5) {
        hdr = mix(hdr, vec3<f32>(0.012, 0.018, 0.026), 0.85);
    }
    return vec4<f32>(agx_tonemap(hdr), 1.0);
}

// ============================================================================
// Pass 0: 2048x2048 Directional Shadow Map (Depth-Only) & 3x3 PCF Sampler
// ============================================================================

@vertex
fn vs_shadow_solid(v: SolidVertIn) -> @builtin(position) vec4<f32> {
    return frame.light_view_proj * vec4<f32>(v.pos, 1.0);
}

@vertex
fn vs_shadow_dynamic(v: SolidVertIn, inst: DynamicInstIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(inst.inst_c0, inst.inst_c1, inst.inst_c2, inst.inst_c3);
    let world_p = (model * vec4<f32>(v.pos, 1.0)).xyz;
    return frame.light_view_proj * vec4<f32>(world_p, 1.0);
}

fn sample_shadow_pcf(world_pos: vec3<f32>, normal: vec3<f32>, ndotl: f32) -> f32 {
    // Normal-offset + slope-scaled depth bias prevents shadow acne on steep cliffs & roofs
    let normal_offset = 0.08 + 0.14 * (1.0 - clamp(ndotl, 0.0, 1.0));
    let biased_wp = world_pos + normal * normal_offset;
    let light_clip = frame.light_view_proj * vec4<f32>(biased_wp, 1.0);
    let inv_w = 1.0 / max(abs(light_clip.w), 1e-5);
    let ndc = light_clip.xyz * inv_w;

    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let depth = ndc.z;

    // Smoothly fade to unshadowed outside the directional shadow frustum
    let edge_x = min(uv.x, 1.0 - uv.x);
    let edge_y = min(uv.y, 1.0 - uv.y);
    let edge_dist = min(edge_x, edge_y);
    let in_bounds = select(0.0, 1.0, edge_dist > 0.002 && depth > 0.0005 && depth < 0.9995);
    let edge_fade = smoothstep(0.002, 0.045, edge_dist);

    let texel = max(frame.hero_pos.w, 1.0 / 2048.0);
    let slope_bias = 0.0012 + 0.0020 * (1.0 - clamp(ndotl, 0.0, 1.0));
    let cmp_depth = clamp(depth - slope_bias, 0.0, 1.0);
    let safe_uv = clamp(uv, vec2<f32>(0.001), vec2<f32>(0.999));

    var sum = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let offset = vec2<f32>(f32(dx), f32(dy)) * texel * 1.15;
            sum = sum + textureSampleCompareLevel(
                shadow_map,
                shadow_sampler,
                safe_uv + offset,
                cmp_depth,
            );
        }
    }
    let pcf = sum * (1.0 / 9.0);
    return mix(1.0, pcf, in_bounds * edge_fade);
}

// ============================================================================
// Pass 2 & 3: Procedural World-Space PBR Solid + Instanced Dynamic Solid
// ============================================================================

struct SolidVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) material_id: u32,
    @location(2) normal: vec3<f32>,
    @location(3) wetness: f32,
    @location(4) uv: vec2<f32>,
    @location(5) ao: f32,
    @location(6) tint_pack: u32,
    // Fast surface film. Pore / moisture still rides in `wetness`; only the
    // Surf Cove sand material reads `film`.
    @location(7) film: f32,
};

struct DynamicInstIn {
    @location(8) inst_c0: vec4<f32>,
    @location(9) inst_c1: vec4<f32>,
    @location(10) inst_c2: vec4<f32>,
    @location(11) inst_c3: vec4<f32>,
    @location(12) inst_color: vec4<f32>,
    @location(13) inst_mat: u32,
};

struct SolidVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) wetness: f32,
    @location(4) ao: f32,
    @location(5) tint: vec4<f32>,
    @location(6) @interpolate(flat) material_id: u32,
    @location(7) film: f32,
};

fn safe_normalize(v: vec3<f32>) -> vec3<f32> {
    let len = length(v);
    return select(vec3<f32>(0.0, 1.0, 0.0), v / len, len > 1e-5);
}

@vertex
fn vs_solid(v: SolidVertIn) -> SolidVertOut {
    var out: SolidVertOut;
    out.clip_pos = frame.view_proj * vec4<f32>(v.pos, 1.0);
    out.world_pos = v.pos;
    out.normal = safe_normalize(v.normal);
    out.uv = v.uv;
    out.wetness = v.wetness;
    out.ao = v.ao;
    out.tint = unpack4x8unorm(v.tint_pack);
    out.material_id = v.material_id;
    out.film = v.film;
    return out;
}

@vertex
fn vs_dynamic(v: SolidVertIn, inst: DynamicInstIn) -> SolidVertOut {
    let model = mat4x4<f32>(inst.inst_c0, inst.inst_c1, inst.inst_c2, inst.inst_c3);
    let world_p = (model * vec4<f32>(v.pos, 1.0)).xyz;
    let rot_scale = mat3x3<f32>(inst.inst_c0.xyz, inst.inst_c1.xyz, inst.inst_c2.xyz);
    let world_n = safe_normalize(rot_scale * v.normal);

    let v_tint = unpack4x8unorm(v.tint_pack);
    let use_inst_col = select(vec3<f32>(1.0), inst.inst_color.rgb, inst.inst_color.a > 0.001);

    var mat_id = v.material_id;
    if (v.material_id == 0u && inst.inst_mat != 0xFFFFFFFFu) {
        mat_id = inst.inst_mat;
    }

    var out: SolidVertOut;
    out.clip_pos = frame.view_proj * vec4<f32>(world_p, 1.0);
    out.world_pos = world_p;
    out.normal = world_n;
    out.uv = v.uv;
    out.wetness = v.wetness;
    out.ao = v.ao;
    out.tint = vec4<f32>(v_tint.rgb * use_inst_col, v_tint.a);
    out.material_id = mat_id;
    out.film = v.film;
    return out;
}

struct PbrMaterial {
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    emissive: vec3<f32>,
    subsurface: f32,
    normal_perturb: vec3<f32>,
};

fn decode_material(
    mat_id: u32,
    wp: vec3<f32>,
    n: vec3<f32>,
    uv: vec2<f32>,
    wetness: f32,
    film: f32,
    tint: vec3<f32>,
) -> PbrMaterial {
    var m: PbrMaterial;
    m.albedo = vec3<f32>(0.55, 0.55, 0.55);
    m.roughness = 0.72;
    m.metallic = 0.0;
    m.emissive = vec3<f32>(0.0);
    m.subsurface = 0.0;
    m.normal_perturb = vec3<f32>(0.0);

    let storm = frame.sun_dir.w;
    let rain_wet = clamp(wetness + storm * 0.35 * clamp(n.y, 0.0, 1.0), 0.0, 1.0);
    let n_low = fbm3(wp * 0.14);
    let n_mid = fbm3(wp * 0.75);
    let n_hi = noise3(wp * 4.5);
    let n_micro = noise3(wp * 14.0);
    // Multi-scale relief derivatives for crisp rocky/masonry micro-normals up close
    let n_dx = noise3(wp * 1.35 + vec3<f32>(0.22, 0.0, 0.0)) - noise3(wp * 1.35 - vec3<f32>(0.22, 0.0, 0.0));
    let n_dz = noise3(wp * 1.35 + vec3<f32>(0.0, 0.0, 0.22)) - noise3(wp * 1.35 - vec3<f32>(0.0, 0.0, 0.22));
    let n_fine_dx = noise3(wp * 6.8 + vec3<f32>(0.15, 0.0, 0.0)) - noise3(wp * 6.8 - vec3<f32>(0.15, 0.0, 0.0));
    let n_fine_dz = noise3(wp * 6.8 + vec3<f32>(0.0, 0.0, 0.15)) - noise3(wp * 6.8 - vec3<f32>(0.0, 0.0, 0.15));

    let surface_pixel_m = max(fwidth(wp.x), fwidth(wp.z));
    let paint_aa = max(0.004, fwidth(uv.x));
    switch (mat_id) {
        case MAT_INTERTIDAL_ROCK: {
            // RockForge supplies mineral, crevice retention and the live water film.
            let crevice = clamp(uv.y, 0.0, 1.0);
            let grain_frame = vec3<f32>(wp.x * 1.05 + wp.y * 0.7, wp.y * 3.5 - wp.z * 0.44, wp.z * 1.6);
            let fracture = fbm3(grain_frame + vec3<f32>(n_mid * 1.8));
            let shelf = smoothstep(0.31, 0.68, fracture * 0.78 + uv.x * 0.28);
            let patina = smoothstep(0.49, 0.73, n_mid * 0.7 + n_hi * 0.30)
                * smoothstep(0.15, 0.75, n.y) * (1.0 - rain_wet * 0.68);
            let granite = mix(vec3f(0.15, 0.157, 0.157), vec3f(0.29, 0.271, 0.231), shelf);
            let sharpness = 1.0 - smoothstep(0.012, 0.059, surface_pixel_m);
            // Two joint sets split the worn granite into blocks, as on the
            // Swash boulders: long, slightly wandering, a few centimetres
            // wide, dark inside. A third, finer set only shows in patches.
            let wander = vec3f(n_mid, n_hi, n_low) - 0.5;
            let j1 = dot(wp, vec3f(0.80, 0.22, -0.55)) / 1.37 + wander.x * 0.55 + wander.y * 0.07;
            let j2 = dot(wp, vec3f(-0.21, 0.93, 0.30)) / 0.83 + wander.z * 0.60 + wander.y * 0.09;
            let j3 = dot(wp, vec3f(0.46, 0.35, 0.82)) / 0.41 + wander.x * 1.10 + wander.y * 0.20;
            let d1 = abs(j1 - round(j1)) * 1.37;
            let d2 = abs(j2 - round(j2)) * 0.83;
            let d3 = abs(j3 - round(j3)) * 0.41;
            let px = surface_pixel_m;
            let open2 = smoothstep(0.40, 0.56, noise3(wp * 0.9 + 7.0));
            let open3 = smoothstep(0.56, 0.72, noise3(wp * 1.6 + 19.0)) * sharpness;
            let cracks = max(max(1.0 - smoothstep(0.010, 0.040 + px, d1),
                (1.0 - smoothstep(0.006, 0.026 + px, d2)) * open2),
                (1.0 - smoothstep(0.002, 0.010 + px, d3)) * open3 * 0.7);
            // The rims of an open joint are worn back and paler.
            let rims = (1.0 - smoothstep(0.03, 0.14, d1)) * (1.0 - cracks);
            let feldspar = 0.45 * smoothstep(0.50, 0.85, noise3(wp * 95.0))
                * (1.0 - smoothstep(0.004, 0.012, px));
            let porous_darkening = mix(1.0, 0.46, rain_wet * (0.72 + 0.28 * crevice));
            m.albedo = mix(granite, vec3<f32>(0.22, 0.205, 0.11), patina * 0.62)
                * (0.83 + n_hi * 0.22 + n_micro * 0.14 + rims * 0.10) * (1.0 - 0.80 * cracks)
                * porous_darkening + vec3f(0.14, 0.133, 0.119) * feldspar * (1.0 - rain_wet * 0.54);
            // Algae and the daily tide stain the foot dark; lichen and salt
            // bleach the crown in patches.
            let tide = 1.0 - smoothstep(-0.05, 0.42, wp.y - SEA_LEVEL_Y + (n_mid - 0.5) * 0.7 + (n_hi - 0.5) * 0.18);
            let bleached = smoothstep(0.50, 0.68, n_mid * 0.55 + n_hi * 0.45) * smoothstep(0.1, 0.8, n.y);
            m.albedo = mix(m.albedo * (1.0 + 0.28 * bleached), m.albedo * vec3f(0.42, 0.45, 0.36), tide * 0.85);
            m.roughness = mix(0.86 - n_hi * 0.17, 0.23 + crevice * 0.17, rain_wet);
            // The low sun turns any broad normal wobble into dark blotches, so
            // most of the relief sits at grain scale: pits and crystals.
            let relief = vec3<f32>(n_dx, (n_hi - 0.5) * 0.4, n_dz) * 0.09;
            let pit = wp * 21.0;
            let pits = vec3f(noise3(pit + vec3f(0.3, 0.0, 0.0)) - noise3(pit - vec3f(0.3, 0.0, 0.0)),
                noise3(pit + vec3f(0.0, 0.3, 0.0)) - noise3(pit - vec3f(0.0, 0.3, 0.0)),
                noise3(pit + vec3f(0.0, 0.0, 0.3)) - noise3(pit - vec3f(0.0, 0.0, 0.3)))
                * 0.30 * (1.0 - smoothstep(0.010, 0.030, px));
            let micro = vec3<f32>(n_fine_dx, (n_micro - 0.5) * 0.4, n_fine_dz) * 0.20 + pits;
            m.normal_perturb = relief + micro * (1.0 - rain_wet * 0.52);
        }
        case MAT_SWASH_BEACH: {
            let ripples = sin(wp.z * 16.0 + wp.x * 1.8 + n_mid * 5.3) * 0.5 + 0.5;
            let fine = 1.0 - smoothstep(0.012, 0.049, surface_pixel_m);
            // Grain is a few percent of luminance (Swash look-targets, section
            // 6); shell fragments are rare instead of a regular blotch pattern.
            let shell_grain = smoothstep(0.86, 0.95, noise3(wp * 42.0)) * fine;
            let grain = 1.0 + (noise3(wp * 170.0) - 0.5) * 0.12 * fine;
            let dry = mix(vec3<f32>(0.32, 0.263, 0.196), vec3<f32>(0.54, 0.465, 0.342), n_hi * 0.63 + n_low * 0.37);
            let dunes = uv.x * smoothstep(0.21, 0.57, n_mid * 0.48 + n_low * 0.52);
            let dune_soil = mix(vec3f(0.24, 0.23, 0.135), vec3f(0.26, 0.30, 0.133), n_mid);
            let ash = uv.y * (0.56 + n_micro * 0.44);
            let sand = mix(dry + shell_grain * 0.18, dune_soil, dunes * 0.79);
            // `wetness` carries the persistent pore layer: matte, broad albedo
            // darkening. `film` is the fast surface film: low roughness, a
            // flattened micro-normal and a narrow sun sheen (see shade_solid).
            // Moisture comes in steps, after Zicore/swash (MIT, sand.wgsl):
            // capillarity draws an uneven, fairly narrow border between dry
            // and damp sand, and only nearly full pores read as saturated.
            let uneven = (noise2(wp.xz * 2.3) - 0.5) * 0.36 + (noise2(wp.xz * 8.7) - 0.5) * 0.24
                + (noise2(wp.xz * 34.0) - 0.5) * 0.14 * fine;
            let pore = clamp(wetness + uneven * smoothstep(0.02, 0.16, wetness) * (1.0 - wetness * 0.6),
                0.0, 1.0);
            let rain_damp = frame.sun_dir.w * 0.22 * clamp(n.y, 0.0, 1.0);
            let damp = max(smoothstep(0.17, 0.25, pore), rain_damp);
            let film_wet = clamp(film, 0.0, 1.0);
            let soaked = max(smoothstep(0.66, 0.82, pore), film_wet);
            m.albedo = mix(sand, vec3f(0.105, 0.088, 0.071) + shell_grain * 0.19, ash)
                * grain
                // Look-targets, section 3.1: damp 0.72 and saturated 0.50 of
                // dry, and more orange, not only darker.
                * mix(vec3f(1.0), vec3f(0.76, 0.72, 0.65), damp)
                * mix(vec3f(1.0), vec3f(0.62, 0.58, 0.51), soaked);
            let matte_rough = mix(mix(0.87, 0.80, damp), 0.52 + n_hi * 0.10, soaked);
            m.roughness = mix(matte_rough, 0.052 + n_hi * 0.045, film_wet);
            let film_flatten = 1.0 - 0.62 * film_wet;
            m.normal_perturb = vec3<f32>(n_fine_dx * 0.24 * film_flatten, 0.0,
                (n_fine_dz * 0.30 + (ripples - 0.5) * 0.10) * film_flatten);
        }
        case MAT_HEARTH_WOOD: {
            let distance_from_fire = distance(wp, frame.hearth_light.xyz);
            let scorch = (1.0 - smoothstep(0.18, 0.73, distance_from_fire));
            let charred = scorch * (0.63 + n_mid * 0.37);
            m.roughness = 0.82;
            if uv.x < -1.5 {
                let pith = vec2f(uv.x + 3.0, uv.y);
                let radius = length(pith * vec2f(1.05, 0.92));
                let angle = atan2(pith.y, pith.x);
                let growth = radius * 61.0 + n_micro * 1.50 + sin(angle * 3.0) * 0.28;
                let ring = 1.0 - smoothstep(0.17, 0.60 + fwidth(growth) * 0.38, abs(sin(growth)));
                let split = (1.0 - smoothstep(0.05, 0.29, abs(sin(angle * 5.0 + radius * 1.1))))
                    * smoothstep(0.33, 0.93, radius);
                let rim = smoothstep(0.86, 1.02, radius);
                let exposed = mix(vec3f(0.41, 0.288, 0.165), vec3f(0.24, 0.151, 0.086), ring * 0.75);
                m.albedo = mix(exposed * (1.0 - 0.63 * split), vec3f(0.061, 0.037, 0.025), max(rim, charred * 0.47));
                m.normal_perturb = vec3f(n_fine_dx, ring - 0.5, n_fine_dz) * 0.17;
            } else {
                let longitudinal = uv * vec2f(6.2, 38.0);
                let grain = noise2(longitudinal + fbm2(longitudinal * 0.27) * 2.9);
                let fiber = longitudinal.y + grain * 1.8 + sin(uv.x * 10.8) * 0.8;
                let checks = (1.0 - smoothstep(0.12, 0.39 + fwidth(fiber) * 0.24, abs(sin(fiber))))
                    * smoothstep(0.32, 0.77, noise2(uv * vec2f(9.5, 18.0)));
                let bark = mix(vec3f(0.115, 0.069, 0.046), vec3f(0.42, 0.272, 0.16), grain * (1.0 - checks * 0.65));
                m.albedo = mix(bark, vec3f(0.043, 0.031, 0.026), charred);
                m.normal_perturb = vec3f(n_fine_dx, grain - 0.5, n_fine_dz) * 0.26;
                m.emissive = vec3f(3.1, 0.33, 0.021) * charred * checks
                    * smoothstep(0.42, 0.77, 0.46 * n_micro + 0.54 * grain)
                    * min(1.45, frame.hearth_light.w);
            }
        }
        case MAT_HEARTH_CHARCOAL: {
            let mineral = smoothstep(0.29, 0.76, n_micro);
            let ash_face = smoothstep(0.08, 0.91, n.y) * uv.y;
            m.albedo = mix(vec3f(0.029, 0.023, 0.021), vec3f(0.173, 0.149, 0.125), ash_face * mineral);
            m.roughness = 0.92;
            let char_heat = (1.0 - smoothstep(0.18, 0.68, uv.x))
                * (1.0 - smoothstep(0.48, 1.09, distance(wp, frame.hearth_light.xyz)))
                * smoothstep(0.66, 0.92, 0.57 * n_micro + 0.43 * uv.y);
            m.emissive = char_heat * min(1.35, frame.hearth_light.w) * vec3f(3.4, 0.27, 0.01);
        }
        case MAT_COVE_DRAGON: {
            let skin = uv * vec2f(23.0, 33.0);
            let row = floor(skin.y);
            let tile = fract(skin + vec2f(0.5 * (row - 2.0 * floor(row * 0.5)), 0.0)) - 0.5;
            let rib = length(vec2f(tile.x, tile.y + tile.x * tile.x * 0.49));
            let coverage = 1.0 - smoothstep(0.23, 0.71, max(fwidth(skin.x), fwidth(skin.y)));
            let plates = (1.0 - smoothstep(0.32, 0.49, rib)) * coverage;
            let mottling = noise2(uv * 4.3) * 0.69 + noise2(uv * vec2f(8.1, 2.2)) * 0.31;
            let patina = mix(vec3f(0.28, 0.301, 0.291), vec3f(0.54, 0.528, 0.461), mottling);
            m.albedo = patina * (0.80 + 0.20 * plates + 0.16 * n_micro);
            m.roughness = 0.67 - plates * 0.26 - 0.07 * n_micro;
            m.subsurface = 0.035;
            m.normal_perturb = vec3f(n_fine_dx, (plates - 0.5) * 0.64, n_fine_dz) * 0.14;
        }
        case MAT_DRAGON_MEMBRANE: {
            let skin = vec2f(abs(uv.x), uv.y);
            let grain = noise2(skin * vec2f(6.2, 29.0));
            let sweep = skin.y * 11.4 + skin.x * 1.2 + sin(skin.x * 0.69 + skin.y * 0.63) * 3.1;
            let striae = (1.0 - smoothstep(0.17, 0.54 + fwidth(sweep) * 0.69, abs(sin(sweep))))
                * smoothstep(0.31, 0.74, grain + 0.22 * noise2(skin * 3.3));
            let weathering = noise2(skin * 3.05 + grain * 0.45);
            let hide = mix(vec3f(0.36, 0.285, 0.24), vec3f(0.69, 0.57, 0.43), weathering);
            m.albedo = hide * (0.91 + 0.16 * grain - 0.31 * striae);
            m.roughness = 0.74 - grain * 0.18;
            m.subsurface = 0.38 * (1.0 - striae * 0.71);
            m.normal_perturb = vec3f(n_fine_dx, grain - 0.5, n_fine_dz) * 0.084;
        }
        case MAT_SAND, MAT_GRASS_MOSS, MAT_BASALT_CLIFF, MAT_WEATHERED_ROCK: {
            // Smooth per-pixel analytical biome blend (eliminates flat-vertex triangle sawtooth!)
            let ripple = sin(wp.x * 2.6 + wp.z * 1.5 + n_low * 3.8) * 0.5 + 0.5;
            let dry_sand = mix(vec3<f32>(0.87, 0.78, 0.60), vec3<f32>(0.96, 0.90, 0.74), n_low * 0.7 + ripple * 0.3);
            let grain = (n_hi - 0.5) * 0.07 + (n_micro - 0.5) * 0.05;
            // Legacy island sand relied on a static altitude band as a fake
            // wet edge. The Surf Cove shore-optics path (sky_horizon.w > 0.5)
            // has a real, persistent two-layer field, so gate the band off
            // there instead of changing unrelated island modes.
            let legacy_band = select(smoothstep(1.9, 0.05, wp.y) * 0.85, 0.0,
                frame.sky_horizon.w > 0.5);
            let shore_wet = clamp(rain_wet + legacy_band, 0.0, 1.0);
            let sand_col = mix(dry_sand + grain, dry_sand * vec3<f32>(0.44, 0.40, 0.35), shore_wet);
            let sand_rough = mix(0.76, 0.10, shore_wet);
            let sand_bump = vec3<f32>(n_fine_dx * 0.14 + (ripple - 0.5) * 0.12, 0.0, n_fine_dz * 0.14);

            // Coherent pockets of fern, standing meadow and exposed soil between grass tufts.
            let deep_fern = vec3<f32>(0.085, 0.19, 0.065);
            let meadow = vec3<f32>(0.22, 0.32, 0.12);
            let soil = vec3<f32>(0.29, 0.23, 0.14);
            let fern_cover = smoothstep(0.31, 0.68, n_low * 0.70 + n_mid * 0.30);
            var grass_col = mix(deep_fern, meadow, fern_cover);
            let wear = smoothstep(0.51, 0.75, n_mid * 0.74 + n_hi * 0.26);
            grass_col = mix(grass_col, soil, wear * (0.58 - rain_wet * 0.27));
            grass_col = grass_col * (0.86 + 0.28 * n_micro);
            grass_col = mix(grass_col, grass_col * vec3<f32>(0.56, 0.68, 0.67), rain_wet * 0.55);
            let grass_rough = mix(0.82, 0.36, rain_wet);
            let grass_bump = vec3<f32>(n_dx * 0.22 + n_fine_dx * 0.18, 0.0, n_dz * 0.22 + n_fine_dz * 0.18);

            // Shifted beds and intermittent column joints expose dark cleavage and lighter chips.
            let stone_domain = noise3(wp * vec3<f32>(0.25, 0.095, 0.23));
            let bed = fract(wp.y * 0.29 + wp.x * 0.039 - wp.z * 0.035 + (n_low - 0.5) * 2.4 + n_mid * 0.38);
            let seam = (1.0 - smoothstep(0.025, 0.13, abs(bed - 0.20))) * smoothstep(0.28, 0.69, stone_domain);
            let column = fract((wp.x + wp.z * 0.48) * 0.52 + wp.y * 0.027 + stone_domain * 0.85);
            let joint = (1.0 - smoothstep(0.018, 0.10, abs(column - 0.34))) * smoothstep(0.36, 0.71, n_mid);
            let crevice = max(seam, joint * 0.92);
            let mineral = smoothstep(0.30, 0.78, n_mid * 0.55 + stone_domain * 0.33 + n_hi * 0.12);
            var basalt_col = mix(vec3<f32>(0.089, 0.084, 0.082), vec3<f32>(0.34, 0.30, 0.25), mineral);
            let flakes = smoothstep(0.68, 0.88, n_hi) * smoothstep(0.49, 0.75, n_micro);
            basalt_col = basalt_col * (1.0 - crevice * 0.52) + vec3<f32>(0.17, 0.13, 0.07) * flakes;
            let moss_patch = smoothstep(0.40, 0.73, n_low * 0.44 + n_mid * 0.42 + n_hi * 0.14 + rain_wet * 0.10);
            let moss_ledge = smoothstep(0.48, 0.89, n.y) * smoothstep(0.2, 3.5, wp.y) * moss_patch;
            basalt_col = mix(basalt_col, vec3<f32>(0.17, 0.23, 0.098), moss_ledge * 0.78);
            let streak = smoothstep(0.32, 0.74, noise2(vec2<f32>(wp.x * 0.55 + wp.z * 0.55, wp.y * 0.12)));
            let shore_spray = smoothstep(3.2, 0.2, wp.y) * 0.65;
            let wet_amt = clamp(max(rain_wet * (0.72 + 0.45 * streak), shore_spray), 0.0, 1.0);
            basalt_col = mix(basalt_col, basalt_col * vec3<f32>(0.42, 0.47, 0.51), wet_amt);
            let basalt_rough = mix(0.82 - flakes * 0.12, 0.26, wet_amt);
            let nearby = 1.0 - smoothstep(30.0, 118.0, distance(wp, frame.camera_pos.xyz));
            let rock_gradient = vec3<f32>(
                n_dx * 0.39 + nearby * n_fine_dx * 0.27,
                (bed - 0.5) * seam * 0.22 + (stone_domain - 0.5) * 0.34,
                n_dz * 0.39 + nearby * n_fine_dz * 0.27,
            );
            let rock_bump = rock_gradient - n * dot(n, rock_gradient);

            let h_jitter = wp.y + (n_low - 0.5) * 1.6 + (n_mid - 0.5) * 0.5;
            let sand_to_grass = smoothstep(1.9, 3.8, h_jitter);
            let slope_rock = smoothstep(0.82, 0.55, n.y + (n_mid - 0.5) * 0.12);
            let base_col = mix(sand_col, grass_col, sand_to_grass);
            let base_rough = mix(sand_rough, grass_rough, sand_to_grass);
            let base_bump = mix(sand_bump, grass_bump, sand_to_grass);

            // Terrain faces mix across the interpolated normal. The flat material ID only
            // forces rock in the isolated RT material view, where it labels whole surfaces.
            let cliff_w = select(0.0, 0.76, mat_id == MAT_BASALT_CLIFF && frame.flags.z > 0.5);
            let rock_w = max(max(slope_rock, cliff_w), select(0.0, 1.0, mat_id == MAT_WEATHERED_ROCK));
            m.albedo = mix(base_col, basalt_col, rock_w);
            m.roughness = mix(base_rough, basalt_rough, rock_w);
            m.subsurface = (1.0 - rock_w) * sand_to_grass * 0.28;
            m.normal_perturb = mix(base_bump, rock_bump, rock_w);
        }
        case MAT_ASPHALT_ROAD: {
            let base = mix(vec3<f32>(0.09, 0.095, 0.105), vec3<f32>(0.15, 0.155, 0.165), n_hi);
            var col = base;
            // Dashed yellow centerline (uv.x near 0.5) & crisp white shoulders
            let u_center = abs(uv.x - 0.5);
            let dash = step(0.45, fract(uv.y * 0.35));
            let center_line = (1.0 - smoothstep(0.012, 0.022, u_center)) * dash;
            let shoulder_line = smoothstep(0.42, 0.435, u_center) * (1.0 - smoothstep(0.455, 0.47, u_center));
            col = mix(col, vec3<f32>(0.88, 0.68, 0.12), center_line * 0.92);
            col = mix(col, vec3<f32>(0.86, 0.88, 0.90), shoulder_line * 0.88);
            m.albedo = mix(col, col * 0.62, rain_wet * 0.7);
            m.roughness = mix(0.76, 0.18, rain_wet);
            m.normal_perturb = vec3<f32>(n_hi - 0.5, 0.0, n_mid - 0.5) * 0.06;
        }
        case MAT_CAUSEWAY_PAVEMENT: {
            let across = uv.x;
            let station = uv.y;
            let grain = smoothstep(0.54, 0.78, noise3(wp * 42.0))
                * (1.0 - smoothstep(0.010, 0.044, surface_pixel_m));
            let tread = (abs(abs(across) - 1.85) - 0.74) / 0.26;
            let lane_polish = exp(-tread * tread);
            let repair_delta = vec2<f32>((station - 20.0) / 1.9, (across - 1.2) / 0.9);
            let settlement = exp(-dot(repair_delta, repair_delta));
            let joint_delta = (station - 42.886) / 0.045;
            let joint = exp(-joint_delta * joint_delta);
            let mineral = vec3<f32>(0.175, 0.162, 0.143);
            let base = mix(vec3<f32>(0.061, 0.064, 0.066), mineral, grain * 0.62 + n_micro * 0.14);
            let repairs = base * (0.94 + n_mid * 0.083 - settlement * 0.25 - joint * 0.44 + lane_polish * 0.035);
            let phase = station % 9.0;
            let dash = smoothstep(0.0, 0.12, phase) * (1.0 - smoothstep(3.9, 4.02, phase));
            let center = (1.0 - smoothstep(0.057, 0.057 + paint_aa, abs(across))) * dash;
            let edge = 1.0 - smoothstep(0.048, 0.048 + paint_aa, abs(abs(across) - 3.95));
            let paint_wear = 0.87 + 0.13 * n_micro - grain * 0.14;
            let yellow = mix(repairs, vec3<f32>(0.73, 0.51, 0.066), center * paint_wear);
            let color = mix(yellow, vec3<f32>(0.73, 0.75, 0.72), edge * paint_wear);
            m.albedo = color * (1.0 - 0.34 * rain_wet);
            m.roughness = mix(0.82 - lane_polish * 0.13, 0.21, rain_wet);
            m.normal_perturb = vec3<f32>(n_fine_dx, 0.0, n_fine_dz) * (0.038 - 0.015 * rain_wet);
        }
        case MAT_LIMESTONE_WALL: {
            // Sunlit Mediterranean warm limestone ashlar blocks with carved mortar bevels & plaster grain
            let bx = wp.x + wp.z;
            let by = wp.y;
            let row = floor(by * 1.8);
            let st_x = bx * 0.85 + (row % 2.0) * 0.5;
            let fx = fract(st_x);
            let fy = fract(by * 1.8);
            let mortar = smoothstep(0.025, 0.075, fx) * smoothstep(0.025, 0.075, 1.0 - fx)
                       * smoothstep(0.035, 0.095, fy) * smoothstep(0.035, 0.095, 1.0 - fy);
            let block_id = hash21(vec2<f32>(floor(st_x), row));
            let weather_stain = smoothstep(0.35, 0.82, fbm2(vec2<f32>(bx * 0.32, by * 0.18)));
            var stone_col = mix(vec3<f32>(0.76, 0.70, 0.59), vec3<f32>(0.91, 0.87, 0.77), block_id * 0.62 + n_low * 0.38);
            stone_col = mix(stone_col, stone_col * vec3<f32>(0.84, 0.83, 0.80), weather_stain * 0.35) + (n_micro - 0.5) * 0.04;
            let mortar_col = vec3<f32>(0.42, 0.39, 0.34);
            m.albedo = mix(mortar_col, stone_col, mortar) * mix(1.0, 0.72, rain_wet * 0.55);
            m.roughness = clamp(mix(0.92, 0.66, mortar) - rain_wet * 0.32, 0.14, 0.95);
            let bevel_x = (smoothstep(0.0, 0.12, fx) - smoothstep(0.88, 1.0, fx)) * 0.22;
            let bevel_y = (smoothstep(0.0, 0.14, fy) - smoothstep(0.86, 1.0, fy)) * 0.24;
            m.normal_perturb = vec3<f32>(bevel_x + n_fine_dx * 0.16, bevel_y, n_fine_dz * 0.16 + (n_mid - 0.5) * 0.10);
        }
        case MAT_TERRACOTTA_ROOF: {
            // Sculpted curved Adriatic terracotta barrel tiles with sunlit ridges & weathered joints
            let rib_phase = (wp.x + wp.z) * 14.5 + uv.x * 24.0;
            let rib = sin(rib_phase) * 0.5 + 0.5;
            let rib_slope = cos(rib_phase);
            let row_lap = fract((wp.x - wp.z) * 2.4 + uv.y * 6.0);
            let lap_shadow = smoothstep(0.0, 0.14, row_lap);
            let tile_var = hash21(floor(wp.xz * 2.4));
            let clay_a = vec3<f32>(0.64, 0.23, 0.11);
            let clay_b = vec3<f32>(0.84, 0.39, 0.18);
            var col = mix(clay_a, clay_b, tile_var * 0.62 + n_low * 0.38);
            col = col * (0.76 + 0.30 * rib) * (0.78 + 0.22 * lap_shadow) + (n_micro - 0.5) * 0.04;
            m.albedo = mix(col, col * 0.64, rain_wet * 0.55);
            m.roughness = mix(0.64, 0.18, rain_wet);
            m.normal_perturb = vec3<f32>(rib_slope * 0.38 + n_fine_dx * 0.10, (lap_shadow - 0.5) * 0.18, n_fine_dz * 0.12);
        }
        case MAT_TIMBER_DOCK: {
            let plank_idx = floor((wp.x + wp.z * 0.2) * 3.5);
            let plank_f = fract((wp.x + wp.z * 0.2) * 3.5);
            let seam = smoothstep(0.03, 0.08, plank_f) * smoothstep(0.03, 0.08, 1.0 - plank_f);
            let grain = noise2(vec2<f32>(wp.x * 2.0, wp.z * 14.0 + plank_idx * 3.1));
            let wood = mix(vec3<f32>(0.30, 0.21, 0.14), vec3<f32>(0.44, 0.33, 0.23), grain * 0.6 + hash21(vec2<f32>(plank_idx, 1.0)) * 0.4);
            m.albedo = mix(wood * 0.35, wood, seam) * mix(1.0, 0.65, rain_wet);
            m.roughness = mix(0.78, 0.28, rain_wet);
            m.normal_perturb = vec3<f32>((grain - 0.5) * 0.12, 0.0, (seam - 0.5) * 0.18);
        }
        case MAT_SHORE_TIMBER: {
            let board = vec2f(uv.x * 37.0, uv.y * 2.3 + n_mid);
            let fibers = noise2(board + vec2f(n_mid * 2.3, 0.0));
            let groove = smoothstep(0.38, 0.78, 0.69 * fibers + 0.31 * n_micro);
            let silver = vec3f(0.35, 0.29, 0.218);
            let heartwood = vec3f(0.18, 0.111, 0.064);
            m.albedo = mix(heartwood, silver, groove) * (0.72 + 0.28 * n_mid)
                * mix(1.0, 0.62, rain_wet);
            m.roughness = mix(0.85 - fibers * 0.13, 0.32, rain_wet);
            m.normal_perturb = 0.20 * vec3f(n_fine_dx, 0.0, n_fine_dz);
        }
        case MAT_DARK_GUNMETAL: {
            // Brushed dark sci-fi metallic panels with seam grid
            let gx = fract(wp.x * 0.5);
            let gy = fract(wp.y * 0.5);
            let gz = fract(wp.z * 0.5);
            let seam_x = smoothstep(0.015, 0.035, gx) * smoothstep(0.015, 0.035, 1.0 - gx);
            let seam_y = smoothstep(0.015, 0.035, gy) * smoothstep(0.015, 0.035, 1.0 - gy);
            let seam_z = smoothstep(0.015, 0.035, gz) * smoothstep(0.015, 0.035, 1.0 - gz);
            let seam = mix(min(seam_x, seam_y), min(seam_x, seam_z), abs(n.y));
            let brush = noise2(vec2<f32>(wp.x * 18.0 + wp.z * 18.0, wp.y * 3.0));
            let metal_col = mix(vec3<f32>(0.07, 0.085, 0.105), vec3<f32>(0.14, 0.165, 0.195), brush * 0.55 + n_low * 0.45);
            m.albedo = mix(metal_col * 0.32, metal_col, seam);
            m.metallic = 0.84;
            m.roughness = mix(0.42, 0.24, seam) - rain_wet * 0.08;
        }
        case MAT_EMISSIVE_CYAN: {
            m.albedo = vec3<f32>(0.25, 0.90, 1.0);
            m.roughness = 0.20;
            m.emissive = vec3<f32>(0.22, 3.1, 4.0);
        }
        case MAT_EMISSIVE_AMBER: {
            m.albedo = vec3<f32>(1.0, 0.68, 0.22);
            m.roughness = 0.22;
            m.emissive = vec3<f32>(3.8, 1.95, 0.28);
        }
        case MAT_EMISSIVE_CRIMSON: {
            m.albedo = vec3<f32>(1.0, 0.20, 0.18);
            m.roughness = 0.22;
            m.emissive = vec3<f32>(3.6, 0.26, 0.20);
        }
        case MAT_WILDFLOWER: {
            let vein = 0.87 + 0.13 * n_hi;
            m.albedo = vec3<f32>(0.86, 0.83, 0.75) * vein;
            m.roughness = mix(0.72, 0.41, rain_wet);
            m.subsurface = 0.5;
        }
        case MAT_TRAIL_EARTH: {
            let grit = smoothstep(0.61, 0.82, n_hi * 0.36 + n_micro * 0.64);
            let worn = vec3<f32>(0.33, 0.235, 0.153) * (0.80 + 0.40 * n_mid) + grit * 0.12;
            let grassy_edge = vec3<f32>(0.145, 0.235, 0.078) * (0.76 + 0.48 * n_mid);
            let fringe = smoothstep(0.67, 1.02, abs(uv.x * 2.0 - 1.0) + (n_hi - 0.5) * 0.35);
            m.albedo = mix(worn, grassy_edge, fringe) * mix(1.0, 0.63, rain_wet);
            m.roughness = mix(0.83, 0.42, rain_wet);
            m.normal_perturb = vec3<f32>(n_fine_dx, 0.0, n_fine_dz) * 0.26;
        }
        case MAT_FOLIAGE_PALM: {
            let vein = sin(uv.x * 28.0 + n_mid * 3.0) * 0.5 + 0.5;
            let frond = mix(vec3<f32>(0.11, 0.41, 0.095), vec3<f32>(0.30, 0.60, 0.14), n_mid * 0.7 + vein * 0.3);
            m.albedo = frond * (0.88 + 0.22 * n_hi);
            m.roughness = mix(0.46, 0.22, rain_wet);
            m.subsurface = 0.85;
            m.normal_perturb = vec3<f32>(n_fine_dx * 0.28, (vein - 0.5) * 0.18, n_fine_dz * 0.28);
        }
        case MAT_FOLIAGE_PINE: {
            let needle = mix(vec3<f32>(0.055, 0.22, 0.085), vec3<f32>(0.16, 0.37, 0.13), n_mid * 0.65 + n_hi * 0.35);
            m.albedo = needle * (0.85 + 0.28 * n_micro);
            m.roughness = mix(0.60, 0.28, rain_wet);
            m.subsurface = 0.62;
            m.normal_perturb = vec3<f32>(n_fine_dx * 0.32, (n_hi - 0.5) * 0.22, n_fine_dz * 0.32);
        }
        case MAT_COBBLESTONE: {
            let cx = wp.x * 2.4;
            let cz = wp.z * 2.4;
            let row = floor(cz);
            let sx = cx + (row % 2.0) * 0.5;
            let fx = fract(sx);
            let fz = fract(cz);
            let stone = smoothstep(0.06, 0.16, fx) * smoothstep(0.06, 0.16, 1.0 - fx)
                      * smoothstep(0.06, 0.16, fz) * smoothstep(0.06, 0.16, 1.0 - fz);
            let cid = hash21(vec2<f32>(floor(sx), row));
            let c_col = mix(vec3<f32>(0.54, 0.50, 0.45), vec3<f32>(0.74, 0.69, 0.60), cid);
            m.albedo = mix(vec3<f32>(0.28, 0.26, 0.23), c_col, stone) * mix(1.0, 0.62, rain_wet);
            m.roughness = mix(0.86, 0.26, rain_wet);
            m.normal_perturb = vec3<f32>((fx - 0.5) * 0.25, 0.0, (fz - 0.5) * 0.25);
        }
        case MAT_MOUNTED_VEHICLE: {
            m.albedo = vec3<f32>(1.0);
            m.roughness = clamp(wetness - 0.055 * storm, 0.08, 1.0);
        }
        case MAT_VEHICLE_PAINT: {
            m.albedo = vec3<f32>(0.85, 0.87, 0.90);
            m.metallic = 0.58;
            m.roughness = 0.14;
        }
        case MAT_CHARACTER_SKIN: {
            m.albedo = vec3<f32>(0.82, 0.68, 0.58);
            m.roughness = 0.58;
            m.subsurface = 0.30;
        }
        case MAT_SPIDER_CHITIN: {
            let irid = mix(vec3<f32>(0.10, 0.07, 0.14), vec3<f32>(0.28, 0.09, 0.16), n_mid);
            m.albedo = irid;
            m.metallic = 0.38;
            m.roughness = 0.22;
        }
        default: {
            m.albedo = vec3<f32>(0.6, 0.6, 0.6);
            m.roughness = 0.65;
        }
    }

    // Apply vertex / instance tint (except pure emissive strips which keep vivid HDR color)
    if (mat_id != MAT_EMISSIVE_CYAN && mat_id != MAT_EMISSIVE_AMBER && mat_id != MAT_EMISSIVE_CRIMSON) {
        m.albedo = m.albedo * tint;
    }
    return m;
}

// GGX Microfacet PBR helpers
fn d_ggx(ndoth: f32, rough: f32) -> f32 {
    let a = rough * rough;
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}

fn g_schlick_ggx(ndotv: f32, rough: f32) -> f32 {
    let r = rough + 1.0;
    let k = (r * r) * 0.125;
    return ndotv / max(ndotv * (1.0 - k) + k, 1e-5);
}

fn g_smith(ndotv: f32, ndotl: f32, rough: f32) -> f32 {
    return g_schlick_ggx(ndotv, rough) * g_schlick_ggx(ndotl, rough);
}

fn f_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn eval_point_light(
    wp: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    albedo: vec3<f32>,
    f0: vec3<f32>,
    rough: f32,
    metallic: f32,
    lpos: vec3<f32>,
    lcol: vec3<f32>,
    radius: f32,
) -> vec3<f32> {
    let to_l = lpos - wp;
    let dist = length(to_l);
    if (dist > radius) {
        return vec3<f32>(0.0);
    }
    let l = to_l / max(dist, 1e-4);
    let atten = pow(clamp(1.0 - dist / radius, 0.0, 1.0), 2.0) / (1.0 + dist * dist * 0.045);
    let ndotl = max(dot(n, l), 0.0);
    let h = normalize(v + l);
    let ndoth = max(dot(n, h), 0.0);
    let ndotv = max(dot(n, v), 0.001);
    let f = f_schlick(max(dot(h, v), 0.0), f0);
    let d = d_ggx(ndoth, rough);
    let g = g_smith(ndotv, ndotl, rough);
    let spec = (d * g * f) / max(4.0 * ndotv * ndotl, 0.001);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    return (kd * albedo / PI + spec) * lcol * ndotl * atten;
}

fn shade_solid(in: SolidVertOut, front_facing: bool) -> vec4<f32> {
    let base_n = normalize(select(-in.normal, in.normal, front_facing));
    let wp = in.world_pos;
    let time_s = frame.camera_pos.w;

    var mat = decode_material(in.material_id, wp, base_n, in.uv, in.wetness, in.film, in.tint.rgb);
    let beach_film = select(0.0, clamp(in.film, 0.0, 1.0), in.material_id == MAT_SWASH_BEACH);
    if (in.material_id == MAT_MOUNTED_VEHICLE) {
        mat.metallic = in.tint.a;
    }
    let n = normalize(base_n + mat.normal_perturb);
    let v = normalize(frame.camera_pos.xyz - wp);
    let l = normalize(frame.sun_dir.xyz);
    let h = normalize(v + l);

    let ndotv = max(dot(n, v), 0.001);
    let ndotl = max(dot(n, l), 0.0);
    let ndoth = max(dot(n, h), 0.0);
    let hdotv = max(dot(h, v), 0.0);

    let f0 = mix(vec3<f32>(0.04), mat.albedo, mat.metallic);
    let f = f_schlick(hdotv, f0);
    let d = d_ggx(ndoth, max(mat.roughness, 0.06));
    let g = g_smith(ndotv, ndotl, max(mat.roughness, 0.06));
    let spec = (d * g * f) / max(4.0 * ndotv * ndotl, 0.001);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - mat.metallic);

    // Attenuate exterior sun inside deep bunker / underwater depths + 3x3 PCF Directional Shadows
    var sun_vis = 1.0;
    if (frame.flags.z > 0.5) {
        sun_vis = 0.14;
    } else {
        let shadow_pcf = sample_shadow_pcf(wp, base_n, ndotl);
        // Slightly soften shadows during heavy overcast storm
        sun_vis = mix(shadow_pcf, mix(0.45, 1.0, shadow_pcf), frame.sun_dir.w * 0.65);
    }
    if (wp.y < SEA_LEVEL_Y) {
        let depth_below = SEA_LEVEL_Y - wp.y;
        sun_vis = sun_vis * exp(-depth_below * 0.075);
    }

    // Rich sunlit warmth on direct radiance
    let sun_warm = frame.sun_color.rgb * vec3<f32>(1.04, 1.00, 0.94);
    let sun_radiance = sun_warm * frame.sun_color.w * sun_vis;
    var color = (kd * mat.albedo / PI + spec) * sun_radiance * ndotl;
    // A narrow film sheen on wet Surf Cove sand only; rocks and all other
    // materials keep their existing response (beach_film is zero for them).
    if (beach_film > 0.001) {
        let sheen_cos = max(dot(n, h), 0.0);
        color += sun_radiance * (pow(sheen_cos, 280.0) * 1.5 + pow(sheen_cos, 56.0) * 0.10)
            * beach_film * ndotl;
    }

    // Vivid backlit foliage & moss subsurface scattering (passes sunlit warmth through leaves)
    if (mat.subsurface > 0.01) {
        let back_view = pow(max(dot(v, -l), 0.0), 3.0) * 0.45;
        let wrap_n = pow(clamp(dot(v, -l + n * 0.32), 0.0, 1.0), 2.4) * 0.35;
        let transmission_color = select(vec3f(0.55, 0.85, 0.22), vec3f(1.3, 0.64, 0.31), in.material_id == MAT_DRAGON_MEMBRANE);
        let sss_tint = mix(mat.albedo, transmission_color * mat.albedo * 1.8, 0.45);
        color = color + sss_tint * sun_radiance * (back_view + wrap_n) * mat.subsurface;
    }

    // Hemisphere sky-blue shadow fill (never muddy grey!) + warm sunlit ground bounce
    let hemi = n.y * 0.5 + 0.5;
    let sky_fill = mix(
        frame.sky_horizon.rgb * vec3<f32>(0.42, 0.52, 0.68),
        frame.sky_zenith.rgb * vec3<f32>(0.68, 0.86, 1.18),
        hemi,
    );
    // On a sunlit beach the bright sand and haze fill the shade as well, so it
    // is blue-grey, not navy.
    let fill_luma = dot(sky_fill, vec3<f32>(0.2126, 0.7152, 0.0722));
    let beach_fill = mix(sky_fill, fill_luma * vec3<f32>(1.10, 1.0, 0.92), 0.62 * frame.sky_horizon.w);
    let ground_bounce = mix(vec3<f32>(0.09, 0.12, 0.10), vec3<f32>(0.18, 0.16, 0.12), sun_vis) * (1.0 - hemi);
    let ao = clamp(in.ao, 0.15, 1.0);
    // Shade on the open beach keeps a third of the lit sand's brightness.
    let amb_scale = select(mix(0.48, 0.95, frame.sky_horizon.w), 0.16, frame.flags.z > 0.5);
    color = color + mat.albedo * (beach_fill + ground_bounce) * ao * amb_scale * (1.0 - mat.metallic * 0.65);

    // Crisp specular environment reflection for glossy / wet-rock / metallic surfaces
    let refl = reflect(-v, n);
    let wet_boost = 1.0 + clamp(in.wetness + frame.sun_dir.w * 0.3, 0.0, 1.0) * 0.65
        + beach_film * 1.25;
    let env_spec = evaluate_sky(refl) * f_schlick(ndotv, f0) * (1.0 - mat.roughness) * (1.0 - mat.roughness) * wet_boost;
    color = color + env_spec * ao * select(0.42, 0.12, frame.flags.z > 0.5);

    if (frame.hearth_light.w > 0.0) {
        color += eval_point_light(wp, n, v, mat.albedo, f0, mat.roughness, mat.metallic,
            frame.hearth_light.xyz, vec3<f32>(1.0, 0.37, 0.095) * frame.hearth_light.w * 12.0, 3.20);
    }

    // Interior Dark-Ops point/strip lights (bunker, dark-ops core, SDF cave, underwater tunnel ring)
    let near_bunker = length(wp - vec3<f32>(18.0, 4.0, 26.0)) < 68.0
        || length(wp - vec3<f32>(38.0, 3.5, -14.0)) < 38.0
        || frame.flags.z > 0.5;
    if (near_bunker) {
        color = color + eval_point_light(wp, n, v, mat.albedo, f0, max(mat.roughness, 0.12), mat.metallic,
            vec3<f32>(18.0, 7.2, 26.0), vec3<f32>(0.45, 2.4, 3.2) * 18.0, 42.0);
        color = color + eval_point_light(wp, n, v, mat.albedo, f0, max(mat.roughness, 0.12), mat.metallic,
            vec3<f32>(28.0, 6.0, 6.0), vec3<f32>(3.2, 1.5, 0.35) * 14.0, 34.0);
        color = color + eval_point_light(wp, n, v, mat.albedo, f0, max(mat.roughness, 0.12), mat.metallic,
            vec3<f32>(38.0, 6.0, -14.0), vec3<f32>(3.0, 1.6, 0.4) * 12.0, 28.0);
        color = color + eval_point_light(wp, n, v, mat.albedo, f0, max(mat.roughness, 0.12), mat.metallic,
            vec3<f32>(-28.0, 6.5, 28.0), vec3<f32>(0.5, 2.2, 2.8) * 12.0, 32.0);
    }

    // Periodic bulkhead strip lights along the 360-degree underwater glass tunnel ring
    let radial_r = length(wp.xz);
    if (abs(radial_r - TUNNEL_RING_R) < 28.0 && wp.y < 1.0) {
        let ang = atan2(wp.z, wp.x);
        let step_ang = PI / 12.0; // 24 lights around the ring
        let snapped = round(ang / step_ang) * step_ang;
        let light_pos = vec3<f32>(cos(snapped) * TUNNEL_RING_R, TUNNEL_RING_Y + 3.0, sin(snapped) * TUNNEL_RING_R);
        color = color + eval_point_light(wp, n, v, mat.albedo, f0, max(mat.roughness, 0.12), mat.metallic,
            light_pos, vec3<f32>(0.55, 2.2, 2.9) * 10.5, 28.0);
    }

    // Surf Cove projects caustics through its actual water surface in the
    // shore compositor. The legacy sea plane would light dry sand and leave
    // a hard band at its fixed elevation inside the moving swash.
    if (frame.sky_horizon.w < 0.5 && wp.y < SEA_LEVEL_Y + 0.15) {
        let depth_m = max(SEA_LEVEL_Y - wp.y, 0.0);
        let caust = caustic_pattern(wp.xz, time_s);
        let caust_atten = exp(-depth_m * 0.085) * smoothstep(-0.1, 0.5, n.y);
        let storm_atten = 1.0 - frame.sun_dir.w * 0.65;
        color = color + mat.albedo * vec3<f32>(0.18, 0.88, 0.96) * caust * caust_atten * storm_atten * 0.85;
    }

    // HDR Emissive strips
    color = color + mat.emissive;

    // Distance atmospheric / underwater / interior fog
    let dist = length(frame.camera_pos.xyz - wp);
    if (frame.flags.x > 0.5 && frame.flags.y < 0.5) {
        // Submerged Jerlov 1C turquoise-blue fog
        let fog_f = 1.0 - exp(-dist * 0.018);
        let uw_fog = vec3<f32>(0.02, 0.24, 0.34);
        color = mix(color, uw_fog, clamp(fog_f, 0.0, 0.96));
    } else if (frame.flags.z > 0.5) {
        let fog_f = 1.0 - exp(-dist * 0.012);
        color = mix(color, vec3<f32>(0.025, 0.035, 0.048), clamp(fog_f, 0.0, 0.85));
    } else {
        let storm = frame.sun_dir.w;
        let fog_density = mix(0.00034, 0.0015, storm);
        let fog_f = 1.0 - exp(-dist * fog_density);
        let view_dir = normalize(wp - frame.camera_pos.xyz);
        let sun_scatter = pow(max(dot(view_dir, l), 0.0), 6.0) * 0.22 * (1.0 - storm * 0.8);
        let fog_col = frame.sky_horizon.rgb * 0.84 + frame.sun_color.rgb * sun_scatter;
        color = mix(color, fog_col, clamp(fog_f, 0.0, 0.72));
    }

    return vec4<f32>(agx_tonemap(color), 1.0);
}

@fragment
fn fs_solid(in: SolidVertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    return shade_solid(in, front_facing);
}

@fragment
fn fs_dynamic(in: SolidVertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    return shade_solid(in, front_facing);
}

// ============================================================================
// Pass 3.5: Instanced Wind-Sway & Hero-Parting Grass (adapted from hyper_flora)
// ============================================================================

struct GrassVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) height_t: f32,
    @location(3) blade_id: f32,
};

struct GrassInstIn {
    @location(4) root_scale: vec4<f32>, // xyz = root_pos, w = scale
    @location(5) params: vec4<f32>,     // x = yaw_rad, y = tint_seed, z = slope_x, w = slope_z
};

struct GrassVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) height_t: f32,
    @location(3) tint_seed: f32,
    @location(4) blade_id: f32,
};

// Look-dev: eelgrass ribbons use 0.68 of the shared tuft mesh width. The
// vertex stage pulls each ribbon's two edge vertices toward its centreline;
// the land meadow keeps the mesh untouched.
const EELGRASS_RIBBON_WIDTH: f32 = 0.72;

@vertex
fn vs_grass(v: GrassVertIn, inst: GrassInstIn) -> GrassVertOut {
    let root = inst.root_scale.xyz;
    let scale = inst.root_scale.w;
    let yaw = inst.params.x;
    let signed_tint = inst.params.y;
    // A negative tint_seed is the eelgrass species flag; abs() remains the
    // colour seed for both species so the positive-only land meadow is intact.
    let eelgrass = signed_tint < 0.0;
    let tint_seed = abs(signed_tint);
    let slope = inst.params.zw;

    // Smooth distance fade (95 m -> 125 m) so distant hills stay silky clean
    let dist = distance(frame.camera_pos.xyz, root);
    let fade = 1.0 - smoothstep(95.0, 125.0, dist);

    var out: GrassVertOut;
    if (fade <= 0.002) {
        out.clip_pos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.world_pos = root;
        out.normal = vec3<f32>(0.0, 1.0, 0.0);
        out.height_t = 0.0;
        out.tint_seed = signed_tint;
        out.blade_id = v.blade_id;
        return out;
    }

    let s = sin(yaw);
    let c = cos(yaw);
    let rotor = mat3x3<f32>(
        vec3<f32>(c, 0.0, -s),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(s, 0.0, c),
    );

    // Y x normal is the ribbon width axis; only the non-tip vertices carry an
    // across component, so narrowing affects the blade edges, not its tip.
    var blade_pos = v.pos;
    if (eelgrass) {
        let blade_right = safe_normalize(cross(vec3<f32>(0.0, 1.0, 0.0), v.normal));
        let across = dot(v.pos, blade_right);
        blade_pos = v.pos - blade_right * (across * (1.0 - EELGRASS_RIBBON_WIDTH));
    }

    let height = v.pos.y * scale;
    var p = root + (rotor * blade_pos) * (scale * fade);

    // Terrain slope alignment from hyper_flora.wgsl
    p.y = p.y + dot(slope, p.xz - root.xz) * (1.0 - smoothstep(0.02, 0.39, height));

    let time_s = frame.camera_pos.w;

    if (eelgrass) {
        // Eelgrass rides the same tuft mesh and 32-byte instance, but the
        // land breeze is replaced by one slow shore-parallel surge. Every
        // other tuft reads the same alongshore phase so neighbouring ribbons
        // bow together, and height_t controls how far up the blade the bend
        // reaches. This is a visual current-like sway, not a per-tick flow
        // sample: no plant solver or simulation state is involved.
        let current_dir = vec2<f32>(0.941, 0.338);
        let along = dot(root.xz, current_dir);
        let phase = along * 0.24 - time_s * 0.52;
        let surge = 0.67 + 0.23 * sin(phase) + 0.10 * sin(along * 0.63 - time_s * 0.31 + 1.6);
        let blade_breath = 0.075 * sin(time_s * 0.71 + v.blade_id * 6.2831 + along * 0.41);
        let draw = clamp(surge + blade_breath, 0.12, 0.98);
        let t = clamp(v.height_t, 0.0, 1.0);
        let bow = t * t;
        let bend = bow * height * fade * (0.24 + 0.58 * draw);
        let sag = height * fade * bow * (0.26 * draw + 0.20 * draw * draw);
        let cross_dir = vec2<f32>(-current_dir.y, current_dir.x);
        let offset_xz = current_dir * bend
            + cross_dir * (bow * height * fade * 0.06 * sin(phase * 0.73 + 2.1));
        p.x = p.x + offset_xz.x;
        p.z = p.z + offset_xz.y;
        p.y = p.y - sag;
    } else {
        // Exact hyper_flora.wgsl 2-harmonic wind gust + flutter bend
        let storm = clamp(frame.sun_dir.w, 0.0, 1.0);
        let blade = smoothstep(0.0, 0.20, height);
        let gust = sin(dot(p.xz, vec2<f32>(0.67, -0.29)) + time_s * 1.53);
        let bend = sin(dot(p, vec3<f32>(-1.57, 1.46, 0.44)) + time_s * 2.65 + gust * 0.8);
        let force = mix(vec2<f32>(0.18, -0.075), vec2<f32>(0.52, -0.24), storm * 0.65);
        let amplitude = 0.6 * gust + 0.4 * bend;
        var offset = amplitude * force * (blade * 0.48 + v.height_t * 0.18) * fade;

        // Radial hero / camera grass parting (hyper_flora.wgsl)
        let push = p.xz - frame.hero_pos.xz;
        let distance2 = dot(push, push);
        let passing = (1.0 - smoothstep(0.0, 1.25, distance2))
            * (1.0 - smoothstep(0.45, 1.85, abs(frame.hero_pos.y - root.y)));
        offset = offset + push * passing * blade * 0.88;
        p.y = p.y - min(0.26, max(0.0, height) * 0.43) * passing;

        p = p + vec3<f32>(offset.x, 0.0, offset.y);
    }

    out.clip_pos = frame.view_proj * vec4<f32>(p, 1.0);
    out.world_pos = p;
    out.normal = safe_normalize(rotor * v.normal);
    out.height_t = v.height_t;
    out.tint_seed = signed_tint;
    out.blade_id = v.blade_id;
    return out;
}

@fragment
fn fs_grass(in: GrassVertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let wp = in.world_pos;
    let v = normalize(frame.camera_pos.xyz - wp);
    let l = normalize(frame.sun_dir.xyz);
    let storm = clamp(frame.sun_dir.w, 0.0, 1.0);

    // A negative tint_seed tags eelgrass; abs() keeps the colour seed for both
    // species, so the land meadow path below is unchanged for positive values.
    let eelgrass = in.tint_seed < 0.0;
    let tint_seed = abs(in.tint_seed);
    let h = clamp(in.height_t, 0.0, 1.0);

    // Upward-biased sunlit grass normal (hyper_flora.wgsl style)
    var n = normalize(select(-in.normal, in.normal, front_facing));
    n = normalize(n * 0.36 + vec3<f32>(0.0, 0.92, 0.0));

    // Rich warm/cool meadow color variation from tint_seed + world macro patch
    let meadow_patch = fbm2(wp.xz * 0.055);
    let cool_meadow = vec3<f32>(0.08, 0.31, 0.085);
    let warm_meadow = vec3<f32>(0.24, 0.44, 0.11);
    let sunlit_tip = vec3<f32>(0.42, 0.58, 0.16);
    var albedo = mix(cool_meadow, warm_meadow, clamp(tint_seed * 0.65 + meadow_patch * 0.55, 0.0, 1.0));
    albedo = mix(albedo, sunlit_tip, pow(h, 1.6) * (0.42 + 0.25 * in.blade_id));

    // Root-to-tip ambient occlusion (0.42 -> 1.15)
    var ao = mix(0.42, 1.15, h);

    if (eelgrass) {
        // Look-dev: submerged eelgrass is a deep, muted teal/olive body with
        // only a modest lighter tip, per-blade age, subtle epiphyte stipple
        // and settled silt at the root. Kept dim on purpose so the meadow
        // reads through the water instead of as bright grass laid over it.
        let eel_patch = fbm2(wp.xz * 0.31 + vec2<f32>(4.7, 9.3));
        let eel_teal = vec3<f32>(0.017, 0.062, 0.054);
        let eel_olive = vec3<f32>(0.058, 0.105, 0.036);
        let eel_tip = vec3<f32>(0.150, 0.200, 0.070);
        var eel_albedo = mix(eel_teal, eel_olive, clamp(tint_seed * 0.66 + eel_patch * 0.44, 0.0, 1.0));

        // Age varies per blade so neighbouring ribbons in one tuft do not all
        // turn over together; only the upper blade carries the aged tip.
        let blade_age = fract(tint_seed * 5.37 + in.blade_id * 0.618 + 0.17);
        eel_albedo = mix(eel_albedo, eel_tip, pow(h, 1.65) * (0.24 + 0.26 * blade_age));
        let old_tip = smoothstep(0.55, 0.98, h) * smoothstep(0.60, 0.94, blade_age);
        eel_albedo = mix(eel_albedo, vec3<f32>(0.140, 0.125, 0.060), old_tip * 0.50);

        // Epiphyte flecks: fine world-space stipple, concentrated on older
        // upper-mid blade surface and not on the fresh tip.
        let epi_uv = vec2<f32>(wp.x * 9.0 + tint_seed * 7.3, wp.z * 9.0 + wp.y * 5.7 + in.blade_id * 2.1);
        let epi_field = noise2(epi_uv) * 0.65 + noise2(epi_uv * 2.3 + vec2<f32>(11.0, 3.0)) * 0.35;
        let epiphyte = smoothstep(0.55, 0.79, epi_field)
            * smoothstep(0.28, 0.70, h) * (1.0 - smoothstep(0.82, 1.0, h))
            * (0.35 + 0.65 * blade_age);
        eel_albedo = mix(eel_albedo, vec3<f32>(0.150, 0.150, 0.085), epiphyte * 0.40);

        // Silt settles toward the bed; a world-space patch keeps it uneven.
        let silt_noise = noise2(wp.xz * 6.0 + vec2<f32>(tint_seed * 3.0, 1.7));
        let silt = (1.0 - smoothstep(0.0, 0.34, h)) * (0.32 + 0.36 * silt_noise);
        eel_albedo = mix(eel_albedo, vec3<f32>(0.070, 0.068, 0.045), clamp(silt, 0.0, 0.52));

        // Canopy depth: denser patches are darker/more saturated; clearings
        // catch more light. Derived only from the static world patch field.
        let canopy = smoothstep(0.26, 0.74, fbm2(wp.xz * 0.52 + vec2<f32>(7.1, 2.3)));
        eel_albedo = eel_albedo * mix(0.68, 1.08, canopy);
        eel_albedo = eel_albedo * mix(0.72, 1.0, 0.28 + 0.72 * pow(h, 0.7));

        albedo = eel_albedo;
        ao = mix(0.22, 1.08, smoothstep(0.0, 0.92, h));
    }
    albedo = mix(albedo, albedo * 0.72, storm * 0.35);

    // Directional 3x3 PCF shadow reception
    let ndotl = abs(dot(n, l)) * 0.78 + 0.18;
    var sun_vis = 1.0;
    if (frame.flags.z > 0.5) {
        sun_vis = 0.14;
    } else {
        let shadow_pcf = sample_shadow_pcf(wp, vec3<f32>(0.0, 1.0, 0.0), max(dot(n, l), 0.0));
        sun_vis = mix(shadow_pcf, mix(0.45, 1.0, shadow_pcf), storm * 0.65);
    }

    let water_depth = max(0.0, SEA_LEVEL_Y - wp.y);
    if (eelgrass) {
        // Direct beam extinction through the water column (same coefficient
        // as shade_solid). Eelgrass is always below mean sea level.
        sun_vis = sun_vis * exp(-water_depth * 0.075);
    }

    let sun_warm = frame.sun_color.rgb * vec3<f32>(1.04, 1.00, 0.92);
    let sun_rad = sun_warm * frame.sun_color.w * sun_vis;

    // Backlit sun translucency through thin blades
    let back_sss = pow(max(dot(v, -l), 0.0), 3.0) * (0.48 + 0.28 * in.height_t);
    var trans_tint = vec3<f32>(0.44, 0.72, 0.16);
    if (eelgrass) {
        // Underwater blades pass a cooler, slightly stronger green light and
        // carry more of it toward the thin tip.
        trans_tint = vec3<f32>(0.20, 0.42, 0.27) * (1.0 + 0.30 * h);
    }
    let trans_col = trans_tint * albedo * sun_rad * back_sss;

    // Dewy specular blade glint
    let half_vec = normalize(v + l);
    let spec = pow(max(dot(n, half_vec), 0.0), 28.0) * (0.045 + storm * 0.08) * sun_rad * in.height_t
        * select(1.0, 0.55, eelgrass);

    // Sky-blue hemisphere ambient fill
    let hemi = n.y * 0.5 + 0.5;
    var sky_fill = mix(
        frame.sky_horizon.rgb * vec3<f32>(0.42, 0.52, 0.68),
        frame.sky_zenith.rgb * vec3<f32>(0.68, 0.86, 1.18),
        hemi,
    );
    if (eelgrass) {
        // Cool downwelling light in the shallows, plus a soft canopy-top wrap
        // so blades stay readable where the direct beam is in shadow.
        sky_fill = sky_fill * vec3<f32>(0.46, 0.84, 0.93) * 0.82
            + vec3<f32>(0.003, 0.021, 0.026);
    }
    var color = (albedo * (sun_rad * ndotl * 0.42 + sky_fill * 0.52) + trans_col + spec) * ao;
    if (eelgrass) {
        let canopy_light = frame.sky_zenith.rgb * vec3<f32>(0.12, 0.25, 0.27) * (0.35 + 0.65 * h);
        color = color + albedo * canopy_light * ao;
    }

    // Surf Cove's shore-optics compositor already multiplies every opaque
    // receiver (grass included) by its depth-addressed caustic map as the
    // water pass refracts it. Match shade_solid's legacy gate so caustics have
    // one authority and are not applied twice.
    if (eelgrass && wp.y < SEA_LEVEL_Y && frame.sky_horizon.w < 0.5) {
        let caust = caustic_pattern(wp.xz, frame.camera_pos.w);
        let caust_shadow = sample_shadow_pcf(wp, vec3<f32>(0.0, 1.0, 0.0), max(dot(n, l), 0.0));
        let caust_atten = exp(-water_depth * 0.085) * (1.0 - storm * 0.65);
        color = color + albedo * vec3<f32>(0.18, 0.88, 0.96) * caust * caust_shadow * caust_atten * 0.85;
    }

    // Distance atmospheric fog
    let dist = length(frame.camera_pos.xyz - wp);
    let fog_density = mix(0.00034, 0.0015, storm);
    let fog_f = 1.0 - exp(-dist * fog_density);
    let view_dir = normalize(wp - frame.camera_pos.xyz);
    let sun_scatter = pow(max(dot(view_dir, l), 0.0), 6.0) * 0.22 * (1.0 - storm * 0.8);
    let fog_col = frame.sky_horizon.rgb * 0.84 + frame.sun_color.rgb * sun_scatter;
    color = mix(color, fog_col, clamp(fog_f, 0.0, 0.72));

    return vec4<f32>(agx_tonemap(color), 1.0);
}

// ============================================================================
// Pass 4: Translucent Water, River/Lake, Triple Waterfall, Barrel & Glass Tunnel
// ============================================================================

struct TransVertIn {
    @location(0) pos: vec3<f32>,
    @location(1) kind: u32,
    @location(2) normal: vec3<f32>,
    @location(3) foam: f32,
    @location(4) uv: vec2<f32>,
};

struct TransVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) foam: f32,
    @location(4) @interpolate(flat) kind: u32,
};

@vertex
fn vs_translucent(v: TransVertIn) -> TransVertOut {
    var wp = v.pos;
    var n = safe_normalize(v.normal);
    let t = frame.camera_pos.w;
    let storm = frame.sun_dir.w;

    // Subtle Gerstner swell animation on open ocean (kind == 0)
    if (v.kind == 0u) {
        let amp = mix(0.22, 0.68, storm);
        let w1 = sin(wp.x * 0.055 + wp.z * 0.032 + t * 1.45);
        let w2 = cos(wp.x * 0.028 - wp.z * 0.064 + t * 1.12);
        let radial_d = length(wp.xz);
        // Calm swell right over the harbor / shallow shoreline edge
        let swell_mask = smoothstep(95.0, 185.0, radial_d);
        wp.y = wp.y + (w1 * 0.65 + w2 * 0.35) * amp * swell_mask;
        n = normalize(n + vec3<f32>(-w1 * 0.07 * swell_mask, 0.0, -w2 * 0.07 * swell_mask));
    }

    var out: TransVertOut;
    out.clip_pos = frame.view_proj * vec4<f32>(wp, 1.0);
    out.world_pos = wp;
    out.normal = n;
    out.uv = v.uv;
    out.foam = v.foam;
    out.kind = v.kind;
    return out;
}

// 6-octave multi-directional Gerstner/JONSWAP animated wave normal generator
fn ocean_wave_normal(xz: vec2<f32>, t: f32, storm: f32, base_n: vec3<f32>) -> vec3<f32> {
    let amp_scale = mix(1.0, 1.95, storm);
    var sx = 0.0;
    var sz = 0.0;

    // Octave 1: Macro Pacific swell
    let d1 = vec2<f32>(0.84, 0.54);
    let c1 = cos(dot(xz, d1) * 0.16 + t * 1.45);
    sx = sx + d1.x * c1 * 0.085;
    sz = sz + d1.y * c1 * 0.085;

    // Octave 2: Cross swell
    let d2 = vec2<f32>(-0.46, 0.89);
    let c2 = cos(dot(xz, d2) * 0.29 - t * 1.82);
    sx = sx + d2.x * c2 * 0.072;
    sz = sz + d2.y * c2 * 0.072;

    // Octave 3: Wind chop
    let d3 = vec2<f32>(0.92, -0.39);
    let c3 = cos(dot(xz, d3) * 0.58 + t * 2.55);
    sx = sx + d3.x * c3 * 0.064;
    sz = sz + d3.y * c3 * 0.064;

    // Octave 4: Secondary chop
    let d4 = vec2<f32>(-0.78, -0.62);
    let c4 = cos(dot(xz, d4) * 1.08 - t * 3.15);
    sx = sx + d4.x * c4 * 0.052;
    sz = sz + d4.y * c4 * 0.052;

    // Octave 5: Crisp sun-sparkle ripples
    let d5 = vec2<f32>(0.34, 0.94);
    let c5 = cos(dot(xz, d5) * 2.15 + t * 4.20);
    sx = sx + d5.x * c5 * 0.042;
    sz = sz + d5.y * c5 * 0.042;

    // Octave 6: Fine capillary sparkle
    let d6 = vec2<f32>(-0.95, 0.31);
    let c6 = cos(dot(xz, d6) * 3.85 - t * 5.10);
    sx = sx + d6.x * c6 * 0.032;
    sz = sz + d6.y * c6 * 0.032;

    return normalize(base_n + vec3<f32>(-sx * amp_scale, 0.0, -sz * amp_scale));
}

fn swash_lace(p: vec2<f32>) -> f32 {
    let cell = floor(p);
    let at = fract(p);
    var nearest = 10.0;
    var second = 10.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let off = vec2<f32>(f32(x), f32(y));
            let seed = cell + off;
            let center = off + vec2<f32>(hash21(seed), hash21(seed + vec2<f32>(47.7, 13.2)));
            let delta = center - at;
            let d = dot(delta, delta);
            second = min(second, max(d, nearest));
            nearest = min(nearest, d);
        }
    }
    return sqrt(second) - sqrt(nearest);
}

@fragment
fn fs_translucent(in: TransVertOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    return shade_translucent(in, front_facing);
}

fn shade_translucent(in: TransVertOut, front_facing: bool) -> vec4<f32> {
    let wp = in.world_pos;
    let t = frame.camera_pos.w;
    let storm = frame.sun_dir.w;
    let base_n = normalize(select(-in.normal, in.normal, front_facing));
    let v = normalize(frame.camera_pos.xyz - wp);
    let l = normalize(frame.sun_dir.xyz);
    let dist = length(frame.camera_pos.xyz - wp);

    var hdr = vec3<f32>(0.0);
    var alpha = 0.85;

    if (in.kind == 11u) {
        let u = in.uv.y;
        let surface_uv = vec2f(in.uv.x * 1.53 + wp.z * 0.68, wp.y * 3.4 + wp.z * 1.87);
        let streak = fbm2(surface_uv + vec2f(-t * 0.42, -t * 1.64));
        let holes = noise2(surface_uv * 3.9 + vec2f(t * 0.71, -t * 2.29));
        let feather = smoothstep(0.82, 0.995, u + (holes - 0.5) * 0.16);
        let bubbles = smoothstep(0.32, 0.78, streak + 0.20 * holes) * smoothstep(0.08, 0.68, u);
        let wrap = pow(max(dot(v, -l), 0.0), 2.4);
        let fresnel = 0.022 + 0.50 * pow(1.0 - max(dot(base_n, v), 0.0), 4.0);
        let glass = mix(vec3f(0.02, 0.30, 0.239) * (0.4 + wrap), evaluate_sky(reflect(-v, base_n)), fresnel);
        let white = vec3f(1.35, 1.50, 1.44) * (0.43 + 0.45 * wrap + 0.22 * holes);
        hdr = mix(glass, white, bubbles);
        alpha = smoothstep(0.0, 0.29, u) * (1.0 - feather) * in.foam
              * mix(0.39 + fresnel * 0.31, 0.82, bubbles);
    } else if (in.kind == 6u) {
        let p = in.uv * 2.0 - vec2f(1.0);
        let grain = noise2(p * 3.7 + wp.xz * 0.27 + vec2f(t * 0.23, -t * 0.51));
        let drop = 1.0 - smoothstep(0.11, 1.0, length(p) + (grain - 0.5) * 0.35);
        let backlight = pow(max(dot(-l, v), 0.0), 3.6);
        hdr = vec3f(0.84, 0.98, 0.97) * (0.60 + 1.04 * backlight);
        alpha = drop * in.foam * mix(0.56, 1.0, noise2(p * 17.0 + wp.xz * 17.0));
    } else if (in.kind == 13u) {
        let core = 1.0 - smoothstep(0.08, 0.46, abs(in.uv.x - 0.5));
        let taper = smoothstep(0.0, 0.34, in.uv.y) * (1.0 - smoothstep(0.57, 1.0, in.uv.y));
        hdr = vec3f(1.34, 1.50, 1.66) * (0.69 + 0.43 * pow(max(dot(-l, v), 0.0), 3.0));
        alpha = in.foam * core * taper;
    } else if (in.kind == 14u) {
        let heel = 1.0 - smoothstep(0.72, 1.0, length((in.uv - vec2f(0.49, 0.27)) * vec2f(3.05, 4.68)));
        let toe = 1.0 - smoothstep(0.72, 1.0, length((in.uv - vec2f(0.55, 0.68)) * vec2f(2.40, 3.85)));
        let tread = smoothstep(-0.4, 0.49, sin(in.uv.y * 48.0 + abs(in.uv.x - 0.5) * 6.0));
        hdr = vec3f(0.12, 0.092, 0.060);
        alpha = in.foam * max(heel, toe) * mix(0.22, 0.62, tread);
    } else if (in.kind == 8u || in.kind == 9u || in.kind == 12u) {
        let fx = shore_hearth_sample(in.kind, in.uv, wp, t, in.foam, v, l);
        hdr = fx.rgb;
        alpha = fx.a;
    } else if (in.kind == 0u || in.kind == 4u) {
        // FluidFlux-Grade Ocean / Lagoon (0) & SupraSurfer Curling Barrel Wave (4)
        let n_wave = ocean_wave_normal(wp.xz, t, storm, base_n);
        let micro_a = fbm2(wp.xz * 1.35 + vec2<f32>(t * 0.65, t * 0.40)) - 0.5;
        let micro_b = fbm2(wp.xz * 2.65 - vec2<f32>(t * 0.52, -t * 0.74)) - 0.5;
        let n = normalize(n_wave + vec3<f32>(micro_a * 0.075, 0.0, micro_b * 0.075));

        let ndotv = max(dot(n, v), 0.001);
        let fresnel = 0.02 + 0.98 * pow(1.0 - ndotv, 5.0);

        // True Beer-Lambert depth absorption: crystal-clear turquoise coral shallows -> deep cobalt ocean
        let radial = length(wp.xz);
        let reef_shoal = fbm2(wp.xz * 0.022) * 2.6;
        let raw_depth = max((radial - 102.0) * 0.24 - reef_shoal, 0.45);
        let est_depth = select(raw_depth, 1.35 + (1.0 - clamp(in.uv.y, 0.0, 1.0)) * 2.4, in.kind == 4u);
        let transmittance = exp(-est_depth * vec3<f32>(0.32, 0.10, 0.055));

        let coral_sand_bed = vec3<f32>(0.38, 0.64, 0.54) * (0.65 + 0.35 * max(dot(base_n, l), 0.25));
        let deep_cobalt = mix(vec3<f32>(0.008, 0.068, 0.195), vec3<f32>(0.025, 0.075, 0.11), storm * 0.60);
        let shallow_scatter = vec3<f32>(0.015, 0.46, 0.52) * (1.0 - storm * 0.48);
        var water_body = mix(deep_cobalt, shallow_scatter, transmittance.g * 0.72) + coral_sand_bed * transmittance * 0.58;

        // Sunlit emerald wave-crest subsurface scattering (extra vivid inside the barrel wave!)
        let sss_dir = pow(clamp(dot(v, -l + n * 0.42), 0.0, 1.0), 3.2);
        let sss_crest = pow(1.0 - ndotv, 2.2) * max(dot(n, l) * 0.5 + 0.5, 0.0);
        let crest_boost = select(0.75, 2.15, in.kind == 4u);
        let sss_col = vec3<f32>(0.03, 0.76, 0.58) * frame.sun_color.rgb * (sss_dir * 0.85 + sss_crest * 0.35) * crest_boost * (1.0 - storm * 0.65);

        // Crisp Fresnel sky reflection + dual-lobe GGX sun sparkle
        let refl_dir = reflect(-v, n);
        let sky_refl = evaluate_sky(refl_dir);
        let h = normalize(v + l);
        let ndoth = max(dot(n, h), 0.0);
        let sun_sparkle = pow(ndoth, 580.0) * 16.0 * (1.0 - storm * 0.82) * frame.sun_color.rgb;
        let sun_sheen = pow(ndoth, 68.0) * 1.25 * (1.0 - storm * 0.72) * frame.sun_color.rgb;

        hdr = mix(water_body + sss_col, sky_refl, clamp(fresnel * 0.94, 0.06, 0.95)) + sun_sparkle + sun_sheen;

        // Lacy multi-scale shoreline, reef & barrel-lip foam web
        let foam_a = fbm2(wp.xz * 0.85 + vec2<f32>(t * 0.48, -t * 0.34));
        let foam_b = fbm2(wp.xz * 2.45 - vec2<f32>(t * 0.36, t * 0.54) + vec2<f32>(foam_a * 1.4, -foam_a * 1.1));
        let lace = smoothstep(0.28, 0.72, foam_a * 0.55 + foam_b * 0.62);
        let reef_foam = smoothstep(1.35, 0.45, est_depth) * smoothstep(0.45, 0.82, foam_b) * 0.48;
        let storm_whitecaps = smoothstep(0.72, 0.92, foam_a * 0.6 + foam_b * 0.5) * 0.24 * storm;
        let foam_amt = clamp(in.foam * (0.48 + 0.85 * lace) + reef_foam + storm_whitecaps, 0.0, 1.0);
        let foam_lit = 0.48 + 0.62 * max(dot(n, l), 0.18);
        let foam_col = mix(vec3<f32>(0.94, 0.98, 1.0), vec3<f32>(0.70, 0.76, 0.82), storm * 0.45) * foam_lit;
        hdr = mix(hdr, foam_col, foam_amt);

        // Crystal-clear shallow transparency deepening smoothly with optical thickness
        let depth_alpha = 1.0 - exp(-est_depth * 0.52);
        alpha = clamp(mix(select(0.56 + 0.32 * depth_alpha, 0.80, in.kind == 4u), 0.97, max(fresnel, foam_amt)), 0.52, 0.98);
    } else if (in.kind == 1u) {
        // Alpine Lake & Mountain River
        let flow_uv = in.uv * vec2<f32>(2.4, 3.8) + vec2<f32>(0.0, -t * 1.35);
        let r1 = fbm2(flow_uv) - 0.5;
        let r2 = fbm2(flow_uv * 2.1 + vec2<f32>(3.1, -t * 0.9)) - 0.5;
        let n = normalize(base_n + vec3<f32>(r1 * 0.22, 0.0, r2 * 0.22));
        let ndotv = max(dot(n, v), 0.001);
        let fresnel = 0.03 + 0.97 * pow(1.0 - ndotv, 4.5);

        let lake_col = vec3<f32>(0.03, 0.48, 0.52);
        let sky_refl = evaluate_sky(reflect(-v, n));
        let h = normalize(v + l);
        let glint = pow(max(dot(n, h), 0.0), 220.0) * 6.5 * frame.sun_color.rgb;
        hdr = mix(lake_col, sky_refl, clamp(fresnel, 0.12, 0.88)) + glint;

        let rapids = clamp(in.foam * (0.7 + 0.6 * fbm2(flow_uv * 1.8)), 0.0, 1.0);
        hdr = mix(hdr, vec3<f32>(0.94, 0.98, 1.0), rapids);
        alpha = clamp(mix(0.64, 0.94, max(fresnel, rapids)), 0.54, 0.96);
    } else if (in.kind == 2u) {
        let across = in.uv.x;
        let fall = in.uv.y;
        let phase = wp.x * 0.19;
        let sheets = fbm2(vec2<f32>(across * 7.0 + phase, fall * 9.0 - t * 3.2));
        let fibers = fbm2(vec2<f32>(across * 32.0 - phase, fall * 12.0 - t * 4.6));
        let density = clamp(in.foam, 0.0, 1.0);
        let aeration = smoothstep(0.27, 0.76, sheets * 0.48 + fibers * 0.39 + density * 0.30);
        let edge = min(across, 1.0 - across);
        let feather = smoothstep(0.0, 0.08 + 0.06 * sheets, edge);
        let optical_depth = density * (0.62 + 2.5 * aeration) * feather;

        let sun_lit = 0.64 + 0.42 * max(dot(base_n, l), 0.0);
        let back_glow = pow(max(dot(v, -l), 0.0), 2.5) * 0.38 * aeration;
        let sparkle = pow(fibers, 5.0) * 1.05 * frame.sun_color.rgb * (1.0 - storm * 0.7);
        let water_color = vec3<f32>(0.19, 0.40, 0.47);
        let foam_color = vec3<f32>(0.91, 0.972, 1.0);
        hdr = mix(water_color, foam_color, aeration) * (sun_lit + back_glow) + sparkle;
        alpha = 1.0 - exp(-optical_depth);
    } else if (in.kind == 16u) {
        // Stranded dry-sand foam residue. Dedicated patch mesh projected from
        // the real ShoreFoamField: in.foam = stranded density, in.uv.x = local
        // border feather (1 centre -> 0 rim), in.uv.y = residue age in seconds.
        // Lace is static world-space (stranded foam does not advect) and is
        // never sampled from the coarse water sheet. Zero density cannot draw.
        let density = clamp(in.foam, 0.0, 1.0);
        let edge = clamp(in.uv.x, 0.0, 1.0);
        let age = clamp(in.uv.y / 45.0, 0.0, 1.0); // keep in sync with RESIDUE_AGE_FADE_S
        let border = smoothstep(0.0, 0.62, edge);
        let xz = wp.xz;
        let broad = vec2f(fbm2(xz * 0.66 + vec2f(4.1, 1.7)),
                          fbm2(xz.yx * 0.81 + 19.3)) - 0.5;
        let curl = vec2f(fbm2(xz * 2.1 + broad * 2.2) - 0.5,
                         fbm2(xz.yx * 2.4 + 7.4) - 0.5);
        let drift = xz + broad * 0.85 + curl * (0.35 + 0.35 * density);
        let cell_a = drift * vec2f(2.4, 1.7) + curl * 1.6;
        let cell_b = mat2x2<f32>(0.82, -0.57, 0.57, 0.82) * drift * vec2f(3.4, 2.4)
            + vec2f(curl.y, curl.x) * 1.2 + vec2f(13.7, 5.1);
        let thread = min(swash_lace(cell_a), swash_lace(cell_b));
        let lumps = fbm2(drift * 0.9 + vec2f(2.3, 11.0));
        let fibrils = noise2(drift * 5.3 + curl * 6.8);
        // Widen the threads with pixel footprint so distant lace thins instead
        // of aliasing into white noise.
        let width = clamp(fwidth(thread), 0.012, 0.16);
        let density_gate = smoothstep(0.02, 0.22, density);
        let lace = (1.0 - smoothstep(0.03, 0.10 + width * 0.62 + 0.05 * lumps, thread))
            * density_gate;
        // Froth is the high-density response only: sparse cells stay threads.
        let froth = smoothstep(0.46, 0.74, lumps + 0.05 * fibrils)
            * smoothstep(0.34, 0.80, density);
        let aged = mix(1.0, 0.70, age);
        let lace_alpha = lace * aged * mix(0.34, 0.78, smoothstep(0.06, 0.66, density));
        // A newly stranded cell fades in over ~0.3 s instead of popping as a
        // hard patch; the residue age (seconds) drives the ramp.
        let fresh = smoothstep(0.0, 0.30, in.uv.y);
        let cover = clamp(lace_alpha + froth * 0.58 * aged, 0.0, 0.90) * border * fresh;
        let foam_lit = 0.56 + 0.52 * max(dot(base_n, l), 0.0);
        let tone = mix(vec3<f32>(0.94, 0.98, 1.0), vec3<f32>(0.72, 0.78, 0.84), storm * 0.45);
        hdr = tone * foam_lit * (0.86 + 0.20 * fibrils);
        alpha = cover;
    } else {
        // kind == 3u: Full-Ring Underwater Glass Tunnel & Observation Domes
        let ndotv = max(dot(base_n, v), 0.001);
        let fresnel = 0.04 + 0.96 * pow(1.0 - ndotv, 4.0);
        let h = normalize(v + l);
        let spec_sun = pow(max(dot(base_n, h), 0.0), 140.0) * 3.5 * frame.sun_color.rgb;
        let caust = caustic_pattern(wp.xz + vec2<f32>(wp.y * 0.3, 0.0), t) * 0.42;

        // Subtle curved acrylic tint + cyan Fresnel rim + dancing underwater caustics
        let glass_tint = vec3<f32>(0.10, 0.48, 0.60);
        let rim_glow = vec3<f32>(0.32, 0.82, 0.96) * fresnel * 1.45;
        let caustic_glint = vec3<f32>(0.22, 0.92, 1.0) * caust * (0.35 + 0.65 * fresnel);

        // Subtle structural acrylic panel seams
        let panel_seam = 1.0 - smoothstep(0.015, 0.03, abs(fract(in.uv.x * 2.0) - 0.5));
        hdr = glass_tint * 0.45 + rim_glow + caustic_glint + spec_sun + vec3<f32>(0.22, 0.58, 0.72) * panel_seam * 0.25;
        // Crystal-clear straight-through view so reef/sharks outside shine vividly!
        alpha = clamp(0.11 + fresnel * 0.34 + caust * 0.08 + panel_seam * 0.08, 0.10, 0.52);
    }

    // Distance atmospheric fog on translucent surfaces (skip heavy fog on close glass tunnel)
    if (in.kind != 3u) {
        let fog_density = mix(0.00034, 0.0015, storm);
        let fog_f = 1.0 - exp(-dist * fog_density);
        hdr = mix(hdr, frame.sky_horizon.rgb * 0.86, clamp(fog_f, 0.0, 0.72));
    }

    return vec4<f32>(agx_tonemap(hdr), alpha);
}
