// SPDX-License-Identifier: MPL-2.0
// Athenaion Greek Open World — Analytical World-Space PBR, 2-Cascade CSM Shadows,
// Gerstner Aegean Ocean, Ray-Marched 3D Parallax Interiors, Micro-Relief & Mini-NRC GI.

struct FrameUniforms {
    view_proj: mat4x4f,
    inv_view_proj: mat4x4f,
    light_view_proj_0: mat4x4f,
    light_view_proj_1: mat4x4f,
    camera_pos_time: vec4f,   // xyz = camera eye, w = time_sec
    sun_dir_intensity: vec4f, // xyz = normalized sun dir (toward sun), w = intensity
    fog_params: vec4f,        // x = fog_density, y = sea_level, z = shadow_texel, w = sun_elev
}

struct ObjectUniforms {
    model: mat4x4f,
    tint: vec4f, // rgb = color multiplier, w = unused/alpha
}

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var shadow_tex: texture_depth_2d_array;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;

@group(1) @binding(0) var<uniform> obj: ObjectUniforms;

const MAT_TERRAIN: u32 = 0u;
const MAT_LIMESTONE: u32 = 1u;
const MAT_PLASTER: u32 = 2u;
const MAT_TERRACOTTA: u32 = 3u;
const MAT_COBBLE: u32 = 4u;
const MAT_ASPHALT: u32 = 5u;
const MAT_MARBLE: u32 = 6u;
const MAT_GOLD: u32 = 7u;
const MAT_WOOD: u32 = 8u;
const MAT_FOLIAGE_OLIVE: u32 = 9u;
const MAT_FOLIAGE_CYPRESS: u32 = 10u;
const MAT_WATER_SEA: u32 = 11u;
const MAT_WATER_FOUNTAIN: u32 = 12u;
const MAT_CAR_PAINT: u32 = 13u;
const MAT_CAR_GLASS: u32 = 14u;
const MAT_CAR_METAL: u32 = 15u;
const MAT_CAR_TIRE: u32 = 16u;
const MAT_SKIN_CLOTH: u32 = 17u;
const MAT_WINDOW_INTERIOR: u32 = 18u;

const PI: f32 = 3.14159265359;

struct VertexIn {
    @location(0) pos: vec3f,
    @location(1) ao: f32,
    @location(2) normal: vec3f,
    @location(3) seed: f32,
    @location(4) color_mat: vec4f,
}

struct VertexOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) world_pos: vec3f,
    @location(1) world_normal: vec3f,
    @location(2) color_mat: vec4f,
    @location(3) ao_seed: vec2f,
    @location(4) shadow_pos_0: vec4f,
    @location(5) shadow_pos_1: vec4f,
}

struct SkyOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) ndc: vec2f,
}

// ---------------------------------------------------------------------------
// Fast procedural 2D & 3D noise (zero external textures)
// ---------------------------------------------------------------------------

fn hash21(p: vec2f) -> f32 {
    var p3 = fract(vec3f(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn hash31(p: vec3f) -> f32 {
    var p3 = fract(p * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}

fn vnoise2(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i + vec2f(0.0, 0.0));
    let b = hash21(i + vec2f(1.0, 0.0));
    let c = hash21(i + vec2f(0.0, 1.0));
    let d = hash21(i + vec2f(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn vnoise3(p: vec3f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);

    let n000 = hash31(i + vec3f(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3f(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3f(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3f(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3f(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3f(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3f(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3f(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);

    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

fn fbm2(p_in: vec2f) -> f32 {
    var p = p_in;
    var sum = 0.0;
    var amp = 0.5;
    for (var i: i32 = 0; i < 4; i = i + 1) {
        sum += amp * vnoise2(p);
        p = p * 2.03 + vec2f(17.1, 31.7);
        amp *= 0.5;
    }
    return sum;
}

fn fbm3(p_in: vec3f) -> f32 {
    var p = p_in;
    var sum = 0.0;
    var amp = 0.5;
    for (var i: i32 = 0; i < 3; i = i + 1) {
        sum += amp * vnoise3(p);
        p = p * 2.07 + vec3f(13.7, 29.3, 47.1);
        amp *= 0.5;
    }
    return sum;
}

// ---------------------------------------------------------------------------
// Gerstner Wave Displacement (Aegean Sea)
// ---------------------------------------------------------------------------

struct WaveResult {
    offset: vec3f,
    normal: vec3f,
    crest: f32,
}

fn eval_gerstner_sea(xz: vec2f, t: f32) -> WaveResult {
    // 4 directional Aegean swells
    let dirs = array<vec2f, 4>(
        vec2f(0.86, 0.51),
        vec2f(-0.42, 0.91),
        vec2f(0.95, -0.31),
        vec2f(-0.74, -0.67),
    );
    let freqs = array<f32, 4>(0.055, 0.095, 0.17, 0.31);
    let amps = array<f32, 4>(0.24, 0.14, 0.075, 0.035);
    let speeds = array<f32, 4>(1.35, 1.75, 2.25, 2.95);
    let steep = array<f32, 4>(0.36, 0.30, 0.25, 0.20);

    var off = vec3f(0.0);
    var d_x = 0.0;
    var d_z = 0.0;
    var crest = 0.0;

    for (var i: i32 = 0; i < 4; i = i + 1) {
        let d = dirs[i];
        let k = freqs[i];
        let a = amps[i];
        let phase = dot(d, xz) * k + t * speeds[i];
        let s = sin(phase);
        let c = cos(phase);

        off.x += d.x * (steep[i] * a * c);
        off.z += d.y * (steep[i] * a * c);
        off.y += a * s;

        d_x += d.x * k * a * c;
        d_z += d.y * k * a * c;
        crest += max(s, 0.0) * a;
    }

    let n = normalize(vec3f(-d_x, 1.0, -d_z));
    return WaveResult(off, n, clamp(crest * 2.2, 0.0, 1.0));
}

// ---------------------------------------------------------------------------
// Physical Rayleigh/Mie Mediterranean Sky Dome
// ---------------------------------------------------------------------------

fn eval_sky(dir_in: vec3f, sun_dir: vec3f, include_clouds: bool) -> vec3f {
    let dir = normalize(dir_in);
    let up = max(dir.y, 0.0);
    let sun_dot = max(dot(dir, sun_dir), 0.0);

    // Clear Aegean Rayleigh gradient from horizon to deep cerulean zenith
    let zenith_col = vec3f(0.09, 0.30, 0.76);
    let mid_sky_col = vec3f(0.28, 0.56, 0.92);
    let horizon_col = vec3f(0.76, 0.88, 0.98);
    let golden_haze = vec3f(1.12, 0.88, 0.62);

    let t_zenith = pow(up, 0.52);
    var sky = mix(horizon_col, mid_sky_col, smoothstep(0.0, 0.28, up));
    sky = mix(sky, zenith_col, t_zenith);

    // Warm Mediterranean horizon glow biased toward sun azimuth
    let horizon_band = exp(-abs(dir.y) * 7.5);
    let sun_az_align = pow(max(dot(normalize(vec3f(dir.x, 0.0, dir.z) + vec3f(1e-4)), normalize(vec3f(sun_dir.x, 0.0, sun_dir.z) + vec3f(1e-4))), 0.0), 3.0);
    sky = mix(sky, golden_haze, horizon_band * (0.18 + 0.34 * sun_az_align));

    // Below-horizon bounce (oceanic/terrain reflection for grazing views)
    if (dir.y < 0.0) {
        let lower_col = vec3f(0.18, 0.34, 0.52);
        sky = mix(horizon_col * 0.85, lower_col, clamp(-dir.y * 3.5, 0.0, 1.0));
    }

    // Mie forward scatter halo + crisp solar disk
    let mie_wide = pow(sun_dot, 8.0) * 0.26;
    let mie_tight = pow(sun_dot, 96.0) * 0.85;
    let sun_disk = smoothstep(0.9992, 0.99985, sun_dot) * 8.5;
    sky += vec3f(1.15, 0.96, 0.74) * (mie_wide + mie_tight) + vec3f(1.25, 1.12, 0.92) * sun_disk;

    // Soft procedural volumetric Mediterranean cumulus + storm-cloud scattering
    let storm_factor = clamp((frame.fog_params.x - 0.00014) * 900.0, 0.0, 1.0);
    let sunset_t = 1.0 - smoothstep(0.06, 0.34, max(sun_dir.y, 0.0));
    if (include_clouds && dir.y > 0.02) {
        let t_time = frame.camera_pos_time.w;
        let cloud_uv = dir.xz / (dir.y + 0.14) * 1.15 + vec2f(t_time * 0.0045, t_time * 0.0022);
        let n1 = fbm2(cloud_uv * 1.35);
        let n2 = fbm2(cloud_uv * 2.9 - vec2f(t_time * 0.003, 0.0));
        let anvil = fbm2(cloud_uv * 0.55 + vec2f(4.2, -t_time * 0.0015));
        let cov_thresh = mix(0.50, 0.34, storm_factor);
        let density = smoothstep(cov_thresh, 0.82, n1 * 0.68 + n2 * 0.32 + anvil * 0.16 * storm_factor);
        let horizon_fade = smoothstep(0.02, 0.22, dir.y) * (1.0 - smoothstep(0.78, 0.98, dir.y) * 0.30);
        let cloud_mask = density * horizon_fade * mix(0.68, 0.92, storm_factor);

        // Sunlit cream/amber tops vs cool cerulean/slate storm cloud undersides
        let lit = clamp(0.45 + 0.55 * n2 + 0.38 * pow(sun_dot, 4.0) - 0.25 * storm_factor, 0.0, 1.35);
        let cloud_shadow = mix(vec3f(0.56, 0.68, 0.84), vec3f(0.24, 0.29, 0.38), storm_factor);
        let cloud_lit = mix(vec3f(1.14, 1.08, 0.98), vec3f(1.22, 0.84, 0.58), sunset_t * 0.65);
        let silver_lining = vec3f(0.48, 0.38, 0.24) * pow(sun_dot, 8.0) * (1.0 - density * 0.45);
        let cloud_col = mix(cloud_shadow, cloud_lit, clamp(lit, 0.0, 1.0)) + silver_lining;
        sky = mix(sky, cloud_col, cloud_mask);
    }

    return sky;
}

// ---------------------------------------------------------------------------
// Vertex Entrypoints: Shadow, Sky, Main
// ---------------------------------------------------------------------------

fn apply_vertex_animation(world_pos: vec3f, world_normal: vec3f, mat_id: u32, seed: f32) -> array<vec3f, 2> {
    var p = world_pos;
    var n = world_normal;
    let t = frame.camera_pos_time.w;

    if (mat_id == MAT_FOLIAGE_OLIVE || mat_id == MAT_FOLIAGE_CYPRESS) {
        let sway_amp = select(0.11, 0.16, mat_id == MAT_FOLIAGE_CYPRESS);
        let phase = t * 1.65 + p.x * 0.28 + p.z * 0.23 + seed * 6.2831;
        let gust = sin(t * 0.55 + p.x * 0.04) * 0.5 + 0.5;
        let dx = sin(phase) * sway_amp * (0.55 + 0.45 * gust);
        let dz = cos(phase * 0.83 + 1.1) * sway_amp * 0.75;
        p.x += dx;
        p.z += dz;
    } else if (mat_id == MAT_WATER_SEA) {
        let w = eval_gerstner_sea(p.xz, t);
        p += w.offset;
        n = w.normal;
    } else if (mat_id == MAT_WATER_FOUNTAIN) {
        let pulse = sin(t * 7.5 + p.y * 5.2 + seed * 9.0);
        let ripple = cos(t * 5.8 + (p.x + p.z) * 4.5);
        p.y += pulse * 0.045;
        p.x += ripple * 0.02;
        p.z += sin(t * 6.2 + p.x * 4.1) * 0.02;
    }

    return array<vec3f, 2>(p, n);
}

@vertex
fn vs_shadow(in: VertexIn) -> @builtin(position) vec4f {
    let mat_id = u32(round(in.color_mat.w));
    let world4 = obj.model * vec4f(in.pos, 1.0);
    var wp = world4.xyz;
    if (mat_id == MAT_FOLIAGE_OLIVE || mat_id == MAT_FOLIAGE_CYPRESS) {
        let anim = apply_vertex_animation(wp, in.normal, mat_id, in.seed);
        wp = anim[0];
    }
    return frame.light_view_proj_0 * vec4f(wp, 1.0);
}

@vertex
fn vs_sky(@builtin(vertex_index) idx: u32) -> SkyOut {
    let uv = vec2f(f32((idx << 1u) & 2u), f32(idx & 2u));
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return SkyOut(vec4f(ndc, 0.99999, 1.0), ndc);
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4f {
    let far_clip = frame.inv_view_proj * vec4f(in.ndc, 1.0, 1.0);
    let far_world = far_clip.xyz / max(abs(far_clip.w), 1e-5) * sign(far_clip.w);
    let ray_dir = normalize(far_world - frame.camera_pos_time.xyz);
    let sun_dir = normalize(frame.sun_dir_intensity.xyz);
    let col = eval_sky(ray_dir, sun_dir, true);
    return vec4f(col, 1.0);
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    let mat_id = u32(round(in.color_mat.w));
    let world4 = obj.model * vec4f(in.pos, 1.0);
    let n_mat = mat3x3f(obj.model[0].xyz, obj.model[1].xyz, obj.model[2].xyz);
    let wn_raw = normalize(n_mat * in.normal);

    let anim = apply_vertex_animation(world4.xyz, wn_raw, mat_id, in.seed);
    let wp = anim[0];
    let wn = anim[1];

    var out: VertexOut;
    out.clip_pos = frame.view_proj * vec4f(wp, 1.0);
    out.world_pos = wp;
    out.world_normal = wn;
    out.color_mat = vec4f(in.color_mat.rgb * obj.tint.rgb, in.color_mat.w);
    out.ao_seed = vec2f(in.ao, in.seed);
    out.shadow_pos_0 = frame.light_view_proj_0 * vec4f(wp, 1.0);
    out.shadow_pos_1 = frame.light_view_proj_1 * vec4f(wp, 1.0);
    return out;
}

// ---------------------------------------------------------------------------
// 2-Cascade CSM 3x3 PCF Directional Shadow Lookup
// ---------------------------------------------------------------------------

fn sample_shadow_layer(shadow_pos: vec4f, layer: i32, bias: f32) -> f32 {
    let proj = shadow_pos.xyz / max(shadow_pos.w, 1e-5);
    let uv = vec2f(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    let depth = proj.z;

    let edge = max(abs(proj.x), abs(proj.y));
    let frustum_fade = 1.0 - smoothstep(0.86, 0.99, edge);
    if (edge > 1.0 || depth <= 0.0 || depth >= 1.0) {
        return 1.0;
    }

    let texel = frame.fog_params.z;
    let cmp_depth = depth - bias;

    var sum = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let offset = vec2f(f32(dx), f32(dy)) * texel;
            sum += textureSampleCompareLevel(shadow_tex, shadow_sampler, uv + offset, layer, cmp_depth);
        }
    }
    let lit = sum / 9.0;
    return mix(1.0, lit, frustum_fade);
}

fn sample_shadow_csm(shadow_pos_0: vec4f, shadow_pos_1: vec4f, n_dot_l: f32) -> f32 {
    let proj0 = shadow_pos_0.xyz / max(shadow_pos_0.w, 1e-5);
    let edge0 = max(abs(proj0.x), abs(proj0.y));
    let in_c0 = select(0.0, 1.0, proj0.z > 0.0 && proj0.z < 1.0 && edge0 < 1.0);
    let c0_weight = (1.0 - smoothstep(0.75, 0.98, edge0)) * in_c0;

    let bias0 = max(0.00028 * (1.0 - n_dot_l), 0.00010);
    let bias1 = max(0.00068 * (1.0 - n_dot_l), 0.00026);

    if (c0_weight >= 0.999) {
        return sample_shadow_layer(shadow_pos_0, 0, bias0);
    }
    if (c0_weight <= 0.001) {
        return sample_shadow_layer(shadow_pos_1, 1, bias1);
    }
    let lit0 = sample_shadow_layer(shadow_pos_0, 0, bias0);
    let lit1 = sample_shadow_layer(shadow_pos_1, 1, bias1);
    return mix(lit1, lit0, c0_weight);
}

// ---------------------------------------------------------------------------
// GGX Microfacet BRDF
// ---------------------------------------------------------------------------

fn d_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-5);
}

fn g_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-5);
}

fn g_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return g_schlick_ggx(n_dot_v, roughness) * g_schlick_ggx(n_dot_l, roughness);
}

fn f_schlick(cos_theta: f32, f0: vec3f) -> vec3f {
    let x = clamp(1.0 - cos_theta, 0.0, 1.0);
    let x2 = x * x;
    return f0 + (vec3f(1.0) - f0) * (x2 * x2 * x);
}

// ---------------------------------------------------------------------------
// Micro-Relief Normal Perturbation & 3D Parallax Window Interiors
// ---------------------------------------------------------------------------

fn perturb_normal(
    wn: vec3f,
    h0: f32,
    hx: f32,
    hy: f32,
    hz: f32,
    eps: f32,
    strength: f32,
) -> vec3f {
    let grad = vec3f(hx - h0, hy - h0, hz - h0) / max(eps, 1e-4);
    let tang_grad = grad - wn * dot(grad, wn);
    return normalize(wn - tang_grad * strength);
}

fn eval_window_interior(
    wp: vec3f,
    wn: vec3f,
    view_dir: vec3f,
    sun_dir: vec3f,
    seed: f32,
) -> vec3f {
    let up_ref = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(wn.y) > 0.9);
    let T = normalize(cross(up_ref, wn));
    let B = normalize(cross(wn, T));

    let room_w = 2.4;
    let room_h = 2.8;
    let local_u = dot(wp, T) / room_w;
    let local_v = wp.y / room_h;
    let cell_id = vec2f(floor(local_u), floor(local_v));
    let uv = fract(vec2f(local_u, local_v)) * 2.0 - 1.0;
    let room_seed = hash21(cell_id + vec2f(seed * 13.7, seed * 7.3));

    // Ray into the room in tangent/normal frame (rd.z > 0 points inward)
    let ray_dir = -view_dir;
    let rd = vec3f(dot(ray_dir, T), dot(ray_dir, B), max(dot(ray_dir, -wn), 0.05));
    let room_depth = 1.35;

    let tx = select(
        1e5,
        ((select(-1.0, 1.0, rd.x > 0.0)) - uv.x) / rd.x,
        abs(rd.x) > 1e-4,
    );
    let ty = select(
        1e5,
        ((select(-1.0, 1.0, rd.y > 0.0)) - uv.y) / rd.y,
        abs(rd.y) > 1e-4,
    );
    let tz = room_depth / rd.z;
    let t_hit = min(min(tx, ty), tz);
    let hit = vec3f(uv, 0.0) + rd * t_hit;

    // Room lighting palette: warm tungsten vs cool Mediterranean shaded daylight
    let is_warm = step(0.42, room_seed);
    let light_col = mix(vec3f(0.55, 0.72, 0.94), vec3f(1.38, 0.88, 0.44), is_warm);
    let wall_tint = mix(vec3f(0.76, 0.72, 0.64), vec3f(0.84, 0.74, 0.58), fract(room_seed * 5.3));

    var interior = vec3f(0.18, 0.16, 0.14) * wall_tint;
    if (hit.z >= room_depth - 0.03) {
        // Back wall with subtle bookshelf / framed art horizontal bands
        let shelf = smoothstep(0.72, 0.92, sin(hit.y * 14.0 + room_seed * 6.0));
        let art_frame = step(abs(hit.x), 0.42) * step(abs(hit.y - 0.1), 0.34);
        let back_col = mix(wall_tint, vec3f(0.32, 0.22, 0.15), shelf * 0.45);
        interior = mix(back_col, vec3f(0.52, 0.42, 0.32), art_frame * 0.55) * light_col * 0.48;
    } else if (hit.y >= 0.97) {
        // Ceiling with warm central ceiling lamp
        let lamp_dist = length(hit.xz - vec2f(0.0, 0.65));
        let lamp = exp(-lamp_dist * 3.4) * (0.4 + 1.3 * is_warm);
        interior = wall_tint * light_col * 0.52 + light_col * lamp;
    } else if (hit.y <= -0.97) {
        // Terracotta / hardwood floor
        let plank = 0.85 + 0.15 * sin(hit.x * 16.0);
        interior = vec3f(0.42, 0.26, 0.16) * plank * light_col * 0.36;
    } else {
        // Side walls
        interior = wall_tint * light_col * (0.34 - 0.08 * hit.z);
    }

    // Subtle draped curtains at window edges + dark wooden/iron mullion frame
    let curtain = smoothstep(0.66, 0.95, abs(uv.x)) * (0.75 + 0.25 * sin(uv.x * 28.0));
    let curtain_col = mix(vec3f(0.82, 0.78, 0.70), vec3f(0.36, 0.46, 0.58), fract(room_seed * 9.1));
    interior = mix(interior, curtain_col * light_col * 0.45, curtain * 0.72);

    let frame_mask = smoothstep(0.91, 0.98, max(abs(uv.x), abs(uv.y)));
    let mullion_v = 1.0 - smoothstep(0.025, 0.055, abs(uv.x));
    let glass_frame = clamp(frame_mask + mullion_v * 0.75, 0.0, 1.0);
    interior = mix(interior, vec3f(0.08, 0.07, 0.06), glass_frame);

    // Schlick Fresnel sky reflection on exterior glass pane
    let ndv = max(dot(wn, view_dir), 0.001);
    let fresnel = 0.04 + 0.96 * pow(1.0 - ndv, 5.0);
    let refl = eval_sky(reflect(-view_dir, wn), sun_dir, false);
    return mix(interior, refl, fresnel * (1.0 - glass_frame * 0.75));
}

// ---------------------------------------------------------------------------
// Analytical World-Space Material Evaluation
// ---------------------------------------------------------------------------

struct Surface {
    albedo: vec3f,
    normal: vec3f,
    roughness: f32,
    metallic: f32,
    clearcoat: f32,
    translucency: f32,
    emissive: vec3f,
}

// Analytical puddle & surface-wetness mask for asphalt, cobble, and marble
fn eval_wet_puddle(wp: vec3f, wn: vec3f, storm_factor: f32) -> vec2f {
    let flat_up = smoothstep(0.76, 0.96, wn.y);
    let sea_level = frame.fog_params.y;
    let coastal_damp = (1.0 - smoothstep(sea_level + 0.4, sea_level + 3.2, wp.y)) * flat_up;
    let basin = fbm2(wp.xz * 0.14);
    let micro_puddle = fbm2(wp.xz * 0.62);
    let puddle_thresh = mix(0.68, 0.34, storm_factor);
    let puddle = smoothstep(puddle_thresh, puddle_thresh + 0.12, basin * 0.72 + micro_puddle * 0.28) * flat_up;
    let wetness = clamp(max(puddle, coastal_damp * 0.75) + storm_factor * 0.32 * flat_up, 0.0, 1.0);
    return vec2f(wetness, puddle);
}

// Analytical planar/screen-space sky + sun + warm Aegean building reflection
fn eval_wet_reflection(
    wp: vec3f,
    N: vec3f,
    view_dir: vec3f,
    sun_dir: vec3f,
    roughness: f32,
) -> vec3f {
    let refl_dir = reflect(-view_dir, N);
    let sky_r = eval_sky(vec3f(refl_dir.x, max(refl_dir.y, 0.01), refl_dir.z), sun_dir, false);
    // Analytical warm limestone/terracotta building & cypress silhouette reflection near horizon
    let bldg_band = exp(-abs(refl_dir.y) * 9.5);
    let bldg_var = vnoise2(wp.xz * 0.22 + refl_dir.xz * 4.0);
    let bldg_col = mix(vec3f(0.42, 0.36, 0.28), vec3f(0.78, 0.64, 0.46), bldg_var);
    let env = mix(sky_r, bldg_col, bldg_band * 0.38);
    let H = normalize(sun_dir + view_dir);
    let spec_pow = mix(280.0, 24.0, clamp(roughness, 0.0, 1.0));
    let sun_glint = pow(max(dot(N, H), 0.0), spec_pow) * (1.2 - roughness) * 2.2;
    return env + vec3f(1.18, 1.02, 0.80) * sun_glint;
}

fn eval_surface(
    wp: vec3f,
    wn: vec3f,
    base_rgb: vec3f,
    mat_id: u32,
    ao: f32,
    seed: f32,
    view_dir: vec3f,
    sun_dir: vec3f,
    dist: f32,
) -> Surface {
    var s = Surface(base_rgb, wn, 0.75, 0.0, 0.0, 0.0, vec3f(0.0));
    let t = frame.camera_pos_time.w;
    let micro_fade = smoothstep(220.0, 22.0, dist);

    if (mat_id == MAT_TERRAIN) {
        let n_macro = fbm2(wp.xz * 0.012);
        let n_med = fbm2(wp.xz * 0.085);
        let n_micro = vnoise2(wp.xz * 0.65);

        let soil = vec3f(0.46, 0.37, 0.26) * (0.85 + 0.3 * n_micro);
        let olive_grass = vec3f(0.24, 0.32, 0.16) * (0.82 + 0.36 * n_med);
        let limestone_rock = vec3f(0.56, 0.52, 0.45) * (0.78 + 0.40 * vnoise3(wp * vec3f(0.18, 0.55, 0.18)));
        let beach_sand = vec3f(0.76, 0.68, 0.52) * (0.9 + 0.2 * n_micro);
        let alpine_snow = vec3f(0.92, 0.94, 0.98);

        // Blend soil + olive grass patches
        var col = mix(soil, olive_grass, smoothstep(0.36, 0.68, n_macro));
        col = mix(col, base_rgb * (0.85 + 0.3 * n_med), 0.38);

        // Coastal sand near sea level
        let sand_mask = (1.0 - smoothstep(0.8, 4.2, wp.y)) * smoothstep(0.72, 0.92, wn.y);
        col = mix(col, beach_sand, sand_mask);

        // Rocky limestone strata on steep slopes
        let rock_mask = 1.0 - smoothstep(0.56, 0.84, wn.y);
        col = mix(col, limestone_rock, rock_mask);

        // Distant Mount Parnassus snow above y > 240 m
        let snow_line = 240.0 + (n_macro - 0.5) * 28.0;
        let snow_mask = smoothstep(snow_line - 12.0, snow_line + 24.0, wp.y) * smoothstep(0.38, 0.68, wn.y);
        col = mix(col, alpine_snow, snow_mask);

        // Wet shoreline & wave-wash zone (y = 0.0..1.4 m)
        let wash = sin(t * 1.4 + wp.x * 0.12 + wp.z * 0.09) * 0.16;
        let wet_mask = (1.0 - smoothstep(0.15, 1.40 + wash, wp.y)) * smoothstep(-0.35, 0.05, wp.y);
        col *= mix(1.0, 0.52, wet_mask);

        // Multi-octave terrain micro-relief normal perturbation
        let eps = 0.09;
        let h0 = vnoise2(wp.xz * 1.7) + 0.45 * vnoise2(wp.xz * 6.2);
        let hx = vnoise2((wp.xz + vec2f(eps, 0.0)) * 1.7) + 0.45 * vnoise2((wp.xz + vec2f(eps, 0.0)) * 6.2);
        let hz = vnoise2((wp.xz + vec2f(0.0, eps)) * 1.7) + 0.45 * vnoise2((wp.xz + vec2f(0.0, eps)) * 6.2);
        let relief_strength = mix(0.28, 0.08, wet_mask) * micro_fade;
        s.normal = perturb_normal(wn, h0, hx, h0, hz, eps, relief_strength);

        s.albedo = col;
        s.roughness = mix(mix(0.88, 0.42, snow_mask), 0.12, wet_mask);
    } else if (mat_id == MAT_LIMESTONE || mat_id == MAT_MARBLE) {
        // Ashlar masonry courses + subtle mortar joints
        let row = floor(wp.y * 2.1);
        let stagger = (row % 2.0) * 0.5;
        let u_coord = (wp.x + wp.z) * 0.85 + stagger;
        let fy = fract(wp.y * 2.1);
        let fx = fract(u_coord);
        let mortar = (1.0 - smoothstep(0.03, 0.065, fy)) + (1.0 - smoothstep(0.025, 0.055, fx));
        let mortar_mask = clamp(mortar, 0.0, 1.0);
        let block_var = hash21(vec2f(floor(u_coord), row)) * 0.12 - 0.06;

        let eps = 0.035;
        let h0 = fbm3(wp * 3.2) - mortar_mask * 0.45;
        let hx = fbm3((wp + vec3f(eps, 0.0, 0.0)) * 3.2) - mortar_mask * 0.45;
        let hy = fbm3((wp + vec3f(0.0, eps, 0.0)) * 3.2) - mortar_mask * 0.45;
        let hz = fbm3((wp + vec3f(0.0, 0.0, eps)) * 3.2) - mortar_mask * 0.45;

        if (mat_id == MAT_MARBLE) {
            // Dual-frequency domain-warped Pentelic marble veining
            let warp = fbm3(wp * 0.65) * 5.2 + vnoise3(wp * 2.1) * 1.4;
            let primary_vein = pow(1.0 - abs(sin((wp.x * 1.4 + wp.y * 0.9 + wp.z * 1.1) * 1.6 + warp)), 6.0);
            let hairline_vein = pow(1.0 - abs(sin((wp.x * 2.8 - wp.y * 1.7 + wp.z * 2.2) * 2.4 + warp * 1.6)), 10.0);
            let marble_base = base_rgb * (0.94 + block_var * 0.5);
            let vein_col = marble_base * vec3f(0.72, 0.69, 0.65);
            let gold_vein = marble_base * vec3f(0.88, 0.78, 0.62);
            var col = mix(marble_base, vein_col, primary_vein * 0.44);
            col = mix(col, gold_vein, hairline_vein * 0.24);
            col = mix(col, col * 0.72, mortar_mask * 0.45);

            let storm_factor = clamp((frame.fog_params.x - 0.00014) * 900.0, 0.0, 1.0);
            let wet = eval_wet_puddle(wp, wn, storm_factor);
            col *= mix(1.0, 0.56, wet.x * 0.8);
            s.albedo = col;
            let base_rough = mix(0.22, 0.75, mortar_mask);
            s.roughness = mix(base_rough, 0.045, wet.y);
            let rel_n = perturb_normal(wn, h0, hx, hy, hz, eps, 0.16 * micro_fade);
            s.normal = normalize(mix(rel_n, wn, wet.y * 0.8));
            if (wet.x > 0.05) {
                let ndv = max(dot(s.normal, view_dir), 0.001);
                let fres = 0.03 + 0.97 * pow(1.0 - ndv, 5.0);
                s.emissive += eval_wet_reflection(wp, s.normal, view_dir, sun_dir, s.roughness) * fres * wet.x * 0.45;
            }
        } else {
            let grain = fbm3(wp * 2.4);
            var col = base_rgb * (0.90 + 0.18 * grain + block_var);
            col = mix(col, col * 0.58, mortar_mask * 0.75);
            s.albedo = col;
            s.roughness = mix(0.74, 0.94, mortar_mask);
            s.normal = perturb_normal(wn, h0, hx, hy, hz, eps, 0.24 * micro_fade);
        }
    } else if (mat_id == MAT_PLASTER) {
        let trowel = fbm3(wp * 2.6);
        let macro_var = vnoise3(wp * 0.22);
        // Warm sunlit Cycladic cream, ivory, and warm terracotta-ochre palette
        let cream = vec3f(0.95, 0.91, 0.83);
        let ivory = vec3f(0.97, 0.94, 0.87);
        let ochre = vec3f(0.86, 0.62, 0.44);
        let ochre_mix = smoothstep(0.70, 0.96, fract(seed * 1.37 + macro_var * 0.12)) * 0.55;
        let warm_tint = mix(mix(cream, ivory, smoothstep(0.25, 0.75, macro_var)), ochre, ochre_mix);
        // Weathered 1950s Greek stucco patina: chipped under-stone patches + base dampness
        let chip_noise = fbm3(wp * 1.4 + vec3f(seed * 3.1));
        let chip_mask = smoothstep(0.68, 0.78, chip_noise) * (1.0 - smoothstep(0.45, 0.88, ao));
        let under_brick = vec3f(0.64, 0.46, 0.34) * (0.85 + 0.3 * trowel);
        let grime = (1.0 - smoothstep(0.32, 0.82, ao)) * 0.22;
        var col = mix(base_rgb, base_rgb * warm_tint, 0.65) * (0.94 + 0.06 * trowel + 0.04 * macro_var);
        col = mix(col, under_brick, chip_mask * 0.65);
        col = mix(col, vec3f(0.38, 0.33, 0.26), grime);
        s.albedo = col;
        s.roughness = mix(0.78 + 0.08 * trowel, 0.62, max(grime, chip_mask * 0.5));

        let eps = 0.04;
        let h0 = vnoise3(wp * 3.2) * 0.65 + vnoise3(wp * 9.0) * 0.35 - chip_mask * 0.35;
        let hx = vnoise3((wp + vec3f(eps, 0.0, 0.0)) * 3.2) * 0.65 + vnoise3((wp + vec3f(eps, 0.0, 0.0)) * 9.0) * 0.35 - chip_mask * 0.35;
        let hy = vnoise3((wp + vec3f(0.0, eps, 0.0)) * 3.2) * 0.65 + vnoise3((wp + vec3f(0.0, eps, 0.0)) * 9.0) * 0.35 - chip_mask * 0.35;
        let hz = vnoise3((wp + vec3f(0.0, 0.0, eps)) * 3.2) * 0.65 + vnoise3((wp + vec3f(0.0, 0.0, eps)) * 9.0) * 0.35 - chip_mask * 0.35;
        s.normal = perturb_normal(wn, h0, hx, hy, hz, eps, 0.055 * micro_fade);
    } else if (mat_id == MAT_TERRACOTTA) {
        // Procedural Mediterranean barrel-tile ribs + sun-baked ochre/sienna/lichen variation
        let tile_u = (wp.x * 0.7 + wp.z * 0.7) * 3.6;
        let tile_v = (wp.z * 0.7 - wp.x * 0.7) * 2.1;
        let rib = sin(tile_u * 2.0 * PI) * 0.5 + 0.5;
        let row_step = fract(tile_v);
        let tile_id = vec2f(floor(tile_u), floor(tile_v));
        let tile_rnd = hash21(tile_id);
        let sienna = vec3f(0.80, 0.38, 0.22);
        let sun_ochre = vec3f(1.08, 0.64, 0.38);
        let weathered = vec3f(0.58, 0.44, 0.30);
        var warm_var = mix(sienna, sun_ochre, tile_rnd);
        warm_var = mix(warm_var, weathered, smoothstep(0.76, 0.96, hash21(tile_id + vec2f(19.0, 7.0))) * 0.55);
        let groove = smoothstep(0.0, 0.18, rib) * smoothstep(0.0, 0.12, row_step);
        s.albedo = base_rgb * warm_var * (0.72 + 0.34 * groove);
        s.roughness = 0.66 - 0.12 * rib;

        let eps = 0.025;
        let u_dx = ((wp.x + eps) * 0.7 + wp.z * 0.7) * 3.6;
        let u_dz = (wp.x * 0.7 + (wp.z + eps) * 0.7) * 3.6;
        let h0 = sin(tile_u * 2.0 * PI);
        let hx = sin(u_dx * 2.0 * PI);
        let hz = sin(u_dz * 2.0 * PI);
        s.normal = perturb_normal(wn, h0, hx, h0, hz, eps, 0.045 * micro_fade);
    } else if (mat_id == MAT_COBBLE) {
        let cell_uv = wp.xz * 2.4;
        let row = floor(cell_uv.y);
        let p = vec2f(cell_uv.x + (row % 2.0) * 0.5, cell_uv.y);
        let id = floor(p);
        let f = fract(p);
        let edge = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
        let stone_mask = smoothstep(0.05, 0.16, edge);
        let stone_rnd = hash21(id);
        let stone_col = base_rgb * (0.78 + 0.38 * stone_rnd);
        let mortar_col = vec3f(0.24, 0.22, 0.19);
        var col = mix(mortar_col, stone_col, stone_mask);
        let storm_factor = clamp((frame.fog_params.x - 0.00014) * 900.0, 0.0, 1.0);
        let wet = eval_wet_puddle(wp, wn, storm_factor);
        col *= mix(1.0, 0.46, wet.x);
        s.albedo = col;
        let base_rough = mix(0.92, 0.52 + 0.22 * stone_rnd, stone_mask);
        s.roughness = mix(base_rough, 0.04, wet.y);

        // Rounded cobble domes + deep mortar normal perturbation (flattened in puddles)
        let eps = 0.025;
        let df = f * 2.0 - 1.0;
        let h0 = sqrt(max(0.0, 1.0 - dot(df, df) * 0.65)) * stone_mask;
        let fx_p = fract(vec2f((wp.x + eps) * 2.4 + (row % 2.0) * 0.5, wp.z * 2.4)) * 2.0 - 1.0;
        let fz_p = fract(vec2f(wp.x * 2.4 + (floor((wp.z + eps) * 2.4) % 2.0) * 0.5, (wp.z + eps) * 2.4)) * 2.0 - 1.0;
        let hx = sqrt(max(0.0, 1.0 - dot(fx_p, fx_p) * 0.65)) * stone_mask;
        let hz = sqrt(max(0.0, 1.0 - dot(fz_p, fz_p) * 0.65)) * stone_mask;
        let cobble_n = perturb_normal(wn, h0, hx, h0, hz, eps, 0.14 * micro_fade);
        s.normal = normalize(mix(cobble_n, wn, wet.y * 0.88));
        if (wet.x > 0.05) {
            let ndv = max(dot(s.normal, view_dir), 0.001);
            let fres = 0.025 + 0.975 * pow(1.0 - ndv, 5.0);
            s.emissive += eval_wet_reflection(wp, s.normal, view_dir, sun_dir, s.roughness) * fres * wet.x * 0.62;
        }
    } else if (mat_id == MAT_WINDOW_INTERIOR) {
        s.albedo = vec3f(0.04, 0.05, 0.06);
        s.roughness = 0.06;
        s.emissive = eval_window_interior(wp, wn, view_dir, sun_dir, seed);
    } else if (mat_id == MAT_ASPHALT) {
        let agg = vnoise2(wp.xz * 28.0) * 0.6 + vnoise2(wp.xz * 64.0) * 0.4;
        let wear = fbm2(wp.xz * 0.18);
        let sheen = smoothstep(0.35, 0.75, wear);
        let base_asphalt = vec3f(0.075, 0.080, 0.088);
        var col = base_asphalt * (0.86 + 0.22 * agg + 0.08 * wear);
        let storm_factor = clamp((frame.fog_params.x - 0.00014) * 900.0, 0.0, 1.0);
        let wet = eval_wet_puddle(wp, wn, storm_factor);
        col *= mix(1.0, 0.42, wet.x);
        s.albedo = col;
        s.roughness = mix(mix(0.76, 0.62, sheen), 0.035, wet.y);
        s.normal = normalize(mix(wn, vec3f(0.0, 1.0, 0.0), wet.y * 0.75));
        if (wet.x > 0.05) {
            let ndv = max(dot(s.normal, view_dir), 0.001);
            let fres = 0.025 + 0.975 * pow(1.0 - ndv, 5.0);
            s.emissive += eval_wet_reflection(wp, s.normal, view_dir, sun_dir, s.roughness) * fres * wet.x * 0.72;
        }
    } else if (mat_id == MAT_GOLD) {
        let patina = vnoise3(wp * 4.0) * 0.08;
        s.albedo = max(base_rgb, vec3f(0.96, 0.76, 0.28)) * (0.96 + patina);
        s.metallic = 0.95;
        s.roughness = 0.22;
    } else if (mat_id == MAT_WOOD) {
        let grain = sin(wp.y * 18.0 + fbm3(wp * 3.5) * 7.0) * 0.5 + 0.5;
        s.albedo = base_rgb * (0.80 + 0.28 * grain);
        s.roughness = 0.68;
    } else if (mat_id == MAT_FOLIAGE_OLIVE || mat_id == MAT_FOLIAGE_CYPRESS) {
        let leaf = fbm3(wp * 3.4 + vec3f(seed * 7.0));
        let silver_sheen = select(0.14, 0.04, mat_id == MAT_FOLIAGE_CYPRESS);
        var col = base_rgb * (0.72 + 0.48 * leaf);
        col = mix(col, vec3f(0.56, 0.62, 0.50), silver_sheen * smoothstep(0.45, 0.85, leaf));
        s.albedo = col;
        s.roughness = 0.62;
        s.translucency = select(0.55, 0.35, mat_id == MAT_FOLIAGE_CYPRESS);
    } else if (mat_id == MAT_WATER_SEA) {
        // Multi-octave capillary wave normals on top of Gerstner macro normal
        let uv1 = wp.xz * 0.38 + vec2f(t * 0.42, t * 0.28);
        let uv2 = wp.xz * 0.85 + vec2f(-t * 0.55, t * 0.36);
        let e = 0.12;
        let h0 = vnoise2(uv1) * 0.6 + vnoise2(uv2) * 0.4;
        let hx = vnoise2(uv1 + vec2f(e, 0.0)) * 0.6 + vnoise2(uv2 + vec2f(e, 0.0)) * 0.4;
        let hz = vnoise2(uv1 + vec2f(0.0, e)) * 0.6 + vnoise2(uv2 + vec2f(0.0, e)) * 0.4;
        let ripple_n = normalize(vec3f((h0 - hx) * 1.15, 1.0, (h0 - hz) * 1.15));
        let N = normalize(mix(wn, ripple_n, 0.45));
        s.normal = N;

        // Shallow turquoise near coast/harbor (using vertex color/seed & distance from harbor), deep Aegean sapphire offshore
        let shallow_hint = clamp(base_rgb.g - base_rgb.b * 0.55 + 0.35, 0.0, 1.0);
        let deep_sapphire = vec3f(0.010, 0.075, 0.23);
        let shallow_turquoise = vec3f(0.028, 0.40, 0.46);
        var water_col = mix(deep_sapphire, shallow_turquoise, smoothstep(0.15, 0.85, shallow_hint));

        // Animated shoreline & wave-crest foam
        let foam_noise = fbm2(wp.xz * 0.45 + vec2f(t * 0.35, -t * 0.25));
        let crest_foam = smoothstep(0.70, 0.92, foam_noise + (1.0 - N.y) * 1.8) * 0.42;
        let shore_foam = smoothstep(0.74, 0.96, shallow_hint) * smoothstep(0.46, 0.74, foam_noise + sin(t * 2.2 + wp.x * 0.35) * 0.15);
        let foam = clamp(crest_foam + shore_foam * 0.88, 0.0, 1.0);

        // Schlick Fresnel analytical sky + coastal building silhouette reflection
        let ndv = max(dot(N, view_dir), 0.001);
        let fresnel = 0.02 + 0.98 * pow(1.0 - ndv, 5.0);
        let sky_refl = eval_wet_reflection(wp, N, view_dir, sun_dir, 0.055);

        // Crisp sun glints on water facets
        let H = normalize(sun_dir + view_dir);
        let ndh = max(dot(N, H), 0.0);
        let glint = pow(ndh, 420.0) * 6.5 + pow(ndh, 96.0) * 0.45;

        let blended = mix(water_col, sky_refl, fresnel * 0.88);
        s.albedo = mix(blended, vec3f(0.95, 0.98, 1.0), foam);
        s.roughness = mix(0.055, 0.55, foam);
        s.emissive = (sky_refl * fresnel * 0.35 + vec3f(1.25, 1.08, 0.82) * glint) * (1.0 - foam * 0.8);
    } else if (mat_id == MAT_WATER_FOUNTAIN) {
        let ripple = sin(length(wp.xz) * 8.0 - t * 6.5) * 0.5 + 0.5;
        let froth = fbm3(wp * 4.5 - vec3f(0.0, t * 3.8, 0.0));
        let aerated = smoothstep(0.32, 0.78, froth + ripple * 0.3);
        let cyan = vec3f(0.18, 0.62, 0.74);
        let foam = vec3f(0.92, 0.97, 1.0);
        let N = normalize(wn + vec3f(sin(t * 9.0 + wp.z * 6.0), 0.0, cos(t * 8.5 + wp.x * 6.0)) * 0.18);
        s.normal = N;
        s.albedo = mix(cyan, foam, aerated);
        s.roughness = mix(0.08, 0.35, aerated);
        let H = normalize(sun_dir + view_dir);
        let sparkle = pow(max(dot(N, H), 0.0), 128.0) * 3.2;
        s.emissive = vec3f(0.55, 0.82, 0.94) * (0.18 + 0.22 * aerated) + vec3f(1.2, 1.15, 1.05) * sparkle;
    } else if (mat_id == MAT_CAR_PAINT) {
        s.albedo = base_rgb;
        s.metallic = 0.42;
        s.roughness = 0.15;
        s.clearcoat = 0.85;
    } else if (mat_id == MAT_CAR_GLASS) {
        let ndv = max(dot(wn, view_dir), 0.001);
        let fresnel = 0.08 + 0.92 * pow(1.0 - ndv, 4.0);
        let refl = eval_sky(reflect(-view_dir, wn), sun_dir, false);
        s.albedo = mix(vec3f(0.04, 0.07, 0.10), refl, fresnel);
        s.roughness = 0.06;
        s.emissive = refl * fresnel * 0.45;
    } else if (mat_id == MAT_CAR_METAL) {
        s.albedo = max(base_rgb, vec3f(0.76, 0.78, 0.82));
        s.metallic = 0.92;
        s.roughness = 0.18;
    } else if (mat_id == MAT_CAR_TIRE) {
        let tread = vnoise3(wp * 28.0) * 0.12;
        s.albedo = base_rgb * (0.85 + tread);
        s.roughness = 0.86;
    } else {
        // MAT_SKIN_CLOTH & fallback
        let weave = vnoise3(wp * 16.0) * 0.08;
        s.albedo = base_rgb * (0.94 + weave);
        s.roughness = 0.78;
    }

    return s;
}

// ---------------------------------------------------------------------------
// Main Fragment Shader (HDR Linear Output)
// ---------------------------------------------------------------------------

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4f {
    let mat_id = u32(round(in.color_mat.w));
    let wp = in.world_pos;
    let cam_pos = frame.camera_pos_time.xyz;
    let to_cam = cam_pos - wp;
    let dist = length(to_cam);
    let view_dir = to_cam / max(dist, 1e-4);
    let sun_dir = normalize(frame.sun_dir_intensity.xyz);
    let sun_intensity = frame.sun_dir_intensity.w;
    let wn = normalize(in.world_normal);

    let surf = eval_surface(wp, wn, in.color_mat.rgb, mat_id, in.ao_seed.x, in.ao_seed.y, view_dir, sun_dir, dist);
    let N = normalize(surf.normal);
    let V = view_dir;
    let L = sun_dir;
    let H = normalize(V + L);

    let n_dot_l = max(dot(N, L), 0.0);
    let n_dot_v = max(dot(N, V), 0.001);
    let n_dot_h = max(dot(N, H), 0.0);
    let v_dot_h = max(dot(V, H), 0.0);

    // 2-Cascade CSM 3x3 PCF soft directional shadows
    let shadow = sample_shadow_csm(in.shadow_pos_0, in.shadow_pos_1, n_dot_l);

    // Sun radiance (warm Aegean golden daylight)
    let sun_color = vec3f(1.08, 0.98, 0.84) * sun_intensity;

    // Cook-Torrance GGX specular + energy-conserving diffuse
    let f0 = mix(vec3f(0.04), surf.albedo, surf.metallic);
    let F = f_schlick(v_dot_h, f0);
    let D = d_ggx(n_dot_h, max(surf.roughness, 0.04));
    let G = g_smith(n_dot_v, max(n_dot_l, 0.001), max(surf.roughness, 0.04));
    let spec = (D * G * F) / max(4.0 * n_dot_v * max(n_dot_l, 0.001), 1e-4);
    let kd = (vec3f(1.0) - F) * (1.0 - surf.metallic);
    let diffuse = kd * surf.albedo / PI;

    // Optional clearcoat lobe (automotive paint)
    var coat_spec = vec3f(0.0);
    if (surf.clearcoat > 0.01) {
        let dc = d_ggx(n_dot_h, 0.08);
        let fc = f_schlick(v_dot_h, vec3f(0.04));
        coat_spec = dc * fc * surf.clearcoat * 0.25;
    }

    // Direct sun contribution
    var color = (diffuse + spec + coat_spec) * sun_color * n_dot_l * shadow;

    // Backlit subsurface leaf translucency for olive & cypress foliage
    if (surf.translucency > 0.01) {
        let back_dot = pow(max(dot(V, -L + N * 0.35), 0.0), 3.0);
        color += surf.albedo * vec3f(1.15, 1.05, 0.55) * back_dot * surf.translucency * (0.45 + 0.55 * shadow) * 0.65;
    }

    // Mini-NRC Spatial Radiance Bounce GI:
    // Multi-directional Mediterranean sky + spatially-hashed warm limestone/terracotta wall bounce
    let sky_hemi = vec3f(0.32, 0.54, 0.88);
    let ground_hemi = vec3f(0.46, 0.37, 0.26);
    let hemi_t = N.y * 0.5 + 0.5;
    let wall_mask = 1.0 - abs(N.y);
    let nrc_cell = fbm3(wp * 0.11) * 0.65 + vnoise3(wp * 0.37) * 0.35;
    let sun_wall_bounce = 0.65 + 0.35 * max(dot(normalize(vec2f(N.x, N.z) + vec2f(1e-4)), -normalize(vec2f(L.x, L.z) + vec2f(1e-4))), 0.0);
    let limestone_bounce = vec3f(0.84, 0.70, 0.50) * (0.78 + 0.44 * nrc_cell) * sun_wall_bounce;
    let ambient_irrad = mix(ground_hemi, sky_hemi, hemi_t) + limestone_bounce * wall_mask * 0.42;
    let crevice_ao = 0.88 + 0.12 * vnoise3(wp * 0.6);
    let ao = clamp(in.ao_seed.x * crevice_ao, 0.16, 1.0);
    color += surf.albedo * (1.0 - surf.metallic * 0.65) * ambient_irrad * 0.40 * ao;

    // Environment reflection for metallic/glossy surfaces (gold, chrome, car paint)
    if (surf.metallic > 0.25 || surf.clearcoat > 0.25) {
        let refl_dir = reflect(-V, N);
        let env_col = eval_sky(vec3f(refl_dir.x, max(refl_dir.y, -0.15), refl_dir.z), sun_dir, false);
        let fresnel_env = f_schlick(n_dot_v, f0);
        let env_weight = (1.0 - surf.roughness) * (0.45 * surf.metallic + 0.35 * surf.clearcoat);
        color += env_col * fresnel_env * env_weight * ao;
    }

    // Add emissive/water reflection highlights
    color += surf.emissive;

    // Distance-adaptive Rayleigh/Mie aerial perspective fog blending seamlessly into the sky horizon
    let fog_density = frame.fog_params.x;
    let height_atten = exp(-max(wp.y - 10.0, 0.0) * 0.0022);
    let fog_dist = max(dist - 160.0, 0.0) * fog_density * mix(0.42, 1.0, height_atten);
    let fog_t = clamp(1.0 - exp(-fog_dist), 0.0, 0.84);

    let ray_dir = normalize(wp - cam_pos);
    let horizon_ray = normalize(vec3f(ray_dir.x, max(ray_dir.y, 0.02), ray_dir.z));
    let fog_col = eval_sky(horizon_ray, sun_dir, false);
    color = mix(color, fog_col, fog_t);

    return vec4f(max(color, vec3f(0.0)), 1.0);
}
