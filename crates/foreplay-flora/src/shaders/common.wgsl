// SPDX-License-Identifier: MPL-2.0
// Flora shared declarations: frame uniforms, data layouts, noise, lighting.

struct Frame {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    shadow0: mat4x4<f32>,
    shadow1: mat4x4<f32>,
    cam_pos: vec4<f32>,      // xyz, time (s)
    lod_pos: vec4<f32>,      // xyz, pixels per unit size at 1 m
    sun_dir: vec4<f32>,      // xyz toward the sun, sun intensity
    sun_col: vec4<f32>,      // rgb, moon/sun blend
    sky_col: vec4<f32>,      // zenith rgb, cloudiness
    horizon_col: vec4<f32>,  // rgb, exposure
    fog: vec4<f32>,          // rgb, density
    wind: vec4<f32>,         // xz dir, strength, gust
    season: vec4<f32>,       // phase, deciduous leaf fraction, autumn colour, snow cover
    weather: vec4<f32>,      // rain, wetness, puddles, snowfall
    lod: vec4<f32>,          // full-detail px, impostor fade lo px, hi px, cull px
    mode: vec4<u32>,         // x pass (0 main, 1 shadow, 2 bake), y msaa, z debug, w frame index
    planes: array<vec4<f32>, 6>,
    screen: vec4<f32>,       // w, h, 1/w, 1/h
    terrain: vec4<f32>,      // size, samples per side, cell, litter
    shadow_dir: vec4<f32>,   // direction a shadow / bake view looks from (toward viewer); w = no ferns nearer than this (m)
    causal: vec4<f32>,       // moisture, temperature_c, burn_severity, char_severity
    relief: vec4<f32>,       // parallax depth in uv units: ground, bark, rock, litter (0 = flat)
    gusts: vec4<f32>,        // xy = how far the air has moved (m), z = gustiness 0..1
    haze: vec4<f32>,         // under the trees: per metre at the ground, that height, 1/m thinning, reach (m)
    causal_a: vec4<f32>,     // precomputed: leaf_retention, chlorophyll_browning, porosity_darken, char_blackening
    causal_b: vec4<f32>,     // precomputed: wet_sheen, snow_bend, ember_glow, evergreen_browning
};

struct Arch {
    leaf_start: u32,
    leaf_count: u32,
    bark_vstart: u32,
    bark_istart: u32,
    bark_n: vec4<u32>,
    height: f32,
    radius: f32,
    species: u32,
    flags: u32,           // bit0 evergreen, bit1 conifer, bits 8..15 leaf shape, 16..23 bark pattern
    trunk_r: f32,
    autumn_shift: f32,
    layer: u32,
    pad: u32,
    col_spring: vec4<f32>,
    col_summer: vec4<f32>,
    col_autumn: vec4<f32>,
    col_bark: vec4<f32>,
};

struct Tree {
    px: f32, py: f32, pz: f32,
    yaw: f32,
    scale: f32,
    arch: u32,
    fall: f32,
    fall_dir: f32,
    leaf_mul: f32,
    hue: f32,
    state: u32,
    decay: f32,
};

struct Leaf {
    px: f32, py: f32, pz: f32,
    size: f32,
    normal: u32,
    axis: u32,
    rank_ao: u32,
    wind: u32,
};

struct BarkV {
    px: f32, py: f32, pz: f32,
    normal: u32,
    uv: u32,
    wind: u32,
};

struct Draw {
    base: u32,
    arch: u32,
    level: u32,
    kind: u32,
};

const PI: f32 = 3.14159265;

fn oct_decode(p: u32) -> vec3<f32> {
    let v = unpack2x16snorm(p);
    var n = vec3<f32>(v.x, 1.0 - abs(v.x) - abs(v.y), v.y);
    if (n.y < 0.0) {
        let ox = n.x;
        n.x = (1.0 - abs(n.z)) * select(-1.0, 1.0, ox >= 0.0);
        n.z = (1.0 - abs(ox)) * select(-1.0, 1.0, n.z >= 0.0);
    }
    return normalize(n);
}

fn hash11(p: f32) -> f32 {
    return fract(sin(p * 127.1) * 43758.5453);
}
// PCG hash of an integer cell: no lattice patterns, unlike the fract hash.
fn pcg(v: u32) -> u32 {
    let st = v * 747796405u + 2891336453u;
    let w = ((st >> ((st >> 28u) + 4u)) ^ st) * 277803737u;
    return (w >> 22u) ^ w;
}
fn cell_hash(c: vec2<f32>, salt: u32) -> f32 {
    let i = vec2<i32>(c);
    return f32(pcg(pcg(u32(i.x) ^ (salt * 0x9E3779B9u)) ^ u32(i.y)) >> 8u) / 16777216.0;
}
fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(123.34, 456.21));
    q += dot(q, q + 45.32);
    return fract(q.x * q.y);
}
fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += dot(q, q.zyx + 31.32);
    return fract((q.x + q.y) * q.z);
}
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}
fn fbm2(p: vec2<f32>, oct: i32) -> f32 {
    var s = 0.0;
    var a = 0.5;
    var q = p;
    for (var i = 0; i < oct; i++) {
        s += a * vnoise(q);
        q = vec2<f32>(q.x * 1.6 - q.y * 1.2, q.x * 1.2 + q.y * 1.6) + 7.1;
        a *= 0.5;
    }
    return s / (1.0 - a * 2.0 + 1e-4) * 0.5 + 0.0;
}

// The gust at a point, compared with the average wind. A crown does not feel eddies smaller than
// a few metres. The gusts are those that ground cover and particles read (foreplay-ground).
fn tree_gust(xz: vec2<f32>) -> f32 {
    return wind_gust(xz, frame.gusts.xy, frame.gusts.z, 3.0);
}

// How far the trunk leans with the wind at `h01` up a tree of height `ht`, in world space.
fn trunk_lean(h01: f32, tree_phase: f32, ht: f32, t: f32, gust: f32) -> vec3<f32> {
    let dir = vec3<f32>(frame.wind.x, 0.0, frame.wind.y);
    return dir * (frame.wind.z * gust * 0.0065 * ht) * h01 * h01 * (0.75 + 0.25 * sin(t * 0.9 + tree_phase * 6.28));
}

// How branches and twigs swing about that lean.
fn branch_swing(flex: f32, phase: f32, tree_phase: f32, ht: f32, t: f32, gust: f32) -> vec3<f32> {
    let w = frame.wind;
    let dir = vec3<f32>(w.x, 0.0, w.y);
    let perp = vec3<f32>(-w.y, 0.0, w.x);
    return (dir * 0.6 * sin(t * 1.7 + phase * 6.28 + tree_phase) + perp * 0.4 * sin(t * 2.3 + phase * 9.0)
        + vec3<f32>(0.0, 0.35, 0.0) * sin(t * 2.0 + phase * 4.0)) * (w.z * gust * 0.029 * flex * flex * min(ht, 25.0) * 0.08);
}

fn tree_rot(yaw: f32, p: vec3<f32>) -> vec3<f32> {
    let c = cos(yaw);
    let s = sin(yaw);
    return vec3<f32>(c * p.x - s * p.z, p.y, s * p.x + c * p.z);
}

fn tree_state(t: Tree) -> u32 {
    return t.state & 3u;
}

fn tree_crowd(t: Tree) -> vec4<f32> {
    return vec4<f32>(
        f32((t.state >> 2u) & 63u),
        f32((t.state >> 8u) & 63u),
        f32((t.state >> 14u) & 63u),
        f32((t.state >> 20u) & 63u),
    ) * (1.0 / 63.0);
}

fn tree_shy_lean(t: Tree) -> f32 {
    return f32((t.state >> 26u) & 63u) * (1.0 / 63.0);
}

// Apply stand-level crown shyness radial pull-back and phototropic clearing lean in tree-local space.
fn apply_crown_shyness(t: Tree, a: Arch, local: vec3<f32>) -> vec3<f32> {
    if (tree_state(t) != 1u || frame.mode.x == 2u) {
        return local;
    }
    let cr = tree_crowd(t);
    if (cr.x + cr.y + cr.z + cr.w <= 0.001) {
        return local;
    }
    let h01 = clamp(local.y / max(a.height, 0.1), 0.0, 1.0);
    let open_xz = vec2<f32>(cr.y - cr.x, cr.w - cr.z);
    var p = local;
    // Gentle phototropic lean toward open sky / clearing.
    p.x += open_xz.x * (0.055 * a.height * h01 * h01);
    p.z += open_xz.y * (0.055 * a.height * h01 * h01);
    // Radial crown-shyness compression on upper outer canopy facing crowded neighbors.
    let qx = select(cr.y, cr.x, local.x >= 0.0);
    let qz = select(cr.w, cr.z, local.z >= 0.0);
    let ax = abs(local.x) / (abs(local.x) + abs(local.z) + 1e-4);
    let q_press = mix(qz, qx, ax);
    let r_frac = length(local.xz) / max(a.radius * 0.6, 0.5);
    let shrink = 1.0 - 0.26 * q_press * smoothstep(0.32, 0.78, h01) * smoothstep(0.35, 0.95, r_frac);
    p.x *= shrink;
    p.z *= shrink;
    return p;
}

// Rotate a point (relative to the base) as the tree topples.
fn fall_rot(fall: f32, dir: f32, p: vec3<f32>) -> vec3<f32> {
    if (fall <= 0.0) {
        return p;
    }
    let ang = fall * 1.52;
    let axis = normalize(vec3<f32>(-sin(dir), 0.0, cos(dir)));
    let c = cos(ang);
    let s = sin(ang);
    return p * c + cross(axis, p) * s + axis * dot(axis, p) * (1.0 - c);
}

// Leaf share a deciduous tree keeps at this point of the year.
fn season_leaf(a: Arch, t: Tree) -> f32 {
    if ((a.flags & 1u) != 0u) {
        return 1.0;
    }
    // per-tree timing, a few days either way
    return clamp(frame.season.y + (t.hue - 0.5) * 0.25 * (1.0 - frame.season.y) * frame.season.y * 4.0, 0.0, 1.0);
}

// Leaf colour for the season: spring -> summer -> autumn, plus per-leaf tint.
fn leaf_colour(a: Arch, t: Tree, tint: f32) -> vec3<f32> {
    let ph = frame.season.x;
    let spring = clamp(1.0 - ph / 0.16, 0.0, 1.0) * select(1.0, 0.0, ph > 0.5);
    var c = mix(a.col_summer.rgb, a.col_spring.rgb, spring);
    if ((a.flags & 1u) == 0u) {
        let turn = clamp(frame.season.z * 1.05 + (t.hue - 0.5) * 0.42 + (tint - 0.5) * 0.30 + a.autumn_shift, 0.0, 1.0);
        let mid = mix(a.col_summer.rgb, vec3<f32>(0.54, 0.46, 0.04), 0.75);
        c = mix(c, mix(mid, a.col_autumn.rgb, smoothstep(0.22, 0.82, turn)), smoothstep(0.0, 0.52, turn));
        // brown, curled leaves gated on actual late defoliation
        let late_drop = 1.0 - smoothstep(0.05, 0.65, frame.season.y);
        c = mix(c, vec3<f32>(0.22, 0.11, 0.035), smoothstep(0.55, 1.0, turn) * late_drop * 0.45);
    }
    let v = 0.82 + 0.36 * tint;
    let yel = (tint - 0.5) * 0.1;
    return c * v * vec3<f32>(1.0 + yel, 1.0 + yel * 0.5, 1.0 - yel);
}

// --- lighting

fn sky_ambient(n: vec3<f32>) -> vec3<f32> {
    let up = n.y * 0.5 + 0.5;
    let ground = frame.horizon_col.rgb * vec3<f32>(0.45, 0.42, 0.33) * 0.5;
    return mix(ground, mix(frame.horizon_col.rgb, frame.sky_col.rgb, 0.6), up);
}

// What leaves do to the light they let through, by season: green in summer, gold in autumn, and
// hardly anything once they have fallen.
fn leaf_light() -> vec3<f32> {
    let leaves = mix(vec3<f32>(0.080, 0.110, 0.030), vec3<f32>(0.185, 0.120, 0.026), frame.season.z);
    return mix(vec3<f32>(0.085, 0.088, 0.086), leaves, frame.season.y);
}

// Light in the open at `n`, and under leaves (`cover` 0..1): the canopy keeps most of the sky out
// and lets the sun through as green light, and the sunlit floor sends some of it back up.
fn forest_ambient(n: vec3<f32>, cover: f32) -> vec3<f32> {
    let up = n.y * 0.5 + 0.5;
    let sun = frame.sun_col.rgb * frame.sun_dir.w;
    let through = sun * leaf_light() * mix(0.55, 1.0, up);
    let back = sun * vec3<f32>(0.060, 0.045, 0.020) * (1.0 - up);
    return sky_ambient(n) * (1.0 - 0.62 * cover * mix(0.4, 1.0, frame.season.y)) + through * cover + back;
}

// What the hazy air under the trees looks like toward `v`: green in the shade, gold toward the sun.
fn haze_colour(v: vec3<f32>) -> vec3<f32> {
    let s = max(dot(v, frame.sun_dir.xyz), 0.0);
    let sun = frame.sun_col.rgb * frame.sun_dir.w;
    let shade = (leaf_light() * 0.55 + 0.012) * mix(1.0, 2.1, smoothstep(-0.05, 0.5, v.y));
    return frame.horizon_col.rgb * 0.16 + sun * shade + sun * vec3<f32>(1.0, 0.84, 0.50) * (0.13 * pow(s, 3.0) + 0.30 * pow(s, 16.0));
}

// Share of the light from `d` metres away along `v` that the haze under the trees takes.
fn haze_share(v: vec3<f32>, d: f32) -> f32 {
    let reach = min(d, frame.haze.w);
    let k = frame.haze.z;
    let dy = v.y * reach * k;
    let start = exp(-max(frame.cam_pos.y - frame.haze.y, 0.0) * k);
    let mean = select((1.0 - exp(-dy)) / dy, 1.0, abs(dy) < 1e-3);
    return 1.0 - exp(-frame.haze.x * start * mean * reach);
}

fn apply_fog(c_in: vec3<f32>, wp: vec3<f32>) -> vec3<f32> {
    let d = distance(wp, frame.cam_pos.xyz);
    let v = normalize(wp - frame.cam_pos.xyz);
    let c = mix(c_in, haze_colour(v), haze_share(v, d));
    // height fog: thicker in valleys
    let hf = exp(-max(wp.y + 40.0, 0.0) * 0.006);
    let f = 1.0 - exp(-d * frame.fog.w * (0.35 + hf));
    let sunny = pow(max(dot(v, frame.sun_dir.xyz), 0.0), 6.0);
    let fc = frame.fog.rgb + frame.sun_col.rgb * sunny * 0.35 * frame.sun_dir.w;
    return mix(c, fc, clamp(f, 0.0, 1.0));
}

fn tonemap_aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// --- leaf outlines. uv: x across (-1..1), y along (0 stalk .. 1 tip).
// Returns a signed distance in uv units (negative inside).
fn leaf_sdf(shape: u32, uv: vec2<f32>, aspect: f32) -> f32 {
    let v = uv.y;
    let u = abs(uv.x);
    if (v < 0.0 || v > 1.0) {
        return 1.0;
    }
    switch shape {
        case 0u: { // oval, pointed tip (beech)
            let w = pow(max(sin(PI * pow(max(v, 0.0), 0.85)), 0.0), 0.75) * (1.0 - 0.15 * v);
            return u - w * (1.0 + 0.03 * sin(v * 70.0));
        }
        case 1u: { // oak: rounded lobes
            let lobes = 0.62 + 0.38 * abs(sin(v * PI * 4.5 + 0.6));
            let w = pow(max(sin(PI * min(v * 1.05, 1.0)), 0.0), 0.6) * lobes;
            return u - w;
        }
        case 2u: { // maple: five pointed lobes around the leaf centre
            let c = vec2<f32>(uv.x * 0.5, v - 0.48);
            let r = length(c);
            let th = atan2(c.x, c.y);
            let lobe = pow(abs(cos(th * 2.5)), 0.55);
            let rr = 0.18 + 0.32 * lobe * smoothstep(PI, 0.4, abs(th)) + 0.02 * sin(th * 30.0);
            return (r - rr) * 2.0;
        }
        case 3u: { // birch: triangular-ovate, toothed
            let w = pow(max(sin(PI * pow(max(v, 0.0), 0.65)), 0.0), 0.9) * (1.0 + 0.07 * abs(sin(v * 55.0)));
            return u - w;
        }
        case 4u: { // spruce shoot: dense layered needle spray with fuller woody core
            let env = (1.0 - pow(max(v, 0.0), 2.2) * 0.78) * smoothstep(0.0, 0.08, v) * (1.0 - smoothstep(0.90, 1.0, v));
            if (u > env) {
                return u - env;
            }
            let k = fract(v * 11.0 - u * 1.35);
            let needle = abs(k - 0.5) - 0.34;
            return min(needle * 0.55, u - 0.24 * env);
        }
        case 5u: { // pine tuft: lush fan of long needles from a dense fascicle core
            let ang = atan2(uv.x * 0.85, v + 0.06);
            let r = length(vec2<f32>(uv.x * 0.75, v));
            let tip_r = 0.88 + 0.12 * cos(ang * 14.0);
            if (abs(ang) > 0.82 || r > tip_r) {
                return 0.12;
            }
            let k = fract(ang * 6.5 + 0.5);
            let needles = (abs(k - 0.5) - 0.31) * (v + 0.18) * 0.75;
            return min(needles, r - 0.36);
        }
        case 6u: { // fern frond segment: rachis and leaflets
            let w = 0.95 - 0.2 * v;
            if (u > w) {
                return u - w;
            }
            let k = fract(v * 9.0 - u * 1.1);
            let leaflet = abs(k - 0.5) - 0.34 * (1.0 - u * 0.6);
            return min(leaflet * 0.5, u - 0.04);
        }
        case 8u: { // grass blade: long, tapering to a point
            let w = 0.9 * pow(max(1.0 - v, 0.0), 0.8) * smoothstep(0.0, 0.03, v + 0.02);
            return u - w;
        }
        case 9u: { // whole fern frond: lance-shaped, pinnae along a rachis
            let env = pow(max(sin(PI * pow(max(v, 0.0), 0.75)), 0.0), 0.7) * (1.0 - 0.35 * v);
            if (u > env) {
                return u - env;
            }
            let k = fract(v * 20.0 - u * 0.9);
            let leaflet = abs(k - 0.5) - 0.40 * (1.0 - 0.5 * u / max(env, 0.05));
            return min(leaflet * 0.35, u - 0.025);
        }
        default: { // hazel: round, toothed
            let w = pow(max(sin(PI * pow(max(v, 0.0), 0.8)), 0.0), 0.55) * (1.0 - 0.25 * v * v) * (1.0 + 0.04 * sin(v * 60.0));
            return u - w;
        }
    }
}

// =====================================================================
// SoftwareOmm64 (2-state 8 B & 4-state 16 B) micro-triangle early skip

struct LeafQuadOmm {
    omm2_tri0: vec2<u32>,
    omm2_tri1: vec2<u32>,
    omm4_tri0_lo: vec2<u32>,
    omm4_tri0_hi: vec2<u32>,
    omm4_tri1_lo: vec2<u32>,
    omm4_tri1_hi: vec2<u32>,
};

fn bary_to_microtri_index(bary: vec3<f32>) -> u32 {
    let u = clamp(bary.y, 0.0, 1.0);
    let v = clamp(bary.z, 0.0, 1.0);
    let su = u * 8.0;
    let sv = v * 8.0;
    let iv = min(u32(floor(sv)), 7u);
    let max_iu = 7u - iv;
    let iu = min(u32(floor(su)), max_iu);
    let fu = su - f32(iu);
    let fv = sv - f32(iv);
    let upper = select(0u, 1u, (fu + fv > 1.0) && (iu + iv < 7u));
    let row_start = iv * (16u - iv);
    return min(row_start + 2u * iu + upper, 63u);
}

// Converts leaf quad UV (x in [-1, 1], y in [0, 1]) to vec4(bary.w, bary.u, bary.v, tri_idx).
fn quad_uv_to_tri_bary(uv: vec2<f32>) -> vec4<f32> {
    let s = clamp((uv.x + 1.0) * 0.5, 0.0, 1.0);
    let t = clamp(uv.y, 0.0, 1.0);
    if (s + t <= 1.0) {
        return vec4<f32>(max(1.0 - s - t, 0.0), s, t, 0.0);
    }
    let u = clamp(s + t - 1.0, 0.0, 1.0);
    let v = clamp(1.0 - s, 0.0, 1.0);
    let w = max(1.0 - u - v, 0.0);
    return vec4<f32>(w, u, v, 1.0);
}

fn eval_software_omm64(mask_lo_hi: vec2<u32>, bary: vec3<f32>) -> bool {
    let idx = bary_to_microtri_index(bary);
    let word = select(mask_lo_hi.x, mask_lo_hi.y, idx >= 32u);
    return ((word >> (idx & 31u)) & 1u) != 0u;
}

// Returns true when the 64-micro-triangle mask marks this region transparent (skip AnyHit/discard).
fn omm64_alpha_skip(mask_lo_hi: vec2<u32>, bary: vec3<f32>) -> bool {
    return !eval_software_omm64(mask_lo_hi, bary);
}

// Evaluates 4-state OMM: 0 = known transparent, 1 = known opaque, 2 = unknown (evaluate SDF/alpha), 3 = force opaque.
fn eval_software_omm4(state_lo: vec2<u32>, state_hi: vec2<u32>, bary: vec3<f32>) -> u32 {
    let idx = bary_to_microtri_index(bary);
    let is_hi = idx >= 32u;
    let local_idx = idx & 31u;
    let half_pair = select(state_lo, state_hi, is_hi);
    let word = select(half_pair.x, half_pair.y, local_idx >= 16u);
    let shift = (local_idx & 15u) * 2u;
    return (word >> shift) & 3u;
}

fn omm4_quad_decision(q: LeafQuadOmm, uv: vec2<f32>) -> u32 {
    let tb = quad_uv_to_tri_bary(uv);
    let bary = tb.xyz;
    if (tb.w < 0.5) {
        return eval_software_omm4(q.omm4_tri0_lo, q.omm4_tri0_hi, bary);
    }
    return eval_software_omm4(q.omm4_tri1_lo, q.omm4_tri1_hi, bary);
}

struct LeafCardOmmGrid {
    cells: array<LeafQuadOmm, 4>,
};

struct CardGridLookup {
    cell_idx: u32,
    local_uv: vec2<f32>,
};

// Maps leaf quad UV (x in [-1, 1], y in [0, 1]) to its 2x2 OMM sub-quad cell index and local UV.
// Callers index `leaf_omms[species].cells[lu.cell_idx]` directly so Metal/Naga never copies the
// full 192 B LeafCardOmmGrid struct by value (which miscompiles to all-zero transparent on Metal).
fn card_grid_lookup(uv: vec2<f32>) -> CardGridLookup {
    let s = clamp((uv.x + 1.0) * 0.5, 0.0, 1.0);
    let t = clamp(uv.y, 0.0, 1.0);
    let qx = select(0u, 1u, s >= 0.5);
    let qy = select(0u, 1u, t >= 0.5);
    let local_s = clamp(s * 2.0 - f32(qx), 0.0, 1.0);
    let local_t = clamp(t * 2.0 - f32(qy), 0.0, 1.0);
    return CardGridLookup(qy * 2u + qx, vec2<f32>(local_s * 2.0 - 1.0, local_t));
}

// =====================================================================
// KoopmanWind64, GPU_INSTANCE_LEANS Foliage Jitter Guard & CausalResponse

const GPU_INSTANCE_LEANS: u32 = 1u;
const GPU_INSTANCE_MOVING_CASTER: u32 = 2u;
const GPU_INSTANCE_CUTOUT_OMM: u32 = 4u;

struct KoopmanWind64 {
    mode_omega: vec4<f32>,
    mode_phase: vec4<f32>,
    mode_gain: vec4<f32>,
    wind_dir_xz: vec2<f32>,
    seasonal_hue_shift_deg: f32,
    snow_droop: f32,
};

struct FloraDynamicState {
    koopman: KoopmanWind64,
    lean_stiffness: f32,
    max_angular_vel_rad_s: f32,
    max_frame_disp_m: f32,
    snow_load: f32,
    wind_speed_mps: f32,
    prev_time_sec: f32,
    curr_time_sec: f32,
    instance_flags: u32,
};

struct FloraCausalResponse {
    chlorophyll_browning: f32,
    wet_sheen: f32,
    porosity_darken: f32,
    char_blackening: f32,
    ember_glow: f32,
    leaf_retention: f32,
    snow_bend: f32,
    jitter_damping: f32,
    emissive_rgb: vec3<f32>,
    flags: u32,
};

fn koopman_wind_offset(
    kw: KoopmanWind64,
    h01: f32,
    lever_m: f32,
    time_sec: f32,
    wind_speed_mps: f32,
    extra_snow_droop: f32,
) -> vec3<f32> {
    let h = clamp(h01, 0.0, 1.0);
    let cant = h * h * max(lever_m, 0.0);
    let wlen = length(kw.wind_dir_xz);
    let dir = select(vec2<f32>(1.0, 0.0), kw.wind_dir_xz / max(wlen, 1e-6), wlen > 1e-5);
    let perp = vec2<f32>(-dir.y, dir.x);
    let amp_scale = min(max(wind_speed_mps, 0.0) * 0.08, 2.5);
    var along = 0.0;
    var cross_v = 0.0;
    for (var m = 0u; m < 4u; m++) {
        let ph = kw.mode_omega[m] * time_sec + kw.mode_phase[m];
        along += kw.mode_gain[m] * sin(ph);
        cross_v += kw.mode_gain[m] * 0.42 * cos(ph * 1.13 + 0.7);
    }
    let horiz = (dir * along + perp * cross_v) * (cant * amp_scale);
    let total_droop = clamp(kw.snow_droop + extra_snow_droop, 0.0, 1.0);
    let droop_y = -total_droop * cant * 0.24 - 0.12 * min(dot(horiz, horiz), 2.0) * h;
    return vec3<f32>(horiz.x, droop_y, horiz.y);
}

fn guard_foliage_jitter(
    dyn_s: FloraDynamicState,
    h01: f32,
    lever_m: f32,
    flex: f32,
    leaf_phase: f32,
    projected_px: f32,
) -> vec3<f32> {
    let dt = max(dyn_s.curr_time_sec - dyn_s.prev_time_sec, 1e-4);
    let stiffness_scale = clamp(1.15 - dyn_s.lean_stiffness * 0.75, 0.20, 1.0);
    let snow_damp = 1.0 - clamp(dyn_s.snow_load, 0.0, 1.0) * 0.45;
    let subpx_atten = smoothstep(0.5, 4.0, projected_px);
    let eff_flex = clamp(flex, 0.0, 1.0) * stiffness_scale * snow_damp * (0.25 + 0.75 * subpx_atten);

    let prev_base = koopman_wind_offset(dyn_s.koopman, h01, lever_m, dyn_s.prev_time_sec, dyn_s.wind_speed_mps, dyn_s.snow_load);
    let curr_base = koopman_wind_offset(dyn_s.koopman, h01, lever_m, dyn_s.curr_time_sec, dyn_s.wind_speed_mps, dyn_s.snow_load);
    let flut_amp = min(dyn_s.wind_speed_mps, 30.0) * 0.012 * eff_flex * subpx_atten;
    let t_p = dyn_s.prev_time_sec;
    let t_c = dyn_s.curr_time_sec;
    let prev_flut = vec3<f32>(sin(t_p * 6.2 + leaf_phase * 6.2831853), cos(t_p * 5.1 + leaf_phase * 9.0) * 0.35, cos(t_p * 6.8 + leaf_phase * 11.0)) * flut_amp;
    let curr_flut = vec3<f32>(sin(t_c * 6.2 + leaf_phase * 6.2831853), cos(t_c * 5.1 + leaf_phase * 9.0) * 0.35, cos(t_c * 6.8 + leaf_phase * 11.0)) * flut_amp;
    let prev_off = prev_base * (0.4 + 0.6 * stiffness_scale) + prev_flut;
    let curr_off = curr_base * (0.4 + 0.6 * stiffness_scale) + curr_flut;
    let delta = curr_off - prev_off;
    let max_step = min(max(dyn_s.max_frame_disp_m, 1e-4), max(dyn_s.max_angular_vel_rad_s, 0.1) * max(lever_m, 0.1) * dt);
    let d_len = length(delta);
    if (d_len > max_step) {
        return prev_off + delta * (max_step / d_len);
    }
    return curr_off;
}

// How the wind moves a point of a tree: `h01` up a tree of height `ht`, at `wp` when still.
fn tree_wind(dyn_s: FloraDynamicState, wp: vec3<f32>, h01: f32, ht: f32, flex: f32, phase: f32, hue: f32, projected_px: f32) -> vec3<f32> {
    let gust = tree_gust(wp.xz);
    let t = frame.cam_pos.w;
    let swing = branch_swing(flex, phase, hue, ht, t, gust);
    // each tree swings in its own time, as hard as the gust it stands in
    var own = dyn_s;
    own.wind_speed_mps *= gust;
    own.prev_time_sec += hue * 23.0;
    own.curr_time_sec += hue * 23.0;
    let guarded = guard_foliage_jitter(own, h01, ht * 0.35, flex, phase, projected_px);
    let leans = (dyn_s.instance_flags & GPU_INSTANCE_LEANS) != 0u;
    return trunk_lean(h01, hue, ht, t, gust) + mix(swing, guarded, select(0.0, 0.85, leans));
}

fn eval_causal_flora_response(
    moisture_in: f32,
    temp_c: f32,
    burn_in: f32,
    char_in: f32,
    wetness_in: f32,
    snow_in: f32,
    evergreen: bool,
) -> FloraCausalResponse {
    var r: FloraCausalResponse;
    let moisture = clamp(moisture_in, 0.0, 1.0);
    let wetness_v = clamp(wetness_in, 0.0, 1.0);
    let burn = clamp(burn_in, 0.0, 1.0);
    let char_s = clamp(char_in, 0.0, 1.0);
    let snow = clamp(snow_in, 0.0, 1.0);

    let drought = clamp((0.35 - moisture) / 0.35, 0.0, 1.0);
    let heat = clamp((temp_c - 32.0) / 55.0, 0.0, 1.0);
    let res = select(1.0, 0.55, evergreen);
    r.chlorophyll_browning = clamp((drought * 0.75 + heat * 0.85) * res, 0.0, 1.0);

    let wet_eff = clamp(max(wetness_v, moisture * 0.35), 0.0, 1.0) * (1.0 - char_s * 0.8);
    r.wet_sheen = wet_eff;
    r.porosity_darken = 1.0 - wet_eff * 0.42;

    let temp_burn = clamp((temp_c - 220.0) / 500.0, 0.0, 1.0);
    let active_burn = max(burn, temp_burn * (1.0 - wetness_v * 0.6));
    r.char_blackening = clamp(max(char_s, active_burn * 0.75), 0.0, 1.0);
    r.ember_glow = select(0.0, pow(active_burn, 1.4) * (4.0 + 8.0 * temp_burn), active_burn > 0.02);
    r.emissive_rgb = vec3<f32>(r.ember_glow, r.ember_glow * 0.28, r.ember_glow * 0.03);
    r.leaf_retention = clamp(1.0 - clamp(char_s * 0.92 + active_burn * 0.65, 0.0, 1.0), 0.0, 1.0);
    r.snow_bend = snow;
    r.jitter_damping = clamp(1.0 - snow * 0.45 - wet_eff * 0.15, 0.35, 1.0);
    r.flags = GPU_INSTANCE_LEANS | GPU_INSTANCE_CUTOUT_OMM;
    return r;
}

// =====================================================================
// RelightableFloraSplat48 (48 B), LightFieldKan2KiB (2 KiB) & Far Aggregates

struct RelightableFloraSplat48 {
    px: f32,
    py: f32,
    pz: f32,
    quat_spz: u32,
    scale_opacity_fp16: vec2<u32>,
    albedo_r11g11b10f: u32,
    normal_oct: u32,
    pbr_u8x4: u32,
    cluster_binding_idx: u32,
    emissive_r11g11b10f: u32,
    flags_lod: u32,
};

struct LightFieldKan2KiB {
    packed_weights_fp16: array<u32, 512>,
};

struct FarCanopyAggregate64 {
    center_extent: vec4<f32>,
    albedo_r11g11b10f: u32,
    emissive_r11g11b10f: u32,
    normal_oct: u32,
    height_lai_fp16: u32,
    pbr_u8x4: u32,
    species_lod_count: u32,
    kan_mix_weights_u8: vec2<u32>,
    child_start: u32,
    child_count: u32,
    causal_cluster_idx: u32,
    density_opacity_fp16: u32,
};

fn decode_quat_spz_10_10_10_2(packed: u32) -> vec4<f32> {
    let inv_scale = 0.70710678 / 511.0;
    let a = f32(i32(packed & 0x3FFu) - 511) * inv_scale;
    let b = f32(i32((packed >> 10u) & 0x3FFu) - 511) * inv_scale;
    let c = f32(i32((packed >> 20u) & 0x3FFu) - 511) * inv_scale;
    let largest = (packed >> 30u) & 3u;
    let rec = sqrt(max(1.0 - (a * a + b * b + c * c), 0.0));
    switch largest {
        case 0u: { return normalize(vec4<f32>(rec, a, b, c)); }
        case 1u: { return normalize(vec4<f32>(a, rec, b, c)); }
        case 2u: { return normalize(vec4<f32>(a, b, rec, c)); }
        default: { return normalize(vec4<f32>(a, b, c, rec)); }
    }
}

fn rotate_vec_conj_quat(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qc = vec3<f32>(-q.x, -q.y, -q.z);
    let t = 2.0 * cross(qc, v);
    return v + q.w * t + cross(qc, t);
}

fn decode_uf(bits: u32, mant_bits: u32) -> f32 {
    let mant_mask = (1u << mant_bits) - 1u;
    let exp = (bits >> mant_bits) & 0x1Fu;
    let mant = bits & mant_mask;
    if (exp == 0u) {
        return f32(mant) * exp2(-14.0 - f32(mant_bits));
    }
    if (exp == 31u) {
        return 65024.0;
    }
    let f32_bits = ((exp + 112u) << 23u) | (mant << (23u - mant_bits));
    return bitcast<f32>(f32_bits);
}

fn unpack_r11g11b10f(packed: u32) -> vec3<f32> {
    return vec3<f32>(
        decode_uf(packed & 0x7FFu, 6u),
        decode_uf((packed >> 11u) & 0x7FFu, 6u),
        decode_uf((packed >> 22u) & 0x3FFu, 5u),
    );
}

fn r2_blue_noise(px: vec2<u32>) -> f32 {
    return fract(f32(px.x) * 0.7548777 + f32(px.y) * 0.5698403);
}

fn blue_noise_lod_transition(px: vec2<u32>, dist_m: f32, start_m: f32, end_m: f32) -> bool {
    let t = clamp((dist_m - start_m) / max(end_m - start_m, 1e-3), 0.0, 1.0);
    return t > r2_blue_noise(px);
}

fn intersect_relightable_splat(ro: vec3<f32>, rd: vec3<f32>, s: RelightableFloraSplat48) -> vec2<f32> {
    let sxy = unpack2x16float(s.scale_opacity_fp16.x);
    let szd = unpack2x16float(s.scale_opacity_fp16.y);
    if (szd.y < 0.01) {
        return vec2<f32>(-1.0, 0.0);
    }
    let center = vec3<f32>(s.px, s.py, s.pz);
    let q = decode_quat_spz_10_10_10_2(s.quat_spz);
    let inv_scale = 1.0 / max(vec3<f32>(sxy.x, sxy.y, szd.x), vec3<f32>(1e-3));
    let o_local = rotate_vec_conj_quat(q, ro - center) * inv_scale;
    let d_local = rotate_vec_conj_quat(q, rd) * inv_scale;
    let dd = dot(d_local, d_local);
    if (dd < 1e-8) {
        return vec2<f32>(-1.0, 0.0);
    }
    let t_star = -dot(o_local, d_local) / dd;
    if (t_star <= 0.0) {
        return vec2<f32>(-1.0, 0.0);
    }
    let closest = o_local + d_local * t_star;
    let dist_sq = dot(closest, closest);
    if (dist_sq > 9.0) {
        return vec2<f32>(-1.0, 0.0);
    }
    let alpha = szd.y * exp(-0.5 * dist_sq);
    return vec2<f32>(t_star, alpha);
}

fn relight_flora_splat(
    s: RelightableFloraSplat48,
    view_dir: vec3<f32>,
    light_dir: vec3<f32>,
    light_col: vec3<f32>,
    sky_col: vec3<f32>,
    wetness_in: f32,
) -> vec3<f32> {
    let v = normalize(view_dir);
    let l = normalize(light_dir);
    let n = oct_decode(s.normal_oct);
    let albedo = unpack_r11g11b10f(s.albedo_r11g11b10f);
    let pbr = unpack4x8unorm(s.pbr_u8x4);
    let wet = clamp(wetness_in, 0.0, 1.0);
    let base = albedo * (1.0 - wet * pbr.z * 0.45);
    let rough = clamp(pbr.x * (1.0 - 0.65 * wet), 0.06, 1.0);
    let ndl = dot(n, l);
    let diff = max(ndl, 0.0);
    let back_trans = (max(-ndl, 0.0) * 0.5 + pow(max(dot(-v, l), 0.0), 4.0) * 0.8) * pbr.y;
    let h = normalize(v + l);
    let spec_pow = min(2.0 / (rough * rough), 256.0);
    let spec = pow(max(dot(n, h), 0.0), spec_pow) * (0.04 + 0.22 * wet) * diff;
    let trans_tint = base * vec3<f32>(1.5, 1.85, 0.85);
    let direct = (base * diff + trans_tint * back_trans) * light_col + light_col * spec;
    let amb = base * sky_col * pbr.w * 0.75 + trans_tint * sky_col * pbr.y * pbr.w * 0.3;
    return direct + amb + unpack_r11g11b10f(s.emissive_r11g11b10f);
}

fn eval_light_field_kan_2kib(
    tbl: LightFieldKan2KiB,
    view_dir: vec3<f32>,
    light_dir: vec3<f32>,
    local_uv: vec2<f32>,
    season_phase: f32,
) -> vec4<f32> {
    let w0 = unpack2x16float(tbl.packed_weights_fp16[0]);
    let w1 = unpack2x16float(tbl.packed_weights_fp16[1]);
    let w2 = unpack2x16float(tbl.packed_weights_fp16[2]);
    let w3 = unpack2x16float(tbl.packed_weights_fp16[3]);
    let w4 = unpack2x16float(tbl.packed_weights_fp16[4]);
    let w5 = unpack2x16float(tbl.packed_weights_fp16[5]);
    let w6 = unpack2x16float(tbl.packed_weights_fp16[6]);
    let w7 = unpack2x16float(tbl.packed_weights_fp16[7]);

    let d = normalize(view_dir);
    let l = normalize(light_dir);
    let x = clamp(d.y, -1.0, 1.0);
    let t1 = x;
    let t2 = 2.0 * x * x - 1.0;
    let t3 = 4.0 * x * x * x - 3.0 * x;
    let mod_val = max(1.0 + w2.x * t1 + w2.y * t2 + w3.x * t3, 0.1);
    let ndl = clamp(dot(d, l) * 0.5 + 0.5, 0.0, 1.0);
    let back_scatter = pow(max(-dot(d, l), 0.0), 3.0) * w7.x * 0.6;
    let radial = length(local_uv - vec2<f32>(0.5)) * 2.0;
    let alpha = clamp(w1.y * max(1.0 - radial * radial, 0.0), 0.0, 1.0);

    let ei = min(u32(round(clamp(d.y, 0.0, 1.0) * 7.0)), 7u);
    let si = min(u32(round(ndl * 7.0)), 7u);
    let cell = min(ei * 8u + si, 62u);
    let dir_w = unpack2x16float(tbl.packed_weights_fp16[8u + cell * 8u]);

    let ph = fract(season_phase);
    let spring_w = select(0.0, clamp(1.0 - ph / 0.25, 0.0, 1.0), ph < 0.25);
    let autumn_w = select(0.0, clamp((ph - 0.35) / 0.25, 0.0, 1.0) * (1.0 - clamp((ph - 0.65) / 0.15, 0.0, 1.0)), w7.y < 0.5 && ph > 0.35 && ph < 0.80);
    var base = mix(vec3<f32>(w0.x, w0.y, w1.x), vec3<f32>(w4.x, w4.y, w5.x), spring_w);
    base = mix(base, vec3<f32>(w5.y, w6.x, w6.y), autumn_w);
    let scale = mod_val * max(dir_w.x, 0.4) * (0.45 + 0.55 * ndl + w3.y * (1.0 - ndl) + back_scatter);
    return vec4<f32>(clamp(base * scale, vec3<f32>(0.0), vec3<f32>(4.0)), alpha);
}
