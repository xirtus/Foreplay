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
    shadow_dir: vec4<f32>,   // direction a shadow / bake view looks from (toward viewer)
    relief: vec4<f32>,       // parallax depth in uv units: ground, bark, rock, litter (0 = flat)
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
        n.x = (1.0 - abs(n.z)) * sign(ox);
        n.z = (1.0 - abs(ox)) * sign(n.z);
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

// Wind sway in world space for a point `h01` up a tree of height `ht`.
fn wind_offset(h01: f32, flex: f32, phase: f32, tree_phase: f32, ht: f32, t: f32) -> vec3<f32> {
    let w = frame.wind;
    let dir = vec3<f32>(w.x, 0.0, w.y);
    let perp = vec3<f32>(-w.y, 0.0, w.x);
    let gust = 0.65 + 0.35 * sin(t * 0.37 + tree_phase * 3.0) * sin(t * 0.13 + tree_phase);
    let s = w.z * gust;
    let trunk = dir * (s * 0.010 * ht) * h01 * h01 * (0.75 + 0.25 * sin(t * 0.9 + tree_phase * 6.28));
    let branch = (dir * 0.6 * sin(t * 1.7 + phase * 6.28 + tree_phase) + perp * 0.4 * sin(t * 2.3 + phase * 9.0)
        + vec3<f32>(0.0, 0.35, 0.0) * sin(t * 2.0 + phase * 4.0)) * (s * 0.045 * flex * flex * min(ht, 25.0) * 0.08);
    return trunk + branch;
}

fn tree_rot(yaw: f32, p: vec3<f32>) -> vec3<f32> {
    let c = cos(yaw);
    let s = sin(yaw);
    return vec3<f32>(c * p.x - s * p.z, p.y, s * p.x + c * p.z);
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
        let turn = clamp(frame.season.z * 1.25 + (t.hue - 0.5) * 0.5 + (tint - 0.5) * 0.45 + a.autumn_shift, 0.0, 1.0);
        let mid = mix(a.col_summer.rgb, vec3<f32>(0.32, 0.30, 0.04), 0.6);
        c = mix(c, mix(mid, a.col_autumn.rgb, smoothstep(0.3, 1.0, turn)), smoothstep(0.0, 0.6, turn));
        // brown, curled leaves at the very end
        c = mix(c, vec3<f32>(0.16, 0.08, 0.03), smoothstep(0.85, 1.0, turn) * 0.6);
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

fn apply_fog(c: vec3<f32>, wp: vec3<f32>) -> vec3<f32> {
    let d = distance(wp, frame.cam_pos.xyz);
    let v = normalize(wp - frame.cam_pos.xyz);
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
            let w = pow(sin(PI * pow(v, 0.85)), 0.75) * (1.0 - 0.15 * v);
            return u - w * (1.0 + 0.03 * sin(v * 70.0));
        }
        case 1u: { // oak: rounded lobes
            let lobes = 0.62 + 0.38 * abs(sin(v * PI * 4.5 + 0.6));
            let w = pow(sin(PI * min(v * 1.05, 1.0)), 0.6) * lobes;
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
            let w = pow(sin(PI * pow(v, 0.65)), 0.9) * (1.0 + 0.07 * abs(sin(v * 55.0)));
            return u - w;
        }
        case 4u: { // spruce shoot: stem with angled needles both sides
            let env = (1.0 - pow(v, 3.0) * 0.6) * smoothstep(0.0, 0.08, v);
            if (u > env) {
                return u - env;
            }
            let k = fract(v * 26.0 - u * 1.6);
            let needle = abs(k - 0.5) - 0.17;
            return min(needle * 0.6, u - 0.05);
        }
        case 5u: { // pine tuft: a fan of long needles from the base
            let ang = atan2(uv.x * 0.6, v + 0.05);
            if (abs(ang) > 0.55 || v > 0.98) {
                return 0.1;
            }
            let k = fract(ang * 7.0 + 0.5);
            return (abs(k - 0.5) - 0.13) * (v + 0.15) * 0.8;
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
            let w = 0.9 * pow(1.0 - v, 0.8) * smoothstep(0.0, 0.03, v + 0.02);
            return u - w;
        }
        case 9u: { // whole fern frond: lance-shaped, pinnae along a rachis
            let env = pow(sin(PI * pow(v, 0.75)), 0.7) * (1.0 - 0.35 * v);
            if (u > env) {
                return u - env;
            }
            let k = fract(v * 20.0 - u * 0.9);
            let leaflet = abs(k - 0.5) - 0.40 * (1.0 - 0.5 * u / max(env, 0.05));
            return min(leaflet * 0.35, u - 0.025);
        }
        default: { // hazel: round, toothed
            let w = pow(sin(PI * pow(v, 0.8)), 0.55) * (1.0 - 0.25 * v * v) * (1.0 + 0.04 * sin(v * 60.0));
            return u - w;
        }
    }
}
