// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Persona face shading library: a line-for-line WGSL port of the CPU
// reference in foreplay-persona (face_detail.rs, skin_shading.rs,
// scalp_hair.rs::shade_hair, mouth.rs::mouth_depth). The parity test
// (tests/gpu_parity.rs) runs these on the GPU and checks them against the
// CPU functions, so keep both sides in step when either changes.
//
// Units: rest positions `p` in cm on the MHR mean head, world positions in
// metres. Shadow visibility comes from the renderer per light
// (`vis_sharp`, `vis_wide`), as SkinLight::visibility gives it on the CPU.
//
// No entry points here: renderers concatenate this file in front of their
// own vertex/fragment/compute stages.

const PI: f32 = 3.14159265358979;
const TAU: f32 = 6.28318530717959;
const MAX_LIGHTS: u32 = 4u;

struct Region {
    lips: f32,
    lids: f32,
    nose: f32,
    cheeks: f32,
    forehead: f32,
    beard: f32,
    ears: f32,
    face: f32,
}

struct SkinLook {
    age_years: f32,
    sex_spectrum: f32,
    melanin: f32,
    seed: u32,
    freckles: f32,
    smile: f32,
    brow_raise: f32,
    frown: f32,
    squint: f32,
    flush: f32,
    lip_colour: f32,
    bare: f32,
    eye_shade: f32,
    uneven: f32,
}

struct Light {
    // Unit vector from the surface toward the light.
    dir: vec3<f32>,
    vis_sharp: f32,
    colour: vec3<f32>,
    vis_wide: f32,
}

struct Lights {
    l: array<Light, 4>,
    count: u32,
}

// ---------------------------------------------------------------- helpers

// Rust's f32::round (half away from zero); WGSL round() is half-to-even.
fn rround(x: f32) -> f32 {
    return sign(x) * floor(abs(x) + 0.5);
}

// Rust's f32::signum (+0 -> +1).
fn sgn(x: f32) -> f32 {
    return select(-1.0, 1.0, x >= 0.0);
}

fn smoothstep_r(e0: f32, e1: f32, x: f32) -> f32 {
    // Same as the CPU helper, which allows e0 > e1 (a falling edge).
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn norm_or(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1e-30) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn rotl(x: u32, n: u32) -> u32 {
    return (x << n) | (x >> (32u - n));
}

fn hash3(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    var h = seed
        ^ (bitcast<u32>(x) * 0x8da6b343u)
        ^ (bitcast<u32>(y) * 0xd8163841u)
        ^ (bitcast<u32>(z) * 0xcb1ab31fu);
    h = h ^ (h >> 15u);
    h = h * 0x2c1b3c6du;
    h = h ^ (h >> 12u);
    h = h * 0x297a2d39u;
    h = h ^ (h >> 15u);
    return h;
}

fn u01(h: u32) -> f32 {
    return f32(h >> 8u) / 16777216.0;
}

fn fade(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn value_noise(p: vec3<f32>, seed: u32) -> f32 {
    let i = floor(p);
    let f = p - i;
    let c = vec3<i32>(i);
    let u = vec3<f32>(fade(f.x), fade(f.y), fade(f.z));
    var acc = 0.0;
    for (var dz = 0; dz < 2; dz++) {
        for (var dy = 0; dy < 2; dy++) {
            for (var dx = 0; dx < 2; dx++) {
                let w = select(1.0 - u.x, u.x, dx == 1)
                    * select(1.0 - u.y, u.y, dy == 1)
                    * select(1.0 - u.z, u.z, dz == 1);
                acc += w * u01(hash3(c.x + dx, c.y + dy, c.z + dz, seed));
            }
        }
    }
    return acc * 2.0 - 1.0;
}

fn fbm(p: vec3<f32>, octaves: u32, seed: u32) -> f32 {
    var a = 0.5;
    var f = 1.0;
    var s = 0.0;
    var norm = 0.0;
    for (var o = 0u; o < octaves; o++) {
        s += a * value_noise(p * f, seed + o * 7919u);
        norm += a;
        a *= 0.5;
        f *= 2.03;
    }
    return s / norm;
}

fn worley_offset(h: u32) -> vec3<f32> {
    return vec3<f32>(u01(h), u01(rotl(h, 11u) ^ 0x5bd1e995u), u01(rotl(h, 22u) ^ 0x1b873593u));
}

// (F1 distance, feature id) in cell units.
fn worley(p: vec3<f32>, seed: u32) -> vec2<f32> {
    let c = vec3<i32>(floor(p));
    var best = 3.4e38;
    var id = 0.0;
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let h = hash3(c.x + dx, c.y + dy, c.z + dz, seed);
                let q = vec3<f32>(f32(c.x + dx), f32(c.y + dy), f32(c.z + dz)) + worley_offset(h);
                let d = dot(q - p, q - p);
                if (d < best) {
                    best = d;
                    id = u01(rotl(h, 5u));
                }
            }
        }
    }
    return vec2<f32>(sqrt(best), id);
}

// (F1, F2) in cell units.
fn worley2(p: vec3<f32>, seed: u32) -> vec2<f32> {
    let c = vec3<i32>(floor(p));
    var f1 = 3.4e38;
    var f2 = 3.4e38;
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let h = hash3(c.x + dx, c.y + dy, c.z + dz, seed);
                let q = vec3<f32>(f32(c.x + dx), f32(c.y + dy), f32(c.z + dz)) + worley_offset(h);
                let d = dot(q - p, q - p);
                if (d < f1) {
                    f2 = f1;
                    f1 = d;
                } else if (d < f2) {
                    f2 = d;
                }
            }
        }
    }
    return vec2<f32>(sqrt(f1), sqrt(f2));
}

// ---------------------------------------------------------------- skin

fn chromophore_albedo(melanin: f32, blood: f32) -> vec3<f32> {
    let base = vec3<f32>(0.95, 0.75, 0.66);
    let mel = vec3<f32>(1.6, 1.95, 2.5) * max(melanin, 0.0);
    let hb = vec3<f32>(0.02, 0.35, 0.3) * max(blood, 0.0);
    return base * exp(-(mel + hb));
}

fn melanin_from_complexion(c: f32) -> f32 {
    return 0.08 + 1.2 * pow(clamp(c, 0.0, 1.0), 1.2);
}

// Default landmarks (FaceLandmarks::default), cm.
const OUTER_CANTHUS_L: vec3<f32> = vec3<f32>(4.62, 162.1, 11.2);
const OUTER_CANTHUS_R: vec3<f32> = vec3<f32>(-4.62, 162.1, 11.2);
const EYE_CENTRE_L: vec3<f32> = vec3<f32>(3.3, 162.2, 12.0);
const EYE_CENTRE_R: vec3<f32> = vec3<f32>(-3.3, 162.2, 12.0);

fn crows_feet(p: vec3<f32>, c: vec3<f32>, squint: f32, depth: f32, seed: u32) -> f32 {
    let d = vec2<f32>(p.x - c.x, p.y - c.y);
    let dist = length(d);
    if (dist < 2.4 && (p.x - c.x) * sgn(c.x) > -0.2) {
        let ang = atan2(d.y, d.x * sgn(c.x));
        let t = ang / 0.16 + fbm(p * 1.5, 2u, seed ^ 41u) * 0.8;
        let line = smoothstep_r(0.75 - 0.1 * squint, 1.0, 1.0 - abs(2.0 * (t - rround(t))));
        let fall = smoothstep_r(2.2 + 0.2 * squint, 0.6, dist) * smoothstep_r(0.15, 0.5, dist);
        return line * fall * depth;
    }
    return 0.0;
}

fn under_eye(p: vec3<f32>, c: vec3<f32>, depth: f32) -> f32 {
    let dy = c.y - 0.75 - p.y;
    let dx = abs(p.x - c.x);
    if (dy > -0.3 && dy < 1.0 && dx < 1.5) {
        let t = (dy + 0.1 * pow(dx * 1.7, 2.0)) / 0.22;
        let line = smoothstep_r(0.8, 1.0, 1.0 - abs(2.0 * (t - rround(t))));
        return line * smoothstep_r(1.5, 0.6, dx) * smoothstep_r(1.0, 0.2, dy) * depth;
    }
    return 0.0;
}

const OLD_LINES = array<vec4<f32>, 9>(
    vec4<f32>(1.95, 159.2, 2.95, 155.2),
    vec4<f32>(2.75, 154.9, 3.15, 152.5),
    vec4<f32>(2.0, 161.05, 4.5, 161.2),
    vec4<f32>(2.0, 160.7, 4.1, 159.3),
    vec4<f32>(4.25, 159.2, 4.7, 155.4),
    vec4<f32>(5.2, 158.8, 5.35, 154.6),
    vec4<f32>(0.5, 163.5, 0.72, 165.9),
    vec4<f32>(1.05, 164.3, 1.3, 165.8),
    vec4<f32>(3.45, 154.2, 3.8, 151.8),
);
// Bow, half width (cm), depth (mm).
const OLD_SHAPE = array<vec3<f32>, 9>(
    vec3<f32>(0.18, 0.17, 0.75),
    vec3<f32>(0.1, 0.14, 0.42),
    vec3<f32>(-0.62, 0.12, 0.42),
    vec3<f32>(-0.25, 0.2, 0.3),
    vec3<f32>(0.25, 0.16, 0.16),
    vec3<f32>(0.3, 0.16, 0.13),
    vec3<f32>(0.06, 0.2, 0.34),
    vec3<f32>(0.08, 0.18, 0.14),
    vec3<f32>(0.12, 0.17, 0.25),
);

// Folds and wrinkles of an old face: height (mm), light lost.
fn old_age(p: vec3<f32>, r: Region, seed: u32) -> vec2<f32> {
    if (p.z < 3.0 || p.y < 150.0) {
        return vec2<f32>(0.0);
    }
    let q = vec2<f32>(
        abs(p.x) + 0.22 * fbm(p * 0.55, 2u, seed ^ 0x61u),
        p.y + 0.22 * fbm(p * 0.6 + vec3<f32>(7.0), 2u, seed ^ 0x62u),
    );
    let uneven = 0.75 + 0.75 * fbm(p * 0.9, 2u, seed ^ 0x68u);
    var h = 0.0;
    var dark = 0.0;
    var lines = OLD_LINES;
    var shapes = OLD_SHAPE;
    for (var i = 0; i < 9; i++) {
        let l = lines[i];
        // Soft enough to read as skin, not as a drawn line.
        let s = shapes[i] * vec3<f32>(1.0, 1.3, 0.7);
        let len = length(l.zw - l.xy);
        let e = (l.zw - l.xy) / len;
        let dq = q - l.xy;
        let t = dot(dq, e) / len;
        if (t < -0.15 || t > 1.15) {
            continue;
        }
        let d = -dq.x * e.y + dq.y * e.x - s.x * 4.0 * t * (1.0 - t);
        let ends = smoothstep_r(-0.15, 0.2, t) * smoothstep_r(1.15, 0.75, t);
        let groove = exp(-(d / s.y) * (d / s.y)) * ends * uneven;
        let m = (d - 2.4 * s.y) / (1.9 * s.y);
        h += s.z * (0.3 * exp(-m * m) * ends - groove);
        dark = max(dark, groove * s.z);
    }
    if (r.forehead > 0.01) {
        let y = p.y + 0.7 * fbm(vec3<f32>(p.x * 0.4, p.y * 0.35, 0.0), 2u, seed ^ 0x63u);
        let t = (y - 165.2) / 0.85;
        let k = rround(t);
        let d = (t - k) / 0.23;
        let broken = smoothstep_r(-0.15, 0.4, fbm(vec3<f32>(p.x * 0.45, k * 3.0, 0.0), 2u, seed ^ 0x64u));
        let line = exp(-d * d) * broken * uneven * r.forehead;
        h -= 0.3 * line;
        dark = max(dark, 0.18 * line);
    }
    let lip = smoothstep_r(156.2, 156.6, p.y) * smoothstep_r(158.0, 157.2, p.y)
        + smoothstep_r(154.6, 154.2, p.y) * smoothstep_r(153.0, 153.7, p.y);
    if (lip > 0.01 && q.x < 2.6) {
        let t = p.x / 0.33 + 0.9 * fbm(p * 1.1, 2u, seed ^ 0x65u);
        let d = (t - rround(t)) / 0.2;
        h -= 0.22 * exp(-d * d) * lip * smoothstep_r(2.6, 1.8, q.x);
    }
    let wz = p.z * 0.7;
    let a = value_noise(vec3<f32>(p.x * 3.2 + p.y * 2.2, p.y * 11.0 - p.x * 8.0, wz * 3.0), seed ^ 0x66u);
    let b = value_noise(vec3<f32>(p.x * 9.0 + p.y * 7.0, p.y * 2.4 - p.x * 1.6, wz * 3.0), seed ^ 0x67u);
    let fine = smoothstep_r(0.16, 0.0, abs(a)) + smoothstep_r(0.16, 0.0, abs(b));
    h -= 0.13 * fine * (0.5 + 0.8 * r.cheeks + 0.4 * r.lids);
    return vec2<f32>(h, dark) * (1.0 - r.lips) * min(r.face, 1.0);
}

fn old_age_amount(look: SkinLook) -> f32 {
    return smoothstep_r(0.45, 1.0, clamp((look.age_years - 20.0) / 50.0, 0.0, 1.2));
}

// Skin micro relief height in millimetres at rest point p (cm).
fn skin_height(p: vec3<f32>, r: Region, look: SkinLook) -> f32 {
    let age = clamp((look.age_years - 20.0) / 50.0, 0.0, 1.2);
    let face = max(r.face, r.ears * 0.5);
    var h = 0.0;

    let pore_amt = face
        * (0.55 + 0.9 * r.nose + 0.55 * r.cheeks + 0.25 * r.forehead)
        * (1.0 - r.lips)
        * (1.0 - 0.8 * r.lids)
        * (0.85 + 0.35 * look.sex_spectrum + 0.3 * age);
    if (pore_amt > 0.01) {
        let cell = 0.055 - 0.013 * r.nose;
        let w = worley(p / cell, look.seed ^ 0x9071u);
        let rad = 0.18 + 0.16 * w.y + 0.1 * r.nose;
        let pit = smoothstep_r(rad, rad * 0.25, w.x);
        h -= pit * (0.1 - 0.03 * r.nose) * pore_amt;
        h += smoothstep_r(rad * 1.9, rad, w.x) * (1.0 - pit) * 0.006 * pore_amt;
    }

    if (face > 0.01) {
        let soft = face * (1.0 - r.lips) * (1.0 - 0.6 * r.lids) * (1.0 - 0.7 * r.nose);
        h += fbm(p * 4.2, 3u, look.seed ^ 0x6b1du) * 0.045 * soft * (1.0 + 0.6 * age);
    }

    let micro = face * (1.0 - 0.7 * r.lips) * (1.0 - 0.8 * r.nose);
    if (micro > 0.01) {
        let a = worley2(p / 0.035, look.seed ^ 0x3c3cu);
        let edge = smoothstep_r(0.12, 0.0, a.y - a.x);
        let b = worley2(p / 0.012, look.seed ^ 0x4d4du);
        let fine = smoothstep_r(0.1, 0.0, b.y - b.x);
        h -= (edge * 0.02 * (1.0 + 0.8 * r.lids) + fine * 0.004) * micro * (1.0 + 0.8 * age);
        if (r.lids > 0.01) {
            let c = worley2(p * vec3<f32>(0.8, 1.25, 1.0) / 0.075, look.seed ^ 0x5e5eu);
            h -= smoothstep_r(0.22, 0.0, c.y - c.x) * 0.04 * r.lids * micro;
        }
    }

    if (r.lips > 0.01) {
        let w = p.x + fbm(p * 2.5, 2u, look.seed ^ 21u) * 0.06;
        let t = w / 0.085;
        let line = smoothstep_r(0.7, 1.0, 1.0 - abs(2.0 * (t - rround(t))));
        h -= line * 0.011 * r.lips;
        h += fbm(p * 18.0, 2u, look.seed ^ 22u) * 0.006 * r.lips;
    }

    if (face <= 0.0) {
        return h;
    }
    let h_before_lines = h;
    let old = old_age_amount(look);
    if (old > 0.0) {
        h += old * old_age(p, r, look.seed).x;
    }
    let raise = clamp(look.brow_raise, 0.0, 1.0);
    let smile = clamp(look.smile, 0.0, 1.0);
    let squint = max(clamp(look.squint, 0.0, 1.0), 0.6 * smile);
    let frown = clamp(look.frown, 0.0, 1.0);
    // Lines set in slowly, then fast: faint at 30, up to half a millimetre at 75.
    let set_in = age * (1.0 + 3.2 * age * age);
    let fh_depth = 0.09 * set_in * (1.0 - old) + raise * (0.05 + 0.1 * age);
    if (r.forehead > 0.01 && fh_depth > 0.002) {
        let y = p.y + fbm(vec3<f32>(p.x * 0.35, 0.0, 0.0), 2u, look.seed ^ 31u) * 0.35;
        let t = (y - 165.0) / 0.95;
        let line = smoothstep_r(0.82 - 0.12 * raise, 1.0, 1.0 - abs(2.0 * (t - rround(t))));
        let broken = smoothstep_r(
            -0.2 - 0.5 * raise,
            0.4,
            fbm(vec3<f32>(p.x * 0.9, rround(t), 0.0), 2u, look.seed ^ 32u),
        );
        h -= line * broken * r.forehead * fh_depth;
    }
    let gl_depth = frown * (0.06 + 0.08 * age) + 0.025 * set_in * (1.0 - old);
    if (gl_depth > 0.002 && p.z > 11.0 && p.y > 163.4 && p.y < 167.0 && abs(p.x) < 1.6) {
        let x = abs(p.x) + fbm(vec3<f32>(0.0, p.y * 0.8, 0.0), 2u, look.seed ^ 35u) * 0.08;
        let line = smoothstep_r(0.16, 0.0, abs(x - 0.55)) + 0.5 * smoothstep_r(0.12, 0.0, abs(x - 0.95));
        let span = smoothstep_r(163.4, 164.2, p.y) * smoothstep_r(167.0, 165.6, p.y);
        h -= line * span * gl_depth;
    }
    let cf_depth = 0.07 * set_in + squint * (0.04 + 0.08 * age);
    if (cf_depth > 0.002) {
        h -= crows_feet(p, OUTER_CANTHUS_L, squint, cf_depth, look.seed);
        h -= crows_feet(p, OUTER_CANTHUS_R, squint, cf_depth, look.seed);
    }
    let ue_depth = 0.045 * set_in + squint * (0.03 + 0.05 * age);
    if (ue_depth > 0.002) {
        h -= under_eye(p, EYE_CENTRE_L, ue_depth);
        h -= under_eye(p, EYE_CENTRE_R, ue_depth);
    }
    let nl_depth = smile * 0.08 + 0.06 * set_in;
    if (nl_depth > 0.002 && p.z > 9.5 && p.y > 153.8 && p.y < 159.6) {
        let ax = abs(p.x);
        let u = clamp((159.2 - p.y) / 4.6, 0.0, 1.0);
        let line_x = 1.95 + 0.9 * u + 0.35 * u * u;
        let d = ax - line_x;
        let span = smoothstep_r(159.6, 158.9, p.y) * smoothstep_r(154.4, 155.8, p.y);
        let groove = exp(-pow(d / (0.11 + 0.08 * age), 2.0));
        let mound = exp(-pow((d - 0.35) / 0.3, 2.0));
        h -= groove * span * nl_depth;
        h += mound * span * nl_depth * 0.35;
    }
    return h_before_lines + (h - h_before_lines) * min(face, 1.0);
}

// Detail normal: perturbs n with the relief around rest point p; w1/w2 are
// tangent directions (shared by the rest and world frames).
fn detail_normal(n: vec3<f32>, p: vec3<f32>, w1: vec3<f32>, w2: vec3<f32>, r: Region, look: SkinLook) -> vec3<f32> {
    let e = 0.006;
    let h0 = skin_height(p, r, look);
    let h1 = skin_height(p + w1 * e, r, look);
    let h2 = skin_height(p + w2 * e, r, look);
    let s1 = (h1 - h0) / (e * 10.0);
    let s2 = (h2 - h0) / (e * 10.0);
    return norm_or(n - w1 * s1 - w2 * s2, n);
}

fn skin_cavity(p: vec3<f32>, r: Region, look: SkinLook) -> f32 {
    let amt = r.face
        * (0.55 + 0.9 * r.nose + 0.55 * r.cheeks + 0.25 * r.forehead)
        * (1.0 - r.lips)
        * (1.0 - 0.8 * r.lids);
    let old = old_age_amount(look);
    var folds = 0.0;
    if (old > 0.0) {
        folds = 0.55 * old * min(old_age(p, r, look.seed).y, 1.0);
    }
    if (amt < 0.01) {
        return folds;
    }
    let cell = 0.055 - 0.013 * r.nose;
    let w = worley(p / cell, look.seed ^ 0x9071u);
    let rad = 0.18 + 0.16 * w.y + 0.1 * r.nose;
    return max(smoothstep_r(rad, rad * 0.25, w.x) * (0.2 + 0.1 * r.nose) * min(amt, 1.5), folds);
}

fn skin_roughness(r: Region, look: SkinLook) -> f32 {
    let t_zone = min(r.forehead * 0.8 + r.nose, 1.0);
    let dry = 0.12 * clamp((look.age_years - 20.0) / 50.0, 0.0, 1.2) * (1.0 - r.lids) * (1.0 - r.lips);
    return 0.4 + dry - 0.14 * t_zone - 0.11 * r.nose - 0.17 * r.lids - 0.2 * r.lips;
}

fn face_spot(q: vec3<f32>, x: f32, y: f32, rx: f32, ry: f32) -> f32 {
    let d = vec2<f32>((q.x - x) / rx, (q.y - y) / ry);
    return exp(-dot(d, d));
}

fn face_tint(to: vec3<f32>, w: f32) -> vec3<f32> {
    return mix(vec3<f32>(1.0), to, clamp(w, 0.0, 1.0));
}

// face_detail::face_colour_map.
fn face_colour_map(p: vec3<f32>, seed: u32, bare: f32) -> vec3<f32> {
    let q = vec3<f32>(abs(p.x), p.y, p.z);
    let ry = select(1.55, 1.7, q.y > 162.35);
    let ex = (q.x - 3.35) / 2.35;
    let ey = (q.y - 162.35) / ry;
    var c = face_tint(mix(vec3<f32>(0.56, 0.42, 0.5), vec3<f32>(0.86, 0.76, 0.76), bare), smoothstep_r(1.0, 0.12, ex * ex + ey * ey));
    c *= face_tint(vec3<f32>(0.5, 0.47, 0.46), face_spot(q, 1.55, 163.2, 0.7, 1.1));
    let patchy = 0.8 + 0.4 * value_noise(p * 1.7, seed ^ 0xc0u);
    c *= face_tint(vec3<f32>(0.94, 0.66, 0.66), patchy * face_spot(q, 0.0, 161.1, 0.7, 1.6));
    c *= vec3<f32>(1.0) + vec3<f32>(0.12, 0.04, 0.09) * face_spot(q, 0.0, 159.3, 0.8, 0.7);
    c *= face_tint(vec3<f32>(0.66, 0.5, 0.5), face_spot(q, 1.95, 158.6, 0.3, 0.7));
    c *= face_tint(vec3<f32>(0.6, 0.54, 0.52), face_spot(q, 2.75, 155.42, 0.5, 0.26));
    c *= face_tint(vec3<f32>(0.8, 0.83, 0.8), face_spot(q, 0.0, 154.2, 1.5, 0.5));
    c *= face_tint(vec3<f32>(0.96, 0.99, 0.96), face_spot(q, 0.0, 155.6, 3.0, 1.9));
    let blotch = 0.5 + 0.5 * fbm(p * 1.4 + vec3<f32>(4.0), 3u, seed ^ 0xf1u);
    c *= face_tint(vec3<f32>(0.98, 0.82, 0.84), blotch * face_spot(q, 4.6, 159.6, 2.2, 1.9));
    c *= face_tint(vec3<f32>(1.0, 0.9, 0.93), blotch * face_spot(q, 0.0, 152.4, 1.6, 0.9));
    let fine = fbm(p * 4.5, 3u, seed ^ 0xf2u);
    return c * (vec3<f32>(1.0) + vec3<f32>(0.07, 0.13, 0.14) * fine);
}

fn lash_line(x: f32, y: f32) -> f32 {
    let u = clamp((x - 3.25) / 1.4, -1.0, 1.0);
    let edge = 162.06 + 0.69 * (1.0 - u * u);
    return smoothstep_r(edge - 0.1, edge, y) * smoothstep_r(edge + 0.3, edge + 0.1, y);
}

fn eye_shade_map(p: vec3<f32>) -> vec3<f32> {
    let x = abs(p.x);
    let k = (x - 3.35) / 1.75;
    let wide = exp(-k * k * k * k) * smoothstep_r(8.0, 9.5, p.z);
    let lid = wide * smoothstep_r(162.3, 162.7, p.y) * smoothstep_r(163.6, 163.1, p.y);
    let above = wide * smoothstep_r(163.0, 163.45, p.y) * smoothstep_r(165.0, 163.6, p.y);
    let below = wide * smoothstep_r(160.5, 161.6, p.y) * smoothstep_r(162.3, 161.9, p.y);
    let dx = (x - 1.75) / 0.55;
    let dy = (p.y - 162.7) / 0.9;
    let corner = exp(-(dx * dx + dy * dy));
    return mix(vec3<f32>(1.0), vec3<f32>(0.97, 0.79, 0.83), lid)
        * mix(vec3<f32>(1.0), vec3<f32>(0.62, 0.52, 0.59), above)
        * mix(vec3<f32>(1.0), vec3<f32>(0.9, 0.79, 0.81), below)
        * mix(vec3<f32>(1.0), vec3<f32>(0.72, 0.62, 0.62), corner)
        * mix(vec3<f32>(1.0), vec3<f32>(0.42, 0.3, 0.3), 0.8 * wide * lash_line(x, p.y));
}

fn side_strength(x: f32, look: SkinLook) -> vec3<f32> {
    let more = 2.0 * vec3<f32>(
        u01(hash3(1, 0, 0, look.seed ^ 0x51deu)),
        u01(hash3(2, 0, 0, look.seed ^ 0x51deu)),
        u01(hash3(3, 0, 0, look.seed ^ 0x51deu))) - vec3<f32>(1.0);
    return vec3<f32>(1.0) + vec3<f32>(0.09, 0.2, 0.35) * more * (look.uneven * x / sqrt(x * x + 1.0));
}

fn skin_albedo(p: vec3<f32>, r: Region, look: SkinLook) -> vec3<f32> {
    let m = clamp(look.melanin, 0.0, 1.0);
    var mel = melanin_from_complexion(m) * (1.0
        + (1.0 - 0.65 * m)
            * (0.09 * fbm(p * 0.9, 3u, look.seed ^ 0x77u)
                + 0.07 * fbm(p * 5.5, 2u, look.seed ^ 0x78u)));
    let sides = side_strength(p.x, look);
    mel *= sides.x;
    var blood = 0.3 + 0.32 * r.cheeks + 0.28 * r.nose + 0.35 * r.ears + 0.12 * r.lids;
    blood += 0.13 * fbm(p * 1.6 + vec3<f32>(3.0), 2u, look.seed ^ 0x79u);
    blood += 0.35 * look.flush;
    mel += 0.04 * r.lids;
    blood += 0.1 * smoothstep_r(0.1, 0.6, fbm(p * 0.45 + vec3<f32>(9.0), 3u, look.seed ^ 0x7au))
        * (r.cheeks + r.nose + 0.4) * r.face;
    if (look.freckles > 0.0 && r.face > 0.0) {
        let sun = (1.2 * r.nose + r.cheeks + 0.25 * r.forehead) * r.face * (1.0 - r.lips) * (1.0 - r.lids);
        let cluster = smoothstep_r(-0.15, 0.45, fbm(p * 0.6 + vec3<f32>(5.0), 2u, look.seed ^ 0xf3edu));
        let zone = min(sun * (0.35 + 0.65 * cluster), 1.2);
        let rag = p + vec3<f32>(0.03 * fbm(p * 14.0, 2u, look.seed ^ 0xf3efu));
        let w = worley(rag / 0.13, look.seed ^ 0xf3ecu);
        let keep = smoothstep_r(1.0 - look.freckles * zone * 1.1, 1.0, w.y);
        let size = 0.22 + 0.3 * fract(w.y * 17.0);
        var spot = smoothstep_r(size, size * 0.2, w.x) * keep * (0.2 + 0.35 * fract(w.y * 7.0));
        let b = worley(rag / 0.31, look.seed ^ 0xf3eeu);
        let keep_b = smoothstep_r(1.0 - look.freckles * (0.15 * r.face + 0.75 * zone), 1.0, b.y);
        let size_b = 0.16 + 0.24 * fract(b.y * 13.0);
        spot += smoothstep_r(size_b, size_b * 0.25, b.x) * keep_b * (0.2 + 0.3 * fract(b.y * 5.0));
        mel += spot;
        blood += 0.6 * spot;
    }
    {
        let w = worley(p / 1.7, look.seed ^ 0x301eu);
        if (w.y > 0.93 && r.lips < 0.1 && r.lids < 0.3 && r.nose < 0.1) {
            mel += smoothstep_r(0.06, 0.025, w.x) * 0.9;
        }
    }
    var c = chromophore_albedo(mel, blood);
    c *= mix(vec3<f32>(1.0), vec3<f32>(0.9, 0.86, 0.92), r.lids * 0.5);
    let old = old_age_amount(look);
    if (old > 0.0) {
        let folds = old * min(old_age(p, r, look.seed).y, 1.0);
        c *= mix(vec3<f32>(1.0), vec3<f32>(0.8, 0.68, 0.64), folds);
    }
    if (look.eye_shade > 0.0) {
        c *= mix(vec3<f32>(1.0), eye_shade_map(p), look.eye_shade * sides.y);
    }
    if (look.flush > 0.0 && r.face > 0.0) {
        let flush = min(look.flush * sides.z, 1.0) * r.face;
        let at = p + 0.25 * look.uneven
            * vec3<f32>(fbm(p * 0.4, 2u, look.seed ^ 0x51dfu), fbm(p * 0.4, 2u, look.seed ^ 0x51e0u), 0.0);
        c *= mix(vec3<f32>(1.0), face_colour_map(at, look.seed, look.bare), flush)
            * mix(vec3<f32>(1.0), vec3<f32>(1.0, 0.92, 1.0), flush);
    }
    let stubble = r.beard * smoothstep_r(0.55, 1.0, look.sex_spectrum);
    if (stubble > 0.0) {
        let dots = smoothstep_r(0.35, 0.1, worley(p / 0.045, look.seed ^ 0xbea7u).x);
        c *= mix(vec3<f32>(1.0), vec3<f32>(0.72, 0.74, 0.8), stubble * (0.55 + 0.45 * dots));
    }
    if (r.lips > 0.0) {
        let lip = chromophore_albedo(mel * 0.85 + 0.15, 1.05) * vec3<f32>(0.78, 0.62, 0.68)
            * mix(vec3<f32>(1.0), vec3<f32>(1.35, 0.4, 0.5), look.lip_colour);
        c = mix(c, lip, r.lips * (1.0 - 0.35 * look.bare));
    }
    c *= 1.0 - skin_cavity(p, r, look);
    return c * (1.0 + fbm(p * 6.0, 2u, look.seed ^ 0x78u) * 0.035);
}

// Head atlas texture coordinate (face_detail::head_atlas_uv); w = 1 when
// inside the atlas, 0 outside.
fn head_atlas_uv(p: vec3<f32>) -> vec3<f32> {
    let a = atan2(p.x, p.z - 2.0) / 2.0;
    let k = 1.5;
    let u = 0.5 + 0.5 * a * (1.0 + k) / (1.0 + k * abs(a));
    let v = (p.y - 147.0) / (174.0 - 147.0);
    let inside = u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0;
    return vec3<f32>(u, v, select(0.0, 1.0, inside));
}

// ---------------------------------------------------------------- lighting

fn studio_sky(n: vec3<f32>) -> vec3<f32> {
    let t = 0.5 + 0.5 * n.y;
    return mix(vec3<f32>(0.16, 0.15, 0.15), vec3<f32>(0.36, 0.38, 0.42), t);
}

fn ggx(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32, f0: f32) -> f32 {
    let h = norm_or(v + l, n);
    let nh = max(dot(n, h), 0.0);
    let nl = max(dot(n, l), 0.0);
    let nv = max(dot(n, v), 1e-3);
    let a = max(rough * rough, 1e-4);
    let a2 = a * a;
    let dd = nh * nh * (a2 - 1.0) + 1.0;
    let d = a2 / (PI * dd * dd);
    let k = a * 0.5;
    let g = (nl / (nl * (1.0 - k) + k)) * (nv / (nv * (1.0 - k) + k));
    let f = f0 + (1.0 - f0) * pow(1.0 - max(dot(v, h), 0.0), 5.0);
    return d * g * f / max(4.0 * nv, 1e-3) * nl;
}

struct SkinPoint {
    n: vec3<f32>,
    roughness: f32,
    nd: vec3<f32>,
    ao: f32,
    albedo: vec3<f32>,
    cavity: f32,
    thin: f32,
}

fn shade_skin(s: SkinPoint, v: vec3<f32>, lights: Lights) -> vec3<f32> {
    let mixw = vec3<f32>(0.35, 0.75, 0.9);
    let wrap = vec3<f32>(0.34, 0.2, 0.15);
    var diffuse = vec3<f32>(0.0);
    var spec_col = vec3<f32>(0.0);
    let gloss = norm_or(mix(s.n, s.nd, 0.6), s.n);
    for (var li = 0u; li < min(lights.count, MAX_LIGHTS); li++) {
        let l = lights.l[li];
        let sn = l.vis_sharp;
        let sw = l.vis_wide;
        let sh = vec3<f32>(sn * 0.25 + sw * 0.75, sn * 0.65 + sw * 0.35, sn * 0.85 + sw * 0.15);
        var e = vec3<f32>(0.0);
        for (var c = 0; c < 3; c++) {
            let nc = norm_or(mix(s.n, s.nd, mixw[c]), s.n);
            e[c] = max((dot(nc, l.dir) + wrap[c]) / (1.0 + wrap[c]), 0.0) * sh[c];
        }
        diffuse += l.colour * e;
        let nl = dot(s.n, l.dir);
        let term = max(max((nl + 0.3) / 1.3, 0.0) - max(nl, 0.0), 0.0) * sw;
        diffuse += l.colour * vec3<f32>(0.12, 0.05, 0.03) * term * select(0.5, 1.0, li == 0u);
        diffuse += l.colour * vec3<f32>(0.45, 0.15, 0.08) * max(-nl, 0.0) * s.thin * sw;
        let lobe = 0.8 * ggx(gloss, v, l.dir, s.roughness, 0.028)
            + 0.5 * ggx(gloss, v, l.dir, s.roughness * 0.55, 0.028);
        spec_col += l.colour * lobe * sn;
    }
    let a = s.ao;
    let ambient = studio_sky(s.n) * vec3<f32>(pow(a, 0.7), a, pow(a, 1.2));
    let dull = 1.0 - min(s.cavity * 4.0, 0.6);
    let fold = vec3<f32>(pow(a, 0.45), pow(a, 0.65), pow(a, 0.7));
    return s.albedo * (diffuse * fold + ambient) + spec_col * sqrt(a) * dull;
}

// ---------------------------------------------------------------- eyes

struct Eye {
    centre: vec3<f32>,
    radius: f32,
    gaze: vec3<f32>,
    iris_radius: f32,
    pupil_radius: f32,
    // 0 brown, 1 hazel, 2 green, 3 blue (IrisColour order).
    iris: u32,
    seed: u32,
    side: f32,
}

struct EyeLids {
    upper: f32,
    lower: f32,
    inner: f32,
    outer: f32,
}

fn iris_colour(rho: f32, theta: f32, iris: u32, seed: u32) -> vec3<f32> {
    var stroma = vec3<f32>(0.12, 0.055, 0.022);
    var inner = vec3<f32>(0.16, 0.08, 0.03);
    var dark = vec3<f32>(0.04, 0.02, 0.01);
    if (iris == 1u) {
        stroma = vec3<f32>(0.075, 0.07, 0.035);
        inner = vec3<f32>(0.2, 0.11, 0.035);
        dark = vec3<f32>(0.03, 0.025, 0.015);
    } else if (iris == 2u) {
        stroma = vec3<f32>(0.12, 0.2, 0.1);
        inner = vec3<f32>(0.3, 0.22, 0.06);
        dark = vec3<f32>(0.04, 0.06, 0.035);
    } else if (iris == 3u) {
        stroma = vec3<f32>(0.1, 0.17, 0.26);
        inner = vec3<f32>(0.2, 0.19, 0.15);
        dark = vec3<f32>(0.05, 0.08, 0.12);
    }
    let ang = theta / TAU;
    let fib = fbm(vec3<f32>(ang * 90.0, rho * 4.0, 0.0), 3u, seed ^ 0x1515u);
    let fib2 = fbm(vec3<f32>(ang * 240.0, rho * 9.0, 1.0), 2u, seed ^ 0x1616u);
    let collarette = exp(-pow((rho - 0.33) / 0.07, 2.0));
    var c = mix(stroma, inner, smoothstep_r(0.55, 0.15, rho));
    c *= 1.0 + 0.45 * fib + 0.25 * fib2;
    c = mix(c, inner * 1.25, collarette * 0.45);
    let d = worley(vec3<f32>(ang * 40.0, rho * 6.0, 0.0), seed ^ 0x1717u).x;
    c *= 1.0 - smoothstep_r(0.25, 0.05, d) * 0.45 * smoothstep_r(0.2, 0.4, rho) * smoothstep_r(0.9, 0.6, rho);
    c = mix(c, dark, smoothstep_r(0.82, 1.0, rho) * 0.85);
    c = mix(c, dark * 0.6, smoothstep_r(0.06, 0.0, rho));
    return max(c, vec3<f32>(0.003));
}

fn sclera_colour(p_local: vec3<f32>, from_centre: f32, seed: u32) -> vec3<f32> {
    let base = vec3<f32>(0.6, 0.57, 0.54);
    let toward_corner = smoothstep_r(0.6, 1.3, from_centre);
    var c = mix(base, vec3<f32>(0.66, 0.55, 0.5), toward_corner * 0.6);
    let v = fbm(p_local * 380.0, 3u, seed ^ 0x5c1eu);
    let vessel = smoothstep_r(0.82, 1.0, 1.0 - abs(v) * 6.0) * toward_corner;
    return mix(c, vec3<f32>(0.55, 0.18, 0.16), vessel * 0.35);
}

fn refract_r(i: vec3<f32>, n: vec3<f32>, eta: f32) -> vec4<f32> {
    let c = -dot(n, i);
    let k = 1.0 - eta * eta * (1.0 - c * c);
    if (k < 0.0) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(i * eta + n * (eta * c - sqrt(k)), 1.0);
}

// Iris-plane hit through the cornea: (rho_m, theta, dir.xyz..) packed as
// rho_m, theta, then the lateral dir; valid = 0 when the ray misses.
struct IrisHit {
    rho_m: f32,
    theta: f32,
    dir: vec3<f32>,
    valid: bool,
}

fn iris_hit(eye: Eye, p: vec3<f32>, v: vec3<f32>, n_cornea: vec3<f32>, ax: vec3<f32>, ay: vec3<f32>) -> IrisHit {
    var out: IrisHit;
    out.valid = false;
    let g = eye.gaze;
    let scale = eye.radius / 0.0119;
    let z_iris = sqrt(eye.radius * eye.radius - eye.iris_radius * eye.iris_radius);
    let q = p - eye.centre;
    let rr = min(length(q - g * dot(q, g)) / eye.iris_radius, 1.0);
    let acd = 0.0026 * scale;
    let s = p + g * (z_iris + acd * (1.0 - rr * rr) - dot(q, g));
    let t4 = refract_r(-v, n_cornea, 1.0 / 1.376);
    if (t4.w == 0.0) {
        return out;
    }
    let t = t4.xyz;
    let down = -dot(t, g);
    if (down <= 1e-4) {
        return out;
    }
    let h = s + t * ((dot(s - eye.centre, g) - z_iris) / down) - eye.centre;
    let lat = h - g * dot(h, g);
    out.rho_m = length(lat);
    out.dir = lat / max(out.rho_m, 1e-9);
    out.theta = atan2(dot(out.dir, ay), dot(out.dir, ax));
    out.valid = true;
    return out;
}

fn shade_eye(eye: Eye, p: vec3<f32>, v: vec3<f32>, lids: EyeLids, lights: Lights) -> vec3<f32> {
    let q = p - eye.centre;
    let d = norm_or(q, vec3<f32>(0.0, 0.0, 1.0));
    let g = eye.gaze;
    let ang = acos(clamp(dot(d, g), -1.0, 1.0));
    let iris_ang = asin(eye.iris_radius / eye.radius);
    let pupil_ang = asin(eye.pupil_radius / eye.radius);
    let ax = norm_or(cross(vec3<f32>(0.0, 1.0, 0.0), g), vec3<f32>(1.0, 0.0, 0.0));
    let ay = cross(g, ax);
    let theta = atan2(dot(d, ay), dot(d, ax));
    let lateral = q - g * dot(q, g);
    let rho_m = length(lateral);
    let rc = 0.0078 * (eye.radius / 0.0119);
    let du = lids.upper;
    let dl = lids.lower;
    var lid = (0.18 + 0.82 * pow(clamp(du / 0.0032, 0.0, 1.0), 0.8))
        * (0.55 + 0.45 * clamp(dl / 0.0012, 0.0, 1.0));
    let on_cornea = ang < iris_ang * 1.04;
    var nspec = d;
    if (on_cornea) {
        let hz = sqrt(max(rc * rc - rho_m * rho_m, 0.0));
        nspec = norm_or(lateral + g * hz, d);
    }
    var hit: IrisHit;
    hit.valid = false;
    if (on_cornea) {
        hit = iris_hit(eye, p, v, nspec, ax, ay);
    }
    var albedo: vec3<f32>;
    var on_iris = false;
    var iris_dir = vec3<f32>(0.0);
    if (hit.valid) {
        if (hit.rho_m < eye.pupil_radius) {
            albedo = vec3<f32>(0.004);
            on_iris = true;
        } else if (hit.rho_m < eye.iris_radius) {
            let rho = (hit.rho_m - eye.pupil_radius) / (eye.iris_radius - eye.pupil_radius);
            albedo = iris_colour(rho, hit.theta, eye.iris, eye.seed);
            on_iris = true;
        } else if (hit.rho_m < eye.iris_radius * 1.08) {
            let t = (hit.rho_m / eye.iris_radius - 1.0) / 0.08;
            let ring = iris_colour(1.0, hit.theta, eye.iris, eye.seed) * 0.5;
            albedo = mix(ring, sclera_colour(q, ang, eye.seed), t * t);
            on_iris = true;
        } else {
            albedo = sclera_colour(q, ang, eye.seed);
        }
        iris_dir = hit.dir;
    } else if (ang < pupil_ang) {
        albedo = vec3<f32>(0.004);
    } else if (ang < iris_ang) {
        let rho = clamp((ang - pupil_ang) / (iris_ang - pupil_ang), 0.0, 1.0);
        albedo = iris_colour(rho, theta, eye.iris, eye.seed);
    } else {
        albedo = sclera_colour(q, ang, eye.seed);
    }
    let caruncle = 1.0 - clamp(lids.inner / 0.003, 0.0, 1.0);
    albedo = mix(albedo, vec3<f32>(0.55, 0.26, 0.24), caruncle * caruncle * (3.0 - 2.0 * caruncle));
    let corner_ao = 0.45 + 0.55 * sqrt(clamp(min(lids.inner, lids.outer) / 0.005, 0.0, 1.0));
    lid *= corner_ao;
    var lit = vec3<f32>(0.0);
    var spec = vec3<f32>(0.0);
    for (var li = 0u; li < min(lights.count, MAX_LIGHTS); li++) {
        let l = lights.l[li];
        let vis = l.vis_sharp * 0.6 + l.vis_wide * 0.4;
        if (on_iris) {
            let lat = l.dir - g * dot(l.dir, g);
            let focus = pow(max(-dot(iris_dir, norm_or(lat, vec3<f32>(0.0))), 0.0), 2.0) * length(lat);
            let wrap = max((dot(g, l.dir) + 0.4) / 1.4, 0.0);
            lit += l.colour * wrap * (1.0 + 1.6 * focus) * vis;
        } else {
            lit += l.colour * max((dot(d, l.dir) + 0.25) / 1.25, 0.0) * vis;
        }
        spec += l.colour * ggx(nspec, v, l.dir, 0.05, 0.025) * l.vis_sharp;
    }
    let diffuse = albedo * (lit + studio_sky(select(d, g, on_iris)) * 0.8) * lid;
    let r = nspec * (2.0 * dot(nspec, v)) - v;
    let env = 0.02 * pow(0.5 + 0.5 * r.y, 2.0);
    var meniscus = 0.0;
    if (dl < 0.0006) {
        let w = 1.0 - dl / 0.0006;
        let nm = normalize(d * 0.5 + vec3<f32>(0.0, 0.8, 0.0) + v * 0.3);
        var m = 0.04 * w;
        for (var li = 0u; li < min(lights.count, MAX_LIGHTS); li++) {
            let l = lights.l[li];
            m += max(max(l.colour.x, l.colour.y), l.colour.z) * ggx(nm, v, l.dir, 0.08, 0.025) * w * 0.25;
        }
        meniscus = min(m, 4.0);
    }
    return diffuse + min(spec * (0.35 + 0.65 * lid), vec3<f32>(60.0)) + vec3<f32>(env + meniscus);
}

// ---------------------------------------------------------------- mouth

// MouthMaterial order: 0 enamel, 1 gum, 2 tongue, 3 cavity.
fn mouth_depth(rest_cm: vec3<f32>) -> f32 {
    return smoothstep_r(13.5, 8.5, rest_cm.z);
}

fn shade_mouth(mat: u32, n: vec3<f32>, v: vec3<f32>, rest_cm: vec3<f32>, edge: f32, ao: f32, lights: Lights) -> vec3<f32> {
    let grain = fbm(rest_cm * 9.0, 2u, 0x7ee7u);
    var albedo: vec3<f32>;
    var rough: f32;
    var wrap: f32;
    if (mat == 0u) {
        let body = vec3<f32>(0.68, 0.64, 0.55) * (1.0 + 0.03 * grain);
        let clear = vec3<f32>(0.42, 0.44, 0.48);
        let t = 1.0 - clamp((edge - 0.02) / 0.08, 0.0, 1.0);
        let neck = clamp((edge - 0.8) / 0.2, 0.0, 1.0);
        albedo = mix(mix(body, vec3<f32>(0.62, 0.55, 0.42), neck * 0.35), clear, t * t * 0.5);
        rough = 0.16;
        wrap = 0.15;
    } else if (mat == 1u) {
        albedo = vec3<f32>(0.52, 0.18, 0.17) * (1.0 + 0.08 * grain);
        rough = 0.28;
        wrap = 0.5;
    } else if (mat == 2u) {
        let papillae = fbm(rest_cm * 30.0, 2u, 0x70e9u);
        albedo = vec3<f32>(0.55, 0.22, 0.22) * (0.9 + 0.15 * papillae);
        rough = 0.42;
        wrap = 0.5;
    } else {
        albedo = vec3<f32>(0.3, 0.07, 0.07);
        rough = 0.3;
        wrap = 0.5;
    }
    let depth = mouth_depth(rest_cm);
    let reach = 1.0 - 0.92 * depth;
    var diffuse = vec3<f32>(0.0);
    var spec = vec3<f32>(0.0);
    for (var li = 0u; li < min(lights.count, MAX_LIGHTS); li++) {
        let l = lights.l[li];
        let vis = (l.vis_sharp * 0.7 + l.vis_wide * 0.3) * reach;
        let ndl = dot(n, l.dir);
        diffuse += l.colour * max((ndl + wrap) / (1.0 + wrap), 0.0) * vis;
        spec += l.colour * ggx(n, v, l.dir, rough, 0.045) * l.vis_sharp * reach;
    }
    let ambient = studio_sky(n) * (1.0 - 0.97 * depth) * sqrt(clamp(ao, 0.0, 1.0));
    var bounced = studio_sky(v) * vec3<f32>(1.0, 0.62, 0.56) * (0.6 * (1.0 - 0.72 * depth));
    if (mat == 2u) {
        bounced *= 1.0 + 2.2 * (1.0 - depth) * (1.0 - depth);
    }
    return albedo * (diffuse + ambient + bounced) + min(spec, vec3<f32>(40.0));
}

// ---------------------------------------------------------------- hair

fn hair_lobe(th: f32, alpha: f32, beta: f32) -> f32 {
    return exp(-((th - alpha) * (th - alpha)) / (2.0 * beta * beta)) / (beta * 2.5066);
}

// Marschner-lite hair: t fibre tangent, v view, l light (unit), lc light
// colour, lit shadow factor, c fibre colour (linear).
fn shade_hair(t: vec3<f32>, v: vec3<f32>, l: vec3<f32>, lc: vec3<f32>, lit: f32, c: vec3<f32>) -> vec3<f32> {
    let si = clamp(dot(t, l), -1.0, 1.0);
    let so = clamp(dot(t, v), -1.0, 1.0);
    let th = 0.5 * (asin(si) + asin(so));
    let lp = norm_or(l - t * si, vec3<f32>(0.0, 1.0, 0.0));
    let vp = norm_or(v - t * so, vec3<f32>(0.0, 1.0, 0.0));
    let cos_phi = clamp(dot(lp, vp), -1.0, 1.0);
    let cos_half = sqrt(max(0.5 * (1.0 + cos_phi), 0.0));
    let cos_d = sqrt(max(1.0 - si * si, 0.0));
    let sigma = -log(max(c, vec3<f32>(1e-3))) * 0.5;
    let tt_col = exp(-sigma * 2.0);
    let trt_col = exp(-sigma * 3.0);
    let r = 0.014 * hair_lobe(th, -0.06, 0.1) * cos_half;
    let trt = trt_col * (1.4 * hair_lobe(th, 0.09, 0.16) * (0.4 + 0.6 * cos_half));
    let tt = tt_col * (0.5 * hair_lobe(th, 0.03, 0.12) * exp(-pow(cos_phi + 1.0, 2.0) / 0.25));
    let diffuse = pow(c, vec3<f32>(0.85)) * (0.32 * cos_d);
    return (vec3<f32>(r) + trt + tt + diffuse) * lc * lit * max(cos_d, 0.25);
}

// ---------------------------------------------------------------- output

fn aces(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}
