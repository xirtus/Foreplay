// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Procedural skin and eye detail for Persona faces, grown from math.
//!
//! Every function takes a point in the *rest* (mean-mesh) frame in
//! centimetres, so pores and lines stay stuck to the skin whatever the
//! identity or expression, and the same code can run per pixel on the CPU
//! or be ported to a shader. Nothing is painted or scanned.
//!
//! * [`skin_height`]: the skin's micro relief in millimetres: pores
//!   (Worley pits, denser and deeper on the nose and cheeks), the
//!   crosshatched microrelief of the stratum corneum, and with age forehead
//!   lines, crow's feet and fine under-eye lines; vertical lines on the lips.
//! * [`skin_albedo`]: linear albedo from melanin and blood (cheeks, nose,
//!   ears and lips flush; lids slightly darker; beard shadow on men),
//!   with low-frequency mottling.
//! * [`skin_roughness`]: oily T-zone, drier cheeks, wet lips.
//! * [`iris_colour`] / [`sclera_colour`]: the eye's stroma fibres,
//!   collarette, limbal ring, crypts and the sclera's faint vessels.

#![forbid(unsafe_code)]

use bevy_math::{Vec2, Vec3};

use crate::face_space::IrisColour;

/// Region weights at a point (interpolated from [`crate::face_space::FaceRegions`]).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RegionSample {
    /// Lip vermilion.
    pub lips: f32,
    /// Eyelids.
    pub lids: f32,
    /// Nose.
    pub nose: f32,
    /// Cheeks.
    pub cheeks: f32,
    /// Forehead.
    pub forehead: f32,
    /// Beard area.
    pub beard: f32,
    /// Ears.
    pub ears: f32,
    /// Front of the face.
    pub face: f32,
}

/// Look parameters for the skin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkinLook {
    /// Age in years.
    pub age_years: f32,
    /// 0 female .. 1 male.
    pub sex_spectrum: f32,
    /// Melanin 0..1.
    pub melanin: f32,
    /// Noise seed.
    pub seed: u32,
}

fn hash3(x: i32, y: i32, z: i32, seed: u32) -> u32 {
    let mut h = seed
        ^ (x as u32).wrapping_mul(0x8da6_b343)
        ^ (y as u32).wrapping_mul(0xd816_3841)
        ^ (z as u32).wrapping_mul(0xcb1a_b31f);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    h
}

fn u01(h: u32) -> f32 {
    (h >> 8) as f32 / (1u32 << 24) as f32
}

fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Smooth value noise in -1..1.
#[must_use]
pub fn value_noise(p: Vec3, seed: u32) -> f32 {
    let i = p.floor();
    let f = p - i;
    let (x, y, z) = (i.x as i32, i.y as i32, i.z as i32);
    let u = Vec3::new(fade(f.x), fade(f.y), fade(f.z));
    let mut acc = 0.0;
    for dz in 0..2 {
        for dy in 0..2 {
            for dx in 0..2 {
                let w = (if dx == 1 { u.x } else { 1.0 - u.x })
                    * (if dy == 1 { u.y } else { 1.0 - u.y })
                    * (if dz == 1 { u.z } else { 1.0 - u.z });
                acc += w * u01(hash3(x + dx, y + dy, z + dz, seed));
            }
        }
    }
    acc * 2.0 - 1.0
}

/// Fractal value noise, `octaves` octaves, in about -1..1.
#[must_use]
pub fn fbm(p: Vec3, octaves: u32, seed: u32) -> f32 {
    let mut a = 0.5;
    let mut f = 1.0;
    let mut s = 0.0;
    let mut norm = 0.0;
    for o in 0..octaves {
        s += a * value_noise(p * f, seed.wrapping_add(o * 7919));
        norm += a;
        a *= 0.5;
        f *= 2.03;
    }
    s / norm
}

/// Distance to the nearest jittered feature point (Worley F1), in cell units,
/// and that point's random value.
#[must_use]
pub fn worley(p: Vec3, seed: u32) -> (f32, f32) {
    let i = p.floor();
    let (x, y, z) = (i.x as i32, i.y as i32, i.z as i32);
    let mut best = f32::MAX;
    let mut id = 0.0;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let h = hash3(x + dx, y + dy, z + dz, seed);
                let o = Vec3::new(
                    u01(h),
                    u01(h.rotate_left(11) ^ 0x5bd1_e995),
                    u01(h.rotate_left(22) ^ 0x1b87_3593),
                );
                let q = Vec3::new((x + dx) as f32, (y + dy) as f32, (z + dz) as f32) + o;
                let d = (q - p).length_squared();
                if d < best {
                    best = d;
                    id = u01(h.rotate_left(5));
                }
            }
        }
    }
    (best.sqrt(), id)
}

/// Nearest and second-nearest feature distances (Worley F1, F2), cell units.
#[must_use]
pub fn worley2(p: Vec3, seed: u32) -> (f32, f32) {
    let i = p.floor();
    let (x, y, z) = (i.x as i32, i.y as i32, i.z as i32);
    let (mut f1, mut f2) = (f32::MAX, f32::MAX);
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let h = hash3(x + dx, y + dy, z + dz, seed);
                let o = Vec3::new(
                    u01(h),
                    u01(h.rotate_left(11) ^ 0x5bd1_e995),
                    u01(h.rotate_left(22) ^ 0x1b87_3593),
                );
                let q = Vec3::new((x + dx) as f32, (y + dy) as f32, (z + dz) as f32) + o;
                let d = (q - p).length_squared();
                if d < f1 {
                    f2 = f1;
                    f1 = d;
                } else if d < f2 {
                    f2 = d;
                }
            }
        }
    }
    (f1.sqrt(), f2.sqrt())
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Eye corners and centres in the rest frame (cm), for wrinkles that radiate from them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceLandmarks {
    /// Outer eye corners (left +x, right -x).
    pub outer_canthus: [Vec3; 2],
    /// Eye opening centres.
    pub eye_centre: [Vec3; 2],
}

impl Default for FaceLandmarks {
    fn default() -> Self {
        Self {
            outer_canthus: [Vec3::new(4.62, 162.1, 11.2), Vec3::new(-4.62, 162.1, 11.2)],
            eye_centre: [Vec3::new(3.3, 162.2, 12.0), Vec3::new(-3.3, 162.2, 12.0)],
        }
    }
}

/// Skin micro relief height in millimetres at rest point `p` (cm).
#[must_use]
pub fn skin_height(p: Vec3, r: &RegionSample, look: &SkinLook, lm: &FaceLandmarks) -> f32 {
    let age = ((look.age_years - 20.0) / 50.0).clamp(0.0, 1.2);
    let face = r.face.max(r.ears * 0.5);
    let mut h = 0.0;

    // Pores: pits at Worley feature points. Spacing ~0.55 mm (nose ~0.42 mm).
    let pore_amt = face
        * (0.55 + 0.9 * r.nose + 0.55 * r.cheeks + 0.25 * r.forehead)
        * (1.0 - r.lips)
        * (1.0 - 0.8 * r.lids)
        * (0.85 + 0.35 * look.sex_spectrum + 0.3 * age);
    if pore_amt > 0.01 {
        let cell = 0.055 - 0.013 * r.nose;
        let (d, id) = worley(p / cell, look.seed ^ 0x9071);
        let rad = 0.18 + 0.16 * id + 0.1 * r.nose;
        let pit = smoothstep(rad, rad * 0.25, d);
        h -= pit * 0.07 * pore_amt;
        // Pores sit in a faint raised rim (sebaceous mounds).
        h += smoothstep(rad * 1.9, rad, d) * (1.0 - pit) * 0.006 * pore_amt;
    }

    // Stratum corneum microrelief: a polygonal network of fine furrows
    // (cell edges of a Worley pattern, ~0.35 mm cells), shallower on the lips.
    let micro = face * (1.0 - 0.7 * r.lips);
    if micro > 0.01 {
        let (f1, f2) = worley2(p / 0.035, look.seed ^ 0x3c3c);
        let edge = smoothstep(0.12, 0.0, f2 - f1);
        let (g1, g2) = worley2(p / 0.012, look.seed ^ 0x4d4d);
        let fine = smoothstep(0.1, 0.0, g2 - g1);
        h -= (edge * 0.012 + fine * 0.003) * micro * (1.0 + 0.8 * age);
    }

    // Lips: vertical lines across the vermilion, slightly wavy.
    if r.lips > 0.01 {
        let w = p.x + fbm(p * 2.5, 2, look.seed ^ 21) * 0.06;
        let t = w / 0.085;
        let line = smoothstep(0.7, 1.0, 1.0 - (2.0 * (t - t.round())).abs());
        h -= line * 0.02 * r.lips;
        h += fbm(p * 18.0, 2, look.seed ^ 22) * 0.006 * r.lips;
    }

    // Age lines.
    if age > 0.05 {
        // Forehead: horizontal, broken lines.
        if r.forehead > 0.01 {
            let y = p.y + fbm(Vec3::new(p.x * 0.35, 0.0, 0.0), 2, look.seed ^ 31) * 0.35;
            let t = (y - 165.0) / 0.95;
            let line = smoothstep(0.82, 1.0, 1.0 - (2.0 * (t - t.round())).abs());
            let broken = smoothstep(
                -0.2,
                0.4,
                fbm(Vec3::new(p.x * 0.9, t.round(), 0.0), 2, look.seed ^ 32),
            );
            h -= line * broken * r.forehead * 0.09 * age;
        }
        // Crow's feet radiating from each outer corner.
        for c in lm.outer_canthus {
            let d = Vec2::new(p.x - c.x, p.y - c.y);
            let dist = d.length();
            if dist < 2.2 && (p.x - c.x) * c.x.signum() > -0.2 {
                let ang = d.y.atan2(d.x * c.x.signum());
                let t = ang / 0.16 + fbm(p * 1.5, 2, look.seed ^ 41) * 0.8;
                let line = smoothstep(0.75, 1.0, 1.0 - (2.0 * (t - t.round())).abs());
                let fall = smoothstep(2.2, 0.6, dist) * smoothstep(0.15, 0.5, dist);
                h -= line * fall * 0.07 * age;
            }
        }
        // Fine lines under the eyes.
        for c in lm.eye_centre {
            let dy = c.y - 0.75 - p.y;
            let dx = (p.x - c.x).abs();
            if dy > -0.3 && dy < 1.0 && dx < 1.5 {
                let t = (dy + 0.1 * (dx * 1.7).powi(2)) / 0.22;
                let line = smoothstep(0.8, 1.0, 1.0 - (2.0 * (t - t.round())).abs());
                h -= line * smoothstep(1.5, 0.6, dx) * smoothstep(1.0, 0.2, dy) * 0.045 * age;
            }
        }
    }
    h
}

/// Gradient-based detail normal: perturbs `n` with the relief around rest point `p`.
///
/// `t1`/`t2` are tangent directions in the rest frame matching the world
/// tangents `w1`/`w2`; `mm_per_unit` converts relief millimetres into the
/// world unit (metres: 0.001).
#[must_use]
pub fn detail_normal(
    n: Vec3,
    p: Vec3,
    w1: Vec3,
    w2: Vec3,
    r: &RegionSample,
    look: &SkinLook,
    lm: &FaceLandmarks,
) -> Vec3 {
    let e = 0.006; // cm
    let h0 = skin_height(p, r, look, lm);
    let h1 = skin_height(p + w1 * e, r, look, lm);
    let h2 = skin_height(p + w2 * e, r, look, lm);
    // Heights in mm over an e cm step: slope = dh(mm)/ (e*10 mm).
    let s1 = (h1 - h0) / (e * 10.0);
    let s2 = (h2 - h0) / (e * 10.0);
    (n - w1 * s1 - w2 * s2).normalize_or(n)
}

/// Linear skin albedo at rest point `p` (cm).
#[must_use]
pub fn skin_albedo(p: Vec3, r: &RegionSample, look: &SkinLook) -> Vec3 {
    let m = look.melanin.clamp(0.0, 1.0);
    // Melanin darkens and warms; fair skin keeps more of the dermis' pink.
    let fair = Vec3::new(0.62, 0.42, 0.33);
    let mid = Vec3::new(0.44, 0.27, 0.18);
    let deep = Vec3::new(0.15, 0.085, 0.055);
    let base = if m < 0.5 {
        fair.lerp(mid, m / 0.5)
    } else {
        mid.lerp(deep, (m - 0.5) / 0.5)
    };
    // Blood: cheeks, nose tip, ears flush; stronger on fair skin.
    let flush = (0.5 * r.cheeks + 0.45 * r.nose + 0.5 * r.ears + 0.15 * r.lids) * (1.0 - 0.6 * m);
    let blood = Vec3::new(1.0, 0.72, 0.72);
    let mut c = base * Vec3::ONE.lerp(blood, flush.min(1.0) * 0.55);
    // Lids: thin skin shows the vessels below, a touch darker and cooler.
    c *= Vec3::ONE.lerp(Vec3::new(0.86, 0.8, 0.86), r.lids * 0.6);
    // Beard shadow (men), stubble under the skin.
    let stubble = r.beard * smoothstep(0.55, 1.0, look.sex_spectrum);
    if stubble > 0.0 {
        let dots = smoothstep(0.35, 0.1, worley(p / 0.045, look.seed ^ 0xbea7).0);
        c *= Vec3::ONE.lerp(Vec3::new(0.72, 0.74, 0.8), stubble * (0.55 + 0.45 * dots));
    }
    // Lips: deeper and redder, a darker line at the vermilion border.
    if r.lips > 0.0 {
        let lip = base.lerp(
            Vec3::new(0.42, 0.13, 0.12) * (1.0 - 0.6 * m) + base * 0.35 * m,
            0.85,
        );
        c = c.lerp(lip, r.lips);
    }
    // Pores and fine furrows read slightly darker.
    let relief = skin_cavity(p, r, look);
    c *= 1.0 - relief;
    // Mottling and tiny pigment variation.
    let mot = fbm(p * 0.9, 3, look.seed ^ 0x77) * 0.06 + fbm(p * 6.0, 2, look.seed ^ 0x78) * 0.035;
    let red = fbm(p * 1.6 + Vec3::splat(3.0), 2, look.seed ^ 0x79) * 0.05 * (1.0 - m);
    c * (1.0 + mot) * Vec3::new(1.0 + red, 1.0 - red * 0.5, 1.0 - red * 0.5)
}

/// How much a point sits in a pore (0..~0.15), used to darken albedo and specular.
#[must_use]
pub fn skin_cavity(p: Vec3, r: &RegionSample, look: &SkinLook) -> f32 {
    let amt = r.face
        * (0.55 + 0.9 * r.nose + 0.55 * r.cheeks + 0.25 * r.forehead)
        * (1.0 - r.lips)
        * (1.0 - 0.8 * r.lids);
    if amt < 0.01 {
        return 0.0;
    }
    let cell = 0.055 - 0.013 * r.nose;
    let (d, id) = worley(p / cell, look.seed ^ 0x9071);
    let rad = 0.18 + 0.16 * id + 0.1 * r.nose;
    smoothstep(rad, rad * 0.25, d) * 0.12 * amt.min(1.5)
}

/// Specular roughness 0..1 at rest point `p`.
#[must_use]
pub fn skin_roughness(r: &RegionSample) -> f32 {
    let t_zone = (r.forehead * 0.8 + r.nose).min(1.0);
    0.5 - 0.13 * t_zone - 0.04 * r.lids - 0.2 * r.lips + 0.05 * r.cheeks
}

/// Iris colour at `rho` (0 pupil edge .. 1 limbus) and angle `theta`.
#[must_use]
pub fn iris_colour(rho: f32, theta: f32, iris: IrisColour, seed: u32) -> Vec3 {
    let (stroma, inner, dark) = match iris {
        IrisColour::Brown => (
            Vec3::new(0.12, 0.055, 0.022),
            Vec3::new(0.16, 0.08, 0.03),
            Vec3::new(0.04, 0.02, 0.01),
        ),
        IrisColour::Hazel => (
            Vec3::new(0.075, 0.07, 0.035),
            Vec3::new(0.2, 0.11, 0.035),
            Vec3::new(0.03, 0.025, 0.015),
        ),
        IrisColour::Green => (
            Vec3::new(0.12, 0.2, 0.1),
            Vec3::new(0.3, 0.22, 0.06),
            Vec3::new(0.04, 0.06, 0.035),
        ),
        IrisColour::Blue => (
            Vec3::new(0.22, 0.32, 0.42),
            Vec3::new(0.3, 0.33, 0.33),
            Vec3::new(0.05, 0.08, 0.12),
        ),
    };
    // Radial fibres: noise stretched along the radius.
    let ang = theta / std::f32::consts::TAU;
    let fib = fbm(Vec3::new(ang * 90.0, rho * 4.0, 0.0), 3, seed ^ 0x1515);
    let fib2 = fbm(Vec3::new(ang * 240.0, rho * 9.0, 1.0), 2, seed ^ 0x1616);
    let collarette = smoothstep(0.42, 0.3, (rho - 0.32).abs() * 3.0 + 0.3) * 0.0
        + (-(((rho - 0.33) / 0.07).powi(2))).exp();
    let mut c = stroma.lerp(inner, smoothstep(0.55, 0.15, rho));
    c *= 1.0 + 0.45 * fib + 0.25 * fib2;
    c = c.lerp(inner * 1.25, collarette * 0.45);
    // Crypts: dark pits between the fibres.
    let (d, _) = worley(Vec3::new(ang * 40.0, rho * 6.0, 0.0), seed ^ 0x1717);
    c *= 1.0
        - smoothstep(0.25, 0.05, d) * 0.45 * smoothstep(0.2, 0.4, rho) * smoothstep(0.9, 0.6, rho);
    // Limbal ring and pupil frill.
    c = c.lerp(dark, smoothstep(0.82, 1.0, rho) * 0.85);
    c = c.lerp(dark * 0.6, smoothstep(0.06, 0.0, rho));
    c.max(Vec3::splat(0.003))
}

/// Sclera colour at a point; `from_centre` is the angle from the gaze axis (radians).
#[must_use]
pub fn sclera_colour(p_local: Vec3, from_centre: f32, seed: u32) -> Vec3 {
    let base = Vec3::new(0.74, 0.70, 0.66);
    // Warmer and slightly darker towards the corners.
    let toward_corner = smoothstep(0.6, 1.3, from_centre);
    let mut c = base.lerp(Vec3::new(0.66, 0.55, 0.5), toward_corner * 0.6);
    // Faint vessels.
    let v = fbm(p_local * 380.0, 3, seed ^ 0x5c1e);
    let vessel = smoothstep(0.82, 1.0, 1.0 - v.abs() * 6.0) * toward_corner;
    c = c.lerp(Vec3::new(0.55, 0.18, 0.16), vessel * 0.35);
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn look() -> SkinLook {
        SkinLook {
            age_years: 30.0,
            sex_spectrum: 0.5,
            melanin: 0.3,
            seed: 1,
        }
    }

    #[test]
    fn pores_only_on_the_face() {
        let lm = FaceLandmarks::default();
        let none = RegionSample::default();
        assert_eq!(
            skin_height(Vec3::new(1.0, 158.0, 14.0), &none, &look(), &lm),
            0.0
        );
        let nose = RegionSample {
            nose: 1.0,
            face: 1.0,
            ..Default::default()
        };
        let mut lo = 0.0_f32;
        for i in 0..400 {
            let p = Vec3::new(0.3 + i as f32 * 0.003, 158.6, 14.6);
            lo = lo.min(skin_height(p, &nose, &look(), &lm));
        }
        assert!(
            lo < -0.02,
            "nose pores should be at least 0.02 mm deep, got {lo}"
        );
    }

    #[test]
    fn noise_in_range() {
        for i in 0..500 {
            let v = value_noise(Vec3::new(i as f32 * 0.37, i as f32 * 0.11, 2.0), 9);
            assert!((-1.0..=1.0).contains(&v));
        }
    }

    #[test]
    fn darker_skin_is_darker() {
        let r = RegionSample {
            face: 1.0,
            ..Default::default()
        };
        let p = Vec3::new(2.0, 160.0, 12.0);
        let fair = skin_albedo(
            p,
            &r,
            &SkinLook {
                melanin: 0.1,
                ..look()
            },
        );
        let deep = skin_albedo(
            p,
            &r,
            &SkinLook {
                melanin: 0.9,
                ..look()
            },
        );
        assert!(deep.length() < fair.length() * 0.5);
    }
}
