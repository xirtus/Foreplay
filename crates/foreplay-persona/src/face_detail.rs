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
use crate::skin_shading::{chromophore_albedo, melanin_from_complexion};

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

/// Expression drive for dynamic wrinkles (0 .. 1 each). Lines appear with
/// the expression at any age and deepen with age.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Wrinkles {
    /// Smile: crow's feet, nasolabial fold, bunching under the eyes.
    pub smile: f32,
    /// Raised brows: horizontal forehead lines.
    pub brow_raise: f32,
    /// Frown (brows pulled together and down): vertical lines between the brows.
    pub frown: f32,
    /// Squint (cheeks raised, lids narrowed): crow's feet and under-eye lines.
    pub squint: f32,
}

/// Look parameters for the skin.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SkinLook {
    /// Age in years.
    pub age_years: f32,
    /// 0 female .. 1 male.
    pub sex_spectrum: f32,
    /// Melanin 0..1.
    pub melanin: f32,
    /// Noise seed.
    pub seed: u32,
    /// Freckle density 0 .. 1 (sun-exposed areas: nose, cheeks, forehead).
    pub freckles: f32,
    /// Extra redness of the nose, cheeks and lids, 0 .. 1.
    pub flush: f32,
    /// Lip colour, 0 bare .. 1 deep red.
    pub lip_colour: f32,
    /// 0 made-up lids and lips .. 1 bare skin.
    pub bare: f32,
    /// Shading of the thin skin around the eyes, 0 none .. 1 deep.
    pub eye_shade: f32,
    /// How far the colour of the two sides differs, 0 mirrored zones .. 1 as
    /// in real people.
    pub uneven: f32,
    /// Expression wrinkles.
    pub wrinkles: Wrinkles,
    /// Aged skin ([`crate::aging`]).
    pub aged: crate::aging::AgedSkin,
    /// The dark line that lash roots and their shadow draw along the lids, 0 .. 1.
    pub lash_line: f32,
    /// Makeup on it, fitted with [`crate::makeup::Makeup::for_face`].
    pub makeup: crate::makeup::Makeup,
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

/// The folds decades leave, each a bowed line on one side of the mean face:
/// start (|x|, y) and end in cm, bow, half width (cm) and depth (mm).
const OLD_FOLDS: [[f32; 7]; 9] = [
    [1.95, 159.20, 2.95, 155.20, 0.18, 0.17, 0.75],
    [2.75, 154.90, 3.15, 152.50, 0.10, 0.14, 0.42],
    [2.00, 161.05, 4.50, 161.20, -0.62, 0.12, 0.42],
    [2.00, 160.70, 4.10, 159.30, -0.25, 0.20, 0.30],
    [4.25, 159.20, 4.70, 155.40, 0.25, 0.16, 0.16],
    [5.20, 158.80, 5.35, 154.60, 0.30, 0.16, 0.13],
    [0.50, 163.50, 0.72, 165.90, 0.06, 0.20, 0.34],
    [1.05, 164.30, 1.30, 165.80, 0.08, 0.18, 0.14],
    [3.45, 154.20, 3.80, 151.80, 0.12, 0.17, 0.25],
];

/// Deep folds, forehead furrows, lip lines and crossed fine wrinkles of an old
/// face at rest point `p` (cm): height (mm) and how much light they lose.
fn old_age(p: Vec3, r: &RegionSample, seed: u32) -> (f32, f32) {
    if p.z < 3.0 || p.y < 150.0 {
        return (0.0, 0.0);
    }
    // The two sides never match.
    let q = Vec3::new(
        p.x.abs() + 0.22 * fbm(p * 0.55, 2, seed ^ 0x61),
        p.y + 0.22 * fbm(p * 0.6 + Vec3::splat(7.0), 2, seed ^ 0x62),
        p.z,
    );
    // Folds are never evenly deep along their length.
    let uneven = 0.75 + 0.75 * fbm(p * 0.9, 2, seed ^ 0x68);
    let (mut h, mut dark) = (0.0_f32, 0.0_f32);
    for [x0, y0, x1, y1, bow, width, depth] in OLD_FOLDS {
        // Soft enough to read as skin, not as a drawn line.
        let (width, depth) = (1.3 * width, 0.7 * depth);
        let (ex, ey) = (x1 - x0, y1 - y0);
        let len = (ex * ex + ey * ey).sqrt();
        let (ex, ey) = (ex / len, ey / len);
        let (dx, dy) = (q.x - x0, q.y - y0);
        let t = (dx * ex + dy * ey) / len;
        if !(-0.15..=1.15).contains(&t) {
            continue;
        }
        // Positive on the outer side; the bow curves the line outward.
        let d = dx * -ey + dy * ex - bow * 4.0 * t * (1.0 - t);
        let ends = smoothstep(-0.15, 0.2, t) * smoothstep(1.15, 0.75, t);
        let groove = (-(d / width) * (d / width)).exp() * ends * uneven;
        let m = (d - 2.4 * width) / (1.9 * width);
        h += depth * (0.3 * (-m * m).exp() * ends - groove);
        dark = dark.max(groove * depth);
    }
    if r.forehead > 0.01 {
        let y = p.y + 0.7 * fbm(Vec3::new(p.x * 0.4, p.y * 0.35, 0.0), 2, seed ^ 0x63);
        let t = (y - 165.2) / 0.85;
        let k = t.round();
        let d = (t - k) / 0.23;
        let broken = smoothstep(-0.15, 0.4, fbm(Vec3::new(p.x * 0.45, k * 3.0, 0.0), 2, seed ^ 0x64));
        let line = (-d * d).exp() * broken * uneven * r.forehead;
        h -= 0.3 * line;
        dark = dark.max(0.18 * line);
    }
    // Upright lines around the lips.
    let lip = smoothstep(156.2, 156.6, p.y) * smoothstep(158.0, 157.2, p.y)
        + smoothstep(154.6, 154.2, p.y) * smoothstep(153.0, 153.7, p.y);
    if lip > 0.01 && q.x < 2.6 {
        let t = p.x / 0.33 + 0.9 * fbm(p * 1.1, 2, seed ^ 0x65);
        let d = (t - t.round()) / 0.2;
        h -= 0.22 * (-d * d).exp() * lip * smoothstep(2.6, 1.8, q.x);
    }
    // Slack skin: fine lines crossing on a slant, denser on the cheeks.
    let w = Vec3::new(p.x, p.y, p.z * 0.7);
    let a = value_noise(Vec3::new(w.x * 3.2 + w.y * 2.2, w.y * 11.0 - w.x * 8.0, w.z * 3.0), seed ^ 0x66);
    let b = value_noise(Vec3::new(w.x * 9.0 + w.y * 7.0, w.y * 2.4 - w.x * 1.6, w.z * 3.0), seed ^ 0x67);
    let fine = smoothstep(0.16, 0.0, a.abs()) + smoothstep(0.16, 0.0, b.abs());
    h -= 0.13 * fine * (0.5 + 0.8 * r.cheeks + 0.4 * r.lids);
    let keep = (1.0 - r.lips) * r.face.min(1.0);
    (h * keep, dark * keep)
}

/// 0 at 20 years, 1 at 70.
fn face_age(look: &SkinLook) -> f32 {
    ((look.age_years - 20.0) / 50.0).clamp(0.0, 1.2)
}

/// How far `age` (0 young .. 1 old) has set the deep folds in.
fn old_age_amount(age: f32) -> f32 {
    smoothstep(0.45, 1.0, age)
}

/// Where years show most: thin skin and skin the sun reaches. The neck has no
/// region of its own; its front counts here.
fn weathered(p: Vec3, r: &RegionSample) -> f32 {
    let neck = smoothstep(152.0, 149.5, p.y) * smoothstep(0.0, 5.0, p.z);
    (r.face.min(1.0).max(neck)) * (1.0 - r.lips)
}

/// Thin old skin crinkles like crepe paper: plates that lie across the way it
/// hangs, with fine furrows between them (mm).
pub(crate) fn crepe_height(p: Vec3, r: &RegionSample, look: &SkinLook) -> f32 {
    let amount = look.aged.crepe * weathered(p, r);
    if amount < 0.01 {
        return 0.0;
    }
    let neck = smoothstep(152.0, 149.5, p.y);
    let place = (0.35 + 0.75 * r.lids + 0.45 * r.cheeks + 0.5 * neck) * (1.0 - 0.85 * r.nose) * (1.0 - 0.5 * r.forehead);
    // Patches of it, not a print.
    let patch = 0.65 + 0.9 * fbm(p * 0.8, 2, look.seed ^ 0xc4e1);
    let sway = Vec3::splat(0.05 * fbm(p * 3.0, 2, look.seed ^ 0xc4e2));
    let (a, b) = worley2((p + sway) * Vec3::new(0.62, 1.15, 0.7) / 0.13, look.seed ^ 0xc4e3);
    let (c, d) = worley2((p - sway) * Vec3::new(1.0, 0.75, 0.8) / 0.07, look.seed ^ 0xc4e4);
    let furrow = smoothstep(0.34, 0.0, b - a) + 0.45 * smoothstep(0.3, 0.0, d - c);
    -0.045 * furrow * amount * place * patch.clamp(0.2, 1.3)
}

/// What sun and years did to the colour: melanin and blood to add.
fn aged_colour(p: Vec3, r: &RegionSample, look: &SkinLook) -> (f32, f32) {
    let a = &look.aged;
    let place = weathered(p, r) * (1.0 - 0.7 * r.lids);
    if place < 0.01 || a.sun.max(a.spots).max(a.veins) < 0.01 {
        return (0.0, 0.0);
    }
    let up = smoothstep(151.0, 156.0, p.y);
    // Blotches: melanin gathers in some places and leaves others.
    let blotch = fbm(p * 0.8 + Vec3::splat(4.0), 3, look.seed ^ 0x5a01) + 0.5 * fbm(p * 2.6, 2, look.seed ^ 0x5a02);
    let mut mel = (a.sun * (0.05 + 0.26 * blotch) + a.spots * (0.10 * blotch).max(0.0)) * place;
    let mut blood = a.sun * place * (0.05 + 0.16 * fbm(p * 1.1, 2, look.seed ^ 0x5a03).max(0.0) + 0.08 * r.cheeks);
    // Age spots: flat, brown, ragged, a few large ones among many small.
    let side = smoothstep(2.0, 5.5, p.x.abs());
    let open = place * up * (0.25 + 0.75 * side + 0.35 * r.forehead) * (1.0 - 0.7 * r.nose);
    let rag = p + Vec3::new(fbm(p * 5.0, 3, look.seed ^ 0x5a04), fbm(p * 5.0, 3, look.seed ^ 0x5a05), 0.0) * 0.13;
    for (size, k, salt) in [(1.9, 0.42, 0x5a0f_u32), (1.15, 0.5, 0x5a10), (0.5, 0.75, 0x5a20)] {
        let (d, id) = worley(rag / size, look.seed ^ salt);
        let there = smoothstep(1.0 - k * a.spots * open, 1.03 - 0.8 * k * a.spots * open, id);
        let wide = 0.10 + 0.17 * (id * 19.0).fract();
        mel += there * smoothstep(wide, wide * 0.35, d) * (0.18 + 0.3 * (id * 7.0).fract());
    }
    // Broken veins: thin red threads beside the nose and on the cheeks.
    if a.veins > 0.01 {
        let q = Vec3::new(p.x.abs(), p.y, p.z);
        let near = |at: Vec3, r: f32| (-(q - at).length_squared() / (r * r)).exp();
        let there = (near(Vec3::new(1.7, 159.4, 13.0), 0.9) + 0.75 * near(Vec3::new(4.3, 158.6, 11.0), 1.6)).min(1.0);
        let bend = Vec3::splat(0.12 * fbm(p * 4.0, 2, look.seed ^ 0x5a31));
        let thread = |k: f32, salt: u32| smoothstep(0.055, 0.0, value_noise((p + bend) * k, look.seed ^ salt).abs());
        let some = smoothstep(-0.05, 0.3, fbm(p * 2.2, 2, look.seed ^ 0x5a32));
        blood += a.veins * place * there * (0.75 * some * thread(5.0, 0x5a33).max(0.7 * thread(8.5, 0x5a34)) + 0.18);
    }
    (mel, blood)
}

/// Skin micro relief height in millimetres at rest point `p` (cm).
#[must_use]
pub fn skin_height(p: Vec3, r: &RegionSample, look: &SkinLook, lm: &FaceLandmarks) -> f32 {
    let age = face_age(look);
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
        h -= pit * (0.1 - 0.03 * r.nose) * pore_amt;
        // Pores sit in a faint raised rim (sebaceous mounds).
        h += smoothstep(rad * 1.9, rad, d) * (1.0 - pit) * 0.006 * pore_amt;
    }

    // Uneven flesh under the skin, a few millimetres across: breaks up the
    // smooth sheen that makes skin read as plastic.
    if face > 0.01 {
        let soft = face * (1.0 - r.lips) * (1.0 - 0.6 * r.lids) * (1.0 - 0.7 * r.nose);
        h += fbm(p * 4.2, 3, look.seed ^ 0x6b1d) * 0.045 * soft * (1.0 + 0.6 * age);
    }

    // Stratum corneum microrelief: a polygonal network of fine furrows
    // (cell edges of a Worley pattern, ~0.35 mm cells), shallower on the lips.
    let micro = face * (1.0 - 0.7 * r.lips) * (1.0 - 0.8 * r.nose);
    if micro > 0.01 {
        let (f1, f2) = worley2(p / 0.035, look.seed ^ 0x3c3c);
        let edge = smoothstep(0.12, 0.0, f2 - f1);
        let (g1, g2) = worley2(p / 0.012, look.seed ^ 0x4d4d);
        let fine = smoothstep(0.1, 0.0, g2 - g1);
        h -= (edge * 0.02 * (1.0 + 0.8 * r.lids) + fine * 0.004) * micro * (1.0 + 0.8 * age);
        // Thin lid skin creases into larger, flatter plates.
        if r.lids > 0.01 {
            let (c1, c2) = worley2(p * Vec3::new(0.8, 1.25, 1.0) / 0.075, look.seed ^ 0x5e5e);
            h -= smoothstep(0.22, 0.0, c2 - c1) * 0.04 * r.lids * micro;
        }
    }

    // Lips: vertical lines across the vermilion, slightly wavy.
    if r.lips > 0.01 {
        let w = p.x + fbm(p * 2.5, 2, look.seed ^ 21) * 0.06;
        let t = w / 0.085;
        let line = smoothstep(0.7, 1.0, 1.0 - (2.0 * (t - t.round())).abs());
        h -= line * 0.011 * r.lips;
        h += fbm(p * 18.0, 2, look.seed ^ 22) * 0.006 * r.lips;
    }

    if look.aged.grown {
        return h + crepe_height(p, r, look);
    }
    // Age and expression lines (face skin only).
    if face <= 0.0 {
        return h;
    }
    let h_before_lines = h;
    let old = old_age_amount(age);
    if old > 0.0 {
        h += old * old_age(p, r, look.seed).0;
    }
    let wr = look.wrinkles;
    let raise = wr.brow_raise.clamp(0.0, 1.0);
    let smile = wr.smile.clamp(0.0, 1.0);
    let squint = wr.squint.clamp(0.0, 1.0).max(0.6 * smile);
    let frown = wr.frown.clamp(0.0, 1.0);
    // Lines set in slowly, then fast: faint at 30, up to half a millimetre at 75.
    let set_in = age * (1.0 + 3.2 * age * age);
    // Forehead: horizontal, broken lines (static with age, deep when the brows rise).
    let fh_depth = 0.09 * set_in * (1.0 - old) + raise * (0.05 + 0.1 * age);
    if r.forehead > 0.01 && fh_depth > 0.002 {
        let y = p.y + fbm(Vec3::new(p.x * 0.35, 0.0, 0.0), 2, look.seed ^ 31) * 0.35;
        let t = (y - 165.0) / 0.95;
        let line = smoothstep(
            0.82 - 0.12 * raise,
            1.0,
            1.0 - (2.0 * (t - t.round())).abs(),
        );
        let broken = smoothstep(
            -0.2 - 0.5 * raise,
            0.4,
            fbm(Vec3::new(p.x * 0.9, t.round(), 0.0), 2, look.seed ^ 32),
        );
        h -= line * broken * r.forehead * fh_depth;
    }
    // Between the brows: one or two vertical lines when frowning (the "11").
    let gl_depth = frown * (0.06 + 0.08 * age) + 0.025 * set_in * (1.0 - old);
    if gl_depth > 0.002 && p.z > 11.0 && p.y > 163.4 && p.y < 167.0 && p.x.abs() < 1.6 {
        let x = p.x.abs() + fbm(Vec3::new(0.0, p.y * 0.8, 0.0), 2, look.seed ^ 35) * 0.08;
        let line =
            smoothstep(0.16, 0.0, (x - 0.55).abs()) + 0.5 * smoothstep(0.12, 0.0, (x - 0.95).abs());
        let span = smoothstep(163.4, 164.2, p.y) * smoothstep(167.0, 165.6, p.y);
        h -= line * span * gl_depth;
    }
    // Crow's feet radiating from each outer corner.
    let cf_depth = 0.07 * set_in + squint * (0.04 + 0.08 * age);
    if cf_depth > 0.002 {
        for c in lm.outer_canthus {
            let d = Vec2::new(p.x - c.x, p.y - c.y);
            let dist = d.length();
            if dist < 2.4 && (p.x - c.x) * c.x.signum() > -0.2 {
                let ang = d.y.atan2(d.x * c.x.signum());
                let t = ang / 0.16 + fbm(p * 1.5, 2, look.seed ^ 41) * 0.8;
                let line = smoothstep(
                    0.75 - 0.1 * squint,
                    1.0,
                    1.0 - (2.0 * (t - t.round())).abs(),
                );
                let fall = smoothstep(2.2 + 0.2 * squint, 0.6, dist) * smoothstep(0.15, 0.5, dist);
                h -= line * fall * cf_depth;
            }
        }
    }
    // Fine lines under the eyes; with a squint the lower lid skin bunches.
    let ue_depth = 0.045 * set_in + squint * (0.03 + 0.05 * age);
    if ue_depth > 0.002 {
        for c in lm.eye_centre {
            let dy = c.y - 0.75 - p.y;
            let dx = (p.x - c.x).abs();
            if dy > -0.3 && dy < 1.0 && dx < 1.5 {
                let t = (dy + 0.1 * (dx * 1.7).powi(2)) / 0.22;
                let line = smoothstep(0.8, 1.0, 1.0 - (2.0 * (t - t.round())).abs());
                h -= line * smoothstep(1.5, 0.6, dx) * smoothstep(1.0, 0.2, dy) * ue_depth;
            }
        }
    }
    // Nasolabial fold: a groove from the nose wing to past the mouth corner,
    // with the cheek mound above it. Smiling deepens it; age sets it in.
    let nl_depth = smile * 0.08 + 0.06 * set_in;
    if nl_depth > 0.002 && p.z > 9.5 && p.y > 153.8 && p.y < 159.6 {
        let ax = p.x.abs();
        // The fold line: x as a function of y (cm), curving outward downward.
        let u = ((159.2 - p.y) / 4.6).clamp(0.0, 1.0);
        let line_x = 1.95 + 0.9 * u + 0.35 * u * u;
        let d = ax - line_x;
        let span = smoothstep(159.6, 158.9, p.y) * smoothstep(154.4, 155.8, p.y);
        let groove = (-(d / (0.11 + 0.08 * age)).powi(2)).exp();
        let mound = (-((d - 0.35) / 0.3).powi(2)).exp();
        h -= groove * span * nl_depth;
        h += mound * span * nl_depth * 0.35;
    }
    h_before_lines + (h - h_before_lines) * face.min(1.0)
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

/// How the colour of a real face departs from its plain skin at rest point `p`
/// (cm): a multiplier per channel. Reddish-brown lids and sockets, a red nose
/// bridge over a paler tip, darker folds beside the nose and at the mouth
/// corners, and a mottled, slightly red cheek.
#[must_use]
pub fn face_colour_map(p: Vec3, seed: u32, bare: f32) -> Vec3 {
    let q = Vec3::new(p.x.abs(), p.y, p.z);
    let spot = |x: f32, y: f32, rx: f32, ry: f32| {
        let (dx, dy) = ((q.x - x) / rx, (q.y - y) / ry);
        (-(dx * dx + dy * dy)).exp()
    };
    let tint = |c: &mut Vec3, to: Vec3, w: f32| *c *= Vec3::ONE.lerp(to, w.clamp(0.0, 1.0));
    let mut c = Vec3::ONE;
    // Lids and socket: strongest at the lid edges, gone at the brow.
    let ry = if q.y > 162.35 { 1.7 } else { 1.55 };
    let e = ((q.x - 3.35) / 2.35).powi(2) + ((q.y - 162.35) / ry).powi(2);
    tint(&mut c, Vec3::new(0.56, 0.42, 0.5).lerp(Vec3::new(0.86, 0.76, 0.76), bare), smoothstep(1.0, 0.12, e));
    tint(&mut c, Vec3::new(0.5, 0.47, 0.46), spot(1.55, 163.2, 0.7, 1.1));
    // Nose.
    let patchy = 0.8 + 0.4 * value_noise(p * 1.7, seed ^ 0xc0);
    tint(&mut c, Vec3::new(0.94, 0.66, 0.66), patchy * spot(0.0, 161.1, 0.7, 1.6));
    c *= Vec3::ONE + Vec3::new(0.12, 0.04, 0.09) * spot(0.0, 159.3, 0.8, 0.7);
    tint(&mut c, Vec3::new(0.66, 0.5, 0.5), spot(1.95, 158.6, 0.3, 0.7));
    // Mouth corners, the hollow under the lip, and the paler ring around them.
    tint(&mut c, Vec3::new(0.6, 0.54, 0.52), spot(2.75, 155.42, 0.5, 0.26));
    tint(&mut c, Vec3::new(0.8, 0.83, 0.8), spot(0.0, 154.2, 1.5, 0.5));
    tint(&mut c, Vec3::new(0.96, 0.99, 0.96), spot(0.0, 155.6, 3.0, 1.9));
    // Cheeks and chin: red, uneven at several sizes.
    let blotch = 0.5 + 0.5 * fbm(p * 1.4 + Vec3::splat(4.0), 3, seed ^ 0xf1);
    tint(&mut c, Vec3::new(0.98, 0.82, 0.84), blotch * spot(4.6, 159.6, 2.2, 1.9));
    tint(&mut c, Vec3::new(1.0, 0.9, 0.93), blotch * spot(0.0, 152.4, 1.6, 0.9));
    let fine = fbm(p * 4.5, 3, seed ^ 0xf2);
    c * (Vec3::ONE + Vec3::new(0.07, 0.13, 0.14) * fine)
}

/// The skin around the eyes at rest point `p` (cm), a multiplier per channel:
/// a rosy lid, a mauve hollow above its fold, and a fainter one under the eye.
#[must_use]
pub fn eye_shade_map(p: Vec3) -> Vec3 {
    let x = p.x.abs();
    let wide = (-((x - 3.35) / 1.75).powi(4)).exp() * smoothstep(8.0, 9.5, p.z);
    let lid = wide * smoothstep(162.3, 162.7, p.y) * smoothstep(163.6, 163.1, p.y);
    let above = wide * smoothstep(163.0, 163.45, p.y) * smoothstep(165.0, 163.6, p.y);
    let below = wide * smoothstep(160.5, 161.6, p.y) * smoothstep(162.3, 161.9, p.y);
    let (dx, dy) = ((x - 1.75) / 0.55, (p.y - 162.7) / 0.9);
    let corner = (-(dx * dx + dy * dy)).exp();
    Vec3::ONE.lerp(Vec3::new(0.97, 0.79, 0.83), lid)
        * Vec3::ONE.lerp(Vec3::new(0.62, 0.52, 0.59), above)
        * Vec3::ONE.lerp(Vec3::new(0.9, 0.79, 0.81), below)
        * Vec3::ONE.lerp(Vec3::new(0.72, 0.62, 0.62), corner)
        * Vec3::ONE.lerp(Vec3::new(0.42, 0.3, 0.3), 0.8 * wide * lash_line(x, p.y))
}

/// Where the upper lashes grow, 0 .. 1: a dark line along the lid's edge.
fn lash_line(x: f32, y: f32) -> f32 {
    let u = ((x - 3.25) / 1.4).clamp(-1.0, 1.0);
    let edge = 162.06 + 0.69 * (1.0 - u * u);
    smoothstep(edge - 0.1, edge, y) * smoothstep(edge + 0.3, edge + 0.1, y)
}

/// How strong the tan, the eye shade and the flush are at `x` (cm, positive to
/// the person's left): one side has a little more, the other a little less.
/// All ones when `uneven` is 0.
fn side_strength(x: f32, look: &SkinLook) -> Vec3 {
    let more = |k: i32| 2.0 * u01(hash3(k, 0, 0, look.seed ^ 0x51de)) - 1.0;
    let side = look.uneven * x / (x * x + 1.0).sqrt();
    Vec3::ONE + Vec3::new(0.09 * more(1), 0.2 * more(2), 0.35 * more(3)) * side
}

/// Linear skin albedo at rest point `p` (cm), from melanin and blood
/// ([`crate::skin_shading::chromophore_albedo`]) with regional flush.
#[must_use]
pub fn skin_albedo(p: Vec3, r: &RegionSample, look: &SkinLook) -> Vec3 {
    let m = look.melanin.clamp(0.0, 1.0);
    let mut mel = melanin_from_complexion(m) * (1.0
            + (1.0 - 0.65 * m)
                * (0.09 * fbm(p * 0.9, 3, look.seed ^ 0x77)
                    + 0.07 * fbm(p * 5.5, 2, look.seed ^ 0x78)));
    let sides = side_strength(p.x, look);
    mel *= sides.x;
    // Blood: cheeks, nose tip and ears flush; lids show vessels through thin skin.
    let mut blood = 0.3 + 0.32 * r.cheeks + 0.28 * r.nose + 0.35 * r.ears + 0.12 * r.lids;
    blood += 0.13 * fbm(p * 1.6 + Vec3::splat(3.0), 2, look.seed ^ 0x79);
    blood += 0.35 * look.flush;
    mel += 0.04 * r.lids;
    // Uneven redness: broad blotches over the cheeks, nose and chin.
    blood +=
        0.1 * smoothstep(
            0.1,
            0.6,
            fbm(p * 0.45 + Vec3::splat(9.0), 3, look.seed ^ 0x7a),
        ) * (r.cheeks + r.nose + 0.4)
            * r.face;
    // Freckles: small melanin spots, densest on the nose bridge and cheeks.
    if look.freckles > 0.0 && r.face > 0.0 {
        // Sun-exposed mask: nose bridge and upper cheeks, thinning outwards, with
        // clustered patches so they never read as an even print.
        let sun = (1.2 * r.nose + r.cheeks + 0.25 * r.forehead)
            * r.face
            * (1.0 - r.lips)
            * (1.0 - r.lids);
        let cluster = smoothstep(
            -0.15,
            0.45,
            fbm(p * 0.6 + Vec3::splat(5.0), 2, look.seed ^ 0xf3ed),
        );
        let zone = (sun * (0.35 + 0.65 * cluster)).min(1.2);
        // Ragged outlines and soft edges, faint against the skin, so they sit in it
        // instead of on it.
        let rag = p + Vec3::splat(0.03 * fbm(p * 14.0, 2, look.seed ^ 0xf3ef));
        let (d, id) = worley(rag / 0.13, look.seed ^ 0xf3ec);
        let keep = smoothstep(1.0 - look.freckles * zone * 1.1, 1.0, id);
        let size = 0.22 + 0.3 * (id * 17.0).fract();
        let mut spot = smoothstep(size, size * 0.2, d) * keep * (0.2 + 0.35 * (id * 7.0).fract());
        // Larger, fainter ones among them.
        let (d, id) = worley(rag / 0.31, look.seed ^ 0xf3ee);
        let keep = smoothstep(1.0 - look.freckles * (0.15 * r.face + 0.75 * zone), 1.0, id);
        let size = 0.16 + 0.24 * (id * 13.0).fract();
        spot += smoothstep(size, size * 0.25, d) * keep * (0.2 + 0.3 * (id * 5.0).fract());
        mel += spot;
        blood += 0.6 * spot;
    }
    if look.aged.grown {
        let (m, b) = aged_colour(p, r, look);
        // Dark skin has less room to darken.
        mel = (mel + m * (0.5 + 0.5 * melanin_from_complexion(look.melanin))).max(0.0);
        blood += b;
    }
    // A few moles.
    {
        let (d, id) = worley(p / 1.7, look.seed ^ 0x301e);
        if id > 0.93 && r.lips < 0.1 && r.lids < 0.3 && r.nose < 0.1 {
            mel += smoothstep(0.06, 0.025, d) * 0.9;
        }
    }
    let mut c = chromophore_albedo(mel, blood);
    c *= Vec3::ONE.lerp(Vec3::new(0.9, 0.86, 0.92), r.lids * 0.5);
    let old = if look.aged.grown { 0.0 } else { old_age_amount(face_age(look)) };
    if old > 0.0 {
        let folds = old * old_age(p, r, look.seed).1.min(1.0);
        c *= Vec3::ONE.lerp(Vec3::new(0.8, 0.68, 0.64), folds);
    }
    if look.eye_shade > 0.0 {
        c *= Vec3::ONE.lerp(eye_shade_map(p), look.eye_shade * sides.y);
    }
    if look.flush > 0.0 && r.face > 0.0 {
        // Hard effort asks for more than 1; the map itself stops there.
        let flush = (look.flush * sides.z).min(1.0) * r.face;
        // The red and shaded zones do not sit at quite the same place either.
        let at = p + 0.25 * look.uneven * Vec3::new(
            fbm(p * 0.4, 2, look.seed ^ 0x51df),
            fbm(p * 0.4, 2, look.seed ^ 0x51e0),
            0.0,
        );
        c *= Vec3::ONE.lerp(face_colour_map(at, look.seed, look.bare), flush)
            * Vec3::ONE.lerp(Vec3::new(1.0, 0.92, 1.0), flush);
    }
    // Beard shadow (men), stubble under the skin.
    let stubble = r.beard * smoothstep(0.55, 1.0, look.sex_spectrum);
    if stubble > 0.0 {
        let dots = smoothstep(0.35, 0.1, worley(p / 0.045, look.seed ^ 0xbea7).0);
        c *= Vec3::ONE.lerp(Vec3::new(0.72, 0.74, 0.8), stubble * (0.55 + 0.45 * dots));
    }
    // Lips: thin epithelium over dense capillaries: much more blood, less melanin.
    if r.lips > 0.0 {
        let lip = chromophore_albedo(mel * 0.85 + 0.15, 1.05) * Vec3::new(0.78, 0.62, 0.68)
            * Vec3::ONE.lerp(Vec3::new(1.35, 0.4, 0.5), look.lip_colour);
        c = c.lerp(lip, r.lips * (1.0 - 0.35 * look.bare));
    }
    // Pores and fine furrows read slightly darker.
    c *= 1.0 - skin_cavity(p, r, look);
    c *= 1.0 + fbm(p * 6.0, 2, look.seed ^ 0x78) * 0.035;
    c *= crate::makeup::lash_line(p, look.lash_line);
    look.makeup.colour(p, r, look, c)
}

/// How much a point sits in a pore (0..~0.15), used to darken albedo and specular.
#[must_use]
pub fn skin_cavity(p: Vec3, r: &RegionSample, look: &SkinLook) -> f32 {
    let amt = r.face
        * (0.55 + 0.9 * r.nose + 0.55 * r.cheeks + 0.25 * r.forehead)
        * (1.0 - r.lips)
        * (1.0 - 0.8 * r.lids);
    let old = if look.aged.grown { 0.0 } else { old_age_amount(face_age(look)) };
    let folds = if old > 0.0 { 0.55 * old * old_age(p, r, look.seed).1.min(1.0) } else { 0.0 };
    if amt < 0.01 {
        return folds;
    }
    let cell = 0.055 - 0.013 * r.nose;
    let (d, id) = worley(p / cell, look.seed ^ 0x9071);
    let rad = 0.18 + 0.16 * id + 0.1 * r.nose;
    (smoothstep(rad, rad * 0.25, d) * (0.2 + 0.1 * r.nose) * amt.min(1.5)).max(folds)
}

/// Vertical axis of the head atlas projection, z in cm on the MHR mean.
pub const HEAD_ATLAS_AXIS_Z: f32 = 2.0;
/// Half the angle the head atlas covers around that axis (radians, ~115°):
/// the face, the ears and the sides of the scalp. The back of the head
/// (under the hair) stays on the body texture.
pub const HEAD_ATLAS_HALF_ANGLE: f32 = 2.0;
/// Front weighting of the head atlas: texel density at the face centre is
/// `(1 + k) / 2` times the average.
pub const HEAD_ATLAS_FRONT_WEIGHT: f32 = 1.5;
/// Height range of the head atlas, cm on the MHR mean (neck to crown).
pub const HEAD_ATLAS_Y: [f32; 2] = [147.0, 174.0];

/// Head atlas texture coordinate for rest point `p` (cm), or `None` when the
/// point lies outside the atlas. A cylindrical projection around a vertical
/// axis through the skull, warped toward the front, so a 4K head atlas gives
/// ~0.035 x 0.066 mm texels on the face (the MHR body UVs give ~0.25 mm). The GPU computes the same
/// coordinate from each vertex's rest position; `v` grows upward.
#[must_use]
pub fn head_atlas_uv(p: Vec3) -> Option<[f32; 2]> {
    // Warped so the face gets 1.25x the average texel density (0.4x at the cut).
    let a = p.x.atan2(p.z - HEAD_ATLAS_AXIS_Z) / HEAD_ATLAS_HALF_ANGLE;
    let k = HEAD_ATLAS_FRONT_WEIGHT;
    let u = 0.5 + 0.5 * a * (1.0 + k) / (1.0 + k * a.abs());
    let v = (p.y - HEAD_ATLAS_Y[0]) / (HEAD_ATLAS_Y[1] - HEAD_ATLAS_Y[0]);
    ((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v)).then_some([u, v])
}

/// Specular roughness 0..1 at rest point `p`.
#[must_use]
pub fn skin_roughness(r: &RegionSample, look: &SkinLook) -> f32 {
    let t_zone = (r.forehead * 0.8 + r.nose).min(1.0);
    // Older skin makes less oil.
    let dry = 0.12 * face_age(look) * (1.0 - r.lids) * (1.0 - r.lips);
    0.4 + dry - 0.14 * t_zone - 0.11 * r.nose - 0.17 * r.lids - 0.2 * r.lips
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
            Vec3::new(0.1, 0.17, 0.26),
            Vec3::new(0.2, 0.19, 0.15),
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
    // Real sclera reads off-white, well below paper white.
    let base = Vec3::new(0.6, 0.57, 0.54);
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
            ..SkinLook::default()
        }
    }

    #[test]
    fn head_atlas_puts_the_face_in_the_middle() {
        let [u, v] = head_atlas_uv(Vec3::new(0.0, 159.3, 15.5)).expect("nose tip");
        assert!((u - 0.5).abs() < 1e-4 && v > 0.3 && v < 0.7, "{u} {v}");
        let [ul, _] = head_atlas_uv(Vec3::new(-3.3, 162.2, 12.0)).expect("eye");
        let [ur, _] = head_atlas_uv(Vec3::new(3.3, 162.2, 12.0)).expect("eye");
        assert!((ul + ur - 1.0).abs() < 1e-4 && ur > ul);
        // The face (eyes) gets a good share of the width; the back is outside.
        assert!(ur - ul > 0.2, "eye spacing {}", ur - ul);
        assert!(head_atlas_uv(Vec3::new(0.0, 160.0, -8.0)).is_none());
        assert!(head_atlas_uv(Vec3::new(0.0, 140.0, 10.0)).is_none());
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

    #[test]
    fn colour_differs_between_the_sides_only_when_asked() {
        let made_up = SkinLook { eye_shade: 0.5, flush: 0.5, uneven: 0.0, ..look() };
        assert_eq!(side_strength(3.0, &made_up), Vec3::ONE);
        let real = SkinLook { uneven: 1.0, ..made_up };
        let (l, r) = (side_strength(3.0, &real), side_strength(-3.0, &real));
        assert!((l + r - Vec3::splat(2.0)).length() < 1e-5 && l != r, "{l} {r}");
        assert!(l.min(r).min_element() > 0.6);
        // Nothing jumps at the midline.
        assert!((side_strength(0.01, &real) - side_strength(-0.01, &real)).length() < 0.02);
    }
}
