// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Faces moved by muscles under each person's own skin.
//!
//! MHR's expression shapes say how the average face moves. Here the skin is an
//! elastic sheet over fat, held to the skull by the tissue below it: loosely
//! over a full cheek, tightly on the bridge of the nose. Solving that sheet
//! backwards gives the pull of every muscle on the average face, and solving
//! it forwards again with a person's own thickness of fat, skin, muscle
//! strength and habits gives how *that* face moves. The average person gets
//! the scanned shapes back exactly.
//!
//! On top come the things a sheet alone does not do: fat keeps its volume, so
//! pushed-up cheeks bulge; a strong smile draws the skin of the neck along;
//! and lids close however far apart they are.
//!
//! All solving happens once per person ([`FaceTissue::shapes`], for
//! [`Person::set_face_shapes`]). Playing expressions costs what it did before.

use bevy_math::Vec3;
use foreplay_people::basis::{Basis, SparseBlock};
use foreplay_people::person::Rng;
use foreplay_people::face::FACE_SHAPES;
use foreplay_people::{FaceMuscles, Person, ScanExpression, ScanFaces};

use crate::face_build::FaceBuild;
use crate::face_space::{EXPR_BLINK_LEFT, EXPR_BLINK_RIGHT, vertex_normals};

/// Depth of the soft tissue over the bone (mm) and the share of it that is
/// fat, at points of the mean head (cm; x > 0 has a twin). Rounded from
/// typical published forensic means for adults of normal weight.
const DEPTHS: [(Vec3, f32, f32); 26] = [
    (Vec3::new(0.0, 172.0, 3.0), 5.0, 0.1),
    (Vec3::new(0.0, 168.0, 12.2), 5.0, 0.15),
    (Vec3::new(4.5, 167.5, 10.6), 5.0, 0.15),
    (Vec3::new(0.0, 165.0, 13.3), 5.5, 0.15),
    (Vec3::new(3.6, 164.9, 12.6), 7.5, 0.25),
    (Vec3::new(0.0, 163.0, 13.2), 6.5, 0.1),
    (Vec3::new(0.0, 161.2, 14.5), 3.0, 0.05),
    (Vec3::new(0.0, 159.4, 15.5), 6.0, 0.1),
    (Vec3::new(1.8, 158.7, 13.3), 8.0, 0.15),
    (Vec3::new(3.3, 162.2, 12.2), 5.0, 0.1),
    (Vec3::new(3.3, 160.4, 12.2), 7.0, 0.35),
    (Vec3::new(5.4, 162.2, 10.8), 9.0, 0.3),
    (Vec3::new(7.4, 165.3, 7.2), 10.0, 0.3),
    (Vec3::new(7.3, 160.8, 7.5), 8.0, 0.4),
    (Vec3::new(4.4, 159.2, 12.3), 18.0, 0.65),
    (Vec3::new(4.8, 156.8, 11.6), 24.0, 0.7),
    (Vec3::new(6.4, 156.0, 7.4), 18.0, 0.5),
    (Vec3::new(6.3, 152.8, 4.4), 13.0, 0.45),
    (Vec3::new(0.0, 157.0, 14.0), 11.0, 0.2),
    (Vec3::new(1.2, 155.8, 14.0), 12.0, 0.15),
    (Vec3::new(3.0, 155.6, 13.0), 14.0, 0.45),
    (Vec3::new(0.0, 153.9, 13.4), 11.0, 0.25),
    (Vec3::new(0.0, 152.2, 13.7), 11.0, 0.35),
    (Vec3::new(4.0, 152.4, 10.4), 11.0, 0.5),
    (Vec3::new(0.0, 150.4, 9.5), 8.0, 0.65),
    (Vec3::new(3.0, 146.0, 6.0), 7.0, 0.4),
];

/// How far a pull spreads through the skin (cm) where the tissue is 10 mm deep.
const SPREAD_CM: f32 = 1.6;

/// Soft tissue under one skin vertex.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoftDepth {
    /// Skin to bone, metres.
    pub depth_m: f32,
    /// Share of it that is fat, 0 .. 1.
    pub fat: f32,
}

/// Places in the expression shapes, `[left, right]`, for smiles taken from
/// scans of people smiling ([`foreplay_people::ScanExpression`]): the closed
/// smile in place of MHR's own, which reads as a grimace; then, after MHR's
/// shapes, what parts the lips and what widens it.
const SMILE: [usize; 2] = [32, 33];
const SMILE_OPEN: [usize; 2] = [72, 73];
const SMILE_WIDE: [usize; 2] = [74, 75];
/// All of the places above: not what MHR's own shapes hold.
pub const SCANNED: [usize; 12] = [32, 33, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81];

/// Muscles that pull at the same time crowd one another: a real scream or
/// snarl is not the sum of its single muscles. Each of these holds what a scan
/// of the whole expression has beyond that sum, added only as far as all of
/// its muscles work.
struct Together {
    scan: ScanExpression,
    /// Places of the added shape, `[left, right]`.
    at: [usize; 2],
    /// The muscles' shapes `[left, right]` and how far each goes in the scan.
    parts: &'static [([usize; 2], f32)],
}

// Amounts: non-negative least squares of each scan on the single shapes, with
// the muscles that the expression is known for kept in. The scream's jaw is as
// open as the scan's chin is low.
static TOGETHER: [Together; 3] = [
    // Scream: jaw wide open, mouth stretched, both lips off the teeth.
    Together {
        scan: ScanExpression::StretchFace,
        at: [76, 77],
        parts: &[([24, 24], 0.86), ([42, 43], 0.35), ([70, 71], 0.25), ([54, 55], 0.35)],
    },
    // Snarl: nose wrinkled, upper lip bared, brows knit.
    Together {
        scan: ScanExpression::Snarl,
        at: [78, 79],
        parts: &[([60, 61], 0.54), ([70, 71], 0.28), ([0, 1], 0.19), ([54, 55], 0.2)],
    },
    // Everything squeezed shut, as in pain.
    Together {
        scan: ScanExpression::CompressFace,
        at: [80, 81],
        parts: &[([28, 29], 0.7), ([12, 13], 0.21), ([60, 61], 0.6), ([4, 5], 0.4), ([0, 1], 0.37)],
    },
];

impl Together {
    /// How far all of its muscles work together on `side`, 0 .. 1. Follows the
    /// one that lags most, without a jump when another takes over.
    fn share(&self, w: &[f32; FACE_SHAPES], side: usize) -> f32 {
        let far = |(at, full): &([usize; 2], f32)| (w[at[side]] / full).clamp(0.0, 1.0);
        if self.parts.iter().any(|p| far(p) <= 0.01) {
            return 0.0;
        }
        let sum: f32 = self.parts.iter().map(|p| far(p).powi(-4)).sum();
        (sum / self.parts.len() as f32).powf(-0.25)
    }
}

/// How someone smiles: which other muscles join in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmileHabit {
    /// Lips part and show the teeth (levator labii), 0 .. 1.
    pub open: f32,
    /// Corners pulled out sideways (risorius); below 0 the smile goes up more
    /// than out. -0.5 .. 1.
    pub wide: f32,
    /// Corners tucked in (buccinator), 0 .. 1.
    pub tuck: f32,
    /// Eyes smile along (orbicularis oculi), 0 .. 1.
    pub eyes: f32,
    /// The neck pulls along (platysma), 0 .. 1.
    pub neck: f32,
}

/// What sets one person's face apart when it moves.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceTissue {
    /// How they are built: fat, muscle and age change the tissue.
    pub build: FaceBuild,
    /// Strength of the muscles of each side, 1 = average.
    pub strength: FaceStrength,
    /// How they smile.
    pub smile: SmileHabit,
}

/// Strength per muscle group, `[left, right]`, 1 = average.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceStrength {
    /// Forehead: raising and knitting the brows.
    pub brows: [f32; 2],
    /// Around the eyes.
    pub eyes: [f32; 2],
    /// Pulling the mouth's corners up.
    pub smile: [f32; 2],
    /// Everything else around nose, mouth and chin.
    pub mouth: [f32; 2],
}

impl FaceTissue {
    /// The average face: moves exactly as scanned.
    pub const AVERAGE: Self = Self {
        build: FaceBuild { estrogen: 0.5, testosterone: 0.475, age_years: 32.0, body_fat: 0.225, muscle: 1.0 },
        strength: FaceStrength { brows: [1.0; 2], eyes: [1.0; 2], smile: [1.0; 2], mouth: [1.0; 2] },
        smile: SmileHabit { open: 0.0, wide: 0.0, tuck: 0.0, eyes: 0.0, neck: 0.0 },
    };

    /// Someone's own muscles and habits, the same every time for a `seed`.
    #[must_use]
    pub fn of(seed: u64, build: FaceBuild) -> Self {
        let mut r = Rng::new(seed ^ 0x005A_11E5);
        let mut pair = |spread: f32, lopsided: f32| {
            let both = 1.0 + spread * r.normal().clamp(-1.6, 1.6);
            let side = lopsided * r.normal().clamp(-1.8, 1.8);
            [both + side, both - side]
        };
        let strength = FaceStrength {
            brows: pair(0.14, 0.07),
            eyes: pair(0.10, 0.03),
            // Lips are 1.6 times as uneven in a full smile as at rest (108 people
            // filmed: "Fluctuating asymmetry of dynamic smiles", birmingham.elsevierpure.com
            // file 70614446). Resting faces differ by about 1 mm, so the smile has
            // to add about 1.2 mm.
            smile: pair(0.12, 0.10),
            mouth: pair(0.12, 0.04),
        };
        let mut some = |often: f32, most: f32| {
            let v = r.uniform();
            most * ((v - (1.0 - often)) / often).max(0.0)
        };
        // Lips either stay closed or part clearly: a slit looks like a mistake.
        let teeth = some(0.4, 0.3);
        let smile = SmileHabit {
            open: if teeth > 0.0 { 0.35 + teeth } else { 0.0 },
            wide: some(0.5, 0.8) - some(0.5, 0.45),
            tuck: some(0.6, 0.45),
            eyes: some(0.7, 0.3),
            neck: 0.25 + some(0.8, 0.75),
        };
        Self { build, strength, smile }
    }

    /// The person's own ([`FaceBuild::of`] and their seed).
    #[must_use]
    pub fn of_person(person: &Person) -> Self {
        Self::of(person.recipe.seed, FaceBuild::of(&person.recipe))
    }

    /// What the muscles really do when this person means `m`: each side pulls
    /// with its own strength.
    #[must_use]
    pub fn act(&self, m: &FaceMuscles) -> FaceMuscles {
        let mut out = *m;
        for k in 0..2 {
            let (brows, eyes) = (self.strength.brows[k], self.strength.eyes[k]);
            let mouth = self.strength.mouth[k];
            out.frontalis_inner[k] *= brows;
            out.frontalis_outer[k] *= brows;
            out.corrugator[k] *= brows;
            out.orbicularis_oculi[k] *= eyes;
            out.zygomaticus_major[k] *= self.strength.smile[k];
            out.levator_labii_alaeque_nasi[k] *= mouth;
            out.levator_labii[k] *= mouth;
            out.buccinator[k] *= mouth;
            out.depressor_anguli_oris[k] *= mouth;
            out.depressor_labii[k] *= mouth;
            out.risorius[k] *= mouth;
            out.orbicularis_oris[k] *= mouth;
            out.funnel[k] *= mouth;
            out.zygomaticus_minor[k] *= mouth;
            out.cheek_raiser[k] *= eyes;
        }
        out
    }

    /// Weights of [`FaceTissue::shapes`] when this person means `m`, habits
    /// included. The eyes rest as this face's own do.
    #[must_use]
    pub fn weights(&self, m: &FaceMuscles) -> [f32; FACE_SHAPES] {
        let m = self.act(m);
        let h = &self.smile;
        let mut calm = m;
        calm.zygomaticus_major = [0.0; 2];
        let smile = m.zygomaticus_major.map(|v| v.clamp(0.0, 1.2));
        for k in 0..2 {
            let s = smile[k].min(1.0);
            // The scanned smiles lift lip, cheek and lower lid themselves; more
            // on top folds the skin, and lids over the iris look sleepy.
            calm.levator_labii[k] *= 1.0 - s;
            calm.orbicularis_oculi[k] = m.orbicularis_oculi[k] * (1.0 - 0.6 * s) + h.eyes * s * s;
            calm.levator_palpebrae[k] = m.levator_palpebrae[k] + 0.2 * s;
            calm.buccinator[k] = m.buccinator[k] + h.tuck * s;
        }
        // A wink takes the ring around the eye: the brow comes down and the
        // cheek up to meet it.
        for (k, one) in crate::lid_seal::wink(&m).into_iter().enumerate() {
            calm.orbicularis_oculi[k] = calm.orbicularis_oculi[k].max(0.55 * one);
            calm.cheek_raiser[k] = calm.cheek_raiser[k].max(0.6 * one);
            calm.frontalis_outer[k] *= 1.0 - one;
        }
        // Both halves of the lips part together. That opens the jaw enough.
        let lift = 0.5 * (m.levator_labii[0] + m.levator_labii[1]);
        let both = 0.5 * (smile[0] + smile[1]);
        // The trace of a smile on a resting face shows no teeth.
        let open = h.open * (4.0 * (both - crate::lip_seal::RESTING_SMILE)).clamp(0.0, 1.0);
        let part = (open + 2.4 * lift).min(0.85);
        calm.jaw_open *= 1.0 - 0.8 * both.min(1.0) * part;
        let mut w = calm.mhr_weights();
        for (k, up) in calm.levator_palpebrae.into_iter().enumerate() {
            w[[EXPR_BLINK_LEFT, EXPR_BLINK_RIGHT][k]] -=
                FaceMuscles::LID_REST * (1.0 - up.clamp(0.0, 1.0));
        }
        for k in 0..2 {
            w[SMILE[k]] = smile[k];
            w[SMILE_OPEN[k]] = both * part;
            w[SMILE_WIDE[k]] = smile[k] * h.wide;
        }
        for t in &TOGETHER {
            // A smile has its own scan, which already is the whole of it.
            let shares = [0, 1].map(|k| t.share(&w, k) * (1.0 - smile[k].min(1.0)));
            for k in 0..2 {
                w[t.at[k]] = shares[k];
            }
        }
        w
    }

    /// Depth and fat of the soft tissue at each skin vertex of a person, head
    /// and front of the neck; elsewhere `None`.
    #[must_use]
    pub fn depths(&self) -> Vec<Option<SoftDepth>> {
        let base = &Basis::builtin().base;
        base.iter()
            .map(|&p| {
                let m = Vec3::from(p) * 100.0;
                (m.y > 140.0 && m.x.abs() < 10.0).then(|| {
                    let (depth, fat) = depth_at(m);
                    let own = depth * self.thicker(fat);
                    let fat = 1.0 - depth * (1.0 - fat) / own.max(depth * (1.0 - fat));
                    SoftDepth { depth_m: own * 0.001, fat }
                })
            })
            .collect()
    }

    /// Tissue depth of this build against the average, where `fat` of the
    /// average depth is fat.
    fn thicker(&self, fat: f32) -> f32 {
        let (b, a) = (&self.build, &Self::AVERAGE.build);
        // The face holds about two thirds of the change the body does.
        let more = 0.65 * (b.body_fat.clamp(0.05, 0.5) / a.body_fat - 1.0);
        let muscle = 0.25 * (b.muscle.clamp(0.4, 2.0) - 1.0);
        // Fat pads thin out with age.
        let old = 0.2 * ((b.age_years - 40.0) / 40.0).clamp(0.0, 1.3);
        (1.0 + fat * (more - old) + (1.0 - fat) * muscle).max(0.35)
    }

    /// Skin grip against a 32-year-old's: old skin hangs loose.
    fn grip(&self) -> f32 {
        1.0 - 0.35 * ((self.build.age_years - 32.0) / 50.0).clamp(-0.2, 1.1)
    }

    /// This person's own expression shapes, for [`Person::set_face_shapes`].
    /// `rest` is their finished rest skin (any unit of length, `scale` of it
    /// to a metre of the mean head).
    #[must_use]
    pub fn shapes(&self, rest: &[[f32; 3]], scale: f32) -> SparseBlock {
        let sheet = Sheet::builtin();
        let b = Basis::builtin();
        let n = sheet.vertex.len();
        // The average person's skin, and this one's.
        let k0: Vec<f32> = sheet.tissue.iter().map(|t| 1.0 / t.0).collect();
        let k1: Vec<f32> =
            sheet.tissue.iter().map(|t| self.grip() / (t.0 * self.thicker(t.1))).collect();
        let normals = {
            let p: Vec<Vec3> = rest.iter().map(|&p| Vec3::from(p) / scale).collect();
            let all = vertex_normals(&p, &b.triangles);
            sheet.vertex.iter().map(|&v| all[v as usize]).collect::<Vec<_>>()
        };
        let same = k0.iter().zip(&k1).all(|(a, b)| (a - b).abs() < 1e-5);
        let mut out = SparseBlock { index: sheet.vertex.clone(), shapes: Vec::new() };
        let own = |shape: &Vec<Vec3>| -> Vec<[f32; 3]> {
            let mut u = shape.clone();
            if !same {
                // K1 (u + d) = K0 u, so d answers only for the difference.
                let pull: Vec<Vec3> = (0..n).map(|i| u[i] * (k0[i] - k1[i])).collect();
                let d = sheet.solve(&k1, &pull);
                let before = sheet.squeeze(&u);
                for (u, d) in u.iter_mut().zip(d) {
                    *u += d;
                }
                // Fat keeps its volume: squeezed skin bulges by its depth.
                let after = sheet.squeeze(&u);
                for i in 0..n {
                    let (depth, fat) = sheet.tissue[i];
                    let own = depth * self.thicker(fat);
                    let push = fat * 0.01 * (own * after[i] - depth * before[i]);
                    u[i] += normals[i] * push.clamp(-0.004, 0.004);
                }
            }
            u.iter().map(|u| u.to_array()).collect()
        };
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        out.shapes = std::thread::scope(|scope| {
            let parts: Vec<_> = sheet
                .shapes
                .chunks(sheet.shapes.len().div_ceil(threads))
                .map(|part| scope.spawn(|| part.iter().map(&own).collect::<Vec<_>>()))
                .collect();
            parts.into_iter().flat_map(|p| p.join().expect("a face shape")).collect()
        });
        self.neck(sheet, &k1, &mut out);
        close_lids(rest, scale, sheet, &mut out);
        out
    }

    /// Gives `person` these shapes, once their face is finished. Set faces
    /// with [`FaceTissue::set_face`] afterwards.
    pub fn give(&self, person: &mut Person) {
        let shapes = self.shapes(&person.body.rest_positions, person.head_scale());
        person.set_face_shapes(Some(std::sync::Arc::new(shapes)));
    }

    /// Shows `m` on a person who has this tissue ([`FaceTissue::give`]).
    pub fn set_face(&self, person: &mut Person, m: &FaceMuscles) {
        person.set_face_weights(self.weights(m));
    }

    /// The platysma: a smile and stretched lips draw the neck's skin up.
    fn neck(&self, sheet: &Sheet, k1: &[f32], out: &mut SparseBlock) {
        if self.smile.neck <= 0.0 {
            return;
        }
        let base = &Basis::builtin().base;
        for (k, side) in [1.0_f32, -1.0].into_iter().enumerate() {
            let pull: Vec<Vec3> = sheet
                .vertex
                .iter()
                .zip(k1)
                .map(|(&v, k1)| {
                    let m = Vec3::from(base[v as usize]) * 100.0;
                    let r = Vec3::new((m.x * side - 3.6) / 3.4, (m.y - 148.2) / 4.4, (m.z - 7.5) / 5.5);
                    let w = (1.0 - r.length_squared()).max(0.0).powi(2);
                    Vec3::new(0.25 * side, 1.0, 0.2) * w * k1 * 0.0045
                })
                .collect();
            let d = sheet.solve(k1, &pull);
            for (shape, amount) in [(SMILE[k], 1.0), (42 + k, 0.8)] {
                for (o, d) in out.shapes[shape].iter_mut().zip(&d) {
                    *o = (Vec3::from(*o) + *d * self.smile.neck * amount).to_array();
                }
            }
        }
    }
}

/// Gives the blink shapes the reach these eyes need: wider open eyes, longer
/// travel.
fn close_lids(rest: &[[f32; 3]], scale: f32, sheet: &Sheet, out: &mut SparseBlock) {
    let Ok(rig) = crate::people_bridge::face_rig() else {
        return;
    };
    let gap = |eye: &crate::face_space::EyeOpening, at: &dyn Fn(u32) -> Vec3| {
        let mid = |ids: &[u32]| {
            let n = ids.len();
            let part = &ids[n / 3..(2 * n / 3).max(n / 3 + 1)];
            part.iter().map(|&i| at(i).y).sum::<f32>() / part.len() as f32
        };
        mid(&eye.upper) - mid(&eye.lower)
    };
    for eye in &rig.eyes {
        if eye.upper.len() < 3 || eye.lower.len() < 3 {
            continue;
        }
        let k = if eye.side > 0.0 { EXPR_BLINK_LEFT } else { EXPR_BLINK_RIGHT };
        let shape = &out.shapes[k];
        let closing = |i: u32| sheet.slot(i).map_or(Vec3::ZERO, |s| Vec3::from(shape[s]));
        let travel = -gap(eye, &closing);
        let own = gap(eye, &|i| Vec3::from(rest[i as usize]) / scale);
        if travel <= 1e-4 || own <= 1e-4 {
            continue;
        }
        // The lids just meet; the scanned blink leaves a slit.
        let gain = ((own - 0.0003) / travel).clamp(0.5, 3.0);
        for d in &mut out.shapes[k] {
            *d = d.map(|x| x * gain);
        }
        // A smile narrows the eyes by a share of their own opening, so narrow
        // eyes do not shut: the lids take back the rest.
        let mean = gap(eye, &|i| Vec3::from(Basis::builtin().base[i as usize]));
        let keep = 0.55 * (own / mean).min(1.0);
        let blink = out.shapes[k].clone();
        for shape in SMILE.into_iter().chain(SMILE_OPEN).chain(SMILE_WIDE) {
            let moved = |i: u32| sheet.slot(i).map_or(Vec3::ZERO, |s| Vec3::from(out.shapes[shape][s]));
            let back = (1.0 - keep) * -gap(eye, &moved) / (travel * gain);
            for (d, b) in out.shapes[shape].iter_mut().zip(&blink) {
                *d = (Vec3::from(*d) - Vec3::from(*b) * back).to_array();
            }
        }
    }
}

fn depth_at(m: Vec3) -> (f32, f32) {
    let q = Vec3::new(m.x.abs(), m.y, m.z);
    let (mut depth, mut fat, mut sum) = (0.0, 0.0, 0.0);
    for (p, d, f) in DEPTHS {
        let w = 1.0 / (q.distance_squared(p) + 0.6).powi(2);
        (depth, fat, sum) = (depth + w * d, fat + w * f, sum + w);
    }
    (depth / sum, fat / sum)
}

/// The elastic skin of the average head.
struct Sheet {
    /// Skin vertices that can move.
    vertex: Vec<u32>,
    /// Place of each skin vertex in `vertex`, or `u32::MAX`.
    slots: Vec<u32>,
    /// Neighbours in `vertex` order: start of each row, then `(slot, weight)`.
    /// The sheet's edge holds still.
    rows: Vec<u32>,
    links: Vec<(u32, f32)>,
    /// Sum of each row's weights, held neighbours included.
    total: Vec<f32>,
    /// Gradient of each corner of each triangle: slots, `grad` vectors (1/m)
    /// and area share.
    corners: Vec<([u32; 3], [Vec3; 3], f32)>,
    area: Vec<f32>,
    /// Depth against 10 mm, and fat share.
    tissue: Vec<(f32, f32)>,
    /// How the average face moves, per expression shape and slot.
    shapes: Vec<Vec<Vec3>>,
}

impl Sheet {
    fn builtin() -> &'static Self {
        static S: std::sync::OnceLock<Sheet> = std::sync::OnceLock::new();
        S.get_or_init(Self::new)
    }

    fn slot(&self, v: u32) -> Option<usize> {
        self.slots.get(v as usize).filter(|s| **s != u32::MAX).map(|s| *s as usize)
    }

    fn new() -> Self {
        let b = Basis::builtin();
        let pos: Vec<Vec3> = b.base.iter().map(|&p| Vec3::from(p)).collect();
        let mut moves = vec![false; pos.len()];
        let scans = &ScanFaces::builtin().expressions;
        for &v in b.expressions.index.iter().chain(&scans.index) {
            moves[v as usize] = true;
        }
        for (m, p) in moves.iter_mut().zip(&pos) {
            *m |= (1.42..1.56).contains(&p.y) && p.z > 0.0 && p.x.abs() < 0.09;
        }
        let vertex: Vec<u32> = (0..pos.len() as u32).filter(|&v| moves[v as usize]).collect();
        let mut slots = vec![u32::MAX; pos.len()];
        for (i, &v) in vertex.iter().enumerate() {
            slots[v as usize] = i as u32;
        }
        // Cotangent weights, floored so thin triangles stay stable.
        let mut link: Vec<std::collections::BTreeMap<u32, f32>> = vec![Default::default(); vertex.len()];
        let mut total = vec![0.0_f32; vertex.len()];
        let mut area = vec![0.0_f32; vertex.len()];
        let mut corners = Vec::new();
        for t in &b.triangles {
            let p = t.map(|i| pos[i as usize]);
            let cross = (p[1] - p[0]).cross(p[2] - p[0]);
            let double = cross.length();
            if double < 1e-10 || t.iter().all(|&i| slots[i as usize] == u32::MAX) {
                continue;
            }
            let normal = cross / double;
            let grad = std::array::from_fn(|k| normal.cross(p[(k + 2) % 3] - p[(k + 1) % 3]) / double);
            corners.push((t.map(|i| slots[i as usize]), grad, double / 6.0));
            for k in 0..3 {
                let (i, j) = (slots[t[(k + 1) % 3] as usize], slots[t[(k + 2) % 3] as usize]);
                let (a, c) = (p[(k + 1) % 3] - p[k], p[(k + 2) % 3] - p[k]);
                let w = (0.5 * a.dot(c) / double).clamp(0.02, 3.0);
                for (i, j) in [(i, j), (j, i)] {
                    if i != u32::MAX {
                        total[i as usize] += w;
                        if j != u32::MAX {
                            *link[i as usize].entry(j).or_default() += w;
                        }
                    }
                }
                if slots[t[k] as usize] != u32::MAX {
                    area[slots[t[k] as usize] as usize] += double / 6.0;
                }
            }
        }
        let mut rows = vec![0];
        let mut links = Vec::new();
        for l in link {
            links.extend(l);
            rows.push(links.len() as u32);
        }
        let tissue = vertex
            .iter()
            .map(|&v| {
                let (d, f) = depth_at(pos[v as usize] * 100.0);
                (d * 0.1, f)
            })
            .collect();
        let spread = |index: &[u32], shape: &[[f32; 3]]| {
            let mut u = vec![Vec3::ZERO; vertex.len()];
            for (&v, d) in index.iter().zip(shape) {
                u[slots[v as usize] as usize] = Vec3::from(*d);
            }
            u
        };
        let mut shapes: Vec<Vec<Vec3>> =
            b.expressions.shapes.iter().map(|s| spread(&b.expressions.index, s)).collect();
        let scan = |e: ScanExpression| spread(&scans.index, &scans.shapes[e as usize]);
        shapes.resize(FACE_SHAPES, vec![Vec3::ZERO; vertex.len()]);
        let closed = scan(ScanExpression::Smile);
        let half = |to: &[Vec3], from: Option<&[Vec3]>, side: f32| -> Vec<Vec3> {
            (0..to.len())
                .map(|i| {
                    let x = pos[vertex[i] as usize].x * side;
                    let t = ((x + 0.012) / 0.024).clamp(0.0, 1.0);
                    (to[i] - from.map_or(Vec3::ZERO, |f| f[i])) * (t * t * (3.0 - 2.0 * t))
                })
                .collect()
        };
        for (k, side) in [1.0, -1.0].into_iter().enumerate() {
            shapes[SMILE[k]] = half(&closed, None, side);
            shapes[SMILE_OPEN[k]] = half(&scan(ScanExpression::Happy), Some(&closed), side);
            shapes[SMILE_WIDE[k]] = half(&scan(ScanExpression::SmileWide), Some(&closed), side);
        }
        for t in &TOGETHER {
            let mut rest = scan(t.scan);
            for &(at, far) in t.parts {
                // The jaw is one shape for both sides.
                let sides = if at[0] == at[1] { 1 } else { 2 };
                for &k in &at[..sides] {
                    for (r, d) in rest.iter_mut().zip(&shapes[k]) {
                        *r -= *d * far;
                    }
                }
            }
            // The lids have their own way of closing.
            for (r, &v) in rest.iter_mut().zip(&vertex) {
                let m = pos[v as usize] * 100.0;
                let near = ((m.x.abs() - 3.2) / 2.3).hypot((m.y - 162.2) / 1.5);
                *r *= ((near - 0.75) / 0.6).clamp(0.0, 1.0);
            }
            for (k, side) in [1.0, -1.0].into_iter().enumerate() {
                shapes[t.at[k]] = half(&rest, None, side);
            }
        }
        Self { vertex, slots, rows, links, total, corners, area, tissue, shapes }
    }

    /// Solves `(spread^2 L + area k) d = area pull` for the skin's move `d`.
    fn solve(&self, k: &[f32], pull: &[Vec3]) -> Vec<Vec3> {
        let n = self.vertex.len();
        let mu = (SPREAD_CM * 0.01).powi(2);
        let diagonal: Vec<f32> =
            (0..n).map(|i| mu * self.total[i] + self.area[i] * k[i] + 1e-12).collect();
        let times = |x: &[Vec3], out: &mut [Vec3]| {
            for i in 0..n {
                let row = &self.links[self.rows[i] as usize..self.rows[i + 1] as usize];
                let near: Vec3 = row.iter().map(|&(j, w)| x[j as usize] * w).sum();
                out[i] = x[i] * diagonal[i] - near * mu;
            }
        };
        let dot = |a: &[Vec3], b: &[Vec3]| -> f32 {
            a.iter().zip(b).map(|(a, b)| f64::from(a.dot(*b))).sum::<f64>() as f32
        };
        let mut x = vec![Vec3::ZERO; n];
        let mut r: Vec<Vec3> = pull.iter().zip(&self.area).map(|(p, a)| *p * *a).collect();
        let mut z: Vec<Vec3> = r.iter().zip(&diagonal).map(|(r, d)| *r / *d).collect();
        let mut p = z.clone();
        let mut ap = vec![Vec3::ZERO; n];
        let mut rz = dot(&r, &z);
        let stop = rz * 1e-6;
        for _ in 0..200 {
            if rz <= stop || rz <= 0.0 {
                break;
            }
            times(&p, &mut ap);
            let a = rz / dot(&p, &ap).max(f32::MIN_POSITIVE);
            for i in 0..n {
                x[i] += p[i] * a;
                r[i] -= ap[i] * a;
                z[i] = r[i] / diagonal[i];
            }
            let next = dot(&r, &z);
            let beta = next / rz;
            rz = next;
            for i in 0..n {
                p[i] = z[i] + p[i] * beta;
            }
        }
        x
    }

    /// How much the skin's area shrinks at each vertex when it moves by `u`
    /// (0.1 = 10 % less), evened out over the thickness of the fat.
    fn squeeze(&self, u: &[Vec3]) -> Vec<f32> {
        let n = self.vertex.len();
        let mut out = vec![0.0_f32; n];
        for (slots, grad, a) in &self.corners {
            let mut div = 0.0;
            for (s, g) in slots.iter().zip(grad) {
                if *s != u32::MAX {
                    div += u[*s as usize].dot(*g);
                }
            }
            for s in slots {
                if *s != u32::MAX {
                    out[*s as usize] -= div * a;
                }
            }
        }
        for (o, a) in out.iter_mut().zip(&self.area) {
            *o /= a.max(1e-9);
        }
        for _ in 0..12 {
            let last = out.clone();
            for (i, o) in out.iter_mut().enumerate() {
                let row = &self.links[self.rows[i] as usize..self.rows[i + 1] as usize];
                let (s, w) = row.iter().fold((0.0, 0.0), |(s, w), &(j, l)| (s + last[j as usize] * l, w + l));
                if w > 0.0 {
                    *o = 0.5 * (*o + s / w);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_people::{Expression, PersonRecipe};

    fn base() -> &'static [[f32; 3]] {
        &Basis::builtin().base
    }

    fn most(a: &SparseBlock, k: usize, keep: impl Fn(Vec3) -> bool) -> f32 {
        let at = |i: usize| Vec3::from(base()[a.index[i] as usize]) * 100.0;
        (0..a.index.len())
            .filter(|&i| keep(at(i)))
            .map(|i| Vec3::from(a.shapes[k][i]).length())
            .fold(0.0, f32::max)
    }

    #[test]
    fn the_average_face_moves_as_scanned() {
        let own = FaceTissue::AVERAGE.shapes(base(), 1.0);
        let b = &Basis::builtin().expressions;
        for (k, (a, s)) in own.shapes.iter().zip(&b.shapes).enumerate() {
            if [EXPR_BLINK_LEFT, EXPR_BLINK_RIGHT].contains(&k) || SCANNED.contains(&k) {
                continue;
            }
            for (&v, d) in b.index.iter().zip(s) {
                let i = own.index.binary_search(&v).unwrap();
                assert!(Vec3::from(a[i]).distance(Vec3::from(*d)) < 2e-5);
            }
        }
    }

    #[test]
    fn full_cheeks_move_more_and_everything_stays_sound() {
        let at = |body_fat: f32| {
            let build = FaceBuild { body_fat, ..FaceTissue::AVERAGE.build };
            FaceTissue { build, ..FaceTissue::AVERAGE }.shapes(base(), 1.0)
        };
        let cheek = |m: Vec3| m.distance(Vec3::new(4.8, 157.8, 11.6)) < 1.5;
        let (lean, full) = (at(0.1), at(0.42));
        let (l, f) = (most(&lean, 32, cheek), most(&full, 32, cheek));
        assert!(f > 1.1 * l, "{l} {f}");
        for k in 0..72 {
            let (own, all) = (most(&full, k, |_| true), most(&at(0.225), k, |_| true));
            assert!(own < 1.6 * all + 0.002, "shape {k}: {own} for {all}");
        }
    }

    #[test]
    fn muscles_together_reach_the_scanned_expression() {
        let own = FaceTissue::AVERAGE.shapes(base(), 1.0);
        let scans = &ScanFaces::builtin().expressions;
        for t in &TOGETHER {
            let mut w = [0.0; FACE_SHAPES];
            for &(at, far) in t.parts {
                w[at[0]] = far;
                w[at[1]] = far;
            }
            let miss = |w: &[f32; FACE_SHAPES]| -> f32 {
                let mut skin = vec![[0.0; 3]; base().len()];
                own.add_into(&mut skin, w, 1.0);
                let s = &scans.shapes[t.scan as usize];
                let far = scans.index.iter().zip(s).map(|(&v, d)| {
                    // Cheeks, mouth and brows; the lids are left out.
                    let m = Vec3::from(base()[v as usize]) * 100.0;
                    if m.z < 6.0 || (159.5..164.8).contains(&m.y) || m.y < 149.0 {
                        return 0.0;
                    }
                    Vec3::from(skin[v as usize]).distance_squared(Vec3::from(*d))
                });
                far.sum::<f32>()
            };
            let alone = miss(&w);
            for k in 0..2 {
                w[t.at[k]] = t.share(&w, k);
                assert!(w[t.at[k]] > 0.999);
            }
            let both = miss(&w);
            assert!(both < 0.02 * alone, "{:?}: {both} of {alone}", t.scan);
        }
    }

    #[test]
    fn one_muscle_alone_moves_as_before() {
        let t = FaceTissue::AVERAGE;
        for m in [
            FaceMuscles { jaw_open: 1.0, ..Default::default() },
            FaceMuscles { corrugator: [1.0; 2], ..Default::default() },
            FaceMuscles { zygomaticus_major: [1.0; 2], levator_labii: [1.0; 2], ..Default::default() },
        ] {
            assert!(t.weights(&m)[76..].iter().all(|w| *w == 0.0));
        }
        let snarl = FaceMuscles {
            levator_labii_alaeque_nasi: [1.0, 0.0],
            levator_labii: [1.0, 0.0],
            corrugator: [1.0, 0.0],
            depressor_labii: [0.5, 0.0],
            ..Default::default()
        };
        let w = t.weights(&snarl);
        assert!(w[78] > 0.9 && w[79] == 0.0, "{} {}", w[78], w[79]);
    }

    #[test]
    #[ignore = "timing"]
    fn cost() {
        let t = FaceTissue::of(3, FaceBuild::typical(1.0));
        let _ = t.shapes(base(), 1.0);
        let now = std::time::Instant::now();
        let _ = t.shapes(base(), 1.0);
        println!("{:?} per person", now.elapsed());
    }

    #[test]
    fn a_smile_reaches_the_neck() {
        let mut t = FaceTissue::AVERAGE;
        t.smile.neck = 1.0;
        let s = t.shapes(base(), 1.0);
        let neck = most(&s, 32, |m| m.y < 149.0 && m.x > 1.0);
        assert!((0.001..0.006).contains(&neck), "{neck}");
    }

    #[test]
    fn people_smile_differently_and_the_same_person_alike() {
        let build = FaceBuild::typical(0.0);
        let smile = Expression::Smile.muscles();
        let acts: Vec<_> = (0..12).map(|s| FaceTissue::of(s, build).weights(&smile)).collect();
        for (i, a) in acts.iter().enumerate() {
            assert_eq!(*a, FaceTissue::of(i as u64, build).weights(&smile));
            assert!(acts[..i].iter().all(|b| b != a));
            // One side may lag well behind, as in life, but both smile.
            assert!([a[32], a[33]].iter().all(|w| (0.4..1.0).contains(w)), "{} {}", a[32], a[33]);
        }
    }

    #[test]
    fn wide_eyes_still_close() {
        let recipe = PersonRecipe::woman(5, 1.68, 60.0);
        let mut p = crate::people_bridge::persona_person(&recipe).unwrap();
        crate::face_control::FaceControls::parse("eye_scale=1,upper_lid=1").unwrap().apply(&mut p).unwrap();
        let rig = crate::people_bridge::face_rig().unwrap();
        let gap = |p: &Person| {
            let v = p.rest_skin();
            let eye = &rig.eyes[0];
            let mid = |ids: &[u32]| {
                let part = &ids[ids.len() / 3..2 * ids.len() / 3];
                part.iter().map(|&i| v[i as usize][1]).sum::<f32>() / part.len() as f32
            };
            mid(&eye.upper) - mid(&eye.lower)
        };
        p.set_face(&Expression::Blink.muscles());
        let before = gap(&p);
        let own = FaceTissue::of_person(&p);
        own.give(&mut p);
        own.set_face(&mut p, &Expression::Blink.muscles());
        let after = gap(&p);
        assert!(before > 0.003 && after.abs() < 0.0015, "{before} {after}");
    }
}
