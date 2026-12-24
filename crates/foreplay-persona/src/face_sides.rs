// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The small differences between the left and the right side of a real face.
//!
//! [`natural_sides`] gives one person's own differences as [`FaceControls`],
//! so they go on top of any finished face, show up in Face Studio and save as
//! text. The skin's own unevenness is [`crate::FaceParams::uneven`]. [`SideDifference::of`] measures a face in millimetres.
//!
//! What is copied from nature:
//! * how much: about 1 mm between the sides on average, from half to almost
//!   twice that between people (3D scans: Chou et al. 2019,
//!   doi:10.3390/jcm8050648; Patel et al. 2015, doi:10.1186/s40510-015-0106-9);
//! * where: most at the jaw and chin, least at the forehead (Wu et al. 2022,
//!   doi:10.1186/s12903-022-02315-x);
//! * together: parts do not differ at random. A chin off to one side goes with
//!   a brow and upper face that give way to the other (Ekrami et al. 2020,
//!   doi:10.3390/sym12030348).
//!
//! How strongly each control takes part is our own choice, set so that whole
//! faces come out at those sizes.

use bevy_math::{Mat3, Vec3};
use foreplay_people::Person;
use foreplay_people::basis::Basis;
use foreplay_people::person::Rng;

use crate::face_control::{FaceControls, Side};

/// Millimetres of difference of a typical face.
pub const TYPICAL_MM: f32 = 0.95;

/// Growth that several parts share: the jaw swings to one side, one half sits
/// higher, one half is broader.
const TRENDS: usize = 3;

/// A control, its share of each trend, and how much it does on its own.
struct Part(&'static str, [f32; TRENDS], f32);

/// Moved as one: positive is to the person's left, or left side up.
const MIDLINE: [Part; 6] = [
    Part("jaw_side", [0.115, 0.0, 0.0], 0.035),
    Part("jaw_tilt", [0.05, 0.07, 0.0], 0.05),
    Part("mouth_side", [0.13, 0.0, 0.0], 0.09),
    Part("mouth_tilt", [0.05, 0.16, 0.0], 0.13),
    Part("nose_shift", [0.10, 0.0, 0.0], 0.17),
    Part("nose_bend", [-0.08, 0.0, 0.0], 0.24),
];

/// Set apart left against right: positive is more on the left.
const PAIRED: [Part; 19] = [
    Part("brow_up", [-0.07, 0.12, 0.0], 0.11),
    Part("brow_turn", [0.0, 0.0, 0.0], 0.10),
    Part("brow_arch", [0.0, 0.0, 0.0], 0.14),
    Part("brow_ridge", [-0.08, 0.0, 0.08], 0.05),
    Part("eye_up", [-0.03, 0.10, 0.0], 0.05),
    Part("eye_forward", [-0.05, 0.0, 0.05], 0.04),
    Part("upper_lid", [0.0, 0.0, 0.0], 0.13),
    Part("lid_crease", [0.0, 0.0, 0.0], 0.22),
    Part("outer_corner_up", [0.0, 0.0, 0.0], 0.13),
    Part("cheekbone_arch", [-0.07, 0.0, 0.12], 0.05),
    Part("cheekbone_forward", [-0.06, 0.0, 0.10], 0.06),
    Part("cheek_fullness", [0.0, 0.0, 0.16], 0.10),
    Part("smile_fold", [0.0, 0.0, 0.10], 0.18),
    Part("jaw_corner", [0.0, 0.0, 0.20], 0.12),
    Part("jaw_height", [0.0, -0.10, 0.0], 0.08),
    Part("nostril_height", [0.0, 0.08, 0.0], 0.18),
    Part("mouth_corner", [0.0, 0.05, 0.0], 0.14),
    Part("ear_height", [0.0, 0.10, 0.0], 0.18),
    Part("ear_out", [0.0, 0.0, 0.0], 0.22),
];

/// Brow hair, set apart like [`PAIRED`]: one brow a little fuller or lower at
/// its tail.
const BROW_HAIR: [Part; 3] = [
    Part("brow_thick", [0.0, 0.0, 0.0], 0.13),
    Part("brow_dense", [0.0, 0.0, 0.0], 0.13),
    Part("brow_tail_drop", [0.0, 0.0, 0.0], 0.15),
];

/// The left-right differences someone was born with, the same every time for a
/// `seed`. An `amount` of 1 is like real people (who differ in it too), 0 is a
/// perfect mirror image. Above 1.5 a face starts to look injured.
#[must_use]
pub fn natural_sides(seed: u64, amount: f32) -> FaceControls {
    let mut r = Rng::new(seed ^ 0x51DE_5EED);
    // Most people are near the middle, a few clearly more uneven.
    let own = (0.33 * r.normal().clamp(-2.0, 2.0)).exp();
    let k = amount.clamp(0.0, 2.0) * own;
    let mut draw = || r.normal().clamp(-2.0, 2.0);
    let trends: [f32; TRENDS] = std::array::from_fn(|_| draw());
    let mut value = |p: &Part| {
        let shared: f32 = p.1.iter().zip(trends).map(|(a, b)| a * b).sum();
        k * (shared + p.2 * draw())
    };
    let mut out = FaceControls::default();
    let mut set = |name: &str, side: Side, v: f32| {
        let known = out.set_side(name, side, v);
        debug_assert!(known, "{name}");
    };
    for p in &MIDLINE {
        set(p.0, Side::Both, value(p));
    }
    for p in PAIRED.iter().chain(&BROW_HAIR) {
        let v = value(p);
        set(p.0, Side::Left, v);
        set(p.0, Side::Right, -v);
    }
    out
}

/// How far the two sides of a face are apart, in millimetres: the mean
/// distance between a point and its twin seen in a mirror. For the whole face
/// the mirror sits where it fits best; for the parts it is held by the upper
/// face, as in the studies, so a crooked jaw does not make a forehead crooked.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SideDifference {
    pub whole: f32,
    pub forehead: f32,
    pub eyes: f32,
    pub nose: f32,
    pub cheeks: f32,
    pub mouth: f32,
    pub jaw: f32,
}

impl SideDifference {
    /// Measures `positions` (any unit, `mm` of which make one millimetre), in
    /// the vertex order of the mean head `mean_cm`, feet on y = 0.
    #[must_use]
    pub fn of(mean_cm: &[Vec3], positions: &[Vec3], mm: f32) -> Self {
        const FLIP: Vec3 = Vec3::new(-1.0, 1.0, 1.0);
        let face: Vec<usize> = (0..mean_cm.len().min(positions.len()))
            .filter(|&i| {
                let p = mean_cm[i];
                // Skin from the hairline to the chin, in front of the ears.
                p.z > 6.0 && p.y > 150.8 && p.y < 169.5
            })
            .collect();
        // The mean head is its own mirror image, so twins are found there.
        let mut by_height = face.clone();
        by_height.sort_by(|&a, &b| mean_cm[a].y.total_cmp(&mean_cm[b].y));
        let mut pairs = Vec::with_capacity(face.len());
        for &i in &face {
            let q = mean_cm[i] * FLIP;
            let lo = by_height.partition_point(|&j| mean_cm[j].y < q.y - 0.02);
            let hi = by_height.partition_point(|&j| mean_cm[j].y <= q.y + 0.02);
            let near = |j: &&usize| (mean_cm[**j] - q).length_squared();
            let twin = by_height[lo..hi].iter().min_by(|a, b| near(a).total_cmp(&near(b)));
            if let Some(&j) = twin.filter(|j| near(j) < 4e-4) {
                pairs.push((i, positions[i] * FLIP, positions[j]));
            }
        }
        if pairs.is_empty() {
            return Self::default();
        }
        let gaps = best_mirror(&pairs, |_| true);
        let whole = gaps.iter().map(|g| g.length()).sum::<f32>() / gaps.len() as f32 / mm;
        let gaps = best_mirror(&pairs, |i| mean_cm[i].y > 161.5);
        let mean = |inside: &dyn Fn(Vec3) -> bool| {
            let (mut sum, mut n) = (0.0, 0);
            for (&(i, ..), g) in pairs.iter().zip(&gaps) {
                let p = mean_cm[i] * Vec3::new(if mean_cm[i].x < 0.0 { -1.0 } else { 1.0 }, 1.0, 1.0);
                if inside(p) {
                    sum += g.length();
                    n += 1;
                }
            }
            sum / n.max(1) as f32 / mm
        };
        let nose = |p: Vec3| p.x < 2.1 && p.y > 157.8 && p.y < 162.0;
        let eyes = |p: Vec3| !nose(p) && p.y > 161.0 && p.y < 163.8 && p.x < 5.2;
        let mouth = |p: Vec3| p.x < 3.0 && p.y > 154.3 && p.y <= 157.8;
        Self {
            whole,
            forehead: mean(&|p| p.y > 167.0),
            eyes: mean(&eyes),
            nose: mean(&nose),
            cheeks: mean(&|p| p.x > 3.0 && p.y > 155.5 && p.y < 161.0),
            mouth: mean(&mouth),
            jaw: mean(&|p| p.y <= 154.3),
        }
    }

    /// Measures a game person's own shape, without what the face is doing.
    #[must_use]
    pub fn of_person(person: &Person) -> Self {
        let mean: Vec<Vec3> = Basis::builtin().base.iter().map(|&p| Vec3::from(p) * 100.0).collect();
        let now: Vec<Vec3> = person.body.rest_positions.iter().map(|&p| Vec3::from(p)).collect();
        Self::of(&mean, &now, person.rest_height() / person.recipe.height_m / 1000.0)
    }
}

/// What is left between the mirrored points and their twins once the mirrored
/// face is moved and turned (small turns) so that the points that `hold` fit
/// their twins as well as they can.
fn best_mirror(pairs: &[(usize, Vec3, Vec3)], hold: impl Fn(usize) -> bool) -> Vec<Vec3> {
    let held: Vec<(Vec3, Vec3)> = pairs.iter().filter(|p| hold(p.0)).map(|p| (p.1, p.2)).collect();
    let n = held.len().max(1) as f32;
    let centre = held.iter().map(|p| p.0).sum::<Vec3>() / n;
    let shift = held.iter().map(|p| p.1 - p.0).sum::<Vec3>() / n;
    // Turn w: minimise sum |w x q - d|^2.
    let mut a = Mat3::ZERO;
    let mut b = Vec3::ZERO;
    for (m, t) in &held {
        let (q, d) = (*m - centre, *t - *m - shift);
        a += Mat3::from_diagonal(Vec3::splat(q.length_squared())) - Mat3::from_cols(q * q.x, q * q.y, q * q.z);
        b += q.cross(d);
    }
    let turn = a.inverse() * b;
    pairs.iter().map(|(_, m, t)| *t - *m - shift - turn.cross(*m - centre)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::face_cast::{cast_member, cast_person};

    fn with(amount: f32, seed: u64) -> SideDifference {
        let mut p = cast_person(cast_member("Sky v3").unwrap()).unwrap();
        natural_sides(seed, amount).apply(&mut p).unwrap();
        SideDifference::of_person(&p)
    }

    #[test]
    fn a_crowd_is_as_uneven_as_real_people() {
        let mut all: Vec<SideDifference> = (0..40).map(|s| with(1.0, s)).collect();
        all.sort_by(|a, b| a.whole.total_cmp(&b.whole));
        let mean = |f: fn(&SideDifference) -> f32| all.iter().map(f).sum::<f32>() / all.len() as f32;
        let whole = mean(|d| d.whole);
        assert!((whole - TYPICAL_MM).abs() < 0.12, "{whole} mm");
        assert!(all[2].whole > 0.35 && all[2].whole < 0.75, "{:?}", all[2]);
        assert!(all[37].whole > 1.2 && all[37].whole < 2.2, "{:?}", all[37]);
        // Jaw most, forehead least.
        let (jaw, forehead) = (mean(|d| d.jaw), mean(|d| d.forehead));
        assert!(jaw > 1.5 * whole && forehead < whole, "{jaw} {forehead}");
        for part in [mean(|d| d.eyes), mean(|d| d.nose), mean(|d| d.cheeks), mean(|d| d.mouth)] {
            assert!(part > forehead && part < jaw, "{part}: {forehead} .. {jaw}");
        }
    }

    #[test]
    fn nobody_changes_unless_asked() {
        assert!(natural_sides(7, 0.0).is_neutral());
        assert_eq!(natural_sides(7, 1.0), natural_sides(7, 1.0));
        assert_ne!(natural_sides(7, 1.0), natural_sides(8, 1.0));
        let text = natural_sides(7, 1.0).to_string();
        assert_eq!(FaceControls::parse(&text).unwrap(), natural_sides(7, 1.0));
    }

    #[test]
    fn a_mirror_image_measures_nothing_wherever_it_stands() {
        let mean: Vec<Vec3> = Basis::builtin().base.iter().map(|&p| Vec3::from(p) * 100.0).collect();
        let turned: Vec<Vec3> = mean
            .iter()
            .map(|p| bevy_math::Quat::from_rotation_y(0.004) * *p + Vec3::new(0.3, 0.0, 0.0))
            .collect();
        assert!(SideDifference::of(&mean, &mean, 0.1).whole < 0.01);
        assert!(SideDifference::of(&mean, &turned, 0.1).whole < 0.02);
        let pushed: Vec<Vec3> = mean
            .iter()
            .map(|p| *p + Vec3::X * if p.y < 154.0 { 0.2 } else { 0.0 })
            .collect();
        let d = SideDifference::of(&mean, &pushed, 0.1);
        assert!(d.jaw > 1.0 && d.jaw > 3.0 * d.eyes, "{d:?}");
    }
}
