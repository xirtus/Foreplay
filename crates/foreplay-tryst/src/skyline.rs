// SPDX-License-Identifier: MPL-2.0
//! What the land hides from the eye, for every system that decides what to draw.
//!
//! [`Skyline::look`] walks the ground outward from the eye in many directions and keeps, for each
//! direction and distance, the steepest line of sight the ground still blocks. Whether a thing is
//! behind a hill is then a few comparisons ([`Skyline::hides`]). It works on the CPU from the
//! height function alone, so nothing is read back from the graphics card and one skyline serves
//! instances, scatter and particles alike.
//!
//! It only ever says "hidden" when it is sure: ground counts as [`Skyline::MARGIN`] metres lower
//! than it is, and a thing is tested against the lowest skyline over its whole width.

use bevy_math::Vec3;
use std::f32::consts::TAU;

const TURNS: usize = 720;
const NEAR: f32 = 6.0;
const GROW: f32 = 1.08;

/// The ground's skyline around one eye. Empty (hides nothing) when the eye is under the ground.
#[derive(Clone, Debug, Default)]
pub struct Skyline {
    eye: Vec3,
    /// Distances walked, growing outward.
    steps: Vec<f32>,
    /// Per direction, per step: the steepest slope (rise over run) blocked up to there.
    slope: Vec<f32>,
}

impl Skyline {
    /// Metres the ground is taken to be lower than `height` says, for meshes coarser than it.
    pub const MARGIN: f32 = 1.5;

    /// The skyline seen from `eye` over ground of `height(x, z)`, out to `reach` metres.
    pub fn look(eye: Vec3, reach: f32, height: impl Fn(f32, f32) -> f32) -> Self {
        if !eye.is_finite() || !reach.is_finite() || reach < NEAR || height(eye.x, eye.z) > eye.y {
            return Self::default();
        }
        let steps: Vec<f32> = std::iter::successors(Some(NEAR), |d| Some(d * GROW)).take_while(|d| *d <= reach).collect();
        let mut slope = Vec::with_capacity(TURNS * steps.len());
        for k in 0..TURNS {
            let (s, c) = (k as f32 / TURNS as f32 * TAU).sin_cos();
            let mut top = f32::NEG_INFINITY;
            for &d in &steps {
                let h = height(eye.x + c * d, eye.z + s * d) - Self::MARGIN;
                top = top.max((h - eye.y) / d);
                slope.push(top);
            }
        }
        Self { eye, steps, slope }
    }

    /// True if the ground hides all of a ball at `at`.
    #[must_use]
    pub fn hides(&self, at: Vec3, radius: f32) -> bool {
        let n = self.steps.len();
        if n == 0 || !at.is_finite() || !radius.is_finite() || radius <= 0.0 {
            return false;
        }
        let d = at - self.eye;
        let far = d.x.hypot(d.z);
        if !far.is_finite() || far <= radius {
            return false;
        }
        let front = far - radius;
        // the last step that lies wholly in front of it
        let step = self.steps.partition_point(|s| *s < front);
        if step == 0 {
            return false;
        }
        let rise = d.y + radius;
        // the steepest line of sight to any part of it
        let steepest = if rise > 0.0 { rise / front } else { rise / (far + radius) };
        let mid = d.z.atan2(d.x) / TAU * TURNS as f32;
        let half = (radius / far).clamp(0.0, 1.0).asin() / TAU * TURNS as f32;
        let (lo, hi) = ((mid - half).floor() as i32, (mid + half).ceil() as i32);
        (lo..=hi).all(|k| self.slope[k.rem_euclid(TURNS as i32) as usize * n + step - 1] > steepest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hills(x: f32, z: f32) -> f32 {
        24.0 * (x * 0.021).sin() * (z * 0.017).cos() + 7.0 * (x * 0.06 + z * 0.045).sin()
    }

    #[test]
    fn nothing_that_can_be_seen_is_hidden() {
        let mut hidden = 0;
        let mut open = 0;
        for e in 0..6 {
            let (x, z) = (e as f32 * 61.0 - 150.0, e as f32 * -37.0 + 90.0);
            let eye = Vec3::new(x, hills(x, z) + 1.7 + e as f32 * 3.0, z);
            let sky = Skyline::look(eye, 1200.0, hills);
            for i in 0..1600 {
                let (px, pz) = ((i % 40) as f32 * 21.0 - 420.0, (i / 40) as f32 * 21.0 - 420.0);
                let r = 1.0 + (i % 7) as f32;
                let at = Vec3::new(px, hills(px, pz) + r * 0.7, pz);
                if !sky.hides(at, r) {
                    open += 1;
                    continue;
                }
                hidden += 1;
                // rays to points all over the ball must every one meet the ground
                for k in 0..60 {
                    let (a, y) = (k as f32 * 2.399, 1.0 - (k as f32 + 0.5) / 30.0);
                    let q = at + Vec3::new(a.cos() * (1.0 - y * y).sqrt(), y, a.sin() * (1.0 - y * y).sqrt()) * r;
                    let blocked = (1..2000).any(|s| {
                        let p = eye.lerp(q, s as f32 / 2000.0);
                        p.y < hills(p.x, p.z)
                    });
                    assert!(blocked || q.y < hills(q.x, q.z), "from {eye} the ball at {at} (radius {r}) shows at {q}");
                }
            }
        }
        assert!(hidden > 1500 && open > 1500, "a test that hides {hidden} and shows {open} says little");
    }

    #[test]
    fn an_eye_under_the_ground_hides_nothing() {
        let sky = Skyline::look(Vec3::new(0.0, -50.0, 0.0), 800.0, hills);
        assert!(!sky.hides(Vec3::new(300.0, -200.0, 0.0), 1.0));
    }

    #[test]
    fn degenerate_radius_and_close_or_non_finite_balls_are_never_false_culled() {
        let eye = Vec3::new(0.0, hills(0.0, 0.0) + 2.0, 0.0);
        let sky = Skyline::look(eye, 1200.0, hills);
        // Negative, zero, and NaN radius must never false-cull.
        assert!(!sky.hides(eye, -1.0));
        assert!(!sky.hides(eye, -20.0));
        assert!(!sky.hides(eye, 0.0));
        assert!(!sky.hides(Vec3::new(200.0, -50.0, 0.0), -1.0));
        assert!(!sky.hides(Vec3::new(200.0, -50.0, 0.0), 0.0));
        assert!(!sky.hides(Vec3::new(200.0, -50.0, 0.0), f32::NAN));
        // Ball overlapping the eye horizontally (far <= radius).
        assert!(!sky.hides(eye + Vec3::new(5.0, -20.0, 0.0), 10.0));
        assert!(!sky.hides(eye + Vec3::new(5.0, -20.0, 0.0), 5.0));
        // Non-finite positions and infinite reach in Skyline::look.
        assert!(!sky.hides(Vec3::NAN, 1.0));
        assert!(!sky.hides(Vec3::INFINITY, 1.0));
        let inf_sky = Skyline::look(eye, f32::INFINITY, hills);
        assert!(!inf_sky.hides(Vec3::new(200.0, -50.0, 0.0), 1.0));
    }
}
