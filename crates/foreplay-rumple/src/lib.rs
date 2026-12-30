// SPDX-License-Identifier: MPL-2.0
//! Rumple: nothing is ever flat.
//!
//! In nature no straight ruler exists, and nothing people make is quite straight either. Models
//! made by code are, and that is a large part of why they look false. This crate takes the ruler
//! out of any model:
//!
//! - [`Rumple`] is one smooth field in space. It moves every point a little: long waves by
//!   centimetres, short ones by fractions of a millimetre, always in the same proportion to their
//!   length. Everything that stands in the same field moves together, so what touched still
//!   touches, and a building can still be taken apart.
//! - [`Mesh::bend`] puts one mesh in the field and gives long triangles enough corners to follow.
//! - [`hand`] is what the field cannot do: the small push and tilt of the hand that set one piece.
//! - [`Meter`] looks for what is still ruler-straight and says so in plain words.
//!
//! Metres, any axis may be up; [`Rumple::ground`] keeps feet on the ground when Y is up.

mod bend;
mod meter;

pub use bend::Mesh;
pub use meter::{Meter, Reading, SHEET, Sheet};

use bevy_math::{DMat3, DQuat, DVec3};

/// How much longer each kind of wave is than the next.
const STEP: f64 = 2.3;
/// Waves of one length, each in its own direction.
const EACH: usize = 3;
/// How far a wave of one metre moves things, at strength 1. A good mason keeps a wall within
/// 2 to 3 mm under a two-metre rule; this field is a little worse than that.
const SWAY: f64 = 0.001;
/// The part of the field that still moves things up and down where they meet the ground.
const SINK: f64 = 0.25;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Wave {
    k: DVec3,
    phase: f64,
    push: DVec3,
}

/// One smooth field that nothing in it escapes.
#[derive(Clone, Debug, PartialEq)]
pub struct Rumple {
    waves: Vec<Wave>,
    ground: Option<f64>,
    sink: f64,
}

/// Mixes a number into another that looks unrelated.
pub fn mix(mut h: u64) -> u64 {
    h = h.wrapping_add(0x9e37_79b9_7f4a_7c15);
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// A number from -1 to 1 for a seed.
fn swing(seed: u64) -> f64 {
    (mix(seed) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

fn aim(seed: u64) -> DVec3 {
    let y = swing(seed);
    let r = (1.0 - y * y).max(0.0).sqrt();
    let (s, c) = (swing(seed ^ 0x51) * std::f64::consts::PI).sin_cos();
    DVec3::new(r * c, y, r * s)
}

/// A seed for a name.
pub fn seed_of(name: &str) -> u64 {
    name.bytes().fold(7, |h, b| mix(h ^ u64::from(b)))
}

/// How crooked something is by the year it was made: 0.35 for a new steel tower, 1 for a medieval
/// church, 1.3 for antiquity.
pub fn strength_of_year(year: i32) -> f64 {
    let age = f64::from(2026 - year).max(0.0);
    let at = [(0.0, 0.35), (60.0, 0.4), (130.0, 0.6), (300.0, 0.8), (800.0, 1.05), (2000.0, 1.3)];
    at.windows(2)
        .find(|w| age <= w[1].0)
        .map_or(1.3, |w| w[0].1 + (w[1].1 - w[0].1) * (age - w[0].0) / (w[1].0 - w[0].0))
}

impl Rumple {
    /// A field for something `size` metres long. `strength` 1 is a little rougher than good hand
    /// work; machine-made things take 0.35. No wave is longer than `size` or 45 m. The
    /// shortest is a twentieth of the longest, or more for a tower or a bridge (up to 8 m).
    pub fn new(seed: u64, size: f64, strength: f64) -> Self {
        let mut waves = Vec::new();
        let long = size.clamp(1.0e-3, 45.0);
        let mut length = long;
        let short = (long / 20.0).max((size / 80.0).min(8.0));
        while length >= short {
            for _ in 0..EACH {
                let s = mix(seed ^ mix(waves.len() as u64));
                waves.push(Wave {
                    k: aim(s ^ 1) * (std::f64::consts::TAU / (length * (1.0 + 0.2 * swing(s ^ 2)))),
                    phase: swing(s ^ 3) * std::f64::consts::PI,
                    push: aim(s ^ 4) * (length * SWAY * strength),
                });
            }
            length /= STEP;
        }
        let sink = waves.iter().map(|w| w.push.y.abs()).sum();
        Self { waves, ground: None, sink }
    }

    /// Keeps the feet of things on the ground at height `y`: there they sink in by up to a few
    /// millimetres or centimetres and never rise. The field works in full from 3 m above.
    pub fn ground(mut self, y: f64) -> Self {
        self.ground = Some(y);
        self
    }

    /// The most anything can rise in the field.
    #[inline]
    fn sink(&self) -> f64 {
        self.sink
    }

    fn grip(&self, p: DVec3) -> (f64, f64) {
        let Some(y) = self.ground else { return (1.0, 0.0) };
        let t = (p.y - y) / 3.0;
        if t.abs() >= 1.0 {
            return (1.0, 0.0);
        }
        let a = t.abs();
        (a * a * (3.0 - 2.0 * a), 6.0 * a * (1.0 - a) * t.signum() / 3.0)
    }

    /// How far the point `p` moves.
    pub fn shift(&self, p: DVec3) -> DVec3 {
        let mut d: DVec3 = self.waves.iter().map(|w| w.push * (w.k.dot(p) + w.phase).sin()).sum();
        let (g, sink) = (self.grip(p).0, self.sink());
        d.y = d.y * (g + (1.0 - g) * SINK) - (1.0 - g) * SINK * sink;
        d
    }

    /// How the shift changes from `p` on: column 0 for a step along x, and so on.
    pub fn slope(&self, p: DVec3) -> DMat3 {
        let mut m = DMat3::ZERO;
        let mut up = 0.0;
        for w in &self.waves {
            let (s, c) = (w.k.dot(p) + w.phase).sin_cos();
            m += DMat3::from_cols(w.push * (c * w.k.x), w.push * (c * w.k.y), w.push * (c * w.k.z));
            up += w.push.y * s;
        }
        let (g, dg) = self.grip(p);
        let part = g + (1.0 - g) * SINK;
        m.x_axis.y *= part;
        m.y_axis.y = m.y_axis.y * part + (up * (1.0 - SINK) + SINK * self.sink()) * dg;
        m.z_axis.y *= part;
        m
    }

    /// Where `p` ends up.
    pub fn at(&self, p: DVec3) -> DVec3 {
        p + self.shift(p)
    }

    /// Which way a face looks after the move.
    pub fn turn(&self, p: DVec3, normal: DVec3) -> DVec3 {
        let j = DMat3::IDENTITY + self.slope(p);
        (j.inverse().transpose() * normal).normalize_or(normal)
    }

    /// Evaluates turned normal and displaced position in a single wave pass (one `sin_cos` per wave).
    #[inline]
    pub(crate) fn bend_one(&self, p: DVec3, normal: DVec3) -> (DVec3, DVec3) {
        let mut d = DVec3::ZERO;
        let mut m = DMat3::ZERO;
        let mut up = 0.0;
        for w in &self.waves {
            let (s, c) = (w.k.dot(p) + w.phase).sin_cos();
            d += w.push * s;
            m += DMat3::from_cols(w.push * (c * w.k.x), w.push * (c * w.k.y), w.push * (c * w.k.z));
            up += w.push.y * s;
        }
        let (g, dg) = self.grip(p);
        let part = g + (1.0 - g) * SINK;
        let sink = self.sink;
        d.y = d.y * part - (1.0 - g) * SINK * sink;
        m.x_axis.y *= part;
        m.y_axis.y = m.y_axis.y * part + (up * (1.0 - SINK) + SINK * sink) * dg;
        m.z_axis.y *= part;
        let j = DMat3::IDENTITY + m;
        ((j.inverse().transpose() * normal).normalize_or(normal), p + d)
    }

    /// The shortest wave, in metres.
    pub fn shortest(&self) -> f64 {
        self.waves.iter().map(|w| std::f64::consts::TAU / w.k.length()).fold(f64::MAX, f64::min)
    }

    /// The farthest any point can move.
    pub fn reach(&self) -> f64 {
        self.waves.iter().map(|w| w.push.length()).sum()
    }
}

/// How the hand that set one piece left it: a small turn about its middle and a small push. No
/// corner of a piece with these half sizes moves more than `slack` metres.
pub fn hand(seed: u64, half: DVec3, slack: f64) -> (DMat3, DVec3) {
    let long = half.length().max(1.0e-6);
    let turn = aim(seed ^ 0xa1) * (0.6 * slack / long * swing(seed ^ 0xa2)).clamp(-0.02, 0.02);
    (DMat3::from_quat(DQuat::from_scaled_axis(turn)), aim(seed ^ 0xa3) * (0.4 * slack * swing(seed ^ 0xa4)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slope_is_the_change_of_the_shift() {
        let r = Rumple::new(5, 30.0, 1.0).ground(0.0);
        for p in [DVec3::new(3.0, 9.0, -4.0), DVec3::new(-11.0, 1.2, 6.0), DVec3::new(0.3, -0.8, 2.0)] {
            let j = r.slope(p);
            for (k, axis) in [DVec3::X, DVec3::Y, DVec3::Z].into_iter().enumerate() {
                let by_hand = (r.shift(p + axis * 1.0e-5) - r.shift(p - axis * 1.0e-5)) / 2.0e-5;
                assert!((by_hand - j.col(k)).length() < 1.0e-7, "{p} {k}");
            }
        }
    }

    /// A little more crooked than real work, never a fun house.
    #[test]
    fn a_wall_is_as_crooked_as_a_real_one_and_a_little_more() {
        // the gap under a two-metre rule laid on a wall, at many places
        let mut gaps = Vec::new();
        for seed in 0..40 {
            let r = Rumple::new(seed, 30.0, 1.0);
            for i in 0..10 {
                let p = DVec3::new(f64::from(i) * 2.7, 4.0, 0.0);
                let out = |x: f64| r.shift(p + DVec3::X * x).z;
                gaps.push((out(1.0) - (out(0.0) + out(2.0)) * 0.5).abs());
            }
        }
        gaps.sort_by(f64::total_cmp);
        let (mid, most) = (gaps[gaps.len() / 2], gaps[gaps.len() - 1]);
        println!("under a 2 m rule: half the places {:.1} mm, the worst {:.1} mm", mid * 1e3, most * 1e3);
        assert!((0.0010..0.0060).contains(&mid), "{mid}");
        assert!(most < 0.025, "{most}");
    }

    #[test]
    fn feet_stay_on_the_ground_and_the_hand_keeps_its_slack() {
        let r = Rumple::new(9, 40.0, 1.3).ground(0.0);
        for i in 0..50 {
            let f = f64::from(i);
            let y = r.shift(DVec3::new(f, 0.0, -f * 0.7)).y;
            assert!((-0.06..=0.0).contains(&y), "{y}");
            let half = DVec3::new(1.5, 0.2, 0.4);
            let (t, d) = hand(i as u64, half, 0.002);
            assert!((t * half + d - half).length() <= 0.002);
        }
        assert!(strength_of_year(2020) < strength_of_year(1900) && strength_of_year(1200) < strength_of_year(-438));
    }
}
