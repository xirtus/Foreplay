// SPDX-License-Identifier: MPL-2.0
//! What a nose and the sky know of a wound: the smell that drifts away long after the eye has lost
//! it, and the film of oil that fat leaves on the surface. Both are sums a processor does in passing.

use crate::fat::Oil;
use crate::stuff::Water;
use bevy_math::{Vec2, Vec3};

#[derive(Clone, Copy, Debug)]
struct Puff {
    at: Vec3,
    /// m³.
    much: f32,
    age: f32,
    start: f32,
}

/// Where blood has gone, as a few dozen soft balls. For animals that follow it; the card's cloud is
/// for the eye.
#[derive(Clone, Debug, Default)]
pub struct Scent {
    puffs: Vec<Puff>,
}

/// Most balls kept; older ones close to each other become one.
const MOST: usize = 96;

impl Puff {
    /// Spread of dye patches measured in the sea: Okubo, Deep-Sea Res. 18 (1971), 0.0108 t^2.34 cm²
    /// for both ways together.
    fn wide2(&self) -> f32 {
        self.start * self.start + 0.5 * 0.0108e-4 * self.age.powf(2.34)
    }
}

impl Scent {
    /// `much` m³ of blood came into the water at `at`, in a cloud of about `wide` metres.
    pub fn feed(&mut self, at: Vec3, much: f32, wide: f32) {
        if !at.is_finite() || !much.is_finite() || much <= 0.0 || !wide.is_finite() {
            return;
        }
        let start = wide.max(0.01);
        if let Some(p) = self.puffs.last_mut().filter(|p| p.age < 0.5 && p.at.distance(at) < start) {
            p.at = (p.at * p.much + at * much) / (p.much + much).max(1e-20);
            p.much += much;
            return;
        }
        if self.puffs.len() >= MOST {
            self.merge();
        }
        self.puffs.push(Puff { at, much, age: 0.0, start });
    }

    /// The two that differ least become one.
    fn merge(&mut self) {
        let mut best = (0, f32::MAX);
        for i in 1..self.puffs.len() {
            let (a, b) = (self.puffs[i - 1], self.puffs[i]);
            let gap = a.at.distance_squared(b.at) / (a.wide2() + b.wide2());
            if gap < best.1 {
                best = (i, gap);
            }
        }
        if best.0 == 0 {
            return;
        }
        let b = self.puffs.remove(best.0);
        let a = &mut self.puffs[best.0 - 1];
        let (sum, d2) = (a.much + b.much, a.at.distance_squared(b.at));
        let share = b.much / sum.max(1e-20);
        let wide2 = a.wide2() * (1.0 - share) + b.wide2() * share + share * (1.0 - share) * d2 / 3.0;
        let age = a.age * (1.0 - share) + b.age * share;
        *a = Puff { at: a.at.lerp(b.at, share), much: sum, age, start: (wide2 - 0.5 * 0.0108e-4 * age.powf(2.34)).max(1e-4).sqrt() };
    }

    /// Carried on by the sea, which has the speed `drift` at a place.
    pub fn step(&mut self, dt: f32, drift: impl Fn(Vec3) -> Vec3) {
        if !dt.is_finite() || dt < 0.0 {
            return;
        }
        for p in &mut self.puffs {
            let v = drift(p.at);
            if v.is_finite() {
                p.at += v * dt;
            }
            p.age += dt;
        }
        // an hour later nothing smells it
        self.puffs.retain(|p| p.age.is_finite() && p.age < 3600.0 && p.at.is_finite());
    }

    /// Blood's share of the water at a place. Sharks notice about one part in a million.
    #[must_use]
    pub fn share(&self, at: Vec3) -> f32 {
        self.smell(at).0.min(1.0)
    }

    /// The share, and the way in which it grows fastest (zero where there is nothing to follow).
    #[must_use]
    pub fn smell(&self, at: Vec3) -> (f32, Vec3) {
        if !at.is_finite() {
            return (0.0, Vec3::ZERO);
        }
        let (mut sum, mut up) = (0.0, Vec3::ZERO);
        for p in &self.puffs {
            let (w, d) = (p.wide2(), p.at - at);
            let c = p.much / (15.7496 * w * w.sqrt()) * (-0.5 * d.length_squared() / w).exp();
            sum += c;
            up += d / w * c;
        }
        (sum, up.normalize_or_zero())
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.puffs.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Patch {
    pub at: Vec2,
    /// m³.
    pub much: f32,
    pub age: f32,
}

/// Oil on the water, as round patches that spread, drift with the wind and run into each other.
#[derive(Clone, Debug)]
pub struct Slick {
    pub oil: Oil,
    pub water: Water,
    pub patches: Vec<Patch>,
}

/// Most patches, as many as [`SHEEN_WGSL`] takes.
pub const PATCHES: usize = 32;

impl Slick {
    #[must_use]
    pub fn new(oil: Oil, water: Water) -> Self {
        Self { oil, water, patches: Vec::new() }
    }

    /// Radius of a patch, m: Fay's law (1971). First its weight drives it against the drag of the
    /// water, then the pull of its edge, until it is a ten-thousandth of a millimetre thin.
    #[must_use]
    pub fn radius(&self, much: f32, age: f32) -> f32 {
        if !much.is_finite() || much <= 0.0 {
            return 1e-4;
        }
        let rho = if self.water.density.is_finite() && self.water.density > 0.0 { self.water.density } else { Water::SEA.density };
        let nu = if self.water.viscosity.is_finite() && self.water.viscosity > 0.0 { self.water.viscosity } else { Water::SEA.viscosity };
        let light = if self.oil.density.is_finite() { (1.0 - self.oil.density / rho).max(0.0) } else { 0.0 };
        let t = if age.is_finite() { age.max(0.05) } else { 0.05 };
        let weight = if light > 0.0 { 0.98 * (light * 9.81 * much * much / nu.sqrt()).powf(1.0 / 6.0) * t.powf(0.25) } else { 0.0 };
        // fresh oil spreads with about 10 mN/m
        let edge = 1.6 * (1.0e-2 / (rho * nu.sqrt())).sqrt() * t.powf(0.75);
        let thinnest = (much / (std::f32::consts::PI * 1.0e-7)).sqrt();
        weight.max(edge).min(thinnest).max(1e-4)
    }

    /// `much` m³ came up at `at`.
    pub fn feed(&mut self, at: Vec2, much: f32) {
        if !at.is_finite() || !much.is_finite() || much <= 0.0 {
            return;
        }
        let near = self.patches.iter().map(|p| p.at.distance(at) / self.radius(p.much, p.age)).enumerate().min_by(|a, b| a.1.total_cmp(&b.1));
        match near {
            Some((i, d)) if d < 0.5 || self.patches.len() >= PATCHES => {
                let p = &mut self.patches[i];
                let total = p.much + much;
                // young again by as much as it got
                p.age *= p.much / total.max(1e-20);
                p.much = total;
            }
            _ => self.patches.push(Patch { at, much, age: 0.05 }),
        }
    }

    pub fn step(&mut self, dt: f32, drift: impl Fn(Vec2) -> Vec2) {
        if !dt.is_finite() || dt < 0.0 {
            return;
        }
        for p in &mut self.patches {
            let v = drift(p.at);
            if v.is_finite() {
                p.at += v * dt;
            }
            p.age += dt;
        }
        self.patches.retain(|p| p.age.is_finite() && p.age < 600.0 && p.at.is_finite());
    }

    /// Thickness at a place, m.
    #[must_use]
    pub fn thickness(&self, at: Vec2) -> f32 {
        if !at.is_finite() {
            return 0.0;
        }
        self.patches
            .iter()
            .map(|p| {
                let r = self.radius(p.much, p.age);
                let q = 1.0 - (p.at.distance(at) / r).powi(2);
                // Fay's profile, thick in the middle; what is in it adds up to `much`
                2.0 * p.much / (std::f32::consts::PI * r * r) * q.max(0.0)
            })
            .sum()
    }

    /// For [`SHEEN_WGSL`]: place, 1 / radius and thickness in the middle of each.
    #[must_use]
    pub fn raw(&self) -> [[f32; 4]; PATCHES] {
        let mut all = [[0.0; 4]; PATCHES];
        for (to, p) in all.iter_mut().zip(&self.patches) {
            let r = self.radius(p.much, p.age);
            *to = [p.at.x, p.at.y, 1.0 / r, 2.0 * p.much / (std::f32::consts::PI * r * r)];
        }
        all
    }
}

/// `ombre_sheen(patches, at, facing)`: how a surface with this oil on it reflects the sky, as red,
/// green and blue against 1 for perfect mirrors, and in the last part how much oil there is (0 to
/// 1). `at` is x and z, `facing` the cosine between the eye's way and the surface's normal. Light
/// thrown back by the top of the film meets light thrown back by its bottom.
pub const SHEEN_WGSL: &str = include_str!("../shaders/sheen.wgsl");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_nose_finds_the_wound() {
        let mut s = Scent::default();
        for i in 0..600 {
            s.feed(Vec3::X * i as f32 * 0.02, 1e-6, 0.1);
            s.step(0.1, |_| Vec3::ZERO);
        }
        let from = Vec3::new(11.0, 0.3, 0.2);
        let (c, way) = s.smell(from);
        assert!(c > 1e-7 && way.dot(Vec3::NEG_Y) > 0.3, "{c} {way}");
        assert!(s.share(Vec3::new(11.0, 30.0, 0.0)) < 1e-9);
        // what is in the water stays there
        let all: f32 = s.puffs.iter().map(|p| p.much).sum();
        assert!((all / 6e-4 - 1.0).abs() < 1e-3 && s.puffs.len() <= MOST);
    }

    #[test]
    fn a_drop_of_oil_covers_a_plate() {
        let mut s = Slick::new(Oil::LIVER, Water::SEA);
        s.feed(Vec2::ZERO, 1e-7);
        s.step(4.0, |_| Vec2::ZERO);
        let r = s.radius(1e-7, s.patches[0].age);
        // a tenth of a millilitre: a hand's breadth in seconds, colours of a soap film
        assert!((0.05..0.6).contains(&r), "{r}");
        let (n, d) = (200, 2.0 * r / 200.0);
        let all: f32 = (0..n * n).map(|i| s.thickness(Vec2::new((i % n) as f32 + 0.5, (i / n) as f32 + 0.5) * d - r) * d * d).sum();
        assert!((all / 1e-7 - 1.0).abs() < 0.01, "{all}");
        assert!((1e-7..2e-5).contains(&s.thickness(Vec2::ZERO)));
    }

    #[test]
    fn dense_oil_and_degenerate_inputs_never_nan() {
        let heavy = Oil { density: Water::SEA.density + 50.0, ..Oil::LIVER };
        let equal = Oil { density: Water::SEA.density, ..Oil::LIVER };
        for oil in [heavy, equal, Oil::LIVER] {
            let mut s = Slick::new(oil, Water::SEA);
            for &(much, age) in &[
                (1e-6, 1.0),
                (0.0, 1.0),
                (-1e-5, 1.0),
                (f32::NAN, 1.0),
                (f32::INFINITY, 1.0),
                (1e-6, f32::NAN),
                (1e-6, -5.0),
            ] {
                let r = s.radius(much, age);
                assert!(r.is_finite() && r >= 1e-4, "oil={oil:?} much={much} age={age} r={r}");
            }
            s.feed(Vec2::ZERO, 0.0);
            s.feed(Vec2::ZERO, -1.0);
            s.feed(Vec2::ZERO, f32::NAN);
            s.feed(Vec2::NAN, 1e-6);
            assert!(s.patches.is_empty());
            s.feed(Vec2::ZERO, 1e-6);
            s.feed(Vec2::ZERO, 0.0);
            s.feed(Vec2::ZERO, -1e-6);
            s.feed(Vec2::ZERO, f32::NAN);
            s.step(f32::NAN, |_| Vec2::ZERO);
            s.step(-1.0, |_| Vec2::ZERO);
            s.step(1.0, |_| Vec2::NAN);
            assert!(s.thickness(Vec2::ZERO).is_finite());
            assert!(s.thickness(Vec2::NAN).is_finite());
            for row in s.raw() {
                assert!(row.iter().all(|x| x.is_finite()), "{row:?}");
            }
        }

        let mut scent = Scent::default();
        scent.feed(Vec3::NAN, 1e-5, 0.1);
        scent.feed(Vec3::ZERO, 0.0, 0.1);
        scent.feed(Vec3::ZERO, -1.0, 0.1);
        scent.feed(Vec3::ZERO, f32::NAN, 0.1);
        scent.feed(Vec3::ZERO, 1e-5, f32::NAN);
        assert!(scent.is_empty());
        scent.feed(Vec3::ZERO, 1e-5, 0.1);
        scent.step(f32::NAN, |_| Vec3::ZERO);
        scent.step(1.0, |_| Vec3::NAN);
        let (c, dir) = scent.smell(Vec3::X * 0.1);
        assert!(c.is_finite() && dir.is_finite());
        let (cn, dirn) = scent.smell(Vec3::NAN);
        assert_eq!((cn, dirn), (0.0, Vec3::ZERO));
        assert_eq!(scent.share(Vec3::NAN), 0.0);
    }
}
