// SPDX-License-Identifier: MPL-2.0
//! The moving parts outside the wheels: rods, crossheads and Walschaerts valve gear, solved from
//! the angle of the wheels as the real links would be.
//!
//! Points are `(z, y)`. Bone frames turn about `x` only, their `+z` along the rod.

use bevy_math::{Affine3A, Quat, Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, PI};

/// Where things are, in metres behind the buffer beam (`u`) and above the rail.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gear {
    pub driver_radius: f32,
    /// Front and rear driving axle.
    pub drivers: [f32; 2],
    /// Half the stroke, outside and inside.
    pub throw: f32,
    pub main_rod: f32,
    /// Return crank: its pin's distance from the axle, a quarter turn from the main pin.
    pub eccentric: f32,
    /// Pivot of the expansion link.
    pub link: Vec2,
    /// From that pivot down to the pin of the eccentric rod.
    pub link_foot: f32,
    /// How far below the pivot the die block sits; less is an earlier cut-off.
    pub block: f32,
    pub radius_rod: f32,
    /// Height of the valve spindle.
    pub spindle: f32,
    /// Combination lever: spindle to radius rod, spindle to foot.
    pub lever: [f32; 2],
    pub union: f32,
    /// Pin of the union link on the crosshead: ahead of and above the crosshead's own pin.
    pub arm: Vec2,
    /// Inside connecting rod, front axle.
    pub inner_rod: f32,
}

/// Places of one side's rods for one wheel angle.
#[derive(Clone, Copy, Debug)]
pub struct Side {
    pub pin: [Vec2; 2],
    pub crosshead: Vec2,
    pub eccentric: Vec2,
    pub link_foot: Vec2,
    pub block: Vec2,
    pub valve: Vec2,
    pub radius_pin: Vec2,
    pub lever_foot: Vec2,
    pub arm: Vec2,
    pub inner_pin: Vec2,
    pub inner_crosshead: Vec2,
}

/// Where circles round `a` and `b` cross, on the left of the way from `a` to `b`.
fn cross(a: Vec2, ra: f32, b: Vec2, rb: f32) -> Vec2 {
    let d = b - a;
    let l = d.length();
    let k = (ra * ra - rb * rb + l * l) / (2.0 * l);
    a + d / l * k + d.perp() / l * (ra * ra - k * k).max(0.0).sqrt()
}

/// A bone lying from `p` to `q`.
#[must_use]
pub fn lying(p: Vec2, q: Vec2) -> Affine3A {
    let d = q - p;
    Affine3A::from_rotation_translation(Quat::from_rotation_x((-d.y).atan2(d.x)), Vec3::new(0.0, p.y, p.x))
}

impl Gear {
    /// The express engine's.
    #[must_use]
    pub const fn express() -> Self {
        Self {
            driver_radius: 1.02, drivers: [5.20, 7.35], throw: 0.32, main_rod: 2.15, eccentric: 0.115, link: Vec2::new(-5.66, 1.30), link_foot: 0.29, block: 0.10, radius_rod: 1.03,
            spindle: 1.40, lever: [0.065, 0.66], union: 0.44, arm: Vec2::new(0.09, -0.28), inner_rod: 1.90,
        }
    }

    /// One side at a wheel angle; the right side runs a quarter turn ahead of the left.
    #[must_use]
    pub fn side(&self, left: bool, turn: f32) -> Side {
        let a = turn + if left { FRAC_PI_2 } else { PI };
        let at = |a: f32, r: f32| Vec2::new(a.sin(), a.cos()) * r;
        let axle = self.drivers.map(|u| Vec2::new(-u, self.driver_radius));
        let pin = axle.map(|c| c + at(a, self.throw));
        let slide = |p: Vec2, l: f32| Vec2::new(p.x + (l * l - (p.y - self.driver_radius).powi(2)).sqrt(), self.driver_radius);
        let crosshead = slide(pin[1], self.main_rod);
        let eccentric = axle[1] + at(a - FRAC_PI_2, self.eccentric);
        // the rod is as long as it takes for the link to swing evenly about upright
        let rod = (self.link.x + 0.03 - axle[1].x).hypot(self.link.y - self.link_foot - self.driver_radius);
        let link_foot = cross(self.link, self.link_foot, eccentric, rod);
        let block = self.link + (link_foot - self.link).normalize() * self.block;
        let arm = crosshead + self.arm;
        let (mut valve, mut radius_pin, mut lever_foot) = (Vec2::new(0.0, self.spindle), Vec2::new(0.0, self.spindle - self.lever[0]), Vec2::new(0.0, self.spindle - self.lever[1]));
        for _ in 0..8 {
            radius_pin.x = block.x + (self.radius_rod.powi(2) - (radius_pin.y - block.y).powi(2)).sqrt();
            lever_foot.x = arm.x + (self.union.powi(2) - (lever_foot.y - arm.y).powi(2)).max(0.0).sqrt();
            let s = ((lever_foot.x - radius_pin.x) / (self.lever[1] - self.lever[0])).clamp(-0.95, 0.95);
            let c = (1.0 - s * s).sqrt();
            valve.x = radius_pin.x - self.lever[0] * s;
            radius_pin.y = self.spindle - self.lever[0] * c;
            lever_foot.y = self.spindle - self.lever[1] * c;
        }
        let inner_pin = axle[0] + at(a + PI, self.throw);
        Side { pin, crosshead, eccentric, link_foot, block, valve, radius_pin, lever_foot, arm, inner_pin, inner_crosshead: slide(inner_pin, self.inner_rod) }
    }

    /// Bones of one side, in the order of [`Self::NAMES`].
    #[must_use]
    pub fn bones(&self, left: bool, turn: f32) -> [Affine3A; 11] {
        let s = self.side(left, turn);
        let flat = |p: Vec2| Affine3A::from_translation(Vec3::new(0.0, p.y, p.x));
        [
            flat(s.pin[1]), lying(s.pin[1], s.crosshead), flat(s.crosshead), lying(s.eccentric, s.link_foot),
            // these two hang: their +z points down the link
            lying(self.link, s.link_foot), lying(s.block, s.radius_pin), lying(s.valve, s.lever_foot), flat(s.valve), lying(s.arm, s.lever_foot),
            lying(s.inner_pin, s.inner_crosshead), flat(s.inner_crosshead),
        ]
    }

    pub const NAMES: [&'static str; 11] = ["coupling rod", "main rod", "crosshead", "eccentric rod", "expansion link", "radius rod", "combination lever", "valve spindle", "union link", "inner rod", "inner crosshead"];

    /// Length of the eccentric rod.
    #[must_use]
    pub fn eccentric_rod(&self) -> f32 {
        let s = self.side(true, 0.0);
        s.eccentric.distance(s.link_foot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_links_keep_their_lengths_all_the_way_round() {
        let g = Gear::express();
        let mut travel = (f32::MAX, f32::MIN);
        for k in 0..720 {
            let s = g.side(k % 2 == 0, k as f32 * 0.0175);
            for (a, b, l) in [
                (s.pin[1], s.crosshead, g.main_rod), (g.link, s.link_foot, g.link_foot), (s.eccentric, s.link_foot, g.eccentric_rod()), (s.block, s.radius_pin, g.radius_rod),
                (s.valve, s.lever_foot, g.lever[1]), (s.valve, s.radius_pin, g.lever[0]), (s.arm, s.lever_foot, g.union), (s.inner_pin, s.inner_crosshead, g.inner_rod),
            ] {
                assert!((a.distance(b) - l).abs() < 0.0015, "{k}: {} is not {l}", a.distance(b));
            }
            travel = (travel.0.min(s.valve.x), travel.1.max(s.valve.x));
        }
        // a slide valve of this size moves about 9 to 16 cm
        let t = travel.1 - travel.0;
        assert!(t > 0.07 && t < 0.17, "valve travels {t}");
    }
}
