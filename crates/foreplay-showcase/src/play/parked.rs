//! Cars as things in the way of whoever is on foot, and of the camera: nobody walks through a
//! parked bus, and bonnets and roofs can be stood on.

use bevy_math::{Quat, Vec2, Vec3, Vec3Swizzles};
use foreplay_gameplay::Vehicle;
use std::collections::HashMap;
use std::sync::Arc;

const SLICES: usize = 28;
/// What a step takes without climbing (m).
const STEP: f32 = 0.42;
/// Faster than this a car hits people, it does not push them aside (m/s).
const HITS: f32 = 2.5;

/// How high a car is from tail to nose, in its own frame.
type Outline = [f32; SLICES];

#[derive(Clone, Debug)]
pub struct Hull {
    at: Vec3,
    turn: Quat,
    half: Vec2,
    low: f32,
    tops: Arc<Outline>,
}

/// Outlines of the cars seen so far.
#[derive(Debug, Default)]
pub struct Outlines(HashMap<usize, Arc<Outline>>);

impl Outlines {
    fn of(&mut self, c: &Vehicle) -> Arc<Outline> {
        let [hx, hy, hz] = c.spec.half_extents;
        let Some(shell) = c.shell() else {
            // a plain rig: bonnet, cabin, boot
            let cabin = |k: usize| (0.25..0.72).contains(&(k as f32 / SLICES as f32));
            return Arc::new(std::array::from_fn(|k| 0.9 * hy + if cabin(k) { c.spec.cabin_height_m } else { 0.0 }));
        };
        let p = shell.pattern();
        self.0
            .entry(Arc::as_ptr(p) as usize)
            .or_insert_with(|| {
                let mut tops = [f32::MIN; SLICES];
                for q in &p.skin.points {
                    let q = *q - shell.origin();
                    // along the middle, where no aerial and no mirror stands up
                    if q.x.abs() < 0.5 * hx {
                        let k = ((q.z / hz * 0.5 + 0.5) * SLICES as f32).clamp(0.0, SLICES as f32 - 1.0) as usize;
                        tops[k] = tops[k].max(q.y);
                    }
                }
                for t in &mut tops {
                    *t = t.max(0.0);
                }
                Arc::new(tops)
            })
            .clone()
    }

    /// The cars within `far` of `at` that stand or roll slowly.
    pub fn near<'a>(&mut self, cars: impl Iterator<Item = &'a Vehicle>, at: Vec3, far: f32) -> Vec<Hull> {
        cars.filter(|c| c.ride().is_none() && c.pos.distance(at) < far + c.spec.half_extents[2] && c.vel.length() < HITS && (c.rot * Vec3::Y).y > 0.5)
            .map(|c| Hull { at: c.pos, turn: c.rot, half: Vec2::new(c.spec.half_extents[0], c.spec.half_extents[2]), low: -c.spec.half_extents[1], tops: self.of(c) })
            .collect()
    }
}

impl Hull {
    fn local(&self, p: Vec3) -> Vec3 {
        self.turn.inverse() * (p - self.at)
    }

    /// Height of the car over its own middle, `z` along it.
    fn top(&self, z: f32) -> f32 {
        let t = ((z / self.half.y * 0.5 + 0.5) * SLICES as f32 - 0.5).clamp(0.0, SLICES as f32 - 1.001);
        let k = t as usize;
        self.tops[k] + (self.tops[k + 1] - self.tops[k]) * t.fract()
    }

    /// The way out for somebody `r` wide whose feet are at `p`.
    #[must_use]
    pub fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
        let l = self.local(p);
        let over = self.half + Vec2::splat(r) - l.xz().abs();
        if over.min_element() <= 0.0 || l.y > self.top(l.z) - STEP || l.y + 1.7 < self.low {
            return Vec2::ZERO;
        }
        let out = if over.x < over.y { Vec3::X * over.x.copysign(l.x) } else { Vec3::Z * over.y.copysign(l.z) };
        (self.turn * out).xz()
    }

    /// Bonnet or roof under feet at `p`, as a height of the world.
    #[must_use]
    pub fn floor_below(&self, p: Vec3) -> Option<f32> {
        let l = self.local(p);
        let top = self.top(l.z);
        (l.x.abs() < self.half.x && l.z.abs() < self.half.y && top <= l.y + STEP).then(|| (self.at + self.turn * Vec3::new(l.x, top, l.z)).y)
    }

    /// Whether a ball of radius `r` at `p` touches the car.
    #[must_use]
    pub fn touches(&self, p: Vec3, r: f32) -> bool {
        let l = self.local(p);
        l.x.abs() < self.half.x + r && l.z.abs() < self.half.y + r && l.y < self.top(l.z) + r && l.y > self.low - r
    }
}

/// How far a camera can go from `o` along `dir` before it meets one of the cars.
#[must_use]
pub fn ray(hulls: &[Hull], o: Vec3, dir: Vec3, far: f32) -> Option<f32> {
    const R: f32 = 0.25;
    // whoever leans on a car has the pivot within reach of it already
    let hulls: Vec<&Hull> = hulls.iter().filter(|h| !h.touches(o, 0.0)).collect();
    let steps = (far / 0.1).ceil() as usize;
    (1..=steps).map(|k| k as f32 * 0.1).find(|t| hulls.iter().any(|h| h.touches(o + dir * *t, R.min(0.5 * t)))).map(|t| t - 0.1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::combat::raycast::test_world::FlatWorld;
    use foreplay_gameplay::vehicle::VehicleArchetype;

    #[test]
    fn a_car_is_in_the_way_and_its_roof_carries() {
        let c = Vehicle::new(VehicleArchetype::Outlander4x4, Vec3::new(5.0, 0.0, 5.0), 0.7, &FlatWorld::new(0.0));
        let hulls = Outlines::default().near([&c].into_iter(), Vec3::ZERO, 20.0);
        let h = &hulls[0];
        // from every side: walk to the middle, and end up outside
        for k in 0..16 {
            let d = Quat::from_rotation_y(k as f32 * 0.4) * Vec3::X;
            let mut p = (c.pos + d * 6.0).with_y(0.0);
            for _ in 0..400 {
                p -= d * 0.02;
                let out = h.push_out(p, 0.3);
                p += Vec3::new(out.x, 0.0, out.y);
            }
            assert!(!h.touches(p + Vec3::Y * 0.6, 0.25), "{k}: inside at {p}");
        }
        let roof = h.floor_below(c.pos + Vec3::Y * 3.0).expect("a roof");
        assert!(roof > c.pos.y + 0.3, "{roof}");
        assert_eq!(h.push_out(c.pos.with_y(roof), 0.3), Vec2::ZERO, "one can stand on it");
        // the camera stops before it
        let o = c.pos + c.rot * Vec3::X * 4.0;
        let far = ray(&hulls, o, -(c.rot * Vec3::X), 8.0).expect("met");
        assert!((far - (4.0 - c.spec.half_extents[0])).abs() < 0.45, "{far}");
    }

    #[test]
    fn a_pickup_of_parts_has_a_bonnet_a_cab_and_a_bed() {
        let car = foreplay_crumple::CARS.iter().find(|c| c.name == "corduroy").expect("the pickup");
        let c = Vehicle::from_parts(Arc::new(foreplay_crumple::live::Pattern::new(car)), Vec3::ZERO, 0.0, &FlatWorld::new(0.0));
        let hulls = Outlines::default().near([&c].into_iter(), Vec3::ZERO, 20.0);
        let h = &hulls[0];
        let over = |z: f32| h.floor_below(c.pos + c.rot * Vec3::new(0.0, 4.0, z * c.spec.half_extents[2])).expect("over the car");
        let (bonnet, cab, bed) = (over(0.75), over(0.0), over(-0.6));
        println!("bonnet {bonnet}, cab {cab}, bed {bed}");
        assert!((0.8..1.4).contains(&bonnet) && (1.5..2.2).contains(&cab) && bed < cab - 0.3, "{bonnet} {cab} {bed}");
        let beside = c.pos.with_y(0.0) + c.rot * Vec3::X * (c.spec.half_extents[0] + 0.1);
        assert!(h.push_out(beside, 0.3).length() > 0.15, "nobody walks through its side");
        assert_eq!(h.push_out(c.exit_point().with_y(0.0), 0.3), Vec2::ZERO, "who gets out stands free");
    }
}
