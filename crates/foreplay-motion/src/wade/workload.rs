// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Upcoming footing, carried weight and recovery from a slipping boot.

use super::{snow_hold, Snow, Wader, Wading};
use bevy_math::Vec3;

/// A preview supplied by the caller, usually at the next footfall.
/// Hand loads are in addition to anything managed by the snowball action.
#[derive(Clone, Copy, Debug)]
pub struct Approach {
    /// 0 on ice, 1 on dependable footing.
    pub grip: f32,
    /// Expected boot penetration at the next step, metres.
    pub depth_m: f32,
    /// Kilograms carried in each hand, left then right.
    pub load_kg: [f32; 2],
    /// 0 clear, 1 duck under a low obstacle.
    pub duck: f32,
}

impl Default for Approach {
    fn default() -> Self {
        Self {
            grip: 1.0,
            depth_m: 0.0,
            load_kg: [0.0; 2],
            duck: 0.0,
        }
    }
}

const MIN_BRAKE: f32 = 1.35; // m/s² on clear ice, including active recovery.

impl Wader {
    /// Set the upcoming conditions. They persist until replaced. Pass
    /// `Approach::default()` to release the posture without snapping back.
    pub fn anticipate(&mut self, preview: Approach) {
        let safe = |v: f32, otherwise| if v.is_finite() { v } else { otherwise };
        self.preview = Approach {
            grip: safe(preview.grip, 1.0).clamp(0.0, 1.0),
            depth_m: safe(preview.depth_m, 0.0).clamp(0.0, 2.0),
            load_kg: preview.load_kg.map(|kg| safe(kg, 0.0).clamp(0.0, 50.0)),
            duck: safe(preview.duck, 0.0).clamp(0.0, 1.0),
        };
    }

    /// On a landing, supply the forward speed left over after traction.
    /// The next motion ticks brake it against the incoming grip and snow.
    /// Returns false for a fixed or airborne foot, or no usable momentum.
    pub fn slip(&mut self, foot: usize, excess_mps: f32) -> bool {
        if foot >= 2
            || self.planted
            || self.feet[foot].air.is_some()
            || self.skid[foot] != Vec3::ZERO
            || !excess_mps.is_finite()
            || excess_mps < 1e-5
            || self.velocity.length_squared() < 1e-6
        {
            return false;
        }
        // Limit this recovery to the reach of an upright step. A larger
        // event would need a fall. v² / (2a) <= 0.20 body-scaled metres.
        let limit = (0.40 * self.one.build.size * MIN_BRAKE).sqrt();
        self.skid[foot] = self.velocity.normalize() * excess_mps.min(limit);
        true
    }

    pub(super) fn slide_plant(&mut self, f: usize, dt: f32, snow: Snow) -> f32 {
        let foot = &mut self.feet[f];
        let start = self.skid[f].length();
        let drag = (self.deep / 0.30).clamp(0.0, 1.0);
        let brake = MIN_BRAKE + 9.81 * (0.57 * self.prepared.grip + 0.25 * drag);
        let end = (start - brake * dt).max(0.0);
        // Integrate only up to the zero crossing even within a tick.
        let delta = self.skid[f] * (0.5 * (1.0 + end / start) * dt.min(start / brake));
        let to = foot.at + delta;
        let hold = snow_hold(snow, to, foot.yaw, foot.load);
        if self.planted || hold - foot.at.y > 0.01 * self.one.build.size + delta.length() {
            self.skid[f] = Vec3::ZERO;
            return snow_hold(snow, foot.at, foot.yaw, foot.load);
        }
        self.skid[f] *= end / start;
        foot.at = to.with_y(to.y.max(hold));
        // Transfer more momentum to the trunk as weight comes onto this
        // boot. The other boot stays anchored until its own lift.
        let carry = (self.prepared.load_kg.iter().sum::<f32>() / 25.0).min(1.0);
        self.at += delta * (0.20 + (0.55 + 0.20 * carry) * foot.load);
        hold
    }

    pub(super) fn prepare(&mut self, dt: f32, now: &mut Wading) {
        // Faster to prepare than to relax. Advance on this motion tick only.
        let ease = |x: &mut f32, goal: f32| {
            let rate = if goal > *x { 10.0 } else { 5.5 };
            *x += (goal - *x) * (1.0 - (-rate * dt).exp());
        };
        let p = self.preview;
        let a = &mut self.prepared;
        let mut slip = 1.0 - a.grip;
        ease(&mut slip, 1.0 - p.grip);
        a.grip = 1.0 - slip;
        ease(&mut a.depth_m, p.depth_m);
        ease(&mut a.duck, p.duck);
        for (kg, load) in a.load_kg.iter_mut().zip(p.load_kg) {
            ease(kg, load);
        }
        now.load_kg = a.load_kg;
        now.grip = a.grip;
        let bank = ((a.depth_m - self.deep).max(0.0) / 0.35).min(1.0);
        let carry = (a.load_kg.iter().sum::<f32>() / 20.0).min(1.0);
        let speed = self.skid[0].length().max(self.skid[1].length());
        ease(&mut self.catch, (speed / 0.45).min(1.0));
        now.brace =
            (0.45 * self.catch + 0.55 * slip + 0.45 * bank + 0.4 * carry + 0.45 * a.duck).min(1.0);
    }
}

impl Wading {
    /// Additional co-contraction and grip. Genny solves the torque from
    /// gravity and support separately. Keep the group order checked at
    /// the showcase boundary so the motion crate stays renderer-free.
    pub(crate) fn recruit(&mut self, work: f32) {
        let effort = self.exertion;
        let brace = self.brace;
        let work = work.clamp(0.0, 1.0);
        for i in 0..2 {
            let t = self.treads[i];
            let stand = if t.swings { 0.0 } else { t.load };
            let rise = if t.swings {
                (t.velocity.y / 1.5).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let grip = (self.load_kg[i] / 12.0).min(1.0);
            let drive = stand * (0.6 * effort + 0.45 * brace + 0.25 * work);
            let core = 0.15 * effort + 0.35 * brace + 0.2 * work;
            let arm = 0.4 * work + 0.3 * grip;
            let values = [
                0.4 * arm,
                arm,
                0.4 * arm + 0.15 * brace,
                0.5 * arm,
                0.6 * arm,
                core + 0.12 * grip,
                core,
                core + 0.20 * (self.load_kg[1 - i] / 12.0).min(1.0),
                0.6 * core,
                0.8 * drive,
                arm,
                0.65 * arm,
                0.55 * work + 0.65 * grip,
                drive,
                0.3 * drive + 0.2 * brace,
                0.45 * drive + 0.2 * rise,
                0.6 * drive,
                0.6 * rise + 0.12 * effort,
            ];
            for (row, v) in self.flex.iter_mut().zip(values) {
                row[i] = v.clamp(0.0, 1.0);
            }
        }
    }
}

/// Order of the rows in [`Wading::flex`]. Corresponds to Genny's `MUSCLE_GROUPS`.
pub const FLEX_GROUPS: [&str; 18] = [
    "pecs",
    "delts",
    "traps",
    "rear_shoulder",
    "lats",
    "lower_back",
    "abs",
    "obliques",
    "serratus",
    "glutes",
    "biceps",
    "triceps",
    "forearm_muscles",
    "quads",
    "adductors",
    "hamstrings",
    "calf_muscles",
    "hip_flexors",
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::duo::Build;
    use crate::snowball::{Playing, Thrower};
    use crate::wade::Wish;
    use bevy_math::Vec3;

    #[test]
    fn brace_before_the_bank_without_losing_the_walk_cycle() {
        let snow = |_: f32, _: f32, _: f32| 0.0;
        let mut walker = Thrower::new(Build::plain(1.75), Vec3::ZERO, 0.0, &snow, 777);
        let mut control = Thrower::new(Build::plain(1.75), Vec3::ZERO, 0.0, &snow, 777);
        let (mut now, mut base) = (Playing::default(), Playing::default());
        let wish = Wish {
            velocity: Vec3::Z,
            ..Default::default()
        };
        let (mut low, mut high) = (f32::MAX, f32::MIN);
        let mut crouch = 0.0_f32;
        let mut loaded = 0;
        let mut last = [None; 2];
        let head = walker.build().sk.find(&["Head"]).unwrap();
        for i in 0..720 {
            if i == 180 {
                walker.legs.anticipate(Approach {
                    grip: 0.3,
                    depth_m: 0.32,
                    load_kg: [0.0, 9.0],
                    duck: 1.0,
                });
            } else if i == 480 {
                walker.legs.anticipate(Approach::default());
            }
            walker.step(1.0 / 120.0, &wish, &snow, &mut now);
            control.step(1.0 / 120.0, &wish, &snow, &mut base);
            let (g, other) = (&now.wading, &base.wading);
            assert!(g.flex.iter().flatten().all(|v| (0.0..=1.0).contains(v)));
            for (k, t) in g.treads.iter().enumerate() {
                assert_eq!(t.swings, other.treads[k].swings);
                if t.swings {
                    last[k] = None;
                } else {
                    let p = last[k].get_or_insert(t.at);
                    assert!(p.distance(t.at) < 1e-4);
                }
            }
            if (270..480).contains(&i) {
                assert!(g.deep.abs() < 1e-5 && g.brace > 0.95);
                assert!(g.flex[12][1] > g.flex[12][0] + 0.45);
                assert!(g.fingers[1].curl > g.fingers[0].curl + 0.3);
                let y = g.body.pos[head].y;
                low = low.min(y);
                high = high.max(y);
                crouch = crouch.max(other.body.pos[head].y - y);
                if g.treads[0].load > 0.95 && g.flex[13][0] > g.flex[13][1] {
                    loaded += 1;
                }
            }
        }
        eprintln!(
            "head lowering {crouch:.3} m, retained head range {:.3} m, left stance frames {loaded}",
            high - low
        );
        assert!(crouch > 0.20 && high - low > 0.01 && loaded > 0);
        assert!(now.wading.brace < 0.001);
    }

    #[test]
    fn momentum_brakes_on_real_support_and_transfers_to_the_pelvis() {
        let slope = |_: f32, z: f32, _: f32| 0.05 * z;
        let wish = Wish {
            velocity: Vec3::Z,
            ..Default::default()
        };
        let trial = |grip, dt: f32, kg| {
            let mut walker = Wader::new(Build::plain(1.75), Vec3::ZERO, 0.0, &slope, 97);
            walker.anticipate(Approach {
                grip,
                load_kg: [0., kg],
                ..Default::default()
            });
            let mut now = Wading::default();
            for _ in 0..200 {
                walker.step(dt, &wish, &slope, &mut now);
                let Some(k) = now.treads.iter().position(|t| t.lands) else {
                    continue;
                };
                let mut control = walker.clone();
                let mut base = now.clone();
                assert!(!walker.slip(2, 0.65) && !walker.slip(k, f32::NAN));
                assert!(walker.slip(k, 0.65) && !walker.slip(k, 0.65));
                let origin = now.treads[k].at;
                let mut speed = 0.65;
                let mut peak = 0.0_f32;
                let mut stopped = None;
                for _ in 0..(0.50 / dt) as usize {
                    walker.step(dt, &wish, &slope, &mut now);
                    control.step(dt, &wish, &slope, &mut base);
                    let t = now.treads[k];
                    assert!(!t.swings && t.at.is_finite());
                    assert!(now.slip_mps[k] <= speed && t.velocity.z >= 0.);
                    speed = now.slip_mps[k];
                    peak = peak.max(now.brace - base.brace);
                    if speed == 0. {
                        assert!((t.at.z - *stopped.get_or_insert(t.at.z)).abs() < 1e-5);
                    } else {
                        assert!(t.velocity.z > 0.0);
                    }
                }
                let advance = now.treads[k].at - origin;
                let gain = now.treads[k].at.y - base.treads[k].at.y;
                assert!(gain > 0.0 && (gain - 0.05 * advance.z).abs() < 0.001);
                assert!(speed == 0.0 && peak > 0.04 && now.brace - base.brace < peak);
                let pelvis = now.body.pos[0].z - base.body.pos[0].z;
                assert!(pelvis > 0.0 && pelvis < advance.z);
                return (advance.z, pelvis);
            }
            panic!("no landing")
        };
        let ice = trial(0., 1. / 120., 12.);
        let firm = trial(1., 1. / 120., 12.);
        let light = trial(0., 1. / 120., 0.);
        let slower = trial(0., 1. / 60., 12.);
        eprintln!(
            "skid and pelvis m: ice {ice:?}, firm {firm:?}, empty {light:?}, 60Hz {slower:?}"
        );
        assert!(ice.0 > firm.0 * 2.0 && ice.0 < 0.2 && ice.1 > light.1);
        assert!((ice.0 - slower.0).abs() < 0.003);
    }

    #[test]
    fn asymmetric_carry_is_mirrored_and_invalid_samples_release() {
        let snow = |_: f32, _: f32, _: f32| 0.0;
        let mut walker = Wader::new(Build::plain(1.75), Vec3::ZERO, 0.0, &snow, 88);
        let mut pose = Wading::default();
        for side in [0, 1] {
            let mut load = [0.0; 2];
            load[side] = 12.0;
            walker.anticipate(Approach {
                load_kg: load,
                ..Default::default()
            });
            for _ in 0..180 {
                walker.step(1.0 / 120.0, &Wish::default(), &snow, &mut pose);
            }
            let sign = if side == 0 { 1.0 } else { -1.0 };
            assert!(pose.body.pos[0].x * sign < -0.015);
            assert!(pose.flex[10][side] > pose.flex[10][1 - side] + 0.25);
        }
        walker.anticipate(Approach {
            load_kg: [f32::NAN, -100.0],
            grip: f32::INFINITY,
            depth_m: f32::NAN,
            duck: f32::NAN,
        });
        for _ in 0..240 {
            walker.step(1.0 / 120.0, &Wish::default(), &snow, &mut pose);
        }
        assert!(pose.brace < 0.001 && pose.body.pos.iter().all(|p| p.is_finite()));
    }
}
