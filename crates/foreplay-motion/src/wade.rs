// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Walking through snow, from a packed path to snow over the knees.
//!
//! The snow decides. Whoever has the [`Wader`] says how high it lies and how
//! high it still stands under a boot with so much weight on it; a foot comes
//! down on top and sinks as the weight comes onto it, until the snow holds.
//! The next one is pulled up out of its own hole before it goes ahead, over
//! the edge if the leg can be lifted that far and through it if not. Speed is
//! what is left of somebody's strength: the deeper, the slower.
//!
//! What is measured: the cost of walking in snow (Pandolf, Haisman and Goldman
//! 1976, Ergonomics 19: the terrain factor grows with how deep the foot goes),
//! which gives the speed; longer strides in time, longer on the ground and
//! more bend in hip and knee the deeper a foot goes, as in loose sand (Journal
//! of Experimental Biology, jeb246787); shorter, flatter steps on what is
//! slippery (Cham and Redfern 2002). What is guessed, for want of anybody who
//! has measured it in deep snow: how the arms balance, how far the trunk goes
//! over the standing foot, and how high somebody lifts a leg before they
//! rather push through.

mod workload;
pub use workload::{Approach, FLEX_GROUPS};

use crate::body::{heel_turn, heel_up};
use crate::duo::{Build, Fingers};
use crate::give::Give;
use crate::limbs::One;
use crate::own::{Style, Upper, smooth};
use crate::skeleton::{Globals, wrap_pi};
use crate::strides::{ANKLE, Carriage, FORE, Sole};
use bevy_math::{Quat, Vec3};
use std::f32::consts::{PI, TAU};

/// Under the foot, a winter boot.
pub const SOLE: f32 = 0.03;
/// How fast they speed up, m/s2.
const GAIN: f32 = 1.5;
/// Higher than this over the other sole no foot is lifted: it goes through.
pub(crate) const LIFT: f32 = 0.42;

/// The snow: `(x, z, load)` gives the height at which a boot stands that
/// carries `load` of its owner's weight; with 0 that is the top.
pub type Snow<'a> = &'a dyn Fn(f32, f32, f32) -> f32;

/// What they want.
#[derive(Clone, Copy, Debug, Default)]
pub struct Wish {
    /// Over the ground; the snow may allow less.
    pub velocity: Vec3,
    /// The way to face, else the way they go.
    pub face: Option<f32>,
    /// What to look at, else the way ahead.
    pub look: Option<Vec3>,
    /// How hard they work, watts for each kilogram above rest: 3 is a brisk
    /// walk on a road, 6 what a fit person keeps up for some minutes.
    pub effort: f32,
}

/// A boot in or over the snow.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tread {
    /// Under the middle of the sole.
    pub at: Vec3,
    pub yaw: f32,
    /// The share of the weight on it.
    pub load: f32,
    /// It is on its way to the next place.
    pub swings: bool,
    pub velocity: Vec3,
    /// This moment it came down.
    pub lands: bool,
}

/// Somebody in the snow at this moment.
#[derive(Clone, Debug, Default)]
pub struct Wading {
    pub body: Globals,
    pub fingers: [Fingers; 2],
    pub treads: [Tread; 2],
    /// Remaining horizontal skid speed per boot, metres per second.
    pub slip_mps: [f32; 2],
    /// How deep they stand.
    pub deep: f32,
    /// Smoothed exertion for animation only (0 at rest, 1 working hard).
    pub exertion: f32,
    /// Chest expansion, -1 to 1. The face follows this same cycle.
    pub breath: f32,
    /// Remaining sideways (left positive) and upward eye turns, radians,
    /// after head motion. Zero lets the resting face look around freely.
    pub eye_turn: [f32; 2],
    /// Brief protective blink on a snow impact, 0 open to 1 shut.
    pub flinch: f32,
    /// Preparatory tension, 0 at ease to 1 braced.
    pub brace: f32,
    /// Filtered grip estimate of the approaching surface.
    pub grip: f32,
    /// Weight in each hand, kg, including snow carried by the action.
    pub load_kg: [f32; 2],
    /// Additional left/right muscle effort in [`FLEX_GROUPS`] order.
    pub flex: [[f32; 2]; FLEX_GROUPS.len()],
}

#[derive(Clone, Copy, Debug)]
struct Air {
    t: f32,
    takes: f32,
    from: Vec3,
    to: Vec3,
    yaw: [f32; 2],
    /// Heel up at the start.
    heel: f32,
    /// How high the sole goes at its highest.
    high: f32,
    /// How far out it goes round.
    round: f32,
}

#[derive(Clone, Copy, Debug)]
struct Foot {
    /// Under the ankle, at the sole.
    at: Vec3,
    yaw: f32,
    heel: f32,
    load: f32,
    /// How fast it sinks.
    sinks: f32,
    air: Option<Air>,
    velocity: Vec3,
}

/// Somebody who walks through snow.
#[derive(Clone)]
pub struct Wader {
    pub(crate) one: One,
    pub style: Style,
    /// Under the hips.
    pub(crate) at: Vec3,
    pub(crate) yaw: f32,
    velocity: Vec3,
    /// How fast they turn to the left.
    spin: f32,
    /// What is left of a turn, and how they faced when their feet were last free to turn with them.
    left: f32,
    fixed: f32,
    /// The speed they are after.
    after: Vec3,
    feet: [Foot; 2],
    /// The foot that came down last, and how long ago.
    last: usize,
    since: f32,
    /// Where in the stride the arms are.
    w: f32,
    going: f32,
    /// How deep a foot goes here.
    deep: f32,
    height: f32,
    sway: [f32; 2],
    pub(crate) eyes: Vec3,
    /// Where the feet stand when they are not under the hips: to the left and
    /// ahead of the middle, and turned, left and right.
    pub(crate) stance: Option<[(Vec3, f32); 2]>,
    /// They stay where they stand, whatever the body does.
    pub(crate) planted: bool,
    /// More bend in the knees than walking asks for, metres.
    pub(crate) low: f32,
    /// Knees that go out to the sides, radians, for whoever bends low between them.
    pub(crate) apart: f32,
    /// How far over the foot that stands the other one may come up; less, and it goes through the snow.
    pub(crate) lifts: f32,
    /// How much further apart the feet go, each to its side.
    pub(crate) wide: f32,
    /// Bent over something before them, radians.
    pub(crate) over: f32,
    seed: u32,
    breath_phase: f32,
    breath_rate: f32,
    preview: Approach,
    prepared: Approach,
    skid: [Vec3; 2],
    catch: f32,
    focus: Option<Vec3>,
    exertion: f32,
    /// Waist, back and neck give a little to steps, surges and stops.
    give: Option<Give>,
    give_root: Option<Vec3>,
}

fn mix(a: f32, b: f32, x: f32) -> f32 {
    a + (b - a) * x
}

/// The speed that some effort gives (W/kg above rest) where a foot goes so
/// deep.
#[must_use]
pub fn speed(deep: f32, effort: f32) -> f32 {
    (effort / cost(deep)).sqrt()
}

fn cost(deep: f32) -> f32 {
    1.5 * (1.30 + 8.2 * deep.max(0.0))
}

impl Wader {
    #[must_use]
    pub fn new(build: Build, at: Vec3, yaw: f32, snow: Snow, seed: u32) -> Self {
        let size = build.size;
        let feet = [1.0, -1.0].map(|s| {
            let p = at + Quat::from_rotation_y(yaw) * Vec3::X * (0.11 * s * size);
            Foot { at: p.with_y(snow(p.x, p.z, 0.6)), yaw: yaw + 0.14 * s, heel: 0.0, load: 0.5, sinks: 0.0, air: None, velocity: Vec3::ZERO }
        });
        let ground = 0.5 * (feet[0].at.y + feet[1].at.y);
        let mut one = One::new(build);
        one.calm = true;
        let give = Give::new(&one.build.sk);
        Self {
            one,
            style: Style::relaxed(),
            at: at.with_y(ground),
            yaw,
            velocity: Vec3::ZERO,
            spin: 0.0,
            left: 0.0,
            fixed: yaw,
            after: Vec3::ZERO,
            feet,
            last: 0,
            since: 9.0,
            w: 0.0,
            going: 0.0,
            deep: snow(at.x, at.z, 0.0) - ground,
            height: ground + (SOLE + 0.93) * size,
            sway: [0.0; 2],
            eyes: Quat::from_rotation_y(yaw) * Vec3::new(0.0, 0.8, 5.0),
            stance: None,
            planted: false,
            low: 0.0,
            apart: 0.0,
            lifts: LIFT,
            wide: 0.0,
            over: 0.0,
            seed,
            // Keep large seeds from swallowing sub-frame increments in f32.
            // Same cast member, same resting tempo. Keep gait RNG independent.
            breath_phase: (seed.wrapping_mul(2_654_435_769) >> 8) as f32 * (TAU / 16_777_216.0),
            breath_rate: 0.95 + 0.10 * (seed.wrapping_mul(2_246_822_519) >> 8) as f32 / 16_777_216.0,
            preview: Approach::default(),
            prepared: Approach::default(),
            skid: [Vec3::ZERO; 2],
            catch: 0.0,
            focus: None,
            exertion: 0.0,
            give,
            give_root: None,
        }
    }

    #[must_use]
    pub fn build(&self) -> &Build {
        &self.one.build
    }

    /// Length and width of the winter sole in metres. Use the same scale
    /// as ankle clearance and toe reach in the gait solver.
    #[must_use]
    pub fn boot_size(&self) -> [f32; 2] {
        [0.31, 0.115].map(|m| m * self.one.build.size)
    }

    /// Under the hips, the heading and the speed.
    #[must_use]
    pub fn place(&self) -> (Vec3, f32, Vec3) {
        (self.at, self.yaw, self.velocity)
    }

    /// Both feet are down and stay there.
    #[must_use]
    pub fn stands(&self) -> bool {
        self.going < 0.15 && self.lands() && self.left.abs() < 0.20
    }

    /// And they are where this stance wants them.
    pub(crate) fn ready(&self) -> bool {
        self.stands() && self.astray(Quat::from_rotation_y(self.yaw)).into_iter().all(|off| off < 0.15)
    }

    /// How far each foot is from where it belongs, in body sizes.
    fn astray(&self, heading: Quat) -> [f32; 2] {
        [0, 1].map(|f| {
            let home = self.home(f, self.at, heading);
            let s = self.toes(f);
            (home - self.feet[f].at).with_y(0.0).length() / self.one.build.size + 0.25 * wrap_pi(self.feet[f].yaw - self.yaw - s).abs()
        })
    }

    /// No foot is on its way.
    pub(crate) fn lands(&self) -> bool {
        self.feet.iter().all(|f| f.air.is_none())
    }

    fn dice(&mut self) -> f32 {
        self.seed = self.seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.seed >> 8) as f32 / (1u32 << 23) as f32 - 1.0
    }

    /// Seconds for two steps, and the share of them that a foot stands.
    fn pace(&self) -> (f32, f32) {
        let v = self.velocity.length() / self.one.build.size;
        let k = (self.deep / 0.40).clamp(0.0, 1.3);
        let flat = mix(0.92, 1.04, smooth(v / 1.2)) - 0.10 * (v - 1.35).clamp(0.0, 1.0);
        (flat + 0.50 * k, 0.62 + 0.05 * k)
    }

    /// Everything `dt` seconds later.
    pub fn step(&mut self, dt: f32, wish: &Wish, snow: Snow, now: &mut Wading) {
        if !dt.is_finite() {
            if let Some(give) = &mut self.give {
                give.reset();
            }
            self.give_root = None;
            return;
        }
        self.step_working(dt, wish, snow, now, 0.0);
        if let Some(give) = &mut self.give {
            let root = now.body.pos[self.one.joints.trunk[0]];
            if !root.is_finite() {
                give.reset();
                self.give_root = None;
            } else if dt > 0.0 {
                let max_step = (12.0 * dt).max(1.0);
                let jumped = self
                    .give_root
                    .is_some_and(|was| was.distance_squared(root) > max_step * max_step);
                if dt > 0.25 || jumped {
                    give.reset();
                    self.give_root = Some(root);
                } else {
                    self.give_root = Some(root);
                    give.rides(dt, &self.one, &mut now.body);
                }
            }
        }
        self.follow_focus(now);
    }

    /// Extra effort from lifting, digging or carrying.
    pub(crate) fn step_working(&mut self, dt: f32, wish: &Wish, snow: Snow, now: &mut Wading, effort: f32) {
        let near = |rate: f32| 1.0 - (-rate * dt).exp();
        let size = self.one.build.size;

        self.prepare(dt, now);

        // They go where they face, and turn by steps: the deeper, the less with each.
        let k = (self.deep / 0.40).clamp(0.0, 1.0);
        let asked = wish.velocity.with_y(0.0);
        let face = wish.face.unwrap_or(if asked.length() > 0.05 { asked.x.atan2(asked.z) } else { self.yaw });
        let mut turn = wrap_pi(face - self.yaw);
        self.left = turn;
        if self.planted {
            // Feet that stay where they are only let the hips turn so far.
            turn = wrap_pi(self.fixed - self.yaw) + wrap_pi(face - self.fixed).clamp(-0.12, 0.12);
        } else {
            self.fixed = self.yaw;
        }
        let quick = if self.going > 0.2 { mix(1.5, 0.85, k).min(1.3 / self.velocity.length().max(0.1)) } else { 1.8 };
        // Whoever is bent over something turns with small steps.
        let quick = quick * (1.0 - 0.55 * smooth(self.over / 0.9));
        let spin = (turn * 4.0).clamp(-quick, quick);
        self.spin += (spin - self.spin) * near(9.0);
        self.yaw = wrap_pi(self.yaw + self.spin * dt);
        // As fast as the snow lets them.
        let most = speed(self.deep, if wish.effort > 0.0 { wish.effort } else { 3.5 }) * size.sqrt();
        let mut to = asked.clamp_length_max(most);
        if wish.face.is_none() {
            to = Quat::from_rotation_y(self.yaw) * Vec3::Z * (to.length() * (1.0 - 0.45 * (self.spin.abs() / 0.8).min(1.0)));
        }
        self.after = to;
        let change = (to - self.velocity).clamp_length_max(GAIN * dt);
        self.velocity += change;
        let v = self.velocity.length();
        let moves = to.length() > 0.05 || v > 0.12;
        self.going += (smooth(v / (0.7 * size)) - self.going) * near(6.0);
        let heading = Quat::from_rotation_y(self.yaw);

        let (stride, duty) = self.pace();
        let double = stride * (duty - 0.5);
        let swing = stride * (1.0 - duty);
        self.since += dt;

        // In deep snow nobody glides: they stop on the new foot and heave themselves over it.
        let k = (self.deep / 0.40).clamp(0.0, 1.3);
        let u = (self.since / (0.5 * stride)).min(1.0);
        let surge = 1.0 - 0.28 * k.min(1.0) * (TAU * (u - 0.12)).cos();
        let by = self.velocity * (dt * surge);
        self.at.x += by.x;
        self.at.z += by.z;

        self.lift(moves, heading, (stride, duty, swing, double), snow);
        let mut sunk = [0.0; 2];
        for f in 0..2 {
            now.treads[f].lands = self.go(dt, f, heading, (stride, duty), snow);
            if self.feet[f].air.is_none() {
                let p = self.feet[f].at;
                sunk[f] = self.feet[f].load * (snow_round(snow, p, self.feet[f].yaw) - p.y).max(0.0);
            }
        }
        // Whose foot carries what.
        let other = 1 - self.last;
        let share = match (self.feet[0].air.is_some(), self.feet[1].air.is_some()) {
            (true, _) => 0.0,
            (_, true) => 1.0,
            _ if moves => {
                let s = smooth(self.since / double.max(0.05));
                if self.last == 0 { s } else { 1.0 - s }
            }
            _ => 0.5,
        };
        for (f, to) in [share, 1.0 - share].into_iter().enumerate() {
            let foot = &mut self.feet[f];
            foot.load += (to - foot.load).clamp(-5.0 * dt, 5.0 * dt);
        }
        let whole = (self.feet[0].load + self.feet[1].load).max(0.01);
        self.deep += ((sunk[0] + sunk[1]) / whole - self.deep) * near(3.0);
        now.deep = self.deep;
        now.slip_mps = self.skid.map(Vec3::length);
        let _ = other;

        // Invert speed() using achieved speed, so pushing into a bank at
        // walking speed costs more than walking on a path. The load gain and
        // recovery times are animation tuning, not a stamina simulation.
        let watts = cost(self.deep) * v * v / size;
        let carried = self.prepared.load_kg.iter().sum::<f32>() / (75.0 * size.powi(3));
        let demand = (watts / 9.0 + effort + 1.5 * carried).clamp(0.0, 1.0);
        self.exertion += (demand - self.exertion) * near(if demand > self.exertion { 1.4 } else { 0.32 });
        self.breath_phase = (self.breath_phase + dt * self.breath_rate * TAU / mix(4.2, 2.2, self.exertion)).rem_euclid(TAU);
        now.flinch = 0.0;
        now.exertion = self.exertion;
        now.breath = self.breath_phase.sin();

        self.pose(dt, wish, (stride, k), snow, now);
        for (t, f) in now.treads.iter_mut().zip(&self.feet) {
            let ahead = Quat::from_rotation_y(f.yaw) * Vec3::Z * (0.045 * size);
            (t.at, t.yaw, t.load, t.swings, t.velocity) = (f.at + ahead, f.yaw, f.load, f.air.is_some(), f.velocity);
        }
        now.recruit(effort);
    }

    /// Where a foot stands beside the hips.
    fn home(&self, f: usize, at: Vec3, heading: Quat) -> Vec3 {
        if let Some(stance) = self.stance {
            return at + heading * (stance[f].0 * self.one.build.size);
        }
        let s = if f == 0 { 1.0 } else { -1.0 };
        let wide = mix(0.115, 0.085, self.going) + 0.03 * (self.deep / 0.4).min(1.0);
        at + heading * Vec3::X * ((wide * self.one.build.size + self.wide) * s)
    }

    /// How far a foot points out.
    fn toes(&self, f: usize) -> f32 {
        let s = if f == 0 { 1.0 } else { -1.0 };
        self.stance.map_or(0.13 * s, |stance| stance[f].1)
    }

    /// Picks up a foot when it is time.
    fn lift(&mut self, moves: bool, heading: Quat, (stride, duty, swing, double): (f32, f32, f32, f32), snow: Snow) {
        if self.planted || !self.lands() {
            return;
        }
        let size = self.one.build.size;
        let off = self.astray(heading);
        let next = if self.since < 2.0 * double + 0.1 { 1 - self.last } else if off[0] > off[1] + 0.02 { 0 } else if off[1] > off[0] + 0.02 { 1 } else { 1 - self.last };
        // A leg that is stretched behind already does not wait for the whole weight to leave it.
        let waits = double * (1.0 - 0.75 * smooth((self.feet[next].heel - 0.52) / 0.15));
        if self.since < waits || !(moves || off[next] > 0.13) {
            return;
        }
        let (a, b, c) = (self.dice(), self.dice(), self.dice());
        let k = (self.deep / 0.4).min(1.2);
        // It leaves from its ball, heel up.
        let from = self.sole(next).ankle - Vec3::Y * ((ANKLE + SOLE) * size);
        self.feet[next].at = from;
        let takes = (swing * (1.0 + 0.05 * a)).max(0.34);
        let s = if next == 0 { 1.0 } else { -1.0 };
        let air = Air {
            t: 0.0,
            takes,
            from,
            to: from,
            yaw: [self.feet[next].yaw, self.yaw + 0.5 * self.spin * takes + self.toes(next) + 0.04 * b],
            heel: self.feet[next].heel,
            high: from.y,
            round: (0.015 + 0.055 * k) * s * size,
        };
        self.skid[next] = Vec3::ZERO;
        self.feet[next].air = Some(air);
        self.aim(next, heading, (stride, duty), snow, Vec3::new(0.012 * b, 0.02 * k * c, 0.0), 1.0);
    }

    /// Where a foot that is under way will come down.
    fn aim(&mut self, f: usize, heading: Quat, (stride, duty): (f32, f32), snow: Snow, off: Vec3, share: f32) {
        let size = self.one.build.size;
        let Some(air) = self.feet[f].air else { return };
        let left = (air.takes - air.t).max(0.0);
        let gains = (self.after - self.velocity).clamp_length_max(GAIN * left);
        let hips = self.at + (self.velocity + gains * 0.5) * left + (self.velocity + gains) * (0.5 * duty * stride);
        let to = self.home(f, hips, heading) + heading * (off * size + Vec3::Z * (mix(-0.085, -0.04, (self.deep / 0.3).min(1.0)) * size * self.going));
        // On its own side of the other one, also where they turn, and never in its place.
        let s = if f == 0 { 1.0 } else { -1.0 };
        let beside = heading.inverse() * (to - self.feet[1 - f].at);
        let to = to + heading * Vec3::X * (s * (0.15 * size - s * beside.x).max(0.0));
        let to = air.to.lerp(to, share);
        let to = to.with_y(snow_at(snow, to, air.yaw[1]));
        let stand = self.feet[1 - f].at.y;
        // Over the highest snow on the way, if the leg goes that high.
        let mut rim = f32::MIN;
        for i in 0..=6 {
            let p = air.from.lerp(to, i as f32 / 6.0);
            rim = rim.max(snow_at(snow, p, air.yaw[1]));
        }
        let k = (self.deep / 0.3).min(1.0);
        let clear = (rim + (mix(0.035, 0.075, k) + off.y) * size).min(stand + self.lifts * size).max(to.y + 0.01).max(air.from.y + 0.03 * size);
        let self_toes = self.toes(f);
        if let Some(air) = &mut self.feet[f].air {
            air.to = to;
            air.high = clear;
            let ahead = self.yaw + self.spin * left + self_toes;
            let off = wrap_pi(air.yaw[1] - ahead);
            air.yaw[1] -= (off - off.clamp(-0.06, 0.06)) * share;
        }
    }

    /// One foot, `dt` seconds later; true when it comes down.
    fn go(&mut self, dt: f32, f: usize, heading: Quat, pace: (f32, f32), snow: Snow) -> bool {
        let size = self.one.build.size;
        let was = self.feet[f].at;
        let mut lands = false;
        if let Some(mut air) = self.feet[f].air {
            air.t += dt;
            let u = (air.t / air.takes).min(1.0);
            self.feet[f].air = Some(air);
            if u < 0.55 {
                // Whoever changes their mind does not throw the foot about.
                self.aim(f, heading, pace, snow, Vec3::ZERO, 1.0 - (-16.0 * dt).exp());
            }
            let Some(air) = self.feet[f].air else { return false };
            // Up first, by as much as there is a hole to get out of.
            let hole = ((air.high - air.from.y) / (0.40 * size)).clamp(0.0, 1.0);
            let begins = 0.24 * hole;
            let x = smooth((u - begins) / (1.0 - begins));
            let mut p = air.from.lerp(air.to, x);
            let top = mix(0.36, 0.52, hole);
            // Down onto the snow with some speed left: it sinks on from there.
            p.y = if u < top {
                mix(air.from.y, air.high, smooth(u / top))
            } else {
                let d = (u - top) / (1.0 - top);
                mix(air.high, air.to.y, d * d * (2.2 - 1.2 * d))
            };
            p += heading * Vec3::X * (air.round * (PI * u).sin().powi(2));
            // Round the leg that stands, never through it, also where they turn.
            let past = heading.inverse() * (p - self.feet[1 - f].at);
            let s = if f == 0 { 1.0 } else { -1.0 };
            let near = (1.0 - (past.z / (0.42 * size)).powi(2)).max(0.0).powi(2);
            let lacks = mix(0.165, 0.225, (self.deep / 0.2).min(1.0)) * size * near - s * past.x;
            let soft = 0.02 * size;
            let out = 0.5 * (lacks + (lacks * lacks + soft * soft).sqrt());
            p += heading * Vec3::X * (s * out * near.sqrt() * smooth(5.0 * u) * smooth(5.0 * (1.0 - u)));
            let foot = &mut self.feet[f];
            foot.at = p;
            foot.yaw = air.yaw[0] + wrap_pi(air.yaw[1] - air.yaw[0]) * smooth(u * 1.1);
            // Toes hang while it is pulled out, and come up to land flat.
            let hang = air.heel.max(0.75 * hole);
            let pitch = if u < 0.30 { mix(air.heel, hang, smooth(u / 0.30)) } else { mix(hang, mix(-0.26, -0.04, hole), smooth((u - 0.30) / 0.50)) };
            foot.heel = pitch;
            if u >= 1.0 {
                foot.air = None;
                foot.sinks = 0.35;
                lands = true;
                self.last = f;
                self.since = 0.0;
            }
        } else {
            // As far as the weight on it presses it, not faster than it falls.
            let load = self.feet[f].load;
            let yaw = self.feet[f].yaw;
            let hold = if self.skid[f] != Vec3::ZERO {
                self.slide_plant(f, dt, snow)
            } else {
                snow_hold(snow, was, yaw, load)
            };
            let foot = &mut self.feet[f];
            let gap = foot.at.y - hold;
            let want = if gap > 0.0 { (gap * 14.0).min(1.5) } else { 0.0 };
            foot.sinks += (want - foot.sinks) * (1.0 - (-22.0 * dt).exp());
            foot.at.y -= (foot.sinks * dt).min(gap.max(0.0));
            if foot.heel < 0.0 {
                foot.heel = (foot.heel + 1.6 * dt).min(0.0);
            }
        }
        self.feet[f].velocity = (self.feet[f].at - was) / dt.max(1e-4);
        if lands {
            self.feet[f].velocity = Vec3::NEG_Y * 0.35;
        }
        lands
    }

    fn pose(&mut self, dt: f32, wish: &Wish, (stride, k): (f32, f32), snow: Snow, now: &mut Wading) {
        let size = self.one.build.size;
        let near = |rate: f32| 1.0 - (-rate * dt).exp();
        let heading = Quat::from_rotation_y(self.yaw);
        let going = self.going;
        // The arms keep time with the feet.
        let u = (self.since / (0.5 * stride)).min(1.0);
        let base = if self.last == 0 { 0.0 } else { PI };
        let late = wrap_pi(base + PI * u - self.w);
        self.w = wrap_pi(self.w + going * dt * TAU / stride + late * near(6.0) * going);
        let w = self.w;

        // Over the foot that carries.
        let mean = (self.feet[0].at * self.feet[0].load + self.feet[1].at * self.feet[1].load) / (self.feet[0].load + self.feet[1].load).max(0.01);
        let side = (heading.inverse() * (mean - self.at)).x;
        let relaxed = Style::relaxed();
        let sway_gain = (self.style.sway / relaxed.sway).clamp(0.7, 1.25);
        // Move the pelvis toward the support leg before the next boot sinks.
        // Counterweight an asymmetric hand load on the opposite side.
        let load = self.prepared.load_kg.map(|kg| (kg / 12.0).min(1.0));
        let counter = load[1] - load[0];
        let want = side * (mix(0.80, sway_gain * mix(0.32, 0.62, k.min(1.0)), going)
            + 0.12 * now.brace * going) + 0.025 * size * counter;
        let q = 7.5;
        self.sway[1] = (self.sway[1] + (want - self.sway[0]) * q * q * dt) / (1.0 + q * dt).powi(2);
        self.sway[0] += self.sway[1] * dt;
        let sway = self.sway[0];

        let work = k.min(1.0) * going;
        // Most of the push comes as the weight goes up onto the new foot.
        let push = (-((u - 0.42) / 0.26).powi(2)).exp();
        let duck = self.prepared.duck;
        let bow = 0.52 * duck + 0.08 * now.brace + 0.10 * work + 0.10 * work * push + 3.0 * self.low.min(0.12) + self.over;
        // The chest leans over the foot that stands, most when it stands alone: 2 to 4 degrees on
        // uneven ground (CMU 03, 36).
        let lean = 0.055 * counter + mix(0.5 * sway / size, w.sin() * mix(0.025, 0.055, k.min(1.0)), going);
        let mut turn = heading * Quat::from_rotation_x(0.35 * bow);
        let mut hips = self.at + heading * Vec3::new(sway, 0.0, (-0.05 * work - 0.35 * bow * 0.3) * size - 0.35 * self.low);
        turn = turn.normalize();

        // As high as the legs that carry reach.
        let mut top = f32::MAX;
        let ankles = [0, 1].map(|f| self.sole(f).ankle);
        for f in 0..2 {
            let foot = &self.feet[f];
            let most = self.one.hips_over(f, hips, turn, ankles[f]);
            let gone = foot.air.map_or(0.0, |a| 1.0 - smooth((a.t / a.takes - 0.45) / 0.55));
            // A leg that gives its weight away may come up on its toes.
            let give = if foot.air.is_none() { 0.05 + 0.10 * (1.0 - foot.load) * going } else { 0.0 };
            top = top.min(most + (0.6 * gone + give) * size);
        }
        // A foot that still sinks will not hold them up before it is down.
        let floor = self.feet.map(|f| f.at.y.min(snow_hold(snow, f.at, f.yaw, 1.0)));
        let stand = floor[0] * self.feet[0].load + floor[1] * self.feet[1].load;
        let stand = stand / (self.feet[0].load + self.feet[1].load).max(0.01);
        // Up over the standing foot, down between two.
        // Vary the rise without changing mean clearance or moving the soles.
        let rise = 0.020 * (self.style.bounce / relaxed.bounce).clamp(0.6, 1.2);
        let vault = mix(0.945, 0.932 - rise * (2.0 * w - 0.5).cos(), going) - 0.012 * work;
        let lower = (0.19 * duck + 0.045 * now.brace) * size;
        let easy = stand + (SOLE + vault) * size - self.low.max(lower);
        let want = top.min(easy);
        let rate = if want < self.height { 16.0 + 160.0 * (self.height - want) / size } else { 9.0 };
        self.height += (want - self.height) * near(rate);
        hips.y = self.height;

        let mut heels = self.feet.map(|f| f.heel);
        let soles = self.reach_down(dt, hips, turn, &mut heels);
        for f in 0..2 {
            if self.feet[f].air.is_none() {
                self.feet[f].heel = heels[f];
            }
        }

        let v = self.velocity.length() / size;
        let breath = now.breath * (1.0 + 1.2 * self.exertion);
        // Only sustained hard work draws the shoulders in and softens
        // the swing. Keep the inherited style and leave foot timing alone.
        let tired = smooth((self.exertion - 0.45) / 0.55);
        let mut style = self.style;
        style.lean += 2.0 * tired;
        style.arm_swing *= 1.0 - 0.18 * tired;
        style.elbow += 3.0 * tired;
        let walk = Upper {
            lean: style.lean + 1.0 + 6.0 * work - 0.35 * breath,
            head_down: style.head_down,
            arm_swing: style.arm_swing * (v / 1.3).min(1.2) + 9.0 * work,
            arm_back: 1.0 - 9.0 * work,
            elbow: style.elbow + 14.0 * work,
            elbow_swing: style.arm_swing * 0.45,
            hip_turn: style.hip_turn + 3.0 * work,
            // Also on uneven ground, with a load and over something high (CMU 03, 36, 113).
            hip_drop: 5.0,
            arm_down: 79.0,
            twist: 0.0,
        };
        let upper = Upper::standing(&style, breath).lerp(&walk, going);
        let knees = [0, 1].map(|f| 0.06 + self.apart + self.feet[f].air.map_or(0.0, |a| 0.28 * work * (PI * (a.t / a.takes).min(1.0)).sin()));
        // Arms go out against a fall, the one on the high side further.
        let arms = [0, 1].map(|i| {
            let s = if i == 0 { 1.0 } else { -1.0 };
            [
                0.13 + 0.24 * work - 1.6 * s * sway * work + 0.18 * (1.0 - self.prepared.grip),
                0.05 * work + 0.8 * bow + 0.15 * load[i],
                0.25 * work + 0.45 * load[i],
            ]
        });
        let bend = Vec3::new(bow, lean, 0.0);
        let g = &mut now.body;
        self.one.carry(&Carriage { hips, turn, upper, w, bend, soles, knees, arms }, g);

        // Turning and backing up can point the feet and view in opposite
        // directions. Respect explicit facing even without a separate look.
        let ahead = if wish.face.is_some() || wish.velocity.with_y(0.0).length_squared() > 0.04 {
            Quat::from_rotation_y(self.yaw + self.left.clamp(-0.42, 0.42)) * Vec3::Z
        } else if v > 0.2 {
            self.velocity.normalize()
        } else {
            heading * Vec3::Z
        };
        let far = mix(9.0, 4.5, work);
        let spot = wish.look.unwrap_or(self.at + ahead * far + Vec3::Y * mix(1.35, 0.6, work) * size) - self.at;
        // Orient the eyes faster than the head. Do not steer the neck twice.
        // A near target is fixed in world space as the body steps toward it.
        let target = self.at + spot;
        let focus = self.focus.get_or_insert(self.at + self.eyes);
        *focus += (target - *focus) * near(24.0);
        if wish.look.is_none() && going < 0.02 && self.spin.abs() < 0.05 {
            self.focus = None;
        }
        self.eyes += (spot - self.eyes) * near(5.0);
        self.one.gaze(heading, self.at + self.eyes, g);
        self.at_ease(g);
        now.fingers = load.map(|kg| Fingers { curl: 0.30 + 0.60 * kg, ..Fingers::default() });
    }

    /// Re-evaluate after balance and Give without advancing either filter.
    pub(crate) fn follow_focus(&self, now: &mut Wading) {
        now.eye_turn = self.focus.map_or([0.0; 2], |target| {
            let head = self.one.joints.neck[2];
            let local = now.body.rot[head].inverse() * (target - self.one.eyes(&now.body));
            // A point directly behind the skull has no preferred side.
            let z = local.z.max(0.15 * self.one.build.size);
            [local.x.atan2(z).clamp(-0.48, 0.48),
             local.y.atan2(local.x.hypot(z)).clamp(-0.35, 0.35)]
        });
    }

    /// How much of the weight each foot carries, none for one that is off the ground.
    pub(crate) fn treads(&self) -> [Option<f32>; 2] {
        self.feet.map(|f| f.air.is_none().then_some(f.load))
    }

    /// The soles under hips that are somewhere: what stands stays, and a heel
    /// comes up where the leg is too short.
    pub(crate) fn reach_down(&self, dt: f32, hips: Vec3, turn: Quat, heels: &mut [f32; 2]) -> [Sole; 2] {
        let size = self.one.build.size;
        [0, 1].map(|f| {
            let foot = &self.feet[f];
            if foot.air.is_some() {
                return self.sole(f);
            }
            let s = if f == 0 { 1.0 } else { -1.0 };
            let socket = hips + turn * (Vec3::new(0.085 * s, -0.05, 0.0) * size);
            let flat = Quat::from_rotation_y(foot.yaw);
            let ankle = foot.at + Vec3::Y * ((ANKLE + SOLE) * size);
            let ball = flat * Vec3::new(0.0, -ANKLE + 0.02, FORE) * size;
            // The heel comes up as the weight leaves for the other foot.
            let leaves = if f != self.last { 0.42 * self.going * smooth(1.0 - foot.load) } else { 0.0 };
            let up = heel_up(socket, ankle, ball, 0.84 * 0.985 * size).max(leaves);
            if heels[f] >= 0.0 {
                heels[f] += (up - heels[f]).clamp(-4.0 * dt, 5.0 * dt);
            }
            self.sole_at(f, heels[f])
        })
    }

    /// Under both feet: the middle, near the height of the lower sole. On a bank the leg uphill is
    /// the one that has to fold, so it gets a little more room.
    pub(crate) fn between(&self) -> Vec3 {
        let [a, b] = self.feet.map(|f| f.at);
        a.midpoint(b).with_y(a.y.min(b.y) + 0.35 * (a.y - b.y).abs())
    }

    /// How high the sole is that stands higher.
    pub(crate) fn highest(&self) -> f32 {
        self.feet[0].at.y.max(self.feet[1].at.y)
    }

    /// Arms are told roughly; the shoulders make it easy.
    pub(crate) fn at_ease(&self, g: &mut Globals) {
        for arm in self.one.joints.arms {
            for j in [arm[1], arm[2]] {
                self.one.eased(j, g);
            }
        }
    }

    /// A foot with its heel up or its toes up.
    fn sole(&self, f: usize) -> Sole {
        self.sole_at(f, self.feet[f].heel)
    }

    fn sole_at(&self, f: usize, heel: f32) -> Sole {
        let size = self.one.build.size;
        let foot = &self.feet[f];
        let flat = Quat::from_rotation_y(foot.yaw);
        let ankle = foot.at + Vec3::Y * ((ANKLE + SOLE) * size);
        if foot.air.is_some() || heel < 0.0 {
            return Sole { ankle, turn: flat * Quat::from_rotation_x(heel), toe: 0.0 };
        }
        let ball = flat * Vec3::new(0.0, -ANKLE + 0.02, FORE) * size;
        let q = heel_turn(ball, heel);
        Sole { ankle: ankle + ball - q * ball, turn: q * flat, toe: 0.8 * heel }
    }

    /// Strain of the joint that hurts most, where 1 is the end of its range, and its name.
    #[must_use]
    pub fn strain(&self, now: &Globals) -> (f32, String) {
        let j = &self.one.joints;
        let legs = j.legs.iter().flat_map(|l| &l[..2]);
        legs.chain(j.arms.iter().flatten())
            .chain(&j.trunk[1..])
            .chain(&j.neck)
            .map(|i| (self.one.rules.pain(now, *i), self.one.build.sk.names[*i].clone()))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap_or_default()
    }
}

/// Heel, middle and ball of a boot.
fn under(p: Vec3, yaw: f32) -> [Vec3; 3] {
    [-0.05, 0.04, 0.13].map(|z| p + Quat::from_rotation_y(yaw) * Vec3::Z * z)
}

/// What a boot without weight lies on.
fn snow_at(snow: Snow, p: Vec3, yaw: f32) -> f32 {
    under(p, yaw).map(|q| snow(q.x, q.z, 0.0)).into_iter().fold(f32::MIN, f32::max)
}

fn snow_hold(snow: Snow, p: Vec3, yaw: f32, load: f32) -> f32 {
    under(p, yaw).map(|q| snow(q.x, q.z, load)).into_iter().sum::<f32>() / 3.0
}

/// How high the snow is beside a boot.
fn snow_round(snow: Snow, p: Vec3, yaw: f32) -> f32 {
    let side = Quat::from_rotation_y(yaw) * Vec3::X * 0.22;
    0.5 * (snow(p.x + side.x, p.z + side.z, 0.0) + snow(p.x - side.x, p.z - side.z, 0.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    const DT: f32 = 1.0 / 60.0;
    const CELL: f32 = 0.05;

    #[test]
    fn breath_keeps_phase_with_load_and_recovers_after_a_stop() {
        let snow = |_: f32, _: f32, _: f32| 0.0;
        let mut me = Wader::new(Build::plain(1.75), Vec3::ZERO, 0.0, &snow, u32::MAX);
        let mut now = Wading::default();
        let mut peak = 0.0_f32;
        let mut low = 1.0_f32;
        for tick in 0..1800 {
            let before = me.breath_phase.sin();
            let load = if tick < 480 { 0.35 } else { 0.0 };
            me.step_working(1.0 / 120.0, &Wish::default(), &snow, &mut now, 1.5 * load);
            assert!((now.breath - before).abs() <= 1.05 * TAU / (120.0 * 2.2) + 1e-5);
            peak = peak.max(now.exertion);
            low = low.min(now.breath);
            assert!(now.treads.iter().all(|f| !f.swings));
        }
        assert!(peak > 0.50 && now.exertion < 0.02 && low < -0.99);
    }

    #[test]
    fn looks_into_turn_and_explicit_target_overrides_it() {
        let snow = |_: f32, _: f32, _: f32| 0.0;
        let mut me = Wader::new(Build::plain(1.75), Vec3::ZERO, 0.0, &snow, 3);
        let mut now = Wading::default();
        let mut wish = Wish { velocity: Vec3::X, ..Default::default() };
        for _ in 0..10 { me.step(DT, &wish, &snow, &mut now); }
        assert!(me.eyes.x.atan2(me.eyes.z) > me.yaw + 0.05);
        wish.look = Some(Vec3::new(-2.0, 1.4, 4.0));
        for _ in 0..24 { me.step(DT, &wish, &snow, &mut now); }
        assert!(me.eyes.x < 0.0);
    }

    #[test]
    fn eyes_lead_the_neck_then_release_to_idle() {
        let snow = |_: f32, _: f32, _: f32| 0.0;
        let mut me = Wader::new(Build::plain(1.75), Vec3::ZERO, 0.0, &snow, 71);
        let mut now = Wading::default();
        let mut wish = Wish::default();
        for _ in 0..60 { me.step(DT, &wish, &snow, &mut now); }
        wish.look = Some(Vec3::new(2.0, 1.65, 4.0));
        for _ in 0..5 { me.step(DT, &wish, &snow, &mut now); }
        let lead = now.eye_turn[0];
        for _ in 0..90 { me.step(DT, &wish, &snow, &mut now); }
        assert!(lead > 0.10 && now.eye_turn[0].abs() < lead, "{lead} {:?}", now.eye_turn);
        me.step(DT, &Wish::default(), &snow, &mut now);
        assert_eq!(now.eye_turn, [0.0; 2]);
    }

    #[test]
    fn individual_rhythms_replay_without_advancing_gait_rng() {
        let snow = |_: f32, _: f32, _: f32| 0.0;
        let sample = |seed| {
            let mut walker = Wader::new(Build::plain(1.75), Vec3::ZERO, 0.0, &snow, seed);
            let mut now = Wading::default();
            for _ in 0..240 { walker.step(DT, &Wish::default(), &snow, &mut now); }
            assert_eq!(walker.seed, seed);
            (walker.breath_rate, now.breath)
        };
        assert_eq!(sample(7), sample(7));
        // Previously the phase repeated every six cast members.
        let (a, b) = (sample(7), sample(13));
        assert_ne!(a.0, b.0);
        assert_ne!(a.1, b.1);
    }

    #[test]
    fn backpedalling_keeps_the_look_ahead_without_a_target() {
        let snow = |_: f32, _: f32, _: f32| 0.0;
        let mut me = Wader::new(Build::plain(1.75), Vec3::ZERO, 0.0, &snow, 3);
        let mut now = Wading::default();
        let wish = Wish { velocity: Vec3::NEG_Z * 0.6, face: Some(0.0), ..Wish::default() };
        for _ in 0..180 { me.step(DT, &wish, &snow, &mut now); }
        assert!(me.at.z < -1.0 && me.eyes.z > 4.0);
        assert!(now.eye_turn[0].abs() < 0.15 && now.eye_turn[1].abs() < 0.15);
    }

    #[test]
    fn sustained_work_changes_carriage_without_retiming_the_boots() {
        let snow = |_: f32, _: f32, _: f32| 0.0;
        let mut easy = Wader::new(Build::plain(1.75), Vec3::ZERO, 0.0, &snow, 7);
        let mut hard = easy.clone();
        let (mut a, mut b) = (Wading::default(), Wading::default());
        let wish = Wish { velocity: Vec3::Z * 0.9, ..Wish::default() };
        let wrist = easy.build().sk.find(&["LeftHand"]).unwrap();
        let mut change = 0.0_f32;
        for _ in 0..300 {
            easy.step_working(DT, &wish, &snow, &mut a, 0.0);
            hard.step_working(DT, &wish, &snow, &mut b, 0.8);
            for f in 0..2 {
                assert_eq!(a.treads[f].lands, b.treads[f].lands);
                assert_eq!(a.treads[f].at, b.treads[f].at);
            }
            change = change.max(a.body.pos[wrist].distance(b.body.pos[wrist]));
        }
        assert!(change > 0.01 && b.exertion > 0.9);
        let tall = Wader::new(Build::plain(1.90), Vec3::ZERO, 0.0, &snow, 7);
        assert_eq!(easy.boot_size(), [0.31, 0.115]);
        assert!(tall.boot_size()[0] > easy.boot_size()[0]);
    }

    /// Snow of one depth that keeps every hole.
    struct Yard {
        deep: f32,
        holds: f32,
        holes: RefCell<std::collections::HashMap<(i32, i32), f32>>,
    }

    impl Yard {
        fn top(&self, x: f32, z: f32, load: f32) -> f32 {
            let c = ((x / CELL).round() as i32, (z / CELL).round() as i32);
            let top = self.holes.borrow().get(&c).copied().unwrap_or(self.deep);
            top.min(mix(self.deep, self.holds, (load * 1.6).min(1.0).powf(0.5)))
        }

        fn press(&self, t: &Tread) {
            for i in -2..=2 {
                for k in -3..=3 {
                    let p = t.at + Quat::from_rotation_y(t.yaw) * Vec3::new(i as f32 * 0.025, 0.0, k as f32 * 0.045);
                    let c = ((p.x / CELL).round() as i32, (p.z / CELL).round() as i32);
                    let mut h = self.holes.borrow_mut();
                    let y = h.entry(c).or_insert(self.deep);
                    *y = y.min(t.at.y);
                }
            }
        }
    }

    /// A walk through snow that a loaded boot goes `sinks` deep in: how fast,
    /// how much a standing foot slides, how high a swinging one goes over the
    /// snow, what hurts, how fast a hand or the hips change speed.
    fn walk(sinks: f32) -> [f32; 7] {
        let yard = Yard { deep: sinks + 0.05, holds: 0.05, holes: RefCell::default() };
        let mut me = Wader::new(Build::plain(1.75), Vec3::ZERO, 0.0, &|x, z, l| yard.top(x, z, l), 3);
        let mut now = Wading::default();
        let mut wish = Wish { velocity: Vec3::Z * 1.4, effort: 4.0, ..Wish::default() };
        let hips = me.one.joints.trunk[0];
        let (mut slide, mut over, mut pain, mut jerk, mut off) = (0.0f32, f32::MAX, (0.0, String::new()), 0.0f32, 0.0f32);
        let (mut room, mut straight) = (f32::MAX, 0.0);
        let mut was: Vec<Vec<Vec3>> = vec![];
        let mut top = [f32::MIN; 2];
        let (mut jerks, mut worst) = ([0.0f32; 6], 0);
        for i in 0..60 * 14 {
            // After nine seconds to the left, two later to the right.
            let way = if i < 60 * 9 { 0.0 } else if i < 60 * 11 { 0.9 } else { -0.5f32 };
            wish.velocity = Quat::from_rotation_y(way) * Vec3::Z * 1.4;
            me.step(DT, &wish, &|x, z, l| yard.top(x, z, l), &mut now);
            for (f, t) in now.treads.iter().enumerate() {
                if t.swings {
                    top[f] = top[f].max(t.at.y - yard.deep);
                } else {
                    yard.press(t);
                    slide = slide.max(t.velocity.with_y(0.0).length());
                }
                if t.lands && i > 200 {
                    over = over.min(top[f]);
                    top[f] = f32::MIN;
                }
                let ankle = now.body.pos[me.one.joints.legs[f][2]];
                off = off.max(ankle.distance(me.sole(f).ankle));
            }
            if i == 60 * 9 {
                straight = me.at.z;
            }
            if i > 30 {
                // Boots and trousers need room between the legs.
                let l = me.one.joints.legs.map(|l| [now.body.pos[l[0]], now.body.pos[l[1]], now.body.pos[l[2]]]);
                for a in 0..=20 {
                    for b in 0..=20 {
                        let on = |l: &[Vec3; 3], x: i32| l[1].lerp(l[2], x as f32 / 20.0);
                        room = room.min(on(&l[0], a).distance(on(&l[1], b)));
                    }
                }
                let p = me.strain(&now.body);
                if p.0 > pain.0 {
                    pain = p;
                }
            }
            was.push([hips, me.one.joints.arms[0][3], me.one.joints.arms[1][3], me.one.joints.neck[2], me.one.joints.legs[0][1], me.one.joints.legs[1][1]].map(|j| now.body.pos[j]).to_vec());
            if let [.., a, b, c] = was.as_slice() {
                for (n, ((a, b), c)) in a.iter().zip(b).zip(c).enumerate() {
                    let j = (*a - *b * 2.0 + *c).length() / (DT * DT);
                    jerks[n] = jerks[n].max(j);
                    if j > jerk {
                        (jerk, worst) = (j, i);
                    }
                }
            }
        }
        let fast = straight / 9.0;
        println!("sinks {sinks}: {fast:.2} m/s, slides {slide:.3}, over the snow {over:.3}, pain {pain:?}, jerk {jerks:.0?} at {worst}, ankles off {off:.3}, legs {room:.3} apart, deep {:.2}, stride {:?}", me.deep, me.pace());
        // Knees swing hard by themselves; hips, hands and head do not.
        [fast, slide, over, pain.0, jerks[..4].iter().fold(jerk * 0.57, |a, b| a.max(*b)), off, room]
    }

    #[test]
    fn deeper_is_slower_and_every_foot_stays_where_it_stands() {
        let all = [0.0, 0.03, 0.15, 0.30, 0.40, 0.55].map(walk);
        for w in all.windows(2) {
            assert!(w[1][0] < w[0][0] + 0.01, "{all:?}");
        }
        for (i, [_, slide, over, pain, jerk, off, room]) in all.into_iter().enumerate() {
            assert!(slide < 0.02 && pain < 1.0 && jerk < 90.0 && off < 0.045 && room > 0.11, "{i}: {slide} {pain} {jerk} {off} {room}");
            assert!(i > 4 || over > 0.01, "{i}: {over}");
        }
    }

    fn angle_deg(a: Quat, b: Quat) -> f32 {
        let q = (a.conjugate() * b).normalize();
        (2.0 * Vec3::new(q.x, q.y, q.z).length().atan2(q.w.abs())).to_degrees()
    }

    fn run_wader_pair(
        rate: f32,
        seconds: f32,
        wish_at: impl Fn(f32) -> Wish,
    ) -> ([f32; 2], [f32; 2]) {
        let snow = |_: f32, _: f32, _: f32| 0.0;
        let dt = 1.0 / rate;
        let mut live = Wader::new(Build::plain(1.75), Vec3::ZERO, 0.0, &snow, 19);
        let mut stiff = live.clone();
        assert!(live.give.is_some());
        stiff.give.as_mut().unwrap().much = 0.0;
        let chest = live.one.joints.trunk[3];
        let head = live.one.joints.neck[2];
        let mut out_l = Wading::default();
        let mut out_s = Wading::default();
        let mut peak = [0.0f32; 2];
        let mut end = [0.0f32; 2];
        let steps = (seconds * rate) as usize;
        for i in 0..steps {
            let wish = wish_at(i as f32 * dt);
            live.step(dt, &wish, &snow, &mut out_l);
            stiff.step(dt, &wish, &snow, &mut out_s);
            let d_chest = angle_deg(out_l.body.rot[chest], out_s.body.rot[chest]);
            let d_head = angle_deg(out_l.body.rot[head], out_s.body.rot[head]);
            peak = [peak[0].max(d_chest), peak[1].max(d_head)];
            end = [d_chest, d_head];
        }
        (peak, end)
    }

    #[test]
    fn standing_still() {
        // Initial hip-height settle (0.93 -> 0.945) produces a tiny sub-0.1 deg twitch.
        let (peak, end) = run_wader_pair(60.0, 2.0, |_| Wish::default());
        assert!(peak[0] < 0.10 && peak[1] < 0.10, "peak {peak:?}");
        assert!(end[0] < 0.05 && end[1] < 0.05, "end {end:?}");
    }

    #[test]
    fn surge_stop_gives_and_settles() {
        let (peak, end) = run_wader_pair(60.0, 4.0, |t| {
            let v = if t < 0.5 || t >= 1.5 { Vec3::ZERO } else { Vec3::Z * 1.6 };
            Wish { velocity: v, effort: 5.0, ..Wish::default() }
        });
        assert!(peak[0] > 0.25 && peak[1] > 0.25, "peak {peak:?}");
        assert!(end[0] < peak[0] * 0.25 && end[1] < peak[1] * 0.25, "peak {peak:?} end {end:?}");
    }

    #[test]
    fn rate_consistent_and_teleport_safe() {
        let wish_at = |t: f32| {
            let v = if t < 0.4 || t >= 1.4 { Vec3::ZERO } else { Vec3::Z * 1.5 };
            Wish { velocity: v, effort: 5.0, ..Wish::default() }
        };
        let (p60, _) = run_wader_pair(60.0, 2.5, wish_at);
        let (p120, _) = run_wader_pair(120.0, 2.5, wish_at);
        for k in 0..2 {
            let ratio = p120[k] / p60[k].max(1e-4);
            assert!((0.65..1.55).contains(&ratio), "p60 {p60:?} p120 {p120:?}");
        }

        // Teleport resets Give cleanly without a spike.
        let snow = |_: f32, _: f32, _: f32| 0.0;
        let mut live = Wader::new(Build::plain(1.75), Vec3::ZERO, 0.0, &snow, 29);
        let mut stiff = live.clone();
        stiff.give.as_mut().unwrap().much = 0.0;
        let chest = live.one.joints.trunk[3];
        let head = live.one.joints.neck[2];
        let mut out_l = Wading::default();
        let mut out_s = Wading::default();
        let go = Wish { velocity: Vec3::Z * 1.5, effort: 5.0, ..Wish::default() };
        for _ in 0..30 {
            live.step(DT, &go, &snow, &mut out_l);
            stiff.step(DT, &go, &snow, &mut out_s);
        }
        let jump = Vec3::new(10.0, 0.0, 0.0);
        live.at += jump;
        stiff.at += jump;
        for f in &mut live.feet { f.at += jump; }
        for f in &mut stiff.feet { f.at += jump; }
        live.step(DT, &Wish::default(), &snow, &mut out_l);
        stiff.step(DT, &Wish::default(), &snow, &mut out_s);
        let d_chest = angle_deg(out_l.body.rot[chest], out_s.body.rot[chest]);
        let d_head = angle_deg(out_l.body.rot[head], out_s.body.rot[head]);
        assert!(d_chest < 1e-3 && d_head < 1e-3, "teleport spike {d_chest} {d_head}");

        // dt > 0.25 resets cleanly without NaN or hang.
        live.step(0.5, &Wish::default(), &snow, &mut out_l);
        assert!(out_l.body.pos.iter().all(|v| v.is_finite()));
        assert!(out_l.body.rot.iter().all(|q| q.is_finite()));

        // NaN dt resets Give and clears give_root safely.
        let mut nan_case = Wader::new(Build::plain(1.75), Vec3::ZERO, 0.0, &snow, 31);
        let mut out_n = Wading::default();
        nan_case.step(DT, &Wish::default(), &snow, &mut out_n);
        assert!(nan_case.give_root.is_some());
        nan_case.step(f32::NAN, &Wish::default(), &snow, &mut out_n);
        assert!(nan_case.give_root.is_none());
    }
}
