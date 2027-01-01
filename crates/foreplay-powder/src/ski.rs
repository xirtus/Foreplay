// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Two skis, a pair of legs and a weight above them.
//!
//! The snow decides everything. Legs push the skis down, the snow packs until it is dense enough to push
//! back as hard, and that is how deep they ride. An edge holds as much as the snow it cuts into can bear
//! before it shears; past that the skis skid. Nobody is kept on the surface: where the snow cannot carry
//! them, they go through it.
//!
//! +z is ahead, +x to the left, +y up; `turn` above 0 is to the left.
//!
//! Where the numbers come from:
//! - pressure against density: `foreplay_snow` (hand hardness of natural snow);
//! - what an edge holds: Mössner et al., *Journal of Glaciology* 2013, and Federolf's slopes quoted there;
//! - friction along and across a ski: Gao et al. 2024 (arXiv 2411.08056), 0.06 and 0.55;
//! - lift from trapped air, 40 % at 20 m/s on packed snow and much less in powder: Wu et al. 2006;
//! - ours, fitted by eye: how much a moving ski planes, how quick and strong legs are.

use bevy_math::{Quat, Vec3};
use std::f32::consts::{FRAC_PI_2, PI};
use foreplay_snow::cover::{Column, Cover, Land, Plank, strength};

pub(crate) const GRAVITY: f32 = 9.81;
const AIR: f32 = 1.1;
/// Along the ski, and across it when it scrapes.
const GLIDES: f32 = 0.05;
const SCRAPES: f32 = 0.60;
/// How quickly legs get skis to swing round, rad/s2: two skis with boots have about 2.4 kg m2 about their middle, and
/// two hips turn them with about 120 Nm. Both are estimates.
const PIVOTS: f32 = 50.0;
/// How quickly a leg that bears little gets going as it stretches or folds, m/s2. A guess: a jump without weights
/// reaches 2.5 to 3 m/s over 0.1 to 0.15 s at the end of the push.
const STRIDES: f32 = 80.0;
/// Legs that reach for the snow over a short hop are almost straight, as a share of their length; knees never lock.
const REACHES: f32 = 0.98;
/// And across the way on edges set steeply, as in a hard stop: a filmed skier leans back 45 to 50 degrees against it,
/// so it holds about as much as they weigh.
const STOPS: f32 = 1.05;
/// Longest time step the legs are worked out with.
const STEP: f32 = 1.0 / 240.0;

/// A pair of skis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Skis {
    pub length: f32,
    /// Width under the boot.
    pub waist: f32,
    /// Radius of the curve cut into its side.
    pub sidecut: f32,
}

impl Skis {
    pub const PISTE: Self = Self {
        length: 1.68,
        waist: 0.070,
        sidecut: 15.0,
    };
    pub const MOGUL: Self = Self {
        length: 1.80,
        waist: 0.066,
        sidecut: 19.0,
    };
    pub const POWDER: Self = Self {
        length: 1.86,
        waist: 0.116,
        sidecut: 20.0,
    };

    /// What carries, both together. Tips and tails curve up out of it.
    #[must_use]
    pub fn area(&self) -> f32 {
        2.0 * 0.88 * self.length * (self.waist + 0.018)
    }
}

/// Who stands on them.
#[derive(Clone, Copy, Debug)]
pub struct Build {
    /// With clothes and skis, kg.
    pub mass: f32,
    /// Share of 1.75 m.
    pub size: f32,
    /// How well they ski, 0 to 1: how far they look ahead and how much their legs swallow.
    pub skill: f32,
}

impl Default for Build {
    fn default() -> Self {
        Self {
            mass: 86.0,
            size: 1.0,
            skill: 0.9,
        }
    }
}

/// What they want.
#[derive(Clone, Copy, Debug, Default)]
pub struct Wish {
    /// To the left, -1 to 1. Up to 2 they lie right down over their skis, on snow that holds it.
    pub turn: f32,
    pub brake: f32,
    /// How far across their way the skis are to stand, to the left above 0, radians. Without it they go with
    /// the turn, and across the hill to brake.
    pub skid: Option<f32>,
    /// Folded small against the wind, 0 to 1; up to 2 they go down as far as legs do, under something that hangs low.
    pub tuck: f32,
    /// Push off the ground. Up to a third they stand against a jump instead of swallowing it, above that
    /// they spring.
    pub pop: f32,
    /// Push along with both poles, 0 to 1, when there is no speed to ski with.
    pub shove: f32,
    /// What to do in the air, and whether the other way round.
    pub trick: Option<(&'static foreplay_motion::trick::Trick, bool)>,
    /// Whom they stand about with, once they have stopped.
    pub waits: Option<foreplay_motion::lounge::Waits>,
}

impl Wish {
    /// How much of a stop they want, with all they have.
    #[must_use]
    pub fn hard(&self) -> f32 {
        if self.skid.is_some() { 0.0 } else { ((self.brake - 0.6) / 0.4).clamp(0.0, 1.0) }
    }
}

/// A push with both poles, and from one to the next, seconds.
const SHOVE: [f32; 2] = [0.5, 1.1];

/// Everything about them at one moment, for a picture, a sound or a pose.
#[derive(Clone, Copy, Debug)]
pub struct Skier {
    pub build: Build,
    pub skis: Skis,
    /// The middle of their weight, at the hips.
    pub at: Vec3,
    pub velocity: Vec3,
    /// The way the skis point.
    pub yaw: f32,
    /// How far the skis are tilted to the left.
    pub edge: f32,
    /// From the skis up through the hips.
    pub up: Vec3,
    /// From the soles to the hips.
    pub legs: f32,
    /// What the snow pushes back with, as a share of their weight.
    pub load: f32,
    /// How deep the skis ride under the snow around them.
    pub sunk: f32,
    /// The slope under the skis.
    pub ground: Vec3,
    /// How fast the skis scrape sideways, m/s.
    pub skid: f32,
    /// Snow thrown up in the last step, kg, and the way it goes.
    pub spray: (f32, Vec3),
    /// Snow that bursts out all round where they come down into it, kg, and how fast, m/s.
    pub burst: (f32, f32),
    /// How dense the snow is that they go through, kg/m3: it decides what pieces it breaks into.
    pub snow: f32,
    /// How deep the hips are under the snow around them; above 0 they are in it.
    pub buried: f32,
    /// Seconds since the skis last carried anything.
    pub air: f32,
    /// Seconds until they are back on the snow, while they are off it; and until the snow under them falls
    /// away, 9 if it does not soon.
    pub lands: f32,
    /// How much of a landing is still in their legs, 1 to 0.
    pub landing: f32,
    /// How long they stay on a flight that comes now: 1 off a shelf with little speed, 0 at speed, where they fold.
    pub tall: f32,
    pub leaves: f32,
    /// How far the skis are turned round from `yaw`, the way they go: half a turn when they ski backwards.
    pub turned: f32,
    /// Seconds they have skied backwards on the snow.
    backs: f32,
    /// How fast the legs swing the skis round, rad/s, and how fast they get longer, m/s.
    swings: f32,
    folds: f32,
    /// The hardest push of the last landing, as a share of their weight.
    pub blow: f32,
    /// How much they are at linked turns, 0 to 1.
    works: f32,
    /// How much they stand against a jump, 0 to 1.
    braced: f32,
    /// How low they have gone to spring.
    crouch: f32,
    /// How much further than usual they look for bumps, in metres.
    far: f32,
    /// How much what they stand on is a wall that bends, 0 to 1.
    walls: f32,
    /// Seconds into a push with both poles, 0 when there is none.
    pub shoves: f32,
    /// How far they have come up to stand about, 0 to 1.
    pub eased: f32,
}

/// How long they ski backwards after such a landing, and how long they take to swing round, seconds. On film the first
/// is two seconds and more on an empty run-out; the second is off a skier who swings sideways to stop.
const BACKWARDS: f32 = 1.3;
const SWINGS: f32 = 0.7;

fn wrap(a: f32) -> f32 {
    let t = std::f32::consts::TAU;
    (a + t / 2.0).rem_euclid(t) - t / 2.0
}

/// The most an edge pair holds sideways (N) on snow of a density, tilted by `edge` and loaded with `n`.
fn holds(rho: f32, edge: f32, n: f32, length: f32) -> f32 {
    let r = rho / 500.0;
    // N/m3 of snow pushed away, and Pa at which it shears.
    let (hard, shear) = (2.0e8 * r.powi(6), 1.1e5 * r.powi(5));
    let cut = (n * edge.abs().tan().min(6.0) / (hard * length))
        .sqrt()
        .min(0.05);
    2.0 * shear * cut * length
}

impl Skier {
    /// Standing on the snow at a place, facing `yaw`.
    pub fn new(land: &impl Land, cover: &Cover, x: f32, z: f32, yaw: f32) -> Self {
        let build = Build::default();
        let top = cover.top(land, x, z);
        let legs = 0.94 * build.size;
        Self {
            build,
            skis: Skis::POWDER,
            at: Vec3::new(x, top + legs, z),
            velocity: Vec3::ZERO,
            yaw,
            edge: 0.0,
            up: Vec3::Y,
            legs,
            load: 1.0,
            sunk: 0.0,
            ground: Vec3::Y,
            skid: 0.0,
            spray: (0.0, Vec3::ZERO),
            burst: (0.0, 0.0),
            snow: 100.0,
            buried: -legs,
            air: 0.0,
            lands: 0.0,
            landing: 0.0,
            leaves: 9.0,
            turned: 0.0,
            backs: 0.0,
            swings: 0.0,
            folds: 0.0,
            tall: 0.0,
            blow: 0.0,
            works: 0.0,
            braced: 0.0,
            crouch: 0.0,
            far: 0.0,
            walls: 0.0,
            shoves: 0.0,
            eased: 0.0,
        }
    }
    #[must_use]
    pub fn with(mut self, build: Build, skis: Skis) -> Self {
        (self.build, self.skis) = (build, skis);
        self
    }

    /// Shortest and longest the legs get, soles to hips.
    #[must_use]
    pub fn reach(&self) -> (f32, f32) {
        (0.50 * self.build.size, 1.01 * self.build.size)
    }
    /// How far the knees are bent, radians.
    #[must_use]
    pub fn knees(&self) -> f32 {
        // Ankle to hip over a thigh and a shin of the same length; the hips fold with them.
        let part = 0.43 * self.build.size;
        let far = (self.legs - 0.17 * self.build.size).clamp(0.1, 2.0 * part);
        std::f32::consts::PI - 2.0 * (far / (2.0 * part)).asin()
    }
    /// The middle between the boots.
    #[must_use]
    pub fn feet(&self) -> Vec3 {
        self.at - self.up * self.legs
    }
    #[must_use]
    pub fn speed(&self) -> f32 {
        self.velocity.length()
    }
    /// Along the skis and to their left, on the slope.
    #[must_use]
    pub fn axes(&self) -> (Vec3, Vec3) {
        let ahead = Quat::from_rotation_y(self.yaw) * Vec3::Z;
        let left = self.ground.cross(ahead).normalize_or(Vec3::X);
        (left.cross(self.ground), left)
    }

    /// Stands at rest on `feet` facing `yaw` after a fall: clears all carried-over rates, flags, and snow state.
    pub(crate) fn stand(&mut self, feet: Vec3, legs: f32, yaw: f32, ground: Vec3) {
        *self = Self {
            build: self.build,
            skis: self.skis,
            at: feet + Vec3::Y * legs,
            velocity: Vec3::ZERO,
            yaw,
            edge: 0.0,
            up: Vec3::Y,
            legs,
            load: 1.0,
            sunk: 0.0,
            ground,
            skid: 0.0,
            spray: (0.0, Vec3::ZERO),
            burst: (0.0, 0.0),
            snow: self.snow,
            buried: 0.0,
            air: 0.0,
            lands: 0.0,
            landing: 0.0,
            tall: 0.0,
            leaves: 9.0,
            turned: 0.0,
            backs: 0.0,
            swings: 0.0,
            folds: 0.0,
            blow: 0.0,
            works: 0.0,
            braced: 0.0,
            crouch: 0.0,
            far: 0.0,
            walls: 0.0,
            shoves: 0.0,
            eased: 0.0,
        };
    }

    #[cfg(test)]
    pub(crate) fn rates(&self) -> (f32, f32) {
        (self.swings, self.folds)
    }

    #[cfg(test)]
    pub(crate) fn works(&self) -> f32 {
        self.works
    }

    pub fn step(&mut self, dt: f32, wish: &Wish, land: &impl Land, cover: &mut Cover) {
        let n = (dt / STEP).ceil().max(1.0);
        let (mut kg, mut way) = (0.0, Vec3::ZERO);
        let mut burst = (0.0, 0.0f32);
        self.blow = 0.0;
        // They see an edge coming: they crouch before it and spring up at it.
        self.leaves = if self.air > 0.0 { 9.0 } else { self.edge_ahead(land) };
        let springs = ((0.24 - self.leaves) / 0.06).clamp(0.0, 1.0);
        self.braced = (3.0 * wish.pop).min(1.0);
        // Backwards they go straight until they have swung round.
        let turn = wish.turn * (1.0 - self.turned.abs() / PI);
        let wish = &Wish { pop: wish.pop.max(springs), turn, ..*wish };
        for _ in 0..n as usize {
            self.tick(dt / n, wish, land, cover);
            kg += self.spray.0;
            way += self.spray.1 * self.spray.0;
            burst = (burst.0 + self.burst.0, burst.1.max(self.burst.1));
        }
        self.burst = burst;
        self.spray = (kg, way / kg.max(1e-6));
    }

    /// Seconds until the ground falls away under them by more than legs can follow, up to one.
    fn edge_ahead(&self, land: &impl Land) -> f32 {
        let flat = self.velocity.with_y(0.0);
        if flat.length() < 2.5 {
            return 9.0;
        }
        let top = |t: f32| land.column(self.at.x + flat.x * t, self.at.z + flat.z * t).top();
        let falls = (top(0.0) - top(-0.12)) / 0.12;
        (1..=40)
            .map(|i| 0.025 * i as f32)
            // Where they would be if they went on as they do, and the snow a moment later.
            .find(|t| {
                let far = t + 0.30;
                top(*t) + falls.min(-0.2 * flat.length()) * 0.30 - 0.5 * GRAVITY * 0.09 - top(far) > 1.0 * self.build.size
            })
            .unwrap_or(9.0)
    }

    /// Tails that still touch the edge they left push them off it, however far the heels are up: how hard, m/s2.
    fn scrapes(&self, land: &impl Land) -> f32 {
        let feet = self.feet();
        let (sin, cos) = self.yaw.sin_cos();
        let ahead = Vec3::new(sin, 0.0, cos);
        let falls = (ahead.dot(self.ground) / self.ground.y.max(0.2)).atan();
        // As steep as the skis can stand behind them.
        let dip = (falls + 0.80).min(1.35);
        let deep = [0.25, 0.50].iter().map(|s| {
            let p = feet + (Vec3::Y * dip.sin() - ahead * dip.cos()) * (*s * self.skis.length);
            land.column(p.x, p.z).top() + 0.05 - p.y
        }).fold(0.0, f32::max);
        // A leg pushes with no more than their weight here.
        (40.0 * deep).min(GRAVITY)
    }

    fn tick(&mut self, dt: f32, wish: &Wish, land: &impl Land, cover: &mut Cover) {
        let (mass, size) = (self.build.mass, self.build.size);
        let weight = mass * GRAVITY;
        // What carries them: a track and the fresh snow beside it are level there, however deep the track.
        let firm = weight / self.skis.area() * 1e-3;
        let top = |x: f32, z: f32| cover.column(land, x, z).under(firm);
        // The slope they feel, over the length of the skis.
        let (x, z) = (self.feet().x, self.feet().z);
        let (sin, cos) = self.yaw.sin_cos();
        // 0 in fresh snow, 1 on what a machine has packed.
        let stiff = ((cover.column(land, x + 0.7 * self.skis.length * sin, z + 0.7 * self.skis.length * cos).rho - 150.0) / 250.0).clamp(0.0, 1.0);
        let (a, b) = (0.42 * self.skis.length, 0.65 - 0.35 * stiff);
        let rise = (top(x + a * sin, z + a * cos) - top(x - a * sin, z - a * cos)) / (2.0 * a);
        let over = (top(x + b * cos, z - b * sin) - top(x - b * cos, z + b * sin)) / (2.0 * b);
        let ahead = Vec3::new(sin, rise, cos);
        let normal = ahead
            .cross(Vec3::new(cos, over, -sin))
            .normalize_or(Vec3::Y);
        // Down in a hole of their own, the slope is the one the snow had before.
        let hole = land.column(x, z).top() - self.feet().y;
        let normal = if hole > 0.8 && self.shoves == 0.0 {
            self.ground.lerp(Vec3::Y, 0.02)
        } else {
            normal
        };
        let quick = 1.0 - (-(8.0 + 22.0 * stiff) * dt).exp();
        // Off the snow they turn the skis to the slope they will land on, not to the wall they fly past.
        // At the very edge, with the tips already over it, they stay as they stand.
        let (normal, quick) = if self.leaves < 0.15 && self.air < 0.1 && self.braced == 0.0 {
            (self.ground, 0.0)
        } else if self.air > 0.0 && self.lands > 0.0 {
            let t = self.lands;
            let (x, z) = (x + self.velocity.x * t, z + self.velocity.z * t);
            let top = |dx: f32, dz: f32| land.column(x + dx, z + dz).top();
            let there = Vec3::new(top(-0.8, 0.0) - top(0.8, 0.0), 1.6, top(0.0, -0.8) - top(0.0, 0.8)).normalize();
            (there, 1.0 - (-2.5 * dt / t.max(0.12)).exp())
        } else {
            (normal, quick)
        };
        self.ground = self.ground.lerp(normal, quick).normalize_or(Vec3::Y);
        let n = self.ground;
        let (_, left) = self.axes();

        let speed = self.speed();
        let flat = (self.velocity - n * self.velocity.dot(n)).length();
        let heading = if flat > 0.4 {
            self.velocity.x.atan2(self.velocity.z)
        } else {
            self.yaw
        };

        // The way the hips are to go: over the bumps, not up and down each of them.
        let way = if flat > 0.4 {
            self.velocity.with_y(0.0).normalize_or(ahead.with_y(0.0))
        } else {
            ahead.with_y(0.0)
        };
        // Whoever wants to fly does not swallow the jump: they stand against it.
        let braced = self.braced;
        // The faster, the further: rollers taken at 15 m/s are nine metres long. An edge is no roller: what lies
        // below it does not pull them down.
        let far = if self.leaves < 1.0 || self.air > 0.0 { 0.0 } else { 0.24 * (flat - 5.0).clamp(0.0, 10.0) };
        self.far += (far - self.far) * (1.0 - (-6.0 * dt).exp());
        let look = 0.35 + self.build.skill * (1.75 * (flat / 5.0).min(1.0) + self.far);
        let look = look + (0.25 - look) * braced;
        // On the wall of a halfpipe they stand out from it, and look no further than it bends. A bump is no wall.
        let beside = |d: Vec3| (land.column(x + d.x * 1.2, z + d.z * 1.2).top() - land.column(x - d.x * 1.2, z - d.z * 1.2).top()) / 2.4;
        let (banks, climbs) = (beside(Vec3::Y.cross(way)), beside(way));
        let steep = banks.hypot(climbs);
        // Where the ground bends up all along the next metres it is one sooner.
        let bends = if steep > 0.4 {
            let y = [-3.0, -1.8, -0.6, 0.6, 1.8, 3.0].map(|s| land.column(x + way.x * s, z + way.z * s).top());
            (1..5).map(|i| (y[i - 1] - 2.0 * y[i] + y[i + 1]) / 1.44).fold(f32::MAX, f32::min)
        } else {
            0.0
        };
        let soon = ((steep - 0.4) / 0.3).clamp(0.0, 1.0) * ((bends - 0.03) / 0.04).clamp(0.0, 1.0);
        let walls = ((steep - 0.75) / 0.5).clamp(0.0, 1.0).max(soon) * f32::from(u8::from(self.sunk < 0.3)) * (1.0 - braced);
        self.walls += (walls - self.walls) * (1.0 - (-6.0 * dt).exp());
        let walls = self.walls;
        let look = look + (0.3 - look) * walls;
        let smooth = |s: f32| -> f32 {
            const W: [f32; 7] = [0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5];
            let mean: f32 = W
                .iter()
                .enumerate()
                .map(|(i, w)| {
                    w * land
                        .column(
                            x + way.x * (s + look * (i as f32 / 3.0 - 1.0)),
                            z + way.z * (s + look * (i as f32 / 3.0 - 1.0)),
                        )
                        .top()
                })
                .sum();
            mean / 6.0
        };
        let d = 0.9 - 0.6 * braced.max(walls);
        // On a jump they go by the snow they have come over, up to its very lip.
        let late = 0.55 * braced;
        let (h0, h1, h2) = (smooth(-late - d), smooth(-late), smooth(-late + d));
        let (slant, curls) = ((h2 - h0) / (2.0 * d), (h2 - 2.0 * h1 + h0) / (d * d));
        let on = |s: f32| h1 + slant * s + 0.5 * curls * s * s;
        let (h0, h1, h2) = (on(late - d), on(late), on(late + d));
        let run = Vec3::new(way.x, (h2 - h0) / (2.0 * d), way.z).normalize_or(Vec3::Z);
        let across = Vec3::Y.cross(way);
        let across = (across + Vec3::Y * (banks * walls)).normalize_or(across);
        let calm = run.cross(across).normalize_or(Vec3::Y);
        let calm = if calm.y < 0.0 { -calm } else { calm };
        // What stands out of that way and what falls away under it, over the same stretch.
        let climb = (h2 - h0) / (2.0 * d);
        let (dip, bump) = (0..9).fold((0.0f32, 0.0f32), |(dip, bump), i| {
            let s = look * (i as f32 / 4.0 - 1.0);
            let off = (land.column(x + way.x * s, z + way.z * s).top() - h1 - climb * s) * calm.y;
            (dip.max(-off), bump.max(off))
        });
        let bends = ((h2 - 2.0 * h1 + h0) / (d * d)).clamp(-0.5, 0.5 + 3.0 * walls) * calm.y * (flat * flat + (self.velocity.with_y(0.0).length_squared() - flat * flat) * walls);

        // Braking a little they only scrape; asked for all of it they lie back against it and stop.
        let halts = wish.hard();
        // Up to a third they only stand against the jump, above it they spring.
        let springs = if braced > 0.0 { ((wish.pop - 0.33) / 0.67).clamp(0.0, 1.0) } else { wish.pop };
        // Legs: rest longer or shorter, swallow what comes, and push only as hard as legs can.
        // In a tuck the knees are bent by 100 degrees, as on film.
        let (tuck, duck) = (wish.tuck.min(1.0), (wish.tuck - 1.0).clamp(0.0, 1.0));
        let rest = (0.88 - 0.21 * tuck - 0.17 * duck - 0.06 * wish.brake * (1.0 - 1.6 * halts * self.edge.abs()).max(-0.6) + 0.13 * springs) * size;
        let crouch = f32::from(u8::from(self.leaves < 0.8)) * (1.0 - wish.pop.max(braced));
        self.crouch += (crouch - self.crouch) * (1.0 - (-(if crouch > self.crouch { 5.0 } else { 12.0 }) * dt).exp());
        let rest = rest - 0.17 * self.crouch * size;
        // Bumps ahead: they stand low enough to follow the hollows and high enough to swallow the tops.
        let rest = rest
            .min(0.98 * size - dip)
            .max((0.53 * size + bump * (1.0 - duck)).min(0.88 * size));
        let up = self.up;
        let lean = up.dot(n).max(0.35);
        // In linked turns they are low between two turns and long in the middle of one, so the hips go
        // level while the skis swing out to the sides.
        self.works += (wish.turn.abs().min(1.0) - self.works) * (1.0 - (-1.8 * dt).exp());
        let level = (0.76 * size / lean).min(0.98 * size);
        let rest = rest + (level.min(rest.max(level * (1.0 - tuck))) - rest) * self.works;
        // Laid right down over their skis the legs are half bent, or the hips would have no room to swing over.
        let laid = (wish.turn.abs() - 1.0).clamp(0.0, 1.0) * (1.0 - wish.brake) * ((0.80 - lean) / 0.2).clamp(0.0, 1.0);
        let rest = rest + (0.76 * size - rest) * laid;
        // Who has stopped and waits stands on nearly straight legs, as on film.
        let eased = f32::from(u8::from(wish.waits.is_some() && self.speed() < 0.4));
        self.eased += (eased - self.eased) * (1.0 - (-2.0 * dt).exp());
        let rest = rest + (1.03 * size - rest) * self.eased;
        // After a real flight they go down all the way, evenly, and only then come up again.
        let rest = rest + (0.56 * size - rest) * self.landing * (1.0 - braced);
        // In deep snow they stand on what they have packed.
        let lies = cover.column(land, x, z);
        let below = land.column(x, z).top() - lies.under(firm);
        let stands = (self.at - Vec3::new(self.at.x, h1 - below, self.at.z).lerp(Vec3::new(x, h1 - below, z), walls)).dot(calm);
        let climbs = self.velocity.dot(calm);
        let want = calm.y * GRAVITY + bends + 60.0 * (rest * lean - stands) - 13.0 * climbs
            + 14.0 * springs;
        let want = if self.landing > 0.5 && climbs < 0.0 {
            let left = (stands / lean - 0.54 * size).max(0.04);
            calm.y * GRAVITY + bends + climbs * climbs / (2.0 * left)
        } else {
            want
        };
        // Trained legs hold more for the moment of a landing.
        let most = 3.4 + 1.4 * self.landing;
        let want = (mass * want).clamp(0.0, most * weight);

        // The snow: five places along the skis.
        let area = self.skis.area();
        let spots: [Column; 5] = std::array::from_fn(|i| {
            let s = (i as f32 / 2.0 - 1.0) * 0.44 * self.skis.length;
            cover.column(land, x + sin * s, z + cos * s)
        });
        let fresh = cover.column(
            land,
            x + sin * 0.62 * self.skis.length,
            z + cos * 0.62 * self.skis.length,
        );
        let hard = ((fresh.rho - 150.0) / 250.0).clamp(0.0, 1.0);
        // Speed carries: air caught in the snow, and the snow in the way that has to be thrown down.
        let caught = 0.4 * (speed / 20.0).min(1.3).powi(2) * (0.25 + 0.75 * hard);
        let planes = 2.2 * fresh.rho * (self.sunk * flat / self.skis.length).powi(2) * 1e-3;
        let bears = |kpa: f32| (kpa * (1.0 - caught.min(0.5)) - planes).max(0.25 * kpa);
        let under = |kpa: f32| spots.iter().map(|c| c.under(bears(kpa))).sum::<f32>() / 5.0;
        let (hips, stand) = (self.at, self.feet());
        let height = |y: f32| (hips - Vec3::new(stand.x, y, stand.z)).dot(n) / lean;

        let (short, long) = self.reach();
        let mut push = want;
        let mut legs = height(under(want / area * 1e-3));
        // Off the snow only what their feet can reach carries them, not the face of a rock behind them nor the
        // lip that the tails still lie on.
        let foot = self.at - up * self.legs;
        let clear = foot.y - cover.column(land, foot.x, foot.z).top();
        // Where the snow under the hips has fallen away they are over the edge, though the feet are not yet.
        let over = self.at.y - cover.column(land, self.at.x, self.at.z).top() > long * (1.0 / n.y.max(0.5 - 0.35 * walls) + 0.12);
        if over && braced == 0.0 || clear > if self.air > 0.0 { 0.09 } else { 0.25 } {
            push = 0.0;
        } else if legs > long || legs < short || want <= 0.0 {
            // At the end of their reach it is the snow that says how hard it pushes.
            legs = legs.clamp(short, long);
            let y = (self.at - up * legs).y;
            // The skis lie along the slope, so each piece of them is as high as the slope is there.
            let falls = -(n.x * sin + n.z * cos) / n.y.max(0.2);
            let kpa = spots.iter().zip(-2i8..).map(|(c, i)| c.push(y + falls * f32::from(i) * 0.22 * self.skis.length)).sum::<f32>() / 5.0;
            let stops = mass * ((-self.velocity.dot(n)).max(0.0) / (2.0 * dt) + GRAVITY);
            push = (kpa * 1e3 * area).min(stops.max(want));
            if legs >= long {
                // Straight legs that touch down give way as far as muscle lets them.
                push = push.min(most * weight);
            }
            if want <= 0.0 && legs > short {
                push = 0.0;
            }
        }
        // Skis hang on straight legs in the air, drawn up a little.
        let floats = push < 1.0;
        if !floats && self.air > 0.45 {
            self.landing = (-self.velocity.dot(n) / 2.5).clamp(0.0, 1.0);
        }
        self.landing *= (-dt / 0.55).exp();
        if !floats {
            self.tall = if wish.trick.is_some() { 0.0 } else { ((6.5 - self.velocity.with_y(0.0).length()) / 1.5).clamp(0.0, 1.0) };
        }
        self.air = if floats { self.air + dt } else { 0.0 };
        self.lands = 0.0;
        if floats {
            // On a long flight they draw the knees up, and reach for the snow just before it comes.
            let clear = |t: f32| {
                let q = hips + self.velocity * t;
                q.y - 0.5 * GRAVITY * t * t - 0.9 * size - land.column(q.x, q.z).top()
            };
            // The edge they have just left is no landing.
            let steps = 60;
            let first = (1..=steps).map(|i| 0.05 * i as f32).find(|t| clear(*t) < 0.0 && (self.air + t > 0.2 || *t > 0.15));
            let lands = first.map_or(3.0, |t| {
                let (a, b) = (clear(t - 0.05).max(0.0), -clear(t));
                t - 0.05 * b / (a + b).max(1e-4)
            });
            self.lands = lands;
            // In a trick the legs do what they did on film, and leave the lip nearly straight.
            let far = if wish.trick.is_some() && lands > 0.4 { 0.0 } else { ((self.air + lands - 0.45) / 0.35).clamp(0.0, 1.0) };
            let ready = 1.0 - ((lands - 0.10) / 0.30).clamp(0.0, 1.0);
            let hangs = 0.80 + far * (0.60 + 0.34 * ready - 0.80);
            let hangs = hangs + (0.90 - hangs) * self.tall;
            // Over a short hop the legs reach down for the snow all the time, or they would snap straight at it.
            let hop = if wish.trick.is_some() { 0.0 } else { (1.0 - far) * (1.0 - self.tall) * (1.0 - ((lands - 0.20) / 0.25).clamp(0.0, 1.0)) };
            let hangs = hangs + (REACHES - hangs) * hop;
            legs = self.legs + (hangs * size - self.legs) * (1.0 - (-(4.0 + 5.0 * far.max(hop)) * dt).exp());
            legs = legs.min(height(under(0.0))).clamp(short, long);
        }
        // Legs fold fast under a blow and slower when nothing presses.
        let blow = if legs < self.legs { 3.0 * (push / weight - 1.0).clamp(0.0, 1.5) } else { 0.0 };
        let most = (4.5 + blow) * dt;
        // Skis in deep snow come up no faster than their tips climb out of it.
        let slow = (0.5 + 0.22 * flat + 3.0 * (push / weight - 1.4).max(0.0)) * dt;
        let most = if floats || self.sunk < 0.08 { most } else { most.min(slow) };
        // Legs have to get going and to slow down again before they are where they should be. A blow folds them quicker.
        let off = legs - self.legs;
        // On the wall of a halfpipe they are pressed on harder still.
        let quick = STRIDES * if floats { 9.0 } else if off < 0.0 { 1.0 + 2.0 * blow + (push / weight).min(3.0) } else { 1.0 } * (1.0 + 4.0 * walls);
        let to = off.signum() * (2.0 * quick * off.abs()).sqrt().min(off.abs() / dt).min(most / dt);
        self.folds += (to - self.folds).clamp(-quick * dt, quick * dt);
        let is = self.legs;
        self.legs = (self.legs + self.folds * dt).clamp(short, long);
        self.folds = (self.legs - is) / dt;
        self.load += (push / weight - self.load) * (1.0 - (-60.0 * dt).exp());
        self.blow = self.blow.max(push / weight);
        let kpa = bears(push / area * 1e-3);
        let deep = (fresh.top() - fresh.under(kpa)).max(0.0);
        self.sunk += ((if floats { 0.0 } else { deep }) - self.sunk) * (1.0 - (-14.0 * dt).exp());

        // Turning. They ask for a curve; the edge gives what the snow can hold.
        let tight = ((9.0 + 4.0 * stiff) / (flat * flat).max(9.0)).min(0.14 + 0.16 * stiff);
        let curve = wish.turn.clamp(-2.0, 2.0) * tight * (1.0 - 0.6 * wish.tuck.min(1.0));
        let aside = GRAVITY * (Vec3::NEG_Y - n * Vec3::NEG_Y.dot(n)).dot(left);
        let slides = self.velocity.dot(left);
        let force = if floats {
            0.0
        } else {
            mass * (flat * flat * curve - aside * (1.0 - 0.7 * walls)) - mass * slides * 5.0 * (1.0 - wish.brake)
        };
        let carves = if curve.abs() * self.skis.sidecut > 1.0 {
            (1.0 / (curve.abs() * self.skis.sidecut)).acos() * curve.signum()
        } else {
            0.0
        };
        // On a wall the skis pivot more than they carve, and lie flatter to it.
        let upright = ((0.75 - n.y) / 0.25).clamp(0.0, 1.0);
        let carves = carves * (1.0 - 0.75 * if floats { upright } else { walls });
        let leans = up.dot(left).atan2(up.dot(n));
        let set = leans + 0.10 * (wish.turn * 3.0).clamp(-1.0, 1.0);
        let set = if carves.abs() > set.abs() {
            carves
        } else {
            set
        };
        let across = wrap(self.yaw - heading);
        // Braking, the skis stand across the way and tilt up the hill.
        let stop = across.signum() * (0.55 + halts * (0.25 - leans.abs())).max(0.0) * wish.brake * (across.abs() / 0.6).min(1.0);
        let set = (set + stop).clamp(-1.24, 1.24);
        self.edge += (set - self.edge) * (1.0 - (-11.0 * dt).exp());
        let packed = spots[2].rho.max(fresh.rho);
        self.snow = fresh.rho;
        // Soft snow gives way under a tilted ski until the whole base lies on a bank it has pressed itself, and
        // then pushes back square to the base. Hard snow lets in no more than the edge.
        let gives = (1.0 - (packed - 200.0) / 200.0).clamp(0.0, 1.0);
        let banks = push * self.edge.abs().tan().min(0.85) * (self.sunk / 0.08).min(1.0).max(gives);
        let grip = holds(packed, self.edge, push, self.skis.length).max(banks) + 0.10 * push;
        // What scrapes already slows them, and cannot hold them as well.
        let holding =
            force.clamp(-grip, grip) * (1.0 - wish.brake * wrap(self.yaw - heading).sin().abs());

        // The skis turn with the curve they ask for, and swing back in line with the way they go.
        let side = if wish.turn.abs() > 0.3 {
            wish.turn.signum()
        } else if across.abs() > 0.05 {
            across.signum()
        } else if wish.turn < 0.0 {
            -1.0
        } else {
            1.0
        };
        let off = 1.35 * wish.brake * side * (flat / 2.0).min(1.0)
            + 0.10 * wish.turn * (1.0 - wish.brake);
        let swing = if floats {
            0.0
        } else if halts > 0.5 && flat < 1.5 {
            // Nearly standing they keep the skis across the hill, or they would run off again.
            let down = n.with_y(0.0);
            if down.length() > 0.03 {
                let falls = down.x.atan2(down.z);
                let over = wrap(self.yaw - falls);
                (5.0 * wrap(falls + PI * 0.5 * if over < 0.0 { -1.0 } else { 1.0 } - self.yaw)).clamp(-2.0, 2.0)
            } else {
                0.0
            }
        } else if let Some(skid) = wish.skid {
            (12.0 * wrap(skid - across)).clamp(-7.0, 7.0)
        } else {
            // On edge the ski itself turns, and the legs swing it round only for the rest.
            let to = (6.0 * wrap(off - across)).clamp(-5.0, 5.0);
            self.swings += (to - self.swings).clamp(-PIVOTS * dt, PIVOTS * dt);
            flat * curve + self.swings
        };
        self.yaw = wrap(self.yaw + swing * dt);

        // A trick may bring them down backwards. They ride that out, and then swing round on flat skis.
        if let (true, Some((trick, mirrored))) = (floats && self.air > 0.4 && self.lands < 1.0, wish.trick) {
            self.turned = if !trick.back { 0.0 } else if mirrored { -PI } else { PI };
            self.backs = 0.0;
        } else if self.turned != 0.0 && !floats {
            self.backs += dt;
            let round = ((self.backs - BACKWARDS) / SWINGS).clamp(0.0, 1.0);
            self.turned = self.turned.signum() * PI * (1.0 - round * round * (3.0 - 2.0 * round));
            if round >= 1.0 {
                self.turned = 0.0;
            }
        }

        // What slows them.
        let slips = (across + self.turned).sin().abs();
        let rubs = push
            * (GLIDES * (1.0 - slips)
                + SCRAPES * slips * (0.3 + 0.7 * (self.edge.abs() / 0.4).min(1.0))
                + (STOPS - SCRAPES) * halts * slips * ((self.edge.abs() - 0.4) / 0.4).clamp(0.0, 1.0));
        // Packing a trench as wide as the skis takes work, and so does pushing the snow aside.
        let works = 2.0
            * self.skis.waist
            * self.sunk
            * 0.45
            * strength(fresh.rho * fresh.depth / (fresh.depth - self.sunk).max(0.05))
            * 1e3;
        let ploughs = 0.5
            * fresh.rho
            * flat
            * flat
            * self.sunk.min(0.6)
            * (2.0 * self.skis.waist * 0.25 + 0.9 * self.skis.length * slips);
        let wind = 0.5 * AIR * speed * speed * (0.52 - 0.33 * wish.tuck.min(1.0)) * size * size;
        // Whoever is in it to the hips wades: 0.7 m2 of body with the drag of a plate, in snow as heavy as it is.
        let body = cover.column(land, self.at.x, self.at.z);
        // Beside them, for right under them is the hole they made.
        let beside = [1.0, -1.0].map(|k| cover.column(land, self.at.x + cos * 0.45 * k, self.at.z - sin * 0.45 * k).top());
        self.buried = beside[0].min(beside[1]).max(body.top()) - self.at.y;
        let inside = if self.sunk + self.buried > 0.0 || body.rho < 200.0 {
            ((self.buried + 0.45 * size) / (1.1 * size)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let wades = inside
            * (0.55 * size * size)
            * (0.24 * body.rho * speed * speed + 500.0 * strength(body.rho.min(150.0)));
        // Legs that stand deep push against a wall of snow, as high as it still is before them.
        let before = cover.column(land, x + 0.6 * size * sin, z + 0.6 * size * cos).top() - self.feet().y;
        let wall = 0.35
            * size
            * (hole.min(before) - 0.8).clamp(0.0, 1.2)
            * 500.0
            * strength((body.rho * 2.0).min(200.0));
        let wades = wades + wall;
        // Pushing off with both poles: a push of half a second every 1.1 s, as measured at 2.5 m/s up 4.5
        // degrees (PMC5767204); that speed up that hill takes a tenth of their weight on the mean.
        // They shuffle meanwhile and step up out of the hole, so the snow holds them less: how much is a guess.
        // The snow round their hips may hold them up with nothing under the skis: they work themselves free too.
        let hangs = floats && !(speed < 0.8 && self.buried > 0.0);
        if self.shoves > 0.0 || wish.shove > 0.5 && !hangs {
            self.shoves += dt;
            if self.shoves >= SHOVE[1] || hangs {
                self.shoves = 0.0;
            }
        }
        let strives = if self.shoves > 0.0 { 1.0 - (speed / 3.0).min(1.0) } else { 0.0 };
        let shove = if self.shoves > 0.0 && self.shoves < SHOVE[0] {
            0.10 * SHOVE[1] / SHOVE[0] * FRAC_PI_2 * (PI * self.shoves / SHOVE[0]).sin() * weight
        } else {
            0.0
        };
        let wades = wades * (1.0 - 0.96 * strives);
        let works = works * (1.0 - 0.96 * strives);
        // Snow holds what goes through it, not legs that straighten, unless it is over the hips.
        let free = (1.0 - self.buried / (0.3 * size)).clamp(0.0, 1.0);
        let goes = self.velocity - n * (self.velocity.dot(n).max(0.0) * free);
        let slow = |goes: Vec3, f: f32| goes.normalize_or(Vec3::ZERO) * f.min(mass * goes.length() / dt);
        let drag = slow(self.velocity, wind) + slow(
            goes,
            rubs + works * f32::from(u8::from(!floats))
                + if floats { 0.0 } else { ploughs }
                + wades,
        );

        let total = n * push + left * holding + left.cross(n) * shove - drag + Vec3::NEG_Y * weight;
        self.velocity += total / mass * dt;
        if floats && self.air < 1.0 {
            self.velocity += Vec3::new(sin, 0.0, cos) * (self.scrapes(land) * dt);
        }
        self.at += self.velocity * dt;

        // The rim of a hole they stand in they tread down before them, half a metre a second (a guess).
        if strives > 0.7 {
            let feet = self.feet();
            for far in [0.0, 0.4, 0.8, 1.2, 1.6, 2.0] {
                let (x, z) = (feet.x + sin * far * size, feet.z + cos * far * size);
                let rim = cover.column(land, x, z).top() - feet.y - (0.10 - 0.12 * far) * size;
                if rim > 0.0 {
                    let p = Plank { x, z, along: (sin, cos), half: 0.24 * size, wide: 0.5 };
                    cover.scrape(land, &p, (0.5 * dt).min(rim), side, 0.0);
                }
            }
        }

        // They lean until what the skis push goes through the hips.
        let to = if floats {
            // Over a wall they turn the soles to it.
            self.up.lerp(Vec3::Y, 0.3).lerp(n, 0.8 * upright)
        } else {
            // Sliding to a stop they sit back against what scrapes, or it would throw them over their skis.
            let scrapes = goes.normalize_or_zero() * (rubs * slips * halts * (flat / 1.5).min(1.0));
            n * push.max((0.35 + 0.65 * walls) * weight) + left * holding - scrapes
        };
        let to = to.normalize_or(Vec3::Y);
        // With a hand on the snow, which bears some of them, they lie lower than the skis alone would hold them.
        let side = left * wish.turn.signum();
        let leans = to.dot(side).atan2(to.dot(n));
        let more = (0.30 * laid * (1.0 - self.walls)).min((1.20 - leans).max(0.0));
        let to = if floats || leans < 0.3 { to } else { Quat::from_axis_angle(side.cross(n).normalize_or(Vec3::Z), -more) * to };
        self.up = self
            .up
            .lerp(to, 1.0 - (-(if floats { 1.5 + 5.0 * upright } else { 7.0 + 5.0 * walls }) * dt).exp())
            .normalize_or(Vec3::Y);

        // Coming down hard they push the snow out of the way, all round: it goes nearly as fast as they
        // come, and most of it only gets out while the hole is shallow.
        self.burst = (0.0, 0.0);
        let falls = -self.velocity.dot(n);
        let feet = self.feet();
        let there = cover.column(land, feet.x, feet.z);
        let brim = land.column(feet.x, feet.z).top();
        // Only what they press harder than it is strong gives way: a ridden trail bears them, and stays whole.
        let yields = (1.5 - strength(there.rho) / (push / area * 1e-3).max(1e-3)).clamp(0.0, 1.0);
        if falls > 1.2 && feet.y < there.top() + 0.02 && there.depth > 0.05 && yields > 0.0 {
            let flies = 0.9 * yields * (-(brim - feet.y).max(0.0) / 1.2).exp() * ((falls - 1.2) / 4.0).min(1.0) * (1.0 - there.rho / 450.0).max(0.0);
            let cut = (flies * falls * dt).min(0.05);
            // Piece by piece along the skis, no two alike, so that the hole is ragged.
            let mut kg = 0.0;
            for k in -3..=3 {
                let along = k as f32 * 0.115 * self.skis.length;
                let odd = |a: f32| ((k as f32 * a + feet.x * 1.3).sin() * 43.7).fract();
                let aside = 0.09 * odd(12.9);
                let wide = (0.27 + 0.10 * odd(78.2)) * (1.0 - (k as f32 / 4.6).powi(2));
                let p = Plank { x: feet.x + sin * along + cos * aside, z: feet.z + cos * along - sin * aside, along: (sin, cos), half: 0.075 * self.skis.length, wide };
                kg += cover.scrape(land, &p, cut, 1.0, 1.0);
            }
            self.burst = (kg, 0.8 * falls);
            // The rim breaks and slides in after them.
            let rim = Plank { x: feet.x, z: feet.z, along: (sin, cos), half: 0.52 * self.skis.length, wide: 0.46 };
            cover.loosen(land, &rim, 0.7);
        }
        // The body leaves a hole as wide as it is.
        let seat = self.at.y - 0.12 * size;
        if self.buried > 0.12 * size {
            let c = cover.column(land, self.at.x, self.at.z);
            if c.top() > seat && seat > c.bed + 0.1 {
                let p = Plank { x: self.at.x, z: self.at.z, along: (cos, -sin), half: 0.24 * size, wide: 0.17 * size };
                cover.press(land, &p, c.push(seat));
            }
        }

        // What stays behind in the snow.
        self.skid = if floats { 0.0 } else { slips * flat };
        self.spray = (0.0, Vec3::ZERO);
        if !floats {
            let f = self.feet();
            let part = 1.0 / (1.0 + 2.0 * self.edge.abs());
            for s in [1.0f32, -1.0] {
                let gap = 0.12 * size * s;
                let p = Plank {
                    x: f.x + cos * gap,
                    z: f.z - sin * gap,
                    along: (sin, cos),
                    half: 0.47 * self.skis.length,
                    wide: 0.5 * (self.skis.waist + 0.018),
                };
                cover.press(land, &p, kpa * if s * self.edge < 0.0 { 1.2 } else { 0.8 });
                // Scraped off sideways, and thrown out of a fast curve in soft snow.
                let far = self.skid * dt;
                let soft = (1.0 - packed / 700.0).max(0.05);
                // Of the snow they go through, this much flies: a quarter of it on a straight run, most of it
                // in a fast turn. By eye from film. Even that takes less than a fifth of what the hill gives them.
                let flies = ((0.25 + 5.0 * curve.abs().min(0.13)) * (flat / 9.0).min(1.5).powi(2) * soft).min(0.8);
                let plume = flies * self.sunk * flat * dt / (0.94 * self.skis.length) * fresh.rho / packed;
                let cut = (0.10 * soft * self.edge.abs().sin() * self.load * far
                    + plume * part)
                    .min(0.05);
                if cut > 1e-5 {
                    let out = if self.skid > 0.5 {
                        -across.signum()
                    } else {
                        s
                    };
                    let kg = cover.scrape(
                        land,
                        &p,
                        cut,
                        out,
                        0.35 + 0.4 * (1.0 - packed / 700.0).max(0.0),
                    );
                    self.spray.0 += kg;
                    // It is carried along with them, up, and out of the turn.
                    let wide = if self.skid > 0.5 { out } else { -(curve / 0.10).clamp(-1.0, 1.0) };
                    self.spray.1 =
                        left * wide * (0.33 * flat) + self.velocity * 0.55 + n * ((0.22 + 0.36 * soft) * flat);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slope::{Moguls, Slope};

    const DT: f32 = 1.0 / 60.0;

    struct Run {
        skier: Skier,
        cover: Cover,
        slope: Slope,
    }

    impl Run {
        fn new(slope: Slope, skis: Skis, speed: f32) -> Self {
            let cover = Cover::new(0.05);
            let mut skier = Skier::new(&slope, &cover, 0.0, 0.0, 0.0).with(Build::default(), skis);
            skier.velocity = Vec3::new(0.0, -slope.fall, 1.0).normalize() * speed;
            Self {
                skier,
                cover,
                slope,
            }
        }
        fn go(
            &mut self,
            seconds: f32,
            mut wish: impl FnMut(f32, &Skier) -> Wish,
            mut see: impl FnMut(f32, &Skier),
        ) {
            for i in 0..(seconds / DT) as usize {
                let t = i as f32 * DT;
                let w = wish(t, &self.skier);
                self.skier.step(DT, &w, &self.slope, &mut self.cover);
                assert!(self.skier.at.is_finite(), "lost at {t}");
                see(t, &self.skier);
            }
        }
    }

    fn rest() -> Wish {
        Wish::default()
    }

    /// In soft snow the whole base pushes: a turn on a 27 degree slope pulls at them with more than half
    /// their weight, where an edge alone would hold a tenth.
    #[test]
    fn soft_snow_holds_a_turn() {
        for rho in [80.0, 110.0] {
            let slope = Slope::new(27.0, 1.5, rho);
            let mut cover = Cover::new(0.05);
            let mut s = Skier::new(&slope, &cover, 0.0, 0.0, 0.0).with(Build::default(), Skis::POWDER);
            s.velocity = Vec3::new(0.0, -slope.fall, 1.0).normalize() * 8.5;
            let (mut was, mut pulls) = (0.0, 0.0);
            for i in 0..72 {
                s.step(1.0 / 60.0, &Wish { turn: 1.0, ..Wish::default() }, &slope, &mut cover);
                let way = s.velocity.x.atan2(s.velocity.z);
                if i >= 24 {
                    pulls += wrap(way - was) * 60.0 * s.speed() / 48.0;
                }
                was = way;
            }
            println!("{rho}: {pulls:.1} m/s2, {:.0} degrees round, {:.1} m/s", was.to_degrees(), s.speed());
            assert!((5.0..13.0).contains(&pulls) && was > 0.7 && s.speed() < 11.5, "{pulls} {was}");
        }
    }

    /// Coming down hard bursts fresh snow open, and leaves a ridden trail whole.
    #[test]
    fn a_landing_breaks_only_what_is_soft() {
        let [soft, hard] = [(1.5, 80.0), (0.4, 330.0)].map(|(depth, rho)| {
            let slope = Slope::new(27.0, depth, rho);
            let mut cover = Cover::new(0.05);
            let mut s = Skier::new(&slope, &cover, 0.0, 0.0, 0.0).with(Build::default(), Skis::POWDER);
            s.velocity = Vec3::new(0.0, -slope.fall, 1.0).normalize() * 7.5;
            s.at.y += 0.9;
            let mut kg = 0.0;
            for _ in 0..60 {
                s.step(1.0 / 60.0, &rest(), &slope, &mut cover);
                kg += s.burst.0;
            }
            kg
        });
        println!("{soft:.1} kg fly out of fresh snow, {hard:.2} kg off a ridden trail");
        assert!(soft > 3.0 && hard < 0.05);
    }

    /// Standing still in fresh snow they sink to about the knee; at speed they come up.
    #[test]
    fn speed_floats() {
        let mut still = Run::new(Slope::powder(0.0), Skis::POWDER, 0.0);
        still.go(4.0, |_, _| rest(), |_, _| ());
        let deep = 0.0 - still.skier.feet().y;
        let mut fast = Run::new(Slope::powder(28.0), Skis::POWDER, 14.0);
        fast.go(3.0, |_, _| rest(), |_, _| ());
        println!(
            "still {deep:.2} m deep, at {:.1} m/s {:.2} m",
            fast.skier.speed(),
            fast.skier.sunk
        );
        assert!((0.25..0.6).contains(&deep));
        assert!(fast.skier.sunk < 0.7 * deep && fast.skier.sunk > 0.05);
    }

    /// Straight down a groomed slope: gathers speed, does not hop.
    #[test]
    fn a_groomed_run_is_quiet() {
        let mut r = Run::new(Slope::groomed(14.5), Skis::PISTE, 5.0);
        let (mut low, mut high, mut air) = (9.0f32, 0.0f32, 0.0f32);
        r.go(
            8.0,
            |_, _| rest(),
            |t, s| {
                if t > 1.5 {
                    (low, high, air) = (low.min(s.load), high.max(s.load), air.max(s.air));
                }
            },
        );
        println!(
            "{:.1} m/s, load {low:.2} to {high:.2}, legs {:.2}",
            r.skier.speed(),
            r.skier.legs
        );
        assert!(low > 0.8 && high < 1.15 && air == 0.0);
        assert!((14.0..22.0).contains(&r.skier.speed()));
    }

    /// Linked turns on a groomed slope: forces and edges like measured skiers, and both sides alike.
    #[test]
    fn carved_turns_load_like_real_ones() {
        let mut r = Run::new(Slope::groomed(14.5), Skis::PISTE, 12.0);
        let (mut load, mut edge, mut between, mut skid, mut knee) =
            (0.0f32, 0.0f32, 9.0f32, 0.0f32, 0.0f32);
        let mut sides = [0.0f32; 2];
        r.go(
            14.0,
            |t, _| Wish {
                turn: (t * std::f32::consts::TAU / 3.0).cos().clamp(-0.9, 0.9),
                ..rest()
            },
            |t, s| {
                if t > 3.0 {
                    load = load.max(s.load);
                    between = between.min(s.load);
                    edge = edge.max(s.edge.abs());
                    skid = skid.max(s.skid);
                    knee = knee.max(s.knees());
                    sides = [sides[0].max(s.at.x), sides[1].min(s.at.x)];
                }
            },
        );
        println!(
            "load {between:.2}..{load:.2}, edge {:.0}, skid {skid:.1}, knee {:.0}, {:.1} m/s, x {sides:?}",
            edge.to_degrees(),
            knee.to_degrees(),
            r.skier.speed()
        );
        assert!((1.3..2.3).contains(&load) && between < 1.05);
        assert!((40.0..72.0).contains(&edge.to_degrees()));
        assert!(skid < 5.0);
        assert!(sides[0] - sides[1] < 12.0, "{sides:?}");
    }

    /// Down a mogul field, one turn a row, from any beat of the turn: the legs swallow the bumps, the hips
    /// go nearly straight. Racers bend and stretch their knees 50 to 60 degrees a turn at 8 to 9 m/s.
    #[test]
    fn moguls_bend_the_knees_and_not_the_path() {
        let slope = Slope::moguls(28.0);
        let row = Moguls::FIELD;
        let (mut knees, mut runs) = (0.0f32, 0.0f32);
        for (phase, fast) in [-0.1f32, 0.0, 0.1]
            .into_iter()
            .flat_map(|p| [6.0f32, 7.0, 8.0].map(|f| (p, f)))
        {
            let mut r = Run::new(slope, Skis::MOGUL, 6.0);
            let home = row.line(0.1);
            let mut seen: Vec<[f32; 5]> = vec![];
            let (mut worst, mut air, mut blow, mut off) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            r.go(
                20.0,
                |_, s| row.ride(s, home, fast, phase),
                |t, s| {
                    if (40.0..140.0).contains(&s.at.z) {
                        let line = |p: Vec3| p.y + slope.fall * p.z;
                        seen.push([
                            s.at.z,
                            s.knees().to_degrees(),
                            line(s.feet()),
                            line(s.at),
                            t,
                        ]);
                        (worst, air, blow, off) = (
                            worst.max(s.speed()),
                            air.max(s.air),
                            blow.max(s.blow),
                            off.max((s.at.x - home).abs()),
                        );
                    }
                },
            );
            // What changes within a row, the mean over all rows.
            let rows: Vec<&[[f32; 5]]> = seen
                .chunk_by(|a, b| (a[0] / row.long) as i32 == (b[0] / row.long) as i32)
                .collect();
            let within = |k: usize| {
                rows.iter()
                    .map(|w| {
                        w.iter().map(|v| v[k]).fold(-1e9f32, f32::max)
                            - w.iter().map(|v| v[k]).fold(1e9f32, f32::min)
                    })
                    .sum::<f32>()
                    / rows.len() as f32
            };
            let (knee, feet, hips) = (within(1), within(2), within(3));
            let mean =
                (seen[seen.len() - 1][0] - seen[0][0]) / (seen[seen.len() - 1][4] - seen[0][4]);
            println!(
                "{phase} {fast}: {mean:.1} m/s down, most {worst:.1}, knees {knee:.0} a turn, feet {feet:.2} m, hips {hips:.2} m, air {air:.2} s, blow {blow:.1}, {off:.1} m off the line"
            );
            // They keep the speed that was asked for; down the hill it is less than along their winding way.
            assert!((0.75..1.2).contains(&(mean / fast)) && off < 2.5);
            assert!((20.0..100.0).contains(&knee) && hips < 0.85 * feet);
            (knees, runs) = (knees + knee, runs + 1.0);
        }
        println!("knees {:.0} a turn over all runs", knees / runs);
        // On film 14 to 56 a turn, 34 in the middle; the tracker sees less of a knee that comes at the camera.
        assert!((34.0..60.0).contains(&(knees / runs)));
    }

    /// A stop takes a few metres, not a wall.
    #[test]
    fn they_can_stop() {
        let mut r = Run::new(Slope::groomed(14.5), Skis::PISTE, 12.0);
        let mut done = (0.0, 0.0);
        r.go(
            6.0,
            |_, _| Wish {
                brake: 1.0,
                ..rest()
            },
            |t, s| {
                if s.speed() > 0.6 {
                    done = (t, s.at.z);
                }
            },
        );
        println!("stopped after {:.1} s and {:.1} m", done.0, done.1);
        assert!((1.5..5.0).contains(&done.0) && done.1 < 30.0);
    }

    /// Off a drop into a hollow full of the lightest snow: through it to the rock. Beside it the same
    /// drop stops within the snow.
    #[test]
    fn soft_snow_swallows() {
        let deep = |pit: bool| {
            let mut slope = Slope::new(20.0, 1.4, 110.0);
            if pit {
                slope.pit = Some([0.0, 6.0, 2.2, 5.0]);
            }
            let mut r = Run::new(slope, Skis::POWDER, 0.0);
            r.skier.at = Vec3::new(0.0, slope.column(0.0, 6.0).top() + 5.0, 4.6);
            r.skier.velocity = Vec3::new(0.0, 0.0, 1.6);
            r.go(5.0, |_, _| rest(), |_, _| ());
            let s = r.skier;
            let c = slope.column(s.at.x, s.at.z);
            (c.top() - s.feet().y, s.feet().y - c.bed, s.buried)
        };
        let (pit, beside) = (deep(true), deep(false));
        println!("in the hollow {pit:.2?}, beside it {beside:.2?}");
        // Fifteen feet are 4.6 m.
        assert!(pit.0 > 4.4 && pit.1 < 2.0 && pit.2 > 1.5, "{pit:?}");
        assert!(beside.0 < 1.4, "{beside:?}");
    }

    /// The same skier on the same snow goes the same way every time.
    #[test]
    fn it_repeats() {
        let end = || {
            let mut r = Run::new(Slope::moguls(24.0), Skis::MOGUL, 6.0);
            r.go(
                6.0,
                |t, _| Wish {
                    turn: (t * 3.0).sin(),
                    ..rest()
                },
                |_, _| (),
            );
            r.skier.at
        };
        assert_eq!(end(), end());
    }
}
#[cfg(test)]
mod drops {
    use super::*;
    use crate::slope::Slope;
    /// Off a rock band five metres high into deep snow and on.
    #[test]
    fn a_drop_is_landed() {
        let slope = Slope { cliff: Some([12.0, 5.0]), ..Slope::new(34.0, 2.6, 70.0) };
        let mut cover = Cover::new(0.05);
        let mut s = Skier::new(&slope, &cover, 0.0, 0.0, 0.0);
        s.velocity = Vec3::new(0.0, -0.67, 1.0).normalize() * 8.5;
        let (mut air, mut knees, mut blow, mut most) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for _ in 0..240 {
            s.step(1.0 / 60.0, &Wish::default(), &slope, &mut cover);
            if s.air > 0.3 {
                knees = knees.max(s.knees().to_degrees());
            }
            (air, blow, most) = (air.max(s.air), blow.max(s.blow), most.max(s.buried + s.legs));
        }
        println!("air {air:.2} s, knees {knees:.0}, blow {blow:.1}, deep {most:.1} m, on at {:.1} m/s", s.speed());
        assert!(air > 0.7 && knees > 60.0 && blow < 8.0 && s.speed() > 6.0);
    }
}
