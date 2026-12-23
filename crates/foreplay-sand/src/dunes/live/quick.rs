// SPDX-License-Identifier: MPL-2.0
//! Quicksand: what holds a body in it, what lets it go, and what everything else does that lands on it.
//!
//! **Wet.** Fine sand that a spring lifts from below stands as a loose frame full of water. It carries
//! a weight for a moment. Shaken or loaded, the frame falls apart: the stuff gets about a million
//! times thinner and whoever stands on it goes down. Then the grains settle, packed twice as dense as
//! water, round whatever is in there, and hold it: a foot of 10 x 10 cm pulled up at a centimetre a
//! second takes some 10 000 N, a small car's weight (Khaldoun, Eiser, Wegdam and Bonn, Nature 437,
//! 2005). But a body weighs half of what it pushes aside, so nobody goes under. The way out is to lie
//! back, let the sand carry the trunk, and let water in round one leg after the other.
//!
//! **Dry.** Sand that has settled out of the air, two fifths grains, carries in proportion to depth and
//! hardly at all: a ball of 133 g goes in five times as deep as it is thick, the hole shuts above it,
//! and where it shuts a jet shoots up a tenth of a second later (Lohse, Rauhe, Bergmann and van der
//! Meer, Nature 432, 2004).
//!
//! How quickly wet sand sets and loosens under a person, the fighter's own push downwards, and the
//! height of a jet are ours: chosen to play well between those numbers.

use bevy_math::{Mat3, Vec3};
use foreplay_motion::buried::Digger;
use foreplay_motion::mired::{HIPS, Work, seconds};
use foreplay_motion::skeleton::Globals;

const G: f32 = 9.81;
/// Pa s, when it has just fallen apart, and how many powers of ten thicker it is once set.
const THIN: f32 = 0.22;
const POWERS: f32 = 6.0;
/// Density of the soup as it stands, stirred up, and packed round something, kg/m3.
pub const STANDS: f32 = 1900.0;
const STIRRED: f32 = 1650.0;
/// Seconds until loosened sand has set.
const SETS: f32 = 5.0;
/// Pa per metre of depth that dry sand of two fifths grains holds.
pub const DRY: f32 = 1.04e4;

/// How thick it is: `set` 0 has fallen apart, 1 has settled.
pub fn thick(set: f32) -> f32 {
    THIN * 10f32.powf(POWERS * set.clamp(0.0, 1.0))
}

/// N per m/s on a round bar of length `long` and radius `r` that creeps through it.
fn creep(set: f32, long: f32, r: f32) -> f32 {
    3.0 * std::f32::consts::PI * thick(set) * (long + 2.0 * r)
}

/// The ground at one place: height of its surface, how far down the quick part goes, and whether it is
/// wet. Under it lies firm sand.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mire {
    pub top: f32,
    pub deep: f32,
    pub wet: bool,
    /// What it holds when dry, Pa per metre of depth: [`DRY`] at the loosest.
    pub holds: f32,
}

/// What somebody in it tries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Effort {
    pub work: Work,
    /// How they want to lie: 1 on the back, -1 on the belly, 0 upright.
    pub lie: f32,
}

impl Default for Effort {
    fn default() -> Self {
        Self { work: Work::Rest, lie: 0.0 }
    }
}

/// Area of one sole, m2.
const SOLE: f32 = 0.024;
/// Bars of the body, see [`Digger::bars`].
const BARS: usize = 11;
const LEGS: std::ops::Range<usize> = 7..11;

/// Somebody in quicksand.
#[derive(Clone, Debug)]
pub struct Mired {
    /// Where the hips are, seen from above, and where they face, radians from +X towards +Z.
    pub at: [f32; 2],
    pub facing: f32,
    /// How deep the soles would be if they stood upright, metres below the surface.
    pub down: f32,
    /// 0 upright, 1 on the back, -1 on the belly.
    pub lie: f32,
    pub work: Work,
    pub beat: f32,
    /// How firmly the sand has set round each bar of the body.
    pub set: [f32; BARS],
    /// How much it is stirred up round them, 0 to 1.
    pub stirred: f32,
    /// What is left of their strength, 0 to 1.
    pub strength: f32,
    /// m/s ahead, up and aside, and how fast they turn over.
    pub speed: [f32; 4],
    /// Body under the surface, m3, and what the sand takes up, N.
    pub under: f32,
    pub held: f32,
    weight: f32,
    legs: f32,
    digger: Digger,
}

impl Mired {
    /// `legs` is how long the legs are against those of [`foreplay_motion::own::skeleton`].
    pub fn new(at: [f32; 2], facing: f32, down: f32, legs: f32) -> Self {
        Self { at, facing, down, lie: 0.0, work: Work::Rest, beat: 0.0, set: [1.0; BARS], stirred: 0.0, strength: 1.0, speed: [0.0; 4], under: 0.0, held: 0.0, weight: 75.0 * G, legs, digger: Digger::sized(legs) }
    }

    /// Height of the hips over the surface.
    pub fn hips(&self) -> f32 {
        HIPS * self.legs - self.down
    }

    fn bars(&self, lie: f32, beat: f32, g: &mut Globals) -> [(Vec3, Vec3, f32, f32); BARS] {
        self.digger.mired(lie, self.work, beat, g);
        self.digger.bars(g)
    }

    /// The bones now, soles at height 0 when upright, facing +Z.
    pub fn bones(&self) -> Globals {
        let mut g = Globals::default();
        self.digger.mired(self.lie, self.work, self.beat, &mut g);
        g
    }

    /// Between the hands, in the world, above the surface at height `top`.
    pub fn hands(&self, top: f32) -> Vec3 {
        let b = self.digger.bars(&self.bones());
        self.place((b[4].1 + b[6].1) * 0.5, top)
    }

    /// From the axes of the bones to the world.
    pub fn place(&self, p: Vec3, top: f32) -> Vec3 {
        let (s, c) = self.facing.sin_cos();
        // the bones look along +Z, their left is +X
        Vec3::new(self.at[0] + p.z * c + p.x * s, top + p.y - self.down, self.at[1] + p.z * s - p.x * c)
    }

    /// Goes on for `dt` seconds. `ground` is asked at points of the world; `pull` is a force on the
    /// hands, N, in the world.
    pub fn step(&mut self, ground: &impl Fn([f32; 2]) -> Mire, wish: Effort, pull: Vec3, dt: f32) {
        let parts = (dt / 0.009).ceil().max(1.0);
        for _ in 0..parts as usize {
            self.part(ground, wish, pull, dt / parts);
        }
    }

    fn part(&mut self, ground: &impl Fn([f32; 2]) -> Mire, wish: Effort, pull: Vec3, dt: f32) {
        // the tired rest
        let tired = self.strength < 0.02 || (self.strength < 0.18 && self.work == Work::Rest);
        let work = if tired && wish.work == Work::Thrash { Work::Rest } else { wish.work };
        if work != self.work {
            self.work = work;
        }
        let vigour = 0.35 + 0.65 * (self.strength * 3.0).min(1.0);
        self.beat = (self.beat + dt / seconds(work) * vigour).rem_euclid(1.0);
        self.strength = (self.strength + dt * match work {
            Work::Rest => 1.0 / 22.0,
            Work::Wriggle => -1.0 / 120.0,
            Work::Haul => -1.0 / 60.0,
            Work::Thrash => -1.0 / 11.0,
        }).clamp(0.0, 1.0);

        let mut g = Globals::default();
        let e = 0.02;
        let now = self.bars(self.lie, self.beat, &mut g);
        // it may lie a little past the end of the range, where there is no pose
        let (hi, lo) = ((self.lie + e).clamp(e - 1.0, 1.0), (self.lie - e).clamp(-1.0, 1.0 - e));
        let next = self.bars(hi, self.beat, &mut g);
        let last = self.bars(lo, self.beat, &mut g);
        let span = hi - lo;
        let mid = ground(self.at);
        let (s, c) = self.facing.sin_cos();
        let v = Vec3::new(self.speed[0], self.speed[1], self.speed[3]);
        // unknowns: speed ahead, up, and of turning over; the axes of the bones are (left, up, ahead)
        let mut drag = Mat3::ZERO;
        let mut push = Vec3::ZERO;
        let (mut mass, mut aside, mut under, mut held) = (Mat3::ZERO, 0.0, 0.0, 0.0);
        let mut loaded = 0.0;
        // how firmly it can set there: near the surface little lies on it
        let mut firm = [1.0f32; BARS];
        for (k, b) in now.iter().enumerate() {
            let long = b.0.distance(b.1);
            let dir = (b.1 - b.0) / long.max(1e-4);
            firm[k] = (0.32 + 1.05 * (self.down - 0.5 * (b.0.y + b.1.y))).clamp(0.32, 1.0);
            for q in 0..4 {
                let f = (q as f32 + 0.5) / 4.0;
                let sole = k >= LEGS.start && k % 2 == 0 && q == 3;
                let p = b.0.lerp(b.1, f) - if sole { Vec3::Y * 0.07 } else { Vec3::ZERO };
                let by = (next[k].0.lerp(next[k].1, f) - last[k].0.lerp(last[k].1, f)) / span;
                let m = b.3 * self.weight / G / 4.0;
                let way = Vec3::new(1.0, 0.0, by.z);
                let up = Vec3::new(0.0, 1.0, by.y);
                let add = |a: &mut Mat3, k: f32| {
                    *a += Mat3::from_cols(way * way.x, way * way.y, way * way.z) * k + Mat3::from_cols(up * up.x, up * up.y, up * up.z) * k;
                };
                add(&mut mass, m);
                push -= up * m * G;
                let here = ground([self.at[0] + p.z * c + p.x * s, self.at[1] + p.z * s - p.x * c]);
                // height of the surface here against the one under the hips
                let deep = self.down + (here.top - mid.top) - p.y;
                let r = b.2;
                let wetted = ((deep + r) / (2.0 * r)).clamp(0.0, 1.0);
                let speed = Vec3::new(v.dot(way), v.dot(up), self.speed[2]).length();
                let piece = long / 4.0;
                if wetted > 0.0 && here.deep > 0.02 {
                    let room = std::f32::consts::PI * r * r * (piece + r / 3.0) * wetted;
                    under += room;
                    if here.wet {
                        let heavy = STANDS + (STIRRED - STANDS) * self.stirred;
                        push += up * heavy * G * room;
                        held += heavy * G * room;
                        let k = (creep(self.set[k], piece, r / 4.0) + 0.6 * heavy * 2.0 * r * piece * speed) * wetted;
                        add(&mut drag, k);
                        aside += k;
                    } else {
                        // dry: it holds up to so much and then gives; sideways it is a plough
                        let flat = 2.0 * r * piece * (1.0 - dir.y * dir.y).max(0.0).sqrt() + if sole { SOLE } else { 0.0 };
                        let most = here.holds * deep.max(0.0) * flat.max(0.15 * r * piece) * wetted;
                        let k = most / (speed + 0.006);
                        add(&mut drag, k);
                        aside += k;
                        held += most.min(k * speed);
                    }
                }
                // firm sand below, and all round
                let floor = deep - here.deep + r;
                if floor > 0.0 {
                    push += up * 2.2e4 * floor;
                    held += 2.2e4 * floor;
                    let rub = 900.0 * (floor / 0.02).min(1.0);
                    add(&mut drag, rub);
                    aside += rub;
                    if k >= LEGS.start {
                        loaded += 1.0;
                    }
                }
            }
        }
        // the pull of a rope on the hands
        let hand = |b: &[(Vec3, Vec3, f32, f32); BARS]| (b[4].1 + b[6].1) * 0.5;
        let by = (hand(&next) - hand(&last)) / span;
        let ahead = pull.x * c + pull.z * s;
        push += Vec3::new(ahead, pull.y, ahead * by.z + pull.y * by.y);
        // nobody lays their face under: chin over the sand, however deep the hips are
        let over = ((0.06 - self.hips()) / 0.66).clamp(0.0, 1.0).acos() / std::f32::consts::FRAC_PI_2;
        let wish = Effort { lie: wish.lie.clamp(-over, over), ..wish };
        // muscles turn the body over, as far as they can
        // (who only wants to stay upright has both hands on the ground for it)
        let arms = if wish.lie == 0.0 { 420.0 } else { 170.0 };
        let hold = ((wish.lie - self.lie) * 900.0 - self.speed[3] * 60.0).clamp(-1.0, 1.0) * arms * vigour;
        push.z += if work == Work::Thrash { -self.lie * 400.0 } else { hold };
        if work == Work::Thrash {
            // every leg pulled up pushes the other one down
            push.y -= 0.12 * self.weight * vigour;
        }
        // ends of the range
        if self.lie.abs() >= 1.0 {
            push.z -= (self.lie - self.lie.signum()) * 2e4;
            drag.z_axis.z += 200.0;
        }
        mass.z_axis.z += 1.5;
        let v = (mass * (1.0 / dt) + drag).inverse() * (mass * v * (1.0 / dt) + push);
        let side = -pull.x * s + pull.z * c;
        let m = self.weight / G / dt;
        self.speed = [v.x, v.y, (m * self.speed[2] + side) / (m + aside), v.z];
        self.at = [self.at[0] + (c * v.x - s * self.speed[2]) * dt, self.at[1] + (s * v.x + c * self.speed[2]) * dt];
        self.down -= v.y * dt;
        let after = ground(self.at).top;
        self.down += after - mid.top;
        self.lie = (self.lie + v.z * dt).clamp(-1.02, 1.02);
        (self.under, self.held) = (under, held);

        // the sand sets round what is still, and falls apart where it is worked or overloaded
        let short = if loaded > 0.0 { 0.0 } else { (1.0 - held / self.weight).clamp(0.0, 1.0) };
        self.stirred += dt * if work == Work::Thrash { (1.0 - self.stirred) * 0.45 } else { -self.stirred * 0.10 };
        // sand that was stirred up settles all the faster
        let sets = (1.0 + 1.2 * self.stirred) / SETS;
        let go = std::f32::consts::TAU * self.beat;
        for (k, set) in self.set.iter_mut().enumerate() {
            let leg = LEGS.contains(&k);
            let left = if k < 9 { 0.0 } else { std::f32::consts::PI };
            let worked = match work {
                Work::Rest => 0.0,
                Work::Thrash => 1.0,
                // one leg at a time, and only what they do slowly lets the water in
                Work::Wriggle => if leg { 0.24 * (1.0 + (go + left).sin()) } else { 0.3 },
                Work::Haul => if leg { 0.04 } else { 1.2 },
            } * vigour;
            let load = if leg { 0.17 * short } else { 0.10 * short };
            *set = (*set + dt * ((firm[k] - *set) * sets - *set * (worked + load))).clamp(0.0, 1.0);
        }
    }

    /// They have come `far` metres onto new ground, where the crust still carries.
    pub fn moves_on(&mut self, far: f32) {
        let k = (-far / 0.30).exp();
        self.set.iter_mut().for_each(|s| *s = 1.0 + (*s - 1.0) * k);
    }

    /// The mean grip on the legs.
    pub fn grip(&self) -> f32 {
        self.set[LEGS].iter().sum::<f32>() / 4.0
    }
}

/// Something with corners that sinks: a crate, a block of stone, a jar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Block {
    pub at: [f32; 2],
    /// Half its size, metres: along, up, across.
    pub half: Vec3,
    /// kg/m3.
    pub heavy: f32,
    pub facing: f32,
    /// How deep its underside is under the surface at each of its corners, metres.
    pub down: [f32; 4],
    speed: [f32; 4],
    set: [f32; 4],
}

impl Block {
    pub fn new(at: [f32; 2], half: Vec3, heavy: f32, facing: f32) -> Self {
        // nothing is set down quite level
        let e = 0.02 * half.x;
        Self { at, half, heavy, facing, down: [e, 0.0, 0.3 * e, -e], speed: [0.0; 4], set: [1.0, 0.92, 0.97, 0.88] }
    }

    pub fn mass(&self) -> f32 {
        8.0 * self.half.x * self.half.y * self.half.z * self.heavy
    }

    /// It comes down on the surface at `speed` m/s, one corner first.
    pub fn hits(&mut self, speed: f32) {
        self.speed = [speed, 0.85 * speed, 0.92 * speed, 0.77 * speed];
        // the blow shakes the sand under it apart
        self.set = self.set.map(|s| s * (1.0 - 0.13 * speed).clamp(0.3, 1.0));
    }

    pub fn middle(&self) -> f32 {
        self.down.iter().sum::<f32>() * 0.25
    }

    /// `rides` is what somebody on it adds, N, at a point ahead and aside of its middle, metres.
    pub fn step(&mut self, ground: Mire, rides: (f32, [f32; 2]), dt: f32) {
        let tall = 2.0 * self.half.y;
        let area = self.half.x * self.half.z;
        let m = self.mass() / 4.0;
        for (k, corner) in [[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0f32]].iter().enumerate() {
            let share = (0..2).map(|q| 0.5 + 0.5 * (corner[q] * rides.1[q] / [self.half.x, self.half.z][q]).clamp(-1.0, 1.0)).product::<f32>();
            let d = self.down[k];
            let sunk = d.clamp(0.0, tall);
            let load = m * G + rides.0 * share;
            let v = self.speed[k];
            let (mut lift, mut drag) = (0.0, 0.0);
            if ground.wet {
                lift += STANDS * G * area * sunk;
                // a plate squeezes the soup out from under it
                drag += 3.0 * std::f32::consts::PI * thick(self.set[k]) * (self.half.x + self.half.z + sunk) * 0.6 * (sunk / 0.03).min(1.0) + 700.0 * area * v.abs();
                let short = ((load - lift) / load).clamp(0.0, 1.0);
                self.set[k] += dt * ((1.0 - self.set[k]) / SETS - self.set[k] * 0.17 * short * (load / area / 6.0e3).min(3.0));
            } else {
                drag += ground.holds * d.max(0.0) * area * 1.3 / (v.abs() + 0.004);
            }
            let floor = d - ground.deep;
            if floor > 0.0 {
                lift += 6.0e4 * area * floor / 0.02;
                drag += 5.0e3 * area;
            }
            self.speed[k] = (m * v / dt + load - lift) / (m / dt + drag);
        }
        for k in 0..4 {
            self.down[k] += self.speed[k] * dt;
        }
        // it is stiff: the corners keep to one plane
        let twist = (self.down[0] - self.down[1] - self.down[2] + self.down[3]) * 0.25;
        let spin = (self.speed[0] - self.speed[1] - self.speed[2] + self.speed[3]) * 0.25;
        for (k, s) in [1.0, -1.0, -1.0, 1.0].iter().enumerate() {
            self.down[k] -= s * twist;
            self.speed[k] -= s * spin;
        }
    }

    /// How far it leans: rise of the surface against it ahead and aside.
    pub fn lean(&self) -> [f32; 2] {
        let d = &self.down;
        [(d[1] + d[3] - d[0] - d[2]) / (4.0 * self.half.x), (d[2] + d[3] - d[0] - d[1]) / (4.0 * self.half.z)]
    }
}

/// Something round that falls into dry quicksand, and the hole behind it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plunge {
    pub at: [f32; 2],
    /// Half its width, metres, and its weight, kg.
    pub wide: f32,
    pub mass: f32,
    /// Below the surface, metres, and how fast it goes down, m/s.
    pub deep: f32,
    pub speed: f32,
    pub t: f32,
    /// When and how deep the hole shuts, once that is known.
    pub shuts: Option<(f32, f32)>,
    /// The jet has gone up.
    pub shot: bool,
}

impl Plunge {
    pub fn new(at: [f32; 2], wide: f32, mass: f32, speed: f32) -> Self {
        Self { at, wide, mass, deep: 0.0, speed, t: 0.0, shuts: None, shot: false }
    }

    /// Goes on for `dt` seconds; says how fast a jet starts, m/s, at the moment it does.
    pub fn step(&mut self, dt: f32) -> Option<f32> {
        let parts = (dt / 0.001).ceil().max(1.0);
        let h = dt / parts;
        let area = std::f32::consts::PI * self.wide * self.wide;
        let mut jet = None;
        for _ in 0..parts as usize {
            self.t += h;
            if self.speed > 0.0 || self.deep == 0.0 {
                self.speed += (G - DRY * area * self.deep / self.mass) * h;
                self.deep += self.speed.max(0.0) * h;
                // the wall of the hole here falls in as its own weight above presses it
                let ends = self.t + shut(self.wide, self.deep);
                if self.shuts.is_none_or(|s| ends < s.0) {
                    self.shuts = Some((ends, self.deep));
                }
            }
            if let Some((when, deep)) = self.shuts.filter(|s| !self.shot && self.t >= s.0) {
                self.shot = true;
                let _ = when;
                // the sand that meets in the middle has nowhere to go but up
                jet = Some(2.4 * (2.0 * G * (deep + self.wide)).sqrt());
            }
        }
        jet
    }
}

/// Seconds until a hole of radius `r` falls in at depth `z`.
pub fn shut(r: f32, z: f32) -> f32 {
    0.915 * r / (G * z.max(1e-4)).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    const WET: Mire = Mire { top: 0.0, deep: 4.0, wet: true, holds: DRY };
    const LOOSE: Mire = Mire { top: 0.0, deep: 4.0, wet: false, holds: 2.0e4 };

    fn one(ground: Mire, seconds: f32, m: &mut Mired, wish: impl Fn(&Mired, f32) -> Effort) {
        let dt = 1.0 / 60.0;
        for k in 0..(seconds / dt) as usize {
            let w = wish(m, k as f32 * dt);
            m.step(&|_| ground, w, Vec3::ZERO, dt);
            assert!(m.down.is_finite() && m.lie.is_finite());
        }
    }

    /// Khaldoun 2005: 10 000 N for a foot at a centimetre a second, and a millionfold drop.
    #[test]
    fn set_sand_holds_a_foot_like_a_car() {
        let foot = creep(1.0, 0.38, 0.05) * 0.01;
        assert!((0.7e4..1.4e4).contains(&foot), "{foot} N");
        assert!((thick(1.0) / thick(0.0) - 1e6).abs() < 2e4);
    }

    #[test]
    fn it_carries_for_a_moment_and_then_lets_them_down_to_the_waist_but_never_under() {
        let mut m = Mired::new([0.0; 2], 0.0, 0.0, 1.0);
        one(WET, 1.0, &mut m, |_, _| Effort::default());
        assert!(m.down < 0.06, "{:.2} m after a second", m.down);
        one(WET, 9.0, &mut m, |_, _| Effort::default());
        let soon = m.down;
        println!("{soon:.2} m after ten s");
        assert!((0.5..1.15).contains(&soon), "{soon:.2} m after ten seconds");
        one(WET, 90.0, &mut m, |_, _| Effort::default());
        println!("rested {:.2}, grip {:.2}", m.down, m.grip());
        assert!((0.80..1.15).contains(&m.down), "{:.2} m in the end", m.down);
        assert!(m.grip() > 0.7, "and by then it has set: {:.2}", m.grip());
        let rested = m.down;
        // fighting takes them deeper, and still their head stays out
        let mut f = Mired::new([0.0; 2], 0.0, 0.0, 1.0);
        one(WET, 100.0, &mut f, |_, _| Effort { work: Work::Thrash, lie: 0.0 });
        println!("rested {rested:.2}, fought {:.2}", f.down);
        assert!(f.down > rested + 0.05 && f.down < 1.45, "{:.2} m against {rested:.2}", f.down);
    }

    #[test]
    fn lying_back_and_stirring_the_legs_brings_them_up() {
        let mut m = Mired::new([0.0; 2], 0.0, 0.0, 1.0);
        one(WET, 40.0, &mut m, |_, _| Effort::default());
        let mut stiff = m.clone();
        let mut took = 0.0;
        while m.lie < 0.93 && took < 90.0 {
            one(WET, 1.0, &mut m, |_, _| Effort { work: Work::Wriggle, lie: 1.0 });
            took += 1.0;
        }
        println!("flat after {took} s, hips {:.2} m over the surface, strength {:.2}", m.hips(), m.strength);
        assert!((6.0..60.0).contains(&took), "{took} s");
        assert!(m.hips() > -0.12, "hips at {:.2}", m.hips());
        // who only leans back without letting water in stays where they are
        one(WET, took, &mut stiff, |_, _| Effort { work: Work::Rest, lie: 1.0 });
        assert!(stiff.lie < 0.6, "{:.2}", stiff.lie);
    }

    #[test]
    fn a_rope_moves_who_floats_and_not_who_stands_fast() {
        let pulled = |m: &Mired| {
            let mut m = m.clone();
            let from = m.at[0];
            for _ in 0..300 {
                m.step(&|_| WET, Effort { work: Work::Haul, lie: -1.0 }, Vec3::new(420.0, 60.0, 0.0), 1.0 / 60.0);
            }
            m.at[0] - from
        };
        let mut fast = Mired::new([0.0; 2], 0.0, 0.0, 1.0);
        one(WET, 60.0, &mut fast, |_, _| Effort::default());
        let mut free = fast.clone();
        one(WET, 40.0, &mut free, |_, _| Effort { work: Work::Wriggle, lie: 1.0 });
        // turned over, they face the other way round
        free.lie = -1.0;
        let (a, b) = (pulled(&fast), pulled(&free));
        println!("fast {a:.2} m, free {b:.2} m in five seconds");
        assert!(b > 0.8 && b > 3.0 * a, "{a:.2} {b:.2}");
    }

    /// Dry sand of two fifths grains takes a man deeper than wet quicksand does: nothing floats in it.
    #[test]
    fn dry_quicksand_goes_deeper() {
        let mut m = Mired::new([0.0; 2], 0.0, 0.0, 1.0);
        one(LOOSE, 12.0, &mut m, |_, _| Effort::default());
        println!("dry {:.2} m", m.down);
        assert!((1.0..1.75).contains(&m.down), "{:.2}", m.down);
    }

    /// Lohse 2004: 133 g, 4 cm thick, let go at the surface.
    #[test]
    fn the_ball_vanishes_and_the_jet_comes_a_tenth_of_a_second_later() {
        let mut p = Plunge::new([0.0; 2], 0.02, 0.133, 0.0);
        let mut jet = None;
        for _ in 0..1000 {
            if let Some(v) = p.step(0.001) {
                jet = Some((p.t, v));
            }
        }
        assert!((4.0..6.0).contains(&(p.deep / 0.04)), "{:.1} balls deep", p.deep / 0.04);
        let (t, v) = jet.expect("a jet");
        println!("{:.1} balls deep, jet of {v:.1} m/s after {:.0} ms", p.deep / 0.04, t * 1000.0);
        assert!((0.08..0.13).contains(&t), "{t}");
    }

    #[test]
    fn wood_floats_stone_goes_under() {
        let run = |heavy: f32| {
            let mut b = Block::new([0.0; 2], Vec3::new(0.4, 0.3, 0.3), heavy, 0.0);
            for _ in 0..60 * 120 {
                b.step(WET, (0.0, [0.0; 2]), 1.0 / 60.0);
            }
            b.middle()
        };
        let (wood, water, stone) = (run(420.0), run(1000.0), run(2600.0));
        println!("wood {wood:.2} water {water:.2} stone {stone:.2}");
        assert!((0.7..1.05).contains(&(wood / (0.6 * 420.0 / STANDS))), "{wood}");
        assert!((0.7..1.05).contains(&(water / (0.6 * 1000.0 / STANDS))), "{water}");
        assert!(stone > 0.9, "{stone}");
    }

    #[test]
    fn whoever_walks_in_stays_upright() {
        let mut m = Mired::new([0.0; 2], 0.0, 0.17, 1.0);
        m.speed[0] = 0.4;
        one(WET, 6.0, &mut m, |_, _| Effort::default());
        assert!(m.lie.abs() < 0.2 && m.down > 0.5, "lies {}, {} deep", m.lie, m.down);
        // and what lies past the end of the range has a pose too
        m.lie = -1.02;
        one(WET, 0.1, &mut m, |_, _| Effort::default());
        assert!(m.down.is_finite());
    }

    #[test]
    fn who_has_fought_gets_out_too_but_later() {
        let mut m = Mired::new([0.0; 2], 0.0, 0.0, 0.962);
        one(WET, 5.0, &mut m, |_, _| Effort::default());
        one(WET, 5.0, &mut m, |_, _| Effort { work: Work::Thrash, lie: 0.0 });
        println!("fought: {:.2} m", m.down);
        let mut flat = 0.0;
        while m.lie < 0.95 && flat < 90.0 {
            one(WET, 1.0, &mut m, |_, _| Effort { work: Work::Wriggle, lie: 1.0 });
            flat += 1.0;
            if flat % 5.0 == 0.0 { println!("{flat} s, {:.2} m, lies {:.2}, grip {:.2}", m.down, m.lie, m.grip()); }
        }
        assert!((8.0..50.0).contains(&flat), "flat after {flat} s, {:.2} m, lies {:.2}", m.down, m.lie);
    }
}
