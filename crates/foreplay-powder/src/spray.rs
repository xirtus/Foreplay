// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Snow in the air. What the skis throw up breaks into lumps, crumbs and dust. Lumps fly like thrown
//! snowballs. Dust would stop within a hand's breadth in still air, but there is so much of it that it
//! takes the air along: [`Air`] is that wind, which goes on, spreads and dies down, and carries the cloud.
//!
//! How much is lump and how much is dust follows from the snow: [`Stuff::snow`] has the measured size law
//! and strength for its density and cold. The big pieces are [`Lump`]s, which bounce off each other, roll
//! down the hill and stay lying ([`Pile`]).

use crate::ski::Skier;
use foreplay_lattice::pile::{Habit, Pile, Plane, Stone};
use foreplay_lattice::shatter::Stuff;
use foreplay_lattice::util::{V3, v3};
use foreplay_motion::tumble::Hit;
use foreplay_snow::cover::Fall;
use bevy_math::{Quat, Vec3};
use crate::cells::{Cells, Marks};

/// Density of a lump of fresh snow that has been thrown, and of the bits that dust is made of, kg/m3.
pub const LUMP: f32 = 120.0;
/// Smaller than this it is dust: seen as a cloud, not one by one.
pub const DUST: f32 = 0.0025;

/// From this size on, in metres, a piece is a [`Lump`].
pub const ROLLS: f32 = 0.012;
/// Crystals of fallen snow and bits of them, metres: finer than the smallest it does not break.
const GRAIN: (f32, f32) = (0.0003, 0.0012);

/// A big piece, with a shape and a place of its own for as long as it exists.
#[derive(Clone, Copy, Debug)]
pub struct Lump {
    /// Always the same number: its shape comes from it.
    pub id: u32,
    pub at: Vec3,
    pub velocity: Vec3,
    pub turn: Quat,
    /// Metres across, and kg/m3.
    pub size: f32,
    pub rho: f32,
    spin: Vec3,
    still: f32,
}

impl Lump {
    #[must_use]
    pub fn mass(&self) -> f32 {
        self.rho * std::f32::consts::FRAC_PI_6 * self.size.powi(3)
    }

    /// Snow that has been packed comes apart in slabs, fresh snow in balls: how thick it is for its width.
    #[must_use]
    pub fn thick(&self) -> f32 {
        1.0 - 0.45 * ((self.rho - 180.0) / 150.0).clamp(0.0, 1.0)
    }
}

/// What a blow makes of snow.
struct Break {
    stuff: Stuff,
    rho: f32,
    hard: f32,
    /// kg that break off at once.
    kg: f32,
}

impl Break {
    /// Snow of a density, hit at a speed, in blocks of about `wide` metres. It needs as much pressure as it is
    /// strong; the snow's own inertia gives rho v2.
    fn new(rho: f32, celsius: f32, fast: f32, wide: f32) -> Self {
        let stuff = Stuff::snow(rho, celsius, 0.0);
        Self { stuff, rho, hard: fast * (rho / stuff.strength.max(1.0)).sqrt(), kg: rho * wide.powi(3) }
    }

    /// Metres across, of a piece picked by weight, and what it weighs.
    fn piece(&self, u: f32, other: f32) -> (f32, f32) {
        let kg = self.kg * self.stuff.pick(self.hard, u);
        let size = (kg / (self.rho * std::f32::consts::FRAC_PI_6)).cbrt();
        if size < GRAIN.1 {
            let size = GRAIN.0 * (GRAIN.1 / GRAIN.0).powf(other);
            return (size, LUMP * std::f32::consts::FRAC_PI_6 * size.powi(3));
        }
        (size, kg)
    }
}

/// A crumb, or a puff of many smaller bits of one size.
#[derive(Clone, Copy, Debug)]
pub struct Clump {
    pub at: Vec3,
    pub velocity: Vec3,
    /// Metres across, each bit of it.
    pub size: f32,
    /// kg, all together.
    pub mass: f32,
}

impl Clump {
    /// How much light it stops, as the shadow of all its bits, m2.
    #[must_use]
    pub fn shadow(&self) -> f32 {
        1.5 * self.mass / (LUMP * self.size)
    }
}

/// The air that the snow moves, in cells.
#[derive(Clone, Debug, Default)]
pub struct Air {
    cells: Cells<[i32; 3], Vec3>,
}

impl Air {
    pub const CELL: f32 = 0.25;
    const RHO: f32 = 1.1;

    fn cell(p: Vec3) -> [i32; 3] {
        (p / Self::CELL).floor().as_ivec3().to_array()
    }

    #[must_use]
    pub fn at(&self, p: Vec3) -> Vec3 {
        self.around(p, |_| 1.0)
    }

    /// Between the cells around a place, each as it weighs: dust in a jet goes with the jet, not with the
    /// still air beside it.
    fn around(&self, p: Vec3, weighs: impl Fn([i32; 3]) -> f32) -> Vec3 {
        let q = p / Self::CELL - 0.5;
        let f = q.floor();
        let (i, w) = (f.as_ivec3(), q - f);
        let (mut sum, mut all) = (Vec3::ZERO, 0.0);
        for k in 0..8 {
            let o = bevy_math::IVec3::new(k & 1, k >> 1 & 1, k >> 2);
            let share = Vec3::select(o.cmpeq(bevy_math::IVec3::ONE), w, 1.0 - w).element_product();
            let cell = (i + o).to_array();
            let share = share * weighs(cell);
            all += share;
            if let Some(v) = self.cells.get(&cell) {
                sum += *v * share;
            }
        }
        sum / all.max(1e-9)
    }

    /// What the snow in each cell weighs (kg) and carries (kg m/s) becomes one with the air there. A cell
    /// of air weighs 17 g; full of dust it is ten times as heavy, goes on as far and falls as fast.
    fn load(&mut self, dt: f32, snow: &Cells<[i32; 3], (f32, Vec3)>) {
        let own = Self::RHO * Self::CELL.powi(3);
        for (c, (kg, p)) in snow {
            let v = self.cells.entry(*c).or_default();
            *v = (*v * own + *p) / (own + kg) - Vec3::Y * (9.81 * dt * kg / (own + kg));
        }
    }

    /// The air goes on where it was going, drags its neighbours along and tires.
    fn step(&mut self, dt: f32, snow: &Cells<[i32; 3], (f32, Vec3)>) {
        let own = Self::RHO * Self::CELL.powi(3);
        let was = std::mem::take(self);
        let mut to: Cells<[i32; 3], Vec3> = Cells::default();
        let near = |c: [i32; 3]| (0..3).flat_map(move |a| [-1, 1].map(|d| { let mut n = c; n[a] += d; n }));
        let all: Marks<[i32; 3]> = was.cells.keys().flat_map(|c| near(*c).chain([*c])).collect();
        let next = |c: [i32; 3]| {
            let p = (Vec3::from(c.map(|i| i as f32)) + 0.5) * Self::CELL;
            let here = was.at(p);
            let v = was.at(p - here * dt);
            let round = near(c).map(|n| was.cells.get(&n).copied().unwrap_or_default()).sum::<Vec3>() / 6.0;
            // Eddies mix over a tenth of a cell's width times the speed there.
            let light = own / (own + snow.get(&c).map_or(0.0, |s| s.0));
            let mix = (0.6 * (here.length() + round.length()) * dt / Self::CELL).min(0.5) * light;
            let v = v.lerp(round, mix) * (1.0 - 0.7 * light * dt);
            (v.length_squared() > 0.0025).then_some((c, v))
        };
        let all: Vec<[i32; 3]> = all.into_iter().collect();
        // Every cell by itself, so a big cloud is shared out.
        let hands = if all.len() < 8000 { 1 } else { std::thread::available_parallelism().map_or(1, usize::from).min(8) };
        if hands == 1 {
            to.extend(all.into_iter().filter_map(next));
        } else {
            let parts = std::thread::scope(|on| {
                let parts: Vec<_> = all.chunks(all.len().div_ceil(hands)).map(|part| on.spawn(move || part.iter().filter_map(|c| next(*c)).collect::<Vec<_>>())).collect();
                parts.into_iter().map(|p| p.join().expect("air")).collect::<Vec<_>>()
            });
            to.extend(parts.into_iter().flatten());
        }
        self.cells = to;
    }
}

/// A part of somebody that flying snow goes round: a round bar between two places.
#[derive(Clone, Copy, Debug)]
pub struct Limb {
    pub ends: [Vec3; 2],
    pub thick: f32,
    pub velocity: Vec3,
}

impl Limb {
    /// Where on its middle line it is nearest to a place.
    fn near(&self, p: Vec3) -> Vec3 {
        let way = self.ends[1] - self.ends[0];
        self.ends[0] + way * ((p - self.ends[0]).dot(way) / way.length_squared().max(1e-9)).clamp(0.0, 1.0)
    }
}

/// Snow that a part of the body has just cut out of its way.
#[derive(Clone, Copy, Debug)]
pub struct Cut {
    pub at: Vec3,
    pub velocity: Vec3,
    pub kg: f32,
    pub rho: f32,
    pub wide: f32,
}

#[derive(Debug)]
pub struct Spray {
    /// Whom the snow goes round. Set it before each step.
    pub limbs: Vec<Limb>,
    pub clumps: Vec<Clump>,
    /// Those that fly, roll or lie there, and how many at most; the longest lying go back into the snow.
    pub lumps: Vec<Lump>,
    pub heap: usize,
    pile: Pile,
    made: u32,
    /// How cold the snow is, degrees: the colder, the more of it is powder.
    pub celsius: f32,
    pub air: Air,
    /// No more than this many at once.
    pub most: usize,
    /// Moves the air, m/s.
    pub wind: Vec3,
    dice: u32,
}

impl Spray {
    #[must_use]
    pub fn new(most: usize) -> Self {
        // Rough lumps lie on slopes on which balls would roll on, 24 degrees: by eye from film.
        let pile = Pile::new(Habit { roll: 0.45, dull: 0.9, ..Habit::default() });
        Self { limbs: vec![], clumps: vec![], lumps: vec![], heap: 1200, pile, made: 0, celsius: -8.0, air: Air::default(), most, wind: Vec3::ZERO, dice: 1 }
    }

    fn roll(&mut self) -> f32 {
        self.dice = self.dice.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        f32::from(((self.dice >> 12) ^ self.dice) as u16) / 65535.0
    }

    /// One piece, or a puff of `per` kg of pieces so small.
    fn add(&mut self, snow: &Break, per: f32, at: Vec3, velocity: Vec3) {
        let r: [f32; 6] = std::array::from_fn(|_| self.roll());
        let (size, own) = snow.piece(r[0], r[1]);
        // One piece may weigh more than a puff; then there are as many fewer of them.
        if own > per && r[2] > per / own {
            return;
        }
        if size < ROLLS || self.lumps.len() >= self.heap + self.heap / 4 {
            self.clumps.push(Clump { at, velocity, size, mass: own.max(per) });
            return;
        }
        // The rest of its puff are pieces as big, which fly along.
        let rest = per - own;
        if rest >= own || rest > 0.0 && self.roll() < rest / own {
            self.clumps.push(Clump { at, velocity, size, mass: rest.max(own) });
        }
        self.made += 1;
        let spin = (Vec3::new(r[3], r[4], r[5]) - 0.5) * (velocity.length() / size).min(30.0);
        let turn = Quat::from_scaled_axis((Vec3::new(r[4], r[5], r[3]) - 0.5) * 6.0);
        self.lumps.push(Lump { id: self.made, at, velocity, turn, size, rho: snow.rho, spin, still: 0.0 });
    }

    /// What a skier has just thrown up, in puffs of about `per` kg.
    pub fn throw(&mut self, s: &Skier, per: f32) {
        let (kg, way) = s.spray;
        let n = (kg / per).ceil().min((self.most - self.clumps.len().min(self.most)) as f32) as usize;
        let (ahead, left) = s.axes();
        let foot = s.feet() + Vec3::Y * (0.8 * s.sunk);
        let per = kg / n.max(1) as f32;
        // No block is thicker than what the skis go through; on hard snow the edges chip it off.
        let snow = Break::new(s.snow, self.celsius, s.speed(), 0.02 + 0.8 * s.sunk);
        for _ in 0..n {
            let r: [f32; 8] = std::array::from_fn(|_| self.roll());
            // Where legs and skis go through the snow: by the boots, less toward the tips.
            let along = (0.55 * (r[0] + r[1]) - 0.25) * 0.5 * s.skis.length;
            let at = foot + ahead * along + left * (0.55 * (r[2] - 0.5)) + Vec3::Y * (0.10 * r[3]);
            let out = left * (at - foot).dot(left) * 5.0;
            let loose = Vec3::new(r[5] - 0.5, r[6] - 0.4, r[7] - 0.5) * (0.4 * way.length());
            self.add(&snow, per, at, way * (0.55 + 0.6 * r[6]) + out + loose);
        }
    }

    /// What bursts out all round when a skier comes down into deep snow, in puffs of about `per` kg.
    pub fn splash(&mut self, s: &Skier, per: f32, ground: impl Fn(f32, f32) -> f32) {
        let (kg, fast) = s.burst;
        let n = (kg / per).ceil().min((self.most - self.clumps.len().min(self.most)) as f32) as usize;
        let (ahead, left) = s.axes();
        let feet = s.feet();
        let per = kg / n.max(1) as f32;
        // The rim breaks off in blocks about as wide as the hole.
        let snow = Break::new(s.snow, self.celsius, fast, 0.45);
        for _ in 0..n {
            let r: [f32; 5] = std::array::from_fn(|_| self.roll());
            let (sin, cos) = (std::f32::consts::TAU * r[0]).sin_cos();
            // Round the outline of the skis, up over the rim, steeper near them.
            let out = (ahead * (0.45 * cos) + left * sin).normalize_or(left);
            let from = feet + ahead * (0.42 * s.skis.length * cos) + left * (0.26 * sin) + out * (0.10 * r[1]);
            let at = from.with_y(ground(from.x, from.z).max(feet.y) + 0.05 * r[2]);
            let steep = 0.5 + 0.75 * r[3];
            let way = (out * steep.cos() + Vec3::Y * steep.sin()) * (fast * (0.35 + 0.75 * r[4] * r[4]));
            self.add(&snow, per, at, way + s.velocity.with_y(0.0) * 0.4);
        }
    }

    /// What a tumbling body throws up out of snow of a density, in puffs of about `per` kg.
    pub fn plough(&mut self, dt: f32, hits: &[Hit], rho: f32, per: f32) {
        for h in hits {
            // By eye: a fifth of what it shoves aside flies, the rest is packed.
            let kg = 0.2 * h.shoves * dt;
            let fast = h.velocity.length();
            if fast < 0.8 {
                continue;
            }
            let n = (kg / per + self.roll()) as usize;
            let snow = Break::new(rho, self.celsius, fast, 2.0 * h.wide);
            for _ in 0..n.min(self.most - self.clumps.len().min(self.most)) {
                let r: [f32; 5] = std::array::from_fn(|_| self.roll());
                let any = Vec3::new(r[0] - 0.5, r[1], r[2] - 0.5);
                let at = h.at + Vec3::new(r[0] - 0.5, 0.0, r[2] - 0.5) * (3.0 * h.wide) + Vec3::Y * (2.0 * h.wide + 0.05 * r[3]);
                self.add(&snow, per, at, h.velocity.with_y(0.0) * (0.35 + 0.5 * r[4]) + any * (0.7 * fast));
            }
        }
    }

    /// What legs and hips throw up as they go through snow that lay there, in puffs of about `per` kg.
    pub fn wade(&mut self, cuts: &[Cut], per: f32) {
        for c in cuts {
            let fast = c.velocity.length();
            let n = (c.kg / per + self.roll()) as usize;
            // It goes up along with them, so it is not hit at their full speed; how much less is by eye off film,
            // where many pieces are as big as a thumb.
            let snow = Break::new(c.rho, self.celsius, 0.4 * fast, 1.5 * c.wide);
            let left = Vec3::Y.cross(c.velocity).normalize_or(Vec3::X);
            for _ in 0..n.min(self.most - self.clumps.len().min(self.most)) {
                let r: [f32; 6] = std::array::from_fn(|_| self.roll());
                let aside = r[0] + r[1] - 1.0;
                let at = c.at + left * (aside * 1.4 * c.wide) + Vec3::Y * (0.06 * r[2]) + c.velocity * (r[3] / 60.0);
                // It cannot go down nor through them, so it goes along with them, up, and out to the sides: 4 m/s up
                // at about 9 m/s, by eye off film.
                let way = c.velocity * (0.55 + 0.45 * r[4]) + left * (aside * 0.35 * fast) + Vec3::Y * ((0.20 + 0.40 * r[5]) * fast);
                self.add(&snow, per, at, way);
            }
        }
    }

    /// Snow that has lost its hold, as [`foreplay_snow::cover::Cover`] tells it, begins to fall, in puffs of about `per` kg.
    pub fn pour(&mut self, falls: &[Fall], per: f32) {
        for f in falls {
            // It is weak, or it would not have come down: hit as hard as snow that falls on snow from a metre.
            let snow = Break::new(f.rho, self.celsius, 4.4, 0.35);
            let n = (f.kg / per + self.roll()) as usize;
            for _ in 0..n.min(self.most - self.clumps.len().min(self.most)) {
                let r: [f32; 4] = std::array::from_fn(|_| self.roll());
                let at = Vec3::new(f.x + 0.06 * (r[0] - 0.5), f.from.max(f.to - 2.5) + (f.to - f.from).min(2.5) * r[1], f.z + 0.06 * (r[2] - 0.5));
                let way = Vec3::new(r[2] - 0.5, -r[3], r[0] - 0.5) * 0.5;
                self.add(&snow, f.kg / n.max(1) as f32, at, way);
            }
        }
    }

    /// Snow that would be inside somebody slides along them instead.
    fn round(limbs: &[Limb], at: &mut Vec3, velocity: &mut Vec3, dt: f32, big: f32) {
        for l in limbs {
            // Where it went past them in this step.
            let off = (*velocity - l.velocity) * dt;
            for part in [0.5, 0.0] {
                let p = *at - off * part;
                let d = p - l.near(p);
                let reach = l.thick + big;
                if d.length_squared() >= reach * reach {
                    continue;
                }
                let n = d.normalize_or(-off.normalize_or(Vec3::Y));
                *at = p + n * (reach - d.length());
                let v = *velocity - l.velocity;
                let into = v.dot(n).min(0.0);
                // It hardly bounces, and cloth holds on to it a little.
                *velocity = l.velocity + (v - n * (1.1 * into)) * 0.92;
                break;
            }
        }
    }

    /// `dt` seconds on; `ground` is how high the snow lies. Gives back what has landed.
    pub fn step(&mut self, dt: f32, ground: impl Fn(f32, f32) -> f32) -> Vec<Clump> {
        self.step_among(dt, |p| ground(p.x, p.z), false)
    }

    /// The same where there are rock walls and hollows: `ground` is the height of what lies under a place. Something that
    /// flies into a step higher than half a metre hits a wall there, and falls on; and nothing comes to rest beside such a step.
    pub fn step_among(&mut self, dt: f32, ground: impl Fn(Vec3) -> f32, walls: bool) -> Vec<Clump> {
        const WALL: f32 = 0.5;
        let mut down = vec![];
        let mut clumps = std::mem::take(&mut self.clumps);
        // The drag of a rough ball, and Stokes' for the finest: how much of its own way a bit loses in this step.
        let drag = |c: &Clump, off: Vec3| 0.75 * 1.29 / (LUMP * c.size) * off.length() + 18.0 * 1.7e-5 / (LUMP * c.size * c.size);
        let mut snow: Cells<[i32; 3], (f32, Vec3)> = Cells::default();
        for c in &clumps {
            let off = c.velocity - self.wind - self.air.at(c.at);
            let k = drag(c, off) * dt;
            let kg = c.mass * k / (1.0 + k);
            let s = snow.entry(Air::cell(c.at)).or_default();
            *s = (s.0 + kg, s.1 + (c.velocity - self.wind) * kg);
        }
        self.air.load(dt, &snow);
        // Whoever goes through the air takes some of it along.
        for l in &self.limbs {
            let n = ((l.ends[1] - l.ends[0]).length() / (0.6 * Air::CELL)).ceil().max(1.0) as usize;
            for k in 0..=n {
                let share = (2.0 * l.thick / Air::CELL).min(1.0) * (1.0 - (-30.0 * dt).exp());
                let v = self.air.cells.entry(Air::cell(l.ends[0].lerp(l.ends[1], k as f32 / n as f32))).or_default();
                *v = v.lerp(l.velocity, share);
            }
        }
        // Only what is near somebody can meet them.
        let limbs = std::mem::take(&mut self.limbs);
        let (lo, hi) = limbs.iter().flat_map(|l| l.ends).fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(p - 0.4), b.max(p + 0.4)));
        let own = Air::RHO * Air::CELL.powi(3);
        clumps.retain_mut(|c| {
            let air = self.wind + self.air.around(c.at, |i| own + snow.get(&i).map_or(0.0, |s| s.0));
            // Eddies smaller than a cell.
            let stir = Vec3::new(self.roll() - 0.5, self.roll() - 0.5, self.roll() - 0.5) * (1.2 * (air - self.wind).length());
            let off = c.velocity - air - stir;
            c.velocity = air + stir + (off - Vec3::Y * (9.81 * dt)) / (1.0 + drag(c, off) * dt);
            c.at += c.velocity * dt;
            if c.at.cmpge(lo).all() && c.at.cmple(hi).all() {
                Self::round(&limbs, &mut c.at, &mut c.velocity, dt, 0.0);
            }
            let high = ground(c.at);
            let mut up = c.at.y > high;
            if walls && high - c.at.y > WALL {
                let flat = c.velocity.with_y(0.0);
                c.at -= flat * dt;
                c.velocity -= flat * 1.15;
                up = c.at.y > ground(c.at);
            }
            if walls && !up {
                // Nothing lies on a wall: it goes over the edge and on down.
                let (way, low) = [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z].map(|w| (w, ground(c.at + w * 0.12))).into_iter().min_by(|a, b| a.1.total_cmp(&b.1)).expect("four");
                if low < c.at.y - WALL {
                    c.at += way * 0.12;
                    c.velocity = Vec3::new(0.0, 0.3 * c.velocity.y, 0.0) + way * 0.4;
                    up = true;
                }
            }
            if !up {
                down.push(*c);
            }
            up
        });
        self.clumps = clumps;
        self.air.step(dt, &snow);
        self.roll_on(dt, ground, &mut down);
        for l in &mut self.lumps {
            if l.at.cmpge(lo).all() && l.at.cmple(hi).all() {
                Self::round(&limbs, &mut l.at, &mut l.velocity, dt, 0.4 * l.size);
            }
        }
        down
    }

    /// The lumps fly, meet the snow and each other, roll and come to rest.
    fn roll_on(&mut self, dt: f32, ground: impl Fn(Vec3) -> f32, down: &mut Vec<Clump>) {
        let (to, back) = (|p: Vec3| v3(p.x, p.y, p.z), |p: V3| Vec3::new(p.x, p.y, p.z));
        // The oldest are first. Those that lie go back into the snow when there are too many.
        let mut over = self.lumps.len().saturating_sub(self.heap);
        let doze = self.pile.habit.doze;
        self.lumps.retain(|l| {
            let gone = over > 0 && l.still >= doze;
            if gone {
                over -= 1;
                down.push(Clump { at: l.at, velocity: Vec3::ZERO, size: l.size, mass: l.mass() });
            }
            !gone
        });
        let mut stones: Vec<Stone> = self
            .lumps
            .iter()
            .map(|l| {
                let off = l.velocity - self.wind - self.air.at(l.at);
                let slow = 1.0 / (1.0 + 0.75 * 1.29 / (l.rho * l.size) * off.length() * dt);
                let v = if l.still >= doze { l.velocity } else { l.velocity - off * (1.0 - slow) };
                Stone { id: l.id, x: to(l.at), v: to(v), w: to(l.spin), r: 0.5 * l.size * l.thick().sqrt(), kg: l.mass(), still: l.still, ..Stone::default() }
            })
            .collect();
        self.pile.step(&mut stones, dt, |s, reach, out| {
            // It lies a little way in the snow.
            let high = |x: f32, z: f32| ground(Vec3::new(x, s.x.y, z)) - 0.3 * s.r;
            let here = high(s.x.x, s.x.z);
            if s.x.y - here > 3.0 * reach {
                return;
            }
            const D: f32 = 0.04;
            let n = Vec3::new(high(s.x.x - D, s.x.z) - high(s.x.x + D, s.x.z), 2.0 * D, high(s.x.x, s.x.z - D) - high(s.x.x, s.x.z + D)).normalize();
            let at = v3(s.x.x, here, s.x.z);
            if (s.x - at).dot(to(n)) < reach {
                out.push(Plane { key: 0, n: to(n), at, v: V3::default() });
            }
        });
        for (l, s) in self.lumps.iter_mut().zip(&stones) {
            (l.at, l.velocity, l.spin, l.still) = (back(s.x), back(s.v), back(s.w), s.still);
            l.turn = (Quat::from_scaled_axis(l.spin * dt) * l.turn).normalize();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fist of snow falls like a stone at first, dust floats down at walking pace or less.
    #[test]
    fn dust_hangs_and_lumps_fall() {
        let fall = |size: f32| {
            let mut s = Spray::new(4);
            s.clumps.push(Clump { at: Vec3::Y * 2.0, velocity: Vec3::ZERO, size, mass: 0.0 });
            let mut t = 0.0;
            while !s.clumps.is_empty() && t < 60.0 {
                s.step(1.0 / 60.0, |_, _| 0.0);
                t += 1.0 / 60.0;
            }
            t
        };
        let (lump, dust) = (fall(0.05), fall(0.0005));
        println!("{lump:.2} s, {dust:.2} s");
        assert!((0.6..0.8).contains(&lump) && dust > 1.5);
    }

    /// The same turn throws up powder with a few crumbs in cold fresh snow, and chunks on a packed piste.
    /// Nothing is lost on the way.
    #[test]
    fn snow_breaks_by_its_density() {
        let lumps = |rho: f32, wide: f32| {
            let snow = Break::new(rho, -8.0, 9.0, wide);
            let mut s = Spray::new(1_000_000);
            s.heap = 100_000;
            for _ in 0..200_000 {
                s.add(&snow, 0.0003, Vec3::ZERO, Vec3::ZERO);
            }
            let small: f32 = s.clumps.iter().map(|c| c.mass).sum();
            let big: f32 = s.lumps.iter().map(Lump::mass).sum();
            let most = s.lumps.iter().map(|l| l.size).fold(0.0, f32::max);
            println!("{rho} kg/m3: {:.2} of it in lumps, up to {:.3} m; {:.1} of 60 kg", big / (big + small), most, big + small);
            assert!((big + small - 60.0).abs() < 6.0);
            (big / (big + small), most)
        };
        let (powder, piste) = (lumps(90.0, 0.25), lumps(350.0, 0.05));
        assert!(powder.0 < 0.3 && piste.0 > 0.5, "{powder:?} {piste:?}");
        assert!(piste.1 < 0.07);
    }

    /// Lumps roll down a steep hill, and lie still on a gentle one.
    #[test]
    fn lumps_roll_and_come_to_rest() {
        let far = |slope: f32| {
            let mut s = Spray::new(10);
            let snow = Break::new(330.0, -8.0, 3.0, 0.08);
            for i in 0..4000 {
                s.add(&snow, 0.0003, Vec3::new(0.02 * (i % 40) as f32, 0.3, 0.0), Vec3::Z);
            }
            let n = s.lumps.len();
            for _ in 0..240 {
                s.step(1.0 / 60.0, |_, z| -slope * z);
            }
            let still = s.lumps.iter().filter(|l| l.velocity.length() < 0.03).count();
            let z = s.lumps.iter().map(|l| l.at.z).sum::<f32>() / n as f32;
            println!("slope {slope}: {n} lumps went {z:.2} m, {still} lie still");
            assert!(s.lumps.iter().all(|l| l.at.y > -slope * l.at.z - 0.05));
            (z, still as f32 / n as f32)
        };
        let (gentle, steep) = (far(0.2), far(0.7));
        assert!(gentle.1 > 0.95 && steep.0 > 3.0 * gentle.0, "{gentle:?} {steep:?}");
    }

    /// One puff of dust stops at once; a whole shovel of it goes metres, for it takes the air along.
    #[test]
    fn much_snow_takes_the_air_along() {
        let far = |kg: f32| {
            let mut s = Spray::new(4000);
            for i in 0..2000 {
                let r = |k: i32| ((i * k) % 101) as f32 / 101.0 - 0.5;
                let at = Vec3::new(r(37), 3.0 + r(53), r(71)) * Vec3::new(0.4, 1.0, 0.4);
                s.clumps.push(Clump { at, velocity: Vec3::X * 8.0, size: 0.0005, mass: kg / 2000.0 });
            }
            for _ in 0..30 {
                s.step(1.0 / 60.0, |_, _| 0.0);
            }
            s.clumps.iter().map(|c| c.at.x).sum::<f32>() / s.clumps.len() as f32
        };
        let (puff, shovel) = (far(0.0005), far(0.5));
        println!("{puff:.2} m, {shovel:.2} m");
        assert!(puff < 0.6 && shovel > 2.0 * puff);
    }
}
