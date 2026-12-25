// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Flocks and schools: who goes where. Nobody leads. Each one heeds the few
//! next to it, and a turn or a fright runs through the lot as it was measured.
//!
//! This only says how each should go ([`Flock::wish`]); [`super::air`] and
//! [`super::water`] move the bodies, and [`Flock::tell`] says where a body got to.
//!
//! Measured:
//! - A starling heeds its 6 to 7 nearest, however far they are; the nearest
//!   ones are beside it rather than ahead or behind. Nearest neighbours are
//!   0.68 to 1.51 m apart at 7 to 15 m/s (Ballerini 2008,
//!   doi 10.1073/pnas.0711437105).
//! - The flock is flat, 1 to 2.8 to 5.6, its thin side up; nobody comes nearer
//!   than a wing span, 0.38 m; it is denser at the rim; and all turn on circles
//!   of one size, so the shape does not turn with them (Ballerini 2008,
//!   doi 10.1016/j.anbehav.2008.02.004).
//! - A turn starts in one place and runs through the flock at 20 to 40 m/s
//!   without growing weaker, because birds have a turn of their own to carry
//!   (Attanasi 2014, doi 10.1038/nphys3035). That is `spin` here.
//! - Fish keep 1.5 to 2 lengths from the next one and hardly ever come nearer
//!   than one, mostly by speeding up and slowing down (Katz 2011,
//!   doi 10.1073/pnas.1107583108).
//! - A fright runs through anchovies at 7.45 m/s while they swim at 0.3
//!   (Gerlotto 2006, doi 10.1016/j.icesjms.2006.04.023).
//! - An ibis in a V flies one span behind the next and 0.75 of a span to its
//!   side, and its wing tips follow the same path through the air (Portugal
//!   2014, doi 10.1038/nature12939). See [`in_a_v`] and [`late`].
//!
//! Guesses: that fish copy each other's way a little (Katz saw none of it), how hard they push apart, how soon a turn dies away, how much
//! faster the frightened go, how many a fish
//! heeds, and the shape of a school.

use bevy_math::Vec3;

/// How one kind keeps together.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Way {
    /// From one to the next (m), on average.
    pub apart: f32,
    /// Nobody comes nearer (m).
    pub nearest: f32,
    /// How many of its neighbours each one heeds.
    pub heeds: usize,
    /// In its own time, and in fright (m/s).
    pub speed: [f32; 2],
    /// How fast a turn or a fright runs through them (m/s).
    pub news: f32,
    /// Whether each carries its turn on, as birds do.
    pub carries: bool,
    /// Room ahead and room above, against the room beside.
    pub room: [f32; 2],
    /// How thick, wide and long all of them are together.
    pub shape: [f32; 3],
    /// How much each goes its own way, against `push`.
    pub whim: f32,
    /// The hardest they turn or speed up in their own time, and in fright (m/s2).
    pub push: [f32; 2],
}

/// Starlings over their roost.
pub const STARLING: Way = Way {
    apart: 1.0,
    nearest: 0.38,
    heeds: 7,
    speed: [10.5, 14.0],
    news: 30.0,
    carries: true,
    room: [2.0, 1.0],
    shape: [1.0, 2.8, 5.6],
    whim: 0.12,
    push: [20.0, 20.0],
};

/// A school of fish `length` long that swims at `speed`.
#[must_use]
pub const fn school(length: f32, speed: f32) -> Way {
    Way {
        apart: 1.6 * length,
        nearest: length,
        heeds: 7,
        speed: [speed, 5.0 * speed],
        news: 7.45,
        carries: false,
        room: [1.15, 1.3],
        shape: [1.0, 1.7, 2.6],
        whim: 0.04,
        push: [3.0 * speed, 14.0 * speed],
    }
}

/// One of them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mate {
    pub at: Vec3,
    pub vel: Vec3,
    /// How it turns (rad/s about this axis), which it carries on by itself.
    pub spin: Vec3,
    /// How frightened it is, from 0 to 1.
    pub fright: f32,
    /// Seconds until the fright of another reaches it.
    hears: f32,
    /// A push of its own (m/s2) that comes and goes.
    whim: Vec3,
    here: bool,
}

/// Where they stay: a ball they turn back into, and the heights they keep to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Haunt {
    pub centre: Vec3,
    pub round: f32,
    /// Lowest and highest (m).
    pub between: [f32; 2],
}

/// Something they flee, once it is within `sees` (m) of them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hunter {
    pub at: Vec3,
    pub sees: f32,
}

/// Many of a kind, together.
#[derive(Clone, Debug)]
pub struct Flock {
    pub way: Way,
    pub mates: Vec<Mate>,
    /// The way it is long, on the level. It drifts, and does not turn with them.
    pub long: Vec3,
    heeded: Vec<Vec<u32>>,
    steps: u32,
    luck: u64,
}

/// Neighbours are looked for again after so many steps.
const LOOKS: u32 = 4;
/// The longest step (s): a turn runs from one to the next faster than a frame.
const STEP: f32 = 1.0 / 120.0;
/// Seconds after which a turn has died away.
const CARRIES: f32 = 2.5;
/// Seconds after which a fright has.
const CALMS: f32 = 1.2;
/// Seconds after which one wants something else.
const WHIMS: f32 = 0.7;
/// How much of its whim goes into a bird's turning.
const WHIRLS: f32 = 8.0;
/// Room each one has, in cubes of the way to the nearest. Loose
/// neighbours have more than a crystal (1.0) and less than chance gives (5.9).
const ROOM: f32 = 1.7;

impl Flock {
    /// `many` of them round `at`, on their way along `to`.
    #[must_use]
    pub fn new(way: Way, many: usize, at: Vec3, to: Vec3, luck: u64) -> Self {
        let to = to.normalize_or(Vec3::X);
        let mut f = Self { way, mates: Vec::with_capacity(many), long: to.with_y(0.0).any_orthonormal_vector().with_y(0.0).normalize_or(Vec3::X), heeded: vec![Vec::new(); many], steps: 0, luck: luck | 1 };
        let half = f.half(many);
        while f.mates.len() < many {
            let p = f.dice();
            if p.length() < 1.0 {
                let at = at + f.out(p * half);
                f.mates.push(Mate { at, vel: to * way.speed[0], spin: Vec3::ZERO, fright: 0.0, hears: f32::MAX, whim: Vec3::ZERO, here: true });
            }
        }
        f
    }

    /// Three numbers from -1 to 1.
    fn dice(&mut self) -> Vec3 {
        let mut one = || {
            self.luck ^= self.luck << 13;
            self.luck ^= self.luck >> 7;
            self.luck ^= self.luck << 17;
            (self.luck >> 40) as f32 / (1u32 << 23) as f32 - 1.0
        };
        Vec3::new(one(), one(), one())
    }

    /// Half of the length, height and width of `many` of them (x long, y up, z wide).
    fn half(&self, many: usize) -> Vec3 {
        let [thick, wide, long] = self.way.shape;
        let all = many as f32 * ROOM * self.way.apart.powi(3);
        let one = (all / (std::f32::consts::PI * 4.0 / 3.0 * thick * wide * long)).cbrt();
        one * Vec3::new(long, thick, wide)
    }

    /// From along the flock to the world, and back.
    fn out(&self, p: Vec3) -> Vec3 {
        self.long * p.x + Vec3::Y * p.y + self.long.cross(Vec3::Y) * p.z
    }

    fn within(&self, p: Vec3) -> Vec3 {
        Vec3::new(p.dot(self.long), p.y, p.dot(self.long.cross(Vec3::Y)))
    }

    /// The middle of them.
    #[must_use]
    pub fn middle(&self) -> Vec3 {
        let (sum, many) = self.mates.iter().filter(|m| m.here).fold((Vec3::ZERO, 0.0), |s, m| (s.0 + m.at, s.1 + 1.0f32));
        sum / many.max(1.0)
    }

    /// How much they go one way, from 0 to 1.
    #[must_use]
    pub fn order(&self) -> f32 {
        (self.mates.iter().map(|m| m.vel.normalize_or_zero()).sum::<Vec3>() / self.mates.len().max(1) as f32).length()
    }

    /// How the `k`th should go: which way, how fast (m/s).
    #[must_use]
    pub fn wish(&self, k: usize) -> Vec3 {
        self.mates[k].vel
    }

    /// Where the body of the `k`th got to, and whether it still belongs to
    /// them (one that was caught does not). Without this it goes as wished.
    pub fn tell(&mut self, k: usize, at: Vec3, here: bool) {
        self.mates[k].at = at;
        self.mates[k].here = here;
    }

    /// How frightened the `k`th is, from 0 to 1.
    #[must_use]
    pub fn fright(&self, k: usize) -> f32 {
        self.mates[k].fright
    }

    /// On by `dt`. `hunters` are what they flee.
    pub fn step(&mut self, dt: f32, haunt: &Haunt, hunters: &[Hunter]) {
        // only what birds carry on is that stiff
        let many = (dt / if self.way.carries { STEP } else { 2.0 * STEP } - 0.01).ceil().max(1.0);
        for _ in 0..many as u32 {
            self.once(dt / many, haunt, hunters);
        }
    }

    fn once(&mut self, dt: f32, haunt: &Haunt, hunters: &[Hunter]) {
        if self.mates.is_empty() {
            return;
        }
        if self.steps.is_multiple_of(LOOKS) {
            self.look();
        }
        self.steps += 1;
        let (way, half, middle) = (self.way, self.half(self.mates.len()), self.middle());
        self.long = (self.long + self.long.cross(Vec3::Y) * 0.02 * dt).normalize_or(Vec3::X);
        let was = self.mates.clone();
        for k in 0..was.len() {
            let me = was[k];
            let strong = way.push[0] + (way.push[1] - way.push[0]) * me.fright;
            let speed = me.vel.length().max(1e-3);
            let ahead = me.vel / speed;
            let heeded = &self.heeded[k];
            let count = heeded.len().max(1) as f32;
            // what the others do
            let (mut push, mut turn, mut same, mut far) = (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, 0.0);
            let mut hears = me.hears - dt;
            for &j in heeded {
                let it = was[j as usize];
                let to = it.at - me.at;
                let gap = to.length().max(1e-3);
                far += gap * gap / count;
                same += (it.vel - me.vel) / count;
                turn += it.vel.normalize_or_zero();
                // its room is long ahead and high above
                let (a, u) = (to.dot(ahead), to.y);
                let snug = (gap * gap + a * a * (way.room[0].powi(-2) - 1.0) + u * u * (way.room[1].powi(-2) - 1.0)).max(1e-6).sqrt();
                let room = 1.15 * way.apart;
                if snug < room {
                    push -= to / gap * (1.0 - snug / room);
                }
                if gap < way.nearest {
                    push -= to / gap * 4.0 * (1.0 - gap / way.nearest);
                }
                if it.fright > 0.6 && me.fright < 0.1 {
                    hears = hears.min(gap / way.news);
                }
            }
            push *= 0.5 * strong;
            // back in when it strays from the flock
            let p = self.within(me.at - middle);
            let out = (p / half).length();
            if out > 1.0 {
                push -= self.out(p / half).normalize_or_zero() * strong * (1.5 * (out - 1.0)).min(0.6);
            }
            // back when it leaves the haunt: only those who do, the rest follow them
            let home = haunt.centre - me.at;
            let off = home.with_y(0.0).length();
            let mut bend = Vec3::ZERO;
            if off > haunt.round && ahead.dot(home) < 0.5 * off {
                bend += home.with_y(0.0) / off;
            }
            let [low, high] = haunt.between;
            let reach = way.speed[0];
            bend.y += ((low - me.at.y) / reach + 0.5).clamp(0.0, 1.0) - ((me.at.y - high) / reach + 0.5).clamp(0.0, 1.0);
            // level flight costs least
            bend.y -= 0.6 * ahead.y;
            // away from a hunter
            let mut fright = me.fright * (-dt / CALMS).exp();
            for h in hunters {
                let from = me.at - h.at;
                let gap = from.length();
                if gap < h.sees {
                    fright = 1.0;
                    push += from / gap.max(0.1) * way.push[1] * (1.0 - gap / h.sees);
                }
            }
            if hears <= 0.0 {
                fright = fright.max(0.95 * was[k].fright.max(1.0));
                hears = f32::MAX;
            }
            let want = way.speed[0] + (way.speed[1] - way.speed[0]) * fright;
            push += ahead * (want - speed) * 1.5 + same * 2.0;
            let push = (push + me.whim).clamp_length_max(strong);
            let m = &mut self.mates[k];
            // a turn runs on: the stiffness that makes it go as fast as measured
            if way.carries {
                let stiff = 6.0 * way.news * way.news / (count * far.max(0.01));
                m.spin += dt * (ahead.cross(turn * stiff + bend * 6.0 + me.whim * WHIRLS) - m.spin / CARRIES);
                // a climb or a dive dies sooner than a turn on the level
                m.spin -= dt * 2.0 * (m.spin - Vec3::Y * m.spin.y);
                m.spin = (m.spin - ahead * m.spin.dot(ahead)).clamp_length_max(strong / speed);
            } else {
                m.spin = ahead.cross(bend) * 1.5;
            }
            m.vel += dt * (push + m.spin.cross(me.vel));
            m.vel = m.vel.clamp_length(0.5 * way.speed[0], 1.1 * way.speed[1]);
            m.at += dt * m.vel;
            (m.fright, m.hears) = (fright, hears);
        }
        let jog = way.whim * way.push[0] * (6.0 * dt / WHIMS).sqrt();
        for k in 0..self.mates.len() {
            let d = self.dice() * jog;
            let whim = &mut self.mates[k].whim;
            *whim += d - *whim * dt / WHIMS;
        }
    }

    /// Finds the nearest of each.
    fn look(&mut self) {
        let cell = 1.8 * self.way.apart;
        let place = |p: Vec3| (p / cell).floor().as_ivec3().to_array();
        let mut order: Vec<([i32; 3], u32)> = self.mates.iter().enumerate().filter(|(_, m)| m.here).map(|(k, m)| (place(m.at), k as u32)).collect();
        order.sort_unstable();
        self.heeded.resize(self.mates.len(), Vec::new());
        let mut near: Vec<(f32, u32)> = Vec::new();
        for (k, m) in self.mates.iter().enumerate() {
            near.clear();
            let [x, y, z] = place(m.at);
            // further out when nobody is near: they heed so many, not so far
            for r in [1, 3] {
                near.clear();
                for a in x - r..=x + r {
                    for b in y - r..=y + r {
                        let from = order.partition_point(|o| o.0 < [a, b, z - r]);
                        near.extend(order[from..].iter().take_while(|o| o.0 <= [a, b, z + r]).filter(|o| o.1 as usize != k).map(|o| (self.mates[o.1 as usize].at.distance_squared(m.at), o.1)));
                    }
                }
                if near.len() >= self.way.heeds {
                    break;
                }
            }
            near.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            self.heeded[k].clear();
            self.heeded[k].extend(near.iter().take(self.way.heeds).map(|n| n.1));
        }
    }
}

/// The place of the `n`th in a V or a line behind the first, in spans: to the
/// side, and behind. `both`: a V with two arms, else one line.
#[must_use]
pub fn in_a_v(n: usize, both: bool) -> [f32; 2] {
    let (row, side) = if both { (n.div_ceil(2), if n.is_multiple_of(2) { 1.0 } else { -1.0 }) } else { (n, 1.0) };
    [side * 0.753 * row as f32, row as f32]
}

/// How much of a beat a bird `behind` (m) is after the one ahead, so that its
/// wing tips take the same path through the air.
#[must_use]
pub fn late(behind: f32, speed: f32, beats: f32) -> f32 {
    (behind * beats / speed.max(0.1)).rem_euclid(1.0)
}

#[cfg(test)]
mod tests;
