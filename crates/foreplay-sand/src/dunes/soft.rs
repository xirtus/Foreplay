// SPDX-License-Identifier: MPL-2.0
//! Where sand carries you and where it swallows you, and someone who has to walk over it.
//!
//! Wind packs the windward flank of a dune hard enough to cycle on. The grains that rain down in
//! the still air behind the crest, or have just slid down the slip face, lie loose, full of air: a
//! foot goes in to the ankle, the knee or, where the loose bed is deep, the hips. Nothing here is
//! painted on: [`Dunes::bed`] reads it from the still pockets and the slides of the solver, so the
//! firm ways move as the dunes do.
//!
//! Sand pushes back harder the deeper something stands in it, in proportion to depth and to the
//! area that presses. That alone gives the depths: a foot on packed sand stops after 2 cm, and even
//! in the loosest bed the hips carry the weight, so nobody goes under.

use super::{Blow, Dunes, bands, ripples::noise};

/// Push of packed and of the loosest sand on something in it, Pa for each metre of depth.
const PACKED: f32 = 1.6e6;
const LOOSE: f32 = 2.0e4;
/// Sole of one shoe, and the hips, m2.
const SOLE: f32 = 0.025;
const HIPS: f32 = 0.09;
/// Height of the hips, metres.
const LEG: f32 = 0.86;
const WEIGHT: f32 = 75.0 * 9.81;

/// The top of the sand at one place.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Bed {
    /// 0 packed by the wind, 1 as loose as sand gets.
    pub loose: f32,
    /// How deep the loose part goes, metres. Packed sand lies under it.
    pub deep: f32,
}

impl Bed {
    /// Force on someone standing `down` metres deep on one leg, N.
    pub fn holds(&self, down: f32) -> f32 {
        let k = PACKED * (LOOSE / PACKED).powf(self.loose);
        let under = (down - self.deep).max(0.0);
        SOLE * (k * down + PACKED * under) + HIPS * k * (down - LEG).max(0.0) * 6.0
    }

    /// Push of the sand on one foot of `area` m2 that goes down in it, N. For a walk that works its
    /// feet out for itself; a camel's pad is about 0.03 m2, twice that when it spreads.
    pub fn bears(&self, down: f32, area: f32) -> f32 {
        let k = PACKED * (LOOSE / PACKED).powf(self.loose);
        area * (k * down.max(0.0) + PACKED * (down - self.deep).max(0.0))
    }

    /// How deep one foot goes under `load` N, metres.
    pub fn sinks(&self, load: f32, area: f32) -> f32 {
        let k = PACKED * (LOOSE / PACKED).powf(self.loose);
        let p = load.max(0.0) / area.max(1e-4);
        if p <= k * self.deep { p / k } else { (p + PACKED * self.deep) / (k + PACKED) }
    }

    /// Pull it takes to get a foot out from `down` metres deep, N: the cone of sand that has to
    /// come up with it, and its rubbing on a leg about as wide as the foot. Dry sand does not suck.
    pub fn grips(&self, down: f32, area: f32) -> f32 {
        let (d, r) = (down.max(0.0), (area / std::f32::consts::PI).sqrt());
        let dense = 1650.0 - 250.0 * self.loose;
        let open = 0.36 * (1.0 - 0.6 * self.loose);
        let wide = r + d * open;
        let cone = std::f32::consts::PI * d / 3.0 * (r * r + r * wide + wide * wide);
        dense * 9.81 * (cone + 0.5 * 0.45 * 0.6 * d * d * std::f32::consts::TAU * r)
    }

    /// How deep someone ends up who stays, metres.
    pub fn rest(&self) -> f32 {
        let (mut lo, mut hi) = (0.0, 2.0);
        for _ in 0..24 {
            let m = (lo + hi) * 0.5;
            if self.holds(m) < WEIGHT { lo = m } else { hi = m }
        }
        lo
    }
}

fn ease(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Soft lumps between 0 and 1, about one unit wide.
fn lumps(x: f32, z: f32) -> f32 {
    let (i, j) = (x.floor(), z.floor());
    let (a, b) = (ease(x - i), ease(z - j));
    let at = |di: i32, dj: i32| noise(((i as i32 + di) as u32).wrapping_mul(0x9e37_79b9) ^ ((j as i32 + dj) as u32).wrapping_mul(0x85eb_ca6b));
    (at(0, 0) * (1.0 - a) + at(1, 0) * a) * (1.0 - b) + (at(0, 1) * (1.0 - a) + at(1, 1) * a) * b
}

impl Dunes {
    /// How the sand lies at a point. Wants a field that the wind has blown over.
    pub fn bed(&self, x: f32, z: f32) -> Bed {
        // rained down behind a crest, or slid a moment ago
        let still = self.sample(x, z, |i| self.pocket[i] - self.ground(i));
        let slid = self.sample(x, z, |i| self.slid[i]);
        let fresh = ease((still / self.cell - 0.10) / 0.9).max(ease(slid / (0.25 * self.cell)));
        // it does not lie evenly: firm backs run through the loose bed, a few metres apart
        let patch = 0.65 * lumps(x / 7.0, z / 7.0) + 0.35 * lumps(x / 2.3 + 40.0, z / 2.3);
        let loose = fresh * ease((patch - 0.24) / 0.42) * if slid < 0.0 { 1.0 + slid.max(-1.0) } else { 1.0 };
        let sand = self.sample(x, z, |i| self.sand[i]);
        Bed { loose, deep: (loose * 1.5).min(sand) }
    }

    /// The way to go on, radians from +X towards +Z: along the rim that carries, without turning
    /// back. For someone who walks by themselves; a player finds it by eye.
    pub fn firm_way(&self, at: [f32; 2], facing: f32) -> f32 {
        let here = self.height(at[0], at[1]);
        let cost = |turn: f32| {
            let (s, c) = (facing + turn).sin_cos();
            (1..=8).fold(turn.abs() * 0.9, |sum, k| {
                let r = k as f32 * 1.1;
                let (x, z) = (at[0] + c * r, at[1] + s * r);
                // sinking is worst, going down off the rim is bad, climbing costs a little
                let up = (self.height(x, z) - here) / r;
                sum + self.bed(x, z).rest() * 2.0 / k as f32 + (-up).max(0.0) * 0.9 + (up - 0.35).max(0.0) * 2.0
            })
        };
        let turn = (-12..=12).map(|k| k as f32 * 0.1).min_by(|a, b| cost(*a).total_cmp(&cost(*b))).unwrap_or(0.0);
        facing + turn
    }

    /// Someone `down` metres deep in it moves from `a` to `b`: the sand goes ahead and aside, stands
    /// round them as a collar and runs back into the furrow behind. For a grid of 15 cm or finer;
    /// `level` is the sand depth that means untouched. No sand is lost.
    pub fn part(&mut self, a: [f32; 2], b: [f32; 2], down: f32) {
        let go = [b[0] - a[0], b[1] - a[1]];
        let far = go[0].hypot(go[1]);
        if down < 0.03 || far < 1e-5 {
            return;
        }
        let way = [go[0] / far, go[1] / far];
        // two legs side by side to the knee, then thighs and hips
        let half = 0.13 + 0.12 * ease(down / LEG);
        let reach = half + 0.22 + 0.30 * down.min(1.0);
        let n = self.n as i32;
        let r = (reach / self.cell).ceil() as i32 + 1;
        let (ci, cj) = ((b[0] / self.cell).floor() as i32, (b[1] / self.cell).floor() as i32);
        let mut out = 0.0;
        let mut ring = Vec::new();
        for j in -r..=r {
            for i in -r..=r {
                let (x, z) = (ci + i, cj + j);
                if x < 0 || z < 0 || x >= n || z >= n {
                    continue;
                }
                let (dx, dz) = ((x as f32 + 0.5) * self.cell - b[0], (z as f32 + 0.5) * self.cell - b[1]);
                let d = dx.hypot(dz);
                let k = (z * n + x) as usize;
                if d < half {
                    // as much as the body sweeps in this much way
                    let take = (down * 0.55 * far / (2.0 * half) * (1.0 - (d / half).powi(4))).min(self.sand[k]);
                    self.sand[k] -= take;
                    out += take;
                } else if d < reach {
                    let front = 0.35 + (dx * way[0] + dz * way[1]) / d;
                    let w = (1.0 - (d - half) / (reach - half)) * front.max(0.0);
                    if w > 0.0 {
                        ring.push((k, w));
                    }
                }
            }
        }
        let all: f32 = ring.iter().map(|r| r.1).sum();
        if all > 0.0 {
            for (k, w) in ring {
                self.sand[k] += out * w / all;
                self.slid[k] = self.slid[k].max(0.05);
            }
        } else {
            // at the very edge of the grid: put it back
            let k = cj.clamp(0, n - 1) * n + ci.clamp(0, n - 1);
            self.sand[k as usize] += out;
        }
    }

    /// Wind rubs out what feet have left on a fine grid: rims go first, then the hollows fill.
    /// `seconds` of a wind strong enough to carry sand; about 40 take a footprint in a storm.
    pub fn rub_out(&mut self, wind: Blow, seconds: f32) {
        let n = self.n;
        // m2/s, as the sand in the air lets the ground creep
        let give = 1.6e4 * super::full_flux(wind.speed) * 4.0e-3 * seconds / (self.cell * self.cell);
        let parts = (give / 0.2).ceil().max(1.0);
        let share = give / parts;
        let mut new = vec![0.0; n * n];
        for _ in 0..parts as usize {
            let (s, rock) = (&self.sand, &self.rock);
            bands(&mut new, n, 1, |first, band| {
                for (k, v) in band.iter_mut().enumerate() {
                    let i = first * n + k;
                    let (x, z) = (i % n, i / n);
                    let h = rock[i] + s[i];
                    let mut sum = 0.0;
                    for k in [z * n + (x + n - 1) % n, z * n + (x + 1) % n, (z + n - 1) % n * n + x, (z + 1) % n * n + x] {
                        let d = rock[k] + s[k] - h;
                        sum += (d.abs() * share).min(0.2 * if d > 0.0 { s[k] } else { s[i] }).copysign(d);
                    }
                    *v = s[i] + sum;
                }
            });
            std::mem::swap(&mut self.sand, &mut new);
        }
        let fade = (-seconds * super::full_flux(wind.speed) * 2.0e3).exp();
        self.slid.iter_mut().for_each(|s| *s *= fade);
    }
}

/// How fast loose sand lets someone down, m/s.
const SINK: f32 = 0.42;
/// How much of it one step gets them out again, metres.
const CLIMB: f32 = 0.24;

/// How fast someone on foot turns, radians a second.
const TURN: f32 = 5.0;

/// The short way round from one direction to another, radians.
pub fn turn_to(from: f32, to: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    (to - from + PI).rem_euclid(TAU) - PI
}

/// Someone on foot. Whoever keeps going stays near the top: each step starts high and has only its
/// own moment to sink in. Whoever stops goes down until the sand holds them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wader {
    pub at: [f32; 2],
    /// Where they face, radians from +X towards +Z.
    pub facing: f32,
    /// How deep they stand now, metres; 0.86 is up to the hips.
    pub down: f32,
    /// Speed over the ground, m/s.
    pub speed: f32,
    /// Way since the last footfall, metres, and which foot is next.
    pub stride: f32,
    pub left: bool,
}

/// What a moment of walking did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Went {
    /// A foot came down here.
    pub foot: Option<[f32; 2]>,
    pub bed: Bed,
}

impl Wader {
    pub fn new(at: [f32; 2]) -> Self {
        Self { at, facing: 0.0, down: 0.0, speed: 0.0, stride: 0.0, left: false }
    }

    /// Share of the free pace that is left this deep.
    pub fn ease(&self) -> f32 {
        (1.0 / (1.0 + (self.down / 0.30).powi(2))).max(0.22)
    }

    /// One hard pull to get out, for a player who asks for it.
    pub fn pull(&mut self) {
        self.down = (self.down - 0.13).max(0.0);
    }

    /// Goes on for `dt` seconds (up to a tenth) with the velocity `go` in mind, m/s on firm ground.
    pub fn walk(&mut self, sand: &Dunes, go: [f32; 2], dt: f32) -> Went {
        let bed = sand.bed(self.at[0], self.at[1]);
        let hold = bed.holds(self.down);
        if hold < WEIGHT {
            self.down = (self.down + SINK * (1.0 - hold / WEIGHT).min(1.0) * dt).min(bed.rest().max(self.down));
        }
        let want = go[0].hypot(go[1]);
        let pace = if want > 0.05 {
            // a body comes round quickly, not at once, and slower when it is stuck deep
            self.facing += turn_to(self.facing, go[1].atan2(go[0])).clamp(-TURN * dt, TURN * dt) * self.ease();
            // uphill is slow, and on a slip face for every step up they slide half of it down
            let u = [self.facing.cos(), self.facing.sin()];
            let rise = (sand.height(self.at[0] + u[0], self.at[1] + u[1]) - sand.height(self.at[0] - u[0], self.at[1] - u[1])) * 0.5;
            want * self.ease() * (1.0 - 1.1 * rise).clamp(0.45, 1.25)
        } else {
            0.0
        };
        self.speed += (pace - self.speed) * (dt * 6.0).min(1.0);
        let l = self.speed * dt;
        self.at = [self.at[0] + self.facing.cos() * l, self.at[1] + self.facing.sin() * l];
        self.stride += l;
        // short steps when deep
        let long = 0.70 - 0.35 * ease(self.down / LEG);
        let mut foot = None;
        if self.stride >= long {
            self.stride -= long;
            self.left = !self.left;
            let side = if self.left { -0.10 } else { 0.10 };
            foot = Some([self.at[0] - self.facing.sin() * side, self.at[1] + self.facing.cos() * side]);
            self.down = (self.down - CLIMB).max(0.0);
        }
        Went { foot, bed }
    }
}
