// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Snow that slides. On a steep face every turn sets some of it loose. It runs down beside the skier, takes more along
//! from the snow it goes over, sends up dust, pours over rocks, and stops where it gets flat.
//!
//! It is a sheet of [`Parcel`]s, each with its own kilos. They rub as avalanches do (Voellmy's law, with the numbers
//! that the Swiss avalanche service gives for the tiniest ones on open ground above 1500 m: 0.34 and 1250 m/s2), press
//! each other from where they are thick to where they are thin, and take along up to 30 kg from a square metre a second at
//! 10 m/s: 10 to 50 were measured in the heads of dry avalanches (Gauer and Issler, Annals of Glaciology 38, 2004). How
//! fast it widens and how much of it is dust are by eye off film.

use crate::ski::{GRAVITY, Skier};
use crate::spray::{Clump, Spray};
use bevy_math::Vec3;
use foreplay_snow::cover::{Cover, Land, Plank};
use crate::cells::Cells;

/// Dry friction, and how hard it is slowed when fast, m/s2.
const RUBS: f32 = 0.34;
const SLOWS: f32 = 1250.0;
/// kg taken along from a square metre of fresh snow, for every metre.
const TAKES: f32 = 3.0;
/// m/s sideways at which it drags the snow beside it along.
const WIDENS: f32 = 0.8;
/// Metres along the side of the piece of ground that a parcel covers.
const WIDE: f32 = 0.45;
/// From about 35 degrees on, snow that has been stirred runs by itself.
const STEEP: f32 = 0.70;
/// It looks at the slope, and takes snow, every so many steps: at 15 m/s that is every metre at most.
const LOOKS: u8 = 4;
/// kg: one that is heavier becomes two.
const HEAVY: f32 = 3.5;

/// kg/m3 of snow on its way: as loose as fresh snow that has been stirred. By eye.
const RUNS: f32 = 120.0;

/// The snow on its way at one moment, as one sheet.
#[derive(Clone, Debug, Default)]
pub struct Sheet(Cells<(i32, i32), f32>);

impl Sheet {
    /// Metres of it over a place.
    #[must_use]
    pub fn thick(&self, x: f32, z: f32) -> f32 {
        let (x, z) = (x / WIDE, z / WIDE);
        let (i, k) = (x.floor(), z.floor());
        [(0, 0), (1, 0), (0, 1), (1, 1)]
            .iter()
            .map(|&(a, b)| (1.0 - (x - i - a as f32).abs()) * (1.0 - (z - k - b as f32).abs()) * self.0.get(&(i as i32 + a, k as i32 + b)).copied().unwrap_or(0.0))
            .sum()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Parcel {
    pub at: Vec3,
    pub velocity: Vec3,
    pub kg: f32,
    /// Down the slope there, and how many steps ago it last looked.
    down: Vec3,
    looked: u8,
    /// It falls, over an edge.
    pub falls: bool,
}

#[derive(Clone, Debug)]
pub struct Sluff {
    pub parcels: Vec<Parcel>,
    /// No more than this many.
    pub most: usize,
    /// kg taken from the snow, sent up as dust, and laid down again, since the start.
    pub took: f32,
    pub flew: f32,
    pub laid: f32,
    /// Set loose by the skis and not on its way yet.
    waits: f32,
    dice: u32,
}

impl Default for Sluff {
    fn default() -> Self {
        Self { parcels: vec![], most: 6000, took: 0.0, flew: 0.0, laid: 0.0, waits: 0.0, dice: 1 }
    }
}

impl Sluff {
    fn roll(&mut self) -> f32 {
        self.dice = self.dice.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        f32::from(((self.dice >> 12) ^ self.dice) as u16) / 65535.0
    }

    /// Down the slope there, over a metre: its length is the tangent.
    fn down(land: &impl Land, cover: &Cover, at: Vec3) -> Vec3 {
        let e = 0.5;
        let f = |x: f32, z: f32| cover.top(land, at.x + x, at.z + z);
        Vec3::new(f(-e, 0.0) - f(e, 0.0), 0.0, f(0.0, -e) - f(0.0, e))
    }

    /// What a skier sets loose just below them: some times what flies off their skis. How much is by eye off film.
    pub fn feed(&mut self, dt: f32, s: &Skier, land: &impl Land, cover: &mut Cover) {
        let down = Self::down(land, cover, s.feet());
        if s.air > 0.0 || down.length() < STEEP || self.parcels.len() >= self.most {
            return;
        }
        self.waits += 4.0 * s.spray.0 + 25.0 * s.skid.abs() * dt;
        let way = down.normalize_or(Vec3::Z);
        let (ahead, _) = s.axes();
        while self.waits > 2.5 {
            self.waits -= 2.5;
            let r = [self.roll(), self.roll()];
            let at = s.feet() + ahead * ((r[0] - 0.6) * s.skis.length) + way * (0.4 + 0.8 * r[1]);
            let spot = Plank { x: at.x, z: at.z, along: (way.x, way.z), half: 0.5 * WIDE, wide: 0.5 * WIDE };
            // It lies on the ground there, which is not as high as their feet. Snow that is packed holds together.
            let there = cover.column(land, at.x, at.z);
            let gives = ((300.0 - there.rho) / 120.0).clamp(0.0, 1.0);
            let at = at.with_y(there.top());
            let kg = if gives > 0.0 { cover.scrape(land, &spot, 0.10 * gives, 1.0, 1.0) } else { 0.0 };
            self.took += kg;
            if kg > 0.0 {
                self.parcels.push(Parcel { at, velocity: s.velocity * 0.35, kg, down, looked: (self.dice >> 8) as u8 % LOOKS, falls: false });
            }
        }
    }

    /// Snow that comes from somewhere else, as a slab that has crumbled, goes on in it.
    pub fn add(&mut self, at: Vec3, velocity: Vec3, kg: f32) {
        self.took += kg;
        let looked = (self.dice >> 8) as u8 % LOOKS;
        self.roll();
        if self.parcels.len() < self.most {
            self.parcels.push(Parcel { at, velocity, kg, down: velocity.with_y(0.0).normalize_or_zero(), looked, falls: false });
        } else if let Some(k) = (self.dice as usize).checked_rem(self.parcels.len()) {
            // No room for more: somebody else takes it along.
            self.parcels[k].kg += kg;
        }
    }

    /// `dt` seconds on; its dust goes into `spray`, in puffs of about `per` kg.
    pub fn step(&mut self, dt: f32, land: &impl Land, cover: &mut Cover, spray: &mut Spray, per: f32) {
        let cell = |p: Vec3| ((p.x / WIDE).floor() as i32, (p.z / WIDE).floor() as i32);
        let mut on: Cells<(i32, i32), f32> = Cells::default();
        for p in self.parcels.iter().filter(|p| !p.falls) {
            *on.entry(cell(p.at)).or_default() += p.kg;
        }
        let thick = |c: (i32, i32)| on.get(&c).copied().unwrap_or(0.0) / (WIDE * WIDE * RUNS);
        let room = self.most.saturating_sub(self.parcels.len());
        let mut more = vec![];
        let mut parcels = std::mem::take(&mut self.parcels);
        parcels.retain_mut(|p| {
            let here = cover.column(land, p.at.x, p.at.z);
            let high = p.at.y - here.top();
            p.falls = high > 0.25;
            if p.falls {
                // Over an edge it falls, and comes apart.
                p.velocity.y -= GRAVITY * dt;
                p.at += p.velocity * dt;
                self.dust(p, 0.15 * dt, 0.5, spray, per);
                return true;
            }
            p.looked = (p.looked + 1) % LOOKS;
            if p.looked == 0 {
                p.down = Self::down(land, cover, p.at);
            }
            let down = p.down;
            let n = (down + Vec3::Y).normalize();
            let c = cell(p.at);
            let push = Vec3::new(thick((c.0 - 1, c.1)) - thick((c.0 + 1, c.1)), 0.0, thick((c.0, c.1 - 1)) - thick((c.0, c.1 + 1))) / (2.0 * WIDE);
            let pull = -Vec3::Y * GRAVITY + push * (GRAVITY * n.y);
            let mut v = p.velocity - n * p.velocity.dot(n);
            v += (pull - n * pull.dot(n)) * dt;
            let fast = v.length();
            let slow = (RUBS * GRAVITY * n.y + GRAVITY * fast * fast / (SLOWS * thick(c).max(0.05))) * dt;
            v *= 1.0 - (slow / fast.max(1e-4)).min(1.0);
            let fast = v.length();
            // A handful does not run on by itself.
            if p.kg < 0.05 || fast < 0.25 && down.length() < STEEP {
                let spot = Plank { x: p.at.x, z: p.at.z, along: (0.0, 1.0), half: 0.6 * WIDE, wide: 0.6 * WIDE };
                cover.lay(land, &spot, p.kg, 200.0);
                self.laid += p.kg;
                return false;
            }
            p.velocity = v;
            p.at += v * dt;
            let there = cover.column(land, p.at.x, p.at.z);
            // Where the ground falls away under it, it flies.
            if p.at.y - there.top() < 0.25 {
                p.at.y = there.top();
            }
            // What it has gone over once gives little more.
            if p.looked == 0 && down.length() > 0.55 && there.depth > 0.25 && there.rho < 300.0 && p.kg < HEAVY {
                let way = v.with_y(0.0).normalize_or(Vec3::Z);
                let spot = Plank { x: p.at.x, z: p.at.z, along: (way.x, way.z), half: 0.5 * WIDE, wide: 0.5 * WIDE };
                let deep = TAKES * fast * dt * f32::from(LOOKS) / there.rho * (1.0 - there.loose / 0.3).max(0.3);
                let kg = cover.scrape(land, &spot, deep, 1.0, 1.0);
                self.took += kg;
                p.kg += kg;
            }
            // Fast ones boil.
            self.dust(p, 0.16 * (fast / 8.0).powi(2) * dt, 0.25, spray, per);
            if p.kg >= HEAVY && more.len() < room {
                p.kg *= 0.5;
                let aside = Vec3::Y.cross(v).normalize_or(Vec3::X) * (WIDE * (self.roll() - 0.5) * 2.0);
                more.push(Parcel { at: p.at + aside, velocity: v + aside * (WIDENS / WIDE), looked: (p.looked + 1) % LOOKS, ..*p });
            }
            true
        });
        parcels.append(&mut more);
        self.parcels = parcels;
    }

    /// How thick the moving snow lies, in metres: ask the result at any place. What falls is not in it.
    #[must_use]
    pub fn sheet(&self) -> Sheet {
        let mut on: Cells<(i32, i32), f32> = Cells::default();
        for p in self.parcels.iter().filter(|p| !p.falls) {
            // Its snow is spread over the four corners round it.
            let (x, z) = (p.at.x / WIDE, p.at.z / WIDE);
            let (i, k) = (x.floor(), z.floor());
            for (a, b) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let share = (1.0 - (x - i - a as f32).abs()) * (1.0 - (z - k - b as f32).abs());
                *on.entry((i as i32 + a, k as i32 + b)).or_default() += p.kg * share / (WIDE * WIDE * RUNS);
            }
        }
        Sheet(on)
    }

    /// Sends a share of a parcel up, `up` of its speed at most.
    fn dust(&mut self, p: &mut Parcel, share: f32, up: f32, spray: &mut Spray, per: f32) {
        let kg = p.kg * share.min(1.0);
        let n = (kg / per + self.roll()) as usize;
        let fast = p.velocity.length();
        for _ in 0..n {
            if spray.clumps.len() >= spray.most || p.kg < per {
                return;
            }
            let r: [f32; 6] = std::array::from_fn(|_| self.roll());
            let at = p.at + Vec3::new((r[0] - 0.5) * 1.6 * WIDE, 0.05 + 0.25 * r[1], (r[2] - 0.5) * 1.6 * WIDE);
            let velocity = p.velocity * (0.8 + 0.3 * r[3]) + Vec3::Y * (up * fast * r[4]);
            // Mostly crystals and bits of them, and some crumbs.
            let size = if r[5] < 0.8 { 0.0003 + 0.0009 * r[5] } else { 0.002 + 0.03 * (r[5] - 0.8) };
            spray.clumps.push(Clump { at, velocity, size, mass: per });
            p.kg -= per;
            self.flew += per;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rider::Rider;
    use crate::ski::{Skis, Wish};
    use crate::slope::Slope;
    use foreplay_motion::duo::Build;

    /// Somebody turns down a slope for some seconds: how much is on its way, how fast its middle goes, how wide it is.
    fn run(degrees: f32) -> (Sluff, f32, f32, f32) {
        const DT: f32 = 1.0 / 60.0;
        let slope = Slope::new(degrees, 2.4, 90.0);
        let mut cover = Cover::new(0.05);
        let mut r = Rider::new(Build::plain(1.78), Skis::POWDER, &slope, &cover, (0.0, 0.0), 0.0);
        let (mut spray, mut sluff) = (Spray::new(20_000), Sluff::default());
        for i in 0..420 {
            let t = i as f32 * DT;
            r.step(DT, &Wish { turn: 1.2 * (t * std::f32::consts::TAU / 2.6).cos(), brake: 0.35, ..Wish::default() }, &slope, &mut cover);
            sluff.feed(DT, &r.skier, &slope, &mut cover);
            sluff.step(DT, &slope, &mut cover, &mut spray, 0.01);
            spray.step(DT, |x, z| cover.top(&slope, x, z));
        }
        let n = sluff.parcels.len().max(1) as f32;
        let fast = sluff.parcels.iter().map(|p| p.velocity.length()).sum::<f32>() / n;
        let x: Vec<f32> = sluff.parcels.iter().map(|p| p.at.x).collect();
        let wide = x.iter().copied().fold(f32::MIN, f32::max) - x.iter().copied().fold(f32::MAX, f32::min);
        let kg: f32 = sluff.parcels.iter().map(|p| p.kg).sum();
        println!("{degrees} degrees: {n} parcels, {kg:.0} kg on their way of {:.0} taken, {:.1} flew, {:.0} laid, {fast:.1} m/s, {wide:.1} m wide; the skier {:.1} m/s", sluff.took, sluff.flew, sluff.laid, r.skier.speed());
        assert!((sluff.took - kg - sluff.flew - sluff.laid).abs() < 1e-3 * sluff.took + 1e-3, "no snow comes from nowhere");
        (sluff, kg, fast, wide)
    }

    /// On film a sheet some ten metres wide goes down a face of about 50 degrees nearly as fast as the skier.
    #[test]
    fn it_runs_on_a_face_and_not_on_a_hill() {
        let (_, kg, fast, wide) = run(48.0);
        assert!(kg > 300.0 && (6.0..16.0).contains(&fast) && wide > 5.0);
        let (s, kg, ..) = run(26.0);
        assert!(kg < 10.0 && s.took < 30.0);
    }
}
