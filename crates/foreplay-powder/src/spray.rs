// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Snow in the air. What the skis throw up breaks into lumps, crumbs and dust. Lumps fly like thrown
//! snowballs. Dust would stop within a hand's breadth in still air, but there is so much of it that it
//! takes the air along: [`Air`] is that wind, which goes on, spreads and dies down, and carries the cloud.

use crate::ski::Skier;
use foreplay_motion::tumble::Hit;
use bevy_math::Vec3;
use std::collections::HashMap;

/// Density of a lump of fresh snow that has been thrown, and of the bits that dust is made of, kg/m3.
pub const LUMP: f32 = 120.0;
/// Smaller than this it is dust: seen as a cloud, not one by one.
pub const DUST: f32 = 0.0025;

/// A lump, or a puff of many smaller bits of one size.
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
    cells: HashMap<[i32; 3], Vec3>,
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
    fn load(&mut self, dt: f32, snow: &HashMap<[i32; 3], (f32, Vec3)>) {
        let own = Self::RHO * Self::CELL.powi(3);
        for (c, (kg, p)) in snow {
            let v = self.cells.entry(*c).or_default();
            *v = (*v * own + *p) / (own + kg) - Vec3::Y * (9.81 * dt * kg / (own + kg));
        }
    }

    /// The air goes on where it was going, drags its neighbours along and tires.
    fn step(&mut self, dt: f32, snow: &HashMap<[i32; 3], (f32, Vec3)>) {
        let own = Self::RHO * Self::CELL.powi(3);
        let was = std::mem::take(self);
        let mut to: HashMap<[i32; 3], Vec3> = HashMap::with_capacity(was.cells.len() * 2);
        let near = |c: [i32; 3]| (0..3).flat_map(move |a| [-1, 1].map(|d| { let mut n = c; n[a] += d; n }));
        let all: std::collections::HashSet<[i32; 3]> = was.cells.keys().flat_map(|c| near(*c).chain([*c])).collect();
        for c in all {
            let p = (Vec3::from(c.map(|i| i as f32)) + 0.5) * Self::CELL;
            let here = was.at(p);
            let v = was.at(p - here * dt);
            let round = near(c).map(|n| was.cells.get(&n).copied().unwrap_or_default()).sum::<Vec3>() / 6.0;
            // Eddies mix over a tenth of a cell's width times the speed there.
            let light = own / (own + snow.get(&c).map_or(0.0, |s| s.0));
            let mix = (0.6 * (here.length() + round.length()) * dt / Self::CELL).min(0.5) * light;
            let v = v.lerp(round, mix) * (1.0 - 0.7 * light * dt);
            if v.length_squared() > 0.0025 {
                to.insert(c, v);
            }
        }
        self.cells = to;
    }
}

#[derive(Clone, Debug)]
pub struct Spray {
    pub clumps: Vec<Clump>,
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
        Self { clumps: vec![], air: Air::default(), most, wind: Vec3::ZERO, dice: 1 }
    }

    fn roll(&mut self) -> f32 {
        self.dice = self.dice.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        f32::from(((self.dice >> 12) ^ self.dice) as u16) / 65535.0
    }

    /// What a skier has just thrown up, in puffs of about `per` kg.
    pub fn throw(&mut self, s: &Skier, per: f32) {
        let (kg, way) = s.spray;
        let n = (kg / per).ceil().min((self.most - self.clumps.len().min(self.most)) as f32) as usize;
        let (ahead, left) = s.axes();
        let foot = s.feet() + Vec3::Y * (0.8 * s.sunk);
        let per = kg / n.max(1) as f32;
        for _ in 0..n {
            let r: [f32; 9] = std::array::from_fn(|_| self.roll());
            // Half of it dust, half of it crumbs and lumps of up to a few centimetres.
            let size = if r[4] < 0.5 { 0.0003 * 8.0f32.powf(2.0 * r[4]) } else { DUST * 18.0f32.powf(2.0 * r[4] - 1.0) };
            // One lump may weigh more than a puff; then there are as many fewer of them.
            let own = LUMP * std::f32::consts::FRAC_PI_6 * size.powi(3);
            if own > per && r[8] > per / own {
                continue;
            }
            // Where legs and skis go through the snow: by the boots, less toward the tips.
            let along = (0.55 * (r[0] + r[1]) - 0.25) * 0.5 * s.skis.length;
            let at = foot + ahead * along + left * (0.55 * (r[2] - 0.5)) + Vec3::Y * (0.10 * r[3]);
            let out = left * (at - foot).dot(left) * 5.0;
            let loose = Vec3::new(r[5] - 0.5, r[6] - 0.4, r[7] - 0.5) * (0.4 * way.length());
            self.clumps.push(Clump { at, velocity: way * (0.55 + 0.6 * r[6]) + out + loose, size, mass: own.max(per) });
        }
    }

    /// What bursts out all round when a skier comes down into deep snow, in puffs of about `per` kg.
    pub fn splash(&mut self, s: &Skier, per: f32, ground: impl Fn(f32, f32) -> f32) {
        let (kg, fast) = s.burst;
        let n = (kg / per).ceil().min((self.most - self.clumps.len().min(self.most)) as f32) as usize;
        let (ahead, left) = s.axes();
        let feet = s.feet();
        let per = kg / n.max(1) as f32;
        for _ in 0..n {
            let r: [f32; 8] = std::array::from_fn(|_| self.roll());
            let (sin, cos) = (std::f32::consts::TAU * r[0]).sin_cos();
            // Round the outline of the skis, up over the rim, steeper near them.
            let out = (ahead * (0.45 * cos) + left * sin).normalize_or(left);
            let from = feet + ahead * (0.42 * s.skis.length * cos) + left * (0.26 * sin) + out * (0.10 * r[1]);
            let at = from.with_y(ground(from.x, from.z).max(feet.y) + 0.05 * r[2]);
            let steep = 0.5 + 0.75 * r[3];
            let way = (out * steep.cos() + Vec3::Y * steep.sin()) * (fast * (0.35 + 0.75 * r[4] * r[4]));
            // A third of it is lumps, the rest dust.
            let size = if r[5] < 0.65 { 0.0003 * 8.0f32.powf(r[5] / 0.65) } else { DUST * 18.0f32.powf((r[5] - 0.65) / 0.35) };
            let own = LUMP * std::f32::consts::FRAC_PI_6 * size.powi(3);
            if own > per && r[6] > per / own {
                continue;
            }
            self.clumps.push(Clump { at, velocity: way + s.velocity.with_y(0.0) * 0.4, size, mass: own.max(per) });
        }
    }

    /// What a tumbling body throws up, in puffs of about `per` kg.
    pub fn plough(&mut self, dt: f32, hits: &[Hit], per: f32) {
        for h in hits {
            // By eye: a fifth of what it shoves aside flies, the rest is packed.
            let kg = 0.2 * h.shoves * dt;
            let fast = h.velocity.length();
            if fast < 0.8 {
                continue;
            }
            let n = (kg / per + self.roll()) as usize;
            for _ in 0..n.min(self.most - self.clumps.len().min(self.most)) {
                let r: [f32; 7] = std::array::from_fn(|_| self.roll());
                let size = if r[4] < 0.6 { 0.0003 * 8.0f32.powf(r[4] / 0.6) } else { DUST * 18.0f32.powf((r[4] - 0.6) / 0.4) };
                let own = LUMP * std::f32::consts::FRAC_PI_6 * size.powi(3);
                if own > per && r[5] > per / own {
                    continue;
                }
                let any = Vec3::new(r[0] - 0.5, r[1], r[2] - 0.5);
                let at = h.at + Vec3::new(r[0] - 0.5, 0.0, r[2] - 0.5) * (3.0 * h.wide) + Vec3::Y * (2.0 * h.wide + 0.05 * r[3]);
                self.clumps.push(Clump { at, velocity: h.velocity.with_y(0.0) * (0.35 + 0.5 * r[6]) + any * (0.7 * fast), size, mass: own.max(per) });
            }
        }
    }

    /// `dt` seconds on; `ground` is how high the snow lies. Gives back what has landed.
    pub fn step(&mut self, dt: f32, ground: impl Fn(f32, f32) -> f32) -> Vec<Clump> {
        let mut down = vec![];
        let mut clumps = std::mem::take(&mut self.clumps);
        // The drag of a rough ball, and Stokes' for the finest: how much of its own way a bit loses in this step.
        let drag = |c: &Clump, off: Vec3| 0.75 * 1.29 / (LUMP * c.size) * off.length() + 18.0 * 1.7e-5 / (LUMP * c.size * c.size);
        let mut snow: HashMap<[i32; 3], (f32, Vec3)> = HashMap::new();
        for c in &clumps {
            let off = c.velocity - self.wind - self.air.at(c.at);
            let k = drag(c, off) * dt;
            let kg = c.mass * k / (1.0 + k);
            let s = snow.entry(Air::cell(c.at)).or_default();
            *s = (s.0 + kg, s.1 + (c.velocity - self.wind) * kg);
        }
        self.air.load(dt, &snow);
        let own = Air::RHO * Air::CELL.powi(3);
        clumps.retain_mut(|c| {
            let air = self.wind + self.air.around(c.at, |i| own + snow.get(&i).map_or(0.0, |s| s.0));
            // Eddies smaller than a cell.
            let stir = Vec3::new(self.roll() - 0.5, self.roll() - 0.5, self.roll() - 0.5) * (1.2 * (air - self.wind).length());
            let off = c.velocity - air - stir;
            c.velocity = air + stir + (off - Vec3::Y * (9.81 * dt)) / (1.0 + drag(c, off) * dt);
            c.at += c.velocity * dt;
            let up = c.at.y > ground(c.at.x, c.at.z);
            if !up {
                down.push(*c);
            }
            up
        });
        self.clumps = clumps;
        self.air.step(dt, &snow);
        down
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
