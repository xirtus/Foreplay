// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Snow in the air: what the skis throw up flies, slows down by its size and comes down again. Each
//! clump stands for the snow of its mass, and small ones hang in the air long after big ones have landed.

use crate::ski::Skier;
use bevy_math::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct Clump {
    pub at: Vec3,
    pub velocity: Vec3,
    /// Metres across.
    pub size: f32,
    /// kg it stands for.
    pub mass: f32,
}

#[derive(Clone, Debug)]
pub struct Spray {
    pub clumps: Vec<Clump>,
    /// No more than this many at once.
    pub most: usize,
    /// Moves the air, m/s.
    pub wind: Vec3,
    dice: u32,
}

impl Spray {
    #[must_use]
    pub fn new(most: usize) -> Self {
        Self { clumps: vec![], most, wind: Vec3::ZERO, dice: 1 }
    }

    fn roll(&mut self) -> f32 {
        self.dice = self.dice.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        f32::from(((self.dice >> 12) ^ self.dice) as u16) / 65535.0
    }

    /// What a skier has just thrown up, in clumps of about `per` kg.
    pub fn throw(&mut self, s: &Skier, per: f32) {
        let (kg, way) = s.spray;
        let n = (kg / per).ceil().min((self.most - self.clumps.len().min(self.most)) as f32) as usize;
        let (ahead, left) = s.axes();
        let foot = s.feet();
        let side = way.dot(left).signum();
        for _ in 0..n {
            let r: [f32; 8] = std::array::from_fn(|_| self.roll());
            // From all along the skis, most of it by the boots.
            let along = (r[0] + r[1] - 1.0) * 0.5 * s.skis.length;
            let at = foot + ahead * along + left * (side * (0.10 + 0.18 * r[2])) + Vec3::Y * (0.03 * r[3]);
            // Few big ones, many small.
            let size = 0.0012 * (r[4].max(0.004)).powf(-0.55);
            let loose = Vec3::new(r[5] - 0.5, 0.9 * r[6] - 0.1, r[7] - 0.5) * (0.6 + 0.35 * way.length());
            self.clumps.push(Clump { at, velocity: way * (0.45 + 0.75 * r[6]) + loose, size, mass: kg / n as f32 });
        }
    }

    /// `dt` seconds on; `ground` is how high the snow lies. Gives back what has landed.
    pub fn step(&mut self, dt: f32, ground: impl Fn(f32, f32) -> f32) -> Vec<Clump> {
        let wind = self.wind;
        let mut down = vec![];
        self.clumps.retain_mut(|c| {
            // Loose clumps of 120 kg/m3 with the drag of a rough ball, and Stokes' for the finest.
            let off = c.velocity - wind;
            let k = 0.75 * 1.0 * 1.29 / (120.0 * c.size) * off.length() + 18.0 * 1.7e-5 / (120.0 * c.size * c.size);
            c.velocity = wind + (off - Vec3::Y * (9.81 * dt)) / (1.0 + k * dt);
            c.at += c.velocity * dt;
            let up = c.at.y > ground(c.at.x, c.at.z);
            if !up {
                down.push(*c);
            }
            up
        });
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
}
