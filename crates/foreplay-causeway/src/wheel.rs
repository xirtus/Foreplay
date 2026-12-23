// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A spinning wheel on loose ground. The stones it throws are the road's own [`Loose`] stones:
//! they leave the road, fly as Iguazu particles over the road's real heights, and lie down again
//! where they stop. On a dirt road a slipping wheel also digs: the rut it leaves holds just the
//! volume of the stones it freed and the dust it ground ([`Spray::dug`]).
use crate::road::{CELL, Class, LENGTH, Loose, REACH, Road};
use foreplay_lattice::util::{Rng, clamp};
use iguazu::{Cargo, HeightField, IguazuConfig, IguazuError, IguazuSystem, Particle};

/// A wheel running along the road, toward +z.
#[derive(Clone, Copy, Debug)]
pub struct Wheel {
    pub x: f32,
    pub z: f32,
    pub radius: f32,
    /// Half the tread's width (m).
    pub half: f32,
    /// How fast it moves (m/s).
    pub speed: f32,
    /// How much faster than that the tread runs: 0 rolls, 1 runs at twice the speed.
    pub slip: f32,
}

/// A cloud of dust that has not spread yet, or has.
#[derive(Clone, Copy, Debug)]
pub struct Puff {
    pub at: [f32; 3],
    /// Radius (m).
    pub r: f32,
    /// Light lost in its middle (optical depth).
    pub thick: f32,
}

/// A stone in the air.
#[derive(Clone, Copy, Debug)]
pub struct Flying {
    pub at: [f32; 3],
    pub r: f32,
    /// Seconds since it was thrown, and which it is: enough to turn it.
    pub age: f32,
    pub slot: u32,
}

/// What a wheel dug out of a dirt road (m3).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Dug {
    pub rut: f64,
    pub stones: f64,
    pub dust: f64,
}

/// Share of the dug earth that is stone.
const STONY: f64 = 0.45;

/// Volume of a stone, taken as a ball (m3).
fn volume(s: &Loose) -> f64 {
    4.0 / 3.0 * std::f64::consts::PI * f64::from(s.r).powi(3)
}

/// Stones and dust behind a wheel.
#[derive(Debug)]
pub struct Spray {
    stones: IguazuSystem,
    dust: IguazuSystem,
    cargo: Cargo<Loose>,
    gone: Vec<Loose>,
    freed: usize,
    dug: Dug,
    rng: Rng,
    time: f32,
    /// Fraction of a puff owed.
    owed: f32,
}

const PUFFS: u32 = 1024;

/// The road as ground for the particles, every fourth centimetre.
#[must_use]
pub fn ground(road: &Road) -> HeightField {
    const K: usize = 4;
    let (w, d) = (road.nx / K, road.nz / K);
    let cell = CELL * K as f32;
    let first = [-REACH + cell * 0.5, cell * 0.5];
    let heights = (0..w * d)
        .map(|k| road.height(first[0] + (k % w) as f32 * cell, first[1] + (k / w) as f32 * cell))
        .collect();
    HeightField { width: w as u32, depth: d as u32, origin_xz: first, cell, heights }
}

impl Spray {
    pub fn new(dev: &wgpu::Device, queue: &wgpu::Queue, road: &Road, room: u32) -> Result<Spray, IguazuError> {
        let field = ground(road);
        let mut stones = IguazuSystem::new(dev, room, room)?;
        stones.set_height_field(dev, queue, &field)?;
        let mut dust = IguazuSystem::new(dev, PUFFS, 1)?;
        dust.set_height_field(dev, queue, &field)?;
        Ok(Spray { stones, dust, cargo: Cargo::new(room), gone: Vec::new(), freed: 0, dug: Dug::default(), rng: Rng(11), time: 0.0, owed: 0.0 })
    }

    /// Roll on for `dt` seconds: pick stones up, throw them, let those that stopped lie down.
    pub fn step(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, road: &mut Road, wheel: &mut Wheel, dt: f32) -> Result<(), IguazuError> {
        let from = wheel.z;
        wheel.z += wheel.speed * dt;
        let tread = wheel.speed * (1.0 + wheel.slip);
        let contact = road.contact(wheel.x, wheel.z, wheel.speed);
        // stones under the tread: the harder it spins, the more of them it takes along
        let take = clamp(0.25 + 0.6 * wheel.slip, 0.0, 0.95);
        let long = 0.35 * wheel.radius;
        let rng = &mut self.rng;
        let mut picked = Vec::new();
        road.loose.retain(|s| {
            let under = (s.at[0] - wheel.x).abs() < wheel.half * 1.05 && s.at[1] > from && s.at[1] < wheel.z + long;
            if under && rng.f() < take * (1.0 - (-dt * 60.0).exp()) {
                picked.push(*s);
                return false;
            }
            true
        });
        // and it digs into earth that is not bound
        if road.build.class == Class::Dirt && wheel.slip > 0.0 {
            let deep = 0.0030 * wheel.slip * contact.loose;
            let nx = road.nx;
            let row = |z: f32| (z.clamp(0.0, LENGTH) / CELL) as usize;
            let mut cells = Vec::new();
            for j in row(from)..row(wheel.z).min(road.nz) {
                for i in 0..nx {
                    let off = ((i as f32 + 0.5) * CELL - REACH - wheel.x).abs();
                    if off < wheel.half {
                        cells.push((j * nx + i, deep * (1.0 - (off / wheel.half).powi(4))));
                    }
                }
            }
            let rut: f64 = cells.iter().map(|c| f64::from(c.1)).sum::<f64>() * f64::from(CELL * CELL);
            for (k, d) in cells {
                road.cells[k].h -= d;
                road.cells[k].print = 1.0;
            }
            let mut stones = 0.0;
            loop {
                let s = Loose { at: [wheel.x + rng.s() * wheel.half, wheel.z], r: 0.0022 + 0.0085 * rng.f().powi(4) };
                if stones + volume(&s) > rut * STONY {
                    break;
                }
                stones += volume(&s);
                self.freed += 1;
                picked.push(s);
            }
            self.dug.rut += rut;
            self.dug.stones += stones;
            self.dug.dust += rut - stones;
        }
        let mut flying = Vec::new();
        for s in &picked {
            // it lets go somewhere on the way up the back of the wheel, most of them early
            let up = 0.08 + 0.70 * rng.f().powf(1.5);
            let grip = 0.45 + 0.5 * rng.f();
            let y = road.height(s.at[0], wheel.z) + wheel.radius * (1.0 - up.cos()) + s.r;
            flying.push(Particle::new(
                [s.at[0], y, wheel.z - wheel.radius * up.sin()],
                [rng.s() * 0.09 * tread, tread * up.sin() * grip, wheel.speed * grip - tread * up.cos() * grip],
                1e9,
                [0.2; 3],
                s.r,
            ));
        }
        let first = self.stones.emit(queue, &flying);
        for early in self.cargo.load(first, picked) {
            // no room in the air: it stays where it was
            road.loose.push(early);
        }
        // dust: fines ground up by the slip, none from damp ground
        let dry = clamp(1.0 - 3.0 * road.at(wheel.x, wheel.z).sat, 0.0, 1.0);
        self.owed += dt * 260.0 * dry * contact.loose * (0.15 + wheel.slip);
        let mut puffs = Vec::new();
        while self.owed >= 1.0 {
            self.owed -= 1.0;
            let up = 0.05 + 0.9 * rng.f() * rng.f();
            let y = contact.height + wheel.radius * (1.0 - up.cos()) + 0.03;
            let k = 0.20 + 0.30 * rng.f();
            puffs.push(Particle::new(
                [wheel.x + rng.s() * wheel.half * 1.2, y, wheel.z - wheel.radius * up.sin()],
                [rng.s() * 0.6, tread * up.sin() * k + 0.3 * rng.f(), (wheel.speed - tread) * up.cos() * k + 0.25 * wheel.speed],
                1.6 + 1.6 * rng.f(),
                [0.0; 3],
                0.05 + 0.05 * rng.f(),
            ));
        }
        self.dust.emit(queue, &puffs);
        self.time += dt;
        let mut enc = dev.create_command_encoder(&Default::default());
        let heavy = IguazuConfig { drag: 0.12, restitution: 0.34, friction: 0.45, rest_speed: 0.14, rest_min_age: 0.05, floor_y: -50.0, ..Default::default() };
        let light = IguazuConfig {
            gravity: [0.0, -0.12, 0.0],
            drag: 3.2,
            curl_amplitude: 5.0,
            curl_frequency: 3.0,
            restitution: 0.0,
            friction: 0.1,
            rest_speed: 0.0,
            floor_y: -50.0,
            ..Default::default()
        };
        self.stones.step(queue, &mut enc, &heavy, dt, self.time);
        self.dust.step(queue, &mut enc, &light, dt, self.time);
        queue.submit([enc.finish()]);
        // what stopped is road again
        let landed = self.cargo.unload(&self.stones.read_rested(dev, queue));
        if !landed.is_empty() {
            let mut enc = dev.create_command_encoder(&Default::default());
            self.stones.clear_rested(&mut enc);
            queue.submit([enc.finish()]);
        }
        for (r, s) in landed {
            let at = [r.pos_radius[0], r.pos_radius[2]];
            if at[0].abs() < REACH && at[1] > 0.0 && at[1] < LENGTH {
                road.loose.push(Loose { at, ..s });
            } else {
                self.gone.push(s);
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn flying(&self, dev: &wgpu::Device, queue: &wgpu::Queue) -> Vec<Flying> {
        (0u32..)
            .zip(self.stones.read_particles(dev, queue))
            .filter(|(slot, p)| p.is_alive() && self.cargo.get(*slot).is_some())
            .map(|(slot, p)| Flying { at: [p.pos_age[0], p.pos_age[1], p.pos_age[2]], r: p.color_size[3], age: p.pos_age[3], slot })
            .collect()
    }
    /// The dust: clouds grow and thin out as they age.
    #[must_use]
    pub fn puffs(&self, dev: &wgpu::Device, queue: &wgpu::Queue) -> Vec<Puff> {
        self.dust
            .read_particles(dev, queue)
            .iter()
            .filter(|p| p.is_alive())
            .map(|p| {
                let (age, life, r0) = (p.pos_age[3], p.vel_life[3], p.color_size[3]);
                let r = r0 + 0.20 * age.sqrt() + 0.10 * age;
                let left = 1.0 - age / life;
                Puff { at: [p.pos_age[0], p.pos_age[1], p.pos_age[2]], r, thick: 0.55 * left * (r0 / r).powf(1.1) }
            })
            .collect()
    }
    /// How many stones the wheel freed from the earth.
    #[must_use]
    pub fn freed(&self) -> usize {
        self.freed
    }
    /// The volume it dug, and what that became.
    #[must_use]
    pub fn dug(&self) -> Dug {
        self.dug
    }
    /// Stones in the air, and those that left the stretch for good.
    #[must_use]
    pub fn away(&self) -> (usize, usize) {
        (self.cargo.in_flight().count(), self.gone.len())
    }
}
