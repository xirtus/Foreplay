// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Soil in the air: what [`Soil::dig`] lifts flies as Iguazu particles on the GPU, and where
//! each crumb comes to rest its mass goes back into the field with [`Soil::spill`].
//!
//! Every crumb is one horizon's soil and knows its kilograms, so nothing is made or lost: the
//! soil in the field, plus [`Throw::in_flight`], plus [`Throw::outside`] always adds up.

use crate::{ALL, BULK, Horizon, Soil, Spoil};
use foreplay_lattice::{shatter::Stuff, util::Rng};
use iguazu::{Cargo, HeightField, IguazuConfig, IguazuError, IguazuSystem, Particle};
use std::collections::VecDeque;

/// Columns looked at in one [`Throw::settle`], which bounds what it costs.
const SLIDES: usize = 6000;

/// One flying crumb.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crumb {
    pub at: [f32; 3],
    pub radius: f32,
    /// Seconds since it was thrown.
    pub age: f32,
    pub horizon: Horizon,
    /// Stays the same while it flies.
    pub slot: u32,
}

/// How a spadeful leaves the blade.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Toss {
    pub from: [f32; 3],
    /// Speed of what leaves first (m/s).
    pub velocity: [f32; 3],
    /// Radius of the load on the blade (m).
    pub spread: f32,
    /// About how many crumbs it breaks into.
    pub crumbs: u32,
}

/// Soil flying over a patch.
#[derive(Debug)]
pub struct Throw {
    /// The particles, for drawing with `iguazu::IguazuRenderer`.
    pub particles: IguazuSystem,
    pub config: IguazuConfig,
    cargo: Cargo<Spoil>,
    outside: Spoil,
    /// Columns that may stand too steep, and whether each column is among them.
    restless: VecDeque<usize>,
    awake: Vec<bool>,
    rng: Rng,
    time: f32,
}

/// The surface of a patch as ground for the particles.
#[must_use]
pub fn ground(soil: &Soil) -> HeightField {
    let half = soil.cell * 0.5;
    HeightField {
        width: soil.n as u32,
        depth: soil.n as u32,
        origin_xz: [soil.origin.0 + half, soil.origin.1 + half],
        cell: soil.cell,
        heights: soil.top.clone(),
    }
}

impl Throw {
    /// Room for `crumbs` flying at once over `soil`.
    pub fn new(dev: &wgpu::Device, queue: &wgpu::Queue, soil: &Soil, crumbs: u32) -> Result<Throw, IguazuError> {
        // the landed list is copied once a frame, so it is kept short; crumbs wait when it is full
        let mut particles = IguazuSystem::new(dev, crumbs, crumbs.min(8192))?;
        particles.set_height_field(dev, queue, &ground(soil))?;
        let config = IguazuConfig {
            drag: 0.25,
            restitution: 0.12,
            friction: 0.55,
            rest_speed: 0.10,
            rest_min_age: 0.10,
            ..Default::default()
        };
        Ok(Throw {
            particles,
            config,
            cargo: Cargo::new(crumbs),
            outside: Spoil::default(),
            restless: VecDeque::new(),
            awake: vec![false; soil.n * soil.n],
            rng: Rng(7),
            time: 0.0,
        })
    }

    /// Throws `spoil`. With few free particles it breaks into fewer, heavier crumbs; with none
    /// left it is laid down where it is.
    pub fn fling(&mut self, queue: &wgpu::Queue, soil: &mut Soil, spoil: &Spoil, toss: Toss) {
        let Toss { from, velocity, spread, crumbs } = toss;
        let total = spoil.total();
        if total <= 0.0 || crumbs == 0 {
            return;
        }
        let (mut flying, mut loads) = (Vec::new(), Vec::new());
        let speed = velocity.iter().map(|v| v * v).sum::<f32>().sqrt();
        for h in ALL {
            let kg = spoil.kg[h.index()];
            if kg <= 0.0 {
                continue;
            }
            let n = ((crumbs as f32 * kg / total).round() as u32).max(1);
            // one load breaks into clods, crumbs and dust by the measured law; what is finer than
            // the crumbs asked for is spread over the smallest of them
            let water = soil.at(from[0], from[2]).map_or(0.0, |(i, j)| soil.wet[soil.idx(i, j)].sat);
            // loam reaches its plastic limit with about half of its pores full: our choice
            let stuff = Stuff::soil(water / 0.5);
            let mut w = Vec::with_capacity(n as usize);
            let dust = stuff.shatter(1.0, 1e-7, &mut self.rng, |_, share| {
                w.push(share);
                w.len() < n as usize
            });
            let small = w.len() - w.len() / 2;
            w.iter_mut().rev().take(small).for_each(|s| *s += dust / small as f32);
            let sum: f32 = w.iter().sum();
            for w in w {
                let mut load = Spoil::default();
                load.kg[h.index()] = kg * w / sum;
                let r = (load.volume() * BULK * 0.75 / std::f32::consts::PI).cbrt();
                let (p, v) = (self.ball(spread), self.ball(0.16 * speed));
                // the load slides off the blade: what leaves last leaves slower and lower
                let late = self.rng.f().powi(2);
                let pace = 1.0 - 0.45 * late;
                let c = h.linear();
                let shade = 0.8 + 0.3 * (w * n as f32 * 0.25).min(1.0);
                flying.push(Particle::new(
                    [from[0] + p[0], from[1] + p[1].abs(), from[2] + p[2]],
                    [0, 1, 2].map(|i| velocity[i] * pace + v[i] * (0.5 + late)),
                    1e9,
                    [c[0] * shade, c[1] * shade, c[2] * shade],
                    r,
                ));
                loads.push(load);
            }
        }
        // A crumb still flying, or landed and not yet fetched, keeps its slot: the rest share.
        let room = self.cargo.room(self.particles.next_slot());
        if room == 0 {
            Self::lay(soil, &mut self.outside, from[0], from[2], spoil);
            return;
        }
        while loads.len() > room {
            let (Some(extra), Some(_)) = (loads.pop(), flying.pop()) else { break };
            let k = loads.len() % room;
            loads[k].add(&extra);
        }
        let first = self.particles.emit(queue, &flying);
        for early in self.cargo.load(first, loads) {
            Self::lay(soil, &mut self.outside, from[0], from[2], &early);
        }
    }

    /// Records one step of flight.
    pub fn step(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, dt: f32) {
        self.time += dt;
        self.particles.step(queue, encoder, &self.config, dt, self.time);
    }

    /// Sends the crumbs that have landed on their way back. Record it once a frame, after the
    /// steps, in an encoder you submit.
    pub fn collect(&mut self, dev: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
        self.particles.collect_rested(dev, encoder);
    }

    /// Turns every landed crumb that has reached the CPU into ground, and shows the new surface
    /// to those still flying. Returns how many. Never waits for the graphics card: what lands
    /// in one frame is ground a frame or two later.
    pub fn settle(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, soil: &mut Soil) -> Result<usize, IguazuError> {
        let mut landed = self.cargo.unload(&self.particles.arrived(dev));
        landed.sort_unstable_by_key(|(r, _)| r.slot());
        for (r, load) in &landed {
            match soil.at(r.pos_radius[0], r.pos_radius[2]) {
                Some((i, j)) => {
                    let k = soil.idx(i, j);
                    soil.drop_on(k, load);
                    self.wake(soil, k);
                }
                None => self.outside.add(load),
            }
        }
        // what stands too steep slides, a share of it each frame
        let mut moved = !landed.is_empty();
        for _ in 0..SLIDES {
            let Some(k) = self.restless.pop_front() else { break };
            self.awake[k] = false;
            if soil.ease(k) {
                moved = true;
                self.wake(soil, k);
            }
        }
        if moved {
            self.particles.set_height_field(dev, queue, &ground(soil))?;
        }
        Ok(landed.len())
    }

    /// Whether everything has landed and the heaps have stopped sliding.
    #[must_use]
    pub fn is_still(&self) -> bool {
        self.restless.is_empty() && self.cargo.in_flight().next().is_none()
    }

    /// Column `k` changed, so it and its neighbours may stand too steep now.
    fn wake(&mut self, soil: &Soil, k: usize) {
        let n = soil.n;
        self.awake.resize(n * n, false);
        let (i, j) = (k % n, k / n);
        for b in j.saturating_sub(1)..=(j + 1).min(n - 1) {
            for a in i.saturating_sub(1)..=(i + 1).min(n - 1) {
                let m = b * n + a;
                if !std::mem::replace(&mut self.awake[m], true) {
                    self.restless.push_back(m);
                }
            }
        }
    }

    /// A random offset, dense in the middle and at most `r` long.
    fn ball(&mut self, r: f32) -> [f32; 3] {
        let up = self.rng.f() * 2.0 - 1.0;
        let (sn, cs) = (self.rng.f() * std::f32::consts::TAU).sin_cos();
        let flat = (1.0 - up * up).max(0.0).sqrt();
        let d = r * self.rng.f().powf(0.7);
        [flat * cs * d, up * d, flat * sn * d]
    }

    fn lay(soil: &mut Soil, outside: &mut Spoil, x: f32, z: f32, spoil: &Spoil) {
        if soil.at(x, z).is_some() {
            soil.spill(x, z, soil.cell * 0.9, spoil);
        } else {
            outside.add(spoil);
        }
    }

    /// Every crumb in the air, read back from the GPU: to draw them as real clods, or to check.
    #[must_use]
    pub fn crumbs(&self, dev: &wgpu::Device, queue: &wgpu::Queue) -> Vec<Crumb> {
        let all = self.particles.read_particles(dev, queue);
        let flying = (0u32..).zip(all).filter(|(_, p)| p.is_alive());
        flying
            .filter_map(|(slot, p)| {
                let load = self.cargo.get(slot)?;
                let horizon = ALL.into_iter().find(|h| load.kg[h.index()] > 0.0)?;
                let [x, y, z, age] = p.pos_age;
                Some(Crumb { at: [x, y, z], radius: p.color_size[3], age, horizon, slot })
            })
            .collect()
    }

    /// Soil still in the air (kg by horizon).
    #[must_use]
    pub fn in_flight(&self) -> Spoil {
        let mut s = Spoil::default();
        self.cargo.in_flight().for_each(|l| s.add(l));
        s
    }

    /// Soil that landed beyond the edge of the patch (kg by horizon).
    #[must_use]
    pub fn outside(&self) -> Spoil {
        self.outside
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thrown_spadeful_becomes_ground_again_and_no_soil_is_lost() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
            assert!(std::env::var_os("IGUAZU_REQUIRE_GPU").is_none(), "no graphics adapter");
            eprintln!("no adapter: skipping GPU check");
            return;
        };
        let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");
        // a 2 m patch of forest floor in 1.6 cm columns
        let mut soil = Soil::forest(128, 0.0156, 5, false);
        let before = soil.mass();
        let start = soil.height(0.55, 0.0);
        let mut throw = Throw::new(&dev, &queue, &soil, 4096).expect("throw");
        let spoil = soil.dig(-0.35, 0.0, 0.12, 0.15);
        throw.particles.set_height_field(&dev, &queue, &ground(&soil)).expect("ground");
        assert!(spoil.total() > 1.0, "a real spadeful: {} kg", spoil.total());
        let y = soil.height(-0.35, 0.0) + 0.30;
        let toss = Toss { from: [-0.35, y, 0.0], velocity: [1.9, 1.7, 0.0], spread: 0.06, crumbs: 3000 };
        throw.fling(&queue, &mut soil, &spoil, toss);

        let books = |soil: &Soil, throw: &Throw| {
            let (m, f, o) = (soil.mass(), throw.in_flight(), throw.outside());
            for h in ALL {
                let q = h.index();
                let now = m[q] + f64::from(f.kg[q]) + f64::from(o.kg[q]);
                assert!((now - before[q]).abs() <= 1e-4 * before[q].max(1.0), "{h:?}: {} kg became {now}", before[q]);
            }
        };
        books(&soil, &throw);
        let crumbs = throw.crumbs(&dev, &queue);
        assert!((2990..=3010).contains(&crumbs.len()), "{} crumbs fly", crumbs.len());
        let mut landed = 0;
        for _ in 0..200 {
            let mut enc = dev.create_command_encoder(&Default::default());
            for _ in 0..12 {
                throw.step(&queue, &mut enc, 1.0 / 120.0);
            }
            throw.collect(&dev, &mut enc);
            queue.submit([enc.finish()]);
            landed += throw.settle(&dev, &queue, &mut soil).expect("settle");
            books(&soil, &throw);
            if throw.is_still() {
                break;
            }
        }
        assert!(throw.is_still(), "the heap stops sliding");
        assert_eq!(throw.in_flight().total(), 0.0, "every crumb has landed ({landed} so far)");
        assert!((2990..=3010).contains(&landed), "{landed} crumbs landed");
        assert!(throw.outside().total() < 0.1 * spoil.total(), "most of it stays on the patch");
        let heap = (0..=20).map(|i| soil.height(0.2 + 0.03 * i as f32, 0.0) - start).fold(f32::MIN, f32::max);
        assert!(heap > 0.005, "a heap rises where it landed: {heap} m");
    }
}
