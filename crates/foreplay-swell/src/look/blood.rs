// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Blood in the water: Ombre's clouds, each a box of moving sea that goes
//! where the wound goes.

use super::{HDR, Look};
use bevy_math::{Mat3, Vec3};
use foreplay_ombre::beads::Beads;
use foreplay_ombre::cloud::{Cloud, Mover, Spring, Tank};
use foreplay_ombre::fat::Oil;
use foreplay_ombre::picture::{Care, Drawn, Picture, Shot};
use foreplay_ombre::stuff::{Stuff, Water};

/// Grams of haemoglobin in a litre of a fish's or a shark's blood, and of a person's.
const RED: [f32; 2] = [55.0, 150.0];
/// Blood that throws back a third of the light: thick blood is a dark red, and as Ombre has it, thin blood is
/// pink against bright blue water.
fn dark(grams: f32) -> Stuff {
    let b = Stuff::blood(grams);
    Stuff { scatter: b.scatter.map(|s| s * 0.33), ..b }
}
/// The box: how long (m), and how many cells along it.
const BOX: (f32, u32) = (5.0, 64);
/// The most parcels in one cloud.
const ROOM: u32 = 200_000;
/// The most drops of oil in one.
const DROPS: u32 = 768;

/// Oil that runs out of a hole.
#[derive(Clone, Copy, Debug)]
pub struct Leak {
    pub at: Vec3,
    pub velocity: Vec3,
    pub radius: f32,
    /// m³/s.
    pub flow: f32,
}

/// One cloud, and what flows into it now.
#[derive(Clone, Debug, Default)]
pub struct Stain {
    /// A new number is a new cloud.
    pub id: u32,
    pub centre: Vec3,
    /// The sea's own speed there, and how it changes from place to place.
    pub drift: Vec3,
    pub turn: Mat3,
    pub floor: f32,
    /// 0, or up to 1 as the last of it goes.
    pub fades: f32,
    /// Stuff 0 is an animal's blood, 1 the diver's.
    pub springs: Vec<Spring>,
    pub movers: Vec<Mover>,
    /// Oil from a shark's liver.
    pub leaks: Vec<Leak>,
    /// How high the surface is.
    pub top: f32,
}

struct Pool {
    /// 0: nothing in it.
    id: u32,
    cloud: Cloud,
    drawn: Drawn,
    fat: Beads,
    /// There is oil in it.
    oily: bool,
    faintest: f32,
}

pub(super) struct Blood {
    picture: Picture,
    pools: Vec<Pool>,
}

impl Blood {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, many: usize) -> Self {
        let picture = Picture::new(device, queue, HDR);
        let pools = (0..many)
            .map(|_| {
                let tank = Tank::around(Vec3::ZERO, Vec3::new(1.0, 0.54, 1.0) * BOX.0, BOX.1, false);
                let mut cloud = Cloud::new(device, queue, tank, Water::SEA, &RED.map(dark), ROOM);
                cloud.longest = 0.22;
                cloud.restless = 0.015;
                let drawn = picture.drawn(device, queue, &cloud, Care::PLAY);
                let mut fat = Beads::new(device, &cloud, Oil::LIVER, DROPS);
                fat.spreads = 2.5;
                Pool { id: 0, fat, oily: false, faintest: cloud.faintest, cloud, drawn }
            })
            .collect();
        Self { picture, pools }
    }

    /// How far away each cloud is that there is, farthest first, and which one.
    pub fn there(&self, eye: Vec3) -> Vec<(f32, usize)> {
        let mut all: Vec<(f32, usize)> = self.pools.iter().enumerate().filter(|(_, p)| p.id > 0 && p.cloud.seen().parcels > 0).map(|(k, p)| {
            // where the blood is, not where the box is
            let (low, high) = p.cloud.edges();
            (((low + high) * 0.5).distance(eye).max(0.3), k)
        }).collect();
        all.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        all
    }

    /// `light` gives the sun and the sky at a place.
    pub fn prepare(&mut self, (device, queue): (&wgpu::Device, &wgpu::Queue), enc: &mut wgpu::CommandEncoder, shot: &Shot, size: (u32, u32), light: impl Fn(Vec3) -> (Vec3, Vec3)) {
        for p in self.pools.iter_mut().filter(|p| p.id > 0) {
            let (low, high) = p.cloud.edges();
            let (sun_colour, sky) = light((low + high) * 0.5);
            self.picture.prepare(device, queue, enc, &p.cloud, &mut p.drawn, &Shot { sun_colour, sky, ..*shot }, size, true);
        }
    }

    pub fn draw(&mut self, (device, queue): (&wgpu::Device, &wgpu::Queue), enc: &mut wgpu::CommandEncoder, k: usize, depth: &wgpu::TextureView, scene: &wgpu::TextureView) {
        let p = &mut self.pools[k];
        self.picture.draw(device, queue, enc, &p.cloud, &mut p.drawn, p.oily.then_some(&p.fat), Some(depth), scene);
    }
}

impl Look {
    /// Moves all blood in the water on by `dt` seconds. Call it before [`Look::draw_under`]; without `stains` it costs nothing.
    pub fn mix(&mut self, stains: &[Stain], dt: f32) {
        let (device, queue) = (&self.device, &self.queue);
        let Some(blood) = self.reef.as_mut().and_then(|r| r.blood.as_mut()) else { return };
        for p in &mut blood.pools {
            if !stains.iter().any(|s| s.id == p.id) {
                p.id = 0;
            }
        }
        for s in stains {
            let k = blood.pools.iter().position(|p| p.id == s.id).or_else(|| blood.pools.iter().position(|p| p.id == 0));
            let Some(p) = k.map(|k| &mut blood.pools[k]) else { continue };
            if p.id != s.id {
                p.cloud.forget(device, queue);
                if p.oily {
                    p.fat.forget(queue);
                    p.oily = false;
                }
                p.id = s.id;
            }
            if dt <= 0.0 {
                continue;
            }
            p.cloud.follow(device, queue, s.centre);
            p.cloud.drift = s.drift;
            p.cloud.turn = s.turn;
            p.cloud.floor = s.floor;
            p.cloud.faintest = p.faintest * (1.0 + 60.0 * s.fades * s.fades);
            p.cloud.step(device, queue, dt.min(0.05), &s.springs, &s.movers);
            p.oily |= !s.leaks.is_empty();
            if p.oily {
                for l in &s.leaks {
                    p.fat.leak(l.at, l.velocity, l.radius, l.flow, dt.min(0.05));
                }
                p.fat.fades = s.fades;
                p.fat.step(device, queue, &p.cloud, dt.min(0.05), s.top);
            }
        }
    }
}
