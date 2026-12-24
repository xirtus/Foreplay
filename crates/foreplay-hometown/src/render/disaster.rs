// SPDX-License-Identifier: MPL-2.0
//! A disaster happening to a building: what causes it, the pieces, fire, smoke and dust, kept in
//! step with each other and with the picture.

use super::debris::Debris;
use super::gas::Gas;
use super::{Daylight, Lit, Painter, State};
use crate::creature::{Bone, Grip, visit};
use crate::fire::Fire;
use crate::ground::Ground;
use crate::model::{Building, ItemKind};
use crate::parts::{Frame, Part};
use crate::wreck::{Limb, Wreck};
use bevy_math::Vec3;
use foreplay_tessera_scatter::ScatterError;

/// What goes wrong.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cause {
    /// A leaning pole as thick as a tree is pushed through the house.
    Arm,
    /// Big Crush pays a visit.
    Giant,
    /// About twelve seconds of a strong earthquake.
    Quake,
    /// A fire that starts at this point.
    Fire(Vec3),
}

/// The step everything moves in, seconds.
pub const STEP: f32 = 1.0 / 60.0;

/// A building in trouble.
pub struct Disaster {
    pub cause: Cause,
    pub wreck: Wreck,
    pub fire: Option<Fire>,
    pub time: f32,
    gas: Option<Gas>,
    debris: Debris,
    grip: Option<Grip>,
    bones: Vec<Bone>,
    ground: Ground,
    /// Lowest and highest corner of the building.
    lo: Vec3,
    hi: Vec3,
    moved: Vec<u32>,
    /// Pictures shown so far; the ground is dirtied every tenth.
    shown: u32,
}

impl std::fmt::Debug for Disaster {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Disaster").field("cause", &self.cause).field("time", &self.time).finish_non_exhaustive()
    }
}

/// Something on the ground floor that would catch fire first.
#[must_use]
pub fn tinder(b: &Building, parts: &[Part]) -> Option<Vec3> {
    let items = || b.storeys.first().into_iter().flat_map(|s| &s.rooms).flat_map(|r| &r.items);
    let seat = |k| items().find(|i| i.kind == k).map(|i| i.id);
    let first = [ItemKind::Sofa, ItemKind::Desk, ItemKind::Bed].into_iter().find_map(seat).or_else(|| items().next().map(|i| i.id))?;
    parts.iter().find(|p| p.owner.item == first).map(|p| p.center)
}

/// How the ground moves in a strong earthquake: a few seconds of rolling waves, mostly sideways.
#[must_use]
pub fn quake(t: f32) -> Vec3 {
    let rise = (t / 1.5).min(1.0) * (1.0 - ((t - 9.0) / 4.0).clamp(0.0, 1.0));
    let wave = |f: f32, k: f32| (std::f32::consts::TAU * f * t + k).sin();
    Vec3::new(
        wave(1.1, 0.0) + 0.7 * wave(2.3, 1.0) + 0.4 * wave(4.7, 2.0),
        0.8 * wave(0.9, 3.0) + 0.6 * wave(2.9, 0.5),
        0.35 * wave(3.7, 1.5),
    ) * (5.5 * rise)
}

impl Disaster {
    /// # Errors
    /// When the graphics card cannot make the particle systems.
    pub fn new(
        dev: &wgpu::Device,
        queue: &wgpu::Queue,
        b: &Building,
        frame: Frame,
        cause: Cause,
        day: &Daylight,
    ) -> Result<Self, iguazu::IguazuError> {
        let ground = Ground::around(b);
        let (lo, hi, top) = b.extent();
        let mut d = Self {
            cause,
            debris: Debris::new(dev, queue, &ground)?,
            wreck: Wreck::new(frame, ground, STEP),
            fire: None,
            time: 0.0,
            gas: None,
            grip: None,
            bones: Vec::new(),
            ground,
            lo: Vec3::new(lo[0] as f32, lo[1] as f32, 0.0),
            hi: Vec3::new(hi[0] as f32, hi[1] as f32, top as f32),
            moved: Vec::new(),
            shown: 0,
        };
        match cause {
            Cause::Arm => {
                let (a, b) = d.arm();
                d.wreck.add_limb(Limb { a, b, radius: 1.1 });
            }
            Cause::Giant => {
                d.bones = d.giant();
                d.grip = Some(Grip::new(&mut d.wreck, &d.bones));
            }
            Cause::Quake => {}
            Cause::Fire(at) => {
                let mut f = Fire::new(&d.wreck);
                f.light(&d.wreck, at, 0.35);
                d.fire = Some(f);
                let mut g = Gas::new(dev, &d.wreck, 0.22);
                g.sun = day.sun;
                d.gas = Some(g);
            }
        }
        Ok(d)
    }

    fn arm(&self) -> (Vec3, Vec3) {
        let x = self.lo.x - 3.0 + 9.0 * self.time.min(0.9);
        (Vec3::new(x, self.hi.y, self.hi.z * 0.35), Vec3::new(x, self.lo.y - 2.0, self.hi.z * 1.2))
    }

    fn giant(&self) -> Vec<Bone> {
        let line = (self.lo.y + self.hi.y) * 0.5;
        visit(self.time, self.lo.x, line, self.hi.z).bones(|p| self.ground.height(p.x, p.y))
    }

    /// Moves everything one [`STEP`] on.
    pub fn step(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue) {
        match self.cause {
            Cause::Arm => {
                let (a, b) = self.arm();
                self.wreck.move_limb(0, a, b);
            }
            Cause::Giant => {
                self.bones = self.giant();
                if let Some(g) = &self.grip {
                    g.follow(&mut self.wreck, &self.bones);
                }
            }
            _ => {}
        }
        self.wreck.step(if self.cause == Cause::Quake { quake(self.time) } else { Vec3::ZERO });
        if let Some(f) = &mut self.fire {
            f.step(&mut self.wreck, STEP);
            self.debris.soot = (f.flames.len() as f32 / 150.0).min(1.0);
            self.debris.burn(f, STEP);
            let now = self.wreck.take_changed();
            f.moved(&self.wreck, &now);
            if let Some(g) = &mut self.gas {
                g.feed(f, &self.wreck, &now);
                g.step(dev, queue, STEP);
            }
            self.moved.extend(now);
        }
        self.debris.hear(&self.wreck.events, &self.wreck.parts);
        self.debris.step(dev, queue, STEP);
        self.time += STEP;
    }

    /// What part `i` looks like by now.
    #[must_use]
    pub fn state(&self, i: usize) -> State {
        let fire = self.fire.as_ref();
        State {
            hidden: self.wreck.gone[i],
            broken: self.wreck.broken[i],
            wear: self.wreck.wear(i),
            burn: fire.map_or(0.0, |f| f.char(i)),
            glow: fire.map_or(0.0, |f| f.glow(i)),
            ..Default::default()
        }
    }

    /// Brings the picture up to date; `also` may change what a part looks like.
    ///
    /// # Errors
    /// When the painter was not given these parts first.
    pub fn show(
        &mut self,
        painter: &mut Painter,
        dev: &wgpu::Device,
        queue: &wgpu::Queue,
        b: &Building,
        also: impl Fn(usize, State) -> State,
    ) -> Result<(), ScatterError> {
        if self.grip.is_some() {
            painter.set_creature(dev, queue, &self.bones);
        }
        let mut changed = self.wreck.take_changed();
        changed.append(&mut self.moved);
        if let Some(f) = &self.fire {
            changed.extend(f.touched());
            painter.set_fire_light(queue, b, f, self.time);
        }
        changed.sort_unstable();
        changed.dedup();
        if self.shown.is_multiple_of(10) {
            let fallen = (0..self.wreck.parts.len()).filter(|&i| !self.wreck.gone[i] && !self.wreck.stands(i as u32));
            painter.litter(dev, queue, fallen.map(|i| &self.wreck.parts[i]))?;
        }
        self.shown += 1;
        painter.update(queue, &self.wreck.parts, changed, |i| also(i, self.state(i)))
    }

    /// Smoke, flames, dust and sparks over the lit picture.
    pub fn draw(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, lit: &Lit) {
        if let Some(g) = &mut self.gas {
            g.draw(dev, queue, enc, lit);
        }
        self.debris.draw(dev, queue, enc, lit);
    }
}
