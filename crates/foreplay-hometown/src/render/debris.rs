// SPDX-License-Identifier: MPL-2.0
//! What is too small to be a part: plaster dust, crumbs, splinters, glass and sparks, flown by
//! Iguazu on the graphics card. A [`Wreck`](crate::wreck::Wreck)'s events say where it comes from.

use super::{DEPTH, HDR, Lit, up};
use crate::assembly::Material;
use crate::ground::Ground;
use crate::parts::Part;
use crate::wreck::Event;
use bevy_math::Vec3;
use iguazu::{Camera, DrawSettings, HeightField, IguazuConfig, IguazuError, IguazuRenderer, IguazuSystem, Look, Particle, SunMap};

/// Most new particles of each sort in one step, so that a great blow stays affordable.
const MOST: [usize; 5] = [260, 2400, 700, 200, 60];

/// One sort of particle.
#[derive(Debug)]
struct Sort {
    system: IguazuSystem,
    painter: IguazuRenderer,
    cfg: IguazuConfig,
    draw: DrawSettings,
    fresh: Vec<Particle>,
}

/// Everything in the air.
#[derive(Debug)]
pub struct Debris {
    /// Dust, crumbs, sparks, flames, smoke.
    sorts: [Sort; 5],
    seed: u32,
    time: f32,
}

/// The colour of what a material leaves behind, and how much of it is dust (0 to 1).
fn powder(m: Material) -> ([f32; 3], f32) {
    match m {
        Material::Drywall | Material::CeilingTile => ([0.72, 0.70, 0.66], 1.0),
        Material::Concrete => ([0.44, 0.42, 0.39], 0.9),
        Material::Brick => ([0.42, 0.22, 0.15], 0.8),
        Material::Tile | Material::Ceramic => ([0.68, 0.66, 0.62], 0.5),
        Material::Siding => ([0.50, 0.49, 0.46], 0.5),
        Material::Shingle | Material::Underlay | Material::Membrane => ([0.10, 0.10, 0.10], 0.35),
        Material::Insulation => ([0.72, 0.42, 0.45], 0.3),
        Material::Osb => ([0.46, 0.32, 0.18], 0.25),
        Material::Timber | Material::Oak | Material::Laminate => ([0.55, 0.39, 0.22], 0.2),
        _ => ([0.35, 0.33, 0.31], 0.08),
    }
}

const fn metal(m: Material) -> bool {
    matches!(m, Material::Steel | Material::MetalStud | Material::Copper)
}

impl Debris {
    /// Crumbs come to rest on `ground`.
    ///
    /// # Errors
    /// When the graphics card cannot make the particle systems.
    pub fn new(dev: &wgpu::Device, queue: &wgpu::Queue, ground: &Ground) -> Result<Self, IguazuError> {
        // Iguazu is Y up, so the rows run against the building's Y
        let (n, step) = (257usize, 0.5f32);
        let (from, z) = ground.grid(n, step);
        let field = HeightField {
            width: n as u32,
            depth: n as u32,
            origin_xz: [from.x, -(from.y + (n - 1) as f32 * step)],
            cell: step,
            heights: (0..n).rev().flat_map(|j| z[j * n..(j + 1) * n].iter().copied()).collect(),
        };
        let sort = |room, rest, look, cfg, draw| -> Result<Sort, IguazuError> {
            let mut system = IguazuSystem::new(dev, room, rest)?;
            system.set_height_field(dev, queue, &field)?;
            let painter = IguazuRenderer::new(dev, &system, look, HDR, DEPTH)?;
            Ok(Sort { system, painter, cfg, draw, fresh: Vec::new() })
        };
        let floor = IguazuConfig { floor_y: -50.0, ..Default::default() };
        Ok(Self {
            sorts: [
                sort(
                    12_000,
                    1,
                    Look::Dust,
                    IguazuConfig { gravity: [0.0, -0.35, 0.0], drag: 1.9, curl_amplitude: 2.2, curl_frequency: 0.5, restitution: 0.0, friction: 0.05, ..floor },
                    DrawSettings { opacity: 0.42, ..Default::default() },
                )?,
                sort(
                    60_000,
                    1,
                    Look::Lit,
                    IguazuConfig { drag: 0.25, restitution: 0.22, friction: 0.55, ..floor },
                    DrawSettings { lumpiness: 1.0, stretch: 0.006, ..Default::default() },
                )?,
                sort(8_000, 1, Look::Glow, IguazuConfig { drag: 0.5, restitution: 0.45, ..floor }, DrawSettings { stretch: 0.03, ..Default::default() })?,
                sort(
                    30_000,
                    1,
                    Look::Flame,
                    IguazuConfig { gravity: [0.0, 5.0, 0.0], drag: 2.4, curl_amplitude: 3.0, curl_frequency: 1.4, ..floor },
                    DrawSettings { opacity: 0.75, ..Default::default() },
                )?,
                sort(
                    9_000,
                    1,
                    Look::Dust,
                    IguazuConfig { gravity: [0.0, 2.6, 0.0], drag: 0.9, curl_amplitude: 1.5, curl_frequency: 0.35, ..floor },
                    DrawSettings { opacity: 0.5, ..Default::default() },
                )?,
            ],
            seed: 1,
            time: 0.0,
        })
    }

    fn rnd(&mut self) -> f32 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        self.seed as f32 / u32::MAX as f32
    }

    fn ball(&mut self) -> Vec3 {
        Vec3::new(self.rnd(), self.rnd(), self.rnd()) * 2.0 - Vec3::ONE
    }

    fn throw(&mut self, sort: usize, at: Vec3, v: Vec3, life: f32, colour: [f32; 3], radius: f32) {
        if self.sorts[sort].fresh.len() < MOST[sort] {
            self.sorts[sort].fresh.push(Particle::new(up(at).into(), up(v).into(), life, colour, radius));
        }
    }

    /// A puff of dust about `size` metres wide.
    pub fn puff(&mut self, at: Vec3, v: Vec3, size: f32, colour: [f32; 3]) {
        let life = 2.5 + 3.5 * self.rnd();
        let drift = self.ball() * 0.5;
        let size = size * (0.7 + 0.6 * self.rnd());
        self.throw(0, at, v + drift, life, colour, size);
    }

    fn crumbs(&mut self, at: Vec3, spread: Vec3, v: Vec3, n: f32, colour: [f32; 3], radius: f32) {
        let n = (n + self.rnd()) as usize;
        for _ in 0..n {
            let p = at + self.ball() * spread;
            let kick = self.ball() * 1.6 + Vec3::Z * (0.8 * self.rnd());
            let r = radius * (0.35 + self.rnd() * self.rnd() * 1.6);
            let shade = 0.8 + 0.4 * self.rnd();
            let life = 14.0 + 8.0 * self.rnd();
            self.throw(1, p, v + kick, life, colour.map(|c| c * shade), r);
        }
    }

    /// Sparks fly from metal that tears and from wires that short.
    pub fn sparks(&mut self, at: Vec3, n: usize, colour: [f32; 3]) {
        for _ in 0..n {
            let v = self.ball() * 4.5 + Vec3::Z * 1.5;
            let life = 0.3 + 0.8 * self.rnd() * self.rnd();
            let radius = 0.006 + 0.006 * self.rnd();
            self.throw(2, at, v, life, colour, radius);
        }
    }

    /// Turns what happened in the last step into particles.
    pub fn hear(&mut self, events: &[Event], parts: &[Part]) {
        // too many to show them all: take a fair share from everywhere
        let every = (events.len() / 500).max(1);
        let from = self.seed as usize % every;
        for (i, e) in events.iter().enumerate() {
            let whole = matches!(e, Event::Shatter { .. } | Event::Crumble { .. } | Event::Ash { .. });
            if !whole && i % every != from {
                continue;
            }
            match *e {
                Event::Crack { at, material, area } => {
                    let (c, dusty) = powder(material);
                    if self.rnd() < dusty * 0.55 {
                        self.puff(at, Vec3::ZERO, 0.22 + 0.5 * dusty, c);
                    }
                    self.crumbs(at, Vec3::splat(0.08), Vec3::ZERO, 1.0 + (area * 400.0).min(5.0), c, 0.011);
                    if metal(material) && self.rnd() < 0.25 {
                        let c = if material == Material::Copper { [9.0, 14.0, 26.0] } else { [22.0, 11.0, 3.0] };
                        self.sparks(at, 14, c);
                    }
                }
                Event::Shatter { part, velocity } => {
                    let p = &parts[part as usize];
                    let n = (p.half.x * p.half.z * 4.0 * 90.0).max(p.volume() * 9000.0).min(220.0);
                    self.crumbs(p.center, p.reach(), velocity * 0.5, n, [0.55, 0.68, 0.66], 0.011);
                }
                Event::Crumble { part, velocity } => {
                    let p = &parts[part as usize];
                    let (c, dusty) = powder(p.material);
                    self.crumbs(p.center, p.reach(), velocity * 0.6, (p.volume() * 14_000.0).min(70.0), c, 0.02);
                    if self.rnd() < 0.25 + dusty * 0.5 {
                        self.puff(p.center, velocity * 0.4, 0.8, c);
                    }
                }
                Event::Ash { part } => {
                    let p = &parts[part as usize];
                    self.crumbs(p.center, p.reach(), Vec3::ZERO, (p.volume() * 3000.0).min(12.0), [0.05, 0.045, 0.04], 0.016);
                    if self.rnd() < 0.3 {
                        self.sparks(p.center, 5, [9.0, 3.0, 0.5]);
                    }
                }
                Event::Impact { at, material, force } => {
                    let (c, dusty) = powder(material);
                    let hard = (force / 30_000.0).min(1.0);
                    if self.rnd() < (0.1 + hard) * (0.15 + dusty) {
                        // what lies about is stirred up with it
                        let c = [c[0] * 0.5 + 0.28, c[1] * 0.5 + 0.26, c[2] * 0.5 + 0.23];
                        let away = self.ball() * Vec3::new(2.0, 2.0, 0.3);
                        self.puff(at, away, 0.5 + 0.9 * hard, c);
                    }
                }
            }
        }
    }

    /// Flames, embers and smoke of one step of a fire.
    #[cfg(feature = "collapse")]
    pub fn burn(&mut self, fire: &crate::fire::Fire, dt: f32) {
        let n = fire.flames.len();
        if n == 0 {
            return;
        }
        // the brighter the flame the more often it is picked
        let licks = ((n as f32 * 9.0 + 90.0) * dt).min(MOST[3] as f32);
        let licks = (licks + self.rnd()) as usize;
        for _ in 0..licks {
            let f = fire.flames[((self.rnd() * n as f32) as usize).min(n - 1)];
            let k = (f.power / 60.0).clamp(0.15, 1.6);
            if self.rnd() > k {
                continue;
            }
            let hot = self.rnd();
            let colour = [1.2 + 1.5 * hot; 3];
            let at = f.at + self.ball() * 0.12;
            let life = (0.35 + 0.5 * self.rnd()) * (0.8 + 0.3 * k);
            let v = Vec3::Z * (0.7 + 0.8 * self.rnd());
            let size = (0.20 + 0.34 * self.rnd() * self.rnd()) * (0.6 + 0.6 * k);
            self.throw(3, at, v, life, colour, size);
            if self.rnd() < 0.012 {
                let v = self.ball() * 0.8 + Vec3::Z * 2.4;
                let life = 1.2 + 1.5 * self.rnd();
                self.throw(2, at, v, life, [16.0, 5.0, 0.8], 0.010);
            }
            // smoke leaves where nothing holds it down
            if self.rnd() < 0.42 && fire.open_above(at + Vec3::Z * 0.3) {
                let grey = 0.035 + 0.06 * self.rnd();
                let life = 5.0 + 5.0 * self.rnd();
                let size = 0.6 + 0.9 * self.rnd();
                let v = self.ball() * 0.4 + Vec3::Z * 1.6;
                self.throw(4, at + Vec3::Z * 0.8, v, life, [grey * 1.1, grey, grey * 0.95], size);
            }
        }
    }

    /// Flies everything `dt` seconds on.
    pub fn step(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, dt: f32) {
        self.time += dt;
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("hometown debris") });
        for s in &mut self.sorts {
            if !s.fresh.is_empty() {
                s.system.emit(queue, &s.fresh);
                s.fresh.clear();
            }
            s.system.step(queue, &mut enc, &s.cfg, dt, self.time);
        }
        queue.submit([enc.finish()]);
    }

    /// Draws over the lit picture; made for the last argument of [`Painter::draw`](super::Painter::draw).
    pub fn draw(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, lit: &Lit) {
        let (cam, day) = (lit.camera, lit.day);
        let row = |r: usize| Vec3::new(cam.view_proj[0][r], cam.view_proj[1][r], cam.view_proj[2][r]).normalize().to_array();
        let camera = Camera { view_proj: cam.view_proj, eye: cam.position, right: row(0), up: row(1) };
        for s in &mut self.sorts {
            s.painter.set_sun_map(dev, &s.system, Some(SunMap { view_proj: lit.sun_vp, depth: lit.sun_map }));
            let light = DrawSettings {
                sun_dir: up(day.sun).normalize().into(),
                sun_color: day.sun_colour.into(),
                sky_color: (day.sky * 0.6 + day.horizon * 0.35).into(),
                ground_color: (day.horizon * 0.22).into(),
                ..s.draw
            };
            s.painter.prepare(queue, &camera, &light);
        }
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("hometown debris"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: lit.colour,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: lit.depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        for k in [1, 4, 0, 3, 2] {
            self.sorts[k].painter.draw_live(&self.sorts[k].system, &mut pass);
        }
    }
}
