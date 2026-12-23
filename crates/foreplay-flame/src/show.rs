// SPDX-License-Identifier: MPL-2.0
//! Five scenes and a stage to show them on, for the film program and the browser page.

use crate::blast::Blast;
use crate::breath::Breath;
use crate::gas::{Gas, MOST_SOURCES, Nature, Puff, Room, Solid, Source};
use crate::eiffel::{CLOUD, Eiffel};
use crate::flakes::{Flake, Flakes, Sight};
use crate::frame::Frame;
use crate::iron::Iron;
use bevy_math::{Mat4, Vec3};
use foreplay_ground::{Air, Body, Tornado, Wind};
use foreplay_veil::{Drawn, Look, SURFACE_WGSL, Shot, Veil};

pub const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Numbers {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    sun: [f32; 4],
    sun_colour: [f32; 4],
    sky: [f32; 4],
    size: [f32; 4],
    storm: [f32; 4],
}

/// What happens in a film.
#[derive(Debug)]
pub struct Scene {
    pub gas: Gas,
    /// The wind around it all: the gas feels it, and blasts and breath add to it.
    pub air: Air,
    whirl: Option<Tornado>,
    pub look: Look,
    pub eye: Vec3,
    pub target: Vec3,
    /// Degrees, up and down.
    angle: f32,
    sun: Vec3,
    /// Ground: 0 dry earth, 1 asphalt.
    ground: f32,
    blocks: Vec<([f32; 3], [f32; 3], [f32; 3])>,
    mast: Frame,
    /// When each one goes off.
    blasts: Vec<(f32, Blast)>,
    breath: Option<Breath>,
    /// Where the breath is pointed; by itself it sways.
    pub aim: Option<Vec3>,
    fire: Vec<Source>,
    tower: Option<Tower>,
    eiffel: Option<Eiffel>,
    flakes: Flakes,
    dice: u32,
    seed: u32,
}

/// A lattice mast 20 m high, five storeys of legs, rings and crossed braces, at x = 6.
pub fn mast() -> Frame {
    let mut f = Frame::default();
    let corner = |k: usize, y: f32| {
        let wide = 3.6 - y * 0.11;
        Vec3::new(6.0 + if k == 0 || k == 3 { -wide } else { wide }, y, if k < 2 { -wide } else { wide })
    };
    let mut below = [0, 1, 2, 3].map(|k| f.joint(corner(k, 0.0), true));
    for level in 1..=5 {
        let above = [0, 1, 2, 3].map(|k| f.joint(corner(k, level as f32 * 4.0), false));
        for k in 0..4 {
            let l = (k + 1) % 4;
            f.member(below[k], above[k], 0.16, 0.008, 3);
            f.member(above[k], above[l], 0.09, 0.006, 3);
            f.member(below[k], above[l], 0.07, 0.005, 4);
            f.member(below[l], above[k], 0.07, 0.005, 4);
        }
        below = above;
    }
    // what it carries up there: arms and wires
    for j in below {
        f.joints[j].load = 900.0;
    }
    f
}

/// Seconds the tower has burned when the scene opens, and when the charges go off.
const TOWER_BURNED: f32 = 7.0;
const TOWER_STANDS: f32 = 8.6;

/// A stand-in for a tower that is brought down: a block that goes into its own dust. The real thing
/// is `foreplay-hometown`'s business; this only shows what the dust does.
#[derive(Debug)]
struct Tower {
    half: Vec3,
    fallen: f32,
    speed: f32,
    dice: u32,
}

impl Tower {
    fn dice(&mut self) -> f32 {
        self.dice = self.dice.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.dice >> 8) as f32 / 16_777_216.0
    }

    /// A place on the outline, `k` = 0..1 around, and the way out of it.
    fn edge(&self, k: f32) -> (Vec3, Vec3) {
        let (x, z) = (self.half.x, self.half.z);
        let long = k * 4.0 * (x + z);
        match long {
            l if l < 2.0 * x => (Vec3::new(l - x, 0.0, z), Vec3::Z),
            l if l < 2.0 * (x + z) => (Vec3::new(x, 0.0, z - (l - 2.0 * x)), Vec3::X),
            l if l < 2.0 * (2.0 * x + z) => (Vec3::new(x - (l - 2.0 * (x + z)), 0.0, -z), Vec3::NEG_Z),
            l => (Vec3::new(-x, 0.0, l - 2.0 * (2.0 * x + z) - z), Vec3::NEG_X),
        }
    }

    /// It has been burning on some floors. The fires go down with it and burn on in the rubble.
    fn burn(&self, t: f32, sources: &mut Vec<Source>) {
        let tall = self.half.y * 2.0;
        let up = (t / 1.5).min(1.0);
        // place round the outline, height, size
        for (i, (k, high, big)) in [
            (0.10, 0.62, 1.0),
            (0.24, 0.74, 0.8),
            (0.33, 0.50, 0.9),
            (0.60, 0.68, 1.0),
            (0.86, 0.80, 0.9),
            (0.04, 0.86, 0.7),
        ]
        .into_iter()
        .enumerate()
        {
            let (p, out) = self.edge(k);
            let y = high * tall - self.fallen;
            let buried = y < 6.0;
            let at = if buried {
                p * (0.5 + 0.12 * i as f32) + Vec3::Y * 9.0
            } else {
                p + out * 2.0 + Vec3::Y * y
            };
            let radius = 4.6 * big * (0.4 + 0.6 * up);
            sources.push(Source {
                velocity: out * 4.0 + Vec3::Y * 9.0,
                heat: 1050.0,
                fuel: 1.8 * up,
                soot: 5.0 * up,
                rate: 9.0,
                grip: 3.0,
                ragged: 1.0,
                rag_size: 2.6,
                ..Source::fire(at, radius, 1.0)
            });
        }
    }

    fn step(&mut self, t: f32, dt: f32, puffs: &mut Vec<Puff>) {
        let tall = self.half.y * 2.0;
        // charges at the columns of every sixth floor, from the bottom up
        for floor in 0..5 {
            let at = 0.2 + floor as f32 * 0.13;
            if t < at || t >= at + 0.1 {
                continue;
            }
            for i in 0..14 {
                let (p, out) = self.edge((i as f32 + 0.5) / 14.0);
                puffs.push(Puff { at: p + Vec3::Y * (5.0 + 18.0 * floor as f32) + out * 1.5, radius: 2.7, velocity: out * 16.0, drags: 30.0, dust: 1.6 * dt / 0.1, ..Puff::default() });
            }
        }
        if t < 1.0 || self.fallen >= tall {
            return;
        }
        self.speed += 6.4 * dt;
        self.fallen += self.speed * dt;
        let top = (tall - self.fallen).max(0.0);
        // each floor that comes down squeezes the air below it out at the foot, dust and all
        let around = 4.0 * (self.half.x + self.half.z);
        let out_speed = self.speed * 4.0 * self.half.x * self.half.z / (around * 9.0);
        for _ in 0..160 {
            let k = self.dice();
            let (p, out) = self.edge(k);
            // gusts come out here and there, not all along the wall
            let ray = 0.35 + 1.5 * (0.5 + 0.5 * (k * 57.0 + (t * 1.7).sin() * 2.0).sin()) * (0.5 + 0.5 * (k * 23.0 + 1.3 + t * 0.9).sin());
            let up = self.dice();
            let aside = Vec3::new(self.dice() - 0.5, 0.0, self.dice() - 0.5);
            let v = (out + aside * 0.8) * out_speed * ray * 1.5 + Vec3::Y * out_speed * 0.9 * up * ray;
            puffs.push(Puff { at: p + out * 3.0 + Vec3::Y * (1.0 + 11.0 * up), radius: 5.5, velocity: v, drags: 130.0, dust: 1.15 * self.speed * ray * dt, ..Puff::default() });
        }
        // broken walls trail dust on the way down
        for _ in 0..60 {
            let k = self.dice();
            let (p, out) = self.edge(k);
            let y = self.dice().powi(2) * top;
            puffs.push(Puff { at: p + out * 1.5 + Vec3::Y * y, radius: 4.0, velocity: out * 3.0 - Vec3::Y * self.speed * 0.8, drags: 70.0, dust: 0.12 * self.speed * dt, ..Puff::default() });
        }
        // the roof draws the air down after it, or the dust would stay hanging where the tower was
        for _ in 0..90 {
            let at = Vec3::new((self.dice() * 2.4 - 1.2) * self.half.x, top + 9.0 * self.dice(), (self.dice() * 2.6 - 1.3) * self.half.z);
            puffs.push(Puff { at, radius: 5.5, velocity: Vec3::NEG_Y * self.speed, drags: 160.0, ..Puff::default() });
        }
    }
}

impl Scene {
    /// `petrol`, `fire`, `breath`, `collapse` or `eiffel`, with `cells` cells along the longest side.
    #[must_use]
    pub fn new(dev: &wgpu::Device, queue: &wgpu::Queue, name: &str, cells: u32) -> Self {
        let sun = Vec3::new(-0.55, 0.62, 0.45);
        let gas = |size: Vec3, cells| (Gas::new(dev, Room::on_ground(Vec3::ZERO, size, cells)), Flakes::new(dev, HDR));
        let mut s = match name {
            "petrol" => Self::plain(gas(Vec3::new(44.0, 52.0, 44.0), cells), Vec3::new(6.0, 2.2, 62.0), Vec3::new(0.0, 11.0, 0.0), 40.0, sun),
            "fire" => Self::plain(gas(Vec3::new(7.0, 11.0, 7.0), cells), Vec3::new(2.0, 1.7, 12.5), Vec3::new(0.0, 3.0, 0.0), 40.0, sun),
            "breath" => Self::plain(gas(Vec3::new(64.0, 32.0, 28.0), cells), Vec3::new(-2.0, 4.0, 44.0), Vec3::new(-3.0, 9.5, 0.0), 37.0, sun),
            "collapse" => Self::plain(gas(Vec3::new(300.0, 190.0, 300.0), cells), Vec3::new(60.0, 22.0, 260.0), Vec3::new(0.0, 42.0, 0.0), 40.0, sun),
            "eiffel" => Self::plain(gas(Vec3::new(230.0, 420.0, 230.0), cells), Vec3::new(31.0, 4.0, 455.0), Vec3::new(-4.0, 196.0, 0.0), 57.0, sun),
            _ => panic!("no scene {name}"),
        };
        match name {
            "petrol" => {
                s.blasts.push((0.1, Blast::new(Vec3::Y * 1.5, 11.0, Some(0.0), 5)));
                s.gas.nature = Nature::sized(18.0);
                s.gas.wind = Vec3::new(1.5, 0.0, 0.0);
                s.gas.cycles = 2;
                s.blocks = vec![([-15.0, 1.3, 9.0], [3.0, 1.3, 1.2], [0.42, 0.11, 0.07]), ([15.0, 1.6, -6.0], [1.2, 1.6, 4.0], [0.20, 0.24, 0.26])];
            }
            "fire" => {
                s.gas.nature = Nature::sized(1.5);
                s.gas.wind = Vec3::new(0.6, 0.0, 0.0);
                s.ground = 1.0;
                s.fire = vec![Source { from: Vec3::new(-0.7, 0.15, 0.0), to: Vec3::new(0.7, 0.15, 0.0), ..Source::fire(Vec3::ZERO, 0.75, 1.0) }];
                s.sun = Vec3::new(-0.75, 0.25, 0.45);
            }
            "breath" => {
                s.gas.nature = Nature { soot: 1.1, ..Nature::sized(5.0) };
                s.gas.wind = Vec3::new(0.0, 0.0, 0.8);
                s.gas.cycles = 2;
                s.breath = Some(Breath { mouth: Vec3::new(-29.0, 12.0, 0.0), towards: Vec3::X, reach: 48.0, mouth_radius: 0.9, open: 0.0 });
                // a lattice pylon in the way
                s.mast = mast();
            }
            "eiffel" => {
                s.gas.nature = Nature { soot: 0.5, soot_burns: 3.0, burn: 4.5, ..Nature::sized(24.0) };
                s.gas.wind = Vec3::new(-3.0, 0.0, 1.0);
                s.gas.cycles = 2;
                s.ground = 2.0;
                s.look.fire = 2.6;
                s.eiffel = Some(Eiffel::new());
            }
            _ => {
                // storeys coming down inside their own plan, floor after floor
                s.gas.wind = Vec3::new(5.0, 0.0, 1.0);
                // burning furniture, carpets and cables: nearly black
                s.look.soot = Vec3::new(0.10, 0.095, 0.09);
                s.look.dust = Vec3::new(0.90, 0.86, 0.80);
                s.gas.nature = Nature { stir: 26.0, stir_cells: 3.0, swirl: 0.8, ..Nature::sized(30.0) };
                s.gas.cycles = 2;
                s.tower = Some(Tower { half: Vec3::new(21.0, 50.0, 13.0), fallen: 0.0, speed: 0.0, dice: 1 });
                s.blocks.push(([0.0, 50.0, 0.0], [21.0, 50.0, 13.0], [0.52, 0.45, 0.37]));
                for (x, z, h, w) in [(-85.0, -30.0, 34.0, 18.0), (88.0, -20.0, 46.0, 20.0), (-20.0, -95.0, 60.0, 24.0), (62.0, -100.0, 38.0, 22.0), (-95.0, 45.0, 20.0, 16.0)] {
                    s.blocks.push(([x, h * 0.5, z], [w, h * 0.5, w * 0.8], [0.40, 0.35, 0.30]));
                }
            }
        }
        s.air.wind = Wind { velocity: [s.gas.wind.x, s.gas.wind.z], gusts: 0.5, ..Wind::default() };
        let solids: Vec<Solid> = s.blocks.iter().map(|b| Solid { centre: b.0.into(), half: b.1.into(), turn: Default::default() }).collect();
        s.gas.set_solids(queue, &solids);
        if s.tower.is_some() {
            for _ in 0..(TOWER_BURNED * 20.0) as u32 {
                s.step(dev, queue, 1.0 / 20.0);
            }
        }
        s
    }

    fn plain((gas, flakes): (Gas, Flakes), eye: Vec3, target: Vec3, angle: f32, sun: Vec3) -> Self {
        Self { gas, air: Air::default(), whirl: None, look: Look::default(), eye, target, angle, sun: sun.normalize(), ground: 0.0, blocks: Vec::new(), mast: Frame::default(), blasts: Vec::new(), breath: None, aim: None, fire: Vec::new(), tower: None, eiffel: None, flakes, dice: 7, seed: 5 }
    }

    /// Sets something off at a place on the ground.
    pub fn boom(&mut self, at: Vec3, radius: f32) {
        self.seed += 1;
        self.blasts.push((self.gas.time(), Blast::new(at + Vec3::Y * radius * 0.14, radius, Some(0.0), self.seed)));
    }

    /// A whirlwind over the middle of the scene, or none.
    pub fn whirl(&mut self, on: bool) {
        // the storm brings its own
        let on = on && self.eiffel.is_none();
        let r = self.gas.room();
        let tall = r.cells.y as f32 * r.cell;
        self.whirl = on.then(|| Tornado { foot: [0.0; 3], tall: tall * 1.3, core: tall * 0.055, speed: 3.2 * tall.sqrt(), walk: [0.0; 2], time: self.gas.time() });
    }

    /// Something as big as a tenth of the scene sweeps through the air from one place in the picture
    /// to another in `dt` seconds, and the air goes along with it.
    pub fn sweep(&mut self, from: [f32; 2], to: [f32; 2], shape: f32, dt: f32) {
        let back = self.view(shape).inverse();
        let ahead = (self.target - self.eye).normalize();
        // on the upright plane through what the camera looks at
        let place = |[u, v]: [f32; 2]| {
            let d = (back.project_point3(Vec3::new(u * 2.0 - 1.0, 1.0 - v * 2.0, 0.5)) - self.eye).normalize();
            self.eye + d * ((self.target - self.eye).dot(ahead) / d.dot(ahead).max(0.1))
        };
        let (a, b) = (place(from), place(to));
        let r = self.gas.room();
        let radius = r.cells.y as f32 * r.cell * 0.07;
        let velocity = ((b - a) / dt.max(1e-3)).clamp_length_max(radius * 12.0);
        self.air.stir(&Body { at: b.to_array(), velocity: velocity.to_array(), area: 2.0 * radius * radius, mass: 1.0 }, 0.15);
    }

    /// Where the ray through a place in the picture (0..1 from the top left) meets the ground, or
    /// for a breath the plane it is blown along.
    #[must_use]
    pub fn point(&self, u: f32, v: f32, shape: f32) -> Option<Vec3> {
        let back = self.view(shape).inverse();
        let far = back.project_point3(Vec3::new(u * 2.0 - 1.0, 1.0 - v * 2.0, 0.5));
        let d = (far - self.eye).normalize();
        if self.breath.is_some() {
            let k = -self.eye.z / d.z;
            return (k > 0.0).then(|| self.eye + d * k);
        }
        let k = -self.eye.y / d.y;
        (d.y < 0.0 && k < 2000.0).then(|| self.eye + d * k)
    }

    /// Walks the camera round what it looks at.
    pub fn orbit(&mut self, turn: f32, rise: f32, nearer: f32) {
        let away = self.eye - self.target;
        let far = (away.length() * nearer).clamp(self.gas.room().cell * 12.0, 1500.0);
        let across = away.x.hypot(away.z);
        let (a, b) = (away.x.atan2(away.z) + turn, (away.y.atan2(across) + rise).clamp(-0.5, 1.4));
        self.eye = self.target + Vec3::new(a.sin() * b.cos(), b.sin(), a.cos() * b.cos()) * far;
        self.eye.y = self.eye.y.max(self.gas.room().cell * 2.0);
    }

    /// `shape` is width over height.
    #[must_use]
    #[allow(deprecated)]
    fn view(&self, shape: f32) -> Mat4 {
        // a picture taller than wide shows as much sideways as a square one
        let angle = 2.0 * ((self.angle.to_radians() * 0.5).tan() / shape.min(1.0)).atan();
        Mat4::perspective_infinite_reverse_rh(angle, shape, 0.1) * Mat4::look_at_rh(self.eye, self.target, Vec3::Y)
    }

    pub fn step(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, dt: f32) {
        let t = self.gas.time();
        let mut sources = self.fire.clone();
        for s in &mut sources {
            // lit at one end; the flames run along the fuel
            let k = (t / 1.3).min(1.0);
            let k = k * k * (3.0 - 2.0 * k);
            s.to = s.from.lerp(s.to, k);
            s.radius = s.radius.map(|r| r * (0.3 + 0.7 * k));
            s.rag_size *= 0.4 + 0.6 * k;
        }
        let mut puffs = Vec::new();
        let mut loose = Vec::new();
        let mut seed = self.dice;
        let mut dice = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 16_777_216.0
        };
        self.blasts.retain(|(_, b)| !b.spent());
        for (_, b) in self.blasts.iter_mut().filter(|(at, _)| t >= *at) {
            let (mut bursts, mut trails) = (Vec::new(), Vec::new());
            if b.age() == 0.0 {
                self.air.puffs.extend(b.draft());
            }
            // scraps of what blew up, burnt through
            if (0.05..0.9).contains(&b.age()) {
                for _ in 0..(1700.0 * dt) as usize {
                    let out = Vec3::new(dice() * 2.0 - 1.0, dice() * 1.2, dice() * 2.0 - 1.0).normalize_or(Vec3::Y);
                    let size = b.radius * (0.004 + 0.012 * dice().powi(3));
                    let mut f = Flake::new(b.at + out * b.radius * (0.2 + 0.5 * dice()), out * (b.radius / 3.0).sqrt() * (6.0 + 26.0 * dice()), size, 1050.0 + 500.0 * dice(), 3.0 + 6.0 * dice(), dice());
                    // splinters fly out of the fireball, flakes stay in its smoke
                    if dice() < 0.6 {
                        f.sinks = 9.0 + 20.0 * dice();
                    }
                    loose.push(f);
                }
            }
            b.feed(dt, &mut bursts, &mut trails);
            sources.extend(bursts.into_iter().map(Source::from));
            puffs.extend(trails.into_iter().map(Puff::from));
        }
        if let Some(b) = &mut self.breath {
            // it coughs before it roars
            let start = ((t - 0.1) * 1.6).clamp(0.0, 1.0);
            let coughs = 1.0 - 0.45 * (1.0 - start) * (1.0 + (t * 41.0).sin());
            b.open = start * coughs * if self.aim.is_some() { 1.0 } else { ((6.0 - t) * 2.0).clamp(0.0, 1.0) };
            // the head sways, unless someone steers it
            b.towards = self.aim.map_or(Vec3::new(1.0, -0.10 + 0.06 * (t * 0.9).sin(), 0.05 * (t * 1.3).sin()), |a| a - b.mouth);
            sources.extend(b.source());
            self.air.puffs.extend(b.draft(t, t + dt));
            let b = *b;
            self.mast.step(dt, 25.0, 0.0, |p| {
                let g = b.gust(p);
                (g.temperature, g.speed)
            });
        }
        if let Some(t_) = &mut self.tower {
            let fires = sources.len();
            t_.burn(t, &mut sources);
            for f in &sources[fires..] {
                for _ in 0..(16.0 * dt + dice()) as usize {
                    let aside = Vec3::new(dice() - 0.5, dice() - 0.5, dice() - 0.5) * f.radius[0];
                    loose.push(Flake::new(f.from + aside, f.velocity, 0.10 + 0.35 * dice().powi(3), 900.0 + 400.0 * dice(), 6.0 + 8.0 * dice(), dice()));
                }
            }
            t_.step(t - TOWER_STANDS, dt, &mut puffs);
            self.blocks[0].0[1] = t_.half.y - t_.fallen;
        }
        self.air.step(dt);
        let many = self.air.puffs.len();
        if let Some(e) = &mut self.eiffel {
            sources.extend(e.whirl(t, dt));
            sources.extend(e.smoulder(t, 9.min(MOST_SOURCES - sources.len().min(MOST_SOURCES))));
            // the storm's own wind takes over from the whirl's and carries the smoke off
            let k = ((t - crate::eiffel::LIFTS) / 4.0).clamp(0.0, 1.0);
            self.air.wind.velocity = [-3.0 - 7.0 * k, 1.0 + 2.0 * k];
            loose.extend(e.flakes(t, dt, &mut dice));
            // The first ash comes down in the park, too: finger-long scraps close to the camera.
            // From that high it would take minutes.
            let many = 650.0 * ((t - 7.0) / 5.0).clamp(0.0, 1.0);
            for _ in 0..(many * dt + dice()) as usize {
                let ahead = (self.target - self.eye).normalize();
                let side = ahead.cross(Vec3::Y).normalize();
                let far = 2.0 + 22.0 * dice();
                let at = self.eye + ahead * far + side * (dice() - 0.5) * far * 1.9 + Vec3::Y * (dice() - 0.3) * far * 1.1;
                let mut f = Flake::new(at.max(Vec3::new(f32::MIN, 0.3, f32::MIN)), Vec3::new(-2.0, -1.2, 0.5), 0.010 + 0.034 * dice().powi(2), 300.0 + if dice() < 0.05 { 750.0 } else { 0.0 }, 3.0 + 4.0 * dice(), dice());
                f.ash = dice().powi(2);
                loose.push(f);
            }
            e.step(t, dt);
            self.air.puffs.extend(e.fire.puffs(9));
        }
        if let Some(w) = &mut self.whirl {
            w.step(dt);
            self.air.puffs.extend(w.puffs(8));
        }
        self.gas.feel(&self.air);
        // the whirl is made anew every step
        self.air.puffs.truncate(many);
        self.gas.step(dev, queue, dt, &sources, &puffs);
        self.flakes.step(dev, queue, &self.gas, dt, &loose);
        self.dice = seed;
    }
}

/// Ground, blocks and bars with the gas in front, developed like film.
#[allow(missing_debug_implementations)]
pub struct Stage {
    size: (u32, u32),
    numbers: wgpu::Buffer,
    blocks: wgpu::Buffer,
    rods: wgpu::Buffer,
    balls: wgpu::Buffer,
    scene: wgpu::RenderPipeline,
    develop: wgpu::RenderPipeline,
    scene_group: wgpu::BindGroup,
    develop_group: wgpu::BindGroup,
    storm_line: wgpu::RenderPipeline,
    storm_group: wgpu::BindGroup,
    storm: wgpu::TextureView,
    hdr: wgpu::TextureView,
    depth: wgpu::TextureView,
    iron: Option<Iron>,
}

/// How far the lens is opened by day.
const DAY: f32 = 1.35;
const MOST_RODS: usize = 4096;
/// The same number stands in `stage.wgsl`.
const STORM_SHRINK: u32 = 3;

/// Middle and radius of a ball that holds all of `rods`.
fn ball(rods: &[[f32; 12]]) -> [f32; 4] {
    let ends = || rods.iter().flat_map(|r| [(Vec3::new(r[0], r[1], r[2]), r[3]), (Vec3::new(r[4], r[5], r[6]), r[3])]);
    let low = ends().fold(Vec3::MAX, |m, (p, _)| m.min(p));
    let high = ends().fold(Vec3::MIN, |m, (p, _)| m.max(p));
    let mid = (low + high) * 0.5;
    mid.extend(ends().fold(0.0, |m: f32, (p, r)| m.max(p.distance(mid) + r)) + 1e-3).to_array()
}

impl Stage {
    /// `target` is the format of the finished picture.
    #[must_use]
    pub fn new(dev: &wgpu::Device, veil: &Veil, size: (u32, u32), target: wgpu::TextureFormat) -> Self {
        let buffer = |size, usage| dev.create_buffer(&wgpu::BufferDescriptor { label: Some("stage"), size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let numbers = buffer(size_of::<Numbers>() as u64, wgpu::BufferUsages::UNIFORM);
        let blocks = buffer(48 * 64, wgpu::BufferUsages::STORAGE);
        let rods = buffer(48 * MOST_RODS as u64, wgpu::BufferUsages::STORAGE);
        let balls = buffer(16 * (MOST_RODS as u64 / 8 + 1), wgpu::BufferUsages::STORAGE);
        let texture = |format, usage, shrink: u32| {
            dev.create_texture(&wgpu::TextureDescriptor {
                label: Some("stage"),
                size: wgpu::Extent3d { width: size.0.div_ceil(shrink), height: size.1.div_ceil(shrink), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: usage | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
        };
        let hdr = texture(HDR, wgpu::TextureUsages::TEXTURE_BINDING, 1).create_view(&Default::default());
        let storm = texture(HDR, wgpu::TextureUsages::TEXTURE_BINDING, STORM_SHRINK).create_view(&Default::default());
        let depth = texture(wgpu::TextureFormat::Depth32Float, wgpu::TextureUsages::TEXTURE_BINDING, 1).create_view(&Default::default());
        let lin = dev.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        let f = wgpu::ShaderStages::FRAGMENT;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: f, ty, count: None };
        let buf = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
        let read = buf(wgpu::BufferBindingType::Storage { read_only: true });
        let flat = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let scene_layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("stage"), entries: &[entry(0, buf(wgpu::BufferBindingType::Uniform)), entry(1, read), entry(2, read), entry(5, read), entry(6, flat), entry(7, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering))] });
        let storm_layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("stage storm"), entries: &[entry(0, buf(wgpu::BufferBindingType::Uniform))] });
        let develop_layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("develop"),
            entries: &[
                entry(3, flat),
                entry(4, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            ],
        });
        let code = format!("{}\n{}", SURFACE_WGSL.replace("VEIL_GROUP", "1"), include_str!("../shaders/stage.wgsl"));
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("stage"), source: wgpu::ShaderSource::Wgsl(code.into()) });
        let line = |entry, groups: &[Option<&wgpu::BindGroupLayout>], format, deep| {
            let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(entry), bind_group_layouts: groups, immediate_size: 0 });
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(),
                depth_stencil: deep,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some(entry), compilation_options: Default::default(), targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })] }),
                multiview_mask: None,
                cache: None,
            })
        };
        let deep = wgpu::DepthStencilState { format: wgpu::TextureFormat::Depth32Float, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Always), stencil: Default::default(), bias: Default::default() };
        let scene = line("fs", &[Some(&scene_layout), Some(veil.surface_layout())], HDR, Some(deep));
        let storm_line = line("storm_small", &[Some(&storm_layout)], HDR, None);
        let develop = line("develop", &[Some(&develop_layout)], target, None);
        let bind = |layout, all: &[(u32, wgpu::BindingResource<'_>)]| {
            let entries: Vec<_> = all.iter().map(|(b, r)| wgpu::BindGroupEntry { binding: *b, resource: r.clone() }).collect();
            dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries })
        };
        let scene_group = bind(&scene_layout, &[(0, numbers.as_entire_binding()), (1, blocks.as_entire_binding()), (2, rods.as_entire_binding()), (5, balls.as_entire_binding()), (6, wgpu::BindingResource::TextureView(&storm)), (7, wgpu::BindingResource::Sampler(&lin))]);
        let storm_group = bind(&storm_layout, &[(0, numbers.as_entire_binding())]);
        let develop_group = bind(&develop_layout, &[(3, wgpu::BindingResource::TextureView(&hdr)), (4, wgpu::BindingResource::Sampler(&lin))]);
        Self { size, numbers, blocks, rods, balls, scene, develop, scene_group, develop_group, storm_line, storm_group, storm, hdr, depth, iron: None }
    }

    /// Hands over the mesh of the Eiffel Tower, see [`Iron::new`]. Without it the scene shows the
    /// frame that carries it.
    pub fn iron(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, veil: &Veil, file: &[u8]) -> bool {
        self.iron = Iron::new(dev, queue, veil, &self.numbers, self.size, file);
        self.iron.is_some()
    }

    /// Draws one picture into `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&self, dev: &wgpu::Device, queue: &wgpu::Queue, veil: &Veil, drawn: &mut Drawn, s: &Scene, picture: u32, out: &wgpu::TextureView) {
        let (w, h) = (self.size.0 as f32, self.size.1 as f32);
        let view_proj = s.view(w / h);
        let angle = 2.0 * ((s.angle.to_radians() * 0.5).tan() / (w / h).min(1.0)).atan();
        let stormy = s.eiffel.is_some();
        let sun_colour = if stormy { Vec3::splat(0.004) } else { Vec3::new(3.6, 3.1, 2.5) * (0.35 + s.sun.y) };
        let sky = Vec3::new(0.55, 0.72, 1.0) * 0.55;
        let sky = if stormy { Vec3::new(0.80, 0.88, 1.0) * 0.50 } else { sky };
        // as a camera set to daylight would take it: a grey card out in the open comes out grey
        let card = sun_colour * 0.7 + sky;
        let set = Vec3::splat(card.element_sum() / 3.0) / card;
        let (sun_colour, sky) = if stormy { (sun_colour, sky) } else { (sun_colour * set * DAY, sky * set * DAY) };
        // the same film as the flames: less contrast than the eye sees
        let film = |t: f32| crate::steel::glow(t).max(Vec3::ZERO).powf(s.look.fire_contrast * 0.75);
        let mut rods: Vec<[f32; 12]> = Vec::new();
        let frame = s.eiffel.as_ref().map_or(&s.mast, |e| &e.frame);
        let bare = s.eiffel.is_none() || self.iron.is_none();
        for r in frame.struts.iter().filter(|r| bare && !r.parted) {
            let ([a, b], g) = (r.ends.map(|e| frame.joints[e].at), film(r.heat.temperature));
            rods.push([a.x, a.y, a.z, r.radius, b.x, b.y, b.z, 0.16, g.x, g.y, g.z, 0.0]);
        }
        for d in &frame.drops {
            let (e, g) = (d.at - d.velocity * if s.eiffel.is_some() { 0.05 } else { 0.012 }, film(d.temperature));
            // far off a drop is thinner than a pixel: it shows by its light alone
            let g = if s.eiffel.is_some() { g * 9.0 } else { g };
            rods.push([d.at.x, d.at.y, d.at.z, d.radius, e.x, e.y, e.z, 0.16, g.x, g.y, g.z, 0.0]);
        }
        rods.truncate(MOST_RODS);
        // neighbours in groups of eight, each in a ball, so that a ray only looks at rods it may meet
        rods.sort_by(|a, b| (a[1] + a[5]).total_cmp(&(b[1] + b[5])));
        let balls: Vec<[f32; 4]> = std::iter::once(&rods[..]).chain(rods.chunks(8)).map(ball).collect();
        let blocks: Vec<[f32; 12]> = s.blocks.iter().map(|(m, h, c)| [m[0], m[1], m[2], 0.0, h[0], h[1], h[2], 0.0, c[0], c[1], c[2], 0.0]).collect();
        let numbers = Numbers {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            eye: s.eye.extend(blocks.len() as f32).to_array(),
            sun: s.sun.extend(rods.len() as f32).to_array(),
            sun_colour: sun_colour.extend(s.ground).to_array(),
            sky: sky.extend(s.look.fire * 0.35).to_array(),
            size: [w, h, 2.0 * (angle * 0.5).tan() / h, s.gas.time()],
            storm: s.eiffel.as_ref().map_or([0.0; 4], |e| {
                let at = e.fire.spine(CLOUD);
                [at[0], at[2], Eiffel::cloud_glow(s.gas.time()), CLOUD]
            }),
        };
        queue.write_buffer(&self.numbers, 0, bytemuck::bytes_of(&numbers));
        if !blocks.is_empty() {
            queue.write_buffer(&self.blocks, 0, bytemuck::cast_slice(&blocks));
        }
        if !rods.is_empty() {
            queue.write_buffer(&self.rods, 0, bytemuck::cast_slice(&rods));
            queue.write_buffer(&self.balls, 0, bytemuck::cast_slice(&balls));
        }
        // Under the storm the light comes in low from the open rim of the sky, and down from the fire
        // in the cloud. The stage itself works that out from the cloud; the smoke gets it as a sun.
        let (sun, sun_colour, sky) = match &s.eiffel {
            Some(_) => (Vec3::new(-0.80, 0.22, 0.42).normalize(), Vec3::new(1.0, 0.91, 0.83) * 1.5, sky * 0.8 + Vec3::new(1.0, 0.36, 0.10) * 0.35 * Eiffel::cloud_glow(s.gas.time())),
            None => (s.sun, sun_colour, sky),
        };
        let ground = Vec3::new(0.28, 0.23, 0.18) * if stormy { 0.3 } else { 1.0 };
        let shot = Shot { view_proj, eye: s.eye, reversed_depth: true, sun, sun_colour, sky, ground, picture };
        let mut enc = dev.create_command_encoder(&Default::default());
        veil.prepare(dev, queue, &mut enc, &s.gas.volume(), &s.look, &shot, drawn);
        let attachment = |view| Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } });
        if stormy {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("storm"), color_attachments: &[attachment(&self.storm)], ..Default::default() });
            pass.set_pipeline(&self.storm_line);
            pass.set_bind_group(0, &self.storm_group, &[]);
            pass.draw(0..3, 0..1);
        }
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("stage"),
                color_attachments: &[attachment(&self.hdr)],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &self.depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
                ..Default::default()
            });
            pass.set_pipeline(&self.scene);
            pass.set_bind_group(0, &self.scene_group, &[]);
            pass.set_bind_group(1, drawn.surface(), &[]);
            pass.draw(0..3, 0..1);
        }
        if let (Some(e), Some(iron)) = (&s.eiffel, &self.iron) {
            let (joints, levels) = e.skeleton();
            iron.paint(queue, &mut enc, drawn.surface(), &joints, &levels, &self.hdr, &self.depth);
        }
        veil.draw(dev, &mut enc, &[drawn], &self.depth, &self.hdr);
        let sight = Sight { view_proj, eye: s.eye, pixel: numbers.size[2], sun, sun_colour, sky, ground };
        s.flakes.draw(dev, queue, &mut enc, &s.gas, &s.look, &sight, &self.depth, &self.hdr);
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: Some("develop"), color_attachments: &[attachment(out)], ..Default::default() });
            pass.set_pipeline(&self.develop);
            pass.set_bind_group(0, &self.develop_group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit([enc.finish()]);
    }
}
