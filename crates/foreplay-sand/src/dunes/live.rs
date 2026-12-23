// SPDX-License-Identifier: MPL-2.0
//! Sandways: a walk over dunes that never stop moving.
//!
//! The rims carry, the lee sides swallow, and all of it wanders. Someone in a cloak has to get from
//! flag to flag: whoever keeps going stays on top, whoever stops in loose sand goes down to the hips
//! and has to work themselves out before the sand keeps them. Ripples stand on firm sand and not on
//! loose sand, so the ground can be read.
//!
//! The dunes are solved apart from the picture ([`Mill`], in a browser on a worker of its own) and
//! glide from one state to the next. Tracks live on a fine square that goes along with the walker.

use bevy_math::Vec3;
use foreplay_persona::robe::Sheet;
use foreplay_persona::robe::puppet::Puppet;

use super::render::{Desert, Eye, Looks, Mood, NAMIB, Sky, ThingVertex, Things, kind};
use super::ripples::Ripples;
use super::{Blow, Dunes, Tread, Wader, turn_to};

/// Cells of the field and the side of one, metres.
pub const FIELD: (usize, f32) = (512, 2.0);
/// The fine square: cells, side of one, and the sand depth that means untouched.
const FINE: (usize, f32) = (512, 0.05);
const LEVEL: f32 = 1.0;
/// Seconds deep in the sand before it keeps you.
const PATIENCE: f32 = 9.0;
const SKY: Sky = Sky { up: 0.40, around: 2.75, dust: 0.9 };

/// What the game starts from, worked out beforehand: dunes, ripples and the walker.
#[derive(Clone, Debug)]
pub struct Pack {
    pub sea: Vec<f32>,
    pub ripples: Ripples,
    pub puppet: Puppet,
}

fn squeeze(a: &[f32], o: &mut Vec<u8>) {
    let (lo, hi) = a.iter().fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(*v), h.max(*v)));
    let per = (hi - lo).max(1e-9) / 65535.0;
    o.extend((a.len() as u32).to_le_bytes());
    o.extend(lo.to_le_bytes());
    o.extend(per.to_le_bytes());
    o.extend(a.iter().flat_map(|v| (((v - lo) / per).round() as u16).to_le_bytes()));
}

fn spread(file: &mut &[u8]) -> Option<Vec<f32>> {
    let mut four = || {
        let (a, b) = file.split_first_chunk::<4>()?;
        *file = b;
        Some(*a)
    };
    let (n, lo, per) = (u32::from_le_bytes(four()?) as usize, f32::from_le_bytes(four()?), f32::from_le_bytes(four()?));
    let (a, b) = file.split_at_checked(n.checked_mul(2)?)?;
    *file = b;
    Some(a.chunks_exact(2).map(|c| lo + per * f32::from(u16::from_le_bytes([c[0], c[1]]))).collect())
}

impl Pack {
    pub fn bytes(&self) -> Vec<u8> {
        let mut o = Vec::new();
        squeeze(&self.sea, &mut o);
        o.extend(self.ripples.size.to_le_bytes());
        squeeze(&self.ripples.height, &mut o);
        o.extend(self.puppet.bytes());
        o
    }

    /// `None` if the file is not whole.
    pub fn read(mut file: &[u8]) -> Option<Self> {
        let sea = spread(&mut file)?;
        let (size, rest) = file.split_first_chunk::<4>()?;
        file = rest;
        let height = spread(&mut file)?;
        let n = height.len().isqrt();
        (sea.len() == FIELD.0 * FIELD.0 && n * n == height.len()).then_some(())?;
        Some(Self { sea, ripples: Ripples { n, size: f32::from_le_bytes(*size), height }, puppet: Puppet::read(file)? })
    }
}

fn wind() -> Blow {
    Blow { toward: 0.0, speed: 0.5 }
}

/// Turns the dunes, step by step.
#[derive(Clone, Debug)]
pub struct Mill {
    pub dunes: Dunes,
    pub looks: Looks,
    sun: [f32; 3],
    turns: u32,
}

impl Mill {
    pub fn new(sea: &[f32]) -> Self {
        let mut dunes = Dunes::new(FIELD.0, FIELD.1);
        dunes.sand.copy_from_slice(sea);
        let mut m = Self { dunes, looks: Looks::default(), sun: SKY.bake().sun, turns: 0 };
        m.turn(0.0, 0.0, 1.0);
        m
    }

    /// One step of the wind. Round (`x`, `z`) the ground goes at the pace `near` (1 is full), a
    /// hundred metres off as fast as it can.
    pub fn turn(&mut self, x: f32, z: f32, near: f32) {
        self.dunes.steady_round(x, z, 14.0, 105.0, near);
        // the wind sways, so that the crests keep winding
        let w = Blow { toward: 0.45 * (self.turns as f32 * 0.021).sin(), ..wind() };
        self.turns += 1;
        self.dunes.blow(w, self.dunes.longest_step(w));
        self.looks = Looks::of(&self.dunes, self.sun, w);
    }

    /// Depth of the still air over every cell.
    pub fn still(&self) -> Vec<f32> {
        (0..self.dunes.sand.len()).map(|i| self.dunes.pocket[i] - self.dunes.ground(i)).collect()
    }
}

/// What the player wants.
#[derive(Clone, Copy, Debug, Default)]
pub struct Wish {
    /// To the right and ahead, as seen, each -1 to 1.
    pub go: [f32; 2],
    pub run: bool,
    /// Hands off: the walker finds the way along the rims.
    pub alone: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Walking,
    /// The sand has kept them.
    Lost,
    /// Every flag is reached.
    There,
}

/// The whole game. Distances in the axes of the field, which repeats for ever.
#[derive(Debug)]
pub struct Sandways {
    pub desert: Desert,
    pub who: Wader,
    pub state: State,
    pub flags: Vec<[f32; 2]>,
    /// The next flag.
    pub next: usize,
    pub seconds: f32,
    /// Seconds spent too deep.
    pub stuck: f32,
    /// The dunes as they show now, and where they come from and go to.
    land: Dunes,
    still: [Vec<f32>; 2],
    from: Vec<f32>,
    to: Vec<f32>,
    glide: [f32; 2],
    marks: Dunes,
    corner: [f32; 2],
    puppet: Puppet,
    beat: f32,
    goes: f32,
    yaw: f32,
    /// The camera: round, up, and how far.
    pub turn: f32,
    pub tilt: f32,
    pub far: f32,
    look: Vec3,
    pull_wait: f32,
    frame: u32,
    /// The way they walk by themselves.
    way: f32,
    time: f32,
    dirty: Option<[[usize; 2]; 2]>,
}

/// The puppet looks along +Z.
fn faces(facing: f32) -> f32 {
    std::f32::consts::FRAC_PI_2 - facing
}

impl Sandways {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, target: wgpu::TextureFormat, samples: u32, pack: Pack, mill: &Mill) -> Self {
        let mut desert = Desert::new(device, queue, target, samples, FIELD.0, FINE.0, &pack.ripples, &Things::default(), Vec3::ZERO, 5.0);
        desert.set_sky(queue, &SKY);
        let land = mill.dunes.clone();
        desert.set_dunes(queue, &land, [0.0; 2], wind());
        let flags = way(&land);
        let mut who = Wader::new(flags[0]);
        let ahead = [flags[1][0] - who.at[0], flags[1][1] - who.at[1]];
        who.facing = ahead[1].atan2(ahead[0]);
        let mut marks = Dunes::new(FINE.0, FINE.1);
        marks.sand.fill(LEVEL);
        marks.pocket.fill(LEVEL);
        marks.air.fill(1.0);
        let still = mill.still();
        let mut g = Self {
            desert,
            state: State::Walking,
            next: 1,
            seconds: 0.0,
            stuck: 0.0,
            still: [still.clone(), still],
            from: land.sand.clone(),
            to: land.sand.clone(),
            land,
            glide: [1.0, 1.0],
            marks,
            corner: [0.0; 2],
            puppet: pack.puppet,
            beat: 0.0,
            goes: 0.0,
            yaw: faces(who.facing),
            turn: who.facing,
            tilt: 0.24,
            far: 5.2,
            look: Vec3::ZERO,
            pull_wait: 0.0,
            frame: 0,
            way: who.facing,
            time: 0.0,
            dirty: None,
            flags,
            who,
        };
        g.look = g.feet();
        g.recentre(true);
        g
    }

    /// The next state of the dunes has come: glide there within `seconds`.
    pub fn arrive(&mut self, queue: &wgpu::Queue, sand: &[f32], still: Vec<f32>, slid: &[f32], looks: &Looks, seconds: f32) {
        if sand.len() != self.to.len() || still.len() != sand.len() || slid.len() != sand.len() {
            return;
        }
        self.from.copy_from_slice(&self.land.sand);
        self.to.copy_from_slice(sand);
        self.still[0] = std::mem::replace(&mut self.still[1], still);
        self.land.slid.copy_from_slice(slid);
        self.glide = [0.0, seconds.clamp(0.05, 2.0)];
        self.desert.set_looks(queue, looks);
    }

    fn feet(&self) -> Vec3 {
        let [x, z] = self.who.at;
        Vec3::new(x, self.land.smooth_height(x, z) + self.marks.height(x - self.corner[0], z - self.corner[1]) - LEVEL, z)
    }

    fn grade(&self, p: [f32; 2]) -> [f32; 2] {
        let h = |x: f32, z: f32| self.land.smooth_height(p[0] + x, p[1] + z);
        [(h(0.4, 0.0) - h(-0.4, 0.0)) / 0.8, (h(0.0, 0.4) - h(0.0, -0.4)) / 0.8]
    }

    /// Keeps the fine square round the walker; the tracks stay where they are.
    fn recentre(&mut self, anew: bool) {
        let (n, cell) = FINE;
        let half = n as f32 * cell * 0.5;
        let mid = [self.who.at[0] - self.corner[0] - half, self.who.at[1] - self.corner[1] - half];
        if !anew && mid[0].hypot(mid[1]) < 5.0 {
            return;
        }
        let by = mid.map(|v| (v / cell).round() as i32);
        self.corner = [self.corner[0] + by[0] as f32 * cell, self.corner[1] + by[1] as f32 * cell];
        let shift = |a: &mut Vec<f32>, fill: f32| {
            let old = std::mem::replace(a, vec![fill; n * n]);
            for z in 0..n as i32 {
                let from = z + by[1];
                if (0..n as i32).contains(&from) {
                    let (x0, x1) = ((-by[0]).clamp(0, n as i32), (n as i32 - by[0]).clamp(0, n as i32));
                    if x0 < x1 {
                        let (t, f) = ((z * n as i32 + x0) as usize, (from * n as i32 + x0 + by[0]) as usize);
                        let w = (x1 - x0) as usize;
                        a[t..t + w].copy_from_slice(&old[f..f + w]);
                    }
                }
            }
        };
        shift(&mut self.marks.sand, LEVEL);
        shift(&mut self.marks.slid, 0.0);
        shift(&mut self.marks.pocket, LEVEL);
        self.dirty = Some([[0; 2], [n; 2]]);
    }

    /// Marks cells round a point of the fine square as changed. Where sand has just moved there are
    /// no ripples.
    fn touch(&mut self, at: [f32; 2], reach: f32) {
        let (n, cell) = FINE;
        let lo = at.map(|v| (((v - reach) / cell).max(0.0) as usize).min(n));
        let hi = at.map(|v| (((v + reach) / cell).max(0.0) as usize + 1).min(n));
        for z in lo[1]..hi[1] {
            for i in z * n + lo[0]..z * n + hi[0] {
                self.marks.pocket[i] = self.marks.sand[i] + ((self.marks.sand[i] - LEVEL).abs() * 30.0).min(1.5);
            }
        }
        self.dirty = Some(match self.dirty {
            Some([a, b]) => [[a[0].min(lo[0]), a[1].min(lo[1])], [b[0].max(hi[0]), b[1].max(hi[1])]],
            None => [lo, hi],
        });
    }

    /// A hard pull to get out. Not more than three a second.
    pub fn pull(&mut self) {
        if self.pull_wait <= 0.0 && self.state == State::Walking && self.who.down > 0.12 {
            self.pull_wait = 0.34;
            self.who.pull();
        }
    }

    /// Back to the last flag they reached.
    pub fn again(&mut self) {
        if self.state == State::There {
            self.next = 1;
            self.seconds = 0.0;
        }
        self.who = Wader { facing: self.turn, ..Wader::new(self.flags[self.next - 1]) };
        (self.stuck, self.state) = (0.0, State::Walking);
        self.recentre(true);
        self.look = self.feet();
    }

    /// Distance to the next flag, and its direction against the way the camera looks, radians.
    pub fn flag(&self) -> (f32, f32) {
        let f = self.flags[self.next.min(self.flags.len() - 1)];
        let d = [f[0] - self.who.at[0], f[1] - self.who.at[1]];
        let a = d[1].atan2(d[0]) - self.turn;
        (d[0].hypot(d[1]), (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI)
    }

    /// Goes on for `dt` seconds.
    pub fn step(&mut self, queue: &wgpu::Queue, wish: &Wish, dt: f32) {
        let dt = dt.clamp(1e-4, 0.05);
        self.frame += 1;
        self.pull_wait -= dt;
        // the land glides on
        if self.glide[0] < 1.0 {
            self.glide[0] = (self.glide[0] + dt / self.glide[1]).min(1.0);
            let t = self.glide[0];
            for i in 0..self.land.sand.len() {
                let h = self.from[i] + (self.to[i] - self.from[i]) * t;
                self.land.sand[i] = h;
                self.land.pocket[i] = h + self.still[0][i] + (self.still[1][i] - self.still[0][i]) * t;
            }
            self.desert.set_heights(queue, &self.land);
        }
        // the walker
        let mut go = [0.0f32; 2];
        if self.state == State::Walking {
            self.seconds += dt;
            if wish.alone {
                let (far, turn) = self.flag();
                let to = self.turn + turn;
                // look for the firm way now and then and keep to it in between, or they dither
                if self.frame % 20 == 1 {
                    let now = self.land.firm_way(self.who.at, if far < 25.0 { to } else { to + 0.6 * turn_to(to, self.way).clamp(-1.0, 1.0) });
                    self.way += 0.5 * turn_to(self.way, now);
                }
                go = [self.way.cos() * 1.9, self.way.sin() * 1.9];
                if self.who.down > 0.45 {
                    self.pull();
                }
                self.turn += turn_to(self.turn, self.who.facing) * (1.0 - (-dt * 0.5).exp());
            } else {
                self.way = self.who.facing;
                let l = wish.go[0].hypot(wish.go[1]);
                if l > 0.05 {
                    let (s, c) = self.turn.sin_cos();
                    let v = l.min(1.0) / l * if wish.run { 3.4 } else { 1.8 };
                    go = [(c * wish.go[1] - s * wish.go[0]) * v, (s * wish.go[1] + c * wish.go[0]) * v];
                }
            }
        }
        let was = self.who.at;
        let went = self.who.walk(&self.land, go, dt);
        let step = (self.who.at[0] - was[0]).hypot(self.who.at[1] - was[1]);
        self.beat = (self.beat + step / 1.40 * if self.who.down > 0.3 { 1.8 } else { 1.0 }).fract();
        self.recentre(false);
        let here = |p: [f32; 2]| [p[0] - self.corner[0], p[1] - self.corner[1]];
        let (a, b) = (here(was), here(self.who.at));
        let grade = self.grade(self.who.at);
        if let Some(at) = went.foot.filter(|_| self.who.down < 0.35).map(here) {
            let (s, c) = self.who.facing.sin_cos();
            self.marks.stamp(&Tread { at, toward: [c, s], deep: 0.05 + 0.07 * went.bed.loose + self.who.down.min(0.12) }, grade);
            self.marks.slide_near(at, 0.8, grade, 14);
            self.touch(at, 0.9);
        }
        if self.who.down > 0.18 {
            self.marks.part(a, b, self.who.down);
            self.marks.slide_near(b, 1.4, grade, 2);
            self.touch(b, 1.5);
        }
        // the wind closes the tracks; a little at a time is all the eye can follow
        if self.frame % 12 == 0 {
            let (last, seconds) = (45.0f32, dt * 12.0);
            self.marks.rub_out(wind(), seconds);
            let keep = (-3.0 * seconds / last).exp();
            for i in 0..self.marks.sand.len() {
                let left = (self.marks.sand[i] - LEVEL) * keep;
                self.marks.sand[i] = LEVEL + left;
                self.marks.pocket[i] = LEVEL + left + (left.abs() * 30.0).min(1.5);
            }
            self.dirty = Some([[0; 2], [FINE.0; 2]]);
        }
        if let Some([lo, hi]) = self.dirty.take() {
            self.desert.set_drift_part(queue, &self.marks, self.corner, LEVEL, lo, hi);
        }
        // the rules
        if self.state == State::Walking {
            self.stuck = if self.who.down > 0.62 { self.stuck + dt } else { (self.stuck - 2.0 * dt).max(0.0) };
            if self.stuck > PATIENCE {
                self.state = State::Lost;
            }
            if self.flag().0 < 3.0 {
                self.next += 1;
                if self.next == self.flags.len() {
                    self.next -= 1;
                    self.state = State::There;
                }
            }
        }
        self.move_on(dt);
    }

    /// How fast the ground near the walker should go now: every flag makes the land more restless.
    pub fn pace(&self) -> f32 {
        (0.10 + 0.06 * self.next as f32).min(0.6)
    }

    /// The wind comes in gusts.
    fn gust(&self) -> f32 {
        1.0 + 0.35 * (self.time * 1.7).sin() + 0.2 * (self.time * 4.1).sin()
    }

    /// Body, clothes and camera go on.
    fn move_on(&mut self, dt: f32) {
        self.time += dt;
        let feet = self.feet();
        let soft = 1.0 - (-dt * 8.0).exp();
        self.yaw += ((faces(self.who.facing) - self.yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI) * soft;
        self.goes += ((self.who.speed * 2.2).min(1.0) - self.goes) * soft;
        // the wind they feel, with their own speed in it
        let gust = self.gust();
        let (fs, fc) = self.who.facing.sin_cos();
        let w = Vec3::X * 7.0 * gust - Vec3::new(fc, 0.0, fs) * self.who.speed;
        let (s, c) = self.yaw.sin_cos();
        self.puppet.go_on(self.beat, self.goes, Vec3::new(c * w.x - s * w.z, 0.0, s * w.x + c * w.z), self.who.down, dt);
        self.look += (feet - self.look) * (1.0 - (-dt * 7.0).exp());
    }

    /// Draws a picture into `out`.
    pub fn draw(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, out: &wgpu::TextureView, size: (u32, u32)) {
        let t = self.time;
        let feet = self.feet();
        let gust = self.gust();
        let mut things = Things::default();
        self.show_walker(&mut things, feet);
        for (k, f) in self.flags.iter().enumerate().skip(1) {
            let foot = Vec3::new(f[0], self.land.smooth_height(f[0], f[1]), f[1]);
            flag(&mut things, foot, if k < self.next { [0.10, 0.22, 0.10] } else { [0.62, 0.035, 0.020] }, k as f32 * 0.21);
        }
        self.desert.set_things(device, &things);
        self.desert.follow(feet + Vec3::Y);
        let (s, c) = self.turn.sin_cos();
        let to = self.look + Vec3::Y * (1.45 - 0.55 * self.who.down);
        let mut at = to - Vec3::new(c * self.tilt.cos(), -self.tilt.sin(), s * self.tilt.cos()) * self.far + Vec3::new(-s, 0.0, c) * 0.5;
        at.y = at.y.max(self.land.smooth_height(at.x, at.z) + 0.5);
        let eye = Eye { at, to: to + Vec3::new(c, 0.0, s) * 2.0, fov: 56.0 };
        let mood = Mood { exposure: 0.85, blowing: 0.5 * gust, flap: 0.8, dusty: 0.05, sand: NAMIB, haze: 0.00010, time: t, sand_gone: t * 8.0, ripples_gone: t * 0.02, ..Default::default() };
        let mut enc = device.create_command_encoder(&Default::default());
        self.desert.draw(device, queue, &mut enc, out, size, &eye, &mood);
        queue.submit([enc.finish()]);
    }

    fn show_walker(&self, t: &mut Things, feet: Vec3) {
        let (s, c) = self.yaw.sin_cos();
        let turn = |v: Vec3| Vec3::new(c * v.x + s * v.z, v.y, c * v.z - s * v.x);
        let at = feet - Vec3::Y * self.who.down;
        let p = &self.puppet;
        let base = t.vertices.len() as u32;
        for ((q, n), c) in p.skin.iter().zip(&p.skin_normals).zip(&p.colors) {
            t.vertices.push(ThingVertex { pos: (turn(*q) + at).to_array(), normal: turn(*n).to_array(), uv: [0.0; 2], color: [c[0], c[1], c[2], 0.0], kind: [kind::PERSON, 0.0, 0.0, 0.0] });
        }
        t.indices.extend(p.triangles.iter().flatten().map(|i| i + base));
        let mut cloth = |s: &Sheet, color: [f32; 3], seed: f32| {
            let base = t.vertices.len() as u32;
            for ((p, n), uv) in s.points.iter().zip(&s.normals).zip(&s.uv) {
                t.vertices.push(ThingVertex { pos: (turn(*p) + at).to_array(), normal: turn(*n).to_array(), uv: *uv, color: [color[0], color[1], color[2], 0.0], kind: [kind::CLOTH, 8.0, seed, 0.0] });
            }
            t.indices.extend(s.triangles.iter().flatten().map(|i| i + base));
        };
        cloth(&p.cloak_now, [0.035, 0.07, 0.42], 0.13);
        cloth(&p.head_now, [0.80, 0.30, 0.03], 0.53);
        let line: Vec<Vec3> = p.cord_now.iter().map(|p| turn(*p) + at).collect();
        for up in [-0.0065, 0.0065] {
            tube(t, &line, Vec3::Y * up, 0.0075, true, kind::DARK);
        }
    }
}

/// A round bar along a line, closed or open.
fn tube(t: &mut Things, line: &[Vec3], off: Vec3, thick: f32, closed: bool, kind: f32) {
    let (n, m) = (line.len(), 8);
    if n < 2 {
        return;
    }
    let base = t.vertices.len() as u32;
    for k in 0..n {
        let (a, b) = if closed { (line[(k + n - 1) % n], line[(k + 1) % n]) } else { (line[k.saturating_sub(1)], line[(k + 1).min(n - 1)]) };
        let ahead = (b - a).normalize_or(Vec3::X);
        let side = ahead.cross(if ahead.y.abs() > 0.9 { Vec3::X } else { Vec3::Y }).normalize_or(Vec3::Z);
        let up = side.cross(ahead);
        for j in 0..m {
            let (s, c) = (j as f32 / m as f32 * std::f32::consts::TAU).sin_cos();
            let e = side * c + up * s;
            t.vertices.push(ThingVertex { pos: (line[k] + off + e * thick).to_array(), normal: e.to_array(), uv: [j as f32 / m as f32 * 0.3, k as f32], color: [0.02, 0.02, 0.02, 0.0], kind: [kind, 0.0, 0.0, 0.0] });
        }
    }
    for k in 0..if closed { n } else { n - 1 } as u32 {
        let (p, q) = (base + k * m, base + (k + 1) % n as u32 * m);
        for j in 0..m {
            let i = (j + 1) % m;
            t.indices.extend([p + j, q + j, p + i, p + i, q + j, q + i]);
        }
    }
}

/// A pole with a long cloth, to be seen from afar.
fn flag(t: &mut Things, foot: Vec3, color: [f32; 3], seed: f32) {
    let tall = 6.5;
    // a bent branch, not a pipe
    let bend = |y: f32| Vec3::new(0.10 * (y * 0.9 + seed * 9.0).sin(), y, 0.08 * (y * 1.3 + seed * 5.0).cos());
    let line: Vec<Vec3> = (0..9).map(|k| foot + bend(k as f32 / 8.0 * (tall + 1.2) - 1.2)).collect();
    tube(t, &line, Vec3::ZERO, 0.055, false, kind::WOOD);
    let base = t.vertices.len() as u32;
    let (w, h) = (24u32, 10u32);
    for j in 0..=h {
        for i in 0..=w {
            let (u, v) = (i as f32 / w as f32, j as f32 / h as f32);
            // it streams with the wind, hangs a little and has a torn end
            let long = 3.1 - 0.35 * ((v * 17.0 + seed * 40.0).sin().abs());
            let x = u * long;
            let p = foot + bend(tall - 0.15 - v * 1.35) + Vec3::new(x * 0.96, -0.10 * x * x * 0.8 - 0.05 * x, 0.28 * (x * 2.1 + seed * 7.0).sin() * u);
            t.vertices.push(ThingVertex { pos: p.to_array(), normal: Vec3::new(-0.55 * (x * 2.1 + seed * 7.0).cos() * u, 0.0, 1.0).normalize().to_array(), uv: [x, v * 1.35], color: [color[0], color[1], color[2], u.min(1.0) * 2.2], kind: [kind::CLOTH, 8.0, seed, 0.0] });
        }
    }
    for j in 0..h {
        for i in 0..w {
            let a = base + j * (w + 1) + i;
            t.indices.extend([a, a + w + 1, a + 1, a + 1, a + w + 1, a + w + 2]);
        }
    }
}

/// Flags from the low dunes up to the top of the highest one, each on firm, high ground.
fn way(d: &Dunes) -> Vec<[f32; 2]> {
    let n = d.side();
    let at = |i: usize| [((i % n) as f32 + 0.5) * d.cell(), ((i / n) as f32 + 0.5) * d.cell()];
    let top = at((0..n * n).max_by(|&a, &b| d.ground(a).total_cmp(&d.ground(b))).unwrap_or(0));
    let count = 6;
    (0..=count)
        .map(|k| {
            if k == count {
                return top;
            }
            let far = 75.0 * (count - k) as f32;
            let a = 2.2 + 0.35 * (k as f32 * 1.9).sin();
            let near = [top[0] + a.cos() * far, top[1] + a.sin() * far];
            let mut best = (f32::MIN, near);
            for j in 0..41 * 41 {
                let p = [near[0] + (j % 41) as f32 * 1.6 - 32.0, near[1] + (j / 41) as f32 * 1.6 - 32.0];
                let h = d.height(p[0], p[1]);
                let score = h - 30.0 * d.bed(p[0], p[1]).rest() - 0.05 * (p[0] - near[0]).hypot(p[1] - near[1]);
                if score > best.0 {
                    best = (score, p);
                }
            }
            best.1
        })
        .collect()
}
