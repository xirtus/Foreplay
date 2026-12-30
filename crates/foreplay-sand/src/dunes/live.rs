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

pub mod burial;
pub mod dust;
pub mod grit;
pub mod ground;
pub mod mire;
pub mod mount;
pub mod quick;
pub mod race;
pub mod soak;
pub mod tempest;
pub mod tent;
pub mod wall;

use self::burial::{Burial, Stage};
use self::dust::Dust;
use self::ground::{Land, Marks};
use self::tempest::{Flight, Tempest};
use self::wall::Wall;
use bevy_math::{Quat, Vec3};
use foreplay_motion::buried::Act;
use foreplay_persona::robe::puppet::Puppet;

use super::render::{Desert, Eye, Looks, Mood, NAMIB, Sky, StormSpec, ThingVertex, Things, kind};
use super::ripples::Ripples;
use super::{Blow, Dunes, Tread, Wader, turn_to};

/// Cells of the field and the side of one, metres.
pub const FIELD: (usize, f32) = (512, 2.0);
/// The fine square: cells, side of one.
const FINE: (usize, f32) = (512, 0.05);
/// Moments of each act that a puppet of this game has after its walk: the fall, one round of the work
/// under the sand (three of them: shoving, half way up, digging), and the climb out.
pub const FALLS: usize = 9;
pub const WORKS: usize = 5;
pub const CLIMBS: usize = 11;
/// Then those of someone in a tornado: leaning into the wind, carried off, and one round of running.
pub const BRACES: usize = 2;
pub const SWEEPS: usize = 5;
pub const RUNS: usize = 8;
/// Seconds a storm shows on the horizon, rages, and takes to clear, and the calm after it.
const COMES: f32 = 24.0;
const RAGES: f32 = 15.0;
const CLEARS: f32 = 9.0;
const CALM: f32 = 38.0;
/// Speed of the storm's front, m/s, and the still air behind a crest that shelters someone, metres.
const FRONT: f32 = 17.0;
const SHELTER: f32 = 1.6;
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
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for &v in a {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if lo > hi {
        (lo, hi) = (0.0, 0.0);
    }
    let per = (hi - lo).max(1e-9) / 65535.0;
    let inv = 1.0 / per;
    o.reserve(12 + a.len() * 2);
    o.extend((a.len() as u32).to_le_bytes());
    o.extend(lo.to_le_bytes());
    o.extend(per.to_le_bytes());
    for &v in a {
        let q = if v.is_finite() {
            ((v - lo) * inv).round().clamp(0.0, 65535.0) as u16
        } else {
            0
        };
        o.extend(q.to_le_bytes());
    }
}

fn spread(file: &mut &[u8]) -> Option<Vec<f32>> {
    let mut four = || {
        let (a, b) = file.split_first_chunk::<4>()?;
        *file = b;
        Some(*a)
    };
    let (n, lo, per) = (u32::from_le_bytes(four()?) as usize, f32::from_le_bytes(four()?), f32::from_le_bytes(four()?));
    if !lo.is_finite() || !per.is_finite() || per < 0.0 {
        return None;
    }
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
    /// The sand under the wall, cell by cell (sparse list + lazy O(1) slot table storing `idx + 1`).
    under: Vec<(usize, f32)>,
    under_slot: Vec<u32>,
    /// Reusable scratch ring for `scour`.
    scour_ring: Vec<(usize, f32)>,
    /// A spring that keeps its sand wet and in place.
    soak: Option<soak::Soak>,
    /// The clock of the game when a tornado last dug here.
    dug: f32,
}

impl Mill {
    pub fn new(sea: &[f32]) -> Self {
        let mut dunes = Dunes::new(FIELD.0, FIELD.1);
        dunes.sand.copy_from_slice(sea);
        let mut m = Self {
            dunes,
            looks: Looks::default(),
            sun: SKY.bake().sun,
            turns: 0,
            under: Vec::new(),
            under_slot: Vec::new(),
            scour_ring: Vec::new(),
            soak: None,
            dug: 0.0,
        };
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
        if let Some(s) = self.soak {
            s.hold(&mut self.dunes);
        }
        self.looks = Looks::of(&self.dunes, self.sun, w);
    }

    /// From now on this spring stays where it is while the dunes go by.
    pub fn hold(&mut self, soak: soak::Soak) {
        soak.hold(&mut self.dunes);
        self.soak = Some(soak);
        self.looks = Looks::of(&self.dunes, self.sun, wind());
    }

    /// The wind may have it again.
    pub fn let_go(&mut self) {
        self.soak = None;
    }

    /// Lays the wall as it stands at `clock` over the sand it rose from. While it stands the wind and
    /// its own weight take nothing off it for good; when it is gone, so is what it stood on top of.
    pub fn lay(&mut self, wall: Option<&Wall>, clock: f32) {
        let d = &mut self.dunes;
        let Some(w) = wall else {
            for (i, was) in self.under.drain(..) {
                d.sand[i] = was;
                if let Some(slot) = self.under_slot.get_mut(i) {
                    *slot = 0;
                }
            }
            return;
        };
        if !clock.is_finite()
            || !w.mid[0].is_finite()
            || !w.mid[1].is_finite()
            || !w.through.is_finite()
            || !w.long.is_finite()
            || !w.tall.is_finite()
            || !w.gap.is_finite()
            || !w.wander.is_finite()
            || !w.wide.is_finite()
            || !w.born.is_finite()
        {
            return;
        }
        // Restore previously tracked cells first; active cells in the footprint below overwrite with `was + h`.
        for &(i, was) in &self.under {
            d.sand[i] = was;
        }
        let t = clock - w.born;
        let soft = |v: f32| {
            let v = v.clamp(0.0, 1.0);
            v * v * (3.0 - 2.0 * v)
        };
        let down = soft((t - wall::STANDS) / wall::FALLS);
        let up = soft(t / wall::RISES) * (1.0 - down);
        if !(up > 0.0) || !(w.tall > 0.0) || !(w.long > -4.0) {
            return;
        }
        let (n, cell) = (d.side(), d.cell());
        let period = n as f32 * cell;
        if self.under_slot.len() != n * n {
            self.under_slot.resize(n * n, 0);
            for (idx, &(i, _)) in self.under.iter().enumerate() {
                self.under_slot[i] = idx as u32 + 1;
            }
        }
        let (gap, wide) = w.gap_at(clock);
        let seed = w.born * 0.37;
        let flank = 0.60 * (1.0 - 0.75 * down);
        let half_l = (w.long * 0.5 + 2.0).max(0.0);
        // Tight world-space AABB around the bent ridge + flank skirt.
        let bend_min = -3.3 - 0.006 * half_l * half_l;
        let bend_max = 3.3;
        let through_pad = (w.tall * 1.19 * up) / flank + cell;
        let t_mid = 0.5 * (bend_min + bend_max);
        let t_half = 0.5 * (bend_max - bend_min) + through_pad;
        let (s, c) = w.through.sin_cos();
        let dx_mid = c * t_mid;
        let dz_mid = s * t_mid;
        let dx_half = c.abs() * t_half + s.abs() * half_l + cell;
        let dz_half = s.abs() * t_half + c.abs() * half_l + cell;
        let axis_ranges = |mid: f32, off: f32, half: f32| -> [(usize, usize); 2] {
            if half * 2.0 >= period {
                return [(0, n), (0, 0)];
            }
            let center = (mid + off).rem_euclid(period);
            let lo = ((center - half) / cell).floor() as i64 - 1;
            let hi = ((center + half) / cell).ceil() as i64 + 1;
            let ni = n as i64;
            if hi - lo >= ni {
                return [(0, n), (0, 0)];
            }
            let a = lo.rem_euclid(ni) as usize;
            let b = hi.rem_euclid(ni) as usize;
            if a <= b {
                [(a, b.min(n)), (0, 0)]
            } else {
                [(a, n), (0, b.min(n))]
            }
        };
        let xr = axis_ranges(w.mid[0], dx_mid, dx_half);
        let zr = axis_ranges(w.mid[1], dz_mid, dz_half);
        let mid_x = w.mid[0].rem_euclid(period);
        let mid_z = w.mid[1].rem_euclid(period);
        let half_p = period * 0.5;
        let half_long = w.long * 0.5;
        let half_wide = wide * 0.5;
        let max_along = half_long + 2.0;
        for &(z0, z1) in &zr {
            for z in z0..z1 {
                let pz = (z as f32 + 0.5) * cell;
                let dz = (pz - mid_z + half_p).rem_euclid(period) - half_p;
                let row = z * n;
                for &(x0, x1) in &xr {
                    for x in x0..x1 {
                        let px = (x as f32 + 0.5) * cell;
                        let dx = (px - mid_x + half_p).rem_euclid(period) - half_p;
                        let along = dz * c - dx * s;
                        if along.abs() > max_along {
                            continue;
                        }
                        let through = dx * c + dz * s;
                        let crest = w.tall * (1.0 + 0.12 * (along * 0.23 + seed).sin() + 0.07 * (along * 0.61 - seed).sin());
                        let top = crest
                            .min(1.5 * ((along - gap).abs() - half_wide))
                            .min(0.60 * (half_long - along.abs()));
                        let bend = 2.2 * (along * 0.071 + seed).sin()
                            + 1.1 * (along * 0.19 + seed * 2.3).sin()
                            - 0.006 * along * along;
                        let h = (top * up - flank * (through - bend).abs()).max(0.0);
                        if h > 0.0 && h.is_finite() {
                            let i = row + x;
                            let slot = self.under_slot[i];
                            let was = if slot != 0 {
                                self.under[slot as usize - 1].1
                            } else {
                                let prev = d.sand[i];
                                self.under.push((i, prev));
                                self.under_slot[i] = self.under.len() as u32;
                                prev
                            };
                            d.sand[i] = was + h;
                        }
                    }
                }
            }
        }
    }

    /// A tornado at x, z takes sand up under its fastest wind and drops it round about, mostly behind it.
    /// `digs` is x, z, the radius of that wind and its strength (0 to 1), see [`Tempest::digs`].
    pub fn scour(&mut self, [x, z, core, strong]: [f32; 4], clock: f32) {
        if !clock.is_finite() {
            return;
        }
        let dt = (clock - self.dug).clamp(0.0, 1.0);
        self.dug = clock;
        if !x.is_finite() || !z.is_finite() || !core.is_finite() || !strong.is_finite() {
            return;
        }
        let strong = strong.clamp(0.0, 1.0);
        if strong < 0.05 || dt <= 0.0 || core <= 0.0 {
            return;
        }
        let d = &mut self.dunes;
        let (n_u, cell) = (d.side(), d.cell());
        let period = n_u as f32 * cell;
        if !(cell > 0.0) || !cell.is_finite() || !(period > 0.0) || !period.is_finite() {
            return;
        }
        let x = x.rem_euclid(period);
        let z = z.rem_euclid(period);
        let n = n_u as i64;
        let max_reach = (n / 2).max(1);
        let raw_reach = (3.2 * core / cell).ceil();
        let reach = if raw_reach >= max_reach as f32 {
            max_reach
        } else {
            raw_reach.max(0.0) as i64
        };
        let mid_x = (x / cell - 0.5).round() as i64;
        let mid_z = (z / cell - 0.5).round() as i64;
        let inv_core = 1.0 / core;
        let take_k = 0.62 * strong * dt;
        let ring = &mut self.scour_ring;
        ring.clear();
        let side = (2 * reach + 1) as usize;
        ring.reserve(side.saturating_mul(side));
        let mut taken = 0.0f64;
        let mut room = 0.0f64;
        for j in -reach..=reach {
            let rz = (mid_z + j).rem_euclid(n) as usize * n_u;
            let dz = ((mid_z + j) as f32 + 0.5) * cell - z;
            let dz2 = dz * dz;
            for i in -reach..=reach {
                let k = rz + (mid_x + i).rem_euclid(n) as usize;
                let dx = ((mid_x + i) as f32 + 0.5) * cell - x;
                let far2 = (dx * dx + dz2) * inv_core * inv_core;
                let far = far2.sqrt();
                let sand_k = d.sand[k];
                let avail = if sand_k.is_finite() && sand_k > 0.0 { sand_k } else { 0.0 };
                let take = (take_k * (-far2 * 1.1).exp()).min(avail);
                let dm2 = far - 2.0;
                let give = (-(dm2 * dm2) * 3.5).exp();
                d.sand[k] = avail - take;
                taken += f64::from(take);
                room += f64::from(give);
                ring.push((k, give));
            }
        }
        if room > 0.0 && room.is_finite() && taken > 0.0 && taken.is_finite() {
            let scale = taken / room;
            for &(k, give) in ring.iter() {
                d.sand[k] += (scale * f64::from(give)) as f32;
            }
        }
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

/// How the weather stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weather {
    Calm,
    /// The wall of dust is on its way.
    Coming,
    Raging,
    Clearing,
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
    pub weather: Weather,
    /// Seconds of this weather, storms so far, seconds out in the storm without shelter.
    since: f32,
    pub storms: u32,
    out: f32,
    /// Cells of the storm's air along, up and across the wind, and the side of one, metres.
    pub air: ([u32; 3], f32),
    /// Seconds the air of the storm is behind.
    airs: f32,
    /// How hard it storms, 0 to 1.
    pub storm: f32,
    pub burial: Option<Burial>,
    /// The way the player pushes under the sand.
    push: Option<f32>,
    /// The dune that stands in the way.
    pub wall: Option<Wall>,
    /// A camp and its tornado, in place of the storms and walls.
    pub tempest: Option<Tempest>,
    /// The tornado has them.
    pub flight: Option<Flight>,
    lean: Vec3,
    rest: f32,
    dust: Vec<Dust>,
    dusty: f32,
    /// What is left of the step from the rim down to the ground, metres.
    lift: f32,
    land: Land,
    marks: Marks,
    puppet: Puppet,
    beat: f32,
    goes: f32,
    yaw: f32,
    /// The camera: round, up, and how far.
    pub turn: f32,
    pub tilt: f32,
    pub far: f32,
    /// Closer while they lie under the sand.
    near: f32,
    look: Vec3,
    pull_wait: f32,
    frame: u32,
    /// The way they walk by themselves.
    way: f32,
    time: f32,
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
        let mut g = Self {
            desert,
            state: State::Walking,
            next: 1,
            seconds: 0.0,
            stuck: 0.0,
            weather: Weather::Calm,
            since: CALM - 7.0,
            storms: 0,
            out: 0.0,
            air: ([96, 24, 64], 10.0),
            airs: 0.0,
            storm: 0.0,
            burial: None,
            push: None,
            wall: None,
            tempest: None,
            flight: None,
            lean: Vec3::ZERO,
            rest: 0.0,
            dust: Vec::new(),
            dusty: 0.05,
            lift: 0.0,
            land: Land::new(land, mill.still()),
            marks: Marks::new(FINE.0, FINE.1),
            puppet: pack.puppet,
            beat: 0.0,
            goes: 0.0,
            yaw: faces(who.facing),
            turn: who.facing,
            tilt: 0.24,
            far: 5.2,
            near: 1.0,
            look: Vec3::ZERO,
            pull_wait: 0.0,
            frame: 0,
            way: who.facing,
            time: 0.0,
            flags,
            who,
        };
        g.marks.follow(g.who.at, 0.0);
        g.look = g.feet();
        g
    }

    /// Pitches a camp near the first flag, and sends a tornado through it.
    pub fn camp(&mut self) {
        let (camp, from) = tempest::site(&self.land.now, self.flags[0]);
        self.tempest = Some(Tempest::new(camp, from, &self.land, &self.puppet));
        self.flags[0] = from;
        self.who = Wader::new(from);
        self.who.facing = (camp[1] - from[1]).atan2(camp[0] - from[0]);
        (self.turn, self.way, self.yaw) = (self.who.facing, self.who.facing, faces(self.who.facing));
        (self.tilt, self.far) = (0.10, 5.6);
        self.marks.follow(from, 0.0);
        self.look = self.feet();
    }

    /// The next state of the dunes has come: glide there within `seconds`.
    pub fn arrive(&mut self, queue: &wgpu::Queue, sand: &[f32], still: Vec<f32>, slid: &[f32], looks: &Looks, seconds: f32) {
        if self.land.arrive(sand, still, slid, seconds) {
            self.land.show(&self.desert, queue, looks);
        }
    }

    fn feet(&self) -> Vec3 {
        if let Some(f) = &self.flight {
            return f.at - Vec3::Y * 0.95;
        }
        match &self.burial {
            Some(b) if b.stage != Stage::Out => Vec3::new(b.at()[0], b.floor(), b.at()[1]),
            _ => ground::foot(&self.land, &self.marks, self.who.at) + Vec3::Y * self.lift,
        }
    }

    /// Are they under the sand, or on the way there or out again?
    pub fn buried(&self) -> bool {
        self.burial.as_ref().is_some_and(|b| b.stage != Stage::Out)
    }

    /// Height of the sand under them.
    pub fn land_height(&self) -> f32 {
        self.land.height(self.who.at)
    }

    /// The clock of the game, which walls go by.
    pub fn clock(&self) -> f32 {
        self.time
    }

    /// The storm, or a wall that runs out over them, throws them down.
    fn fell(&mut self) {
        let seed = self.frame.wrapping_mul(2_654_435_761) ^ self.storms;
        self.burial = Some(Burial::new(self.who.at, self.who.facing, self.land.height(self.who.at), wind().toward, seed));
        (self.who.speed, self.who.down, self.stuck, self.lift) = (0.0, 0.0, 0.0, 0.0);
        self.push = None;
    }

    /// The tornado: it shoves them, lifts them, and lets them fall into the sand it threw up.
    fn whirl(&mut self, dt: f32) {
        let Some(t) = &mut self.tempest else { return };
        t.step(&self.land, self.who.at, &mut self.dust, self.time, dt);
        let at = self.feet() + Vec3::Y * 1.0;
        let Some(t) = &self.tempest else { return };
        let w = t.wind(at);
        let speed = w.with_y(0.0).length();
        self.storm += (((speed - 9.0) / 30.0).clamp(0.0, 1.0) - self.storm) * (dt * 3.0).min(1.0);
        if let Some(f) = &mut self.flight {
            f.step(w, &self.land, dt);
            self.who.at = [f.at.x, f.at.z];
            if f.still > 0.3 && speed < 20.0 {
                let ahead = f.turn * Vec3::Z;
                self.who.facing = ahead.z.atan2(ahead.x);
                self.yaw = faces(self.who.facing);
                self.flight = None;
                self.marks.follow(self.who.at, 0.0);
                self.fell();
                if let Some(b) = &mut self.burial {
                    b.lies();
                }
            }
        } else if speed > tempest::TAKES && self.state == State::Walking && !self.buried() {
            let turn = Quat::from_scaled_axis(self.lean) * Quat::from_rotation_y(self.yaw);
            self.flight = Some(Flight { at: at - Vec3::Y * 0.05, by: w * 0.12 + Vec3::Y * 1.5, turn, spin: Vec3::Y.cross(w) * 0.05, t: 0.0, still: 0.0, round: 0.34, light: 0.0125 });
        } else {
            let slip = w * 0.10 * ((speed - 14.0) / 16.0).clamp(0.0, 1.0);
            if !self.buried() {
                self.who.at = [self.who.at[0] + slip.x * dt, self.who.at[1] + slip.z * dt];
            }
        }
        let to = if self.flight.is_some() || self.buried() { Vec3::ZERO } else { tempest::lean(w) };
        self.lean += (to - self.lean) * (dt * 4.0).min(1.0);
    }

    /// Storms come and go.
    fn blow(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, dt: f32) {
        self.since += dt;
        let next = match self.weather {
            Weather::Calm if self.since > CALM && !self.buried() => {
                // the box of air begins far enough upwind that the wall of dust takes its time
                let low = self.land.now.sand.iter().copied().fold(f32::MAX, f32::min);
                let spec = StormSpec { cells: self.air.0, cell: self.air.1, begins: self.who.at[0] - COMES * FRONT, aside: self.who.at[1], floor: low - 2.0, toward: 0.0, wind: FRONT, tall: 125.0, thick: 0.055 };
                self.desert.set_storm(device, Some(spec));
                self.storms += 1;
                Some(Weather::Coming)
            }
            Weather::Coming if self.since > COMES => Some(Weather::Raging),
            Weather::Raging if self.since > RAGES => Some(Weather::Clearing),
            Weather::Clearing if self.since > CLEARS => {
                self.desert.set_storm(device, None);
                self.rest = self.rest.min(9.0);
                Some(Weather::Calm)
            }
            _ => None,
        };
        if let Some(w) = next {
            (self.weather, self.since, self.out) = (w, 0.0, 0.0);
        }
        let hard = match self.weather {
            Weather::Calm => 0.0,
            Weather::Coming => ((self.since - COMES + 4.0) / 4.0).clamp(0.0, 1.0) * 0.7,
            Weather::Raging => 1.0,
            Weather::Clearing => 1.0 - self.since / CLEARS,
        };
        self.storm += (hard - self.storm) * (1.0 - (-dt * 2.0).exp());
        if self.weather == Weather::Clearing {
            self.desert.set_storm_thick(0.055 * (1.0 - self.since / CLEARS).max(0.0));
        }
        if self.weather != Weather::Calm {
            // its cells are ten metres wide: a few steps a second do
            self.airs += dt;
            if self.airs > 0.09 {
                self.desert.blow_storm(device, queue, self.airs);
                self.airs = 0.0;
            }
        }
        // nobody stands upright in the open; behind a crest they do, once they know about it
        if self.weather == Weather::Raging && self.state == State::Walking && !self.buried() && self.since < RAGES - 4.0 {
            let open = self.storms == 1 || self.land.shelter(self.who.at) < SHELTER;
            self.out = if open { self.out + dt } else { (self.out - dt).max(0.0) };
            if self.out > 2.4 {
                self.out = 0.0;
                self.fell();
            }
        }
    }

    /// Walls rise across the way, let someone through for a while, shut and run out.
    fn raise(&mut self, dt: f32) {
        if self.wall.is_some_and(|w| w.gone(self.time)) {
            (self.wall, self.rest) = (None, 0.0);
        }
        self.rest += dt;
        let (far, turn) = self.flag();
        // the first one comes once they have dug themselves out for the first time
        if self.wall.is_none() && self.rest > 14.0 && self.storms > 0 && !self.buried() && self.burial.is_none() && far > 46.0 && self.state == State::Walking && self.weather == Weather::Calm {
            let through = self.turn + turn;
            let side = if self.frame % 2 == 0 { 1.0 } else { -1.0 };
            let ahead = 27.0;
            let mid = [self.who.at[0] + through.cos() * ahead, self.who.at[1] + through.sin() * ahead];
            let harder = (self.storms.min(5) as f32 - 1.0) * 0.25;
            self.wall = Some(Wall { mid, through, long: 92.0, tall: 8.0 + harder, gap: side * 9.0, wander: -side * (0.7 + 0.3 * harder), wide: 9.0 - harder, born: self.time });
        }
    }

    /// The way to go for someone who walks by themselves: through the gap of the wall, if there is one.
    fn aim(&self, to: f32) -> (f32, f32) {
        let period = self.land.now.side() as f32 * self.land.now.cell();
        if let Some(w) = self.wall {
            let [along, through] = w.place(self.who.at, period);
            let (gap, wide) = w.gap_at(self.time + 1.5);
            if through < 5.0 && through > -45.0 && self.time - w.born < wall::STANDS + wall::FALLS * 0.7 {
                let open = wide > 1.6;
                let on = if !open { -16.0 } else if (along - gap).abs() > wide * 0.35 && through < -9.0 { through + 5.0 } else { 9.0 };
                let (s, c) = w.through.sin_cos();
                let by = [gap - along, on - through];
                let d = [c * by[1] - s * by[0], s * by[1] + c * by[0]];
                return (d[1].atan2(d[0]), if open { 2.9 } else { (by[1].abs() * 0.4).min(1.5) });
            }
        }
        (to, 1.9)
    }

    /// A hard pull to get out. Not more than three a second.
    pub fn pull(&mut self) {
        if let Some(b) = self.burial.as_mut().filter(|b| b.stage != Stage::Out) {
            b.heave(self.push);
            return;
        }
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
        self.flight = None;
        self.who = Wader { facing: self.turn, ..Wader::new(self.flags[self.next - 1]) };
        (self.stuck, self.state, self.burial, self.out, self.lift) = (0.0, State::Walking, None, 0.0, 0.0);
        self.marks.follow(self.who.at, 0.0);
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
    pub fn step(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, wish: &Wish, dt: f32) {
        let dt = dt.clamp(1e-4, 0.05);
        self.frame += 1;
        self.pull_wait -= dt;
        self.land.step(&self.desert, queue, dt);
        if self.tempest.is_some() {
            self.whirl(dt);
        } else {
            self.blow(device, queue, dt);
            self.raise(dt);
        }
        dust::drift(&mut self.dust, Vec3::X * (2.5 + 9.0 * self.storm), self.time, dt);
        if self.flight.is_some() {
            self.seconds += dt;
            self.move_on(dt);
            return;
        }
        if self.buried() {
            self.dig(wish, dt);
            self.marks.send(&mut self.desert, queue);
            self.move_on(dt);
            return;
        }
        // what broke out lies about for a while
        if let Some(b) = &mut self.burial {
            b.step(&self.land, &mut self.marks, &mut self.dust, dt);
            if b.slabs.is_empty() {
                self.burial = None;
            }
        }
        self.lift *= (-dt * 5.0).exp();
        // the walker
        let mut go = [0.0f32; 2];
        if self.state == State::Walking {
            self.seconds += dt;
            if wish.alone {
                let (far, turn) = self.flag();
                let to = self.turn + turn;
                // look for the firm way now and then and keep to it in between, or they dither
                if self.frame % 20 == 1 {
                    let now = self.land.now.firm_way(self.who.at, if far < 25.0 { to } else { to + 0.6 * turn_to(to, self.way).clamp(-1.0, 1.0) });
                    self.way += 0.5 * turn_to(self.way, now);
                }
                let (way, pace) = match self.tempest.as_ref().and_then(|t| t.flee(self.who.at)) {
                    Some(f) => f,
                    None => self.aim(self.way),
                };
                go = [way.cos() * pace, way.sin() * pace];
                if self.who.down > 0.45 {
                    self.pull();
                }
                // the camera keeps the tornado in the picture
                let see = self.tempest.as_ref().and_then(|t| t.tornado).map_or(self.who.facing, |t| {
                    let d = [t.foot[0] - self.who.at[0], t.foot[2] - self.who.at[1]];
                    if d[0].hypot(d[1]) < 170.0 { d[1].atan2(d[0]) - 0.12 } else { self.who.facing }
                });
                self.turn += turn_to(self.turn, see) * (1.0 - (-dt * if self.tempest.is_some() { 1.1 } else { 0.5 }).exp());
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
        let went = self.who.walk(&self.land.now, go, dt);
        self.lean_on_sand(was, dt);
        let step = (self.who.at[0] - was[0]).hypot(self.who.at[1] - was[1]);
        self.beat = (self.beat + step / tempest::stride(self.who.speed) * if self.who.down > 0.3 { 1.8 } else { 1.0 }).fract();
        self.marks.follow(self.who.at, 5.0);
        let grade = self.land.grade(self.who.at);
        if let Some(at) = went.foot.filter(|_| self.who.down < 0.35) {
            let (s, c) = self.who.facing.sin_cos();
            self.marks.stamp(Tread { at, toward: [c, s], deep: 0.05 + 0.07 * went.bed.loose + self.who.down.min(0.12) }, grade);
        }
        if self.who.down > 0.18 {
            self.marks.part(was, self.who.at, self.who.down, grade);
        }
        // the wind closes the tracks; a little at a time is all the eye can follow
        if self.frame % 12 == 0 {
            self.marks.fade(wind(), dt * 12.0, 45.0);
        }
        self.marks.send(&mut self.desert, queue);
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

    /// The storm pushes them along, and nobody gets up the flank of a wall: it slides away under them.
    fn lean_on_sand(&mut self, was: [f32; 2], dt: f32) {
        let push = 0.75 * self.storm * self.storm * self.gust() * (1.0 - self.land.shelter(self.who.at) / SHELTER).clamp(0.0, 1.0);
        self.who.at[0] += push * dt;
        let Some(w) = self.wall else { return };
        let period = self.land.now.side() as f32 * self.land.now.cell();
        let h = |p| w.height(p, period, self.time);
        let (here, before) = (h(self.who.at), h(was));
        if here > 0.45 && self.time - w.born < wall::STANDS {
            let e = 0.5;
            let up = Vec3::new(h([was[0] + e, was[1]]) - h([was[0] - e, was[1]]), 0.0, h([was[0], was[1] + e]) - h([was[0], was[1] - e])).normalize_or_zero();
            if here > before {
                self.who.at = was;
                self.who.speed *= 0.8;
            }
            self.who.at = [self.who.at[0] - up.x * 0.9 * dt, self.who.at[1] - up.z * 0.9 * dt];
            // it has run over them: the gap is shut, and that dune comes down
            if here > 1.0 && self.state == State::Walking {
                self.wall = Some(Wall { born: self.time - wall::STANDS, ..w });
                self.fell();
            }
        }
    }

    /// Under the sand.
    fn dig(&mut self, wish: &Wish, dt: f32) {
        let l = wish.go[0].hypot(wish.go[1]);
        self.push = (l > 0.2).then(|| self.turn + wish.go[0].atan2(wish.go[1]));
        if wish.alone && self.frame % 31 == 0 {
            self.push = self.burial.as_ref().map(|b| b.thin);
            self.pull();
        }
        let Some(b) = &mut self.burial else { return };
        if self.state == State::Walking {
            self.seconds += dt;
            // the dune they lie in goes on moving, and they with it
            b.base = self.land.height(b.from);
            b.step(&self.land, &mut self.marks, &mut self.dust, dt);
        }
        if b.stage == Stage::Falling && self.frame % 5 == 0 {
            let a = self.frame as f32 * 2.4;
            self.dust.push(Dust { at: Vec3::new(b.from[0] - 1.1 + 0.5 * a.sin(), b.base + 0.3 + 0.3 * a.cos().abs(), b.from[1] + 0.9 * (a * 1.7).sin()), by: Vec3::new(3.5, 0.4, 0.0), age: 0.0, last: 1.1, wide: 0.55, seed: a.fract() });
        }
        self.dusty = self.dusty.max(0.75 * b.covered());
        let (stage, at, floor) = (b.stage, b.at(), b.floor());
        self.who.at = at;
        match stage {
            Stage::Out => {
                self.way = self.who.facing;
                self.lift = floor - ground::foot(&self.land, &self.marks, at).y;
                self.rest = 6.0;
            }
            Stage::Lost => self.state = State::Lost,
            _ => {}
        }
    }

    /// Which moments of the puppet make the body now, and their shares.
    fn moments(&self) -> Option<[(usize, f32); 4]> {
        let b = self.burial.as_ref().filter(|b| b.stage != Stage::Out)?;
        let (act, t, up) = b.act();
        let first = self.puppet.walk;
        let line = |from: usize, n: usize| {
            let u = t * (n - 1) as f32;
            let k = (u as usize).min(n - 2);
            [(from + k, 1.0 - (u - k as f32)), (from + k + 1, u - k as f32), (from, 0.0), (from, 0.0)]
        };
        Some(match act {
            Act::Fall => line(first, FALLS),
            Act::Climb => line(first + FALLS + 3 * WORKS, CLIMBS),
            Act::Heave | Act::Dig => {
                let u = t * WORKS as f32;
                let (k, v) = (u as usize % WORKS, u.fract());
                let level = (up * 2.0).min(1.999);
                let (l, w) = (level as usize, level.fract());
                let at = |l: usize, k: usize| first + FALLS + l * WORKS + k % WORKS;
                [(at(l, k), (1.0 - w) * (1.0 - v)), (at(l, k + 1), (1.0 - w) * v), (at(l + 1, k), w * (1.0 - v)), (at(l + 1, k + 1), w * v)]
            }
            Act::Brace | Act::Swept | Act::Rise | Act::Sit => return None,
        })
    }

    /// How fast the ground near the walker should go now: every flag makes the land more restless.
    pub fn pace(&self) -> f32 {
        if self.buried() {
            return 0.0;
        }
        (0.10 + 0.06 * self.next as f32).min(0.6)
    }

    /// The wind comes in gusts.
    fn gust(&self) -> f32 {
        1.0 + 0.35 * (self.time * 1.7).sin() + 0.2 * (self.time * 4.1).sin()
    }

    /// Body, clothes and camera go on.
    fn move_on(&mut self, dt: f32) {
        self.time += dt;
        self.near += (if self.buried() { 0.66 } else { 1.0 } - self.near) * (1.0 - (-dt * 1.6).exp());
        let feet = self.feet();
        let soft = 1.0 - (-dt * 8.0).exp();
        self.yaw += ((faces(self.who.facing) - self.yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI) * soft;
        self.goes += ((self.who.speed * 2.2).min(1.0) - self.goes) * soft;
        // the wind they feel, with their own speed in it
        let gust = self.gust();
        let (fs, fc) = self.who.facing.sin_cos();
        let open = 1.0 - 0.85 * self.burial.as_ref().map_or(0.0, Burial::covered);
        let of = match &self.tempest {
            Some(t) => t.wind(feet + Vec3::Y) - self.flight.map_or(Vec3::ZERO, |f| f.by),
            None => Vec3::X * 7.0 * gust * (1.0 + 0.9 * self.storm),
        };
        let gale = of.with_y(0.0).length();
        let w = of * open - Vec3::new(fc, 0.0, fs) * self.who.speed;
        let (s, c) = self.yaw.sin_cos();
        // a robe held together by hand lets half of a gale go by
        let w = w / (1.0 + w.length() / 13.0);
        self.puppet.down = Vec3::NEG_Y;
        self.puppet.tidy = if self.buried() { 5.0 } else { 0.4 };
        if let Some(f) = &self.flight {
            let (w, down) = tempest::dressed(f.turn, w);
            (self.puppet.down, self.puppet.tidy) = (down, 2.5);
            self.puppet.play(tempest::flung(&self.puppet, f.t, (f.still * 2.0).min(0.6)), w, -4.0, dt);
            self.dusty += (0.25 - self.dusty) * (dt / 6.0);
            self.look += (feet - self.look) * (1.0 - (-dt * 7.0).exp());
            return;
        }
        let w = Vec3::new(c * w.x - s * w.z, 0.0, s * w.x + c * w.z);
        match self.moments() {
            Some(of) => self.puppet.play(of, w, 0.0, dt),
            None if self.tempest.is_some() => {
                let of = tempest::gait(&self.puppet, self.beat, self.who.speed, ((gale - 11.0) / 9.0).clamp(0.0, 1.0), self.time);
                self.puppet.play(of, w, self.who.down, dt);
            }
            None => self.puppet.go_on(self.beat, self.goes, w, self.who.down, dt),
        }
        // sand runs out of the clothes again
        self.dusty += (0.05 + 0.25 * self.storm - self.dusty) * (dt / 25.0);
        self.look += (feet - self.look) * (1.0 - (-dt * 7.0).exp());
    }

    /// Draws a picture into `out`.
    pub fn draw(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, out: &wgpu::TextureView, size: (u32, u32)) {
        let t = self.time;
        let feet = self.feet();
        let gust = self.gust();
        let mut things = Things::default();
        self.show_walker(&mut things, feet);
        if let Some(b) = &mut self.burial {
            b.show(&mut things);
        }
        if let Some(t) = &self.tempest {
            t.show(&mut things);
        }
        for (k, f) in self.flags.iter().enumerate().skip(1) {
            let foot = Vec3::new(f[0], self.land.now.smooth_height(f[0], f[1]), f[1]);
            flag(&mut things, foot, if k < self.next { [0.10, 0.22, 0.10] } else { [0.62, 0.035, 0.020] }, k as f32 * 0.21);
        }
        self.desert.set_things(device, &things);
        self.desert.follow(feet + Vec3::Y);
        let (s, c) = self.turn.sin_cos();
        let to = self.look + Vec3::Y * (1.45 - 0.55 * self.who.down);
        let mut at = to - Vec3::new(c * self.tilt.cos(), -self.tilt.sin(), s * self.tilt.cos()) * self.far * self.near + Vec3::new(-s, 0.0, c) * 0.5;
        at.y = at.y.max(self.land.now.smooth_height(at.x, at.z) + 0.5);
        let eye = Eye { at, to: to + Vec3::new(c, 0.0, s) * 2.0, fov: 56.0 };
        let mood = Mood { exposure: 0.85 * (1.0 + 1.5 * self.storm), blowing: (0.5 + 1.1 * self.storm) * gust, flap: 0.8 + 0.7 * self.storm, dusty: self.dusty, sand: NAMIB, haze: 0.00010, time: t, sand_gone: t * 8.0, ripples_gone: t * 0.02, ..Default::default() };
        self.desert.set_clouds(queue, &dust::puffs(&self.dust, at), self.tempest.as_ref().and_then(Tempest::twister).as_ref(), t);
        let mut enc = device.create_command_encoder(&Default::default());
        self.desert.draw(device, queue, &mut enc, out, size, &eye, &mood);
        queue.submit([enc.finish()]);
    }

    fn show_walker(&self, t: &mut Things, feet: Vec3) {
        let colors = [[0.035, 0.07, 0.42], [0.80, 0.30, 0.03]];
        match &self.flight {
            Some(f) => tempest::show(t, &self.puppet, colors, f.turn, Vec3::Y * 0.95, f.at),
            None => tempest::show(t, &self.puppet, colors, Quat::from_scaled_axis(self.lean) * Quat::from_rotation_y(self.yaw), Vec3::ZERO, feet - Vec3::Y * self.who.down),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mill_lay_scour_parity_mass_and_nonfinite() {
        let sea: Vec<f32> = (0..FIELD.0 * FIELD.0)
            .map(|i| 10.0 + ((i % FIELD.0) as f32 * 0.01).sin() * 2.0)
            .collect();
        let mut got = Mill::new(&sea);
        let mut want_sand = got.dunes.sand.clone();
        let mut want_under = std::collections::BTreeMap::<usize, f32>::new();
        let n = FIELD.0;
        let cell = FIELD.1;
        let period = n as f32 * cell;
        // Test across seam wrap-around (mid near 0, period) and all wall phases.
        let wall = Wall {
            mid: [1018.0, 4.0],
            through: 0.7,
            long: 92.0,
            tall: 8.5,
            gap: 9.0,
            wander: -0.7,
            wide: 9.0,
            born: 10.0,
        };
        for clock in [10.0f32, 12.0, 18.0, 28.0, 44.0, 54.0, 62.0] {
            got.lay(Some(&wall), clock);
            for i in 0..n * n {
                let h = wall.height([((i % n) as f32 + 0.5) * cell, ((i / n) as f32 + 0.5) * cell], period, clock);
                if h > 0.0 {
                    let was = *want_under.entry(i).or_insert(want_sand[i]);
                    want_sand[i] = was + h;
                } else if let Some(was) = want_under.get(&i) {
                    want_sand[i] = *was;
                }
            }
            let max_diff = got
                .dunes
                .sand
                .iter()
                .zip(&want_sand)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "clock={clock} max_diff={max_diff}");
        }
        got.lay(None, 70.0);
        for (i, was) in want_under {
            want_sand[i] = was;
        }
        assert_eq!(got.dunes.sand, want_sand);

        // Non-finite wall/clock must be a no-op.
        let snap = got.dunes.sand.clone();
        got.lay(Some(&wall), f32::NAN);
        got.lay(Some(&Wall { tall: f32::INFINITY, ..wall }), 20.0);
        assert_eq!(got.dunes.sand, snap);

        // Scour mass conservation + non-finite guards.
        let vol0: f64 = got.dunes.sand.iter().map(|&v| f64::from(v)).sum();
        for k in 0..100 {
            got.scour([512.0 + k as f32 * 0.5, 512.0, 12.0, 0.9], 1.0 + k as f32 * 0.1);
        }
        let vol1: f64 = got.dunes.sand.iter().map(|&v| f64::from(v)).sum();
        assert!(((vol1 - vol0) / vol0).abs() < 1e-6, "vol0={vol0} vol1={vol1}");
        got.scour([f32::NAN, 512.0, 12.0, 0.9], 20.0);
        got.scour([512.0, 512.0, 0.0, 0.9], 20.5);
        got.scour([512.0, 512.0, 1e20, 0.9], 21.0);
        got.scour([512.0, 512.0, 12.0, f32::INFINITY], 21.5);
        got.scour([f32::MAX, -1e25, 12.0, 0.9], 22.0);
        assert!(got.dunes.sand.iter().all(|v| v.is_finite() && *v >= 0.0));

        // Squeeze / spread edge cases.
        let mut buf = Vec::new();
        squeeze(&[], &mut buf);
        let mut slice = buf.as_slice();
        assert_eq!(spread(&mut slice), Some(vec![]));
        buf.clear();
        squeeze(&[1.0, f32::NAN, 3.0, f32::NEG_INFINITY], &mut buf);
        let mut slice = buf.as_slice();
        let dec = spread(&mut slice).unwrap();
        assert!(dec.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn bench_mill_lay_and_scour() {
        let sea = vec![12.0f32; FIELD.0 * FIELD.0];
        let mut mill = Mill::new(&sea);
        let wall = Wall {
            mid: [512.0, 512.0],
            through: 0.7,
            long: 92.0,
            tall: 8.5,
            gap: 9.0,
            wander: -0.7,
            wide: 9.0,
            born: 10.0,
        };
        let t0 = std::time::Instant::now();
        for k in 0..20 {
            let clock = 10.0 + k as f32 * 2.5;
            mill.lay(Some(&wall), clock);
        }
        mill.lay(None, 70.0);
        let lay_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = std::time::Instant::now();
        for k in 0..200 {
            let clock = 1.0 + k as f32 * 0.05;
            mill.scour([512.0 + (k as f32 * 0.2), 512.0, 12.0, 0.85], clock);
        }
        let scour_ms = t1.elapsed().as_secs_f64() * 1000.0;
        println!("BENCH mill_lay_20: {lay_ms:.3} ms, mill_scour_200: {scour_ms:.3} ms");
    }
}
