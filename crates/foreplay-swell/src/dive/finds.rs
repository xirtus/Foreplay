// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What the sea keeps: small things in the sand that a metal detector hears
//! and hands dig out, three bottles with pieces of a chart, and the
//! captain's chest where the chart leads.

use super::garden::luck;
use super::shape::{Shape, curve, kind};
use super::site::{Hole, Site};
use super::wreck;
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::TAU;

const GOLD: Vec3 = Vec3::new(1.0, 0.62, 0.12);
const SILVER: Vec3 = Vec3::new(0.72, 0.74, 0.78);
const BRASS: Vec3 = Vec3::new(0.78, 0.52, 0.18);
const RUBY: Vec3 = Vec3::new(0.85, 0.01, 0.06);
const GREEN: Vec3 = Vec3::new(0.01, 0.62, 0.22);
const BLUE: Vec3 = Vec3::new(0.03, 0.16, 0.90);

/// A kind of thing to find.
#[derive(Clone, Copy, Debug)]
pub struct Thing {
    pub name: &'static str,
    pub worth: u32,
    /// How many lie about.
    many: usize,
    /// A metal detector hears it.
    pub metal: bool,
    /// Only near the wreck.
    wreck: bool,
}

const fn thing(name: &'static str, worth: u32, many: usize, metal: bool, wreck: bool) -> Thing {
    Thing { name, worth, many, metal, wreck }
}

pub const CHART: usize = 0;
pub const CHEST: usize = 1;
pub const THINGS: [Thing; 16] = [
    thing("Piece of a sea chart", 50, 3, false, false),
    thing("The captain's chest", 12_000, 1, true, false),
    thing("Silver piece of eight", 60, 14, true, false),
    thing("Gold doubloon", 240, 9, true, true),
    thing("Pearl", 320, 4, false, false),
    thing("Ruby ring", 900, 2, true, true),
    thing("Gold chain", 650, 2, true, true),
    thing("Silver goblet", 420, 2, true, true),
    thing("Jewelled dagger", 1_100, 1, true, true),
    thing("Ship's bell", 1_500, 1, true, true),
    thing("Brass compass", 380, 2, true, false),
    thing("Gold bar", 2_400, 2, true, true),
    thing("Painted jar", 700, 2, false, false),
    thing("Sapphire brooch", 1_300, 1, true, false),
    thing("Lips of ruby", 3_000, 1, true, false),
    thing("Queen's crown", 5_000, 1, true, true),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Buried,
    /// Free, waiting for a hand.
    Bare,
    Taken,
}

#[derive(Clone, Copy, Debug)]
pub struct Find {
    pub what: usize,
    /// Its place on the floor before anybody digs.
    pub at: Vec3,
    /// Sand over it (m), and how much of that is dug away.
    pub deep: f32,
    pub dug: f32,
    turn: f32,
    pub state: State,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum News {
    /// Sand flies here.
    Digs(Vec3),
    Bare(usize),
    Taken(usize),
    /// The third piece: the chart is whole.
    Chart(Vec3),
    Opens(Vec3),
}

#[derive(Clone, Debug)]
pub struct Finds {
    pub all: Vec<Find>,
    pub worth: u32,
    pub charts: u32,
    /// How far the lid of the chest is up, 0 to 1.
    pub lid: f32,
    puff: f32,
}

impl Finds {
    /// Lays everything out, the same way for the same `seed`.
    #[must_use]
    pub fn new(site: &Site, seed: usize) -> Self {
        let mut all = Vec::new();
        for (what, t) in THINGS.iter().enumerate() {
            for k in 0..t.many {
                let id = seed * 7919 + what * 512 + k * 64;
                let place = (0..60)
                    .map(|j| {
                        if t.wreck {
                            let a = luck(id + j, 401) * TAU;
                            let r = 5.0 + 9.0 * luck(id + j, 402);
                            Vec2::new(wreck::PLACE.x + r * a.cos(), wreck::PLACE.y + 1.4 * r * a.sin())
                        } else if what == CHEST {
                            // in the deep sand behind the arch in the east
                            Vec2::new(70.0 + 6.0 * luck(id + j, 403), -34.0 - 8.0 * luck(id + j, 404))
                        } else {
                            Vec2::new(luck(id + j, 405) * 190.0 - 95.0, luck(id + j, 406) * 130.0 - 62.0)
                        }
                    })
                    .find(|p| {
                        let q = Vec3::new(p.x, site.floor(p.x, p.y) + 0.35, p.y);
                        site.rock(p.x, p.y) < 0.10 && site.stone(q).0 > 0.6
                    });
                let Some(p) = place else { continue };
                let bare = matches!(what, CHART | 4 | 12);
                let deep = if bare { 0.0 } else if what == CHEST { 0.50 } else { 0.12 + 0.26 * luck(id, 407) };
                all.push(Find { what, at: Vec3::new(p.x, site.floor(p.x, p.y), p.y), deep, dug: 0.0, turn: luck(id, 408) * TAU, state: if bare { State::Bare } else { State::Buried } });
            }
        }
        Self { all, worth: 0, charts: 0, lid: 0.0, puff: 0.0 }
    }

    /// The nearest metal still in the sand: how far, and which way.
    #[must_use]
    pub fn metal(&self, p: Vec3) -> Option<(f32, Vec3)> {
        self.all.iter().filter(|f| f.state == State::Buried && THINGS[f.what].metal).map(|f| (f.at.distance(p), f.at)).filter(|f| f.0 < 11.0).min_by(|a, b| a.0.total_cmp(&b.0))
    }

    /// What a hand at `p` can do something with.
    #[must_use]
    pub fn reach(&self, p: Vec3) -> Option<usize> {
        self.all.iter().enumerate().filter(|(_, f)| f.state != State::Taken).map(|(k, f)| (k, f.at.distance(p))).filter(|f| f.1 < if self.all[f.0].state == State::Bare { 1.9 } else { 1.6 }).min_by(|a, b| a.1.total_cmp(&b.1)).map(|f| f.0)
    }

    /// Where the chart leads, once it is whole.
    #[must_use]
    pub fn mark(&self) -> Option<Vec3> {
        let c = self.all.iter().find(|f| f.what == CHEST)?;
        (self.charts >= 3 && c.state != State::Taken).then_some(c.at)
    }

    /// `works` while the hands are at it.
    pub fn step(&mut self, site: &mut Site, p: Vec3, works: bool, dt: f32, mut hear: impl FnMut(News)) {
        if self.lid > 0.0 && self.lid < 1.0 {
            self.lid = (self.lid + dt * 0.6).min(1.0);
        }
        if !works {
            return;
        }
        let Some(k) = self.reach(p) else { return };
        let f = &mut self.all[k];
        match f.state {
            State::Buried => {
                if f.dug == 0.0 {
                    // the shape of a hole follows the last ones in the picture, so old ones are forgotten
                    if site.holes.len() >= 14 {
                        site.holes.remove(0);
                    }
                    site.holes.push(Hole { at: Vec2::new(f.at.x, f.at.z), wide: if f.what == CHEST { 0.95 } else { 0.42 }, deep: 0.0 });
                }
                f.dug += dt * 0.16;
                if let Some(h) = site.holes.iter_mut().find(|h| h.at.distance(Vec2::new(f.at.x, f.at.z)) < 0.05) {
                    h.deep = f.dug.min(f.deep + 0.03);
                }
                self.puff += dt;
                if self.puff > 0.11 {
                    self.puff = 0.0;
                    hear(News::Digs(f.at - Vec3::Y * f.dug * 0.5));
                }
                if f.dug >= f.deep {
                    f.state = State::Bare;
                    hear(News::Bare(f.what));
                }
            }
            State::Bare => {
                f.state = State::Taken;
                self.worth += THINGS[f.what].worth;
                let at = f.at;
                hear(News::Taken(f.what));
                if f.what == CHEST {
                    self.lid = 1e-3;
                    hear(News::Opens(at));
                }
                if f.what == CHART {
                    self.charts += 1;
                    if let Some(at) = self.mark() {
                        hear(News::Chart(at));
                    }
                }
            }
            State::Taken => {}
        }
    }

    /// Where each one lies now, for the picture: what, place, turn.
    pub fn seen(&self) -> impl Iterator<Item = (usize, Vec3, Quat)> + '_ {
        self.all.iter().filter(|f| f.state != State::Taken || f.what == CHEST).filter(|f| f.dug > 0.0 || f.deep == 0.0).map(|f| {
            let tilt = if f.what == CHEST { 0.10 } else { 0.35 };
            (f.what, f.at - Vec3::Y * (f.deep - 0.01), Quat::from_rotation_y(f.turn) * Quat::from_rotation_z(tilt) * Quat::from_rotation_x(tilt * 0.6))
        })
    }
}

fn ring(r: f32, thick: f32, k: f32, c: Vec3) -> Shape {
    let mut s = Shape::default();
    let line: Vec<Vec3> = (0..=36).map(|i| { let a = i as f32 / 36.0 * TAU; Vec3::new(r * a.cos(), r + r * a.sin(), 0.0) }).collect();
    s.sweep(&line, 10, k, |_| Vec3::Z, |_| Vec2::splat(thick), |_, _| c);
    s
}

fn turned(line: &[(f32, f32)], round: usize, k: f32, c: Vec3) -> Shape {
    let mut s = Shape::default();
    s.lathe(&line.iter().map(|(r, y)| Vec2::new(*r, *y)).collect::<Vec<_>>(), round, k, |_, _| c);
    s
}

fn coin(c: Vec3, k: f32) -> Shape {
    let mut s = Shape::default();
    // struck by hand: not round, not flat
    let line = [(0.0, 0.0), (0.0165, 0.0004), (0.019, 0.0016), (0.0165, 0.0030), (0.0140, 0.0022), (0.0095, 0.0031), (0.0, 0.0028)];
    s.lathe(&line.map(|(r, y)| Vec2::new(r, y)), 36, k, |_, _| c);
    for v in &mut s.corners {
        let a = v.at[2].atan2(v.at[0]);
        let m = 1.0 + 0.05 * (a * 2.0 + 0.7).sin() + 0.03 * (a * 5.0).cos();
        v.at[0] *= m;
        v.at[2] *= m;
        v.at[1] += 0.0006 * (a * 3.0).sin();
    }
    s
}

/// Both lips, softly closed.
fn lips() -> Shape {
    let mut s = Shape::default();
    for up in [1.0f32, -1.0] {
        let line: Vec<Vec3> = (0..=24)
            .map(|i| {
                let x = i as f32 / 12.0 - 1.0;
                let bow = if up > 0.0 { 0.0062 * (1.0 - x * x) - 0.0030 * (-(x * 5.0).powi(2)).exp() } else { -0.0068 * (1.0 - x * x) };
                Vec3::new(x * 0.026, bow, 0.004 * (1.0 - x * x))
            })
            .collect();
        s.sweep(&line, 16, kind::GLOSS, |_| Vec3::Y, |t| { let m = 1.0 - (t * 2.0 - 1.0).powi(2); Vec2::new(0.0015 + 0.0075 * m, 0.0012 + 0.0072 * m) }, |_, _| RUBY);
    }
    let rim: Vec<Vec3> = (0..=40).map(|i| { let a = i as f32 / 40.0 * TAU; Vec3::new(0.032 * a.cos(), 0.0175 * a.sin(), -0.002) }).collect();
    s.sweep(&rim, 8, kind::GOLD, |_| Vec3::Z, |_| Vec2::splat(0.0018), |_, _| GOLD);
    let mut out = Shape::default();
    out.add(&s, Vec3::Y * 0.012, Quat::from_rotation_x(-1.2));
    out
}

fn dagger() -> Shape {
    let mut s = Shape::default();
    let z = |v: f32| Vec3::new(0.0, 0.012, v);
    s.sweep(&[z(0.02), z(0.10), z(0.20), z(0.27), z(0.30)], 8, kind::METAL, |_| Vec3::Y, |t| Vec2::new(0.015 * (1.0 - t.powi(3)) + 0.0004, 0.0032 * (1.0 - 0.8 * t)), |_, _| SILVER);
    s.sweep(&[Vec3::new(-0.055, 0.012, 0.024), Vec3::new(-0.03, 0.012, 0.014), Vec3::new(0.0, 0.012, 0.012), Vec3::new(0.03, 0.012, 0.014), Vec3::new(0.055, 0.012, 0.024)], 10, kind::GOLD, |_| Vec3::Y, |t| Vec2::splat(0.0055 + 0.003 * (t * 2.0 - 1.0).abs()), |_, _| GOLD);
    s.sweep(&[z(0.012), z(-0.03), z(-0.07), z(-0.095)], 14, kind::GOLD, |_| Vec3::Y, |t| Vec2::splat(0.0088 + 0.0016 * (t * 24.0).sin()), |t, _| if (t * 4.0).fract() < 0.5 { GOLD } else { GOLD * 0.6 });
    s.ball(z(-0.105), Vec3::splat(0.014), 1.0, 16, kind::GLOSS, |_| RUBY);
    s
}

fn crown() -> Shape {
    let mut s = Shape::default();
    s.lathe(&[Vec2::new(0.086, 0.0), Vec2::new(0.092, 0.002), Vec2::new(0.092, 0.012), Vec2::new(0.089, 0.014), Vec2::new(0.090, 0.040), Vec2::new(0.094, 0.043), Vec2::new(0.094, 0.050), Vec2::new(0.085, 0.052), Vec2::new(0.085, 0.004), Vec2::new(0.086, 0.0)], 60, kind::GOLD, |_, _| GOLD);
    for k in 0..8 {
        let a = k as f32 / 8.0 * TAU;
        let (o, n) = (Vec3::new(0.090 * a.cos(), 0.0, 0.090 * a.sin()), Vec3::new(a.cos(), 0.0, a.sin()));
        s.ball(o + Vec3::Y * 0.027 + n * 0.003, Vec3::splat(0.0085), 0.8, 12, kind::GLOSS, |_| [RUBY, GREEN, BLUE][k % 3]);
        // arches to the top on every second one, points between
        if k % 2 == 0 {
            let line = [o + Vec3::Y * 0.048, o * 1.12 + Vec3::Y * 0.085, o * 0.75 + Vec3::Y * 0.125, Vec3::Y * 0.128];
            s.sweep(&curve(&line, 18), 8, kind::GOLD, |_| n, |_| Vec2::new(0.0058, 0.0028), |_, _| GOLD);
        } else {
            s.sweep(&[o + Vec3::Y * 0.048, o * 1.05 + Vec3::Y * 0.072, o * 1.10 + Vec3::Y * 0.090], 8, kind::GOLD, |_| n, |t| Vec2::new(0.011 * (1.0 - t) + 0.002, 0.003), |_, _| GOLD);
            s.ball(o * 1.11 + Vec3::Y * 0.096, Vec3::splat(0.0068), 1.0, 10, kind::GLOSS, |_| Vec3::new(0.85, 0.80, 0.76));
        }
    }
    s.ball(Vec3::Y * 0.143, Vec3::splat(0.0155), 1.0, 18, kind::GOLD, |_| GOLD);
    s
}

/// A coin, a ring, a cup: each thing as it lies in the sand.
fn small(what: usize) -> Shape {
    let mut s = Shape::default();
    match what {
        CHART => {
            // a bottle with a roll of paper in it
            let b = turned(&[(0.0, -0.13), (0.036, -0.128), (0.040, -0.12), (0.040, 0.03), (0.034, 0.055), (0.015, 0.085), (0.0135, 0.125), (0.0165, 0.128), (0.0165, 0.136), (0.0, 0.137)], 28, kind::GLASS, Vec3::new(0.10, 0.55, 0.35));
            s.add(&turned(&[(0.0, 0.105), (0.0115, 0.106), (0.013, 0.150), (0.0, 0.151)], 14, kind::OAK, Vec3::splat(0.9)), Vec3::ZERO, Quat::IDENTITY);
            s.add(&turned(&[(0.0, -0.11), (0.021, -0.108), (0.021, 0.035), (0.0, 0.036)], 18, kind::PLAIN, Vec3::new(0.86, 0.72, 0.46)), Vec3::ZERO, Quat::IDENTITY);
            s.add(&b, Vec3::ZERO, Quat::IDENTITY);
            let mut o = Shape::default();
            o.add(&s, Vec3::Y * 0.030, Quat::from_rotation_x(1.35));
            return o;
        }
        2 => s = coin(SILVER, kind::METAL),
        3 => s = coin(GOLD, kind::GOLD),
        4 => {
            // a shell with a pearl on its lip
            for up in [1.0f32, -1.0] {
                let from = s.corners.len();
                let n = 40;
                for r in 0..=12 {
                    for k in 0..=n {
                        let (t, a) = (r as f32 / 12.0, (k as f32 / n as f32 - 0.5) * 2.5);
                        let rib = 1.0 + 0.05 * (a * 17.0).cos() * t;
                        let rad = 0.115 * t * rib * (1.0 - 0.10 * a * a);
                        let h = 0.045 * (1.0 - t * t) + 0.004 * (a * 17.0).cos() * t;
                        let open = if up > 0.0 { 0.55 } else { 0.0 };
                        let p = Quat::from_rotation_x(-open) * Vec3::new(rad * a.sin(), up * h + 0.004, rad * a.cos());
                        s.corners.push(crate::look::Corner { at: (p + Vec3::Y * 0.045).to_array(), normal: [0.0, up, 0.0], colour: Vec3::new(0.80, 0.62, 0.66).lerp(Vec3::new(0.45, 0.22, 0.30), t * (0.5 + 0.5 * (t * 26.0).sin())).to_array(), kind: kind::GLOSS });
                    }
                }
                s.strips(from, 13, n + 1);
                s.smooth(from);
            }
            s.ball(Vec3::new(0.0, 0.034, 0.055), Vec3::splat(0.014), 1.0, 22, kind::GLOSS, |_| Vec3::new(0.95, 0.88, 0.84));
        }
        5 => {
            s = ring(0.0105, 0.0016, kind::GOLD, GOLD);
            s.ball(Vec3::Y * 0.0245, Vec3::new(0.0055, 0.0042, 0.0050), 0.7, 14, kind::GLOSS, |_| RUBY);
        }
        6 => {
            for k in 0..46 {
                let link = ring(0.0062, 0.0013, kind::GOLD, GOLD);
                let a = k as f32 * 0.36;
                let r = 0.045 + 0.018 * (k as f32 * 0.21).sin() + 0.001 * k as f32;
                s.add(&link, Vec3::new(r * a.cos(), 0.002 + 0.004 * luck(k, 420), r * a.sin()), Quat::from_rotation_y(-a) * Quat::from_rotation_x(if k % 2 == 0 { 1.3 } else { 0.35 }));
            }
        }
        7 => s = turned(&[(0.0, 0.0), (0.036, 0.001), (0.038, 0.005), (0.014, 0.014), (0.0075, 0.034), (0.012, 0.045), (0.0075, 0.056), (0.012, 0.072), (0.034, 0.088), (0.041, 0.118), (0.040, 0.150), (0.0375, 0.150), (0.038, 0.118), (0.031, 0.092), (0.0, 0.082)], 40, kind::METAL, SILVER),
        8 => return dagger(),
        9 => {
            s = turned(&[(0.0, 0.215), (0.045, 0.214), (0.075, 0.195), (0.088, 0.150), (0.098, 0.085), (0.118, 0.030), (0.142, 0.006), (0.146, 0.0), (0.138, 0.002), (0.108, 0.035), (0.088, 0.09), (0.078, 0.15), (0.0, 0.19)], 48, kind::GOLD, BRASS);
            s.add(&ring(0.026, 0.008, kind::GOLD, BRASS), Vec3::Y * 0.205, Quat::IDENTITY);
            s.ball(Vec3::Y * 0.018, Vec3::splat(0.022), 1.0, 14, kind::IRON, |_| Vec3::splat(0.4));
        }
        10 => {
            s = turned(&[(0.0, 0.0), (0.040, 0.001), (0.043, 0.004), (0.043, 0.020), (0.040, 0.023), (0.037, 0.021), (0.036, 0.015), (0.0, 0.0145)], 44, kind::GOLD, BRASS);
            s.sweep(&[Vec3::new(-0.028, 0.0175, 0.0), Vec3::new(0.0, 0.0175, 0.0), Vec3::new(0.028, 0.0175, 0.0)], 6, kind::PLAIN, |_| Vec3::Y, |t| Vec2::new(0.0045 * (1.0 - (t * 2.0 - 1.0).abs()) + 0.0003, 0.0007), |t, _| if t < 0.5 { RUBY } else { SILVER });
        }
        11 => s.ball(Vec3::Y * 0.018, Vec3::new(0.034, 0.018, 0.082), 0.35, 28, kind::GOLD, |_| GOLD),
        12 => {
            let c = |y: f32, a: f32| if (0.10..0.17).contains(&y) { if (a * 7.0 + (y * 60.0).sin()).sin() > 0.0 { BLUE } else { Vec3::new(0.85, 0.78, 0.65) } } else { Vec3::new(0.72, 0.28, 0.12) };
            let l = [(0.0, 0.0), (0.035, 0.002), (0.042, 0.010), (0.075, 0.06), (0.098, 0.12), (0.092, 0.18), (0.055, 0.225), (0.036, 0.25), (0.036, 0.285), (0.052, 0.300), (0.046, 0.303), (0.030, 0.285), (0.030, 0.25), (0.0, 0.22)];
            s.lathe(&l.map(|(r, y)| Vec2::new(r, y)), 48, kind::GLOSS, c);
            for x in [-1.0f32, 1.0] {
                s.sweep(&curve(&[Vec3::new(x * 0.040, 0.275, 0.0), Vec3::new(x * 0.095, 0.270, 0.0), Vec3::new(x * 0.088, 0.190, 0.0)], 14), 10, kind::GLOSS, |_| Vec3::Z, |_| Vec2::splat(0.0075), |_, _| Vec3::new(0.72, 0.28, 0.12));
            }
            let mut o = Shape::default();
            o.add(&s, Vec3::Y * 0.07, Quat::from_rotation_x(1.1));
            return o;
        }
        13 => {
            s = turned(&[(0.0, 0.0), (0.022, 0.0005), (0.024, 0.003), (0.019, 0.006), (0.0, 0.0065)], 36, kind::GOLD, GOLD);
            s.ball(Vec3::Y * 0.007, Vec3::new(0.013, 0.0065, 0.010), 0.8, 20, kind::GLOSS, |_| BLUE);
            for k in 0..14 {
                let a = k as f32 / 14.0 * TAU;
                s.ball(Vec3::new(0.0195 * a.cos(), 0.006, 0.0195 * a.sin()), Vec3::splat(0.0024), 1.0, 8, kind::GLOSS, |_| Vec3::splat(0.95));
            }
        }
        14 => return lips(),
        15 => return crown(),
        _ => {}
    }
    s
}

/// The chest: its body with all that is in it, and the lid, hinged at its own origin.
fn chest() -> [Shape; 2] {
    let (x, y, z) = (0.36f32, 0.30f32, 0.24f32);
    let mut b = Shape::default();
    let board = |s: &mut Shape, a: Vec3, c: Vec3, up: Vec3, size: Vec2, id: usize| s.sweep(&[a, a.lerp(c, 0.3) + up * 0.002, a.lerp(c, 0.7) - up * 0.002, c], 9, kind::OAK, |_| up, |_| size, |_, _| Vec3::splat(0.5 + 0.5 * luck(id, 430)));
    for k in 0..4 {
        let h = 0.045 + k as f32 * 0.078;
        for s in [-1.0f32, 1.0] {
            board(&mut b, Vec3::new(-x, h, s * z), Vec3::new(x, h, s * z), Vec3::Y, Vec2::new(0.018, 0.041), k * 4);
            board(&mut b, Vec3::new(s * x, h, -z), Vec3::new(s * x, h, z), Vec3::Y, Vec2::new(0.018, 0.041), k * 4 + 1);
        }
    }
    for k in 0..4 {
        let d = (k as f32 - 1.5) * 0.12;
        board(&mut b, Vec3::new(-x, 0.02, d), Vec3::new(x, 0.02, d), Vec3::Z, Vec2::new(0.016, 0.062), 40 + k);
    }
    for u in [-0.24f32, 0.24] {
        let band = [Vec3::new(u, y + 0.02, z + 0.021), Vec3::new(u, 0.0, z + 0.022), Vec3::new(u, -0.004, 0.0), Vec3::new(u, 0.0, -z - 0.022), Vec3::new(u, y + 0.02, -z - 0.021)];
        b.sweep(&band, 8, kind::IRON, |t| if (0.2..0.8).contains(&t) { Vec3::Y } else { Vec3::Z }, |_| Vec2::new(0.024, 0.004), |_, _| Vec3::splat(0.45));
    }
    // a heap of gold with all sorts in it
    let from = b.corners.len();
    let n = 26;
    for r in 0..=n {
        for k in 0..=n {
            let (u, v) = (k as f32 / n as f32 * 2.0 - 1.0, r as f32 / n as f32 * 2.0 - 1.0);
            let h = 0.20 + 0.075 * (1.0 - u * u) * (1.0 - v * v) + 0.012 * luck(r * 40 + k, 431);
            b.corners.push(crate::look::Corner { at: [u * (x - 0.02), h, v * (z - 0.02)], normal: [0.0, 1.0, 0.0], colour: GOLD.to_array(), kind: kind::GOLD });
        }
    }
    b.strips(from, n + 1, n + 1);
    b.smooth(from);
    let gold = coin(GOLD, kind::GOLD);
    let silver = coin(SILVER, kind::METAL);
    for k in 0..330 {
        let (u, v) = (luck(k, 432) * 2.0 - 1.0, luck(k, 433) * 2.0 - 1.0);
        let h = 0.212 + 0.080 * (1.0 - u * u) * (1.0 - v * v) + 0.012 * luck(k, 434);
        b.add(if k % 7 == 0 { &silver } else { &gold }, Vec3::new(u * (x - 0.05), h, v * (z - 0.05)), Quat::from_rotation_y(luck(k, 435) * TAU) * Quat::from_rotation_x((luck(k, 436) - 0.5) * 1.5) * Quat::from_rotation_z((luck(k, 437) - 0.5) * 1.2));
    }
    b.add(&crown(), Vec3::new(-0.13, 0.27, 0.02), Quat::from_rotation_z(0.45));
    b.add(&small(7), Vec3::new(0.17, 0.27, 0.05), Quat::from_rotation_x(1.2) * Quat::from_rotation_z(0.4));
    for k in 0..26 {
        let (u, v) = (luck(k, 438) * 1.7 - 0.85, luck(k, 439) * 1.7 - 0.85);
        let h = 0.232 + 0.080 * (1.0 - u * u) * (1.0 - v * v);
        b.ball(Vec3::new(u * x * 0.9, h, v * z * 0.9), Vec3::new(0.013, 0.009, 0.011), 0.55, 10, kind::GLOSS, |_| [RUBY, GREEN, BLUE][k % 3]);
    }
    // the lid: a half barrel of boards, hinged along the back
    let mut l = Shape::default();
    for k in 0..9 {
        let a = (k as f32 + 0.5) / 9.0 * std::f32::consts::PI;
        let c = Vec3::new(0.0, 0.17 * a.sin(), z - z * a.cos() * 1.0);
        let up = Vec3::new(0.0, 0.17 * a.cos(), z * a.sin()).normalize();
        board(&mut l, c - Vec3::X * x, c + Vec3::X * x, up, Vec2::new(0.015, 0.046), 60 + k);
    }
    for s in [-1.0f32, 1.0] {
        l.ball(Vec3::new(s * (x - 0.01), 0.005, z), Vec3::new(0.013, 0.17, z), 1.0, 22, kind::OAK, |_| Vec3::splat(0.6));
    }
    for u in [-0.24f32, 0.24] {
        let band: Vec<Vec3> = (0..=14).map(|k| { let a = k as f32 / 14.0 * std::f32::consts::PI; Vec3::new(u, 0.188 * a.sin(), z - (z + 0.018) * a.cos()) }).collect();
        l.sweep(&band, 8, kind::IRON, |t| { let a = t * std::f32::consts::PI; Vec3::new(0.0, a.sin(), -a.cos()) }, |_| Vec2::new(0.024, 0.004), |_, _| Vec3::splat(0.45));
    }
    l.ball(Vec3::new(0.0, -0.02, z * 2.0 + 0.02), Vec3::new(0.045, 0.055, 0.012), 0.6, 14, kind::GOLD, |_| BRASS * 0.8);
    [b, l]
}

/// Where the lid's hinge sits on the chest's body.
pub const HINGE: Vec3 = Vec3::new(0.0, 0.325, -0.24);

/// One mesh for every kind in [`THINGS`], and the chest's lid after them.
#[must_use]
pub fn shapes() -> Vec<Shape> {
    let [body, lid] = chest();
    let mut out: Vec<Shape> = (0..THINGS.len()).map(small).collect();
    out[CHEST] = body;
    out.push(lid);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_coin_is_heard_dug_out_and_taken() {
        let mut site = Site::reef().expect("the reef");
        let mut f = Finds::new(&site, 1);
        assert!(f.all.len() > 40, "{}", f.all.len());
        let k = f.all.iter().position(|f| f.what == 2).expect("silver");
        let p = f.all[k].at + Vec3::Y * 0.8;
        assert!(f.metal(p).is_some_and(|m| m.0 < 1.0));
        let mut told = Vec::new();
        for _ in 0..60 * 4 {
            f.step(&mut site, p, true, 1.0 / 60.0, |n| told.push(n));
        }
        assert!(told.contains(&News::Bare(2)) && told.contains(&News::Taken(2)) && f.worth >= 60);
        assert!(!site.holes.is_empty());
        // three pieces of the chart show the way to the chest
        assert!(f.mark().is_none());
        for k in 0..f.all.len() {
            if f.all[k].what == CHART {
                f.step(&mut site, f.all[k].at, true, 0.1, |_| {});
            }
        }
        assert_eq!(f.charts, 3);
        assert!(f.mark().is_some());
    }

    #[test]
    fn everything_has_a_shape() {
        let all = shapes();
        assert_eq!(all.len(), THINGS.len() + 1);
        for (k, s) in all.iter().enumerate() {
            assert!(s.tris.len() > 100 && s.corners.iter().all(|c| Vec3::from(c.at).is_finite() && Vec3::from(c.normal).is_finite()), "{k}");
            assert!(s.tris.iter().all(|i| (*i as usize) < s.corners.len()));
        }
    }
}
