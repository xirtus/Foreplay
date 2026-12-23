// SPDX-License-Identifier: MPL-2.0
//! The painted architecture round a picture: slender columns, a cusped arch, a gable with leaves
//! along its back, little towers, and a base with the writing. White glass, gold from silver stain.
//! Carved in the round like everything else on the stage and then painted.

use crate::cast::stuff;
use crate::props::{ball, disc, sheet, tube, with};
use crate::stage::Thing;
use crate::stations::rack;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use matsynth::script::{Line, roman};

/// Outline of the stone opening: width, height, and height at which the arch springs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Opening {
    pub wide: f32,
    pub high: f32,
    pub spring: f32,
}

impl Opening {
    /// Distance inside the outline, negative outside.
    #[must_use]
    pub fn inside(&self, p: Vec2) -> f32 {
        let a = self.wide * 0.5;
        let side = a - p.x.abs();
        if self.square() {
            return side.min(p.y).min(self.high - p.y);
        }
        if p.y <= self.spring {
            return side.min(p.y);
        }
        let rise = self.high - self.spring;
        // arcs through the springing and the point, standing upright on the springing line
        let r = (a * a + rise * rise) / (2.0 * a);
        r - vec2(p.x.abs() + r - a, p.y - self.spring).length()
    }
    /// The picture's own field: middle x, foot, width, height.
    #[must_use]
    pub fn picture(&self) -> [f32; 4] {
        let wide = self.wide - 0.23;
        let spring = if self.square() { self.high - 0.82 } else { self.spring };
        [0.0, 0.335, wide, spring - 0.335 + 0.06]
    }

    /// Whether the top is flat, as in a panel among others.
    #[must_use]
    pub fn square(&self) -> bool {
        self.spring >= self.high
    }
}

const GOLD: Vec3 = vec3(1.0, 0.70, 0.16);
const PALE: Vec3 = vec3(0.96, 0.96, 0.90);

fn dye(t: Thing, c: Vec3) -> Thing {
    Thing { tint: vec![c; t.at.len()], ..t }
}

fn arch(half: f32, foot: f32, rise: f32, n: usize) -> Vec<Vec2> {
    let r = (half * half + rise * rise) / (2.0 * half);
    let end = (rise / r).asin();
    let mut v: Vec<Vec2> = (0..=n)
        .map(|i| {
            let a = end * i as f32 / n as f32;
            vec2(-(r * a.cos() - (r - half)), foot + r * a.sin())
        })
        .collect();
    let back: Vec<Vec2> = v.iter().rev().skip(1).map(|p| vec2(-p.x, p.y)).collect();
    v.extend(back);
    v
}

fn lift(p: &[Vec2], z: f32) -> Vec<Vec3> {
    p.iter().map(|p| p.extend(z)).collect()
}

/// A curled leaf, `d` the way it grows.
fn leaf(at: Vec2, d: Vec2, s: f32, z: f32) -> Thing {
    let side = vec2(d.y, -d.x);
    let mut t = ball(at.extend(z), Vec3::splat(s * 0.30));
    for k in [-1.0f32, 0.0, 1.0] {
        let path: Vec<Vec3> = (0..=8)
            .map(|i| {
                let u = i as f32 / 8.0;
                let q = at + d * s * (u - 0.35 * u * u * k.abs()) + side * s * k * (0.75 * u - 0.15 * u * u);
                q.extend(z + s * 0.55 * (u * 2.6).sin())
            })
            .collect();
        t = with(t, tube(&path, |u| s * 0.24 * (1.0 - 0.75 * (2.0 * u - 0.9).abs().powi(2)).max(0.12), 7));
    }
    dye(t, GOLD)
}

/// A flower on top of a gable or a tower.
fn finial(at: Vec2, s: f32, z: f32) -> Thing {
    let up = tube(&[at.extend(z), (at + vec2(0.0, 1.9 * s)).extend(z)], |_| s * 0.16, 8);
    let mut t = dye(up, PALE);
    for (h, k) in [(0.75f32, 1.0f32), (1.45, 0.62)] {
        for d in [vec2(-0.85, 0.52), vec2(0.85, 0.52), vec2(-0.25, 0.6), vec2(0.25, 0.6)] {
            t = with(t, leaf(at + vec2(0.0, h * s), d, s * 0.62 * k, z + s * 0.12));
        }
    }
    with(t, dye(ball((at + vec2(0.0, 2.05 * s)).extend(z), Vec3::splat(s * 0.22)), GOLD))
}

/// A little tower: shaft with a blind window, a gablet, a spire with leaves.
fn tower(x: f32, foot: f32, wide: f32, high: f32, z: f32) -> Thing {
    let shaft = high * 0.46;
    let b = |a: Vec2, s: Vec2, d: f32| crate::props::beam(a.extend(z), s.extend(d), bevy_math::Quat::IDENTITY, 0);
    let mut t = dye(b(vec2(x, foot + shaft * 0.5), vec2(wide, shaft), wide * 0.7), PALE);
    let hole = arch(wide * 0.24, foot + shaft * 0.62, wide * 0.40, 8);
    let mut path = vec![vec2(-wide * 0.24, foot + shaft * 0.16)];
    path.extend(hole);
    path.push(vec2(wide * 0.24, foot + shaft * 0.16));
    let path: Vec<Vec2> = path.into_iter().map(|p| p + vec2(x, 0.0)).collect();
    t = with(t, dye(tube(&lift(&path, z + wide * 0.36), |_| wide * 0.07, 7), GOLD));
    for y in [foot, foot + shaft] {
        t = with(t, dye(b(vec2(x, y), vec2(wide * 1.3, wide * 0.18), wide), GOLD));
    }
    let top = foot + shaft;
    let g = [vec2(x - wide * 0.62, top), vec2(x, top + wide * 1.25), vec2(x + wide * 0.62, top)];
    t = with(t, dye(tube(&lift(&g, z + wide * 0.32), |_| wide * 0.09, 7), PALE));
    // the spire
    let tip = foot + high;
    t = with(t, dye(tube(&[vec3(x, top, z), vec3(x, tip, z)], |u| wide * 0.42 * (1.0 - u) + wide * 0.05, 4), PALE));
    for i in 1..6 {
        let u = i as f32 / 6.0;
        let r = wide * 0.42 * (1.0 - u) + wide * 0.05;
        for s in [-1.0f32, 1.0] {
            t = with(t, leaf(vec2(x + s * r, top + (tip - top) * u), vec2(0.8 * s, 0.6), wide * 0.24, z));
        }
    }
    with(t, finial(vec2(x, tip - wide * 0.05), wide * 0.36, z))
}

/// Builds the frame. `text` is the writing at the foot, `number` the number of the station.
#[must_use]
pub fn frame(o: &Opening, number: usize, text: &str) -> Vec<Thing> {
    let [_, low, wide, tall] = o.picture();
    let half = wide * 0.5;
    let top = low + tall;
    let mut white = Thing { both: true, ..Thing::default() };
    let mut add = |t: Thing| {
        let w = std::mem::take(&mut white);
        white = with(w, t);
    };
    // columns: two slim shafts on each side, with rings, bases and capitals
    let foot = top - half * 0.98;
    for s in [-1.0f32, 1.0] {
        for (x, r) in [(half + 0.016, 0.013), (half + 0.046, 0.018)] {
            let x = x * s;
            add(dye(tube(&[vec3(x, low - 0.02, 0.0), vec3(x, foot, 0.0)], |_| r, 14), PALE));
            for (y, k, c) in [(low, 1.7, PALE), (low + 0.03, 1.35, GOLD), (low + (foot - low) * 0.5, 1.4, GOLD), (foot - 0.055, 1.3, GOLD), (foot, 1.8, PALE)] {
                add(dye(ball(vec3(x, y, 0.0), vec3(r * k, 0.009, r * k)), c));
            }
            for d in [-0.8f32, 0.0, 0.8] {
                add(leaf(vec2(x + d * r * 0.7, foot - 0.045), vec2(d * 0.5, 0.9).normalize(), 0.030, r * 0.8));
            }
        }
    }
    // the arch over the picture, mouldings one behind the other
    for (k, r, z, c) in [(0.016f32, 0.013f32, 0.010f32, PALE), (0.040, 0.012, 0.0, GOLD), (0.062, 0.015, 0.006, PALE)] {
        add(dye(tube(&lift(&arch(half + k, foot, half * 0.98 + k, 40), z), |_| r, 10), c));
    }
    // cusps hanging from it
    let line = arch(half + 0.004, foot, half * 0.98 + 0.004, 60);
    let n = 5;
    for i in 0..n {
        let (a, b) = (i * 120 / n, (i + 1) * 120 / n);
        let (p, q) = (line[a], line[b]);
        let mid = (p + q) * 0.5;
        let within = (vec2(0.0, foot) - mid).normalize();
        let path: Vec<Vec2> = (0..=14)
            .map(|k| {
                let u = k as f32 / 14.0;
                let on = line[a + ((b - a) as f32 * u) as usize];
                // each foil bulges to the moulding and meets its neighbour in a point
                // the outermost end on the columns
                let end = if i == 0 {
                    u
                } else if i == n - 1 {
                    1.0 - u
                } else {
                    1.0
                };
                on + within * 0.062 * (end * 3.0).min(1.0) * (1.0 - (u * std::f32::consts::PI).sin().powf(0.5))
            })
            .collect();
        add(dye(tube(&lift(&path, 0.004), |_| 0.0105, 8), PALE));
        if i > 0 {
            add(leaf(p + (vec2(0.0, foot) - p).normalize() * 0.062, (vec2(0.0, foot) - p).normalize(), 0.024, 0.008));
        }
    }
    // the gable
    let peak = (o.high - 0.20).max(top + 0.1);
    let (g0, g1) = (vec2(-half - 0.05, foot + half * 0.42), vec2(0.0, peak));
    for s in [-1.0f32, 1.0] {
        let (a, b) = (vec2(g0.x * s, g0.y), g1);
        add(dye(tube(&lift(&[a, b], 0.016), |_| 0.015, 10), PALE));
        let d = (b - a).normalize();
        let out = vec2(d.y * -s, d.x * s) * -1.0;
        let out = if out.y < 0.0 { -out } else { out };
        add(dye(tube(&lift(&[a - out * 0.024, b - out * 0.03], 0.008), |_| 0.006, 8), GOLD));
        for i in 1..9 {
            add(leaf(a.lerp(b, i as f32 / 9.0) + out * 0.014, (out + d * 0.35).normalize(), 0.040, 0.018));
        }
    }
    add(finial(g1 - vec2(0.0, 0.01), 0.055, 0.016));
    // a wheel in the gable
    let hub = vec2(0.0, top + (peak - top) * 0.36);
    let r = ((peak - top) * 0.23).min(0.09);
    let ring = |r: f32| {
        (0..=48)
            .map(|i| {
                let a = i as f32 / 48.0 * std::f32::consts::TAU;
                hub + r * vec2(a.cos(), a.sin())
            })
            .collect::<Vec<_>>()
    };
    add(dye(tube(&lift(&ring(r), 0.008), |_| 0.009, 8), PALE));
    for i in 0..6 {
        let a = i as f32 / 6.0 * std::f32::consts::TAU + 0.52;
        let c = hub + r * 0.56 * vec2(a.cos(), a.sin());
        let foil: Vec<Vec2> = (0..=24)
            .map(|k| {
                let b = k as f32 / 24.0 * std::f32::consts::TAU;
                c + r * 0.34 * vec2(b.cos(), b.sin())
            })
            .collect();
        add(dye(tube(&lift(&foil, 0.004), |_| 0.005, 7), GOLD));
    }
    add(leaf(hub, vec2(0.0, 0.3), r * 0.2, 0.01));
    // roundels beside the gable
    for s in [-1.0f32, 1.0] {
        let p = vec2(s * half * 0.66, foot + half * 1.72);
        let ring = |c: Vec2, r: f32| {
            (0..=40)
                .map(|i| {
                    let a = i as f32 / 40.0 * std::f32::consts::TAU;
                    c + r * vec2(a.cos(), a.sin())
                })
                .collect::<Vec<_>>()
        };
        let r = (o.inside(p) - 0.055).clamp(0.03, 0.085);
        add(dye(tube(&lift(&ring(p, r), 0.004), |_| 0.0085, 8), PALE));
        for i in 0..4 {
            let a = (i as f32 + 0.5) * std::f32::consts::FRAC_PI_2;
            add(dye(tube(&lift(&ring(p + r * 0.44 * vec2(a.cos(), a.sin()), r * 0.42), 0.0), |_| 0.0055, 7), GOLD));
        }
        add(leaf(p, vec2(0.0, 0.3), r * 0.22, 0.006));
    }
    // little towers over the columns, as far as the opening leaves room
    let x = half + 0.032;
    let mut room = 0.0;
    while o.inside(vec2(x + 0.03, foot + 0.02 + room)) > 0.035 {
        room += 0.01;
    }
    for s in [-1.0f32, 1.0] {
        add(tower(x * s, foot + 0.012, 0.052, room.max(0.2), 0.03));
    }
    // the base: a sill, a row of little arches, the writing
    let bottom = 0.045;
    for (y, r, c) in [(low - 0.025, 0.014, PALE), (low - 0.052, 0.007, GOLD), (bottom + 0.012, 0.012, PALE)] {
        add(dye(tube(&[vec3(-half - 0.075, y, 0.0), vec3(half + 0.075, y, 0.0)], |_| r, 10), c));
    }
    let mut out = vec![Thing { piece: rack::FRAME, stuff: stuff::FRAME, ..white }];
    // the scroll with the writing: rolled ends, black letters on white
    let (cy, h) = ((bottom + low - 0.06) * 0.5, 0.082);
    let line = Line::new(text);
    let long = half * 1.68;
    // a capital with two dots stands taller than the rest, so the line sits lower on the scroll
    let (middle, tall) = if text.contains('Ö') { (3.1, 13.0) } else { (2.35, 11.5) };
    let pen = (long * 0.90 / line.long).min(h / tall);
    let scroll = sheet(
        [1100, 90],
        |u, v| {
            let x = (u - 0.5) * long;
            let wave = 0.006 * (u * std::f32::consts::TAU).sin();
            vec3(x, cy + (v - 0.5) * h + wave, 0.045 + 0.010 * (u * 9.0).sin())
        },
        |p| {
            let wave = 0.006 * ((p.x / long + 0.5) * std::f32::consts::TAU).sin();
            let q = vec2(p.x + line.long * pen * 0.5, p.y - cy - wave + middle * pen) / pen;
            Vec3::splat(if line.ink(q.to_array()) { 0.02 } else { 1.0 })
        },
    );
    out.push(Thing { piece: rack::SCROLL, stuff: stuff::FRAME, ..scroll });
    for s in [-1.0f32, 1.0] {
        let roll: Vec<Vec3> = (0..=1).map(|i| vec3(s * long * 0.5, cy + (i as f32 - 0.5) * h * 1.12, 0.05)).collect();
        out.push(Thing { piece: rack::WHITE, stuff: stuff::FRAME, ..dye(tube(&roll, |_| 0.012, 12), vec3(1.0, 0.9, 0.62)) });
    }
    // the number, on a shield in the gable's foot
    let num = Line::new(&roman(number.max(1)));
    let at = vec2(0.0, top + 0.045);
    let r = 0.050;
    let pen = (r * 1.35 / num.long).min(r / 8.0);
    let mut plate = disc(at.extend(0.03), Vec3::Z, r);
    plate = if number == 0 {
        plate
    } else {
        with(
            plate,
            sheet(
                [160, 160],
                |u, v| (at + vec2(u - 0.5, v - 0.5) * r * 1.36).extend(0.034),
                |p| {
                    let q = (vec2(p.x, p.y) - at + vec2(num.long * 0.5, 3.35) * pen) / pen;
                    if num.ink(q.to_array()) { Vec3::splat(0.02) } else { Vec3::ONE }
                },
            ),
        )
    };
    out.push(Thing { piece: rack::HALO, stuff: stuff::FRAME, normals: vec![vec3(-0.45, 0.4, 0.8).normalize(); plate.at.len()], ..plate });
    // coloured ground behind: ruby in the gable, blue beside it, violet in the base
    let over = |p: Vec2| {
        let r = (half * half + (half * 0.98f32).powi(2)) / (2.0 * half);
        p.y > foot && vec2(p.x.abs() + r - half, p.y - foot).length() > r
    };
    let gable = |p: Vec2| p.y < g0.y + (peak - g0.y) * (1.0 - p.x.abs() / g0.x.abs());
    out.push(ground(o, rack::RUBY, -0.05, 0.052, &|p| over(p) && gable(p)));
    out.push(ground(o, rack::BLUE, -0.055, 0.052, &|p| over(p) && !gable(p)));
    out.push(ground(o, rack::VIOLET, -0.05, 0.045, &|p| p.y < low - 0.01 && p.x.abs() < half + 0.08));
    out.extend(border(o));
    out
}

/// Coloured ground with a net of little flowers scraped out of the paint, where `keep` says.
fn ground(o: &Opening, piece: u16, z: f32, unit: f32, keep: &dyn Fn(Vec2) -> bool) -> Thing {
    let mut t = sheet(
        [300, 640],
        |u, v| vec3((u - 0.5) * o.wide, v * o.high, z),
        |p| {
            // a net of little flowers scraped out of the paint
            let q = vec2(p.x + p.y, p.y - p.x) / unit;
            let f = q - q.floor() - 0.5;
            let d = f.length();
            let a = f.y.atan2(f.x);
            let net = f.x.abs().max(f.y.abs()) > 0.455;
            Vec3::splat(if net {
                0.12
            } else if d < 0.10 || (d < 0.30 && (a * 4.0).cos() > 0.1) {
                1.15
            } else {
                0.34
            })
        },
    );
    let at = t.at.clone();
    t.tris.retain(|t| {
        t.iter().all(|i| {
            let p = at[*i as usize];
            let p = vec2(p.x, p.y);
            o.inside(p) > -0.002 && keep(p)
        })
    });
    t.normals = vec![vec3(-0.5, 0.5, 0.7).normalize(); t.at.len()];
    Thing { piece, stuff: stuff::HALO, ..t }
}

/// Beads of white and gold between two lines, right round the opening.
fn border(o: &Opening) -> Vec<Thing> {
    let mut out = Vec::new();
    let edge = 0.034;
    for (n, piece) in [(0, rack::RUBY), (1, rack::FRAME)] {
        let mut t = sheet(
            [420, 900],
            |u, v| vec3((u - 0.5) * o.wide, v * o.high, 0.07),
            |p| {
                let d = o.inside(vec2(p.x, p.y));
                let s = (p.y + if p.y < 0.05 { p.x } else { 0.0 }) / 0.030;
                let bead = vec2((s - s.floor() - 0.5) * 0.030, d - 0.023).length();
                if n == 0 {
                    Vec3::ONE
                } else if bead < 0.0085 {
                    GOLD
                } else {
                    Vec3::splat(0.55)
                }
            },
        );
        let at = t.at.clone();
        t.tris.retain(|t| {
            t.iter().all(|i| {
                let p = at[*i as usize];
                let d = o.inside(vec2(p.x, p.y));
                if n == 0 { (0.0..0.013).contains(&d) } else { (0.010..edge).contains(&d) }
            })
        });
        t.normals = vec![vec3(-0.5, 0.5, 0.7).normalize(); t.at.len()];
        out.push(Thing { piece, stuff: stuff::FRAME, ..t });
    }
    out
}

/// A panel without a picture, for the places over and under the others: blue ground, a column of
/// gold foils, the same border.
#[must_use]
pub fn field(o: &Opening) -> Vec<Thing> {
    let mut lines = Thing { both: true, ..Thing::default() };
    let r = o.wide * 0.27;
    let n = (o.high / (o.wide * 0.725)).round().max(1.0);
    let ring = |c: Vec2, r: f32| {
        (0..=56)
            .map(|i| {
                let a = i as f32 / 56.0 * std::f32::consts::TAU;
                c + r * vec2(a.cos(), a.sin())
            })
            .collect::<Vec<_>>()
    };
    for i in 0..n as usize {
        let p = vec2(0.0, (i as f32 + 0.5) * o.high / n);
        lines = with(lines, dye(tube(&lift(&ring(p, r), 0.0), |_| 0.013, 10), PALE));
        for k in 0..6 {
            let a = (k as f32 + 0.5) * std::f32::consts::FRAC_PI_3;
            let d = vec2(a.cos(), a.sin());
            lines = with(lines, dye(tube(&lift(&ring(p + r * 0.60 * d, r * 0.34), -0.006), |_| 0.008, 8), GOLD));
            lines = with(lines, leaf(p + r * 1.04 * d, d, r * 0.20, 0.01));
        }
        lines = with(lines, leaf(p, vec2(0.0, 0.3), r * 0.24, 0.0));
    }
    let foils = |p: Vec2| {
        let y = p.y / (o.high / n);
        vec2(p.x, (y - y.floor() - 0.5) * o.high / n).length() < r
    };
    let mut out = vec![Thing { piece: rack::FRAME, stuff: stuff::FRAME, ..lines }];
    out.push(ground(o, rack::RUBY, -0.05, 0.052, &|p| foils(p)));
    out.push(ground(o, rack::BLUE, -0.055, 0.052, &|p| !foils(p)));
    out.extend(border(o));
    out
}
