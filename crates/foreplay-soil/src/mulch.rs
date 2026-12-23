// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Leaf mulch that comes apart: a pack of single leaves, crisp on top, pressed, felted and
//! rotten below, down to scraps that are nearly humus.
//!
//! Unlike soil it is made of sheets. Every leaf knows which leaves it lies on ([`Bond`]), and
//! wet, rotting leaves stick to each other (water films and fungal threads). [`Mulch::pull`]
//! takes hold of the top somewhere and lifts: a leaf that is held more firmly from above than
//! from below comes along, so dry litter comes off leaf by leaf and wet litter in mats; a leaf
//! too rotten to carry the pull tears and leaves a part of itself behind. Mass is booked leaf
//! by leaf: what was laid is what lies there, plus what is in hands, plus the crumbs.
//!
//! The stickiness and strength numbers are plausible settings, not measurements.
use crate::scatter::Piece;
use crate::shapes::Shapes;
use foreplay_lattice::util::{Rng, V3, clamp, fbm2, lerp, smooth, v3};
use std::f32::consts::{PI, TAU};

/// One leaf, or what is left of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sheet {
    pub piece: Piece,
    /// Half sizes along and across (m), for overlap and support.
    pub ax: f32,
    pub az: f32,
    pub yaw: f32,
    /// 0 fallen this autumn .. 1 nearly humus.
    pub decay: f32,
    /// Dry mass (kg).
    pub kg: f32,
    pub gone: bool,
}

/// Two leaves touching: `low` lies under `high` over `area` (m^2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bond {
    pub low: u32,
    pub high: u32,
    pub area: f32,
    pub broken: bool,
}

/// What a hand came away with.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Handful {
    pub sheets: Vec<Sheet>,
    /// Leaves that tore on the way out.
    pub torn: usize,
    /// Rot that crumbled off, dry kg.
    pub crumbs_kg: f32,
    /// Force it took (N): weight and the bonds that let go.
    pub force: f32,
}
impl Handful {
    pub fn kg(&self) -> f32 {
        self.sheets.iter().map(|s| s.kg).sum::<f32>() + self.crumbs_kg
    }
}

/// A bed of leaf mulch.
#[derive(Clone, Debug)]
pub struct Mulch {
    pub sheets: Vec<Sheet>,
    pub bonds: Vec<Bond>,
    /// Water in the pack, 0 dry .. 1 soaked.
    pub wet: f32,
    of: Vec<Vec<u32>>,
}

const CELL: f32 = 0.004;
/// Dry mass of a fresh fallen leaf per area (kg/m^2).
const LEAF_KG: f32 = 0.075;

struct Bed {
    n: usize,
    x: f32,
    z: f32,
    half: f32,
    top: Vec<f32>,
    /// Which leaf is uppermost here.
    who: Vec<u32>,
}
impl Bed {
    fn cell(&self, x: f32, z: f32) -> usize {
        let q = |v: f32| ((v / CELL).max(0.0) as usize).min(self.n - 1);
        q(z - self.z + self.half) * self.n + q(x - self.x + self.half)
    }
}

impl Mulch {
    /// A bed of radius `r` and about `depth` deep at its middle, on `ground`.
    pub fn lay(
        shapes: &Shapes,
        at: (f32, f32),
        r: f32,
        depth: f32,
        wet: f32,
        seed: u32,
        ground: impl Fn(f32, f32) -> f32,
    ) -> Mulch {
        let mut rng = Rng(seed.wrapping_mul(2654435761) | 1);
        let half = r + 0.08;
        let n = (2.0 * half / CELL) as usize;
        let mut b = Bed {
            n,
            x: at.0,
            z: at.1,
            half,
            top: Vec::with_capacity(n * n),
            who: vec![u32::MAX; n * n],
        };
        for k in 0..n * n {
            b.top.push(ground(
                at.0 - half + ((k % n) as f32 + 0.5) * CELL,
                at.1 - half + ((k / n) as f32 + 0.5) * CELL,
            ));
        }
        let floor = b.top.clone();
        let mut m = Mulch {
            sheets: Vec::new(),
            bonds: Vec::new(),
            wet,
            of: Vec::new(),
        };
        // old leaves lie thin and close, young ones loose; count what fills the depth
        let ages = 9usize;
        for age in 0..ages {
            let f = age as f32 / (ages - 1) as f32; // 0 oldest
            let part = depth / ages as f32;
            let gap = lerp(0.0007, 0.0052, f * f);
            let l0 = lerp(0.030, 0.060, f.sqrt());
            let count = (part / gap * (r * r * PI) / (l0 * l0 * 0.32)) as usize;
            for _ in 0..count {
                let d = r * rng.f().sqrt();
                let an = rng.f() * TAU;
                let (x, z) = (at.0 + d * an.cos(), at.1 + d * an.sin());
                // the bed thins out raggedly at its edge
                let edge = d / r + 0.35 * fbm2(x * 9.0, z * 9.0, 2);
                if rng.f() > smooth(1.05, 0.55 + 0.25 * (1.0 - f), edge) {
                    continue;
                }
                let decay = clamp(1.0 - 0.80 * f + 0.13 * rng.s(), 0.0, 1.0);
                let l = l0 * (0.75 + 0.6 * rng.f());
                let set = if decay > 0.82 {
                    &shapes.scraps
                } else if decay > 0.36 {
                    &shapes.pressed
                } else {
                    &shapes.crisp
                };
                let proto = set.start + rng.u() % (set.end - set.start);
                m.put(&mut b, &floor, &mut rng, proto, (x, z), l, decay, gap);
            }
        }
        m.of = vec![Vec::new(); m.sheets.len()];
        for (k, q) in m.bonds.iter().enumerate() {
            m.of[q.low as usize].push(k as u32);
            m.of[q.high as usize].push(k as u32);
        }
        m
    }

    #[allow(clippy::too_many_arguments)]
    fn put(
        &mut self,
        b: &mut Bed,
        floor: &[f32],
        rng: &mut Rng,
        proto: u32,
        (x, z): (f32, f32),
        l: f32,
        decay: f32,
        gap: f32,
    ) {
        let yaw = rng.f() * TAU;
        let (s, c) = yaw.sin_cos();
        let (ax, az) = (l * 0.44, l * 0.24);
        // rest on what is there: a plane through the support
        let (mut sm, mut su, mut sv) = (0.0, 0.0, 0.0);
        for q in 0..9 {
            let (u, v) = ((q % 3) as f32 - 1.0, (q / 3) as f32 - 1.0);
            let h = b.top[b.cell(
                x + u * ax * 0.8 * c - v * az * 0.8 * s,
                z + u * ax * 0.8 * s + v * az * 0.8 * c,
            )];
            sm += h / 9.0;
            su += u * h;
            sv += v * h;
        }
        let gu = clamp(su / (4.8 * ax), -0.9, 0.9);
        let gv = clamp(sv / (4.8 * az), -0.9, 0.9);
        let loose = (1.0 - decay) * 0.30;
        let up = (v3(-(gu * c - gv * s), 1.0, -(gu * s + gv * c)).norm()
            + v3(rng.s(), 0.0, rng.s()) * loose)
            .norm();
        let f = v3(c, 0.0, s);
        let fz = f.cross(up).norm();
        let fx = up.cross(fz).norm();
        let sgn = if rng.f() < 0.4 { -1.0 } else { 1.0 };
        let flat = lerp(1.0, 0.45, decay); // pressed by what lies on top
        let y = sm + gap;
        let id = self.sheets.len() as u32;
        let (cy, cz) = (up * (l * sgn * flat), fz * (l * sgn));
        self.sheets.push(Sheet {
            piece: Piece {
                m: [
                    [fx.x * l, cy.x, cz.x, x],
                    [fx.y * l, cy.y, cz.y, y],
                    [fx.z * l, cy.z, cz.z, z],
                ],
                proto,
                seed: rng.u(),
                a: decay,
                sat: clamp(self.wet * lerp(0.85, 1.3, decay), 0.0, 1.0),
            },
            ax,
            az,
            yaw,
            decay,
            kg: PI * ax * az * LEAF_KG * (1.0 - 0.6 * decay),
            gone: false,
        });
        // press into the pack, and note whom it lies on
        let mut under: Vec<(u32, u32)> = Vec::new();
        let e = ax.max(az);
        let k = (e / CELL).ceil() as i32;
        for j in -k..=k {
            for i in -k..=k {
                let (dx, dz) = (i as f32 * CELL, j as f32 * CELL);
                let (u, v) = (dx * c + dz * s, dz * c - dx * s);
                if (u / ax).powi(2) + (v / az).powi(2) > 1.0 {
                    continue;
                }
                let t = b.cell(x + dx, z + dz);
                if b.who[t] != u32::MAX && b.who[t] != id {
                    match under.iter_mut().find(|q| q.0 == b.who[t]) {
                        Some(q) => q.1 += 1,
                        None => under.push((b.who[t], 1)),
                    }
                }
                b.who[t] = id;
                b.top[t] = b.top[t].max((y + (u * gu + v * gv) * 0.6).max(floor[t]) + gap * 0.2);
            }
        }
        for (low, cells) in under {
            self.bonds.push(Bond {
                low,
                high: id,
                area: cells as f32 * CELL * CELL,
                broken: false,
            });
        }
    }

    /// How hard two leaves stick (Pa): barely when dry, more with water between them and more
    /// again where rot and fungus have felted them together.
    pub fn stick(&self, a: &Sheet, b: &Sheet) -> f32 {
        let rot = 0.5 * (a.decay + b.decay);
        0.6 + 95.0 * self.wet * (0.15 + 1.4 * rot * rot)
    }
    /// What a leaf can carry before it tears (N): fresh leaves are tough, rotten ones are not.
    pub fn strength(s: &Sheet, wet: f32) -> f32 {
        let q = 1.0 - s.decay;
        2.0 * s.az * (1.0 + 55.0 * q * q) * (1.0 - 0.45 * wet)
    }

    /// Dry mass still in the bed (kg).
    pub fn kg(&self) -> f32 {
        self.sheets.iter().filter(|s| !s.gone).map(|s| s.kg).sum()
    }

    /// Height of the uppermost leaf lying about (x, z), if any is left there.
    pub fn top(&self, x: f32, z: f32) -> Option<f32> {
        self.sheets
            .iter()
            .filter(|s| !s.gone)
            .map(|s| (s.piece.at(), s.ax))
            .filter(|(at, r)| (at[0] - x).powi(2) + (at[2] - z).powi(2) < r * r)
            .map(|(at, _)| at[1])
            .reduce(f32::max)
    }

    /// Take hold of the topmost leaves within `r` of (x, z), about `grip` leaves deep, and lift.
    pub fn pull(&mut self, x: f32, z: f32, r: f32, grip: usize) -> Handful {
        let mut hand = Handful::default();
        let mut held = vec![false; self.sheets.len()];
        let mut near: Vec<usize> = (0..self.sheets.len())
            .filter(|&k| {
                let s = &self.sheets[k];
                let p = s.piece.at();
                !s.gone && (p[0] - x).hypot(p[2] - z) < r
            })
            .collect();
        near.sort_by(|a, b| b.cmp(a)); // laid last lies on top
        near.truncate(grip);
        let mut work = near;
        for &k in &work {
            held[k] = true;
        }
        let g = 9.81 * (1.0 + 2.2 * self.wet);
        while let Some(k) = work.pop() {
            for &e in &self.of[k] {
                let e = e as usize;
                let q = self.bonds[e];
                let o = if q.low as usize == k { q.high } else { q.low } as usize;
                if q.broken || held[o] || self.sheets[o].gone {
                    continue;
                }
                // a leaf lying on a held one simply rides up with it
                let rides = q.high as usize == o;
                let (mut from_hand, mut from_bed) = (0.0f32, 0.0f32);
                for &e2 in &self.of[o] {
                    let q2 = self.bonds[e2 as usize];
                    let p = if q2.low as usize == o {
                        q2.high
                    } else {
                        q2.low
                    } as usize;
                    if q2.broken || self.sheets[p].gone {
                        continue;
                    }
                    let f = self.stick(&self.sheets[o], &self.sheets[p]) * q2.area;
                    if held[p] {
                        from_hand += f;
                    } else {
                        from_bed += f;
                    }
                }
                let weight = self.sheets[o].kg * g;
                let whole = PI * self.sheets[o].ax * self.sheets[o].az;
                let mostly_on = rides && q.area > 0.35 * whole;
                // held flat against the hand but peeled off the bed from one edge, which takes far
                // less; the mat gives out with distance as the pull spreads over more leaves
                let p = self.sheets[o].piece.at();
                let far = (p[0] - x).hypot(p[2] - z) / r.max(0.01);
                let peel = 0.22 + 0.22 * far * far;
                // and a rotten leaf cannot carry the pull on to what sticks to it
                let carries = Self::strength(&self.sheets[k], self.wet) > from_bed * 1.6;
                if mostly_on || (carries && from_hand > from_bed * peel + weight) {
                    held[o] = true;
                    work.push(o);
                }
            }
        }
        // what lets go where the hand's leaves leave the bed's
        let mut load = vec![0.0f32; self.sheets.len()];
        for q in self.bonds.iter_mut() {
            let (l, h) = (q.low as usize, q.high as usize);
            if q.broken || held[l] == held[h] || self.sheets[l].gone || self.sheets[h].gone {
                continue;
            }
            let rot = 0.5 * (self.sheets[l].decay + self.sheets[h].decay);
            let f = (0.6 + 95.0 * self.wet * (0.15 + 1.4 * rot * rot)) * q.area;
            load[if held[l] { l } else { h }] += f;
            hand.force += f;
            q.broken = true;
        }
        for k in 0..self.sheets.len() {
            if !held[k] {
                continue;
            }
            let mut s = self.sheets[k];
            hand.force += s.kg * g;
            if load[k] > Self::strength(&s, self.wet) {
                // tears: the stuck part stays where it lies, the rest comes along smaller
                let stay = 0.35 + 0.3 * (1.0 - s.decay);
                hand.torn += 1;
                let scale = |s: &mut Sheet, f: f32| {
                    let l = f.sqrt();
                    for row in s.piece.m.iter_mut() {
                        for v in row.iter_mut().take(3) {
                            *v *= l;
                        }
                    }
                    s.ax *= l;
                    s.az *= l;
                    s.kg *= f;
                };
                scale(&mut self.sheets[k], stay);
                scale(&mut s, 1.0 - stay);
                // the frayed end crumbles
                let lost = 0.25 * s.decay * s.kg;
                s.kg -= lost;
                hand.crumbs_kg += lost;
            } else {
                self.sheets[k].gone = true;
            }
            hand.sheets.push(s);
        }
        hand
    }

    /// Slice down along the line through (x, z) facing `out` (level, unit) and take everything
    /// in front of it away, as with a spade: the bed shows its layers.
    pub fn cut(&mut self, x: f32, z: f32, out: (f32, f32)) -> Handful {
        let mut hand = Handful::default();
        for s in self.sheets.iter_mut().filter(|s| !s.gone) {
            let p = s.piece.at();
            if (p[0] - x) * out.0 + (p[2] - z) * out.1 > 0.0 {
                s.gone = true;
                hand.sheets.push(*s);
            }
        }
        hand
    }

    /// The bed as pieces to draw. The most rotten leaves are half crumb already, so some of
    /// their place is taken by dark crumbs from `shapes`.
    pub fn pieces(&self, shapes: &Shapes) -> Vec<Piece> {
        let mut out = Vec::with_capacity(self.sheets.len() * 3 / 2);
        for s in self.sheets.iter().filter(|s| !s.gone) {
            out.push(s.piece);
            let mut r = Rng(s.piece.seed | 1);
            if r.f() > (s.decay - 0.55) * 1.6 {
                continue;
            }
            let k = 0.0010 + 0.0026 * r.f().powi(2);
            let mut p = s.piece;
            let at = p.at();
            let (sn, cs) = (r.f() * TAU).sin_cos();
            p.m = [
                [cs * k, 0.0, sn * k, at[0] + r.s() * s.ax],
                [0.0, k, 0.0, at[1] + 0.0008],
                [-sn * k, 0.0, cs * k, at[2] + r.s() * s.ax],
            ];
            p.proto = shapes.clods.start + r.u() % (shapes.clods.end - shapes.clods.start);
            p.a = 2.0;
            out.push(p);
        }
        out
    }
}

impl Handful {
    /// The handful held `lift` above where it lay, gripped at (x, z): the middle is pinched
    /// together and up, the rim of the mat hangs down.
    pub fn raised(&self, x: f32, z: f32, lift: f32) -> Vec<Piece> {
        self.draped(x, z, lift, 1.0)
    }

    /// The same with how far the mat has sagged about the grip: 0 lies as it lay, 1 hangs.
    pub fn draped(&self, x: f32, z: f32, lift: f32, sag: f32) -> Vec<Piece> {
        let curve = 9.0 * sag.max(1e-3);
        self.sheets
            .iter()
            .map(|s| {
                let mut p = s.piece;
                let at = p.at();
                let d = v3(at[0] - x, 0.0, at[2] - z);
                let r = d.len();
                let out = if r > 1e-4 {
                    d * (1.0 / r)
                } else {
                    V3::default()
                };
                // a mat drapes: its slope grows with distance from the grip
                let a = clamp(r * curve, 0.0, 1.25);
                let (sn, cs) = a.sin_cos();
                let bend = 1.0 / curve;
                let (fall, run) = if r * curve < 1.25 {
                    (bend * (1.0 - cs), bend * sn)
                } else {
                    let e = r - 1.25 * bend;
                    (bend * (1.0 - cs) + e * sn, bend * sn + e * cs)
                };
                // turn about the level axis across the way out
                let axis = v3(0.0, 1.0, 0.0).cross(out);
                for c in 0..3 {
                    let v = v3(p.m[0][c], p.m[1][c], p.m[2][c]);
                    let w = v * cs + axis.cross(v) * sn + axis * (axis.dot(v) * (1.0 - cs));
                    (p.m[0][c], p.m[1][c], p.m[2][c]) = (w.x, w.y, w.z);
                }
                p.m[0][3] = x + out.x * run;
                p.m[2][3] = z + out.z * run;
                p.m[1][3] = at[1] + lift - fall;
                p
            })
            .collect()
    }
}
