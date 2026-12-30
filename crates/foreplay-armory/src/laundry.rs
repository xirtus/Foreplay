// SPDX-License-Identifier: MPL-2.0
//! A washing line: the cord, its hooks, the pegs, and what hangs from it. Metres. Washing hangs from
//! height 0 between x = 0 and its width, its front to +Z.

use crate::drone::{set, tube};
use crate::guns::{BRIGHT, Bench, Look, STEEL};
use crate::solid::{Way, block, milled, sleeve, soft, turned, v2, v3};
use bevy_math::{DMat3, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::handmade_kit::Rng;
use std::f64::consts::{PI, TAU};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Wash {
    Towel,
    Shirt,
    Trousers,
    Socks,
}

impl Wash {
    pub const ALL: [Wash; 4] = [Wash::Towel, Wash::Shirt, Wash::Trousers, Wash::Socks];
}

/// Undyed; whoever hangs it out picks the colour.
const LINEN: Look = (Stuff::Cloth, 1.0);
const BEECH: Look = (Stuff::Timber, 1.0);
/// How far from its ends a thing is pegged.
pub const PEGGED: f64 = 0.045;

/// Folds that fall from the pegs: how far the cloth at `u`, `v` (0 to 1) stands out of its plane.
struct Folds {
    wide: f64,
    long: f64,
    p: [f64; 4],
}

impl Folds {
    fn new(r: &mut Rng, wide: f64, long: f64) -> Self {
        Self { wide, long, p: std::array::from_fn(|_| r.span(0.0, TAU)) }
    }
    fn out(&self, u: f64, v: f64) -> f64 {
        let [a, b, c, d] = self.p;
        let x = u * self.wide;
        let v = v.max(0.0);
        let free = v.powf(0.6) * (0.4 + 0.6 * self.long.min(1.0));
        // folds that stand like organ pipes, their backs rounder than the valleys between them
        let pipe = |q: f64| q.sin() - 0.28 * (2.0 * q).cos();
        let fall = free * (0.021 * pipe(x * 27.0 + 1.6 * v + a) + 0.007 * (x * 61.0 - 3.1 * v + b).sin());
        // short ones that hang in bows from peg to peg
        let bow = 0.0050 * (4.0 * u * (1.0 - u)) * (-v * self.long * 6.0).exp() * ((v * self.long - 1.6 * self.sag(u, 0.0)) * 75.0 + c).sin() * (v * 12.0).min(1.0);
        fall + bow + 0.030 * v * v * (x * 5.0 + c).sin() + 0.004 * v * (v * 23.0 + d).sin()
    }
    /// The edge between the pegs hangs in a shallow bow, and the rest goes with it.
    fn sag(&self, u: f64, v: f64) -> f64 {
        0.055 * self.wide * (PI * u).sin().max(0.0).powf(1.3) * (1.0 - 0.45 * v.max(0.0))
    }
}

/// `n` pieces of something, fewer from further away.
fn few(n: i32, step: usize) -> i32 {
    match step {
        0 => n,
        1 => (n * 2 / 5).max(6),
        _ => (n / 6).max(3),
    }
}

/// How thick cloth is, twice over.
const THICK: f64 = 0.0022;

/// Cloth of two sides from `rows` of (left, right, height, how far the sides stand apart at the
/// middle, and at the edges).
fn sheet(rows: &[[f64; 5]], f: &Folds, neck: f64, step: usize) -> PieceMesh {
    let nu = few(30, step);
    // shoulders fall away outside the pegs
    let lean = |u: f64| if neck > 0.0 { 0.45 * ((0.10 - u.min(1.0 - u)).max(0.0) * f.wide) } else { 0.0 };
    let rings: Vec<Vec<DVec3>> = rows
        .iter()
        .map(|&[l, r, down, apart, edge]| {
            let v = down / f.long;
            let at = |j: i32, side: f64| {
                let t = f64::from(j) / f64::from(nu);
                let x = l + (r - l) * t;
                let u = (x / f.wide).clamp(0.0, 1.0);
                let dip = neck * (-((t - 0.5) / 0.13).powi(4)).exp() * (1.0 - v * 6.0).max(0.0) * if side > 0.0 { 1.0 } else { 0.35 };
                v3(x, -down - f.sag(u, v) - dip - lean(u), f.out(u, v) + side * (edge + apart * (PI * t).sin()))
            };
            (0..=nu).map(|j| at(j, 1.0)).chain((0..=nu).rev().map(|j| at(j, -1.0))).collect()
        })
        .collect();
    hem(rings, if rows[rows.len() - 1][3] > 0.0 { step } else { 1 })
}

/// A tube of cloth that turns in at its end and shows its inside: its last rings, drawn in, run back
/// a way. From further than step 0 it just ends.
fn hem(mut rings: Vec<Vec<DVec3>>, step: usize) -> PieceMesh {
    let back: Vec<Vec<DVec3>> = rings
        .iter()
        .rev()
        .take(if step == 0 { 5 } else { 0 })
        .map(|q| {
            let n = q.len();
            let c = q.iter().sum::<DVec3>() / n as f64;
            let round: DVec3 = (0..n).map(|j| (q[j] - c).cross(q[(j + 1) % n] - c)).sum();
            (0..n).map(|j| q[j] + round.cross(q[(j + 1) % n] - q[(j + n - 1) % n]).normalize_or_zero() * 0.0016).collect()
        })
        .collect();
    rings.extend(back);
    sleeve(&rings)
}

/// What hangs there and how wide it is. `step` 0 is for close by, 1 for across a lane, 2 for its end.
#[must_use]
pub fn wash(what: Wash, seed: u64, step: usize) -> (BuildingModel, f64) {
    let mut b = Bench::default();
    let mut r = Rng::new(seed ^ 0x1A0_4D12);
    let rows = |n: i32, f: &dyn Fn(f64) -> [f64; 5]| {
        let n = few(n, step);
        let mut all: Vec<_> = (0..=n).map(|i| f(f64::from(i) / f64::from(n))).collect();
        if all[all.len() - 1][3] <= 0.0 {
            let last = all[all.len() - 1];
            all.push([last[0], last[1], last[2] + 0.0008, 0.0, 0.0002]);
        }
        let first = all[0];
        all.insert(0, [first[0], first[1], first[2] - 0.0008, 0.0, 0.0002]);
        all
    };
    let wide = match what {
        Wash::Towel => {
            let (w, h) = (r.span(0.46, 0.86), r.span(0.55, 1.0));
            let f = Folds::new(&mut r, w, h);
            // the wider the cells, the further its sides stand apart, or they cross in the folds
            let thick = THICK * [1.0, 2.0, 5.0][step.min(2)];
            let slip = r.span(-0.02, 0.02);
            b.put(sheet(&rows(36, &|t| [slip * t, w - slip * t, h * t, 0.0, thick]), &f, 0.0, step), LINEN);
            // the back half, shorter
            b.put(set(sheet(&rows(30, &|t| [slip * t * 15.0 / 18.0 + 0.004, w - slip * t * 15.0 / 18.0 - 0.004, h * t * 15.0 / 18.0, 0.0, thick]), &f, 0.0, step), v3(0.0, 0.0, -[0.0120, 0.0160, 0.0360][step.min(2)]), DMat3::IDENTITY), LINEN);
            w
        }
        Wash::Shirt => {
            let (w, h) = (r.span(0.44, 0.54), r.span(0.60, 0.72));
            let f = Folds::new(&mut r, w, h);
            let belly = r.span(0.020, 0.045);
            // wider at the shoulders, in at the arms, straight to the hem
            let side = |t: f64| 0.030 * (-((t - 0.24) / 0.10).powi(2)).exp() - 0.012 * t;
            b.put(sheet(&rows(20, &|t| [side(t), w - side(t), h * t, belly * (PI * (0.08 + 0.80 * t)).sin(), THICK]), &f, 0.085, step), LINEN);
            for s in [0.0, 1.0] {
                let (long, lean) = (r.span(0.17, 0.23), r.span(0.45, 0.80));
                let rings: Vec<Vec<DVec3>> = (0..=few(9, step))
                    .map(|i| {
                        let t = f64::from(i) / f64::from(few(9, step));
                        let d = v3(if s > 0.5 { lean } else { -lean }, -1.0, 0.0).normalize();
                        let across = v3(-d.y, d.x, 0.0);
                        let x = if s > 0.5 { w - 0.045 } else { 0.045 };
                        let from = v3(x, -0.082 - f.sag(x / w, 0.1), f.out(x / w, 0.12));
                        (0..few(20, step).max(5))
                            .map(|j| {
                                let a = TAU * f64::from(j) / f64::from(few(20, step).max(5));
                                let half = 0.078 - 0.006 * t + 0.004 * (a * 3.0 + t * 4.0).sin();
                                let deep = 0.014 + 0.012 * t + 0.004 * (a * 2.0 + t * 7.0 + s).sin();
                                from + d * (long * t) + across * (a.cos() * half) + DVec3::Z * (a.sin() * deep + 0.012 * t * (t * 5.0 + s * 2.0).sin())
                            })
                            .collect()
                    })
                    .collect();
                b.put(hem(rings, step), LINEN);
            }
            if step < 2 {
                // the collar's rib
                let rib: Vec<DVec3> = (0..=12)
                    .map(|i| {
                        let t = 0.5 + 0.32 * (f64::from(i) / 12.0 - 0.5);
                        let dip = 0.085 * (-((t - 0.5) / 0.13_f64).powi(4)).exp();
                        v3(w * t, -f.sag(t, 0.0) - dip, 0.0035 + 0.008)
                    })
                    .collect();
                b.put(tube(&rib, 1, 0.0055, if step == 0 { 7 } else { 3 }), LINEN);
            }
            w
        }
        Wash::Trousers => {
            let (w, h) = (r.span(0.40, 0.47), r.span(0.88, 1.02));
            let f = Folds::new(&mut r, w, h);
            let crotch = r.span(0.25, 0.29);
            // the waistband
let band = [[-0.0010, 0.0105, 0.001], [-0.0025, 0.0125, 0.003], [0.004, 0.0150, 0.0055], [0.033, 0.0185, 0.0065], [0.038, 0.0170, 0.005], [0.0385, 0.0125, 0.0]];
            let rings: Vec<Vec<DVec3>> = band
                .iter()
                .map(|&[down, deep, wider]| {
                    (0..few(60, step))
                        .map(|j| {
                            let a = TAU * f64::from(j) / f64::from(few(60, step));
                            let x = w * 0.5 + a.cos().signum() * a.cos().abs().powf(0.7) * (w * 0.5 + wider);
                            let u = (x / w).clamp(0.0, 1.0);
                            v3(x, -down - f.sag(u, down / h), f.out(u, down / h) * 0.8 + a.sin().signum() * a.sin().abs().powf(0.7) * deep)
                        })
                        .collect()
                })
                .collect();
            b.put(sleeve(&rings), LINEN);
            for s in [0.0, 1.0] {
                let (turn, open) = (r.span(-0.05, 0.05), r.span(0.004, 0.022));
                let n = few(28, step);
                // each half from the waist to the foot; they meet in the middle seam
                let rings: Vec<Vec<DVec3>> = (0..=n)
                    .map(|i| {
                        let down = 0.002 + (h - 0.002) * f64::from(i) / f64::from(n);
                        let v = down / h;
                        let leg = ((down - crotch) / (h - crotch)).max(0.0);
                        let inner = w * 0.5 + 0.002 - (open + 0.018) * leg.powf(0.45);
                        let outer = -0.010 * (down / crotch).min(1.0) + 0.045 * leg;
                        let half = (inner - outer) * 0.5;
                        let x = (inner + outer) * 0.5 + turn * leg * leg * 0.6;
                        let deep = 0.010 + 0.020 * (down / crotch).min(1.0) - 0.004 * leg;
                        (0..few(30, step))
                            .map(|j| {
                                let a = TAU * f64::from(j) / f64::from(few(30, step));
                                let (cos, sin) = (a.cos().signum() * a.cos().abs().powf(0.7), a.sin().signum() * a.sin().abs().powf(0.7));
                                let q = x + cos * half;
                                let q = if s > 0.5 { w - q } else { q };
                                let u = (q / w).clamp(0.0, 1.0);
                                v3(q, -down - f.sag(u, v), f.out(u, v) * 0.8 + sin * (deep + 0.004 * leg.sqrt() * (leg * 14.0 + a * 2.0 + s).sin()) + turn * leg * leg)
                            })
                            .collect()
                    })
                    .collect();
                b.put(hem(rings, step), LINEN);
            }
            w
        }
        Wash::Socks => {
            // two, each by its cuff
            for k in 0..2 {
                let x = 0.045 + 0.110 * f64::from(k);
                let lean = r.span(-0.10, 0.10);
                let line: [[f64; 3]; 7] = [[0.0, 0.0, 0.036], [0.0, 0.055, 0.038], [0.002, 0.125, 0.036], [0.014, 0.180, 0.043], [0.052, 0.212, 0.040], [0.105, 0.228, 0.036], [0.140, 0.234, 0.018]];
                let n = line.len();
                let rings: Vec<Vec<DVec3>> = (0..n)
                    .map(|i| {
                        let p = |i: usize| v3(line[i][0], -line[i][1], 0.0);
                        let d = (p((i + 1).min(n - 1)) - p(i.saturating_sub(1))).normalize();
                        let across = v3(-d.y, d.x, 0.0);
                        (0..few(14, step).max(4)).map(|j| { let a = TAU * f64::from(j) / f64::from(few(14, step).max(4)); v3(x, 0.0, 0.0) + p(i) + across * (a.cos() * line[i][2]) + DVec3::Z * (a.sin() * 0.007 + lean * line[i][1]) }).collect()
                    })
                    .collect();
                b.put(hem(rings, step), LINEN);
            }
            0.200
        }
    };
    (b.finish(), wide)
}

/// Two beech legs astride the line, a spring round them.
#[must_use]
pub fn peg(step: usize) -> BuildingModel {
    let mut b = Bench::default();
    if step > 0 {
        b.put(block(v3(-0.0050, -0.030, -0.0095), v3(0.0050, 0.046, 0.0095), 0.0), BEECH);
        return b.finish();
    }
    // (z, y): jaws under the line, ends that open out above it
    let leg = [[0.0035, -0.030], [0.0095, -0.030], [0.0105, 0.008], [0.0150, 0.046], [0.0095, 0.047], [0.0040, 0.012], [0.0058, 0.004], [0.0058, -0.004], [0.0040, -0.010]];
    let front = milled(&soft(&leg, 0.0008), Way::Across, -0.0050, 0.0050, 0.0007);
    b.put(set(front.clone(), DVec3::ZERO, DMat3::from_rotation_y(PI)), BEECH);
    b.put(front, BEECH);
    for x in [-0.0056, 0.0056] {
        b.put(tube(&[v3(x, 0.024, -0.0135), v3(x, 0.013, -0.0060), v3(x, 0.012, 0.0060), v3(x, 0.024, 0.0135)], 2, 0.0008, 5), BRIGHT);
    }
    b.put(tube(&[v3(-0.0054, 0.0125, 0.0), v3(0.0054, 0.0125, 0.0)], 1, 0.0028, 9), BRIGHT);
    b.finish()
}

/// An eye on a plate; the wall is at z = 0 and the cord's end at the origin of +Z 0.05.
#[must_use]
pub fn hook() -> BuildingModel {
    let mut b = Bench::default();
    let plate: Vec<_> = (0..20).map(|k| { let a = TAU * f64::from(k) / 20.0; v2(0.021 * a.cos(), 0.030 * a.sin()) }).collect();
    b.put(milled(&plate, Way::Along, 0.0, 0.0040, 0.0012), STEEL);
    b.put(turned(&[[0.0035, 0.0075], [0.0080, 0.0052], [0.0290, 0.0048]], DVec3::ZERO, DVec3::Z, 10), STEEL);
    let eye: Vec<DVec3> = (0..=14).map(|k| { let a = TAU * (0.5 + 0.94 * f64::from(k) / 14.0); v3(0.0, 0.0150 * a.sin(), 0.0430 + 0.0150 * a.cos()) }).collect();
    b.put(tube(&eye, 1, 0.0042, 8), STEEL);
    for y in [-0.020, 0.020] {
        b.screw(v3(0.0, y, 0.0040), DVec3::Z, 0.0040);
    }
    b.finish()
}

/// Cord along `points`, eased.
#[must_use]
pub fn cord(points: &[DVec3]) -> PieceMesh {
    tube(points, 2, 0.0045, 6)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn washing_hangs_from_the_line() {
        for what in Wash::ALL {
            for (seed, step) in (0..6).flat_map(|s| (0..3).map(move |k| (s, k))) {
                let (m, wide) = wash(what, seed, step);
                let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
                for q in &m.pieces {
                    for v in &m.shapes[q.shape as usize].lods[0].mesh.vertices {
                        let p = DVec3::from(q.m.map(|r| f64::from(r[0] * v.pos[0] + r[1] * v.pos[1] + r[2] * v.pos[2] + r[3])));
                        assert!(p.is_finite());
                        lo = lo.min(p);
                        hi = hi.max(p);
                    }
                }
                println!("{what:?} {step}: {} triangles", m.pieces.iter().map(|q| m.shapes[q.shape as usize].lods[0].mesh.indices.len() / 3).sum::<usize>());
                assert!(hi.y < 0.015 && hi.y > -0.02 && lo.y < -0.2 && lo.y > -1.15, "{what:?}: {lo} {hi}");
                assert!(lo.x > -0.16 && hi.x < wide + 0.16 && lo.z.abs().max(hi.z) < 0.2, "{what:?}: {lo} {hi}");
            }
        }
    }
}
