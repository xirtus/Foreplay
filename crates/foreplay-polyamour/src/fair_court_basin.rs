// SPDX-License-Identifier: MPL-2.0
//! The Grand Basin of 1893: quay walls of staff, balustrades, lawn terraces, water stairs,
//! bridges, the basin of the Columbian Fountain and the six rostral columns
//! (`foreplay-polyamour::fair_court_basin`).
//!
//! Licensed under `MPL-2.0`.
//!
//! The frame is that of the court: +X east to the lake, +Z south, Y = 0 the ground before the
//! buildings, the origin under the middle of the Columbian Arch.
//!
//! The plan was measured on the Union News Company's map of the grounds (1893), scaled by the
//! 800 ft of the Agricultural Building printed on it: about 9 ft to a pixel of the scan, so plan
//! measures are good to some 5 ft. The basin comes out 310 ft wide and 1,386 ft from the fountain
//! to the crown of its round east end; writers of 1893 gave it 1,300 by 300 ft ("The Dream City").
//! Republic's pedestal is 35 ft high and the rostral columns are six (Scientific American,
//! 11 November 1893).
//!
//! ESTIMATES from photographs: heights of the walls, terraces and balustrades from W. H.
//! Jackson's "Peristyle and the Water Gate" against its 60 ft colonnade; the rostral column and
//! the bridge from plate 27 of the "Official Views"; the low parapet with its thick posts and the
//! fountain's outer steps from "Looking West from Peristyle" and "Looking East".
//!
//! Left out, as they were figures: MacMonnies' barge and its horses, the bulls and horses on the
//! water stairs, the animals on the bridges, and the Neptunes on the rostral columns.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{join, plate, shifted, soft_box, tube};
use crate::classical::*;
use crate::classical_run::{BalustradeSpec, Run, balustrade};
use crate::classical_wall::flight;
use crate::fair_basin_frame::*;
use crate::fair_court_kit::*;
use crate::fair_frame::Works;
use crate::fair_pieces::seal;
use crate::roman_arch::outward;
use bevy_math::{DMat3, DVec3};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Measures of the basin in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BasinSpec {
    /// Half the width between the lawn terraces; also the radius of the round east end.
    pub half: f64,
    /// Middle of the round end and the west quay, as X.
    pub round: f64,
    pub west: f64,
    /// Lawn terraces: where they begin and end along X, and their back wall at |Z|.
    pub lawn: [f64; 2],
    pub back: f64,
    /// Canals to the north and the south between these X.
    pub canal: [f64; 2],
    /// How far the canals and the ground reach from the axis.
    pub reach: f64,
    /// Half the width of the channel through the arch.
    pub gate: f64,
    /// Water and lawns below the ground.
    pub water: f64,
    pub lawn_drop: f64,
    /// Radius of the fountain's basin.
    pub fountain: f64,
    /// Rostral column to the top of its block, without the pedestal of the figure.
    pub rostral: f64,
    /// Pedestal of the Republic over the water: height and width.
    pub republic: [f64; 2],
    /// East edge of the ground, at the lake.
    pub lake: f64,
}

impl Default for BasinSpec {
    fn default() -> Self {
        Self {
            half: 155.0 * FT,
            round: -297.0 * FT,
            west: -1520.0 * FT,
            lawn: [-1269.0 * FT, -324.0 * FT],
            back: 288.0 * FT,
            canal: [-1422.0 * FT, -1269.0 * FT],
            reach: 880.0 * FT,
            gate: 20.0 * FT,
            water: 11.0 * FT,
            lawn_drop: 5.0 * FT,
            fountain: 85.0 * FT,
            rostral: 42.0 * FT,
            republic: [35.0 * FT, 20.6 * FT],
            lake: 135.0 * FT,
        }
    }
}

impl BasinSpec {
    pub fn check(&self) -> Result<(), ClassicalError> {
        check_size("half the width", self.half, 15.0, 200.0)?;
        check_size("the length", self.length(), self.half * 3.0, 2000.0)?;
        check_size("the back wall", self.back, self.half + 8.0, 400.0)?;
        check_size("the reach", self.reach, self.back + 10.0, 900.0)?;
        check_size("half the gate", self.gate, 1.5, self.half * 0.5)?;
        check_size("the water", self.water, 1.8, 12.0)?;
        check_size(
            "the drop of the lawns",
            self.lawn_drop,
            0.4,
            self.water - 0.6,
        )?;
        check_size("the fountain", self.fountain, 5.0, self.half * 0.9)?;
        check_size("the rostral column", self.rostral, 3.0, 60.0)?;
        check_size("the pedestal", self.republic[0], 1.0, 60.0)?;
        check_size("the pedestal's width", self.republic[1], 1.0, self.half)?;
        check_size("the lawns", self.lawn[1] - self.lawn[0], 40.0, 1500.0)?;
        check_size("the canal", self.canal[1] - self.canal[0], 8.0, 200.0)?;
        check_size("the shore", self.lake, 10.0, 400.0)
    }
    /// From the west quay to the crown of the round end.
    pub fn length(&self) -> f64 {
        self.round + self.half - self.west
    }
}

/// Which walls stand along the water.
#[derive(Clone, Copy, PartialEq)]
enum Edge {
    /// Panelled wall with a balustrade.
    High,
    /// Lawn wall with thick posts and a bar between them.
    Low,
}

fn line(p: &[(f64, f64)], y: f64) -> Vec<DVec3> {
    p.iter().map(|&(x, z)| v3(x, y, z)).collect()
}
/// Points on an arc about `c`; angle 0 is east, a quarter turn is south.
fn arc(c: (f64, f64), r: f64, a0: f64, a1: f64, step: f64) -> Vec<(f64, f64)> {
    let n = ((a1 - a0).abs() * r / step).ceil().max(2.0) as usize;
    (0..=n)
        .map(|i| {
            let a = a0 + (a1 - a0) * i as f64 / n as f64;
            (c.0 + r * a.cos(), c.1 + r * a.sin())
        })
        .collect()
}

/// Even posts about `pitch` apart with one near each end of every straight part.
fn stations(run: &Run, pitch: f64, inset: f64) -> Vec<f64> {
    let mut v: Vec<f64> = Vec::new();
    let mut from = 0.0;
    let mut cuts: Vec<f64> = run
        .stretches()
        .iter()
        .filter(|s| s.turns[1].abs() > 0.35)
        .map(|s| s.to)
        .collect();
    cuts.push(run.length());
    for to in cuts {
        let l = to - from - 2.0 * inset;
        if l > inset {
            let n = (l / pitch).round().max(1.0);
            v.extend((0..=n as usize).map(|i| from + inset + l * i as f64 / n));
        }
        from = to;
    }
    v.sort_by(f64::total_cmp);
    v.dedup_by(|a, b| (*a - *b).abs() < inset);
    v
}

/// Quay wall along `pts` at the height of its top; the water is on the right of the way.
fn quay(
    m: &mut BuildingModel,
    s: &BasinSpec,
    pts: &[DVec3],
    edge: Edge,
    pots: &[(u32, f64)],
) -> Bank {
    let top = pts[0].y;
    let h = s.water + top;
    let low = |y: f64| -> Vec<DVec3> { pts.iter().map(|p| *p + DVec3::Y * y).collect() };
    let (tint, bears) = (m.tint, m.bears);
    m.bears = false;
    m.tint = tone::QUAY;
    // rough coat over the piles, battered, down under the water
    let k = h * 0.40;
    let foot = [
        v2(0.36, 0.0),
        v2(0.34, 0.8),
        v2(0.20, 0.8 + k * 0.6),
        v2(0.12, 0.8 + k),
    ];
    rail(m, &low(-h - 0.8), false, &solid(&foot, COAT), 3.6);
    m.tint = tone::WALL;
    // plain sheet with a drip under the coping
    let up = h - k;
    let wall = [
        v2(0.0, 0.0),
        v2(0.0, up - 0.34),
        v2(0.05, up - 0.32),
        v2(0.05, up - 0.24),
        v2(0.13, up - 0.16),
    ];
    rail(m, &low(-up), false, &solid(&wall, COAT), 3.6);
    let coping = [v2(0.13, -0.158), v2(0.16, -0.14), v2(0.16, 0.0)];
    rail(m, pts, false, &solid(&coping, 0.45), 3.6);
    let run = Run::new(pts.to_vec(), false);
    match edge {
        Edge::High => {
            let posts = stations(&run, 5.4, 0.62);
            balustrade(
                m,
                &run,
                &posts,
                &BalustradeSpec {
                    height: 1.12,
                    post: 0.74,
                    thick: 0.36,
                    pitch: 0.27,
                    stuff: STAFF,
                },
            );
            // buttress strips under the posts and moulded fields between
            let strip = m.shape(
                soft_box(v3(-0.40, -up + 0.02, 0.0), v3(0.40, -0.12, 0.10), 0.006),
                STAFF,
            );
            for &p in &posts {
                let (q, o) = run.at(p);
                m.stand(strip, q, o.x.atan2(o.z));
            }
            for w in posts.windows(2) {
                let l = w[1] - w[0];
                let (a, _) = run.at(w[0] + 0.6);
                let (b, _) = run.at(w[1] - 0.6);
                // a field only where the wall is straight enough
                let mid = run.at((w[0] + w[1]) * 0.5).0;
                if l > 2.4 && mid.distance((a + b) * 0.5) < 0.09 {
                    let o = run.at((w[0] + w[1]) * 0.5).1;
                    let f = m.shape(field(l - 1.5, up - 0.75, 0.22), STAFF);
                    m.stand(
                        f,
                        mid - o * 0.012 + DVec3::Y * (-up * 0.5 - 0.10),
                        o.x.atan2(o.z),
                    );
                }
            }
            for (i, &p) in posts.iter().enumerate() {
                if i % 2 == 0 && !pots.is_empty() {
                    let (q, _) = run.at(p);
                    put(m, pots, q + DVec3::Y * 1.12, i as f64 * 1.7);
                }
            }
        }
        Edge::Low => {
            let base = [v2(0.10, 0.0), v2(0.10, 0.28), v2(0.05, 0.34)];
            rail(m, pts, false, &solid(&base, 0.42), 4.2);
            let posts = stations(&run, 2.35, 0.45);
            let mut q = pedestal(0.52, 0.98, 0.50);
            join(
                &mut q,
                &shifted(
                    crate::classical_column::ball(DVec3::ZERO, v3(0.24, 0.11, 0.23), 8),
                    v3(0.0, 0.98, 0.0),
                ),
            );
            let post = m.shape(q, STAFF);
            for &p in &posts {
                let (q, o) = run.at(p);
                m.stand(post, q - o * 0.16 + DVec3::Y * 0.02, o.x.atan2(o.z));
            }
            let bar = [
                v2(-0.08, 0.68),
                v2(-0.24, 0.68),
                v2(-0.24, 0.80),
                v2(-0.20, 0.84),
                v2(-0.12, 0.84),
                v2(-0.08, 0.80),
            ];
            let mut bar = bar.to_vec();
            bar.reverse();
            rail(m, pts, false, &bar, 2.35);
        }
    }
    (m.tint, m.bears) = (tint, bears);
    Bank {
        top: pts.to_vec(),
        high: h,
    }
}

/// Ground between two lines of points with the same count, gently uneven, `n` cells across.
fn ground(
    m: &mut BuildingModel,
    a: &[(f64, f64)],
    b: &[(f64, f64)],
    y: f64,
    n: usize,
    stuff: Stuff,
    tint: f32,
) {
    let wave = |x: f64, z: f64| {
        0.022
            * ((x * 0.31).sin() * (z * 0.23 + 1.0).cos()
                + 0.6 * (x * 0.83 + z * 0.61).sin()
                + 0.5 * (z * 1.13 - x * 0.37).cos())
    };
    let rows: Vec<Vec<DVec3>> = (0..=n)
        .map(|i| {
            let t = i as f64 / n as f64;
            a.iter()
                .zip(b)
                .enumerate()
                .map(|(j, (p, q))| {
                    let (x, z) = (p.0 + (q.0 - p.0) * t, p.1 + (q.1 - p.1) * t);
                    // level along all four sides, so that neighbouring floors meet
                    let u = j as f64 / (a.len() - 1).max(1) as f64;
                    let edge = (4.0 * t * (1.0 - t)).min(1.0) * (8.0 * u * (1.0 - u)).min(1.0);
                    v3(x, y + wave(x, z) * edge, z)
                })
                .collect()
        })
        .collect();
    let t = m.tint;
    m.tint = tint;
    made_ground(m, &rows, 0.25 + y.max(0.0), 11.0, stuff);
    m.tint = t;
}
fn plain(m: &mut BuildingModel, x: [f64; 2], z: [f64; 2], y: f64, stuff: Stuff, tint: f32) {
    let nx = ((x[1] - x[0]) / 2.5).ceil().max(1.0) as usize;
    let nz = ((z[1] - z[0]) / 2.5).ceil().max(1.0) as usize;
    let l = |z: f64| -> Vec<(f64, f64)> {
        (0..=nx)
            .map(|i| (x[0] + (x[1] - x[0]) * i as f64 / nx as f64, z))
            .collect()
    };
    ground(m, &l(z[0]), &l(z[1]), y, nz, stuff, tint);
}

/// A lawn with round ends and a low kerb.
fn lawn(m: &mut BuildingModel, x: [f64; 2], z: [f64; 2], y: f64) {
    let (r, c) = ((z[1] - z[0]) * 0.5, (z[0] + z[1]) * 0.5);
    let mut a = arc((x[0] + r, c), r, PI, 1.5 * PI, 0.6);
    a.extend((1..60).map(|i| {
        (
            x[0] + r + (x[1] - x[0] - 2.0 * r) * f64::from(i) / 60.0,
            z[0],
        )
    }));
    a.extend(arc((x[1] - r, c), r, 1.5 * PI, TAU, 0.6));
    let b: Vec<(f64, f64)> = a.iter().map(|p| (p.0, 2.0 * c - p.1)).collect();
    ground(m, &a, &b, y + 0.13, 14, Stuff::Earth, 1.0);
    let mut ring: Vec<(f64, f64)> = b.clone();
    ring.dedup_by(|p, q| (p.0 - q.0).abs() + (p.1 - q.1).abs() < 1e-6);
    let mut rest: Vec<(f64, f64)> = a.into_iter().rev().collect();
    ring.append(&mut rest);
    ring.dedup_by(|p, q| (p.0 - q.0).abs() + (p.1 - q.1).abs() < 1e-6);
    if ring
        .first()
        .zip(ring.last())
        .is_some_and(|(p, q)| (p.0 - q.0).abs() + (p.1 - q.1).abs() < 1e-6)
    {
        ring.pop();
    }
    let kerb = [v2(0.10, -0.2), v2(0.10, 0.12), v2(0.06, 0.17)];
    rail(m, &line(&ring, y), true, &solid(&kerb, 0.12), 3.0);
}

/// Solid between two heights along X, from `z0` to `z1`.
fn slab_between(
    x: &[f64],
    lo: impl Fn(f64) -> f64,
    hi: impl Fn(f64) -> f64,
    z: [f64; 2],
) -> PieceMesh {
    let rows: Vec<Vec<DVec3>> = x
        .iter()
        .map(|&x| {
            vec![
                v3(x, lo(x), z[0]),
                v3(x, lo(x), z[1]),
                v3(x, hi(x), z[1]),
                v3(x, hi(x), z[0]),
            ]
        })
        .collect();
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[0], -DVec3::X));
    join(&mut m, &lid(&rows[rows.len() - 1], DVec3::X));
    outward(m)
}

/// Bridge along X, `span` long and `wide` across, middle at the origin, the banks at Y = 0 and the
/// water at `-water`. Three flat arches when it is long, one when it is short.
fn bridge(span: f64, wide: f64, water: f64, hump: f64) -> BuildingModel {
    let mut m = BuildingModel::default();
    let half = span * 0.5;
    let deck = |x: f64| hump * (1.0 - (x / half).powi(2)).max(0.0);
    let pier = 2.1;
    let arches: Vec<[f64; 2]> = if span > 25.0 {
        let c = span * 0.21;
        vec![
            [-half, -c - pier * 0.5],
            [-c + pier * 0.5, c - pier * 0.5],
            [c + pier * 0.5, half],
        ]
    } else {
        vec![[-half, half]]
    };
    let spring = -water + 0.85;
    for a in &arches {
        let (mid, w) = ((a[0] + a[1]) * 0.5, (a[1] - a[0]) * 0.5);
        let crown = deck(mid).min(deck(mid + w * 0.4)).min(deck(mid - w * 0.4)) - 0.85;
        let rise = (crown - spring).min(w * 0.9);
        let r = (w * w + rise * rise) / (2.0 * rise);
        let cy = spring + rise - r;
        let soffit = |x: f64| cy + (r * r - (x - mid).powi(2)).max(0.0).sqrt();
        let ang = (w / r).asin();
        // one casting per vault strip under the roadway
        for k in 0..4 {
            let x: Vec<f64> = (0..=24)
                .map(|i| mid + r * (-ang + 2.0 * ang * f64::from(i) / 24.0).sin())
                .collect();
            let z = |k: i32| -wide * 0.5 + 0.6 + (wide - 1.2) * f64::from(k) / 4.0;
            m.tint = tone::INNER;
            m.once(
                slab_between(
                    &x,
                    soffit,
                    |x| (soffit(x) + 0.45).min(deck(x) - 0.12),
                    [z(k), z(k + 1)],
                ),
                STAFF,
            );
        }
        m.tint = tone::WALL;
        // rusticated arch stones on both fronts, longer towards the banks
        let n = ((2.0 * ang * r / 0.72).round() as i32) | 1;
        for side in [-1.0, 1.0] {
            for i in 0..n {
                let at = |i: i32| -ang + 2.0 * ang * f64::from(i) / f64::from(n);
                let (t0, t1) = (at(i) + 0.004 / r, at(i + 1) - 0.004 / r);
                let long = if i == n / 2 {
                    1.0
                } else {
                    0.62 + 0.20 * f64::from(i % 2)
                };
                let p = |t: f64, r: f64| v2(mid + r * t.sin(), cy + r * t.cos());
                let q = [p(t1, r), p(t1, r + long), p(t0, r + long), p(t0, r)]
                    .map(|q| v2(q.x, q.y.min(deck(q.x) - 0.25)));
                let z = [side * wide * 0.5, side * (wide * 0.5 - 0.62)];
                let out = if i == n / 2 { 0.10 } else { 0.035 };
                let g = plate(
                    &q,
                    z[0].min(z[1]) - if side < 0.0 { out } else { 0.0 },
                    z[0].max(z[1]) + if side > 0.0 { out } else { 0.0 },
                    0.012,
                );
                m.once(g, STAFF);
            }
            // wall over the arch up to the roadway
            for k in 0..8 {
                let x: Vec<f64> = (0..=5)
                    .map(|i| a[0] + 2.0 * w * (f64::from(k) + f64::from(i) / 5.0) / 8.0)
                    .collect();
                let z = [side * wide * 0.5, side * (wide * 0.5 - 0.6)];
                m.once(
                    slab_between(
                        &x,
                        |x| soffit(x) + 0.05,
                        |x| deck(x).max(soffit(x) + 0.08),
                        [z[0].min(z[1]), z[0].max(z[1])],
                    ),
                    STAFF,
                );
            }
        }
    }
    // piers with cutwaters, up to the balustrade
    let ends: Vec<f64> = if arches.len() == 3 {
        vec![arches[1][0] - pier * 0.5, arches[1][1] + pier * 0.5]
    } else {
        vec![]
    };
    for &x in &ends {
        m.tint = tone::QUAY;
        for (g, y0, y1) in [
            (0.75, -water - 1.0, -water + 0.55),
            (0.45, -water + 0.55, -water + 0.95),
        ] {
            let hz = wide * 0.5 + g;
            let hx = pier * 0.5 + g * 0.8;
            // one half with its round nose for each end of the pier
            for e in [-1.0, 1.0] {
                let mut o = vec![v2(-e * hx, 0.0), v2(e * hx, 0.0)];
                o.extend((0..=8).map(|i| {
                    let a = PI * f64::from(i) / 8.0;
                    v2(e * hx * a.cos(), e * (hz + hx * a.sin()))
                }));
                m.once(
                    shifted(plan_solid(&o, &worn(y0, y1, 0.05)), v3(x, 0.0, 0.0)),
                    STAFF,
                );
            }
        }
        m.tint = tone::WALL;
        let mut y = -water + 0.95;
        let top = deck(x) + 0.02;
        let n = ((top - y) / 0.55).round().max(1.0);
        let h = (top - y) / n;
        for _ in 0..n as usize {
            shell_box(
                &mut m,
                v3(x - pier * 0.5, y + 0.004, -wide * 0.5 - 0.22),
                v3(x + pier * 0.5, y + h - 0.004, wide * 0.5 + 0.22),
                0.12,
                STAFF,
            );
            y += h;
        }
    }
    // roadway in planks under gravel, string course, balustrades with sunk pedestals over the piers
    let nx = 24;
    let x: Vec<f64> = (0..=nx)
        .map(|i| -half + span * f64::from(i) / f64::from(nx))
        .collect();
    for k in 0..6 {
        let x = &x[k * 4..=k * 4 + 4];
        let n = (wide / 3.8).round().max(1.0);
        let z = |k: f64| (wide * 0.5 - 0.02) * (2.0 * k / n - 1.0);
        for k in 0..n as usize {
            m.once(
                slab_between(
                    x,
                    |x| deck(x) - 0.14,
                    |x| deck(x) + 0.02,
                    [z(k as f64), z(k as f64 + 1.0)],
                ),
                Stuff::Paving,
            );
        }
    }
    for side in [-1.0, 1.0] {
        let mut p: Vec<DVec3> = x
            .iter()
            .map(|&x| v3(x, deck(x), side * wide * 0.5))
            .collect();
        if side < 0.0 {
            p.reverse();
        }
        let c = [
            v2(0.0, -0.26),
            v2(0.04, -0.24),
            v2(0.05, -0.16),
            v2(0.16, -0.08),
            v2(0.18, -0.06),
            v2(0.18, 0.03),
        ];
        rail(&mut m, &p, false, &solid(&c, 0.2), 4.0);
        let run = Run::new(p, false);
        let l = run.length();
        let mut posts = vec![0.5, l - 0.5];
        for &e in &ends {
            posts.push(l * (0.5 + e / span));
        }
        let mut more: Vec<f64> = Vec::new();
        posts.sort_by(f64::total_cmp);
        for w in posts.windows(2) {
            let n = ((w[1] - w[0]) / 4.0).round().max(1.0);
            more.extend((1..n as usize).map(|i| w[0] + (w[1] - w[0]) * i as f64 / n));
        }
        let mains = posts.clone();
        posts.extend(more);
        posts.sort_by(f64::total_cmp);
        balustrade(
            &mut m,
            &run,
            &posts,
            &BalustradeSpec {
                height: 1.15,
                post: 0.55,
                thick: 0.40,
                pitch: 0.28,
                stuff: STAFF,
            },
        );
        let big = m.shape(pedestal(1.7, 1.24, 0.62), STAFF);
        for p in mains {
            let (q, o) = run.at(p.clamp(0.9, l - 0.9));
            m.stand(big, q, o.x.atan2(o.z));
        }
    }
    bridge_frame(&mut m, half, wide, water, &ends, deck);
    m
}

/// Column with the prows of ships, `h` high to the top of its block.
fn rostral(h: f64) -> BuildingModel {
    let mut m = BuildingModel::default();
    let k = h / (42.0 * FT);
    let f = FT * k;
    let (ph, sh) = (9.3 * f, 28.0 * f);
    let block = |m: &mut BuildingModel, w: f64, y0: f64, y1: f64| {
        m.once(
            soft_box(v3(-w * 0.5, y0, -w * 0.5), v3(w * 0.5, y1, w * 0.5), 0.012),
            STAFF,
        );
    };
    block(&mut m, 11.0 * f, 0.0, 0.8 * f);
    block(&mut m, 9.8 * f, 0.8 * f, 1.5 * f);
    m.once(
        shifted(pedestal(7.9 * f, ph - 1.5 * f, 7.9 * f), DVec3::Y * 1.5 * f),
        STAFF,
    );
    m.tint = tone::CARVED;
    let w = wreath(&mut m, 2.0 * f);
    let g = garland(&mut m, 5.6 * f, 1.0 * f);
    for i in 0..4 {
        let a = FRAC_PI_2 * f64::from(i);
        let o = v3(a.sin(), 0.0, a.cos());
        m.stand(w, o * 3.95 * f + DVec3::Y * 4.8 * f, a);
        m.stand(g, o * 3.95 * f + DVec3::Y * 7.2 * f, a);
    }
    m.tint = tone::WALL;
    // base and shaft
    let r0 = 2.35 * f;
    let r = |y: f64| r0 * (1.0 - 0.20 * (y / sh).powf(1.6));
    let mut p = vec![v2(0.0, 0.0), v2(r0 * 1.36, 0.0), v2(r0 * 1.36, 0.35 * f)];
    p.extend(round(r0 * 1.22, 0.36 * f, 0.95 * f));
    p.extend(quarter(
        v2(r0 * 1.18, 1.0 * f),
        v2(r0 * 1.04, 1.35 * f),
        false,
    ));
    p.extend([v2(r0, 1.6 * f), v2(0.0, 1.6 * f)]);
    m.once(shifted(turned(&p, 48), DVec3::Y * ph), STAFF);
    let n = 5;
    for i in 0..n {
        let y = |i: i32| 1.6 * f + (sh - 1.6 * f) * f64::from(i) / f64::from(n);
        let mut p = vec![v2(0.0, y(i)), v2(r(y(i)) - 0.004, y(i))];
        p.extend((0..=4).map(|j| {
            let q = y(i) + 0.004 + (y(i + 1) - y(i) - 0.008) * f64::from(j) / 4.0;
            v2(r(q), q)
        }));
        p.extend([v2(r(y(i + 1)) - 0.004, y(i + 1)), v2(0.0, y(i + 1))]);
        m.once(shifted(turned(&p, 48), DVec3::Y * ph), STAFF);
    }
    // collars, then prows of galleys in three tiers, turned against each other
    let prow = prow(&mut m, 3.9 * f);
    let tie = m.shape(
        moved(
            turned(
                &[
                    v2(0.985, -0.5),
                    v2(1.03, -0.42),
                    v2(1.06, 0.0),
                    v2(1.03, 0.42),
                    v2(0.985, 0.5),
                ],
                40,
            ),
            DMat3::from_diagonal(v3(1.0, 0.28 * f, 1.0)),
            DVec3::ZERO,
        ),
        STAFF,
    );
    for (i, y) in [6.0 * f, 13.2 * f, 20.4 * f].into_iter().enumerate() {
        for dy in [-1.6 * f, 2.3 * f] {
            m.place(
                tie,
                v3(0.0, ph + y + dy, 0.0),
                DMat3::IDENTITY,
                v3(r(y + dy), 1.0, r(y + dy)),
            );
        }
        m.tint = tone::CARVED;
        for j in 0..2 {
            let a = PI * f64::from(j) + FRAC_PI_2 * (i % 2) as f64;
            m.stand(
                prow,
                v3(a.sin(), 0.0, a.cos()) * (r(y) - 0.12 * f) + DVec3::Y * (ph + y),
                a,
            );
        }
        m.tint = tone::WALL;
    }
    // capital, block and the empty pedestal of the figure
    let t = r(sh);
    let mut c = vec![
        v2(0.0, 0.0),
        v2(t, 0.0),
        v2(t * 1.08, 0.08 * f),
        v2(t * 1.08, 0.25 * f),
        v2(t, 0.33 * f),
        v2(t, 0.85 * f),
    ];
    c.extend(quarter(v2(t * 1.05, 0.9 * f), v2(t * 1.42, 1.35 * f), true));
    c.push(v2(0.0, 1.36 * f));
    m.once(shifted(turned(&c, 48), DVec3::Y * (ph + sh)), STAFF);
    let y = ph + sh + 1.36 * f;
    block(&mut m, 5.9 * f, y, y + 0.5 * f);
    let rest = h - y - 0.5 * f;
    let half = 2.35 * f;
    let ring = |y: f64| {
        [
            v3(-half, y, half),
            v3(half, y, half),
            v3(half, y, -half),
            v3(-half, y, -half),
        ]
    };
    let e = Entab {
        architrave: rest * 0.26,
        frieze: rest * 0.26,
        cornice: rest * 0.48,
        projection: 1.15 * f,
        d: 1.2 * f,
        back: half * 0.98,
        dentils: true,
        brackets: 0.0,
        crown: Crown::Plain,
        cast: 9.0,
    };
    entab(&mut m, &ring(y + 0.5 * f), true, &e);
    m.once(
        shifted(pedestal(3.1 * f, 2.6 * f, 3.1 * f), DVec3::Y * h),
        STAFF,
    );
    // a mast in the shaft, stayed in a crib in the pedestal
    let mut w = Works::new(&mut m);
    let c = 3.4 * f;
    crib(&mut w, v3(-c, 0.0, -c), v3(c, ph - 0.2 * f, c), 0.24);
    w.timber_post(DVec3::ZERO, h + 2.3 * f, 0.44);
    for y in [0.35, 0.95] {
        for d in [DVec3::X, DVec3::Z] {
            let y = DVec3::Y * (ph - 0.2 * f) * y;
            w.timber(d * -c + y, d * c + y, 0.2, 0.24);
        }
    }
    m
}

/// Bow of a galley with its ram, coming out of Z = 0 towards +Z.
fn prow(m: &mut BuildingModel, l: f64) -> u32 {
    let mk = |fine: usize| {
        let (nu, nv) = ([4, 8, 16][fine], [6, 10, 18][fine]);
        let rows: Vec<Vec<DVec3>> = (0..=nu)
            .map(|i| {
                let t = i as f64 / nu as f64;
                let beam = l * 0.42 * (1.0 - t.powf(2.2)).max(0.0) + l * 0.02;
                let sheer = l * (0.36 + 0.34 * t * t);
                let keel = -l * (0.30 - 0.10 * t * t);
                (0..=nv)
                    .map(|j| {
                        let a = PI * j as f64 / nv as f64;
                        // hull section: full above, narrow at the keel
                        let y = -a.cos();
                        let w = (a.sin()).powf(0.7) * (0.55 + 0.45 * (y * 0.5 + 0.5));
                        let q = if y > 0.0 { sheer * y } else { -keel * y };
                        v3(
                            beam * w * if j == 0 || j == nv { 0.0 } else { 1.0 },
                            q,
                            l * t * (1.0 + 0.08 * y),
                        )
                    })
                    .chain((1..nv).rev().map(|j| {
                        let a = PI * j as f64 / nv as f64;
                        let y = -a.cos();
                        let w = (a.sin()).powf(0.7) * (0.55 + 0.45 * (y * 0.5 + 0.5));
                        let q = if y > 0.0 { sheer * y } else { -keel * y };
                        v3(-beam * w, q, l * t * (1.0 + 0.08 * y))
                    }))
                    .collect()
            })
            .collect();
        let mut g = outward(skin(&rows, true));
        // ram, wales along the hull and the curled stem
        for e in [-1.0, 1.0] {
            for (y, r) in [(0.10, 0.030), (0.24, 0.024)] {
                let p: Vec<DVec3> = (0..=8)
                    .map(|i| {
                        let t = f64::from(i) / 8.0;
                        let beam = l * 0.42 * (1.0 - t.powf(2.2)).max(0.0) + l * 0.02;
                        v3(e * beam * 0.985, l * (y + 0.12 * t * t), l * t * 1.01)
                    })
                    .collect();
                join(&mut g, &tube(&p, l * r, [3, 5, 6][fine]));
            }
        }
        for dy in [-0.12, 0.0] {
            join(
                &mut g,
                &tube(
                    &[
                        v3(0.0, l * (dy - 0.02), l * 0.85),
                        v3(0.0, l * dy, l * 1.22),
                    ],
                    l * 0.045,
                    [4, 6, 8][fine],
                ),
            );
        }
        let n = [6, 12, 22][fine];
        let p: Vec<DVec3> = (0..=n)
            .map(|i| {
                let t = i as f64 / n as f64;
                let a = -0.6 + 4.6 * t;
                let r = l * 0.20 * (1.0 - 0.72 * t);
                v3(
                    0.0,
                    l * 0.74 + r * a.sin() + l * 0.06,
                    l * 0.92 - r * a.cos() + l * 0.12,
                )
            })
            .collect();
        join(&mut g, &tube(&p, l * 0.05, [4, 6, 8][fine]));
        g
    };
    m.shape_lods(
        crate::classical_column::lods(mk(2), mk(1), mk(0), [60.0, 16.0]),
        STAFF,
    )
}

/// Bench of iron and slats, as they stood along the walks.
fn bench(m: &mut BuildingModel) -> u32 {
    let mut b = PieceMesh::default();
    for i in 0..4 {
        let z = -0.20 + 0.12 * f64::from(i);
        join(
            &mut b,
            &soft_box(v3(-0.95, 0.42, z), v3(0.95, 0.45, z + 0.09), 0.008),
        );
    }
    for i in 0..3 {
        let y = 0.55 + 0.13 * f64::from(i);
        join(
            &mut b,
            &soft_box(
                v3(-0.95, y, -0.27 - 0.03 * f64::from(i)),
                v3(0.95, y + 0.09, -0.24 - 0.03 * f64::from(i)),
                0.008,
            ),
        );
    }
    for x in [-0.8, 0.8] {
        for p in [
            vec![v3(x, 0.0, 0.24), v3(x, 0.40, 0.18)],
            vec![v3(x, 0.0, -0.30), v3(x, 0.42, -0.20), v3(x, 0.92, -0.34)],
            vec![v3(x, 0.40, 0.20), v3(x, 0.40, -0.22)],
        ] {
            join(&mut b, &tube(&p, 0.022, 5));
        }
    }
    m.shape(b, Stuff::Timber)
}

/// The basin with everything that borders it.
pub fn grand_basin(s: &BasinSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut banks: Vec<Bank> = Vec::new();
    let mut steps: Vec<(DVec3, DVec3, f64, f64, f64)> = Vec::new();
    let mut cribs: Vec<(DVec3, DVec3)> = Vec::new();
    let pots = agave_pot(&mut m, 0.60);
    let lamp = lamp_post(&mut m, 5.2);
    let seat = bench(&mut m);
    let c = (s.round, 0.0);
    let (h, w) = (s.half, s.west);
    let round = (h * h - s.gate * s.gate).sqrt();
    let ga = (s.gate / h).asin();
    let arch = 14.6;
    let terrace = [w - 0.0, s.canal[0]];
    let tz = [h * 0.93, s.back];
    for e in [-1.0f64, 1.0] {
        // way along the water with the water on the right: north from west to east; the south
        // side is its mirror image and runs back
        let side = |p: Vec<(f64, f64)>, y: f64| -> Vec<DVec3> {
            let mut v: Vec<DVec3> = p.iter().map(|&(x, z)| v3(x, y, z * e)).collect();
            if e < 0.0 {
                v.reverse();
            }
            v
        };
        // round east end, channel to the arch
        let mut p = vec![(s.lawn[1], -h)];
        p.extend(arc(c, h, -FRAC_PI_2, -ga, 5.4));
        p.extend([(s.round + round, -s.gate), (-arch, -s.gate)]);
        p.dedup_by(|a, b| (a.0 - b.0).abs() + (a.1 - b.1).abs() < 0.05);
        banks.push(quay(&mut m, s, &side(p, 0.0), Edge::High, &pots));
        // behind the arch to the lake, then the shore
        banks.push(quay(
            &mut m,
            s,
            &side(
                vec![(arch, -s.gate), (s.lake, -s.gate), (s.lake, -s.reach)],
                0.0,
            ),
            Edge::High,
            &pots,
        ));
        // planter terrace in the corner by the canal
        let r = 9.0;
        let mut p = vec![(w, -s.fountain - 3.2), (w, -tz[0])];
        p.extend(arc((terrace[1] - r, -tz[0] - r), r, FRAC_PI_2, 0.0, 1.6));
        p.push((terrace[1], -s.back));
        p.push((terrace[1], -s.reach));
        banks.push(quay(&mut m, s, &side(p, 0.0), Edge::High, &pots));
        banks.push(quay(
            &mut m,
            s,
            &side(
                vec![(s.canal[1], -s.reach), (s.canal[1], -s.back - 0.4)],
                0.0,
            ),
            Edge::High,
            &pots,
        ));
        // lawn terrace: its walls stop at the water stairs in the middle
        let y = -s.lawn_drop;
        let mid = (s.lawn[0] + s.lawn[1]) * 0.5;
        let st = 7.5;
        banks.push(quay(
            &mut m,
            s,
            &side(
                vec![(s.lawn[0], -s.back), (s.lawn[0], -h), (mid - st - 1.5, -h)],
                y,
            ),
            Edge::Low,
            &[],
        ));
        banks.push(quay(
            &mut m,
            s,
            &side(vec![(mid + st + 1.5, -h), (s.lawn[1], -h)], y),
            Edge::Low,
            &[],
        ));
        // the stairs lie in a notch of the terrace
        let deep = 4.6;
        m.tint = tone::QUAY;
        let to = v3(mid, y, e * -(h + deep));
        let mut f = BuildingModel {
            bears: true,
            tint: tone::QUAY,
            ..Default::default()
        };
        let n = ((s.water - s.lawn_drop) / 0.17).ceil().max(2.0);
        flight(
            &mut f,
            DVec3::ZERO,
            st * 2.0,
            s.water - s.lawn_drop + 0.35,
            n as u32 + 2,
            deep / n,
            STAFF,
        );
        repeat(&mut m, &f, &[(to, if e > 0.0 { 0.0 } else { PI })]);
        steps.push((
            to,
            DVec3::Z * e,
            st * 2.0,
            s.water - s.lawn_drop + 0.35,
            deep,
        ));
        m.tint = tone::WALL;
        m.bears = false;
        for x in [mid - st - 0.75, mid + st + 0.75] {
            let z = [
                (e * -(h + deep)).min(e * -(h - 0.15)),
                (e * -(h + deep)).max(e * -(h - 0.15)),
            ];
            let (lo, hi) = (v3(x - 0.75, -s.water - 1.0, z[0]), v3(x + 0.75, y, z[1]));
            shell_box(&mut m, lo, hi, 0.12, STAFF);
            cribs.push((lo + v3(0.14, 0.0, 0.14), hi - v3(0.14, 0.14, 0.14)));
            // pedestals of the bulls and horses, empty
            let at = v3(
                x + if x < mid { -0.6 } else { 0.6 },
                y,
                e * -(h + deep + 2.4),
            );
            m.once(shifted(pedestal(2.6, 1.7, 5.2), at), STAFF);
            cribs.push((at - v3(1.1, 0.0, 2.4), at + v3(1.1, 1.5, 2.4)));
        }
        m.bears = true;
        // back wall of the lawns with a flight in the middle and one at each end
        let mut back = |a: f64, b: f64, m: &mut BuildingModel| {
            let t = BasinSpec {
                water: s.lawn_drop,
                ..*s
            };
            let mut p = vec![
                v3(a, 0.0, -s.back * -e * -1.0),
                v3(b, 0.0, -s.back * -e * -1.0),
            ];
            for q in &mut p {
                q.z = e * s.back;
            }
            if e > 0.0 {
                p.reverse();
            }
            banks.push(wall_back(m, &t, &p, &pots));
        };
        let fw = 6.0;
        let xs = [s.lawn[0] + 9.0, mid, s.lawn[1] - 9.0];
        let cuts = [
            s.lawn[0],
            xs[0] - fw,
            xs[0] + fw,
            xs[1] - fw,
            xs[1] + fw,
            xs[2] - fw,
            xs[2] + fw,
            s.lawn[1],
        ];
        for k in 0..4 {
            if cuts[2 * k + 1] - cuts[2 * k] > 1.6 {
                back(cuts[2 * k], cuts[2 * k + 1], &mut m);
            }
        }
        let n = (s.lawn_drop / 0.155).round().max(2.0) as u32;
        let mut f = BuildingModel {
            bears: true,
            ..Default::default()
        };
        flight(&mut f, DVec3::ZERO, fw * 2.0, s.lawn_drop, n, 0.36, STAFF);
        for x in xs {
            repeat(
                &mut m,
                &f,
                &[(v3(x, 0.0, e * s.back), if e < 0.0 { 0.0 } else { PI })],
            );
            steps.push((
                v3(x, 0.0, e * s.back),
                DVec3::Z * -e,
                fw * 2.0,
                s.lawn_drop,
                f64::from(n - 1) * 0.36,
            ));
        }
        // the end wall towards the Peristyle
        let t = BasinSpec {
            water: s.lawn_drop,
            ..*s
        };
        let mut p = vec![
            v3(s.lawn[1], 0.0, -h * -e),
            v3(s.lawn[1], 0.0, -s.back * -e),
        ];
        if e < 0.0 {
            p.reverse();
        }
        p.reverse();
        // the lawns are to the west: the wall runs from north to south
        p.sort_by(|a, b| a.z.total_cmp(&b.z));
        banks.push(wall_back(&mut m, &t, &p, &pots));

        // ---- ground ----
        let gravel = Stuff::Earth;
        let z = |a: f64, b: f64| if e < 0.0 { [-b, -a] } else { [a, b] };
        plain(
            &mut m,
            [s.lawn[0] + 0.4, s.lawn[1]],
            z(h + deep, s.back),
            y,
            gravel,
            0.0,
        );
        plain(
            &mut m,
            [s.lawn[0] + 0.4, mid - st],
            z(h + 0.3, h + deep),
            y,
            gravel,
            0.0,
        );
        plain(
            &mut m,
            [mid + st, s.lawn[1]],
            z(h + 0.3, h + deep),
            y,
            gravel,
            0.0,
        );
        plain(
            &mut m,
            [s.lawn[0] + 0.5, s.lawn[1]],
            z(s.back + 0.3, s.reach),
            0.0,
            gravel,
            0.0,
        );
        // landing stone at the walk: the last riser of the steps
        let q = z(s.back - 0.02, s.back + 0.42);
        for x in xs {
            tiles(
                &mut m,
                v3(x - fw, -0.45, q[0]),
                v3(x + fw, 0.012, q[1]),
                v3(2.4, 1.0, 1.0),
                STAFF,
            );
        }
        plain(
            &mut m,
            [s.lawn[1], s.lake - 0.5],
            z(s.back - 0.0, s.reach),
            0.0,
            gravel,
            0.0,
        );
        let k = s.back - 0.0;
        plain(
            &mut m,
            [s.lawn[1] + 0.4, s.lake - 0.5],
            z(h, k),
            0.0,
            gravel,
            0.0,
        );
        plain(
            &mut m,
            [arch - 0.5, s.lake - 0.5],
            z(s.gate + 0.3, h),
            0.0,
            gravel,
            0.0,
        );
        // between the round wall and the straight edge at |Z| = half and x = arch
        let a: Vec<(f64, f64)> = arc(c, h + 0.3, -FRAC_PI_2, -ga, 1.5);
        let b: Vec<(f64, f64)> = a
            .iter()
            .map(|p| {
                let (dx, dz) = ((p.0 - c.0) / h, p.1 / h);
                let t = if dx > 1e-6 {
                    ((arch - 0.4 - c.0) / dx).min(h / -dz)
                } else {
                    h / -dz
                };
                (c.0 + dx * t.max(h + 0.3), dz * t.max(h + 0.3))
            })
            .collect();
        let f = |v: Vec<(f64, f64)>| -> Vec<(f64, f64)> {
            v.into_iter().map(|p| (p.0, p.1 * -e)).collect()
        };
        ground(&mut m, &f(a.clone()), &f(b.clone()), 0.0, 20, gravel, 0.0);
        let last = (a[a.len() - 1], b[b.len() - 1]);
        ground(
            &mut m,
            &f(vec![last.0, (s.round + round, -s.gate - 0.3)]),
            &f(vec![last.1, (arch, -s.gate - 0.3)]),
            0.0,
            12,
            gravel,
            0.0,
        );
        // west: the great plaza and the planter terrace
        plain(
            &mut m,
            [w - 300.0, s.canal[0] - 0.4],
            z(s.back, s.reach),
            0.0,
            gravel,
            0.0,
        );
        let fw = s.fountain;
        plain(
            &mut m,
            [w - 300.0, w - 1.0 - fw],
            z(0.0, s.back),
            0.0,
            gravel,
            0.0,
        );
        plain(
            &mut m,
            [w - 1.0, w - 0.2],
            z(fw + 0.2, s.back),
            0.0,
            gravel,
            0.0,
        );
        let rim = arc((w - 1.0, 0.0), fw, PI, 1.5 * PI, 0.9);
        let far: Vec<(f64, f64)> = rim.iter().map(|p| (p.0, -s.back)).collect();
        ground(&mut m, &f(rim), &f(far), 0.0, 30, gravel, 0.0);
        let t: Vec<(f64, f64)> = {
            let mut p = vec![(w - 0.2, -tz[0] - 0.3)];
            p.extend(arc(
                (terrace[1] - r, -tz[0] - r),
                r - 0.3,
                FRAC_PI_2,
                0.0,
                1.0,
            ));
            p
        };
        let q: Vec<(f64, f64)> = t.iter().map(|p| (p.0, -s.back)).collect();
        ground(&mut m, &f(t), &f(q), 0.0, 16, gravel, 0.0);
        // round bed on it
        let (bx, bz) = ((w + terrace[1]) * 0.5 - 1.0, -(tz[0] + s.back) * 0.5 - 1.0);
        let br = (terrace[1] - w) * 0.30;
        let ring = arc((bx, bz * -e), br, 0.0, TAU, 1.0);
        let n = ring.len() / 2;
        let u: Vec<(f64, f64)> = ring[..=n].to_vec();
        let d: Vec<(f64, f64)> = u.iter().map(|p| (p.0, 2.0 * bz * -e - p.1)).collect();
        ground(&mut m, &u, &d, 0.35, 12, Stuff::Earth, 2.0);
        let mut k = ring;
        k.pop();
        k.reverse();
        rail(
            &mut m,
            &line(&k, 0.0),
            true,
            &solid(&[v2(0.16, -0.2), v2(0.16, 0.30), v2(0.10, 0.40)], 0.16),
            2.5,
        );
        // lawns
        let q = (s.back - h - deep).max(1.0);
        let lz = z(h + deep + q * 0.05, s.back - 7.5);
        for x in [[s.lawn[0] + 7.0, mid - 14.0], [mid + 14.0, s.lawn[1] - 7.0]] {
            lawn(&mut m, x, lz, y);
        }
        let bed = z(s.back - 1.9, s.back - 0.35);
        for k in 1..3 {
            plain(
                &mut m,
                [cuts[2 * k] + 0.8, cuts[2 * k + 1] - 0.8],
                bed,
                y + 0.22,
                Stuff::Earth,
                2.0,
            );
        }
        // bridge over the canal
        let span = s.canal[1] - s.canal[0];
        let b = bridge(span, 15.0, s.water, 1.35);
        repeat(
            &mut m,
            &b,
            &[(
                v3((s.canal[0] + s.canal[1]) * 0.5, 0.0, e * (s.back + 8.4)),
                0.0,
            )],
        );
        // lamps and benches
        let mut x = s.lawn[0] + 14.0;
        while x < s.lawn[1] - 5.0 {
            put(&mut m, &lamp, v3(x, y, e * (h + 2.6)), 0.0);
            put(&mut m, &lamp, v3(x, 0.0, e * (s.back + 5.0)), 0.0);
            m.stand(
                seat,
                v3(x + 5.0, 0.0, e * (s.back + 1.6)),
                if e < 0.0 { 0.0 } else { PI },
            );
            m.stand(
                seat,
                v3(x + 8.0, 0.0, e * (s.back + 1.6)),
                if e < 0.0 { 0.0 } else { PI },
            );
            x += 22.0;
        }
        for a in [0.18, 0.52, 0.86, 1.2, 1.5] {
            let (r, a): (f64, f64) = (h + 7.0, -a);
            put(
                &mut m,
                &lamp,
                v3(c.0 + r * a.cos(), 0.0, -e * r * a.sin()),
                0.0,
            );
        }
        for (x, zz) in [
            (w - 12.0, 40.0),
            (w - 30.0, 62.0),
            (w - 48.0, 30.0),
            (w - 6.0, 66.0),
        ] {
            put(&mut m, &lamp, v3(x, 0.0, e * zz), 0.0);
        }
    }
    // ---- fountain: a round basin half in the plaza, half standing out in steps ----
    let fr = s.fountain;
    let fc = (w - 1.0, 0.0);
    let rim = -0.95;
    let count = 5;
    let mut rings = Vec::new();
    m.bears = false;
    for i in 0..count {
        let t = f64::from(i);
        let (r, top) = (
            fr + 0.6 + 1.05 * t,
            rim - (s.water + rim) * t / f64::from(count),
        );
        let mut p = arc(fc, r, FRAC_PI_2 * 1.04, -FRAC_PI_2 * 1.04, 2.6);
        p.dedup();
        let h = if i + 1 == count {
            1.4
        } else {
            (s.water + rim) / f64::from(count) + 0.05
        };
        // a riser with its tread, open behind
        let q = [
            v2(-0.10, -h),
            v2(0.0, -h),
            v2(0.0, -0.20),
            v2(0.05, -0.17),
            v2(0.13, -0.10),
            v2(0.13, -0.02),
            v2(0.10, 0.0),
            v2(-1.22, 0.0),
            v2(-1.22, -0.12),
            v2(-0.10, -0.12),
        ];
        rings.push([r - 0.32, top - 0.12]);
        m.tint = if i + 2 >= count {
            tone::QUAY
        } else {
            tone::WALL
        };
        rail(&mut m, &line(&p, top), false, &q, 2.6);
    }
    m.tint = tone::WALL;
    // balustrade round the plaza side, the pool's wall under it
    let p: Vec<(f64, f64)> = arc(fc, fr, -1.5 * PI, -FRAC_PI_2, 2.7);
    let q = line(&p, 0.0);
    rail(
        &mut m,
        &q.iter().map(|p| *p - DVec3::Y * 1.9).collect::<Vec<_>>(),
        false,
        &solid(
            &[v2(0.25, 0.0), v2(0.25, 1.75), v2(0.32, 1.78), v2(0.32, 1.9)],
            COAT,
        ),
        2.7,
    );
    banks.push(Bank {
        top: q.clone(),
        high: 1.9,
    });
    let run = Run::new(q, false);
    let posts = stations(&run, 5.4, 0.5);
    balustrade(
        &mut m,
        &run,
        &posts,
        &BalustradeSpec {
            height: 1.0,
            post: 0.7,
            thick: 0.36,
            pitch: 0.27,
            stuff: STAFF,
        },
    );
    for (i, &p) in posts.iter().enumerate() {
        if i % 2 == 1 {
            put(&mut m, &pots, run.at(p).0 + DVec3::Y, i as f64);
        }
    }
    m.bears = true;
    let up = arc(fc, fr + 0.1, 0.0, -PI, 1.6);
    let dn: Vec<(f64, f64)> = up.iter().map(|p| (p.0, -p.1)).collect();
    ground(&mut m, &up, &dn, rim - 0.75, 24, Stuff::Paving, 1.0);
    m.bears = false;
    ground(&mut m, &up, &dn, rim - 0.06, 10, Stuff::Water, 1.0);
    m.bears = true;
    // ---- six rostral columns ----
    let col = rostral(s.rostral);
    let xw = (s.lawn[0] + 5.0, s.back - 4.5);
    let xe = (s.lawn[1] + 6.0, s.back - 7.0);
    let mut at = Vec::new();
    for e in [-1.0, 1.0] {
        at.push((v3(w - 1.6, 0.0, e * (fr + 1.6)), 0.0));
        at.push((v3(xw.0, 0.0, e * (xw.1 + 8.5)), 0.0));
        at.push((v3(xe.0, 0.0, e * xe.1), 0.0));
    }
    repeat(&mut m, &col, &at);
    // ---- bridge before the arch ----
    let b = bridge(2.0 * s.gate, 7.0, s.water, 0.75);
    repeat(&mut m, &b, &[(v3(-arch - 9.0, 0.0, 0.0), FRAC_PI_2)]);
    // ---- pedestal of the Republic ----
    let [ph, pw] = s.republic;
    let mut r = BuildingModel {
        tint: tone::QUAY,
        ..Default::default()
    };
    let f = ph / 35.0;
    for (g, y0, y1) in [
        (1.55, -1.2, 1.2 * f),
        (1.35, 1.2 * f, 2.6 * f),
        (1.18, 2.6 * f, 4.2 * f),
    ] {
        shell_box(
            &mut r,
            v3(-pw * g * 0.5, y0, -pw * g * 0.5),
            v3(pw * g * 0.5, y1, pw * g * 0.5),
            0.14,
            STAFF,
        );
        r.tint = tone::WALL;
    }
    let n = 4;
    let (y0, y1) = (4.2 * f, 30.0 * f);
    for i in 0..n {
        let y = |i: i32| y0 + (y1 - y0) * f64::from(i) / f64::from(n);
        shell_box(
            &mut r,
            v3(-pw * 0.5, y(i) + 0.001, -pw * 0.5),
            v3(pw * 0.5, y(i + 1) - 0.001, pw * 0.5),
            0.12,
            STAFF,
        );
    }
    let hw = pw * 0.5;
    let rest = ph - y1;
    let e = Entab {
        architrave: rest * 0.30,
        frieze: rest * 0.10,
        cornice: rest * 0.60,
        projection: pw * 0.095,
        d: 1.4,
        back: 0.9,
        dentils: true,
        brackets: 0.0,
        crown: Crown::Plain,
        cast: 3.2,
    };
    entab(
        &mut r,
        &[
            v3(-hw, y1, hw),
            v3(hw, y1, hw),
            v3(hw, y1, -hw),
            v3(-hw, y1, -hw),
        ],
        true,
        &e,
    );
    tiles(
        &mut r,
        v3(-hw + 0.3, ph - 0.14, -hw + 0.3),
        v3(hw - 0.3, ph, hw - 0.3),
        v3(1.6, 1.0, 1.6),
        STAFF,
    );
    let c = hw - 0.16;
    crib(
        &mut Works::new(&mut r),
        v3(-c, -1.2, -c),
        v3(c, ph - 0.15, c),
        0.30,
    );
    repeat(&mut m, &r, &[(v3(s.round + 5.5, -s.water, 0.0), 0.0)]);
    // ---- timber behind the plaster ----
    let mut w = Works::new(&mut m);
    bank_frame(&mut w, &banks, 2.4 * (s.half / (155.0 * FT)).max(1.0));
    for (top, dir, width, rise, run) in steps {
        stringers(&mut w, top, dir, width, rise, run);
    }
    for (lo, hi) in cribs {
        crib(&mut w, lo, hi, 0.24);
    }
    steps_frame(
        &mut w,
        v3(fc.0, 0.0, fc.1),
        &rings,
        FRAC_PI_2,
        -s.water - 1.6,
    );
    storeys(&mut m, &[-s.water, 0.0, 4.6, 9.2, 13.8]);
    seal(&mut m);
    Ok(m)
}

/// Retaining wall over a terrace: like the quay, without the rough foot. `s.water` is the drop.
fn wall_back(m: &mut BuildingModel, s: &BasinSpec, pts: &[DVec3], pots: &[(u32, f64)]) -> Bank {
    m.bears = false;
    let h = s.water;
    let p = [
        v2(0.10, 0.0),
        v2(0.10, 0.25),
        v2(0.0, 0.32),
        v2(0.0, h - 0.30),
        v2(0.05, h - 0.28),
        v2(0.05, h - 0.22),
        v2(0.12, h - 0.15),
    ];
    let mut low: Vec<DVec3> = pts.iter().map(|p| *p - DVec3::Y * h).collect();
    rail(m, &low, false, &solid(&p, COAT), 3.4);
    low.clear();
    rail(
        m,
        pts,
        false,
        &solid(&[v2(0.12, -0.148), v2(0.14, -0.13), v2(0.14, 0.0)], 0.45),
        3.4,
    );
    let run = Run::new(pts.to_vec(), false);
    let posts = stations(&run, 5.4, 0.45);
    if posts.len() > 1 {
        balustrade(
            m,
            &run,
            &posts,
            &BalustradeSpec {
                height: 0.95,
                post: 0.66,
                thick: 0.34,
                pitch: 0.25,
                stuff: STAFF,
            },
        );
    }
    for (i, &p) in posts.iter().enumerate() {
        if i % 2 == 0 {
            put(m, pots, run.at(p).0 + DVec3::Y * 0.95, i as f64 * 1.3);
        }
    }
    m.bears = true;
    Bank {
        top: pts.to_vec(),
        high: h,
    }
}

/// Levels at `marks` over the whole plan; every piece goes to the one its middle lies in.
fn storeys(m: &mut BuildingModel, marks: &[f64]) {
    let (lo, hi) = m.bounds().unwrap_or_default();
    m.storeys = marks
        .iter()
        .zip(
            marks[1..]
                .iter()
                .copied()
                .chain([hi.y.max(marks[marks.len() - 1] + 1.0)]),
        )
        .map(|(&y, top)| crate::building_model::Storey {
            outline: vec![
                v2(lo.x, lo.z),
                v2(hi.x, lo.z),
                v2(hi.x, hi.z),
                v2(lo.x, hi.z),
            ],
            holes: vec![],
            elevation: y,
            height: top - y,
        })
        .collect();
    let at: Vec<usize> = m
        .boxes()
        .iter()
        .map(|b| marks.iter().rposition(|y| b.center.y >= *y).unwrap_or(0))
        .collect();
    for (p, k) in m.pieces.iter_mut().zip(at) {
        p.storey = k as u16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn court_basin_has_its_measures() {
        let s = BasinSpec::default();
        let m = grand_basin(&s).unwrap();
        println!(
            "{} pieces, {} shapes, {} triangles",
            m.pieces.len(),
            m.shapes.len(),
            m.triangles(0)
        );
        assert!(m.pieces.len() <= 40_000);
        assert!((2.0 * s.half / FT / 310.0 - 1.0).abs() < 0.02);
        let (lo, hi) = rostral(s.rostral).bounds().unwrap();
        assert!(
            ((hi.y - 2.6 * FT - lo.y) / FT / 42.0 - 1.0).abs() < 0.02,
            "{}",
            hi.y / FT
        );
        crate::demolish::demolishable(&m).unwrap();
        assert_no_loose_pieces("basin", &m, 0.4);
        assert_eq!(m, grand_basin(&s).unwrap());
    }

    #[test]
    fn court_basin_changes_size() {
        let s = BasinSpec::default();
        for k in [0.6, 1.4] {
            let t = BasinSpec {
                half: s.half * k,
                round: s.round * k,
                west: s.west * k,
                lawn: s.lawn.map(|v| v * k),
                back: s.back * k,
                canal: s.canal.map(|v| v * k),
                reach: s.reach * k,
                gate: s.gate * k,
                water: s.water * k,
                lawn_drop: s.lawn_drop * k,
                fountain: s.fountain * k,
                rostral: s.rostral * k,
                republic: s.republic.map(|v| v * k),
                lake: s.lake * k,
            };
            crate::demolish::demolishable(&grand_basin(&t).unwrap()).unwrap();
        }
        assert!(grand_basin(&BasinSpec { half: 1.0, ..s }).is_err());
    }
}
