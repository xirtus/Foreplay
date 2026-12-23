// SPDX-License-Identifier: MPL-2.0
//! The Brooklyn Bridge (`foreplay-polyamour::nyc_brooklyn_bridge`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published sizes (New York City DOT "Brooklyn Bridge"; the bridge company's figures of 1883 as
//! summarised in the Wikipedia article "Brooklyn Bridge"): main span 1,595.5 ft, side spans
//! 930 ft, deck 85 ft wide; towers 278.25 ft above high water, 140 by 59 ft at the water and
//! 136 by 53 ft at the roof course; two pointed openings in each, 33.75 ft wide and 117 ft high,
//! their floor 119.25 ft above the water; clearance 135 ft in the middle; four cables 15.75 in
//! thick; 1,520 suspenders and 400 stays, 138 to 449 ft long; anchorages 129 by 119 ft at the foot
//! and 117 by 104 ft at the top, 89 ft high; the promenade 18 ft over the roadways.
//! The set-backs of the towers and the plan of their buttresses are measured from John A.
//! Roebling's drawing "East River Bridge, Plan of one Tower" (1867, National Archives, public
//! domain). Estimated from photographs: the trusses' members, the promenade round the towers and
//! the arches of the approaches.
//!
//! Frame: the bridge runs along X with the middle of the main span at X = 0, high water is Y = 0.
//! This is a masonry suspension bridge with four cables and stays, so it has its own towers, deck
//! and cable planes; steel bridges with two cables are in `suspension_bridge`.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::{PieceLod, PieceMesh};
use crate::building_trim::{join, lathe, soft_box, tube};
use crate::iron_glass::{IronError, Rolled, bar, part, part_one, put, rivets, within};
use crate::nyc_masonry::*;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI};

/// Colour sets of the pieces.
pub mod tint {
    /// Buff granite and limestone of the towers.
    pub const TOWER: f32 = 2.0;
    /// "Brooklyn Bridge tan" paint.
    pub const PAINT: f32 = 1.0;
    /// Galvanised rope.
    pub const ROPE: f32 = 8.0;
    /// Asphalt, for [`crate::building_model::Stuff::Paving`].
    pub const ASPHALT: f32 = 3.0;
}

/// Sizes in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrooklynSpec {
    pub main_span: f64,
    pub side_span: f64,
    /// Width over the outer trusses.
    pub deck: f64,
    pub tower_height: f64,
    /// Across the bridge and along it, at high water.
    pub tower_foot: DVec2,
    /// Roadway at the towers and in the middle of the span, above high water.
    pub road_tower: f64,
    pub road_middle: f64,
    /// Fall of the roadway along a side span.
    pub side_fall: f64,
    /// Openings of the towers: width and height.
    pub arch: DVec2,
    pub cable: f64,
    /// Saddles above high water, and the sag of the cables.
    pub saddle: f64,
    pub sag: f64,
    /// Distance of the suspenders.
    pub hangers: f64,
    /// Stays on one side of a tower in one cable plane.
    pub stays: u32,
    /// Arches of the approach built at each end.
    pub approach: u32,
}

impl Default for BrooklynSpec {
    fn default() -> Self {
        Self {
            main_span: 1595.5 * FT,
            side_span: 930.0 * FT,
            deck: 85.0 * FT,
            tower_height: 278.25 * FT,
            tower_foot: v2(140.0 * FT, 59.0 * FT),
            road_tower: 119.25 * FT,
            road_middle: 140.0 * FT,
            side_fall: 30.0 * FT,
            arch: v2(33.75 * FT, 117.0 * FT),
            cable: 15.75 * FT / 12.0,
            saddle: 270.0 * FT,
            sag: 128.0 * FT,
            hangers: 7.5 * FT,
            stays: 25,
            approach: 5,
        }
    }
}

/// What came out, to check against published figures.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BrooklynFacts {
    pub suspenders: usize,
    pub stays: usize,
    pub longest_stay: f64,
    /// Lowest steel over the water in the middle of the main span.
    pub clearance: f64,
}

/// Plan of a tower at one level, in metres.
#[derive(Clone, Copy, Debug)]
struct Level {
    /// Half width across and half depth along the bridge, over the buttresses.
    w: f64,
    d: f64,
    /// Set-back of the walls between the buttresses.
    recess: f64,
    /// Grows every face outwards.
    out: f64,
}

/// Half the promenade between the inner trusses, where the inner cables hang.
const INNER: f64 = 2.95;
/// Trusses reach from here under the roadway to here above it.
const TRUSS: [f64; 2] = [-1.25, 5.0];
const WALK: f64 = 4.0;

impl BrooklynSpec {
    fn k(&self) -> f64 {
        self.tower_height / (278.25 * FT)
    }
    fn check(&self) -> Result<(), IronError> {
        let k = self.k();
        within("tower height", self.tower_height, 40.0, 200.0)?;
        within(
            "main span",
            self.main_span,
            self.tower_height * 2.0,
            self.tower_height * 14.0,
        )?;
        within(
            "side span",
            self.side_span,
            self.tower_height,
            self.main_span,
        )?;
        within(
            "deck width",
            self.deck,
            2.0 * self.arch.x + 2.0,
            self.tower_foot.x * 0.75,
        )?;
        within("arch width", self.arch.x, 4.0, self.tower_foot.x * 0.3)?;
        within("roadway at the towers", self.road_tower, 20.0 * k, 60.0 * k)?;
        within(
            "roadway in the middle",
            self.road_middle,
            self.road_tower,
            self.saddle - self.sag,
        )?;
        within(
            "arch height",
            self.arch.y,
            10.0 * k,
            self.tower_height - self.road_tower - 8.0 * k,
        )?;
        within(
            "saddle",
            self.saddle,
            self.road_tower + self.arch.y,
            self.tower_height,
        )?;
        within("cable", self.cable, 0.05, 1.5)?;
        within("suspender distance", self.hangers, 1.0, 15.0)?;
        within("side fall", self.side_fall, 0.0, self.road_tower * 0.5)
    }
    pub fn half(&self) -> f64 {
        self.main_span * 0.5 + self.side_span
    }
    /// Top of the roadway at `x`.
    pub fn road(&self, x: f64) -> f64 {
        let (a, t) = (x.abs(), self.main_span * 0.5);
        if a < t {
            self.road_tower + (self.road_middle - self.road_tower) * (1.0 - (a / t).powf(1.6))
        } else {
            self.road_tower - self.side_fall * (a - t) / self.side_span
        }
    }
    /// Middle of a cable at `x`; `side` picks the cable plane: 0 outer, 1 inner.
    pub fn cable_at(&self, x: f64, side: usize) -> DVec2 {
        let (a, t) = (x.abs(), self.main_span * 0.5);
        // the planes lean: wide at the deck, and drawn over the shafts at the towers
        let (deck, top) = if side == 0 {
            (self.deck * 0.5 - 0.1, self.deck * 0.5 + 1.3)
        } else {
            (INNER, 1.5)
        };
        if a <= t {
            let u = (a / t).powi(2);
            v2(self.saddle - self.sag * (1.0 - u), deck + (top - deck) * u)
        } else {
            let l = self.side_span;
            let u = ((a - t) / l).min(1.0);
            let end = self.road(self.half()) - 2.2;
            // the same pull as in the main span
            let f = self.sag * (l / self.main_span).powi(2);
            let y = self.saddle + (end - self.saddle) * u - 4.0 * f * u * (1.0 - u);
            v2(y, top + (deck - top) * (1.0 - (1.0 - u).powi(2)))
        }
    }
    /// Set-backs of a tower from the foot up: height, half width, half depth over the buttresses.
    fn set_backs(&self) -> [[f64; 3]; 11] {
        let k = self.k();
        let (w, d, r) = (
            self.tower_foot.x * 0.5,
            self.tower_foot.y * 0.5,
            self.road_tower,
        );
        let f = k * FT;
        [
            [-6.0 * f, w, d],
            [10.0 * f, w, d],
            [17.0 * f, w - 1.7 * f, d - 1.4 * f],
            [56.0 * f, w - 1.7 * f, d - 1.4 * f],
            [63.0 * f, w - 3.0 * f, d - 2.3 * f],
            [r, w - 3.0 * f, d - 2.3 * f],
            [r + 0.01, w - 4.4 * f, d - 5.0 * f],
            [r + 21.0 * f, w - 4.4 * f, d - 5.0 * f],
            [r + 28.0 * f, w - 5.3 * f, d - 6.0 * f],
            [r + 75.0 * f, w - 5.3 * f, d - 6.0 * f],
            [r + 82.0 * f, w - 6.5 * f, d - 7.0 * f],
        ]
    }
    fn level(&self, y: f64) -> Level {
        let k = self.k();
        let s = self.set_backs();
        let mut p = s[s.len() - 1];
        for q in s.windows(2) {
            if y < q[1][0] {
                let t = ((y - q[0][0]) / (q[1][0] - q[0][0])).clamp(0.0, 1.0);
                p = [
                    y,
                    q[0][1] + (q[1][1] - q[0][1]) * t,
                    q[0][2] + (q[1][2] - q[0][2]) * t,
                ];
                break;
            }
        }
        // mouldings: heights over the roof course and over the roadway
        let f = k * FT;
        let bands = |y: f64, m: &[[f64; 3]]| {
            m.iter()
                .find(|b| y >= b[0] && y < b[1])
                .map_or(0.0, |b| b[2])
        };
        let r = self.road_tower;
        let below = [
            [r - 21.0 * f, r - 19.4 * f, 0.6],
            [r - 14.0 * f, r - 11.4 * f, 0.9],
            [r - 11.4 * f, r - 8.8 * f, 1.8],
            [r - 8.8 * f, r - 6.3 * f, 2.8],
            [r - 6.3 * f, r - 4.2 * f, 4.4],
            [r - 4.2 * f, r + 1.0 * f, 3.3],
            [r + 1.0 * f, r + 2.2 * f, 3.9],
        ];
        let t = self.tower_height;
        let above = [
            [t - 32.0 * f, t - 30.4 * f, 0.7],
            [t - 28.6 * f, t - 27.0 * f, 0.6],
            [t - 20.0 * f, t - 17.2 * f, 0.9],
            [t - 17.2 * f, t - 14.6 * f, 1.8],
            [t - 14.6 * f, t - 12.0 * f, 2.8],
            [t - 12.0 * f, t - 9.6 * f, 4.5],
            [t - 9.6 * f, t - 1.6 * f, 3.0],
            [t - 1.6 * f, t + 1.0, 3.7],
        ];
        let out = f * if y < r + 2.2 * f {
            bands(y, &below)
        } else {
            bands(y, &above)
        };
        Level {
            w: p[1],
            d: p[2],
            recess: f * if y < r { 8.0 } else { 5.0 },
            out,
        }
    }
    /// Middle of an opening across the bridge, and half its width.
    fn opening(&self) -> (f64, f64) {
        let shaft = (self.deck - 2.0 * self.arch.x) * 0.5;
        (shaft + self.arch.x * 0.5, self.arch.x * 0.5)
    }
}

impl BrooklynSpec {
    /// Plan of the outer shaft on the positive side, of the middle shaft, and of the whole tower,
    /// as (along the bridge, across), anticlockwise.
    fn outlines(&self, l: &Level) -> [Vec<DVec2>; 3] {
        let f = self.k() * FT;
        let (c, h) = self.opening();
        let (w, d, dr, o) = (l.w + l.out, l.d + l.out, l.d - l.recess + l.out, l.out);
        // buttress on the outer shaft from q to e, the arm at its side between -b and b
        let (jamb, q, e, b) = (c + h, c + h + 4.0 * f - o, l.w - 8.5 * f + o, 10.0 * f + o);
        let (cj, cq) = (c - h, c - h - 1.75 * f + o);
        let half = |v: Vec<DVec2>| -> Vec<DVec2> {
            v.iter().copied().chain(v.iter().map(|p| -*p)).collect()
        };
        [
            vec![
                v2(-dr, jamb),
                v2(dr, jamb),
                v2(dr, q),
                v2(d, q),
                v2(d, e),
                v2(b, e),
                v2(b, w),
                v2(-b, w),
                v2(-b, e),
                v2(-d, e),
                v2(-d, q),
                v2(-dr, q),
            ],
            half(vec![
                v2(dr, -cj),
                v2(dr, -cq),
                v2(d, -cq),
                v2(d, cq),
                v2(dr, cq),
                v2(dr, cj),
            ]),
            half(vec![
                v2(b, -w),
                v2(b, -e),
                v2(d, -e),
                v2(d, -q),
                v2(dr, -q),
                v2(dr, -cq),
                v2(d, -cq),
                v2(d, cq),
                v2(dr, cq),
                v2(dr, q),
                v2(d, q),
                v2(d, e),
                v2(b, e),
                v2(b, w),
            ]),
        ]
    }

    /// One granite tower at `x`.
    fn tower(&self, m: &mut BuildingModel, mason: &mut Mason, x: f64) {
        let f = self.k() * FT;
        let from = m.pieces.len();
        m.tint = tint::TOWER;
        m.bears = true;
        let bond = Bond {
            length: 6.4 * f,
            depth: 2.6 * f,
            joint: 0.02,
            edge: 0.05,
            stuff: Stuff::Granite,
        };
        let smooth = Bond {
            edge: 0.02,
            joint: 0.012,
            length: 8.0 * f,
            ..bond
        };
        let (r, t) = (self.road_tower, self.tower_height);
        let (c, h) = self.opening();
        let arch = Pointed {
            half: h,
            rise: 39.0 * f * self.arch.y / (117.0 * f),
        };
        let spring = r + self.arch.y - arch.rise;
        let ring = 3.9 * f;
        // the levels where courses must break
        let mut marks: Vec<f64> = self.set_backs().iter().map(|s| s[0]).collect();
        marks.extend([-21.0, -19.4, -14.0, -11.4, -8.8, -6.3, -4.2, 1.0, 2.2].map(|v| r + v * f));
        marks.extend(
            [
                32.0, 30.4, 28.6, 27.0, 20.0, 17.2, 14.6, 12.0, 9.6, 1.6, 0.0,
            ]
            .map(|v| t - v * f),
        );
        marks.extend([spring, spring - 1.6 * f, spring - 5.2 * f]);
        marks.sort_by(f64::total_cmp);
        marks.dedup_by(|a, b| *a - *b < 0.05);
        let mut k = 0;
        for w in marks.windows(2) {
            for y in levels(w[0], w[1], 2.45 * f) {
                let mid = (y[0] + y[1]) * 0.5;
                let l = self.level(mid);
                let bond = if l.out > 0.0 { smooth } else { bond };
                let o = self.outlines(&l);
                k += 1;
                if mid < r || mid > spring + arch.crown(ring) {
                    mason.course(m, &o[2], y, k, &bond, &|_| vec![]);
                } else if mid < spring {
                    // imposts stand out under the arches
                    let imp = if mid > spring - 5.2 * f {
                        if mid > spring - 1.6 * f {
                            0.9 * f
                        } else {
                            0.45 * f
                        }
                    } else {
                        0.0
                    };
                    let mut o = o;
                    if imp > 0.0 {
                        for i in [0, 1] {
                            o[0][i].y -= imp;
                            o[0][i].x += imp * o[0][i].x.signum();
                        }
                        for i in [2, 11] {
                            o[0][i].x += imp * o[0][i].x.signum();
                        }
                        for i in [0, 1, 4, 5, 6, 7, 10, 11] {
                            let p = o[1][i];
                            o[1][i].x += imp * p.x.signum();
                            if [0, 5, 6, 11].contains(&i) {
                                o[1][i].y += imp * p.y.signum();
                            }
                        }
                    }
                    let other: Vec<DVec2> = o[0].iter().map(|p| -*p).collect();
                    mason.course(m, &o[0], y, k, &bond, &|_| vec![]);
                    mason.course(m, &other, y, k, &bond, &|_| vec![]);
                    mason.course(m, &o[1], y, k, &bond, &|_| vec![]);
                } else {
                    let hw = y.map(|v| arch.half_at((v - spring).max(0.0), ring - 0.05));
                    mason.course(m, &o[2], y, k, &bond, &|e| {
                        // the walls between the buttresses: from q to cq on each side
                        if ![4, 8, 18, 22].contains(&e) {
                            return vec![];
                        }
                        let (a, b) = (o[2][e], o[2][(e + 1) % 28]);
                        let len = a.distance(b);
                        let centre = c.copysign(a.y + b.y);
                        let u = (centre - a.y).abs();
                        let span = |h: f64| [(u - h).max(0.0), (u + h).min(len)];
                        vec![Cut {
                            low: span(hw[0]),
                            high: span(hw[1]),
                        }]
                    });
                }
            }
        }
        let l = self.level(spring + 1.0);
        for z in [-c, c] {
            arch_through(
                m,
                v3(0.0, spring, z),
                FRAC_PI_2,
                &arch,
                ring,
                15,
                2.0 * (l.d - l.recess) + 0.10,
                3,
                0.05,
                Stuff::Granite,
            );
        }
        // the hearts of the shafts
        m.tint = 0.0;
        let depth = bond.depth + 0.05;
        let heart = |m: &mut BuildingModel, y: [f64; 2], z: [f64; 2], d: f64| {
            for v in levels(y[0], y[1], 9.0) {
                m.block(
                    v3(-d + depth, v[0], z[0] + depth),
                    v3(d - depth, v[1] - 0.004, z[1] - depth),
                    0.02,
                    Stuff::Concrete,
                );
            }
        };
        let lo = self.level(r - 1.0);
        heart(
            m,
            [-6.0 * f, r - 0.05],
            [-(lo.w - 8.5 * f), lo.w - 8.5 * f],
            lo.d - lo.recess,
        );
        let hi = self.level(t - 25.0 * f);
        let e = hi.w - 8.5 * f;
        heart(
            m,
            [r + 0.5, spring + arch.crown(ring) + 0.4],
            [c + h, e],
            hi.d - hi.recess,
        );
        heart(
            m,
            [r + 0.5, spring + arch.crown(ring) + 0.4],
            [-e, -c - h],
            hi.d - hi.recess,
        );
        heart(
            m,
            [spring + arch.crown(ring) + 0.45, t - 6.0 * f],
            [-e, e],
            hi.d - hi.recess,
        );
        // roof slabs, saddles under housings
        m.tint = tint::TOWER;
        let roof = t - 9.6 * f;
        let n = 6;
        for i in 0..n {
            let z = |i: i32| (2.0 * f64::from(i) / f64::from(n) - 1.0) * (e + 1.5 * f);
            m.block(
                v3(-hi.d + 0.6, roof - 0.5, z(i) + 0.006),
                v3(hi.d - 0.6, roof, z(i + 1) - 0.006),
                0.02,
                Stuff::Granite,
            );
        }
        m.tint = 0.0;
        flagstaff(m, v3(0.0, roof, 0.0), 16.0 * self.k(), v2(5.8, 3.05), 0.6);
        for p in &mut m.pieces[from..] {
            p.m[0][3] += x as f32;
        }
    }
}

/// Bar between two points as a slim box, cheap enough to have thousands.
fn stick(m: &mut PieceMesh, a: DVec3, b: DVec3, w: f64, h: f64) {
    let d = (b - a).normalize_or(DVec3::X);
    let side = d
        .cross(if d.y.abs() > 0.9 { DVec3::X } else { DVec3::Y })
        .normalize();
    let r = DMat3::from_cols(d, side.cross(d), side);
    let l = a.distance(b) * 0.5;
    let mut s = soft_box(v3(-l, -h * 0.5, -w * 0.5), v3(l, h * 0.5, w * 0.5), 0.004);
    for v in &mut s.vertices {
        v.pos = (r * DVec3::from(v.pos.map(f64::from)) + (a + b) * 0.5)
            .as_vec3()
            .to_array();
        v.normal = (r * DVec3::from(v.normal.map(f64::from)))
            .as_vec3()
            .to_array();
    }
    join(m, &s);
}

/// Two panels of a stiffening truss, `l` long, in the XY plane.
fn truss_field(l: f64, level: u32) -> PieceMesh {
    let mut m = PieceMesh::default();
    let [y0, y1] = TRUSS;
    let p = l * 0.5;
    if level < 2 {
        for (y, h) in [(y0, 0.36), (y1, 0.40), (1.15, 0.16)] {
            // chords of two channels with a cover plate
            let up = if y > 3.0 { DVec3::Y } else { -DVec3::Y };
            for z in [-0.13, 0.13] {
                let s = bar(
                    Rolled::Channel(0.09, h, 0.018),
                    v3(0.0, y, z),
                    v3(l, y, z),
                    DVec3::Y,
                );
                join(&mut m, &s);
            }
            join(
                &mut m,
                &soft_box(
                    v3(0.0, y + up.y * h * 0.5 - 0.012, -0.24),
                    v3(l, y + up.y * h * 0.5 + 0.012, 0.24),
                    0.004,
                ),
            );
            if level == 0 {
                for z in [-0.20, 0.20] {
                    let y = y + h * 0.5 * up.y + 0.012 * up.y;
                    rivets(&mut m, v3(0.0, y, z), v3(l, y, z), up, 0.16, 0.017);
                }
            }
        }
    } else {
        for (y, h) in [(y0, 0.36), (y1, 0.40)] {
            stick(&mut m, v3(0.0, y, 0.0), v3(l, y, 0.0), 0.46, h);
        }
    }
    for i in 0..2 {
        let x = p * f64::from(i);
        stick(&mut m, v3(x, y0, 0.0), v3(x, y1, 0.0), 0.24, 0.20);
        for s in [-1.0, 1.0] {
            if level == 2 && s > 0.0 {
                continue;
            }
            let (a, b) = if s > 0.0 { (y0, y1) } else { (y1, y0) };
            stick(
                &mut m,
                v3(x, a, 0.06 * s),
                v3(x + p, b, 0.06 * s),
                0.035,
                0.13,
            );
        }
        if level == 0 {
            for y in [y0 + 0.32, y1 - 0.34] {
                for z in [-0.14, 0.14] {
                    let g = soft_box(
                        v3(x - 0.30, y - 0.28, z - 0.007),
                        v3(x + 0.30, y + 0.28, z + 0.007),
                        0.003,
                    );
                    join(&mut m, &g);
                    for dx in [-0.22, 0.22] {
                        rivets(
                            &mut m,
                            v3(x + dx, y - 0.25, z * 1.05),
                            v3(x + dx, y + 0.25, z * 1.05),
                            v3(0.0, 0.0, z.signum()),
                            0.1,
                            0.016,
                        );
                    }
                }
            }
        }
    }
    m
}

/// Lattice cross beam along Z from `z0` to `z1` with its top at Y = 0.
fn cross_beam(z0: f64, z1: f64, depth: f64, w: f64, level: u32) -> PieceMesh {
    let mut m = PieceMesh::default();
    for y in [-0.05, 0.05 - depth] {
        stick(&mut m, v3(0.0, y, z0), v3(0.0, y, z1), w, 0.10);
    }
    let n = ((z1 - z0) / depth.max(0.3)).round().max(1.0) as usize;
    let at = |i: usize| z0 + (z1 - z0) * i as f64 / n as f64;
    for i in 0..n {
        let (a, b) = if i % 2 == 0 {
            (-0.08, 0.08 - depth)
        } else {
            (0.08 - depth, -0.08)
        };
        if level < 2 {
            stick(&mut m, v3(0.0, a, at(i)), v3(0.0, b, at(i + 1)), 0.09, 0.05);
        }
    }
    if level == 0 {
        rivets(
            &mut m,
            v3(w * 0.36, 0.0, z0),
            v3(w * 0.36, 0.0, z1),
            DVec3::Y,
            0.18,
            0.016,
        );
        rivets(
            &mut m,
            v3(-w * 0.36, 0.0, z0),
            v3(-w * 0.36, 0.0, z1),
            DVec3::Y,
            0.18,
            0.016,
        );
    }
    m
}

fn three(f: impl Fn(u32) -> PieceMesh, px: [f32; 2]) -> Vec<PieceLod> {
    vec![
        PieceLod {
            mesh: f(0),
            min_px: px[0],
        },
        PieceLod {
            mesh: f(1),
            min_px: px[1],
        },
        PieceLod {
            mesh: f(2),
            min_px: 0.0,
        },
    ]
}

impl BrooklynSpec {
    /// Trusses, floor, roadways, promenade and lamps from anchorage to anchorage.
    fn deck_parts(&self, m: &mut BuildingModel) {
        let l = 2.0 * self.hangers;
        let half = self.half();
        let n = (2.0 * half / l).round() as usize;
        let l = 2.0 * half / n as f64;
        let edge = self.deck * 0.5 - 0.25;
        let t = self.main_span * 0.5;
        let paint = Stuff::PaintedSteel;
        let truss = part(
            m,
            three(|k| truss_field(l * 1.0006, k), [240.0, 60.0]),
            paint,
        );
        let floor = part(
            m,
            three(|k| cross_beam(-edge, edge, 0.85, 0.30, k), [500.0, 120.0]),
            paint,
        );
        let over = part(
            m,
            three(|k| cross_beam(INNER, edge, 0.55, 0.34, k), [300.0, 80.0]),
            paint,
        );
        let walk_beam = part_one(m, cross_beam(-INNER, INNER, 0.40, 0.20, 1), paint);
        let road = part_one(
            m,
            soft_box(
                v3(0.0, -0.22, INNER + 0.35),
                v3(l + 0.001, 0.0, edge - 0.35),
                0.004,
            ),
            Stuff::Paving,
        );
        let kerb = part_one(
            m,
            soft_box(v3(0.0, -0.22, 0.0), v3(l, 0.28, 0.22), 0.03),
            paint,
        );
        let stripe = part_one(
            m,
            soft_box(v3(0.0, 0.0, -0.06), v3(2.4, 0.006, 0.06), 0.001),
            Stuff::Stucco,
        );
        let planks = {
            let mut p = PieceMesh::default();
            let c = (l / 0.152).round();
            for i in 0..c as usize {
                let x = l * i as f64 / c;
                join(
                    &mut p,
                    &soft_box(
                        v3(x + 0.003, -0.075, 0.03 - INNER * 0.82),
                        v3(x + l / c - 0.003, 0.0, INNER * 0.82 - 0.03),
                        0.006,
                    ),
                );
            }
            p
        };
        let plain = soft_box(
            v3(0.0, -0.075, -INNER * 0.82),
            v3(l, 0.0, INNER * 0.82),
            0.006,
        );
        let planks = part(
            m,
            vec![
                PieceLod {
                    mesh: planks,
                    min_px: 90.0,
                },
                PieceLod {
                    mesh: plain,
                    min_px: 0.0,
                },
            ],
            Stuff::Timber,
        );
        let rail = {
            let mut p = PieceMesh::default();
            for y in [0.12, 0.45, 0.78, 1.12] {
                join(
                    &mut p,
                    &tube(
                        &[v3(0.0, y, 0.0), v3(l, y, 0.0)],
                        if y > 1.0 { 0.035 } else { 0.018 },
                        6,
                    ),
                );
            }
            for i in 0..2 {
                stick(
                    &mut p,
                    v3(l * 0.5 * f64::from(i), -0.1, 0.0),
                    v3(l * 0.5 * f64::from(i), 1.12, 0.0),
                    0.05,
                    0.05,
                );
            }
            part_one(m, p, paint)
        };
        let lamp = {
            let mut p = lathe(
                &[
                    v2(0.0, 0.0),
                    v2(0.16, 0.0),
                    v2(0.15, 0.25),
                    v2(0.07, 0.4),
                    v2(0.05, 3.6),
                    v2(0.09, 3.7),
                    v2(0.0, 3.8),
                ],
                DVec3::ZERO,
                10,
            );
            for s in [-1.0, 1.0] {
                join(
                    &mut p,
                    &tube(
                        &[
                            v3(0.0, 3.2, 0.0),
                            v3(0.0, 3.55, 0.35 * s),
                            v3(0.0, 3.5, 0.62 * s),
                        ],
                        0.025,
                        6,
                    ),
                );
                join(
                    &mut p,
                    &lathe(
                        &[v2(0.0, 3.40), v2(0.14, 3.42), v2(0.20, 3.5), v2(0.0, 3.56)],
                        v3(0.0, 0.0, 0.62 * s),
                        10,
                    ),
                );
            }
            part_one(m, p, Stuff::CastIron)
        };
        let globe = part_one(
            m,
            lathe(
                &[
                    v2(0.0, -0.17),
                    v2(0.12, -0.12),
                    v2(0.17, 0.0),
                    v2(0.12, 0.12),
                    v2(0.0, 0.17),
                ],
                DVec3::ZERO,
                12,
            ),
            Stuff::Glass,
        );
        let tower = self.level(self.road_tower + 1.0);
        let gate = tower.d + 0.3;
        for i in 0..n {
            let x = -half + l * i as f64;
            let (a, b) = (v3(x, self.road(x), 0.0), v3(x + l, self.road(x + l), 0.0));
            let turn = DMat3::from_rotation_z((b.y - a.y).atan2(l));
            let mid = (x + l * 0.5).abs();
            let near = (mid - t).abs();
            m.tint = tint::PAINT;
            m.bears = true;
            for z in [-edge, -INNER, INNER, edge] {
                put(m, truss, a + v3(0.0, 0.0, z), turn);
            }
            for h in 0..2 {
                let p = a.lerp(b, 0.5 * f64::from(h));
                put(m, floor, p - DVec3::Y * 0.24, turn);
            }
            // beams over the roadways, clear of the tower's stone
            if near > gate - l {
                put(m, over, a + DVec3::Y * TRUSS[1], turn);
                put(
                    m,
                    over,
                    a + DVec3::Y * TRUSS[1],
                    turn * DMat3::from_rotation_y(PI),
                );
            }
            m.bears = false;
            put(m, kerb, a + v3(0.0, 0.0, INNER + 0.32), turn);
            put(m, kerb, a + v3(0.0, 0.0, -INNER - 0.54), turn);
            put(m, kerb, a + v3(0.0, 0.0, edge - 0.55), turn);
            put(m, kerb, a + v3(0.0, 0.0, -edge + 0.33), turn);
            m.tint = tint::ASPHALT;
            for s in [0.0, PI] {
                // the far roadway is the near one turned round
                let r = turn * DMat3::from_rotation_y(s);
                let o = if s > 0.0 { b } else { a };
                m.bears = true;
                put(m, road, o, r);
                m.bears = false;
            }
            m.tint = 0.0;
            if i % 2 == 0 {
                let w = (edge - INNER) / 3.0;
                for z in [INNER + w, INNER + 2.0 * w, -INNER - w, -INNER - 2.0 * w] {
                    put(m, stripe, a + v3(0.0, 0.0, z), turn);
                }
            }
            // the promenade climbs to a balcony round each tower
            let up = |x: f64| WALK + 1.6 * smooth(26.0, 9.0 + l, (x.abs() - t).abs() - gate + 2.0);
            if near > gate + 0.5 * l {
                let (p, q) = (a + DVec3::Y * up(x), b + DVec3::Y * up(x + l));
                let r = DMat3::from_rotation_z((q.y - p.y).atan2(l));
                m.bears = true;
                put(m, planks, p, r);
                m.tint = tint::PAINT;
                put(m, walk_beam, p - DVec3::Y * 0.09, r);
                m.bears = false;
                for z in [-INNER * 0.84, INNER * 0.84] {
                    put(m, rail, p + v3(0.0, 0.0, z), r);
                }
                if i % 6 == 3 {
                    for z in [-INNER, INNER] {
                        m.tint = tint::PAINT;
                        put(m, lamp, a + v3(0.0, TRUSS[1] + 0.2, z), DMat3::IDENTITY);
                        m.tint = 1.0;
                        for s in [-0.62, 0.62] {
                            put(
                                m,
                                globe,
                                a + v3(0.0, TRUSS[1] + 0.2 + 3.28, z + s),
                                DMat3::IDENTITY,
                            );
                        }
                    }
                }
            }
            m.tint = 0.0;
        }
        // balconies round the middle shafts
        let (c, h) = self.opening();
        let (inner, reach) = (c - h, c - h + 2.6);
        for x in [-t, t] {
            let y = self.road_tower + WALK + 1.6;
            let (e, g) = (gate + l * 1.5, tower.d + 0.02);
            m.bears = true;
            for s in [-1.0, 1.0] {
                m.block(
                    v3(x - e, y - 0.12, s * (inner + reach) * 0.5 - 1.28),
                    v3(x + e, y, s * (inner + reach) * 0.5 + 1.28),
                    0.01,
                    Stuff::Timber,
                );
                let (a, b) = if s < 0.0 { (-e, -g) } else { (g, e) };
                m.block(
                    v3(x + a, y - 0.12, -inner + 0.03),
                    v3(x + b, y, inner - 0.03),
                    0.01,
                    Stuff::Timber,
                );
                m.tint = tint::PAINT;
                for b in 0..7 {
                    let bx = x - e + 0.2 + (2.0 * e - 0.4) * f64::from(b) / 6.0;
                    let o = cross_beam(inner + 0.03, reach + 0.15, 0.4, 0.16, 1);
                    let id = part_one(m, o, paint);
                    put(
                        m,
                        id,
                        v3(bx, y - 0.13, 0.0),
                        DMat3::from_rotation_y(if s < 0.0 { PI } else { 0.0 }),
                    );
                }
                m.bears = false;
                let k = (2.0 * e / l).floor();
                for i in 0..k as usize {
                    m.place(
                        rail.shape,
                        v3(x - e + 2.0 * e * (i as f64 + 0.5) / k, y, s * (reach + 0.1))
                            + DVec3::Y * rail.mid.y,
                        DMat3::IDENTITY,
                        v3(2.0 * e / k / l, 1.0, 1.0),
                    );
                }
                m.tint = 0.0;
                m.bears = true;
            }
        }
    }

    /// Four cables with their bands, the suspenders and the stays.
    fn cables(&self, m: &mut BuildingModel, facts: &mut BrooklynFacts) {
        let t = self.main_span * 0.5;
        let half = self.half();
        let r = self.cable * 0.5;
        m.bears = true;
        let unit = |m: &mut BuildingModel, r: f64| {
            let fine = tube(&[DVec3::ZERO, DVec3::Y], r, 7);
            let far = tube(&[DVec3::ZERO, DVec3::Y], r, 3);
            m.shape_lods(
                vec![
                    PieceLod {
                        mesh: fine,
                        min_px: 400.0,
                    },
                    PieceLod {
                        mesh: far,
                        min_px: 0.0,
                    },
                ],
                Stuff::Steel,
            )
        };
        let hanger = unit(m, 0.0222);
        let stay = unit(m, 0.0254);
        let band = part_one(
            m,
            tube(&[v3(-0.09, 0.0, 0.0), v3(0.09, 0.0, 0.0)], r + 0.035, 14),
            Stuff::CastIron,
        );
        let rope = |m: &mut BuildingModel, s: u32, a: DVec3, b: DVec3| {
            let d = b - a;
            let l = d.length();
            let y = d / l;
            let x = y.any_orthonormal_vector();
            m.place(s, a, DMat3::from_cols(x, y, x.cross(y)), v3(1.0, l, 1.0));
        };
        let at = |x: f64, side: usize, s: f64| {
            let c = self.cable_at(x, side);
            v3(x, c.x, c.y * s)
        };
        let gate = self.level(self.road_tower + 1.0).d;
        for (side, s) in [(0, -1.0), (1, -1.0), (1, 1.0), (0, 1.0)] {
            m.tint = tint::ROPE;
            let n = (2.0 * half / (self.hangers * 2.0)).round() as usize;
            for i in 0..n {
                let x = |i: usize| -half + 2.0 * half * i as f64 / n as f64;
                let p = [
                    at(x(i), side, s),
                    at((x(i) + x(i + 1)) * 0.5, side, s),
                    at(x(i + 1), side, s),
                ];
                m.once(tube(&p, r, 14), Stuff::Steel);
            }
            // suspenders, down to the floor beams
            let foot = if side == 0 {
                self.deck * 0.5 - 0.1
            } else {
                INNER
            } * s;
            let count = (half / self.hangers).floor() as i64;
            for i in -count..=count {
                let x = i as f64 * self.hangers;
                let c = at(x, side, s);
                let road = self.road(x) - 0.4;
                let off = (x.abs() - t).abs();
                if off < gate + 1.2 || c.y - r - road < 1.6 {
                    continue;
                }
                rope(m, hanger, v3(x, road, foot), c - DVec3::Y * r);
                facts.suspenders += 1;
                m.tint = tint::PAINT;
                let slope = (at(x + 0.5, side, s) - at(x - 0.5, side, s)).normalize();
                put(m, band, c, DMat3::from_rotation_z(slope.y.asin()));
                m.tint = tint::ROPE;
            }
            // stays fan out from the saddles
            for tower in [-t, t] {
                for dir in [-1.0, 1.0] {
                    for i in 0..self.stays {
                        let l = gate + 5.0 + f64::from(i) * 2.0 * self.hangers * 1.105;
                        let x = tower + dir * l;
                        if x.abs() > half - 4.0 {
                            continue;
                        }
                        let head = at(tower + dir * (gate * 0.75), side, s)
                            - DVec3::Y * (r + 0.05 + 0.045 * f64::from(self.stays - i));
                        let b = v3(x, self.road(x) - 0.4, foot);
                        rope(m, stay, b, head);
                        facts.stays += 1;
                        facts.longest_stay = facts.longest_stay.max(b.distance(head));
                    }
                }
            }
        }
        m.tint = 0.0;
        facts.clearance = self.road(0.0) + TRUSS[0] - 0.2;
    }

    /// Anchorage and the first arches of the approach at one end, built for the +X end.
    fn landward(&self, m: &mut BuildingModel, mason: &mut Mason, sign: f64) {
        let from = m.pieces.len();
        let k = self.k();
        let f = k * FT;
        m.tint = tint::TOWER;
        m.bears = true;
        let x0 = self.half();
        let top = self.road(x0);
        let bond = Bond {
            length: 6.0 * f,
            depth: 2.6 * f,
            joint: 0.02,
            edge: 0.06,
            stuff: Stuff::Granite,
        };
        let trim = Bond {
            length: 7.0 * f,
            joint: 0.012,
            edge: 0.02,
            ..bond
        };
        let ground = 2.2 * k;
        let crown = top - 9.0 * f;
        let plan = |y: f64, out: f64| {
            // 129 by 119 ft at the foot, 117 by 104 ft at the top
            let t = ((y - ground) / (crown - ground)).clamp(0.0, 1.0);
            let (l, w) = ((129.0 - 12.0 * t) * f, (119.0 - 15.0 * t) * f * 0.5);
            rect_plan(
                v2(x0 + 6.0 * f * t - out, -w - out),
                v2(x0 + 6.0 * f * t + l + out, w + out),
            )
        };
        let mut c = 0;
        for y in levels(ground - 1.5, crown, 2.6 * f) {
            c += 1;
            // the batter goes in steps, four courses to each
            let step = ground + (((y[0] - ground) / (10.4 * f)).floor() + 0.5) * 10.4 * f;
            mason.course(m, &plan(step, 0.0), y, c, &bond, &|_| vec![]);
        }
        for (a, b, out) in [
            (0.0, 1.4, 0.7),
            (1.4, 2.8, 1.6),
            (2.8, 4.6, 3.0),
            (4.6, 7.4, 0.9),
        ] {
            c += 1;
            mason.course(
                m,
                &plan(crown, out * f),
                [crown + a * f, crown + b * f],
                c,
                &trim,
                &|_| vec![],
            );
        }
        let p = plan(crown, 0.0);
        let (lo, hi) = (v2(p[0].x, -p[2].y), v2(p[1].x, -p[0].y));
        m.tint = 0.0;
        for y in levels(ground - 1.5, crown + 4.0 * f, 9.0) {
            m.block(
                v3(lo.x + 1.2, y[0], lo.y + 1.2),
                v3(hi.x - 1.2, y[1] - 0.004, hi.y - 1.2),
                0.02,
                Stuff::Concrete,
            );
        }
        // the road over the anchorage and the approach arches
        let w = self.deck * 0.5;
        let bay = 13.4 * k;
        let end = hi.x + bay * f64::from(self.approach);
        let grade = 0.0325;
        let mut x = x0;
        let road = |x: f64| top - (x - x0) * grade;
        while x < end - 0.5 {
            let b = (x + 6.0).min(end);
            let mid = (x + b) * 0.5;
            let turn = DMat3::from_rotation_z(-grade.atan());
            m.tint = tint::ASPHALT;
            for z in [-w * 0.5 - 1.2, w * 0.5 + 1.2] {
                let s = m.shape(
                    soft_box(
                        v3(-(b - x) * 0.501, -0.4, -w * 0.5 + 1.5),
                        v3((b - x) * 0.501, 0.0, w * 0.5 - 1.5),
                        0.01,
                    ),
                    Stuff::Paving,
                );
                m.place(s, v3(mid, road(mid), z), turn, DVec3::ONE);
            }
            m.tint = 0.0;
            // the promenade comes down between low walls to the level of the road
            let y = road(mid) + (WALK * (1.0 - (mid - x0) / (hi.x - x0))).max(0.3);
            let s = m.shape(
                soft_box(
                    v3(-(b - x) * 0.501, -0.3, -INNER + 0.3),
                    v3((b - x) * 0.501, 0.0, INNER - 0.3),
                    0.01,
                ),
                Stuff::Timber,
            );
            let fall = if mid < hi.x {
                -(grade + WALK / (hi.x - x0)).atan()
            } else {
                -grade.atan()
            };
            m.place(s, v3(mid, y, 0.0), DMat3::from_rotation_z(fall), DVec3::ONE);
            m.tint = tint::TOWER;
            for z in [-INNER, INNER] {
                m.block(
                    v3(x, road(b) - 0.4, z - 0.25),
                    v3(b - 0.01, y + 1.0, z + 0.25),
                    0.02,
                    Stuff::Granite,
                );
            }
            x = b;
        }
        // arcade: piers, round arches with wedge stones, blind walls with louvres behind
        let arch = Pointed {
            half: bay * 0.355,
            rise: bay * 0.355,
        };
        let ring = 1.15 * k;
        let thick = 2.6 * f;
        for i in 0..self.approach {
            let a = hi.x + bay * f64::from(i);
            let mid = a + bay * 0.5;
            let deck = road(a + bay) - 0.4;
            let spring = deck - 2.4 * k - ring - arch.rise;
            for side in [-1.0, 1.0] {
                // one bay of wall, laid as the face of a slab
                let z = side * w;
                let plan = if side > 0.0 {
                    rect_plan(v2(a, z - 3.0), v2(a + bay, z))
                } else {
                    rect_plan(v2(a, z), v2(a + bay, z + 3.0))
                };
                let front = if side > 0.0 { 0 } else { 2 };
                for (n, y) in levels(ground - 1.0, spring, 2.6 * f)
                    .into_iter()
                    .chain(levels(spring, deck - 0.9 * k, 2.6 * f))
                    .enumerate()
                {
                    let h = y.map(|v| {
                        if v <= spring + 1e-6 && y[0] < spring - 1e-6 {
                            arch.half
                        } else {
                            arch.half_at((v - spring).max(0.0), ring - 0.04)
                        }
                    });
                    let b = Bond {
                        depth: thick,
                        ..bond
                    };
                    mason.course(m, &plan, y, n, &b, &|e| {
                        if e != front {
                            // ends and back are hidden by the neighbours and the fill
                            return vec![Cut {
                                low: [0.0, bay * 2.0],
                                high: [0.0, bay * 2.0],
                            }];
                        }
                        if h[0] < 0.02 {
                            return vec![];
                        }
                        vec![Cut {
                            low: [bay * 0.5 - h[0], bay * 0.5 + h[0]],
                            high: [bay * 0.5 - h[1], bay * 0.5 + h[1]],
                        }]
                    });
                }
                arch_through(
                    m,
                    v3(mid, spring, z - side * thick * 0.5),
                    if side > 0.0 { 0.0 } else { PI },
                    &arch,
                    ring,
                    9,
                    thick + 0.16,
                    1,
                    0.05,
                    Stuff::Granite,
                );
                // the blind wall, set back, with three louvred lights
                let zb = z - side * (thick + 0.5);
                m.block(
                    v3(a, ground - 1.0, zb.min(zb - side * 0.6)),
                    v3(a + bay - 0.01, deck - 0.5, zb.max(zb - side * 0.6)),
                    0.02,
                    Stuff::Granite,
                );
                for l in 0..3 {
                    let lx = mid + (f64::from(l) - 1.0) * 1.45 * k;
                    let y = spring - 3.4 * k;
                    m.bears = false;
                    m.block(
                        v3(lx - 0.5 * k, y, zb - 0.05),
                        v3(lx + 0.5 * k, y + 2.8 * k, zb + 0.05),
                        0.01,
                        Stuff::Dark,
                    );
                    for s in 0..7 {
                        let sy = y + 2.8 * k * (f64::from(s) + 0.5) / 7.0;
                        m.block(
                            v3(lx - 0.5 * k, sy - 0.05, zb - 0.12),
                            v3(lx + 0.5 * k, sy + 0.05, zb + 0.12),
                            0.01,
                            Stuff::Granite,
                        );
                    }
                    m.bears = true;
                }
                m.block(
                    v3(mid - 2.4 * k, spring - 0.6 * k, zb - 0.22),
                    v3(mid + 2.4 * k, spring - 0.25 * k, zb + 0.22),
                    0.03,
                    Stuff::Granite,
                );
                m.block(
                    v3(mid - 2.4 * k, spring - 3.75 * k, zb - 0.22),
                    v3(mid + 2.4 * k, spring - 3.42 * k, zb + 0.22),
                    0.03,
                    Stuff::Granite,
                );
                // corbels, cornice and parapet
                for c in 0..12 {
                    let cx = a + bay * (f64::from(c) + 0.5) / 12.0;
                    m.block(
                        v3(
                            cx - 0.22 * k,
                            deck - 0.9 * k,
                            (z - side * 0.5).min(z + side * 0.42),
                        ),
                        v3(
                            cx + 0.22 * k,
                            deck - 0.42 * k,
                            (z - side * 0.5).max(z + side * 0.42),
                        ),
                        0.03,
                        Stuff::Granite,
                    );
                }
                for q in 0..5 {
                    let u = |q: i32| a + bay * f64::from(q) / 5.0;
                    let zz = |a: f64, b: f64| {
                        (
                            (z + side * a).min(z + side * b),
                            (z + side * a).max(z + side * b),
                        )
                    };
                    let (z0, z1) = zz(-thick, 0.62);
                    m.block(
                        v3(u(q) + 0.005, deck - 0.42 * k, z0),
                        v3(u(q + 1) - 0.005, deck + 0.1, z1),
                        0.04,
                        Stuff::Granite,
                    );
                    let (z0, z1) = zz(-0.1, 0.32);
                    m.block(
                        v3(u(q) + 0.005, deck + 0.1, z0),
                        v3(u(q + 1) - 0.005, deck + 1.35, z1),
                        0.03,
                        Stuff::Granite,
                    );
                }
            }
        }
        m.tint = 0.0;
        m.block(
            v3(hi.x, ground - 1.5, -w + 2.4),
            v3(end - 0.1, road(end) - 0.9, w - 2.4),
            0.02,
            Stuff::Concrete,
        );
        if sign < 0.0 {
            for p in &mut m.pieces[from..] {
                // half a turn about the vertical
                for r in [0, 2] {
                    for c in &mut p.m[r] {
                        *c = -*c;
                    }
                }
            }
        }
    }
}

fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Builds the bridge with its towers, anchorages and the first arches of the approaches.
pub fn brooklyn_bridge(s: &BrooklynSpec) -> Result<(BuildingModel, BrooklynFacts), IronError> {
    s.check()?;
    let mut m = BuildingModel::default();
    let mut mason = Mason::default();
    let mut facts = BrooklynFacts::default();
    let t = s.main_span * 0.5;
    s.tower(&mut m, &mut mason, -t);
    s.tower(&mut m, &mut mason, t);
    s.deck_parts(&mut m);
    s.cables(&mut m, &mut facts);
    s.landward(&mut m, &mut mason, 1.0);
    s.landward(&mut m, &mut mason, -1.0);
    Ok((m, facts))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_published_sizes() {
        let (m, f) = brooklyn_bridge(&BrooklynSpec::default()).unwrap();
        let near = |what: &str, got: f64, feet: f64| {
            assert!(
                (got / (feet * FT) - 1.0).abs() < 0.02,
                "{what}: {got} against {}",
                feet * FT
            )
        };
        // top of the masonry, 278 ft 3 in over high water (article on the bridge)
        let top = m
            .boxes()
            .iter()
            .zip(&m.pieces)
            .filter(|(_, p)| p.bears && m.shapes[p.shape as usize].stuff == Stuff::Granite)
            .map(|(b, _)| {
                b.center.y
                    + (b.axes[0].y.abs() * b.half.x
                        + b.axes[1].y.abs() * b.half.y
                        + b.axes[2].y.abs() * b.half.z)
            })
            .fold(0.0, f64::max);
        near("towers", top, 278.25);
        // clear height over the river 135 ft, longest stay 449 ft
        near("clearance", f.clearance, 135.0);
        near("longest stay", f.longest_stay, 449.0);
        // 400 stays, 1,520 suspenders in the four cable planes; ours leave out those at the towers
        assert_eq!(f.stays, 400);
        assert!(
            f.suspenders > 1300 && f.suspenders < 1560,
            "{}",
            f.suspenders
        );
        assert!(m.pieces.len() <= 40_000, "{}", m.pieces.len());
    }

    #[test]
    fn other_sizes_build() {
        let d = BrooklynSpec::default();
        for k in [0.6, 1.4] {
            let s = BrooklynSpec {
                main_span: d.main_span * k,
                side_span: d.side_span * k,
                deck: d.deck * k,
                tower_height: d.tower_height * k,
                tower_foot: d.tower_foot * k,
                road_tower: d.road_tower * k,
                road_middle: d.road_middle * k,
                side_fall: d.side_fall * k,
                arch: d.arch * k,
                cable: d.cable * k,
                saddle: d.saddle * k,
                sag: d.sag * k,
                hangers: d.hangers * k,
                ..d
            };
            brooklyn_bridge(&s).unwrap();
        }
        assert!(brooklyn_bridge(&BrooklynSpec { saddle: 10.0, ..d }).is_err());
    }
}
