// SPDX-License-Identifier: MPL-2.0
//! London: the Crystal Palace in Hyde Park, 1851, by Joseph Paxton with Fox, Henderson and Co.
//! (`foreplay-polyamour::city_crystal_palace`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published sizes. Berlyn and Fowler, "The Crystal Palace: its architectural history and
//! constructive marvels" (1851, Project Gutenberg 44192): the main parallelogram 1,848 ft long and
//! 408 ft wide, with a projection 48 ft wide and 936 ft long on the north side (456 ft in all);
//! the central avenue 72 ft wide and 66 ft high; the avenues beside it alternately 24 and 48 ft
//! wide, the nearer ones 43 ft high and the rest 23 ft; the transept 72 ft wide and 108 ft high;
//! hollow cast-iron columns 24 ft apart, 19 ft long in the lower storey and 17 ft in the upper
//! ones, joined by connecting pieces 3 ft long; girders 3 ft deep; galleries 24 ft wide in four
//! lines; roof trusses 24 ft apart carrying Paxton's gutters 8 ft apart, the ridge bars sloping
//! 2.5 to 1; transept ribs 24 ft apart with minor ribs 8 ft apart; walls of 24 ft bays in three
//! 8 ft sections, a boarded plinth 4 ft high under the lower louvres and upper ventilators 3 ft
//! deep; glass in sheets 49 in long. English Wikipedia, "The Crystal Palace": a grid of 24 ft;
//! panes 49 by 10 in; the timber ribs of the transept; the ironwork painted by Owen Jones in blue,
//! red and yellow.
//!
//! Read as a section, the widths give three tiers: 120 ft (the nave and the two gallery avenues
//! beside it) rising to 66 ft, then 264 ft to 43 ft, then the full 408 ft at 23 ft; galleries
//! stand over the 24 ft avenues next to the nave and the next 24 ft avenues out. Estimated: the
//! shapes of the columns, connecting pieces, girders and gutters, the height of the transept's
//! springing (108 ft less the 36 ft radius), and how the roofs sit on the girders.
//!
//! The whole building would be 77 bays and some 200,000 pieces, over the limit of 40,000. The
//! spec therefore asks for the number of bays on each side of the transept; the default, 9, is a
//! faithful section 21 bays (504 ft) long through the middle of the building, closed at both
//! ends by walls like the real east and west ends. Glass is laid as one slab per slope of a ridge
//! and one set of sash bars per slope, not pane by pane.
//!
//! The building runs along X, its middle (the crossing of nave and transept) at the origin;
//! north is -Z; Y = 0 is the floor.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{join, lathe, soft_box, sweep, tube};
use crate::city_street::{v2, v3};
use crate::city_tower_bridge::{FT, levels, obox, xf};
use crate::classical::{ClassicalError, check_size};
use crate::iron_glass::{Part, Rolled, bar, end_screen, part, part_one, put, railing};
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::PI;

/// Owen Jones's colours, as tints of painted ironwork.
const BLUE: f32 = 2.0;
const RED: f32 = 3.0;
const YELLOW: f32 = 4.0;
/// Joinery painted cream.
const CREAM: f32 = 0.0;
/// Bare deal boards.
const DEAL: f32 = 5.0;

/// Sizes in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrystalPalaceSpec {
    /// The grid: 24 ft.
    pub module: f64,
    /// Bays on each side of the transept; 37 gives the whole 1,848 ft.
    pub bays: usize,
    /// Roof heights of the three tiers: 23, 43 and 66 ft.
    pub tiers: [f64; 3],
    /// Height of the transept to the crown of its vault: 108 ft.
    pub transept: f64,
    /// Length of the north projection: 936 ft; 0 leaves it out.
    pub projection: f64,
}

impl Default for CrystalPalaceSpec {
    fn default() -> Self {
        Self {
            module: 24.0 * FT,
            bays: 9,
            tiers: [23.0 * FT, 43.0 * FT, 66.0 * FT],
            transept: 108.0 * FT,
            projection: 936.0 * FT,
        }
    }
}

/// Avenues from the nave outwards: width in modules, tiers, gallery.
const AVENUES: [(f64, usize, bool); 5] = [
    (1.0, 3, true),
    (2.0, 2, false),
    (1.0, 2, true),
    (2.0, 1, false),
    (1.0, 1, false),
];

/// Where things stand, worked out once from the spec.
struct Grid {
    g: f64,
    /// Column lines across, from the nave edge outwards (positive z), with their tiers.
    lines: Vec<(f64, usize)>,
    /// Girder tops of the three tiers, and the top of the extra roof layer over the nave.
    levels: [f64; 4],
    /// Column heights of the tiers, connecting piece, girder depth.
    col: [f64; 3],
    conn: f64,
    deep: f64,
    /// Roof heights of the avenues: nave, then each avenue outwards.
    half_len: f64,
    tx: f64,
    spring: f64,
    radius: f64,
    /// Rise of a ridge over its gutters, and how far the gutters sit over the girder tops.
    ridge: f64,
    over: f64,
}

impl Grid {
    fn new(s: &CrystalPalaceSpec) -> Self {
        let g = s.module;
        let k = g / (24.0 * FT);
        let (col, conn, deep) = (
            [19.0 * FT * k, 17.0 * FT * k, 17.0 * FT * k],
            3.0 * FT * k,
            3.0 * FT * k,
        );
        let l1 = col[0] + conn;
        let l2 = l1 + col[1] + conn;
        let l3 = l2 + col[2] + conn;
        let ridge = 4.0 * FT * k / 2.5;
        // the roofs top out at the published heights: the gutters sit that far over the girders
        let over = s.tiers[0] - l1 - ridge;
        let mut lines = vec![(g * 1.5, 3)];
        let mut z = g * 1.5;
        for (w, t, _) in AVENUES {
            z += w * g;
            lines.push((z, t));
        }
        // the tier of a line is the higher of its two avenues
        let tiers: Vec<usize> = (0..lines.len())
            .map(|i| {
                if i == 0 {
                    3
                } else {
                    AVENUES[i - 1].1.max(AVENUES.get(i).map_or(0, |a| a.1))
                }
            })
            .collect();
        for (l, t) in lines.iter_mut().zip(tiers) {
            l.1 = t;
        }
        let radius = 1.5 * g;
        Self {
            g,
            lines,
            levels: [l1, l2, l3, s.tiers[2] - ridge - over],
            col,
            conn,
            deep,
            half_len: g * (1.5 + s.bays as f64),
            tx: 1.5 * g,
            spring: s.transept - radius,
            radius,
            ridge,
            over,
        }
    }
    /// Roof (girder top) level of an avenue: 0 the nave, 1.. outwards.
    fn roof(&self, a: usize) -> f64 {
        let t = if a == 0 { 3 } else { AVENUES[a - 1].1 };
        if t == 3 {
            self.levels[3]
        } else {
            self.levels[t - 1]
        }
    }
    /// Floor and girder levels of a tier: column foot, connecting piece foot, girder top.
    fn tier(&self, t: usize) -> [f64; 3] {
        let foot = if t == 0 { 0.0 } else { self.levels[t - 1] };
        [foot, foot + self.col[t], self.levels[t]]
    }
    /// Avenues as (z from, z to, avenue index), both sides, nave included.
    fn avenues(&self) -> Vec<(f64, f64, usize)> {
        let mut out = vec![(-self.lines[0].0, self.lines[0].0, 0)];
        for i in 0..AVENUES.len() {
            let (a, b) = (self.lines[i].0, self.lines[i + 1].0);
            out.push((a, b, i + 1));
            out.push((-b, -a, i + 1));
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------
// Cast and wrought iron
// ---------------------------------------------------------------------------------------------

/// Hollow cast column, 8 in across, standing on `y = 0`: a base plate, the shaft with a moulded
/// foot and neck, a flange on top to bolt the connecting piece to.
fn column(h: f64, level: u32) -> PieceMesh {
    let r = 4.0 * 0.0254;
    let sides = [16, 10, 6][level.min(2) as usize];
    let mut m = soft_box(
        v3(-r * 2.4, 0.0, -r * 2.4),
        v3(r * 2.4, 0.05, r * 2.4),
        0.01,
    );
    let mut p = vec![v2(r * 1.6, 0.05), v2(r * 1.6, 0.12)];
    if level < 2 {
        p.extend([v2(r * 1.25, 0.2), v2(r * 1.15, 0.34)]);
    }
    p.extend([v2(r, 0.4), v2(r, h - 0.3)]);
    if level < 2 {
        p.extend([
            v2(r * 1.15, h - 0.24),
            v2(r * 1.15, h - 0.18),
            v2(r * 1.4, h - 0.1),
        ]);
    }
    p.extend([v2(r * 1.6, h - 0.04), v2(r * 1.6, h), v2(0.0, h)]);
    join(&mut m, &lathe(&p, DVec3::ZERO, sides));
    m
}

/// Connecting piece: a cast box `h` high with four faces for the girder ends, flanged top and
/// bottom.
fn connector(h: f64) -> PieceMesh {
    let r = 0.16;
    let mut m = soft_box(v3(-r, 0.0, -r), v3(r, h, r), 0.01);
    for y in [0.0, h - 0.05] {
        join(
            &mut m,
            &soft_box(
                v3(-r - 0.03, y, -r - 0.03),
                v3(r + 0.03, y + 0.05, r + 0.03),
                0.008,
            ),
        );
    }
    m
}

/// Trellis girder along X from 0 to `len`, its top at `y = 0`, `d` deep: flanges, a post at each
/// panel point and diagonals between them, as cast (short) or riveted from bars (long).
fn trellis(len: f64, d: f64, level: u32) -> PieceMesh {
    let w = 0.11;
    let mut m = bar(
        Rolled::Tee(w * 1.6, w, 0.018),
        v3(0.0, 0.0, 0.0),
        v3(len, 0.0, 0.0),
        DVec3::Y,
    );
    join(
        &mut m,
        &bar(
            Rolled::Tee(w * 1.6, w, 0.018),
            v3(0.0, -d, 0.0),
            v3(len, -d, 0.0),
            DVec3::NEG_Y,
        ),
    );
    let n = ((len / d).round() as usize).max(2);
    let step = len / n as f64;
    for i in 0..=n {
        if level == 2 && i % 2 == 1 {
            continue;
        }
        let x = step * i as f64;
        join(
            &mut m,
            &bar(
                Rolled::Flat(0.06, 0.03),
                v3(x, -d + w, 0.0),
                v3(x, -w, 0.0),
                DVec3::Z,
            ),
        );
    }
    if level < 2 {
        for i in 0..n {
            let (a, b) = (step * i as f64, step * (i + 1) as f64);
            let (p, q) = if i % 2 == 0 {
                (v3(a, -d + w, 0.0), v3(b, -w, 0.0))
            } else {
                (v3(a, -w, 0.0), v3(b, -d + w, 0.0))
            };
            join(&mut m, &bar(Rolled::Flat(0.05, 0.025), p, q, DVec3::Z));
        }
    }
    m
}

/// Paxton gutter: a timber trough along X from 0 to `len`, its top at `y = 0`, trussed under by
/// an iron rod over a strut.
fn gutter(len: f64, level: u32) -> PieceMesh {
    let p = [
        v2(-0.09, -0.16),
        v2(0.09, -0.16),
        v2(0.11, 0.0),
        v2(0.07, 0.0),
        v2(0.05, -0.05),
        v2(-0.05, -0.05),
        v2(-0.07, 0.0),
        v2(-0.11, 0.0),
        v2(-0.09, -0.16),
    ];
    let mut m = sweep(&p, &[v3(0.0, 0.0, 0.0), v3(len, 0.0, 0.0)], DVec3::Y, false);
    if level < 2 {
        let sag = -0.16 - len * 0.03;
        join(
            &mut m,
            &tube(
                &[
                    v3(0.05, -0.14, 0.0),
                    v3(len * 0.5, sag, 0.0),
                    v3(len - 0.05, -0.14, 0.0),
                ],
                0.009,
                5,
            ),
        );
        join(
            &mut m,
            &tube(
                &[v3(len * 0.5, -0.16, 0.0), v3(len * 0.5, sag, 0.0)],
                0.014,
                5,
            ),
        );
    }
    m
}

/// One slope of a ridge, `len` along X, rising `rise` over `run` across: the glass as one slab,
/// and the sash bars, every pane width, as a second mesh.
fn slope(len: f64, run: f64, rise: f64) -> (PieceMesh, Vec<PieceMesh>) {
    let up = v3(0.0, rise, run).normalize();
    let l = run.hypot(rise);
    let glass = obox(
        DVec3::ZERO,
        DVec3::X,
        up,
        v3(0.0, 0.0, 0.0),
        v3(len, l, 0.004),
        0.001,
    );
    let pane = 10.0 * 0.0254;
    let bars = |every: usize| {
        let mut b = PieceMesh::default();
        let n = (len / pane).round() as usize;
        for i in (0..=n).step_by(every) {
            let x = len * i as f64 / n as f64;
            join(
                &mut b,
                &obox(
                    v3(x, 0.0, 0.0),
                    DVec3::X,
                    up,
                    v3(-0.012, 0.0, -0.03),
                    v3(0.012, l, 0.006),
                    0.003,
                ),
            );
        }
        b
    };
    (glass, vec![bars(1), bars(4), bars(12)])
}

/// Louvre panel `w` wide and `h` high along X from 0, in the plane `z = 0`: frame and slats.
fn louvre(w: f64, h: f64, level: u32) -> PieceMesh {
    let mut m = soft_box(v3(0.0, 0.0, -0.04), v3(w, 0.06, 0.04), 0.005);
    join(
        &mut m,
        &soft_box(v3(0.0, h - 0.06, -0.04), v3(w, h, 0.04), 0.005),
    );
    if level < 2 {
        let n = (h / 0.15).round().max(2.0) as usize;
        for i in 0..n {
            let y = 0.06 + (h - 0.12) * (i as f64 + 0.5) / n as f64;
            let b = soft_box(v3(0.0, -0.005, -0.06), v3(w, 0.005, 0.06), 0.002);
            join(&mut m, &xf(b, DMat3::from_rotation_x(0.6), v3(0.0, y, 0.0)));
        }
    } else {
        join(
            &mut m,
            &soft_box(v3(0.0, 0.06, -0.02), v3(w, h - 0.06, 0.02), 0.002),
        );
    }
    m
}

/// Thin sheet over four corners (not always in one plane), seen from both sides.
fn sheet(q: [DVec3; 4]) -> PieceMesh {
    use crate::building_pieces::PieceVertex;
    let n = (q[1] - q[0]).cross(q[3] - q[0]).normalize_or(DVec3::Y);
    let mut m = PieceMesh::default();
    for (s, face) in [(1.0, [0u32, 1, 2, 0, 2, 3]), (-1.0, [0, 2, 1, 0, 3, 2])] {
        let b = m.vertices.len() as u32;
        for (i, p) in q.iter().enumerate() {
            m.vertices.push(PieceVertex {
                pos: p.as_vec3().to_array(),
                normal: (n * s).as_vec3().to_array(),
                uv: [(i % 2) as f32, (i / 2) as f32],
                edge: 0.0,
            });
        }
        m.indices.extend(face.map(|i| b + i));
    }
    m
}

/// Shapes used everywhere, made once.
struct Kit {
    cols: Vec<(i64, Part)>,
    conn: Part,
    girders: Vec<(i64, Part)>,
    gutter: Part,
    ridge: Part,
    slopes: [(Part, Part); 2],
    floor: Part,
    louvre: Part,
    /// Width of a wall section, and its glass and sash bars by height.
    sec: f64,
    lights: Vec<(i64, Part, Part)>,
    plinth: Part,
    mullion: Vec<(i64, Part)>,
}

impl Kit {
    fn new(m: &mut BuildingModel, g: &Grid) -> Self {
        let mo = g.g;
        let half = mo / 6.0;
        let (glass, bars) = slope(mo, half, g.ridge);
        let near_g = part_one(m, glass, Stuff::Glass);
        let near_b = part(
            m,
            levels(|l| bars[l as usize].clone(), [260.0, 80.0]),
            Stuff::PaintedWood,
        );
        // the far slope: the near one turned half round
        let (glass, bars) = slope(mo, half, g.ridge);
        let turn = DMat3::from_rotation_y(PI);
        let at = v3(mo, 0.0, 2.0 * half);
        let far_g = part_one(m, xf(glass, turn, at), Stuff::Glass);
        let far_b = part(
            m,
            levels(|l| xf(bars[l as usize].clone(), turn, at), [260.0, 80.0]),
            Stuff::PaintedWood,
        );
        // floor of one module: deal boards 8.7 in wide with a finger's gap
        let mut boards = PieceMesh::default();
        let n = (mo / 0.23).round().max(1.0) as usize;
        let pitch = mo / n as f64;
        for i in 0..n {
            let z = pitch * i as f64;
            join(
                &mut boards,
                &soft_box(
                    v3(0.003, -0.032, z + 0.005),
                    v3(mo - 0.003, 0.0, z + pitch - 0.005),
                    0.003,
                ),
            );
        }
        let sec = mo / 3.0;
        Self {
            cols: vec![],
            conn: part_one(m, connector(g.conn), Stuff::CastIron),
            girders: vec![],
            gutter: part(
                m,
                levels(|l| gutter(mo, l), [140.0, 40.0]),
                Stuff::PaintedWood,
            ),
            ridge: part_one(
                m,
                soft_box(v3(0.0, -0.05, -0.035), v3(mo, 0.03, 0.035), 0.01),
                Stuff::PaintedWood,
            ),
            slopes: [(near_g, near_b), (far_g, far_b)],
            floor: part_one(m, boards, Stuff::Timber),
            louvre: part(
                m,
                levels(|l| louvre(sec - 0.1, 3.0 * FT, l), [120.0, 30.0]),
                Stuff::PaintedWood,
            ),
            sec,
            lights: vec![],
            plinth: part_one(
                m,
                {
                    let mut b = PieceMesh::default();
                    let n = 6;
                    for i in 0..n {
                        let y = 4.0 * FT * i as f64 / n as f64;
                        join(
                            &mut b,
                            &soft_box(
                                v3(0.0, y + 0.004, -0.03),
                                v3(sec - 0.1, y + 4.0 * FT / n as f64, 0.0),
                                0.004,
                            ),
                        );
                    }
                    b
                },
                Stuff::PaintedWood,
            ),
            mullion: vec![],
        }
    }
    fn column(&mut self, m: &mut BuildingModel, h: f64) -> Part {
        let key = (h * 1e3).round() as i64;
        if let Some(c) = self.cols.iter().find(|c| c.0 == key) {
            return c.1;
        }
        let p = part(m, levels(|l| column(h, l), [180.0, 50.0]), Stuff::CastIron);
        self.cols.push((key, p));
        p
    }
    /// Girder along X of length `len`; cast up to 24 ft, wrought trusses longer.
    fn girder(&mut self, m: &mut BuildingModel, len: f64, deep: f64) -> Part {
        let key = (len * 1e3).round() as i64 * 7 + (deep * 1e3).round() as i64;
        if let Some(c) = self.girders.iter().find(|c| c.0 == key) {
            return c.1;
        }
        let stuff = if len > 8.0 {
            Stuff::WroughtIron
        } else {
            Stuff::CastIron
        };
        let p = part(m, levels(|l| trellis(len, deep, l), [220.0, 60.0]), stuff);
        self.girders.push((key, p));
        p
    }
    /// Glass of a wall section `h` high, and its sash bars: panes 49 in by 10 in.
    fn light(&mut self, m: &mut BuildingModel, h: f64) -> (Part, Part) {
        let key = (h * 1e3).round() as i64;
        if let Some(c) = self.lights.iter().find(|c| c.0 == key) {
            return (c.1, c.2);
        }
        let w = self.sec - 0.1;
        let gl = part_one(
            m,
            soft_box(v3(0.0, 0.0, -0.004), v3(w, h, 0.0), 0.001),
            Stuff::Glass,
        );
        let bars = part(
            m,
            levels(
                |l| {
                    let mut bm = soft_box(v3(0.0, 0.0, -0.025), v3(w, 0.05, 0.025), 0.004);
                    if l < 2 {
                        let rows = (h / (49.0 * 0.0254)).round().max(1.0) as usize;
                        for r in 1..rows {
                            let y = h * r as f64 / rows as f64;
                            join(
                                &mut bm,
                                &soft_box(v3(0.0, y - 0.012, -0.02), v3(w, y + 0.012, 0.02), 0.003),
                            );
                        }
                        let n = (w / (10.0 * 0.0254)).round() as usize;
                        for k in (1..n).step_by(if l == 0 { 1 } else { 3 }) {
                            let x = w * k as f64 / n as f64;
                            join(
                                &mut bm,
                                &soft_box(v3(x - 0.01, 0.0, -0.02), v3(x + 0.01, h, 0.02), 0.003),
                            );
                        }
                    }
                    bm
                },
                [200.0, 60.0],
            ),
            Stuff::PaintedWood,
        );
        self.lights.push((key, gl, bars));
        (gl, bars)
    }
    fn mullion(&mut self, m: &mut BuildingModel, h: f64) -> Part {
        let key = (h * 1e3).round() as i64;
        if let Some(c) = self.mullion.iter().find(|c| c.0 == key) {
            return c.1;
        }
        let p = part_one(
            m,
            bar(
                Rolled::Joist(0.09, 0.12, 0.012),
                DVec3::ZERO,
                v3(0.0, h, 0.0),
                DVec3::Z,
            ),
            Stuff::CastIron,
        );
        self.mullion.push((key, p));
        p
    }
}

/// One wall of glazed sections along a line from `a` to `b` (in plan), from `y0` up to the
/// girder over it at `y1`. With `plinth`, a boarded plinth and lower louvres first.
fn wall(m: &mut BuildingModel, kit: &mut Kit, a: DVec3, b: DVec3, y0: f64, y1: f64, plinth: bool) {
    let lv = 3.0 * FT;
    if y1 - y0 < lv + 0.1 {
        return;
    }
    let len = a.distance(b);
    let n = (len / kit.sec).round().max(1.0) as usize;
    let d = (b - a) / n as f64;
    let along = d.normalize();
    let turn = DMat3::from_cols(along, DVec3::Y, along.cross(DVec3::Y));
    for i in 0..=n {
        m.tint = BLUE;
        m.bears = true;
        let mh = kit.mullion(m, y1 - y0);
        put(m, mh, a + d * i as f64 + v3(0.0, y0, 0.0), DMat3::IDENTITY);
        if i == n {
            break;
        }
        let p = a + d * i as f64 + along * 0.05;
        m.bears = false;
        m.tint = CREAM;
        let mut y = y0;
        if plinth {
            put(m, kit.plinth, p + v3(0.0, y, 0.0), turn);
            y += 4.0 * FT;
            put(m, kit.louvre, p + v3(0.0, y, 0.0), turn);
            y += lv;
        }
        let top = y1 - lv;
        if top - y > 0.3 {
            let (gl, bars) = kit.light(m, top - y);
            put(m, gl, p + v3(0.0, y, 0.0), turn);
            put(m, bars, p + v3(0.0, y, 0.0), turn);
        }
        put(m, kit.louvre, p + v3(0.0, top.max(y), 0.0), turn);
    }
}

/// Builds the Crystal Palace, or the section of it that the spec asks for.
pub fn crystal_palace(s: &CrystalPalaceSpec) -> Result<BuildingModel, ClassicalError> {
    check_size("module", s.module, 4.0, 11.0)?;
    let k = s.module / (24.0 * FT);
    check_size("first tier", s.tiers[0], 21.5 * FT * k, 26.0 * FT * k)?;
    check_size(
        "second tier",
        s.tiers[1],
        s.tiers[0] + 17.0 * FT * k,
        s.tiers[0] + 24.0 * FT * k,
    )?;
    check_size(
        "third tier",
        s.tiers[2],
        s.tiers[1] + 20.0 * FT * k,
        s.tiers[1] + 28.0 * FT * k,
    )?;
    check_size(
        "transept",
        s.transept,
        s.tiers[2] + 1.2 * s.module,
        s.tiers[2] + 3.0 * s.module,
    )?;
    if s.bays < 2 || s.bays > 37 {
        return Err(ClassicalError::Count {
            what: "bays on each side of the transept",
            value: s.bays as u32,
            min: 2,
            max: 37,
        });
    }
    let g = Grid::new(s);
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut kit = Kit::new(&mut m, &g);
    let mo = g.g;
    let hl = g.half_len;
    // x of the column rows: outside the transept, every module
    let xs: Vec<f64> = (0..=s.bays)
        .flat_map(|i| [-(g.tx + mo * i as f64), g.tx + mo * i as f64])
        .collect();
    let mut xs_sorted = xs.clone();
    xs_sorted.sort_by(f64::total_cmp);
    let proj = if s.projection > 0.0 {
        (s.projection * 0.5).min(hl)
    } else {
        0.0
    };
    let outer = g.lines[g.lines.len() - 1].0;
    let north = outer + mo * 2.0;
    // column lines, signed, with tiers; the projection's line on the north
    let mut zl: Vec<(f64, usize)> = g
        .lines
        .iter()
        .flat_map(|&(z, t)| [(-z, t), (z, t)])
        .collect();
    if proj > 0.0 {
        zl.push((-north, 1));
    }

    // ---- columns and connecting pieces ----
    for &(z, t) in &zl {
        for &x in &xs {
            if z < -outer - 0.1 && x.abs() > proj + 0.01 {
                continue;
            }
            let transept_side = (x.abs() - g.tx).abs() < 1e-6;
            let tiers = if transept_side { 3 } else { t };
            for tt in 0..tiers {
                let [foot, top, _] = g.tier(tt);
                m.tint = BLUE;
                let c = kit.column(&mut m, top - foot);
                put(&mut m, c, v3(x, foot, z), DMat3::IDENTITY);
                m.tint = YELLOW;
                put(&mut m, kit.conn, v3(x, top, z), DMat3::IDENTITY);
            }
            // a short storey more: on the transept sides up to the springing, over the nave for
            // the roof trusses
            let extra = if transept_side {
                Some(g.spring)
            } else if tiers >= 3 && z.abs() <= g.lines[1].0 + 1e-6 {
                Some(g.levels[3])
            } else {
                None
            };
            if let Some(top) = extra {
                let foot = g.levels[2];
                if top - g.conn - foot > 0.2 {
                    m.tint = BLUE;
                    let c = kit.column(&mut m, top - g.conn - foot);
                    put(&mut m, c, v3(x, foot, z), DMat3::IDENTITY);
                }
                m.tint = YELLOW;
                put(&mut m, kit.conn, v3(x, top - g.conn, z), DMat3::IDENTITY);
            }
        }
    }

    // ---- girders along the column lines (along X) ----
    m.tint = RED;
    let cw = 0.16 + 0.03;
    for &(z, t) in &zl {
        for w in xs_sorted.windows(2) {
            let (a, b) = (w[0], w[1]);
            if a < 0.0 && b > 0.0 {
                continue; // the transept is open
            }
            if z < -outer - 0.1 && (a.abs().max(b.abs()) > proj + 0.01) {
                continue;
            }
            let mut tops: Vec<f64> = (0..t.min(3)).map(|tt| g.tier(tt)[2]).collect();
            if z.abs() <= g.lines[1].0 + 1e-6 {
                tops.push(g.levels[3]);
            }
            for y in tops {
                let gp = kit.girder(&mut m, b - a - 2.0 * cw, g.deep);
                put(&mut m, gp, v3(a + cw, y, z), DMat3::IDENTITY);
            }
        }
    }
    // ---- girders and trusses across the avenues (along Z), at every row of columns ----
    let across = DMat3::from_rotation_y(-PI * 0.5);
    for &(za, zb, ai) in &g.avenues() {
        let roof = g.roof(ai);
        let gallery = ai > 0 && AVENUES[ai - 1].2;
        let tiers = if ai == 0 { 3 } else { AVENUES[ai - 1].1 };
        for &x in &xs {
            let end = (x.abs() - hl).abs() < 1e-6;
            let mut ys = vec![roof];
            if gallery || end {
                for tt in 0..tiers.min(3) {
                    let y = g.tier(tt)[2];
                    if (y - roof).abs() > 0.1 {
                        ys.push(y);
                    }
                }
            }
            for y in ys {
                let gp = kit.girder(&mut m, zb - za - 2.0 * cw, g.deep);
                put(&mut m, gp, v3(x, y, za + cw), across);
            }
        }
    }
    // the north projection's girders across
    if proj > 0.0 {
        for &x in &xs {
            if x.abs() > proj + 0.01 {
                continue;
            }
            let gp = kit.girder(&mut m, north - outer - 2.0 * cw, g.deep);
            put(&mut m, gp, v3(x, g.levels[0], -north + cw), across);
        }
    }

    // ---- ridge-and-furrow roofs ----
    let mut roofs: Vec<(f64, f64, f64, [f64; 2])> = g
        .avenues()
        .into_iter()
        .map(|(a, b, ai)| (a, b, g.roof(ai), [-hl, hl]))
        .collect();
    if proj > 0.0 {
        roofs.push((-north, -outer, g.levels[0], [-proj, proj]));
    }
    let sub = mo / 3.0;
    for (za, zb, y, ex) in roofs {
        let yg = y + g.over;
        let n = ((zb - za) / sub).round() as usize;
        let bays: Vec<f64> = xs_sorted
            .iter()
            .copied()
            .filter(|x| *x >= ex[0] - 0.01 && *x <= ex[1] + 0.01)
            .collect();
        for w in bays.windows(2) {
            if w[0] < 0.0 && w[1] > 0.0 {
                continue;
            }
            for r in 0..n {
                let z = za + sub * r as f64;
                m.bears = false;
                m.tint = CREAM;
                for (gl, bars) in kit.slopes {
                    put(&mut m, gl, v3(w[0], yg, z), DMat3::IDENTITY);
                    put(&mut m, bars, v3(w[0], yg, z), DMat3::IDENTITY);
                }
                put(
                    &mut m,
                    kit.ridge,
                    v3(w[0], yg + g.ridge, z + sub * 0.5),
                    DMat3::IDENTITY,
                );
                m.bears = true;
                put(&mut m, kit.gutter, v3(w[0], yg, z), DMat3::IDENTITY);
            }
            put(&mut m, kit.gutter, v3(w[0], yg, zb), DMat3::IDENTITY);
        }
    }

    // ---- floors: boards on the ground, the galleries ----
    m.bears = false;
    m.tint = DEAL;
    let floor_z: Vec<(f64, f64)> = {
        let mut v = vec![(-outer, outer)];
        if proj > 0.0 {
            v.push((-north, -outer));
        }
        v
    };
    for (i, &(za, zb)) in floor_z.iter().enumerate() {
        let (x0, x1) = if i == 0 { (-hl, hl) } else { (-proj, proj) };
        let nx = ((x1 - x0) / mo).round() as usize;
        let nz = ((zb - za) / mo).round() as usize;
        for a in 0..nx {
            for b in 0..nz {
                if i == 1 && (x0 + mo * (a as f64 + 0.5)).abs() < g.tx {
                    continue;
                }
                put(
                    &mut m,
                    kit.floor,
                    v3(x0 + mo * a as f64, 0.0, za + mo * b as f64),
                    DMat3::IDENTITY,
                );
            }
        }
    }
    m.storeys.push(Storey {
        outline: vec![
            v2(-hl, -outer),
            v2(hl, -outer),
            v2(hl, outer),
            v2(-hl, outer),
        ],
        holes: vec![],
        elevation: 0.0,
        height: g.levels[0],
    });
    for &(za, zb, ai) in &g.avenues() {
        if ai == 0 || !AVENUES[ai - 1].2 {
            continue;
        }
        let y = g.levels[0];
        for w in xs_sorted.windows(2) {
            if w[0] < 0.0 && w[1] > 0.0 {
                continue;
            }
            m.tint = DEAL;
            put(&mut m, kit.floor, v3(w[0], y + 0.035, za), DMat3::IDENTITY);
        }
        // railings on the open sides: towards the nave, and towards a taller avenue
        for (edge, other) in [(za, zb), (zb, za)] {
            let inward = edge.abs() < other.abs();
            if inward {
                m.tint = BLUE;
                for side in [-1.0, 1.0] {
                    let (a, b) = (side * (g.tx + 0.1), side * (hl - 0.1));
                    let zr = edge + (other - edge).signum() * 0.12;
                    railing(
                        &mut m,
                        v3(a.min(b), y + 0.035, zr),
                        v3(a.max(b), y + 0.035, zr),
                        1.05,
                    );
                }
            }
        }
        for side in [-1.0f64, 1.0] {
            let (xa, xb) = (side * g.tx, side * hl);
            let (zlo, zhi) = (-zb.max(za), -zb.min(za));
            m.storeys.push(Storey {
                outline: vec![
                    v2(xa.min(xb), zlo),
                    v2(xa.max(xb), zlo),
                    v2(xa.max(xb), zhi),
                    v2(xa.min(xb), zhi),
                ],
                holes: vec![],
                elevation: y,
                height: g.levels[1] - y,
            });
        }
    }

    // ---- walls: the outer ones of each tier, the ends, the transept's clerestory and ends ----
    for side in [-1.0, 1.0] {
        // long walls of the three tiers, broken by the transept
        for (t, z) in [(0usize, outer), (1, g.lines[3].0), (2, g.lines[1].0)] {
            let zz = side * z;
            if t == 0 && side < 0.0 && proj > 0.0 {
                // the projection's wall instead, and the main wall beyond it
                for e in [-1.0, 1.0] {
                    wall(
                        &mut m,
                        &mut kit,
                        v3(e * g.tx, 0.0, -north),
                        v3(e * proj, 0.0, -north),
                        0.0,
                        g.levels[0] - g.deep,
                        true,
                    );
                    wall(
                        &mut m,
                        &mut kit,
                        v3(e * g.tx, 0.0, -north),
                        v3(e * g.tx, 0.0, -outer),
                        0.0,
                        g.levels[0] - g.deep,
                        true,
                    );
                    if proj < hl - 0.01 {
                        wall(
                            &mut m,
                            &mut kit,
                            v3(e * proj, 0.0, -outer),
                            v3(e * hl, 0.0, -outer),
                            0.0,
                            g.levels[0] - g.deep,
                            true,
                        );
                    }
                }
                continue;
            }
            let y0 = if t == 0 {
                0.0
            } else {
                g.tier(t - 1)[2] + g.over + g.ridge
            };
            let y1 = if t == 2 {
                g.levels[3] - g.deep
            } else {
                g.tier(t)[2] - g.deep
            };
            for e in [-1.0, 1.0] {
                wall(
                    &mut m,
                    &mut kit,
                    v3(e * g.tx, 0.0, zz),
                    v3(e * hl, 0.0, zz),
                    y0,
                    y1,
                    t == 0,
                );
            }
        }
        // ends: each avenue closes with a wall of its own height, tier by tier
        let x = side * hl;
        for &(za, zb, ai) in &g.avenues() {
            let tiers = if ai == 0 { 3 } else { AVENUES[ai - 1].1 };
            for tt in 0..tiers {
                let [foot, _, top] = g.tier(tt);
                let y0 = if tt == 0 { 0.0 } else { foot };
                let y1 = if tt == 2 {
                    g.levels[3] - g.deep
                } else {
                    top - g.deep
                };
                wall(
                    &mut m,
                    &mut kit,
                    v3(x, 0.0, za),
                    v3(x, 0.0, zb),
                    y0 + if tt == 0 { 0.0 } else { 0.05 },
                    y1,
                    tt == 0,
                );
            }
        }
        if proj > 0.0 && (proj - hl).abs() < 0.01 {
            wall(
                &mut m,
                &mut kit,
                v3(x, 0.0, -north),
                v3(x, 0.0, -outer),
                0.0,
                g.levels[0] - g.deep,
                true,
            );
        }
        // clerestory of the transept over each avenue's roof
        let xt = side * g.tx;
        for &(za, zb, ai) in &g.avenues() {
            let y0 = g.roof(ai) + g.over + g.ridge;
            wall(
                &mut m,
                &mut kit,
                v3(xt, 0.0, za),
                v3(xt, 0.0, zb),
                y0,
                g.spring - g.deep,
                false,
            );
        }
        // the transept's end, under the fan
        wall(
            &mut m,
            &mut kit,
            v3(-g.tx, 0.0, side * outer),
            v3(g.tx, 0.0, side * outer),
            0.0,
            g.spring - g.deep,
            true,
        );
    }
    // girders along the transept sides at the springing, and across its ends
    m.tint = RED;
    m.bears = true;
    let zs: Vec<f64> = {
        let mut v: Vec<f64> = g.lines.iter().flat_map(|l| [-l.0, l.0]).collect();
        v.sort_by(f64::total_cmp);
        v
    };
    for side in [-1.0, 1.0] {
        for w in zs.windows(2) {
            let gp = kit.girder(&mut m, w[1] - w[0] - 2.0 * cw, g.deep);
            put(&mut m, gp, v3(side * g.tx, g.spring, w[0] + cw), across);
        }
        for tt in 0..3 {
            let gp = kit.girder(&mut m, 2.0 * g.tx - 2.0 * cw, g.deep);
            put(
                &mut m,
                gp,
                v3(-g.tx + cw, g.tier(tt)[2], side * outer),
                DMat3::IDENTITY,
            );
        }
        let gp = kit.girder(&mut m, 2.0 * g.tx - 2.0 * cw, g.deep);
        put(
            &mut m,
            gp,
            v3(-g.tx + cw, g.spring, side * outer),
            DMat3::IDENTITY,
        );
    }

    // ---- the transept vault: timber ribs, ridge-and-furrow glass over the curve, fan ends ----
    // the ridges of the vault reach the published crown; its ribs stand a ridge lower
    let r = g.radius - g.ridge;
    let segs = 18;
    let arc = |t: f64, rr: f64| v2(-rr * (PI * t).cos(), rr * (PI * t).sin());
    let nstrip = ((2.0 * outer) / sub).round() as usize;
    let strip = 2.0 * outer / nstrip as f64;
    let rib_main = part_one(
        &mut m,
        {
            let path: Vec<DVec3> = (0..=segs * 2)
                .map(|i| arc(i as f64 / (segs * 2) as f64, r).extend(0.0))
                .collect();
            let p = [
                v2(-0.1, -0.5),
                v2(0.1, -0.5),
                v2(0.1, 0.0),
                v2(-0.1, 0.0),
                v2(-0.1, -0.5),
            ];
            sweep(&p, &path, DVec3::Z, false)
        },
        Stuff::PaintedWood,
    );
    let rib_minor = part_one(
        &mut m,
        {
            let path: Vec<DVec3> = (0..=segs * 2)
                .map(|i| arc(i as f64 / (segs * 2) as f64, r).extend(0.0))
                .collect();
            let p = [
                v2(-0.06, -0.28),
                v2(0.06, -0.28),
                v2(0.06, 0.0),
                v2(-0.06, 0.0),
                v2(-0.06, -0.28),
            ];
            sweep(&p, &path, DVec3::Z, false)
        },
        Stuff::PaintedWood,
    );
    // one strip of the vault between two ribs: a curved ridge in the middle, glass falling to the
    // gutters on the ribs, sash bars down the slopes
    let ridge_lift = g.ridge;
    let strip_glass = |half: f64, sign: f64| {
        let mut mesh = PieceMesh::default();
        for i in 0..segs * 2 {
            let (t0, t1) = (
                i as f64 / (segs * 2) as f64,
                (i + 1) as f64 / (segs * 2) as f64,
            );
            let (a, b) = (arc(t0, r), arc(t1, r));
            let (ar, br) = (arc(t0, r + ridge_lift), arc(t1, r + ridge_lift));
            let q = [
                a.extend(0.0),
                b.extend(0.0),
                br.extend(sign * half),
                ar.extend(sign * half),
            ];
            join(&mut mesh, &sheet(q));
        }
        mesh
    };
    let sg = [
        part_one(&mut m, strip_glass(strip * 0.5, 1.0), Stuff::Glass),
        part_one(
            &mut m,
            xf(
                strip_glass(strip * 0.5, 1.0),
                DMat3::from_rotation_y(PI),
                v3(0.0, 0.0, strip),
            ),
            Stuff::Glass,
        ),
    ];
    let sbars = part(
        &mut m,
        levels(
            |l| {
                let mut mesh = PieceMesh::default();
                let n = (PI * r / (10.0 * 0.0254)).round() as usize / [1, 4, 16][l as usize];
                for i in 0..=n {
                    let t = i as f64 / n as f64;
                    let (a, ar) = (arc(t, r), arc(t, r + ridge_lift));
                    join(
                        &mut mesh,
                        &tube(
                            &[a.extend(0.0), ar.extend(strip * 0.5), a.extend(strip)],
                            0.012,
                            3,
                        ),
                    );
                }
                mesh
            },
            [200.0, 60.0],
        ),
        Stuff::PaintedWood,
    );
    let rridge = part_one(
        &mut m,
        {
            let path: Vec<DVec3> = (0..=segs * 2)
                .map(|i| arc(i as f64 / (segs * 2) as f64, r + ridge_lift).extend(0.0))
                .collect();
            tube(&path, 0.04, 5)
        },
        Stuff::PaintedWood,
    );
    // drawn with x across the transept and z along it
    for i in 0..=nstrip {
        let z = -outer + strip * i as f64;
        m.bears = true;
        m.tint = CREAM;
        let rib = if i % 3 == 0 { rib_main } else { rib_minor };
        put(&mut m, rib, v3(0.0, g.spring, z), DMat3::IDENTITY);
        if i == nstrip {
            break;
        }
        m.bears = false;
        for p in sg {
            put(&mut m, p, v3(0.0, g.spring, z), DMat3::IDENTITY);
        }
        put(&mut m, sbars, v3(0.0, g.spring, z), DMat3::IDENTITY);
        put(
            &mut m,
            rridge,
            v3(0.0, g.spring, z + strip * 0.5),
            DMat3::IDENTITY,
        );
    }
    // fan screens closing both ends
    let line: Vec<DVec2> = (0..=24).map(|i| arc(i as f64 / 24.0, r - 0.3)).collect();
    m.bears = false;
    m.tint = CREAM;
    for side in [-1.0, 1.0] {
        end_screen(
            &mut m,
            &line,
            v3(0.0, g.spring, side * (outer - 0.1)),
            DMat3::IDENTITY,
            16,
        );
    }

    // ---- Osler's crystal fountain at the crossing, 27 ft high ----
    let fh = 27.0 * FT * k;
    let basin = [
        v2(0.0, 0.0),
        v2(2.6, 0.0),
        v2(2.7, 0.45),
        v2(2.55, 0.5),
        v2(2.45, 0.12),
        v2(0.0, 0.12),
    ];
    let bid = m.shape(lathe(&basin, DVec3::ZERO, 32), Stuff::Glass);
    m.stand(bid, DVec3::ZERO, 0.0);
    let mut prof = vec![v2(0.0, 0.1), v2(0.35, 0.1), v2(0.2, fh * 0.12)];
    for (i, (r0, y)) in [(1.6, 0.22), (1.05, 0.48), (0.62, 0.7)].iter().enumerate() {
        let yy = fh * y;
        prof.extend([
            v2(0.14 + 0.03 * i as f64, yy - 0.2),
            v2(*r0, yy - 0.05),
            v2(r0 + 0.05, yy),
            v2(0.14, yy + 0.15),
            v2(0.12, yy + fh * 0.1),
        ]);
    }
    prof.extend([v2(0.08, fh * 0.95), v2(0.0, fh)]);
    let fid = m.shape(lathe(&prof, DVec3::ZERO, 24), Stuff::Glass);
    m.stand(fid, DVec3::ZERO, 0.0);
    m.bears = true;
    m.tint = 0.0;
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crystal_palace_has_the_published_sizes() {
        let s = CrystalPalaceSpec::default();
        let m = crystal_palace(&s).unwrap();
        let (lo, hi) = m.bounds().unwrap();
        // Berlyn and Fowler (1851): transept 108 ft high, nave 66 ft, 408 ft plus the 48 ft
        // projection across, a 24 ft grid
        assert!(
            (hi.y - 108.0 * FT).abs() < 108.0 * FT * 0.02,
            "transept {}",
            hi.y / FT
        );
        assert!(
            (hi.z - lo.z - 456.0 * FT).abs() < 456.0 * FT * 0.02,
            "width {}",
            (hi.z - lo.z) / FT
        );
        let len = hi.x - lo.x;
        assert!(
            (len - 21.0 * 24.0 * FT).abs() < 21.0 * 24.0 * FT * 0.02,
            "length {}",
            len / FT
        );
        let g = Grid::new(&s);
        for (t, h) in [(0, 23.0), (1, 43.0)] {
            let top = g.tier(t)[2] + g.over + g.ridge;
            assert!(
                (top - h * FT).abs() < h * FT * 0.02,
                "tier {t}: {}",
                top / FT
            );
        }
        assert!((g.levels[3] + g.over + g.ridge - 66.0 * FT).abs() < 66.0 * FT * 0.02);
        assert!((g.lines[g.lines.len() - 1].0 * 2.0 - 408.0 * FT).abs() < 0.01);
        assert!(m.pieces.len() < 40_000, "{}", m.pieces.len());
    }

    #[test]
    fn crystal_palace_other_sizes_build_and_repeat() {
        for f in [0.6, 1.4] {
            let d = CrystalPalaceSpec::default();
            let s = CrystalPalaceSpec {
                module: d.module * f,
                tiers: d.tiers.map(|t| t * f),
                transept: d.transept * f,
                projection: d.projection * f,
                bays: 4,
            };
            crystal_palace(&s).unwrap();
        }
        let a = crystal_palace(&CrystalPalaceSpec::default()).unwrap();
        let b = crystal_palace(&CrystalPalaceSpec::default()).unwrap();
        assert_eq!(a, b);
        // the whole building is too many pieces
        assert!(
            crystal_palace(&CrystalPalaceSpec {
                bays: 38,
                ..Default::default()
            })
            .is_err()
        );
    }
}
