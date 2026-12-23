// SPDX-License-Identifier: MPL-2.0
//! Roman landmarks built from the pieces of [`crate::roman_arch`] and the classical orders
//! (`foreplay-polyamour::roman_landmarks`).
//!
//! Licensed under `MPL-2.0`.

use crate::building_model::{BuildingModel, Contact, Storey, Stuff};
use crate::building_pieces::PieceMesh;
use crate::classical::{
    ClassicalError, Order, check_count, check_size, lid, plan_solid, run_profile, skin, v2, v3,
};
use crate::classical_column::{
    ColumnShapes, ColumnSpec, column_shapes, pilaster_shapes, stand_column,
};
use crate::classical_run::{
    EntablatureSpec, GableSpec, PedimentSpec, Run, entablature, gable_roof,
    modillion, pediment,
};
use crate::roman_arch::*;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Repeatable number in 0..1 for a place.
fn hash(a: i64, b: i64, c: i64) -> f64 {
    let mut h = (a as u32).wrapping_mul(0x8da6_b343)
        ^ (b as u32).wrapping_mul(0xd816_3841)
        ^ (c as u32).wrapping_mul(0xcb1a_b31f);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    f64::from(h & 0xff_ffff) / 16_777_215.0
}
/// Smooth noise along a line.
fn wave(x: f64, k: i64) -> f64 {
    let (i, f) = (x.floor() as i64, x - x.floor());
    let f = f * f * (3.0 - 2.0 * f);
    hash(i, k, 7) * (1.0 - f) + hash(i + 1, k, 7) * f
}
fn flat(p: DVec3) -> DVec2 {
    v2(p.x, -p.z)
}

/// Notes that each piece of a column stands on the one before it; all have the same turn.
fn stack(m: &mut BuildingModel, ids: &[u32]) {
    for w in ids.windows(2) {
        let (p, q) = (m.pieces[w[0] as usize], m.pieces[w[1] as usize]);
        let (a, b) = (&m.shapes[p.shape as usize], &m.shapes[q.shape as usize]);
        let (lo, hi) = (a.lo.max(b.lo), a.hi.min(b.hi));
        let mid = v3((lo.x + hi.x) * 0.5, b.lo.y, (lo.z + hi.z) * 0.5);
        let at = |r: usize| {
            f64::from(q.m[r][0]) * mid.x + f64::from(q.m[r][1]) * mid.y + f64::from(q.m[r][2]) * mid.z + f64::from(q.m[r][3])
        };
        let point = v3(at(0), at(1), at(2));
        let area = ((hi.x - lo.x) * (hi.z - lo.z)).abs().max(1e-3) * 0.8;
        m.contacts.push(Contact { a: w[0], b: w[1], point, normal: DVec3::Y, area });
    }
}

/// Solid between two outlines of the same count of points, `low` and `high`, both anticlockwise
/// seen from above.
fn frustum(low: &[DVec3], high: &[DVec3]) -> PieceMesh {
    let mut m = skin(&[low.to_vec(), high.to_vec()], true);
    let n = |r: &[DVec3]| (r[1] - r[0]).cross(r[2] - r[0]).normalize_or(DVec3::Y);
    crate::building_trim::join(&mut m, &lid(low, -n(low)));
    crate::building_trim::join(&mut m, &lid(high, n(high)));
    outward(m)
}
/// Block across a cell between two depths, its top at `y1` in front and `y2` behind.
fn wedge(c: &Cell, z: [f64; 2], y0: [f64; 2], y1: [f64; 2]) -> PieceMesh {
    let w = c.width();
    let ring = |y: [f64; 2]| {
        [
            c.at(0.0, y[0], z[0]),
            c.at(w, y[0], z[0]),
            c.at(w, y[1], z[1]),
            c.at(0.0, y[1], z[1]),
        ]
    };
    frustum(&ring(y0), &ring(y1))
}

// ---------------------------------------------------------------------------------------------
// Colosseum

/// What is left of a building.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Whole,
    /// As it stands today.
    Ruin,
}

/// Oval amphitheatre with three storeys of arcades and an attic.
#[derive(Clone, Debug, PartialEq)]
pub struct ColosseumSpec {
    /// Outer half axes along X (east) and Z. North is -Z.
    pub half: DVec2,
    /// Arches round the outside; a multiple of 4.
    pub bays: u32,
    /// Width from the outer face to the arena.
    pub depth: f64,
    pub storeys: [f64; 4],
    /// Width of the arches and their clear heights in the three arcades.
    pub span: f64,
    pub arches: [f64; 3],
    pub column: f64,
    /// Height of the podium wall round the arena and slope of the seats in degrees.
    pub podium: f64,
    pub slope: f64,
    pub cellar: f64,
    pub state: State,
}

impl Default for ColosseumSpec {
    /// Axes 188 m and 156 m, height 48.5 m, 80 arches 4.20 m wide and 7.05 m high below and
    /// 6.45 m above, arena 76 m by 44 m, seats rising at 37 degrees from a podium 3.60 m high
    /// (the-colosseum.net/wp/en/numbers/). The share of each storey in the height, the column
    /// size and the depth of the cellar are estimates.
    fn default() -> Self {
        Self {
            half: v2(94.0, 78.0),
            bays: 80,
            depth: 56.0,
            storeys: [10.5, 11.9, 11.7, 14.4],
            span: 4.2,
            arches: [7.05, 6.45, 6.45],
            column: 0.92,
            podium: 3.6,
            slope: 37.0,
            cellar: 6.0,
            state: State::Ruin,
        }
    }
}

const RING: f64 = 0.74;
const PLINTH: f64 = 1.5;

impl ColosseumSpec {
    pub fn height(&self) -> f64 {
        self.storeys.iter().sum()
    }
    fn check(&self) -> Result<(), ClassicalError> {
        check_size("half length", self.half.x, 30.0, 200.0)?;
        check_size("half width", self.half.y, 30.0, 200.0)?;
        check_count("bays", self.bays, 24, 160)?;
        check_size("arch width", self.span, 1.5, 9.0)?;
        check_size("column diameter", self.column, 0.3, 2.0)?;
        check_size("podium", self.podium, 1.0, 8.0)?;
        check_size("slope of the seats", self.slope, 15.0, 45.0)?;
        check_size("cellar depth", self.cellar, 2.0, 12.0)?;
        // the arena must stay an oval, the rings of walls must fit
        let least = self.half.min_element();
        let tight = (self.half.y * self.half.y / self.half.x)
            .min(self.half.x * self.half.x / self.half.y);
        check_size("depth of the seats", self.depth, 28.0, tight.min(least) - 6.0)?;
        for (i, h) in self.storeys.iter().enumerate() {
            let need = match i {
                0 => self.arches[0] + RING + 1.7,
                3 => 6.0,
                _ => self.arches[i] + RING + PLINTH + 1.7,
            };
            check_size("storey height", *h, need, 40.0)?;
        }
        for a in self.arches {
            check_size("arch height", a, self.span * 0.5 + 1.0, 30.0)?;
        }
        let (a, b) = (self.half.x, self.half.y);
        let round = PI * (3.0 * (a + b) - ((3.0 * a + b) * (a + 3.0 * b)).sqrt());
        check_size(
            "width of a bay",
            round / f64::from(self.bays),
            self.span + 1.2,
            self.span + 8.0,
        )
    }
    /// Bay at which the outer ring ends at the height `y`, at the low and the high end.
    fn ends(&self, y: f64) -> [f64; 2] {
        let n = f64::from(self.bays) / 80.0;
        let h = y / self.height();
        // teeth of one or two courses
        let tooth = |k: i64| 0.34 * hash((y / 1.15).floor() as i64, k, 3);
        let low = 23.6 + 1.7 * h * h + tooth(1);
        let high = 57.0 - 0.9 * h - 2.4 * (h - 0.70).max(0.0) / 0.3 - tooth(2);
        [low * n, high * n]
    }
}

/// Builds the amphitheatre. Bays count anticlockwise seen from above from the south (+Z); the north
/// side, which still stands in the ruin, lies at -Z. The ground is Y = 0.
///
/// Stones of the outer wall stand singly; vaults, seats and cellar walls come in larger panels.
pub fn colosseum(s: &ColosseumSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let cells = ellipse_cells(s.half.x, s.half.y, s.bays);
    let n = cells.len();
    let ruin = s.state == State::Ruin;
    let mut floor = [0.0; 5];
    for i in 0..4 {
        floor[i + 1] = floor[i] + s.storeys[i];
    }
    let outline = |d: f64| -> Vec<DVec2> { cells.iter().map(|c| flat(c.moved(d, 0.0).a)).collect() };
    for i in 0..4 {
        let mut hole = outline(s.depth);
        hole.reverse();
        m.storeys.push(Storey {
            outline: outline(2.4),
            holes: vec![hole],
            elevation: floor[i],
            height: s.storeys[i],
        });
    }
    outer_ring(&mut m, s, &cells, &floor);
    // two steps round the foot
    for c in &cells {
        for k in 0..2 {
            let (e, y) = (1.0 - 0.45 * f64::from(k), -0.30 + 0.15 * f64::from(k));
            m.once(wedge(c, [e, -2.4], [y; 2], [y + 0.15; 2]), Stuff::Travertine);
        }
    }
    let inner = |i: usize, d: f64| cells[i % n].moved(d, 0.0);
    let ring = |span: f64, stones: u32| ArchRing {
        wear: 0.02,
        ..ArchRing::new(span, 0.62, stones)
    };
    for i in 0..n {
        let there = |y: f64| {
            if !ruin {
                return true;
            }
            let [a, b] = s.ends(y);
            i as f64 > a - 0.6 && ((i + 1) as f64) < b + 0.6
        };
        // second ring: the face that shows where the outer one is gone
        for k in 0..3 {
            let covered = there(floor[k] + 5.0);
            let c = inner(i, 7.6).moved(0.0, floor[k]);
            let h = s.storeys[k];
            let w = c.width();
            let span = (s.span * 0.93).min(w - 1.3);
            let up = if k == 0 { 0.0 } else { 0.9 };
            let spec = ArcadeSpec {
                height: h - up,
                spring: s.arches[k] - span * 0.5,
                ring: ring(span, if covered { 9 } else { 11 }),
                thick: 2.1,
                course: if covered { 1.5 } else { 0.95 },
                length: 1.7,
                wear: 0.025,
                impost: 0.36,
                stuff: if k == 1 && hash(i as i64 / 3, 5, 5) > 0.55 { Stuff::Brick } else { Stuff::Travertine },
            };
            m.storey = k as u16;
            let ragged = |q: DVec2| {
                if !ruin || k < 2 || covered {
                    return true;
                }
                let at = i as f64 + q.x / w;
                q.y < 0.6 + 7.5 * (wave(at * 0.45, 11) - 0.28).max(0.0) + 1.1 * hash((at * 2.0) as i64, 4, 4)
            };
            if up > 0.0 {
                wall_bay(&mut m, &c, [0.0, up], 2.1, v2(1.7, 0.9), None, 0.025, Stuff::Travertine, &ragged);
            }
            arcade_bay(&mut m, &c.moved(0.0, up), &spec, &|q| ragged(q + v2(0.0, up)));
            // vaults over both walks
            for (z0, z1, open) in [(-7.6, -2.4, covered), (-14.0, -9.7, k < 2 || covered)] {
                if !open {
                    continue;
                }
                let r = (z1 - z0) * 0.5;
                let base = cells[i].moved(0.0, floor[k]);
                let v = BarrelSpec {
                    along: true,
                    thick: 0.4,
                    panels: [6, 1],
                    coffer: None,
                    stuff: Stuff::Concrete,
                };
                barrel_vault(&mut m, &base, [0.0, base.width()], [z0, z1], h - r - 0.65, &v);
                m.once(wedge(&base, [z1, z0], [h - 0.25; 2], [h; 2]), Stuff::Paving);
            }
            // third ring
            if k < 2 || covered {
                let c = inner(i, 14.0).moved(0.0, floor[k]);
                let span = 3.0f64.min(c.width() - 1.2);
                let spec = ArcadeSpec {
                    height: h,
                    spring: s.arches[k] - 1.6,
                    ring: ring(span, 9),
                    thick: 1.6,
                    course: 1.6,
                    length: 2.2,
                    wear: 0.03,
                    impost: 0.0,
                    stuff: Stuff::Brick,
                };
                arcade_bay(&mut m, &c, &spec, &|_| true);
            }
        }
    }
    m.storey = 0;
    cavea(&mut m, s, &cells, &floor);
    hypogeum(&mut m, s);
    Ok(m)
}

fn outer_ring(m: &mut BuildingModel, s: &ColosseumSpec, cells: &[Cell], floor: &[f64; 5]) {
    let n = cells.len();
    let ruin = s.state == State::Ruin;
    let stone = Stuff::Travertine;
    let thick = 2.4;
    let entab = [2.1, 2.05, 2.0, 2.2];
    let orders = [Order::Tuscan, Order::Ionic, Order::Corinthian, Order::Corinthian];
    let kept = |at: f64, y: f64| {
        let [a, b] = s.ends(y);
        !ruin || (at > a && at < b)
    };
    let brick = |at: f64, y: f64| {
        let k = n as f64 / 80.0;
        let [a, b] = s.ends(y);
        let h = y / s.height();
        ruin && (at <= a && at > (23.0 + 2.0 * h) * k || at >= b && at < (59.6 - 4.4 * h) * k)
    };
    for k in 0..4 {
        m.storey = k as u16;
        let (y0, h) = (floor[k], s.storeys[k]);
        let foot = if k == 0 { 0.0 } else { PLINTH };
        let col = h - entab[k] - foot;
        let spec = ColumnSpec {
            height: Some(col),
            fluted: false,
            ..ColumnSpec::new(orders[k], s.column, stone)
        };
        let shapes = if k < 3 {
            // half columns: the back is pressed flat against the wall
            let first = m.shapes.len();
            let shapes = column_shapes(m, &spec);
            for sh in &mut m.shapes[first..] {
                for l in &mut sh.lods {
                    l.mesh = engaged(std::mem::take(&mut l.mesh), 0.0);
                }
                sh.lo.z = 0.0;
            }
            shapes
        } else {
            pilaster_shapes(m, &spec, s.column, 0.28)
        };
        let pedestal = (k > 0).then(|| {
            let o = v2(s.column * 0.72, 0.0);
            let r = [v2(-o.x, 0.0), v2(o.x, 0.0), v2(o.x, 0.72), v2(-o.x, 0.72)].map(|p| v2(p.x, -p.y));
            let r = [r[3], r[2], r[1], r[0]];
            let p = [
                v2(0.0, 0.0),
                v2(0.0, 0.25),
                v2(-0.07, 0.32),
                v2(-0.07, PLINTH - 0.25),
                v2(0.0, PLINTH - 0.18),
                v2(0.0, PLINTH),
            ];
            m.shape(outward(plan_solid(&r, &p)), stone)
        });
        let corbel = (k == 3).then(|| m.shape(modillion(0.62, 0.75, 0.75), stone));
        for i in 0..n {
            let c = cells[i].moved(0.0, y0);
            let w = c.width();
            let keep = |q: DVec2| kept(i as f64 + q.x / w, y0 + q.y);
            let up = |q: DVec2| keep(q + v2(0.0, foot));
            let whole = kept(i as f64 + 0.5, y0 + h * 0.8) && kept(i as f64 + 0.12, y0 + h * 0.6) && kept(i as f64 + 0.88, y0 + h * 0.6);
            let patch = |q: DVec2| brick(i as f64 + q.x / w, y0 + q.y);
            if k < 3 {
                let a = ArcadeSpec {
                    height: h - entab[k] - foot,
                    spring: s.arches[k] - s.span * 0.5,
                    ring: ArchRing {
                        moulded: true,
                        key: 0.12,
                        wear: 0.012,
                        ..ArchRing::new(s.span, RING, 11)
                    },
                    thick,
                    course: 0.96,
                    length: 1.5,
                    wear: 0.022,
                    impost: 0.40,
                    stuff: stone,
                };
                if foot > 0.0 {
                    wall_bay(m, &c, [0.0, foot], thick, v2(2.3, foot * 0.5), None, 0.022, stone, &keep);
                }
                if whole {
                    arcade_bay(m, &c.moved(0.0, foot), &a, &up);
                } else {
                    // walled up when the broken ends were propped
                    wall_bay(m, &c, [foot, h - entab[k]], thick, v2(1.6, 0.96), None, 0.022, stone, &keep);
                }
            } else {
                let window = i % 2 == 0;
                let hole = [v2(w * 0.5 - 0.8, 3.7), v2(w * 0.5 + 0.8, 6.0)];
                wall_bay(m, &c, [0.0, h - entab[k]], thick * 0.7, v2(1.75, 1.02), window.then_some(hole), 0.022, stone, &keep);
                if let Some(sh) = corbel {
                    m.bears = false;
                    for j in 0..3 {
                        let u = w * (0.25 + 0.25 * f64::from(j));
                        if keep(v2(u, 9.6)) {
                            m.stand(sh, c.at(u, 9.6, 0.0), c.yaw());
                        }
                    }
                    if window && keep(hole[0]) && keep(hole[1]) {
                        // plain frame standing proud
                        for (a, b) in [
                            (v2(-1.02, -0.24), v2(1.02, 0.0)),
                            (v2(-1.02, 2.3), v2(1.02, 2.54)),
                            (v2(-1.02, 0.0), v2(-0.8, 2.3)),
                            (v2(0.8, 0.0), v2(1.02, 2.3)),
                        ] {
                            let o = v2(w * 0.5, 3.7);
                            let (a, b) = (a + o, b + o);
                            let p = [a, v2(b.x, a.y), b, v2(a.x, b.y)];
                            m.once(c.bend(prism(&p, 0.0, 0.10, 0.012)), stone);
                        }
                    }
                    m.bears = true;
                }
            }
            if ruin {
                wall_bay(m, &c, [0.0, h], thick, v2(1.5, 0.55), None, 0.012, Stuff::Brick, &patch);
            }
            // order at the joint to the right
            if kept(i as f64 + 1.02, y0 + h * 0.95) && kept(i as f64 + 0.9, y0 + h * 0.95) && kept(i as f64 + 1.02, y0) && kept(i as f64 + 1.1, y0 + h * 0.5) && kept(i as f64 + 0.9, y0 + h * 0.5) {
                m.bears = false;
                let yaw = c.nb.x.atan2(c.nb.z);
                let mut ids = Vec::new();
                if let Some(p) = pedestal {
                    ids.push(m.stand(p, c.b, yaw));
                }
                ids.extend(stand_column(m, &shapes, c.b + DVec3::Y * foot, yaw, DVec3::ONE));
                stack(m, &ids);
                m.bears = true;
            }
        }
        // entablature over the bays that stand
        let y = y0 + h - entab[k];
        let (pts, closed) = if ruin {
            let [a, b] = s.ends(y + 0.5);
            let [a2, b2] = s.ends(y + 1.6);
            let (a, b) = (a.max(a2).ceil() as usize, b.min(b2).floor() as usize);
            ((a..=b).map(|i| cells[i % n].a + DVec3::Y * y).collect::<Vec<_>>(), false)
        } else {
            (cells.iter().map(|c| c.a + DVec3::Y * y).collect(), true)
        };
        if pts.len() > 1 {
            // the real cornices carry no dentils or brackets, so all four use the plain one
            let e = EntablatureSpec {
                order: Order::Tuscan,
                diameter: s.column,
                tall: entab[k] / (Order::Tuscan.canon().entablature() * s.column),
                face: 0.36,
                back: if k == 3 { thick * 0.7 } else { thick },
                stone: 3.3,
                bearings: Vec::new(),
                triglyphs: Vec::new(),
                crown: true,
                stuff: stone,
            };
            entablature(m, &Run::new(pts, closed), &e);
        }
    }
    m.storey = 0;
}

/// Seats on sloping vaults between radial walls, and the wall round the arena.
fn cavea(m: &mut BuildingModel, s: &ColosseumSpec, cells: &[Cell], floor: &[f64; 5]) {
    let ruin = s.state == State::Ruin;
    let rise = s.slope.to_radians().tan();
    let d1 = s.depth;
    // height of the seats at the distance `d` from the outer face
    let up = |d: f64| s.podium + (d1 - d).max(0.0) * rise * 0.92;
    let tread = 0.80;
    let top = 16.0;
    let gaps = [d1 - 3.2, d1 - 3.2 - (d1 - 19.0) * 0.38, 16.0];
    for (i, c0) in cells.iter().enumerate() {
        let k = i as i64;
        // podium wall, facing the arena
        let c = c0.moved(d1, -s.cellar).back();
        wall_bay(m, &c, [0.0, s.cellar + s.podium - 0.3], 1.2, v2(2.2, 0.9), None, 0.02, Stuff::Brick, &|_| true);
        let c = c0.moved(d1, 0.0);
        m.once(wedge(&c, [3.2, -0.12], [s.podium - 0.3; 2], [s.podium; 2]), Stuff::Travertine);
        // radial walls under the seats
        let steps = ((d1 - 1.2 - top) / 3.0).round().max(1.0);
        let gone = |d: f64| {
            if !ruin {
                return 0.0;
            }
            let x = i as f64;
            let north = ((x / cells.len() as f64 - 0.5).abs() * 5.0).min(1.0);
            let far = ((d1 - d) / (d1 - top)).clamp(0.0, 1.0);
            // more is lost higher up and on the south side
            (far * (0.5 + 0.9 * north) * (0.25 + 1.0 * wave(x * 0.6 + d * 0.08, 21)) - 0.16).max(0.0)
        };
        for j in 0..steps as usize {
            let (a, b) = (
                top + (d1 - 1.2 - top) * j as f64 / steps,
                top + (d1 - 1.2 - top) * (j + 1) as f64 / steps,
            );
            let mid = (a + b) * 0.5;
            let lost = gone(mid) * 9.0;
            let (ya, yb) = ((up(a) - 1.0 - lost).max(1.2), (up(b) - 1.0 - lost).max(1.2));
            // half a wall on each side of the joint
            for q in [c0.part(0.0, 0.10), c0.part(0.90, 1.0)] {
                let q = q.moved(b, 0.0);
                m.once(wedge(&q, [b - a, 0.0], [0.0; 2], [ya, yb]), if hash(k, j as i64, 1) > 0.7 { Stuff::Travertine } else { Stuff::Brick });
            }
            if lost < 2.4 {
                // sloping vault that carries the seats
                let q = c0.part(0.0, 1.0).moved(b, 0.0);
                let l = lost * 0.3;
                m.once(wedge(&q, [b - a, 0.0], [up(a) - 1.0 - l, up(b) - 1.0 - l], [up(a) - 0.45 - l, up(b) - 0.45 - l]), Stuff::Concrete);
            }
        }
        // rows of seats
        for g in gaps.windows(2) {
            let rows = ((g[0] - g[1]) / tread).floor() as usize;
            for r in 0..rows {
                let d = g[0] - tread * r as f64;
                let (y, seat) = (up(d), 0.62);
                // stairs down from the walks
                let door = i % 4 == 0 && (3..8).contains(&r);
                if door {
                    continue;
                }
                let lost = gone(d);
                if lost > 0.04 + 0.30 * hash(k, r as i64 / 2, 9) {
                    continue;
                }
                let sag = if ruin { 0.22 * hash(k, r as i64, 2) + lost * 0.6 } else { 0.0 };
                let (t0, t1) = if ruin { (0.16 * hash(k, r as i64, 31), 1.0 - 0.16 * hash(k, r as i64, 32)) } else { (0.0, 1.0) };
                let c = c0.part(t0, t1).moved(d, 0.0);
                m.bears = false;
                m.tint = (hash(k / 5, r as i64 / 6, 3) * 3.0).floor() as f32;
                m.once(wedge(&c, [tread, 0.0], [y - seat - 0.1; 2], [y - sag; 2]), if ruin { Stuff::Concrete } else { Stuff::Marble });
                m.tint = 0.0;
                m.bears = true;
            }
        }
        // wall with doors behind the lower bank, and behind the upper one
        for (d, h, span) in [(gaps[1], 3.4, 1.9), (17.6, 5.2, 2.4)] {
            let c = c0.moved(d - 0.9, up(d) - 0.8).back();
            let w = c.width();
            let lost = gone(d - 1.0);
            if lost > 0.10 || ruin && d < 18.0 && gone(20.0) > 0.10 {
                continue;
            }
            let spec = ArcadeSpec {
                height: h,
                spring: h - 1.0 - span * 0.5,
                ring: ArchRing { wear: 0.015, ..ArchRing::new(span.min(w - 1.0), 0.45, 9) },
                thick: 0.9,
                course: 0.7,
                length: 1.6,
                wear: 0.02,
                impost: 0.0,
                stuff: Stuff::Brick,
            };
            arcade_bay(m, &c, &spec, &|q| q.y < h * (1.35 - 1.7 * lost - 0.5 * hash((k * 3) + (q.x / w * 3.0) as i64, 1, 8)) || !ruin);
        }
        if !ruin {
            // walk and colonnade wall behind the top row
            let c = c0.moved(16.0, up(16.0) - 0.5);
            m.once(wedge(&c, [16.0 - 1.7, 0.0], [-0.4; 2], [0.0; 2]), Stuff::Paving);
        }
    }
    let _ = floor;
}

/// Walls of the cellar under the arena, with a piece of the wooden floor at the east end.
fn hypogeum(m: &mut BuildingModel, s: &ColosseumSpec) {
    let half = s.half - v2(s.depth, s.depth);
    let ruin = s.state == State::Ruin;
    let h = s.cellar;
    let wall = |m: &mut BuildingModel, c: &Cell, k: i64| {
        let w = c.width();
        let span = (w * 0.45).min(1.7);
        let open = k % 3 != 0;
        let low = if ruin { 0.3 + 1.9 * wave(k as f64 * 0.6, 40) } else { 0.35 };
        let y = h - low;
        let stuff = if hash(k, 2, 2) > 0.62 { Stuff::Travertine } else { Stuff::Brick };
        if open && y > span * 0.5 + 2.4 {
            let spec = ArcadeSpec {
                height: y,
                spring: y - span * 0.5 - 1.2,
                ring: ArchRing { wear: 0.012, ..ArchRing::new(span, 0.35, 7) },
                thick: 0.9,
                course: 0.62,
                length: 1.3,
                wear: 0.02,
                impost: 0.0,
                stuff,
            };
            arcade_bay(m, c, &spec, &|q| !ruin || q.y < y - 0.9 * hash(k, (q.x * 1.2) as i64, 6));
        } else {
            wall_bay(m, c, [0.0, y], 0.9, v2(1.3, 0.62), None, 0.02, stuff, &|q| !ruin || q.y < y - 0.9 * hash(k, (q.x * 1.2) as i64, 6));
        }
    };
    let mut k = 0;
    for line in [0.125, 0.30, 0.47, 0.64] {
        for side in [-1.0, 1.0] {
            let z = side * line * half.y;
            let len = (half.x - 2.6) * (1.0 - (z / (half.y - 2.6)).powi(2)).max(0.0).sqrt();
            let n = (2.0 * len / 3.3).round().max(1.0);
            for i in 0..n as usize {
                let x = |i: usize| -len + 2.0 * len * i as f64 / n;
                k += 1;
                wall(m, &Cell::flat(v3(x(i), -h, z + 0.45), v3(x(i + 1), -h, z + 0.45)), k);
            }
        }
    }
    let round = ((half.x + half.y) * PI / 3.6).round() as u32;
    for c in ellipse_cells(half.x - 2.4, half.y - 2.4, round.max(12)) {
        k += 1;
        wall(m, &c.moved(0.0, -h), k);
    }
    // the floor of boards
    m.bears = false;
    let from = if ruin { half.x * 0.56 } else { -half.x };
    let boards = ((half.x - from) / 1.5).round().max(1.0) as usize;
    for i in 0..boards {
        let x0 = from + (half.x - from) * i as f64 / boards as f64;
        let x1 = from + (half.x - from) * (i + 1) as f64 / boards as f64;
        let w = |x: f64| (half.y - 0.1) * (1.0 - (x / half.x).powi(2)).max(0.0).sqrt();
        let (a, b) = (w(x0), w(x1));
        if a.max(b) < 0.3 {
            continue;
        }
        let ring = |y: f64| [v3(x0, y, a), v3(x1, y, b.max(0.05)), v3(x1, y, -b.max(0.05)), v3(x0, y, -a)];
        m.once(frustum(&ring(-0.2), &ring(0.0)), Stuff::Timber);
    }
    m.bears = true;
}

// ---------------------------------------------------------------------------------------------
// Pantheon

/// Domed round hall behind a columned porch. The hall's middle is the origin, its floor Y = 0,
/// the porch looks along +Z.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PantheonSpec {
    /// Clear diameter of the hall, which is also its height.
    pub diameter: f64,
    pub oculus: f64,
    pub wall: f64,
    /// Coffers in a ring and rings of coffers.
    pub coffers: [u32; 2],
    /// Columns in the front row of the porch: 6 or more, even.
    pub front: u32,
    pub column: f64,
    pub column_height: f64,
    /// Distance of the column axes.
    pub pitch: f64,
    /// Ground in front of the porch below the floor.
    pub step: f64,
}

impl Default for PantheonSpec {
    /// Hall 43.3 m across and high, oculus about 9.1 m, wall 6.4 m, five rings of 28 coffers, 16
    /// columns of 11.9 m by 1.5 m (shafts): en.wikipedia.org/wiki/Pantheon,_Rome. Total column
    /// height, spacing and the heights of the inner orders are estimates.
    fn default() -> Self {
        Self {
            diameter: 43.3,
            oculus: 9.1,
            wall: 6.4,
            coffers: [28, 5],
            front: 8,
            column: 1.5,
            column_height: 14.4,
            pitch: 4.52,
            step: 0.55,
        }
    }
}

impl PantheonSpec {
    fn check(&self) -> Result<(), ClassicalError> {
        check_size("diameter of the hall", self.diameter, 20.0, 80.0)?;
        check_size("oculus", self.oculus, 1.0, self.diameter * 0.35)?;
        check_size("wall", self.wall, self.diameter * 0.11, self.diameter * 0.3)?;
        check_count("coffers in a ring", self.coffers[0], 12, 64)?;
        check_count("rings of coffers", self.coffers[1], 1, 9)?;
        check_count("front columns", self.front, 6, 14)?;
        if self.front % 2 == 1 {
            return Err(ClassicalError::Count { what: "front columns (even number)", value: self.front, min: 6, max: 14 });
        }
        check_size("column diameter", self.column, 0.5, 3.0)?;
        check_size("column height", self.column_height, self.column * 7.0, self.column * 13.0)?;
        check_size("column spacing", self.pitch, self.column * 1.9, self.column * 6.0)?;
        check_size("step", self.step, 0.1, 3.0)
    }
    /// Radius of the hall.
    pub fn radius(&self) -> f64 {
        self.diameter * 0.5
    }
    /// Front face of the block between hall and porch, and the axes of the front columns.
    pub fn porch(&self) -> [f64; 2] {
        let a = self.radius() + self.wall + 6.0;
        [a, a + 3.0 * self.pitch + 0.6]
    }
}

fn tinted(m: &mut BuildingModel, t: f32, f: impl FnOnce(&mut BuildingModel)) {
    let old = std::mem::replace(&mut m.tint, t);
    f(m);
    m.tint = old;
}
/// Marble kinds, as tints of [`Stuff::Marble`].
pub mod marble {
    pub const WHITE: f32 = 0.0;
    pub const YELLOW: f32 = 1.0;
    pub const PORPHYRY: f32 = 2.0;
    pub const GREY: f32 = 3.0;
    pub const VEINED: f32 = 4.0;
    pub const AGED: f32 = 5.0;
    pub const PINK: f32 = 6.0;
}

/// Stands a column whose shaft has another colour than base and capital.
fn two_tone(m: &mut BuildingModel, c: &ColumnShapes, at: DVec3, yaw: f64, shaft: f32, ends: f32) -> Vec<u32> {
    let ids = stand_column(m, c, at, yaw, DVec3::ONE);
    for (k, i) in ids.iter().enumerate() {
        m.pieces[*i as usize].tint = if k == 0 || k + 1 == ids.len() { ends } else { shaft };
    }
    stack(m, &ids);
    ids
}
/// Point on a circle: angle 0 is +Z, growing towards +X.
fn polar(r: f64, a: f64, y: f64) -> DVec3 {
    v3(r * a.sin(), y, r * a.cos())
}
/// Moulding along a run in stones.
fn moulding(m: &mut BuildingModel, run: &Run, p: &[DVec2], size: f64, stuff: Stuff) {
    for (a, b) in run.stones(size, &[]) {
        m.once(outward(run_profile(p, &run.frames(a, b), false)), stuff);
    }
}
fn all(_: DVec2) -> bool {
    true
}

pub fn pantheon(s: &PantheonSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let r = s.radius();
    let circle = |r: f64| -> Vec<DVec2> { (0..96).map(|i| flat(polar(r, TAU * f64::from(i) / 96.0, 0.0))).collect() };
    m.storeys.push(Storey { outline: circle(r), holes: vec![], elevation: 0.0, height: s.diameter });
    hall(&mut m, s);
    hall_floor(&mut m, r);
    drum(&mut m, s);
    porch(&mut m, s);
    Ok(m)
}

/// Heights in the hall: top of the columns, top of their entablature.
fn hall_levels(r: f64) -> [f64; 2] {
    [r * 0.49, r * 0.598]
}

fn hall(m: &mut BuildingModel, s: &PantheonSpec) {
    let r = s.radius();
    let [h1, h2] = hall_levels(r);
    let (sectors, per) = (8u32, 15u32);
    let n = sectors * per;
    let k = r / 21.65;
    // seen from the middle
    let cells: Vec<Cell> = ellipse_cells(r, r, n).iter().map(Cell::back).collect();
    let step = TAU / f64::from(n);
    let half = 3.5 * step;
    let marble_ = Stuff::Marble;
    let d = 1.12 * k;
    let column = ColumnSpec { height: Some(h1), ..ColumnSpec::new(Order::Corinthian, d, marble_) };
    let col = column_shapes(m, &column);
    let pil = pilaster_shapes(m, &column, d * 0.92, 0.16 * k);
    let depth = s.wall * 0.66;
    for (i, c) in cells.iter().enumerate() {
        // place in the sector: 0 is the middle of a recess
        let at = (i as i64 + 7).rem_euclid(i64::from(per)) - 7;
        let sector = ((i as i64 + 7) / i64::from(per)).rem_euclid(i64::from(sectors));
        let big = sector == 0 || sector == 4;
        let recess = at.abs() <= 3;
        let face = 0.45;
        if !recess {
            for (y0, y1, t, rows) in [
                (0.0, 0.09, marble::PORPHYRY, 1),
                (0.09, 0.15, marble::WHITE, 1),
                (0.15, 0.60, if at % 2 == 0 { marble::YELLOW } else { marble::VEINED }, 2),
                (0.60, 0.67, marble::WHITE, 1),
                (0.67, 0.93, if at % 2 == 0 { marble::VEINED } else { marble::PORPHYRY }, 1),
                (0.93, 1.0, marble::WHITE, 1),
            ] {
                tinted(m, t, |m| wall_bay(m, c, [y0 * h1, y1 * h1], face, v2(2.0, (y1 - y0) * h1 / f64::from(rows)), None, 0.004, marble_, &all));
            }
            m.once(wedge(&c.moved(face, 0.0), [0.0, -(s.wall - face - 0.85)], [0.0; 2], [h2; 2]), Stuff::Concrete);
        } else if !big {
            // back wall of the recess, its ceiling and floor
            let b = c.moved(depth, 0.0);
            for (y0, y1, t) in [(0.0, 0.15, marble::WHITE), (0.15, 0.62, marble::VEINED), (0.62, 0.68, marble::WHITE), (0.68, 1.0, marble::YELLOW)] {
                tinted(m, t, |m| wall_bay(m, &b, [y0 * h1, y1 * h1], 0.3, v2(2.0, (y1 - y0) * h1), None, 0.004, marble_, &all));
            }
            m.once(wedge(c, [-0.95 * k, -depth], [h1; 2], [h2; 2]), Stuff::Concrete);
            tinted(m, marble::GREY, |m| {
                m.once(wedge(c, [0.0, -depth], [-0.2; 2], [0.0; 2]), marble_);
            });
        }
    }
    let wall_to = |m: &mut BuildingModel, a: f64, y: [f64; 2]| {
        // cheeks of a recess, seen from inside it
        for e in [-1.0, 1.0] {
            let (p, q) = (polar(r, a + e * half, y[0]), polar(r + depth, a + e * half, y[0]));
            let c = if e > 0.0 { Cell::flat(p, q) } else { Cell::flat(q, p) };
            tinted(m, marble::VEINED, |m| wall_bay(m, &c, [0.0, y[1] - y[0]], 0.3, v2(2.2, 3.0), None, 0.004, marble_, &all));
        }
    };
    for q in 0..sectors {
        let a = TAU * f64::from(q) / f64::from(sectors);
        let yaw = a + PI;
        let big = q == 0 || q == 4;
        // pilasters beside the opening
        for e in [-1.0, 1.0] {
            let c = &cells[((q * per) as i64 + (e * 4.0) as i64).rem_euclid(i64::from(n)) as usize];
            two_tone(m, &pil, c.at(c.width() * 0.5, 0.0, 0.0), c.yaw(), marble::YELLOW, marble::WHITE);
        }
        if big {
            wall_to(m, a, [0.0, h2]);
        } else {
            wall_to(m, a, [0.0, h1]);
            for e in [-1.0, 1.0] {
                two_tone(m, &col, polar(r + 0.05 * k, a + e * half * 0.36, 0.0), yaw, if q % 2 == 1 { marble::YELLOW } else { marble::VEINED }, marble::WHITE);
            }
        }
        // small temple front on the pier to the right
        let a = a + PI / f64::from(sectors);
        aedicule(m, polar(r * (PI / 60.0).cos(), a, 0.0), a + PI, k, q % 2 == 0);
    }
    // entablature round the hall, open at the door and the apse
    for (from, to) in [(PI - half, half), (TAU - half, PI + half)] {
        let pts: Vec<DVec3> = (0..=52).map(|i| polar(r, from + (to - from) * f64::from(i) / 52.0, h1)).collect();
        let e = EntablatureSpec {
            order: Order::Corinthian,
            diameter: d,
            tall: (h2 - h1) / (2.5 * d),
            face: d * 0.42,
            back: 0.95 * k,
            stone: 2.3 * k,
            bearings: vec![],
            triglyphs: vec![],
            crown: true,
            stuff: marble_,
        };
        entablature(m, &Run::new(pts, false), &e);
    }
    // apse opposite the door and passage behind the door: arch through the upper zone
    let zone = r - h2;
    for (a, sector) in [(0.0, 0i64), (PI, 4)] {
        let wide = 4.5 * step;
        let (p, q) = (polar(r, a + wide, h2), polar(r, a - wide, h2));
        let c = Cell::flat(p, q);
        let w = c.width();
        let span = 2.0 * r * half.sin();
        let spec = ArcadeSpec {
            height: zone,
            spring: 0.25,
            ring: ArchRing { moulded: true, key: 0.1, wear: 0.006, ..ArchRing::new(span, 0.75 * k, 17) },
            thick: 0.8,
            course: 1.3 * k,
            length: 2.4,
            wear: 0.004,
            impost: 0.0,
            stuff: marble_,
        };
        arcade_bay(m, &c, &spec, &all);
        let coffer = Some(Coffer { steps: 2, rib: 0.13, deep: 0.22, lean: 0.0 });
        let edge = (w - span) * 0.5;
        if sector == 0 {
            // reaches out over the door
            let long = s.wall + 5.2;
            barrel_vault(m, &c, [edge, w - edge], [-long, -0.8], 0.25, &BarrelSpec { along: false, thick: 0.5, panels: [9, 7], coffer, stuff: marble_ });
        } else {
            // half round end under a half dome
            let mid = polar(r * half.cos(), a, 0.0);
            let rad = span * 0.5;
            let shell = |t: f64, y: f64, d: f64| mid + v3(-(rad + d) * (PI * t).cos(), y, -(rad + d) * (PI * t).sin());
            for (y0, y1, t) in [(0.0, 0.1, marble::PORPHYRY), (0.1, 0.55, marble::VEINED), (0.55, 0.6, marble::WHITE), (0.6, 0.92, marble::YELLOW), (0.92, 1.0, marble::WHITE)] {
                let at = |u: f64, v: f64, d: f64| shell(u, (y0 + (y1 - y0) * v) * h2, d);
                tinted(m, t, |m| {
                    vault_web(m, &at, [9, 1], 0.35, None, 3, false, marble_);
                });
            }
            let at = |u: f64, v: f64, d: f64| {
                let e = v * FRAC_PI_2 * 0.999;
                let p = shell(u, 0.0, 0.0) - mid;
                mid + DVec3::Y * (h2 + 0.25) + (p.normalize_or(DVec3::X) * e.cos() + DVec3::Y * e.sin()) * (rad + d)
            };
            tinted(m, marble::YELLOW, |m| {
                vault_web(m, &at, [11, 4], 0.35, coffer, 3, false, Stuff::Concrete);
            });
        }
    }
    // upper zone: panels and blind windows
    for (i, c) in cells.iter().enumerate() {
        let at = (i as i64 + 7).rem_euclid(i64::from(per)) - 7;
        let sector = ((i as i64 + 7) / i64::from(per)).rem_euclid(i64::from(sectors));
        if (sector == 0 || sector == 4) && at.abs() <= 4 {
            continue;
        }
        let c = c.moved(0.0, h2);
        let win = at.rem_euclid(5) == 0;
        for (y0, y1, t) in [
            (0.0, 0.12, marble::VEINED),
            (0.12, 0.70, if win { marble::GREY } else if at.rem_euclid(5) == 1 || at.rem_euclid(5) == 4 { marble::WHITE } else { marble::YELLOW }),
            (0.70, 0.76, marble::WHITE),
            (0.76, 1.0, if at % 2 == 0 { marble::PORPHYRY } else { marble::WHITE }),
        ] {
            let set = if win && y0 == 0.12 { 0.35 } else { 0.0 };
            tinted(m, t, |m| wall_bay(m, &c.moved(set, 0.0), [y0 * zone, y1 * zone], 0.4, v2(2.0, 5.0), None, 0.005, marble_, &all));
        }
        m.once(wedge(&c.moved(0.75, 0.0), [0.0, -(s.wall - 0.75 - 0.85)], [0.0; 2], [zone; 2]), Stuff::Concrete);
        if win {
            // frame with a little gable
            let w = c.width();
            let (y0, y1) = (0.12 * zone, 0.62 * zone);
            m.bears = false;
            for p in [
                vec![v2(-0.12, y0), v2(0.06, y0), v2(0.06, y1), v2(-0.12, y1)],
                vec![v2(w - 0.06, y0), v2(w + 0.12, y0), v2(w + 0.12, y1), v2(w - 0.06, y1)],
                vec![v2(-0.22, y1), v2(w + 0.22, y1), v2(w + 0.22, y1 + 0.28), v2(-0.22, y1 + 0.28)],
                vec![v2(-0.30, y1 + 0.28), v2(w + 0.30, y1 + 0.28), v2(w * 0.5, y1 + 0.80)],
                vec![v2(-0.2, y0 - 0.2), v2(w + 0.2, y0 - 0.2), v2(w + 0.2, y0), v2(-0.2, y0)],
            ] {
                m.once(c.bend(prism(&p, 0.0, 0.17, 0.015)), marble_);
            }
            m.bears = true;
        }
    }
    let pts: Vec<DVec3> = (0..120).map(|i| polar(r, -TAU * f64::from(i) / 120.0, r - 0.95 * k)).collect();
    let mut p = crate::building_trim::cornice_profile(0.62 * k, 0.95 * k);
    p.push(v2(-0.05, 0.95 * k));
    p.insert(0, v2(-0.05, 0.0));
    moulding(m, &Run::new(pts, true), &p, 2.3, marble_);

    // dome: a plain foot, the coffers, a smooth zone up to the opening
    let last = (s.oculus * 0.5 / r).acos();
    let mut rings = vec![0.0, 0.055];
    let n = f64::from(s.coffers[0]);
    let (mut e, mut h) = (0.055, Vec::new());
    for _ in 0..s.coffers[1] {
        let w = TAU / n * f64::cos(e) * 0.93;
        h.push(w);
        e += w;
    }
    let fit = ((last * 0.70 - 0.055) / h.iter().sum::<f64>()).min(1.0);
    for w in h {
        rings.push(rings[rings.len() - 1] + w * fit);
    }
    let from = rings[rings.len() - 1];
    rings.extend((1..=3).map(|i| from + (last - from) * f64::from(i) / 3.0));
    let coffers = (0..rings.len() - 1)
        .map(|i| (i > 0 && i <= s.coffers[1] as usize).then_some(Coffer { steps: 3, rib: 0.105, deep: 0.85 * k * (1.0 - 0.09 * i as f64), lean: 0.075 }))
        .collect();
    let spec = DomeSpec { radius: r, rings, around: s.coffers[0], coffers, thick: [2.2 * k, 1.2 * k], stuff: Stuff::Concrete };
    tinted(m, 3.0, |m| {
        dome(m, DVec3::Y * r, &spec);
    });
    // bronze rim of the opening
    let pts: Vec<DVec3> = (0..84).map(|i| polar(s.oculus * 0.5 + 0.03, -TAU * f64::from(i) / 84.0, r + r * last.sin() - 0.1)).collect();
    moulding(m, &Run::new(pts, true), &[v2(-0.4, 0.0), v2(0.06, 0.0), v2(0.10, 0.10), v2(0.10, 0.9), v2(0.02, 1.25), v2(-0.4, 1.3)], 1.0, Stuff::Bronze);
}

/// Pair of small columns with a gable or a bow in front of a niche.
fn aedicule(m: &mut BuildingModel, at: DVec3, yaw: f64, k: f64, bow: bool) {
    let turn = DMat3::from_rotation_y(yaw);
    let c = Cell::flat(at + turn * v3(-1.9 * k, 0.0, 0.05), at + turn * v3(1.9 * k, 0.0, 0.05));
    let w = c.width();
    let marble_ = Stuff::Marble;
    let put = |m: &mut BuildingModel, x: [f64; 2], y: [f64; 2], z: [f64; 2], t: f32| {
        let p = [v2(x[0], y[0]), v2(x[1], y[0]), v2(x[1], y[1]), v2(x[0], y[1])];
        tinted(m, t, |m| {
            m.once(c.bend(prism(&p, z[0], z[1], 0.012)), marble_);
        });
    };
    let (foot, col) = (1.55 * k, 4.3 * k);
    m.bears = false;
    put(m, [0.0, w], [0.0, 0.30 * k], [0.0, 1.0 * k], marble::WHITE);
    put(m, [0.08, w - 0.08], [0.30 * k, foot - 0.18 * k], [0.0, 0.86 * k], marble::YELLOW);
    put(m, [0.0, w], [foot - 0.18 * k, foot], [0.0, 1.0 * k], marble::WHITE);
    let spec = ColumnSpec { height: Some(col), ..ColumnSpec::new(Order::Corinthian, 0.47 * k, marble_) };
    let shapes = column_shapes(m, &spec);
    for x in [0.42 * k, w - 0.42 * k] {
        two_tone(m, &shapes, c.at(x, foot, 0.62 * k), yaw, if bow { marble::PORPHYRY } else { marble::GREY }, marble::WHITE);
    }
    // niche: a frame round a darker slab
    put(m, [0.95 * k, w - 0.95 * k], [foot, foot + 3.6 * k], [-0.02, 0.05], marble::GREY);
    for x in [0.80 * k, w - 0.98 * k] {
        put(m, [x, x + 0.18 * k], [foot, foot + 3.6 * k], [0.0, 0.16 * k], marble::WHITE);
    }
    put(m, [0.80 * k, w - 0.80 * k], [foot + 3.6 * k, foot + 3.8 * k], [0.0, 0.16 * k], marble::WHITE);
    let y = foot + col;
    put(m, [0.10 * k, w - 0.10 * k], [y, y + 0.28 * k], [0.0, 0.90 * k], marble::WHITE);
    put(m, [0.14 * k, w - 0.14 * k], [y + 0.28 * k, y + 0.52 * k], [0.0, 0.86 * k], marble::PORPHYRY);
    put(m, [-0.06 * k, w + 0.06 * k], [y + 0.52 * k, y + 0.72 * k], [0.0, 1.08 * k], marble::WHITE);
    let y = y + 0.72 * k;
    let (h, t) = (0.95 * k, 0.20 * k);
    let arc = |e: f64| -> Vec<DVec2> {
        let (hw, h) = (w * 0.5 + 0.06 * k - e, h - e * 0.8);
        if bow {
            let r = (hw * hw + h * h) / (2.0 * h);
            let a = (hw / r).asin();
            (0..=14).map(|i| { let b = a - 2.0 * a * f64::from(i) / 14.0; v2(w * 0.5 + r * b.sin(), y + h - r + r * b.cos()) }).collect()
        } else {
            vec![v2(w * 0.5 + hw, y), v2(w * 0.5, y + h), v2(w * 0.5 - hw, y)]
        }
    };
    tinted(m, marble::YELLOW, |m| {
        m.once(c.bend(prism(&arc(t), 0.0, 0.86 * k, 0.01)), marble_);
    });
    let mut band = arc(0.0);
    band.extend(arc(t).into_iter().rev());
    tinted(m, marble::WHITE, |m| {
        m.once(c.bend(prism(&band, 0.0, 1.08 * k, 0.012)), marble_);
    });
    m.bears = true;
}

/// Squares and circles of coloured marble in a grid.
fn hall_floor(m: &mut BuildingModel, r: f64) {
    let n = (r * 2.0 / 2.9).round() as i64 | 1;
    let p = 2.0 * r / n as f64;
    let b = p * 0.14;
    let slab = |m: &mut BuildingModel, q: &[DVec2], t: f32| {
        // drawn in plan, laid flat
        let mut mesh = prism(q, -0.12, 0.0, 0.002);
        for v in &mut mesh.vertices {
            v.pos = [v.pos[0], v.pos[2], -v.pos[1]];
            v.normal = [v.normal[0], v.normal[2], -v.normal[1]];
        }
        m.tint = t;
        m.once(mesh, Stuff::Marble);
    };
    m.bears = false;
    for i in 0..n {
        for j in 0..n {
            let c = v2((i as f64 + 0.5) * p - r, (j as f64 + 0.5) * p - r);
            // corners of the square moved onto the edge of the hall
            let fit = |q: DVec2| if q.length() > r - 0.02 { q * ((r - 0.02) / q.length()) } else { q };
            let h = p * 0.5;
            let sq = |h: f64| [v2(-h, -h), v2(h, -h), v2(h, h), v2(-h, h)].map(|q| fit(c + q));
            if sq(h).iter().all(|q| q.length() > r - 0.03) {
                continue;
            }
            let (out, inn) = (sq(h), sq(h - b));
            let cut = sq(h).iter().zip([v2(-h, -h), v2(h, -h), v2(h, h), v2(-h, h)]).any(|(q, k)| q.distance(c + k) > 1e-6);
            for k in 0..4 {
                let l = (k + 1) % 4;
                let q = [out[k], out[l], inn[l], inn[k]];
                let twice = (q[1] - q[0]).perp_dot(q[2] - q[0]) + (q[2] - q[0]).perp_dot(q[3] - q[0]);
                if twice > 0.01 {
                    slab(m, &q, marble::VEINED);
                }
            }
            let round = (i + j) % 2 == 0;
            let field = if round { marble::GREY } else { marble::YELLOW };
            if cut || !round {
                if !cut {
                    let g = sq((h - b) * 0.62);
                    for k in 0..4 {
                        let l = (k + 1) % 4;
                        slab(m, &[inn[k], inn[l], g[l], g[k]], field);
                    }
                    slab(m, &g, if (i / 2 + j / 2) % 2 == 0 { marble::WHITE } else { marble::GREY });
                } else if (inn[1] - inn[0]).perp_dot(inn[2] - inn[0]) + (inn[2] - inn[0]).perp_dot(inn[3] - inn[0]) > 0.02 {
                    slab(m, &inn, field);
                }
                continue;
            }
            let rad = (h - b) * 0.94;
            for k in 0..4 {
                let a = FRAC_PI_2 * k as f64 + PI;
                // quarter: a corner of the square less the disc
                let l = (k + 1) % 4;
                let side = (inn[k] + inn[l]) * 0.5;
                let before = (inn[k] + inn[(k + 3) % 4]) * 0.5;
                let mut q = vec![before, inn[k], side];
                q.extend((0..=8).map(|t| {
                    let e = a + FRAC_PI_2 - FRAC_PI_2 * f64::from(t) / 8.0;
                    c + v2(e.cos(), e.sin()) * rad
                }));
                slab(m, &q, field);
            }
            let disc: Vec<DVec2> = (0..36).map(|t| { let e = TAU * f64::from(t) / 36.0; c + v2(e.cos(), e.sin()) * rad }).collect();
            slab(m, &disc, if (i + j) % 4 == 0 { marble::PORPHYRY } else { marble::WHITE });
        }
    }
    m.tint = 0.0;
    m.bears = true;
}

/// Outside of the hall: brick with relieving arches between three cornices, stepped rings and the
/// flat dome.
fn drum(m: &mut BuildingModel, s: &PantheonSpec) {
    let (r, ro) = (s.radius(), s.radius() + s.wall);
    let top = r * 1.39;
    let [_, h2] = hall_levels(r);
    let zones = [-s.step - 0.6, h2, r + 0.3, top];
    let cells = ellipse_cells(ro, ro, 32);
    let brick = Stuff::Brick;
    for z in 0..3 {
        let (y, h) = (zones[z], zones[z + 1] - zones[z]);
        for (i, c0) in cells.iter().enumerate() {
            let c = c0.moved(0.0, y);
            if c0.a.z > r && c0.b.z > r {
                continue;
            }
            if z == 0 {
                wall_bay(m, &c, [0.0, h], 0.85, v2(1.9, 1.45), None, 0.004, brick, &all);
                continue;
            }
            let span = if i % 2 == 0 { c.width() * 0.80 } else { c.width() * 0.52 };
            let spec = ArcadeSpec {
                height: h,
                spring: (h - span * 0.5 - 1.1).max(0.5) * 0.92,
                ring: ArchRing { wear: 0.004, ..ArchRing::new(span, 0.62, 21) },
                thick: 0.85,
                course: 1.45,
                length: 2.4,
                wear: 0.004,
                impost: 0.0,
                stuff: brick,
            };
            arcade_bay(m, &c, &spec, &all);
            // the filling stands a little back
            let (w, rad) = (c.width(), span * 0.5);
            let mut p = vec![v2(w * 0.5 - rad, 0.0), v2(w * 0.5 + rad, 0.0)];
            p.extend((0..=12).map(|k| { let a = PI * f64::from(k) / 12.0; v2(w * 0.5 + rad * a.cos(), spec.spring + rad * a.sin()) }));
            m.once(c.bend(prism(&p, -0.8, -0.035, 0.0)), brick);
        }
        let pts: Vec<DVec3> = (0..96).map(|i| polar(ro, TAU * f64::from(i) / 96.0, zones[z + 1] - 0.55)).collect();
        let out = if z == 2 { 0.95 } else { 0.62 };
        let mut p = crate::building_trim::cornice_profile(out, 0.75);
        p.push(v2(-0.05, 0.75));
        p.insert(0, v2(-0.05, 0.0));
        let run = Run::new(pts, true);
        tinted(m, marble::AGED, |m| {
            moulding(m, &run, &p, 2.4, Stuff::Marble);
            let b = m.shape(modillion(0.22, 0.24, out * 0.55), Stuff::Marble);
            for (p, o, _) in run.spread(0.95, 0.2) {
                m.stand(b, p + DVec3::Y * 0.50, o.x.atan2(o.z));
            }
        });
    }
    // body of the upper wall
    let shell = 2.2;
    let ring = ellipse_cells(ro, ro, 56);
    for c in &ring {
        m.once(wedge(&c.moved(0.0, 0.0), [-0.9, -3.2], [r + 1.0; 2], [top + 0.05; 2]), Stuff::Concrete);
    }
    // seven steps
    let (mut rad, mut y) = (ro - 1.5, top + 0.05);
    let run = (ro - 1.5 - r * 0.80) / 7.0;
    let lift = r * 0.032;
    for k in 0..7 {
        for c in ellipse_cells(rad, rad, 56) {
            m.once(wedge(&c, [0.0, -(run + 1.6).min(rad * 0.4)], [y - 0.25; 2], [y + lift; 2]), if k % 2 == 0 { Stuff::Concrete } else { Stuff::Brick });
        }
        rad -= run;
        y += lift;
    }
    // sheets over the dome
    let crown = r + r * (s.oculus * 0.5 / r).acos().sin() + 1.3;
    let (r0, r1) = (rad + 0.3, s.oculus * 0.5 + 0.35);
    let at = |u: f64, v: f64, d: f64| {
        let q = r0 + (r1 - r0) * v;
        // part of a circle through both edges, level at the middle of the dome
        let big = ((r0 * r0 - r1 * r1) / (crown - y) + (crown - y)) * 0.5;
        let low = crown - (big * big - r1 * r1).max(0.0).sqrt();
        let h = low + (big * big - q * q).max(0.0).sqrt();
        polar(q, TAU * u, h + d - 0.2)
    };
    vault_web(m, &at, [48, 8], 0.2, None, 2, true, Stuff::Lead);
    let _ = shell;
}

/// Block behind the porch, columns, gable, roof and steps.
fn porch(m: &mut BuildingModel, s: &PantheonSpec) {
    let r = s.radius();
    let [zb, zf] = s.porch();
    let hx = f64::from(s.front - 1) * 0.5 * s.pitch;
    let aged = marble::AGED;
    let order = Order::Corinthian;
    let c = order.canon();
    let d = s.column;
    let neck = d * 0.5 * c.top;
    let marble_ = Stuff::Marble;
    let top = s.column_height + c.entablature() * d;
    let high = r * 1.39;
    let hw = hx + neck + 0.35;
    // block: front with the door, sides
    let door = v2(4.45, 7.53);
    let front = Cell::flat(v3(-hw, 0.0, zb), v3(hw, 0.0, zb));
    let hole = [v2(hw - door.x * 0.5 - 0.7, 0.0), v2(hw + door.x * 0.5 + 0.7, door.y + 0.9)];
    tinted(m, aged, |m| wall_bay(m, &front, [0.0, s.column_height], 1.2, v2(2.6, 1.35), Some(hole), 0.012, marble_, &all));
    wall_bay(m, &front, [s.column_height, high - 0.6], 1.2, v2(2.6, 1.45), None, 0.004, Stuff::Brick, &all);
    let deep = ((r + s.wall).powi(2) - hw * hw).max(9.0).sqrt() - 1.0;
    for e in [-1.0, 1.0] {
        let (p, q) = (v3(e * hw, -s.step - 0.6, zb), v3(e * hw, -s.step - 0.6, deep));
        let side = if e > 0.0 { Cell::flat(p, q) } else { Cell::flat(q, p) };
        tinted(m, aged, |m| wall_bay(m, &side, [0.0, 2.2], 1.2, v2(1.9, 1.1), None, 0.012, marble_, &all));
        wall_bay(m, &side, [2.2, high + s.step], 1.2, v2(2.4, 1.45), None, 0.004, Stuff::Brick, &all);
    }
    // door frame and leaves standing open
    tinted(m, aged, |m| {
        for q in [
            [v2(hole[0].x, 0.0), v2(hole[0].x + 0.7, door.y)],
            [v2(hole[1].x - 0.7, 0.0), v2(hole[1].x, door.y)],
            [v2(hole[0].x, door.y), v2(hole[1].x, hole[1].y)],
        ] {
            let p = [q[0], v2(q[1].x, q[0].y), q[1], v2(q[0].x, q[1].y)];
            m.once(front.bend(prism(&p, -1.2, 0.16, 0.03)), marble_);
        }
    });
    m.bears = false;
    for e in [-1.0, 1.0] {
        let x = e * (door.x * 0.5 - 0.09);
        m.block(v3(x - 0.09, 0.02, zb - 3.4), v3(x + 0.09, door.y - 0.02, zb - 1.2), 0.02, Stuff::Bronze);
    }
    m.block(v3(-hw, high - 0.3, deep), v3(hw, high, zb), 0.02, Stuff::Lead);
    // passage floor and porch floor
    let slab = v2(1.5, 1.5);
    tinted(m, marble::GREY, |m| {
        let mut z = r - 0.05;
        while z < zb {
            let z1 = (z + slab.y).min(zb);
            for i in 0..4 {
                let x = -4.4 + 2.2 * f64::from(i);
                m.block(v3(x, -0.2, z), v3(x + 2.2, -0.001, z1), 0.004, marble_);
            }
            z = z1;
        }
    });
    let edge = zf + d * 0.95;
    let nx = (2.0 * (hw + 0.6) / 1.9).round();
    let nz = ((edge - zb) / 1.6).round();
    for i in 0..nx as usize {
        for j in 0..nz as usize {
            m.tint = if hash(i as i64, j as i64, 8) > 0.5 { marble::GREY } else { aged };
            let x = |i: usize| (hw + 0.6) * (2.0 * i as f64 / nx - 1.0);
            let z = |j: usize| zb + (edge - zb) * j as f64 / nz;
            m.block(v3(x(i), -0.35, z(j)), v3(x(i + 1), 0.0, z(j + 1)), 0.006, marble_);
        }
    }
    m.bears = true;
    // steps along the front and sides
    m.tint = aged;
    let steps = (s.step / 0.17).round().max(1.0);
    for i in 0..steps as usize {
        let (y1, g) = (-s.step * i as f64 / steps - 0.0, 0.36 * i as f64);
        let (x, z) = (hw + 0.6 + g, edge + g);
        let y0 = y1 - s.step / steps;
        let n = (2.0 * x / 2.4).round();
        for k in 0..n as usize {
            let q = |k: usize| x * (2.0 * k as f64 / n - 1.0);
            m.block(v3(q(k), y0 - 0.3, z), v3(q(k + 1), y1 - 0.02, z + 0.36), 0.012, marble_);
        }
        for e in [-1.0, 1.0] {
            let n = ((z - zb) / 2.4).round();
            for k in 0..n as usize {
                let q = |k: usize| zb + (z - zb) * k as f64 / n;
                let (a, b) = (e * x, e * (x + 0.36));
                m.block(v3(a.min(b), y0 - 0.3, q(k)), v3(a.max(b), y1 - 0.02, q(k + 1)), 0.012, marble_);
            }
        }
    }
    // columns: grey in front, red behind
    let spec = ColumnSpec { height: Some(s.column_height), fluted: false, ..ColumnSpec::new(order, d, marble_) };
    let shapes = column_shapes(m, &spec);
    let x = |i: u32| -hx + s.pitch * f64::from(i);
    let mid = s.front / 2;
    for i in 0..s.front {
        two_tone(m, &shapes, v3(x(i), 0.0, zf), 0.0, marble::GREY, aged);
    }
    let rows = [0, mid - 2, mid + 1, s.front - 1];
    for i in rows {
        for k in 1..3 {
            two_tone(m, &shapes, v3(x(i), 0.0, zf - s.pitch * 1.03 * f64::from(k)), 0.0, marble::PINK, aged);
        }
    }
    // entablature on three sides, beams over the inner rows
    let h = s.column_height;
    let run = Run::new(vec![v3(-hx, h, zb), v3(-hx, h, zf), v3(hx, h, zf), v3(hx, h, zb)], false);
    let side = zf - zb;
    let mut bearings = vec![side - 2.06 * s.pitch, side - 1.03 * s.pitch];
    bearings.extend((1..s.front - 1).map(|i| side + s.pitch * f64::from(i)));
    bearings.extend([1.03, 2.06].map(|k| side + 2.0 * hx + s.pitch * k));
    let e = EntablatureSpec { order, diameter: d, tall: 1.0, face: neck, back: neck, stone: 2.2, bearings, triglyphs: vec![], crown: false, stuff: marble_ };
    entablature(m, &run, &e);
    for i in [mid - 2, mid + 1] {
        for k in 0..3 {
            let z1 = zf - neck - f64::from(k) * (side - neck) / 3.0;
            let z0 = z1 - (side - neck) / 3.0;
            m.block(v3(x(i) - neck, h, z0), v3(x(i) + neck, top - 0.02, z1), 0.01, marble_);
        }
    }
    let pitch = 0.44;
    let mut p = BuildingModel { bears: true, tint: aged, ..Default::default() };
    let ped = PedimentSpec { order, diameter: d, half: hx + neck, pitch, front: zf + neck - 0.02, foot: top, back: 0.7, stone: 2.1, stuff: marble_ };
    pediment(&mut p, &ped);
    m.append(&p, DVec3::ZERO, 0.0);
    m.tint = 0.0;
    let out = (c.projection - 0.08) * d;
    gable_roof(m, &GableSpec { half: ped.half + out - 0.02, eaves: top, pitch, from: zb, to: ped.front - 0.15, tile: v2(0.62, 0.80), thick: 0.05, antefixes: false, stuff: Stuff::Terracotta });
    // second gable drawn on the block, cornice on top
    let rake = |e: f64| {
        let q = v3(e * hw, high - 0.75 - hw * pitch * 0.86, zb);
        let t = v3(0.0, high - 0.75, zb);
        [q, t]
    };
    tinted(m, aged, |m| {
        for e in [-1.0, 1.0] {
            let [q, t] = rake(e);
            let n = 8;
            for i in 0..n {
                let (a, b) = (q.lerp(t, f64::from(i) / f64::from(n)), q.lerp(t, f64::from(i + 1) / f64::from(n)));
                let up = DVec3::Y * 0.5;
                let mut r = vec![v2(a.x, a.y), v2(b.x, b.y), v2(b.x, (b + up).y), v2(a.x, (a + up).y)];
                if e > 0.0 {
                    r.reverse();
                }
                let mut mesh = prism(&r, 0.0, 0.55, 0.02);
                mesh.vertices.iter_mut().for_each(|v| v.pos[2] += zb as f32);
                m.once(outward(mesh), marble_);
            }
        }
        let run = Run::new(vec![v3(-hw, high - 0.55, deep), v3(-hw, high - 0.55, zb), v3(hw, high - 0.55, zb), v3(hw, high - 0.55, deep)], false);
        let mut p = crate::building_trim::cornice_profile(0.9, 0.75);
        p.push(v2(-0.05, 0.75));
        p.insert(0, v2(-0.05, 0.0));
        moulding(m, &run, &p, 2.4, marble_);
    });
}
