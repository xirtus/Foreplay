// SPDX-License-Identifier: MPL-2.0
//! Cathedrals from the Gothic kit (`foreplay-polyamour::gothic_landmarks`).
//!
//! Licensed under `MPL-2.0`.
//!
//! [`notre_dame`] builds a whole cathedral from a [`CathedralSpec`]. The west front looks along +Z
//! from the origin, the nave runs towards -Z, south is +X. One bay is worked out once and placed
//! along the nave and choir and round the apse. [`CathedralSpec::twin_spires`] gives a church of
//! the Cologne kind from the same recipe.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_pieces::{PieceLod, PieceMesh};
use crate::building_trim::{join, shifted, soft_box};
use crate::carved_wall::{CarvedWall, lunette};
use crate::classical::{ClassicalError, check_count, check_size, plan_solid, turned, v2, v3, worn};
use crate::gothic::*;
use crate::knotwork::{Knot, Strap, on_ring, on_shaft};
use crate::landmark_set::{Landmark, built};
use crate::roman_arch::{Cell, prism, stone};
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

pub const SET: &[Landmark] = &[
    Landmark {
        id: "notre_dame",
        name: "Notre-Dame",
        place: "Paris",
        year: 1345,
        style: "Gothic",
        build: || built(notre_dame(&CathedralSpec::default())),
    },
    Landmark {
        id: "twin_spire_cathedral",
        name: "Cathedral with twin spires",
        place: "Cologne",
        year: 1880,
        style: "Gothic",
        build: || built(notre_dame(&CathedralSpec::twin_spires())),
    },
];

/// Measures of a cathedral in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CathedralSpec {
    /// Length of one bay between the middles of its piers.
    pub bay: f64,
    pub nave_bays: u32,
    pub choir_bays: u32,
    /// Sides of the round east end.
    pub apse_bays: u32,
    /// Between the arcades, middle to middle.
    pub nave: f64,
    /// Width of each of the two aisles on a side.
    pub aisle: f64,
    /// Depth of the chapels between the buttresses.
    pub chapel: f64,
    /// Height of the aisle vaults, of the gallery over them, of the main vault and of the ridge.
    pub aisle_height: f64,
    pub tribune: f64,
    pub vault: f64,
    pub ridge: f64,
    /// Width of the transept, and its whole length from front to front.
    pub transept: f64,
    pub transept_length: f64,
    /// Width of the west front, its height without towers.
    pub front: f64,
    pub front_height: f64,
    pub tower_depth: f64,
    /// Top of the stone towers, and of the spires on them; no spires at 0.
    pub tower: f64,
    pub tower_spire: f64,
    /// Storeys of the free towers.
    pub tower_stages: u32,
    /// Top of the spire over the crossing.
    pub fleche: f64,
    pub west_rose: f64,
    pub transept_rose: f64,
    pub kings: u32,
    /// Knotwork carved on the piers, round the arcade and in the spandrels.
    pub carved: bool,
}

impl Default for CathedralSpec {
    /// Notre-Dame de Paris.
    fn default() -> Self {
        Self {
            bay: 5.6,
            nave_bays: 8,
            choir_bays: 5,
            apse_bays: 5,
            nave: 13.0,
            aisle: 5.9,
            chapel: 5.6,
            aisle_height: 10.0,
            tribune: 6.4,
            vault: 33.0,
            ridge: 43.0,
            transept: 14.0,
            transept_length: 48.0,
            front: 43.5,
            front_height: 45.0,
            tower_depth: 16.0,
            tower: 69.0,
            tower_spire: 0.0,
            tower_stages: 1,
            fleche: 96.0,
            west_rose: 9.7,
            transept_rose: 13.1,
            kings: 28,
            carved: true,
        }
    }
}

impl CathedralSpec {
    /// Five aisles, high vault, wide transept, two open spires: measures of Cologne.
    pub fn twin_spires() -> Self {
        Self {
            bay: 7.4,
            nave_bays: 7,
            choir_bays: 4,
            apse_bays: 7,
            nave: 15.0,
            aisle: 7.5,
            chapel: 3.4,
            aisle_height: 18.0,
            tribune: 4.6,
            vault: 43.35,
            ridge: 60.0,
            transept: 15.0,
            transept_length: 86.25,
            front: 61.54,
            front_height: 58.0,
            tower_depth: 21.0,
            tower: 101.0,
            tower_spire: 157.3,
            tower_stages: 2,
            fleche: 109.0,
            west_rose: 9.0,
            transept_rose: 9.0,
            kings: 32,
            carved: false,
        }
    }

    /// From the west buttresses to the outermost chapel wall in the east.
    pub fn length(&self) -> f64 {
        self.choir_end() + self.nave * 0.5 + 2.0 * self.aisle + self.chapel + 1.3
    }
    /// Over the chapels of the nave.
    pub fn width(&self) -> f64 {
        self.nave + 4.0 * self.aisle + 2.0 * self.chapel
    }
    fn crossing(&self) -> f64 {
        self.tower_depth + self.bay * f64::from(self.nave_bays) + self.transept * 0.5
    }
    fn choir_end(&self) -> f64 {
        self.crossing() + self.transept * 0.5 + self.bay * f64::from(self.choir_bays)
    }
    /// Width of a tower.
    fn tower_width(&self) -> f64 {
        self.front * 0.36
    }

    fn check(&self) -> Result<(), ClassicalError> {
        check_count("number of nave bays", self.nave_bays, 2, 20)?;
        check_count("number of choir bays", self.choir_bays, 1, 12)?;
        check_count("number of apse sides", self.apse_bays, 3, 9)?;
        check_count("number of tower stages", self.tower_stages, 1, 4)?;
        check_count("number of kings", self.kings, 4, 80)?;
        for (what, v, a, b) in [
            ("bay length", self.bay, 3.2, 12.0),
            ("nave width", self.nave, 6.0, 26.0),
            ("aisle width", self.aisle, 3.0, 12.0),
            ("chapel depth", self.chapel, 1.5, 10.0),
            ("aisle height", self.aisle_height, 5.0, 30.0),
            ("tribune height", self.tribune, 2.5, 12.0),
            (
                "vault height",
                self.vault,
                self.aisle_height + self.tribune + self.aisle * 0.4 + 5.0,
                80.0,
            ),
            ("ridge height", self.ridge, self.vault + 4.0, 130.0),
            (
                "transept width",
                self.transept,
                self.nave * 0.6,
                self.nave * 1.5,
            ),
            (
                "transept length",
                self.transept_length,
                self.nave + 4.0 * self.aisle,
                160.0,
            ),
            ("west front width", self.front, self.nave * 2.6, 110.0),
            (
                "west front height",
                self.front_height,
                self.vault + 5.0,
                130.0,
            ),
            ("tower depth", self.tower_depth, 8.0, 40.0),
            ("tower height", self.tower, self.front_height + 10.0, 200.0),
            ("fleche height", self.fleche, self.ridge + 12.0, 200.0),
            ("west rose", self.west_rose, 3.0, self.front * 0.24),
            (
                "transept rose",
                self.transept_rose,
                3.0,
                self.transept * 0.95,
            ),
        ] {
            check_size(what, v, a, b)?;
        }
        if self.tower_spire != 0.0 {
            check_size("tower spire", self.tower_spire, self.tower + 8.0, 260.0)?;
        }
        Ok(())
    }
}

/// Heights shared by all bays.
struct Levels {
    /// Top of the arcade piers.
    spring: f64,
    /// Floor of the tribune and top of its wall.
    trib: [f64; 2],
    /// Foot of the clerestory windows, springing of their arches.
    sill: f64,
    head: f64,
    /// Where the ribs of the main vault start.
    ribs: f64,
    wall: f64,
    terrace: f64,
}

impl Levels {
    fn new(s: &CathedralSpec) -> Self {
        let half = (s.nave * 0.5 - 0.6).hypot(s.bay);
        let trib = [s.aisle_height + 0.7, s.aisle_height + 0.7 + s.tribune];
        let arch = Pointed::new(s.bay - 1.5, 0.92);
        Self {
            spring: (s.aisle_height - 0.45 - arch.rise(0.75)).max(2.2),
            trib,
            sill: trib[1] + s.aisle * 0.42 + 0.3,
            head: s.vault - 1.6 - Pointed::equilateral(s.bay - 1.9).rise(0.0),
            ribs: (s.vault - half).max(trib[1]),
            wall: s.vault + 1.6,
            terrace: s.aisle_height + 1.1,
        }
    }
}

/// A model that is worked out once and placed many times with the same shapes.
struct Stamp {
    model: BuildingModel,
    base: Option<u32>,
}

impl Stamp {
    fn new(model: BuildingModel) -> Self {
        Self { model, base: None }
    }
    fn put(&mut self, m: &mut BuildingModel, at: DVec3, yaw: f64) {
        let base = *self.base.get_or_insert_with(|| {
            let b = m.shapes.len() as u32;
            m.shapes.extend(self.model.shapes.iter().cloned());
            b
        });
        let from = m.pieces.len();
        let one = BuildingModel {
            pieces: self.model.pieces.clone(),
            contacts: self.model.contacts.clone(),
            ..Default::default()
        };
        let shapes = m.shapes.len() as u32;
        m.append(&one, at, yaw);
        for (i, p) in m.pieces.iter_mut().enumerate().skip(from) {
            p.shape = p.shape - shapes + base;
            p.storey = 0;
            // neighbours differ in colour
            p.seed = p.seed.wrapping_mul(0x9e37_79b1).wrapping_add(i as u32);
        }
    }
}

fn blank() -> BuildingModel {
    BuildingModel {
        bears: true,
        ..Default::default()
    }
}

const ROCK: Stuff = Stuff::Limestone;
/// Tint of panels that stand for many stones; the material draws their joints.
const PANEL: f32 = 1.0;
const PANELS: DVec2 = DVec2::new(3.1, 2.08);

fn panels(m: &mut BuildingModel, f: impl FnOnce(&mut BuildingModel)) {
    let was = m.tint;
    m.tint = PANEL;
    f(m);
    m.tint = was;
}

/// Tint of carved stone: the `edge` of its vertices is 0 on the ground of the carving, 1 on top.
const CARVED: f32 = 3.0;
/// Tint of a shaft built of drums; the material draws their joints.
const DRUMS: f32 = 4.0;

/// Lays a carving with its simpler shape for far away.
fn carving(m: &mut BuildingModel, fine: PieceMesh, far: PieceMesh, at: DVec3) {
    let was = (m.bears, std::mem::replace(&mut m.tint, CARVED));
    m.bears = false;
    let shape = m.shape_lods(
        vec![
            PieceLod {
                mesh: fine,
                min_px: 14.0,
            },
            PieceLod {
                mesh: far,
                min_px: 0.0,
            },
        ],
        ROCK,
    );
    m.place(shape, at, DMat3::IDENTITY, DVec3::ONE);
    (m.bears, m.tint) = was;
}

/// Band of knotwork round a shaft of the radius `r` from `foot` upwards, between two rolls.
/// Returns its height.
fn knot_belt(m: &mut BuildingModel, r: f64, foot: f64, knot: &Knot, at: DVec3) -> f64 {
    let turn = TAU * r;
    let unit = turn / (2.0 * knot.wide as f64);
    let (h, roll) = (knot.size(unit).y, 0.045);
    let ground = |n: usize| {
        let mut p = vec![v2(r - 0.02, foot)];
        let round = |y: f64| {
            (0..=4).map(move |i| {
                let a = FRAC_PI_2 * (f64::from(i) * 0.5 - 1.0);
                v2(
                    r + 0.004 + 0.036 * a.cos(),
                    y + roll * 0.5 * (1.0 + a.sin()),
                )
            })
        };
        p.extend(round(foot));
        p.extend([v2(r + 0.004, foot + roll), v2(r + 0.004, foot + roll + h)]);
        p.extend(round(foot + roll + h));
        p.push(v2(r - 0.02, foot + 2.0 * roll + h));
        let mut g = turned(&p, n);
        for v in &mut g.vertices {
            let out = f64::from(v.pos[0]).hypot(f64::from(v.pos[2])) - r;
            v.edge = (out / 0.036).clamp(0.0, 1.0) as f32;
        }
        g
    };
    let mut fine = ground(40);
    let strap = Strap {
        unit,
        width: 0.78,
        relief: 0.036,
        fine: 4,
    };
    join(
        &mut fine,
        &knot.carve(&strap, &on_shaft(r + 0.004, foot + roll, turn)),
    );
    let mut far = ground(24);
    far.vertices.iter_mut().for_each(|v| v.edge = 0.7);
    carving(m, fine, far, at);
    h + 2.0 * roll
}

/// Pier of the arcade with carved bands: a wide belt between narrow ones, or knotwork from
/// the base to the capital.
fn carved_pier(m: &mut BuildingModel, r: f64, h: f64, rich: bool) {
    let (lo, hi) = (Kit::BASE * r + 0.05, h - Kit::CAP * r - 0.05);
    let o = DVec3::ZERO;
    let narrow = Knot::figure(18, 2, true, 3, 0.0, 0);
    let low = knot_belt(m, r, lo, &narrow, o);
    knot_belt(m, r, hi - low, &narrow, o);
    let (lo, hi) = (lo + low, hi - low);
    let wide = 16;
    let unit = TAU * r / (2.0 * wide as f64);
    let room = ((hi - lo - 0.09) / (2.0 * unit)).floor().max(2.0) as usize;
    let knot = if rich {
        Knot::figure(wide, room, true, 4, 0.24, 11)
    } else {
        Knot::figure(wide, room.min(5), true, 8, 0.26, 5)
    };
    let tall = 2.0 * unit * knot.high as f64 + 0.09;
    knot_belt(m, r, (lo + hi - tall) * 0.5, &knot, o);
}

/// Knotwork over the arch of the arcade and a wheel in each spandrel. `face` is the wall seen from
/// the nave, `top` the string course over it.
fn carved_arch(m: &mut BuildingModel, face: &Cell, spring: f64, arch: &Pointed, top: f64) {
    let mid = face.width() * 0.5;
    let put = |p: DVec2, h: f64| face.at(mid + p.x, spring + p.y, h);
    let (d0, high) = (0.42, 2usize);
    let lane = arch.line(d0 + 0.15, 40);
    let mut sums = vec![0.0];
    for w in lane.windows(2) {
        sums.push(sums[sums.len() - 1] + w[0].distance(w[1]));
    }
    let len = sums[sums.len() - 1];
    let wide = (len / (2.0 * 0.0745)).round() as usize;
    let unit = len / (2.0 * wide as f64);
    let strap = Strap {
        unit,
        width: 0.78,
        relief: 0.042,
        fine: 4,
    };
    let on = |p: DVec2, h: f64| {
        let i = sums.partition_point(|s| *s < p.x).clamp(1, lane.len() - 1);
        let (a, b) = (lane[i - 1], lane[i]);
        let q = a.lerp(b, (p.x - sums[i - 1]) / (sums[i] - sums[i - 1]));
        // outwards from the centre of the arc on this side
        let c = v2(
            if q.x > 0.0 {
                -arch.centre()
            } else {
                arch.centre()
            },
            0.0,
        );
        let out = (q - c).normalize_or(DVec2::Y);
        put(q + out * (p.y - high as f64 * unit), h)
    };
    let fine = Knot::plait(wide, high, false).carve(&strap, &on);
    let far = soft_box(DVec3::ZERO, DVec3::splat(0.002), 0.0);
    let mid_of = |m: &PieceMesh| {
        let n = m.vertices.len().max(1) as f64;
        m.vertices
            .iter()
            .map(|v| DVec3::from(v.pos.map(f64::from)))
            .sum::<DVec3>()
            / n
    };
    let c = mid_of(&fine);
    let far = shifted(far, c);
    carving(m, fine, far, DVec3::ZERO);
    // wheels: the largest that fits between the shafts, the arch and the string course
    let (side, y1) = (mid - 0.52, top - 0.10 - spring);
    let mut best = (0.0, DVec2::ZERO);
    for i in 0..60 {
        for j in 0..60 {
            let p = v2(side * f64::from(i) / 60.0, y1 * f64::from(j) / 60.0);
            let to_arch = p.distance(v2(-arch.centre(), 0.0)) - arch.radius - 0.78;
            let r = to_arch.min(side - p.x).min(y1 - p.y);
            if r > best.0 {
                best = (r, p);
            }
        }
    }
    let (r, p) = (best.0 - 0.03, best.1);
    if r < 0.18 {
        return;
    }
    let turn = cell_turn(face);
    // rim, ground, a boss in the middle and a ring of knots between
    let hub = r * 0.30;
    let rim = [
        v2(r, -0.02),
        v2(r, 0.030),
        v2(r - 0.015, 0.048),
        v2(r - 0.035, 0.048),
        v2(r - 0.05, 0.030),
        v2(r - 0.052, 0.004),
        v2(hub, 0.004),
        v2(hub - 0.012, 0.034),
        v2(hub * 0.62, 0.052),
        v2(hub * 0.5, 0.030),
        v2(hub * 0.36, 0.055),
        v2(0.0, 0.072),
    ];
    let plate = |n: usize| {
        let mut g = turned(&rim, n);
        for v in &mut g.vertices {
            v.edge = (v.pos[1] / 0.045).clamp(0.0, 1.0);
        }
        g
    };
    let lay = |g: PieceMesh, k: DMat3| PieceMesh {
        vertices: g
            .vertices
            .into_iter()
            .map(|mut v| {
                v.pos = (k * DVec3::from(v.pos.map(f64::from))).as_vec3().to_array();
                v.normal = (k * DVec3::from(v.normal.map(f64::from)))
                    .as_vec3()
                    .to_array();
                v
            })
            .collect(),
        indices: g.indices,
    };
    let stand = turn * DMat3::from_rotation_x(FRAC_PI_2);
    let knot = Knot::figure(12, 2, true, 3, 0.22, 4);
    // as wide as the ring at its middle
    let (r0, r1) = (hub + 0.012, r - 0.056);
    let unit = (r1 - r0) / (2.0 * knot.high as f64);
    let round = knot.size(unit).x;
    let ring = knot.carve(
        &Strap {
            unit,
            width: 0.76,
            relief: 0.038,
            fine: 4,
        },
        &on_ring(r0, round),
    );
    let mut fine = lay(plate(36), stand);
    join(&mut fine, &lay(ring, turn));
    let mut far = lay(plate(20), stand);
    far.vertices.iter_mut().for_each(|v| v.edge = 0.7);
    for e in [-1.0, 1.0] {
        carving(m, fine.clone(), far.clone(), put(v2(e * p.x, p.y), 0.0));
    }
}

/// Spanish Gothic carving on the wall `c` between `u[0]` and `u[1]`, `h` high from the floor.
fn carved_wall(m: &mut BuildingModel, c: &Cell, u: [f64; 2], h: f64) {
    let w = CarvedWall::new(u[1] - u[0], h);
    relief(
        m,
        [w.mesh(true), w.mesh(false)],
        c.at((u[0] + u[1]) * 0.5, 0.0, 0.0),
        cell_turn(c),
    );
}

fn relief(m: &mut BuildingModel, mesh: [PieceMesh; 2], at: DVec3, turn: DMat3) {
    let was = (m.bears, std::mem::replace(&mut m.tint, CARVED));
    m.bears = false;
    let [fine, far] = mesh;
    let shape = m.shape_lods(
        vec![
            PieceLod {
                mesh: fine,
                min_px: 210.0,
            },
            PieceLod {
                mesh: far,
                min_px: 0.0,
            },
        ],
        ROCK,
    );
    m.place(shape, at, turn, DVec3::ONE);
    (m.bears, m.tint) = was;
}

/// What stands under and beside a bay.
#[derive(Clone, Copy, PartialEq)]
struct Sort {
    /// Open arcade below, else a wall with a window.
    arcade: bool,
    /// Aisles, chapels and their roofs outside.
    outer: bool,
}

fn ring_of(
    m: &mut BuildingModel,
    c: &Cell,
    u: f64,
    y: f64,
    arch: &Pointed,
    d: [f64; 2],
    z: [f64; 2],
    n: u32,
) {
    let s: Vec<DVec2> = order_section(d[1] - d[0], z)
        .into_iter()
        .map(|p| p + v2(d[0], 0.0))
        .collect();
    pointed_ring(m, c, u, y, arch, &s, n, ROCK);
}

/// One bay from the arcade outwards. `cell` lies on the line of the piers.
fn bay(s: &CathedralSpec, l: &Levels, cell: &Cell, sort: Sort) -> BuildingModel {
    let mut m = blank();
    let m = &mut m;
    let kit = Kit::new(m, ROCK);
    let w = cell.width();
    let inside = cell.back().moved(-0.6, 0.0);
    let mid = w * 0.5;
    // arcade
    if sort.arcade {
        let arch = Pointed::new(w - 1.5, 0.92);
        let spring = s.aisle_height - 0.45 - arch.rise(0.75);
        let spring = spring.max(l.spring);
        ring_of(m, cell, mid, spring, &arch, [0.0, 0.36], [-0.30, 0.30], 7);
        for face in [cell.moved(-0.0, 0.0), cell.back()] {
            ring_of(m, &face, mid, spring, &arch, [0.36, 0.74], [0.0, 0.60], 8);
        }
        panels(m, |m| {
            wall_round(
                m,
                cell,
                [0.0, w],
                [l.spring, l.trib[0]],
                [-0.6, 0.6],
                PANELS,
                &[Gap::Arch {
                    u: mid,
                    sill: 0.0,
                    spring,
                    arch,
                    d: 0.74,
                }],
                0.006,
                ROCK,
            )
        });
        if s.carved {
            carved_arch(m, &inside, spring, &arch, l.trib[0] - 0.12);
        }
    } else {
        let arch = Pointed::equilateral((w - 2.2).min(4.6));
        let spring = s.aisle_height - 0.8 - arch.rise(0.4);
        ring_of(m, cell, mid, spring, &arch, [0.0, 0.36], [-0.2, 0.62], 7);
        panels(m, |m| {
            wall_round(
                m,
                cell,
                [0.0, w],
                [0.0, l.trib[0]],
                [-0.6, 0.6],
                PANELS,
                &[Gap::Arch {
                    u: mid,
                    sill: 2.6,
                    spring,
                    arch,
                    d: 0.36,
                }],
                0.006,
                ROCK,
            )
        });
        window(
            m,
            cell,
            mid,
            &WindowSpec {
                sill: 2.6,
                spring,
                arch,
                lights: 2,
                bar: 0.24,
                z: [-0.18, 0.18],
                glazed: true,
                stuff: ROCK,
            },
        );
        if s.carved {
            carved_wall(m, &inside, [0.75, w - 0.75], 2.55);
        }
    }
    string_course(
        m,
        &inside,
        [0.0, w],
        l.trib[0] - 0.12,
        0.0,
        &drip(0.24, 0.26),
        1.4,
        ROCK,
    );
    // tribune: one arch over two or three smaller ones
    {
        let arch = Pointed::new(w - 1.7, 0.78);
        let spring = l.trib[1] - 0.75 - arch.rise(0.30);
        ring_of(
            m,
            &cell.back(),
            mid,
            spring,
            &arch,
            [0.0, 0.32],
            [-0.1, 0.60],
            7,
        );
        ring_of(m, cell, mid, spring, &arch, [0.0, 0.32], [0.1, 0.60], 7);
        let foot = l.trib[0] + 0.15;
        panels(m, |m| {
            wall_round(
                m,
                cell,
                [0.0, w],
                [l.trib[0], l.trib[1]],
                [-0.6, 0.6],
                PANELS,
                &[Gap::Arch {
                    u: mid,
                    sill: foot,
                    spring,
                    arch,
                    d: 0.32,
                }],
                0.006,
                ROCK,
            )
        });
        window(
            m,
            cell,
            mid,
            &WindowSpec {
                sill: foot,
                spring,
                arch,
                lights: 2,
                bar: 0.30,
                z: [-0.16, 0.16],
                glazed: false,
                stuff: ROCK,
            },
        );
        string_course(
            m,
            &inside,
            [0.0, w],
            l.trib[1] - 0.02,
            0.0,
            &drip(0.20, 0.22),
            1.4,
            ROCK,
        );
    }
    // clerestory
    {
        let arch = Pointed::equilateral(w - 1.9);
        ring_of(m, cell, mid, l.head, &arch, [0.0, 0.42], [-0.05, 0.62], 8);
        ring_of(
            m,
            &cell.back(),
            mid,
            l.head,
            &arch,
            [0.0, 0.34],
            [0.05, 0.62],
            8,
        );
        pointed_ring(
            m,
            cell,
            mid,
            l.head,
            &arch,
            &hood_section(0.42, 0.55, 0.20),
            6,
            ROCK,
        );
        panels(m, |m| {
            wall_round(
                m,
                cell,
                [0.0, w],
                [l.trib[1], l.wall],
                [-0.6, 0.6],
                PANELS,
                &[Gap::Arch {
                    u: mid,
                    sill: l.sill,
                    spring: l.head,
                    arch,
                    d: 0.38,
                }],
                0.006,
                ROCK,
            )
        });
        window(
            m,
            cell,
            mid,
            &WindowSpec {
                sill: l.sill,
                spring: l.head,
                arch,
                lights: 2,
                bar: 0.26,
                z: [-0.20, 0.14],
                glazed: true,
                stuff: ROCK,
            },
        );
        let face = cell.moved(-0.6, 0.0);
        string_course(
            m,
            &face,
            [0.0, face.width()],
            l.sill - 0.35,
            0.0,
            &drip(0.28, 0.34),
            1.5,
            ROCK,
        );
        string_course(
            m,
            &face,
            [0.0, face.width()],
            l.wall - 0.05,
            0.0,
            &cornice(0.62, 0.75),
            1.3,
            ROCK,
        );
        // gutter and parapet
        panels(m, |m| {
            stone(
                m,
                cell,
                &[
                    v2(0.0, l.wall + 0.1),
                    v2(w, l.wall + 0.1),
                    v2(w, l.wall + 0.65),
                    v2(0.0, l.wall + 0.65),
                ],
                [-0.7, 0.75],
                0.0,
                ROCK,
            );
        });
        let edge = cell.moved(-1.02, 0.0);
        parapet(
            m,
            &edge,
            [0.0, edge.width()],
            l.wall + 0.70,
            0.0,
            1.15,
            3,
            ROCK,
        );
    }
    if !sort.outer {
        return std::mem::take(m);
    }
    let a = s.aisle;
    // aisle vaults, with those of the tribune
    for (k, y0, top, rows) in [
        (0.0, l.spring, s.aisle_height, 5),
        (1.0, l.spring, s.aisle_height, 5),
        (0.0, l.trib[0] + s.tribune * 0.35, l.trib[1] + 0.1, 4),
    ] {
        let (z0, z1) = (
            k * a + if k > 0.0 { 0.0 } else { 0.35 },
            (k + 1.0) * a - if k > 0.0 { 0.0 } else { 0.02 },
        );
        let p = |u: f64, z: f64| cell.at(u, y0, z);
        let rise = top - y0;
        rib_vault(
            m,
            &VaultSpec {
                supports: vec![p(0.0, z1), p(w, z1), p(w, z0), p(0.0, z0)],
                crown: cell.at(mid, top, (z0 + z1) * 0.5),
                sides: vec![[rise - 0.15, 0.0]; 4],
                rib: v2(0.34, 0.32),
                thick: 0.22,
                rows,
                swell: 0.10,
                closed: true,
                stuff: ROCK,
            },
        );
    }
    panels(m, |m| {
        stone(
            m,
            cell,
            &[
                v2(0.0, l.trib[0] - 0.12),
                v2(w, l.trib[0] - 0.12),
                v2(w, l.trib[0]),
                v2(0.0, l.trib[0]),
            ],
            [0.6, a + 0.4],
            0.0,
            Stuff::Paving,
        );
    });
    // wall of the tribune and its lean-to roof
    {
        let c = cell.moved(-a, 0.0);
        let (w, top) = (c.width(), l.trib[1] + 0.5);
        let arch = Pointed::equilateral((w - 2.0).min(3.4));
        let spring = top - 0.8 - arch.rise(0.3);
        ring_of(m, &c, w * 0.5, spring, &arch, [0.0, 0.3], [-0.1, 0.45], 6);
        panels(m, |m| {
            wall_round(
                m,
                &c,
                [0.0, w],
                [l.terrace - 0.6, top],
                [-0.4, 0.4],
                PANELS,
                &[Gap::Arch {
                    u: w * 0.5,
                    sill: l.trib[0] + 1.1,
                    spring,
                    arch,
                    d: 0.3,
                }],
                0.006,
                ROCK,
            )
        });
        window(
            m,
            &c,
            w * 0.5,
            &WindowSpec {
                sill: l.trib[0] + 1.1,
                spring,
                arch,
                lights: 2,
                bar: 0.2,
                z: [-0.15, 0.15],
                glazed: true,
                stuff: ROCK,
            },
        );
        let f = c.moved(-0.4, 0.0);
        string_course(
            m,
            &f,
            [0.0, f.width()],
            top - 0.05,
            0.0,
            &cornice(0.42, 0.5),
            1.4,
            ROCK,
        );
        let (lo, hi) = (
            cell.moved(-a - 0.55, top + 0.42),
            cell.moved(-0.62, l.sill - 0.42),
        );
        lead_slope(m, [lo.a, lo.b], [hi.a, hi.b], 0.95);
    }
    // terrace over the outer aisle and the chapels
    let far = 2.0 * a + s.chapel;
    if s.chapel > 2.0 {
        let p = |u: f64, z: f64| cell.at(u, l.spring, z);
        let (z0, z1) = (2.0 * a + 0.05, far - 0.7);
        let rise = s.aisle_height - l.spring;
        rib_vault(
            m,
            &VaultSpec {
                supports: vec![p(0.6, z1), p(w - 0.6, z1), p(w - 0.6, z0), p(0.6, z0)],
                crown: cell.at(mid, s.aisle_height, (z0 + z1) * 0.5),
                sides: vec![[rise - 0.15, 0.0]; 4],
                rib: v2(0.28, 0.28),
                thick: 0.2,
                rows: 4,
                swell: 0.08,
                closed: true,
                stuff: ROCK,
            },
        );
    }
    let was = m.bears;
    for (z0, z1) in [(a + 0.4, 2.0 * a), (2.0 * a, far - 0.4)] {
        panels(m, |m| {
            stone(
                m,
                cell,
                &[
                    v2(0.0, l.terrace - 0.55),
                    v2(w, l.terrace - 0.55),
                    v2(w, l.terrace),
                    v2(0.0, l.terrace),
                ],
                [z0, z1],
                0.0,
                Stuff::Lead,
            );
        });
    }
    m.bears = was;
    // chapel wall: windows between the buttresses with a gable over each
    let c = cell.moved(-far, 0.0);
    let n = (c.width() / 7.2).round().max(1.0);
    for i in 0..n as u32 {
        let p = c.part(f64::from(i) / n, f64::from(i + 1) / n);
        let w = p.width();
        let arch = Pointed::equilateral((w - 1.9).min(5.0));
        let top = l.terrace + 0.1;
        let spring = (top - 0.9 - arch.rise(0.45)).max(3.2);
        let u = w * 0.5;
        ring_of(m, &p, u, spring, &arch, [0.0, 0.45], [-0.35, 0.35], 8);
        let over = (spring + arch.rise(0.45) + 0.2).max(top);
        panels(m, |m| {
            wall_round(
                m,
                &p,
                [0.0, w],
                [0.0, over],
                [-0.7, 0.0],
                PANELS,
                &[Gap::Arch {
                    u,
                    sill: 2.7,
                    spring,
                    arch,
                    d: 0.42,
                }],
                0.006,
                ROCK,
            )
        });
        window(
            m,
            &p,
            u,
            &WindowSpec {
                sill: 2.7,
                spring,
                arch,
                lights: 4,
                bar: 0.20,
                z: [-0.52, -0.22],
                glazed: true,
                stuff: ROCK,
            },
        );
        if s.carved {
            let back = p.back().moved(-0.7, 0.0);
            // seen from inside the first part lies on the right
            let end = |at_joint: bool| if at_joint { 0.84 } else { 0.02 };
            let u = [end(i + 1 == n as u32), back.width() - end(i == 0)];
            carved_wall(m, &back, u, 2.62);
        }
        string_course(m, &p, [0.0, w], 2.25, 0.0, &drip(0.24, 0.32), 1.5, ROCK);
        string_course(
            m,
            &p,
            [0.0, w],
            over - 0.05,
            0.0,
            &cornice(0.45, 0.6),
            1.3,
            ROCK,
        );
        parapet(m, &p, [0.0, w], over + 0.55, 0.12, 1.1, 4, ROCK);
        gable(
            m,
            &kit,
            &p,
            u,
            spring + arch.rise(0.0) * 0.42,
            arch.span * 0.5 + 0.55,
            arch.rise(0.0) * 1.0 + 1.5,
            0.36,
        );
        if i > 0 {
            let q = p.at(0.0, 0.0, 0.0);
            buttress(
                m,
                q,
                cell.out(),
                &[
                    [0.0, over * 0.55, 0.0, 1.0, 0.9],
                    [over * 0.55, over + 0.6, 0.0, 0.6, 0.8],
                ],
                0.8,
                ROCK,
            );
            kit.pinnacle(
                m,
                q + p.out() * 0.3 + DVec3::Y * (over + 0.6),
                cell_turn(&p),
                0.6,
                3.6,
            );
        }
    }
    std::mem::take(m)
}

/// Steep gable that stands free before a wall: two raking bars with leaves, a foil between.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gable(
    m: &mut BuildingModel,
    kit: &Kit,
    c: &Cell,
    u: f64,
    y: f64,
    half: f64,
    h: f64,
    z: f64,
) {
    let was = m.bears;
    m.bears = false;
    let d = v2(half, -h).normalize();
    let n = v2(-d.y, d.x);
    for e in [-1.0, 1.0] {
        let n0 = (half.hypot(h) / 1.5).round().max(2.0);
        for i in 0..n0 as u32 {
            let t = [f64::from(i) / n0, f64::from(i + 1) / n0];
            let q = |t: f64, k: f64| {
                let p = v2(0.0, h).lerp(v2(half, 0.0), t) + n * k;
                v2(u + e * p.x.max(0.0), y + p.y)
            };
            let mut p = vec![q(t[0], -0.16), q(t[1], -0.16), q(t[1], 0.10), q(t[0], 0.10)];
            if e > 0.0 {
                p.reverse();
            }
            p.reverse();
            if (0..4).map(|i| p[i].perp_dot(p[(i + 1) % 4])).sum::<f64>() < 0.0 {
                p.reverse();
            }
            stone(m, c, &p, [z - 0.30, z + 0.05], 0.01, kit.stuff);
            let at = q((t[0] + t[1]) * 0.5, 0.08);
            let (up, away) = (
                cell_turn(c) * v3(-e * d.x, -d.y, 0.0),
                cell_turn(c) * v3(e * n.x, n.y, 0.0),
            );
            let turn = DMat3::from_cols(up.cross(away), up, away);
            m.place(
                kit.leaf,
                c.at(at.x, at.y, z - 0.12),
                turn,
                DVec3::splat(0.42),
            );
        }
    }
    m.place(
        kit.finial,
        c.at(u, y + h + 0.05, z - 0.12),
        cell_turn(c),
        DVec3::splat(1.15),
    );
    m.bears = was;
}

/// What stands on the line between two bays: pier, wall shafts, aisle columns, buttress, flight.
fn joint(s: &CathedralSpec, l: &Levels, sort: Sort, major: bool) -> BuildingModel {
    let mut m = blank();
    let m = &mut m;
    let kit = Kit::new(m, ROCK);
    let (o, out) = (DVec3::ZERO, DVec3::Z);
    let at = |z: f64, y: f64| o + out * z + DVec3::Y * y;
    let id = DMat3::IDENTITY;
    if sort.arcade {
        let was = std::mem::replace(&mut m.tint, DRUMS);
        kit.colonnette(m, at(0.0, 0.0), 0.62, l.spring, id);
        m.tint = was;
        if s.carved {
            carved_pier(m, 0.62, l.spring, major);
        }
    } else {
        kit.block(m, at(0.0, 0.0), v3(0.9, l.spring, 1.2), id);
    }
    // shafts from the capital of the pier to the ribs
    let shafts: &[(f64, f64, f64)] = if major {
        &[
            (0.0, -0.74, 0.17),
            (-0.33, -0.66, 0.12),
            (0.33, -0.66, 0.12),
        ]
    } else {
        &[(0.0, -0.72, 0.15)]
    };
    for &(x, z, r) in shafts {
        kit.colonnette(m, at(z, l.spring) + DVec3::X * x, r, l.ribs - l.spring, id);
    }
    if !sort.outer {
        // flat buttress on the wall above the roofs
        buttress(
            m,
            at(0.0, 0.0),
            out,
            &[
                [
                    if sort.arcade { l.trib[1] } else { 0.0 },
                    l.wall - 6.0,
                    0.55,
                    1.5,
                    1.1,
                ],
                [l.wall - 6.0, l.wall - 0.1, 0.55, 1.15, 0.9],
            ],
            1.0,
            ROCK,
        );
        kit.pinnacle(m, at(1.0, l.wall + 0.6), id, 0.75, 5.0);
        return std::mem::take(m);
    }
    let a = s.aisle;
    kit.colonnette(m, at(a, 0.0), 0.46, l.spring, id);
    for i in 0..8 {
        let q = TAU * (f64::from(i) + 0.5) / 8.0;
        kit.colonnette(
            m,
            at(a, 0.0) + v3(q.cos(), 0.0, q.sin()) * 0.64,
            0.085,
            l.spring,
            id,
        );
    }
    // pier between the chapels, buttress over it
    let far = 2.0 * a + s.chapel;
    kit.colonnette(m, at(2.0 * a - 0.35, 0.0), 0.20, l.spring, id);
    for x in [-0.5, 0.5] {
        kit.colonnette(
            m,
            at(2.0 * a - 0.05, 0.0) + DVec3::X * x,
            0.13,
            l.spring,
            id,
        );
    }
    let wide = 1.45;
    if s.carved && s.chapel > 2.0 {
        // the two sides of the pier face the chapels
        // the slabs stand clear of the set-off half way up
        let (x, z0, z1) = ((wide + 0.15) * 0.5 + 0.08, 2.0 * a + 0.28, far - 0.72);
        for c in [
            Cell::flat(v3(x, 0.0, z1), v3(x, 0.0, z0)),
            Cell::flat(v3(-x, 0.0, z0), v3(-x, 0.0, z1)),
        ] {
            carved_wall(m, &c, [0.0, c.width()], l.spring);
            let (half, rise) = (c.width() * 0.5 - 0.10, s.aisle_height - l.spring - 0.42);
            if rise > 1.0 && half > 1.0 {
                let at = c.at(c.width() * 0.5, l.spring, wide * 0.5 - x);
                relief(
                    m,
                    [true, false].map(|fine| lunette(half, rise, 0.17, fine)),
                    at,
                    cell_turn(&c),
                );
            }
        }
    }
    let top = l.wall - 2.6;
    // the upper pier stands far out, so that the flight clears both aisles
    let foot = far - (s.chapel * 0.45).max(2.2);
    let f = Flyer {
        from: 0.62,
        to: foot,
        top,
        rise: foot * 0.50,
        slope: 0.52,
        width: 0.72,
        ring: 0.52,
    };
    let end = flying_arch(m, at(0.0, 0.0), out, &f, ROCK);
    let shoulder = (l.terrace + end) * 0.5;
    // its foot stands out of the paving under the walls
    buttress(
        m,
        at(0.0, 0.0),
        out,
        &[
            [-0.9, 0.0, far - 0.1, far + 1.45, wide + 0.40],
            [0.0, l.terrace * 0.45, 2.0 * a, far + 1.3, wide + 0.15],
            [l.terrace * 0.45, l.terrace + 0.6, 2.0 * a, far + 0.85, wide],
            [
                l.terrace + 0.6,
                shoulder,
                foot - 0.05,
                far + 0.35,
                wide * 0.86,
            ],
            [shoulder, end, foot - 0.05, far, wide * 0.80],
        ],
        0.74,
        ROCK,
    );
    // gabled top, pinnacle on the outer end, gargoyles
    let z1 = far;
    let ridge = prism(
        &[
            v2(-wide * 0.47, 0.0),
            v2(wide * 0.47, 0.0),
            v2(wide * 0.47, 0.12),
            v2(0.0, 0.95),
            v2(-wide * 0.47, 0.12),
        ],
        foot - 0.1,
        z1 + 0.1,
        0.01,
    );
    let ridge = m.shape(ridge, ROCK);
    m.place(ridge, at(0.0, end), id, DVec3::ONE);
    kit.pinnacle(m, at(z1 - 0.75, end + 0.35), id, 1.15, 7.4);
    kit.pinnacle(m, at(far + 0.42, l.terrace + 0.6), id, 0.80, 4.4);
    m.bears = false;
    m.place(kit.gargoyle, at(z1, end - 0.55), id, DVec3::splat(1.5));
    m.place(
        kit.gargoyle,
        at(far + 1.0, l.terrace - 0.1),
        id,
        DVec3::splat(1.5),
    );
    m.place(kit.gargoyle, at(1.1, l.wall + 0.15), id, DVec3::splat(1.35));
    kit.pinnacle(m, at(0.95, l.wall + 0.6), id, 0.55, 3.2);
    m.bears = true;
    // short buttress on the wall of the tribune
    buttress(
        m,
        at(0.0, 0.0),
        out,
        &[[l.terrace, l.trib[1] + 0.3, a + 0.35, a + 0.95, 0.8]],
        0.9,
        ROCK,
    );
    std::mem::take(m)
}

/// Free part of a tower about its middle on y = 0 at `y[0]`, up to the parapet at `y[1]`.
fn tower(s: &CathedralSpec, half: DVec2, y: [f64; 2]) -> BuildingModel {
    let mut m = blank();
    let m = &mut m;
    let kit = Kit::new(m, ROCK);
    let pts = [
        v3(-half.x, 0.0, half.y),
        v3(half.x, 0.0, half.y),
        v3(half.x, 0.0, -half.y),
        v3(-half.x, 0.0, -half.y),
    ];
    let n = s.tower_stages.max(1);
    let foot = s.front_height;
    let corner = half.min_element() * 0.32;
    let top = y[1] - 1.3;
    let step = (top - foot) / f64::from(n);
    for f in 0..4 {
        let c = Cell::flat(pts[f], pts[(f + 1) % 4]);
        let w = c.width();
        panels(m, |m| {
            wall_round(
                m,
                &c,
                [0.0, w],
                [y[0], foot],
                [-1.6, 0.0],
                PANELS,
                &[],
                0.006,
                ROCK,
            )
        });
        for k in 0..n {
            let (a, b) = (foot + step * f64::from(k), foot + step * f64::from(k + 1));
            // two tall openings with stepped jambs
            let room = (w - 2.0 * corner) * 0.5;
            let orders = 3;
            let order = (room * 0.085).min(0.55);
            let arch = Pointed::equilateral(room - 0.12 - 2.0 * order * f64::from(orders));
            let whole = Pointed {
                span: arch.span + 2.0 * order * f64::from(orders),
                radius: arch.radius + order * f64::from(orders),
            };
            let sill = a + 0.9;
            let spring = b - 2.6 - whole.rise(0.0);
            let us = [corner + room * 0.5, corner + room * 1.5];
            for &u in &us {
                for o in 0..orders {
                    let i = f64::from(o);
                    let d = order * f64::from(orders - o);
                    let z1 = 0.0 - 0.45 * i;
                    ring_of(m, &c, u, spring, &arch, [d - order, d], [z1 - 0.48, z1], 8);
                    for e in [-1.0, 1.0] {
                        let x = arch.span * 0.5 + d - order;
                        for q in crate::roman_arch::courses(sill, spring, 2.8) {
                            let p = [
                                v2(u + e * x, q[0]),
                                v2(u + e * (x + order), q[0]),
                                v2(u + e * (x + order), q[1]),
                                v2(u + e * x, q[1]),
                            ];
                            let p = if e < 0.0 { [p[1], p[0], p[3], p[2]] } else { p };
                            stone(m, &c, &p, [z1 - 0.48, z1], 0.01, ROCK);
                        }
                        kit.colonnette(
                            m,
                            c.at(u + e * (x - 0.02), sill, z1 + 0.02),
                            order * 0.30,
                            spring - sill,
                            cell_turn(&c),
                        );
                    }
                }
                pointed_ring(
                    m,
                    &c,
                    u,
                    spring,
                    &whole,
                    &hood_section(0.0, -0.02, 0.24),
                    8,
                    ROCK,
                );
                // sloping boards that send the sound down
                let boards = ((spring + arch.rise(0.0) - sill) / 1.25).floor() as u32;
                let was = m.bears;
                m.bears = false;
                for j in 0..boards {
                    let y = sill + 0.5 + 1.25 * f64::from(j);
                    let hw = if y + 0.8 < spring {
                        arch.span * 0.5
                    } else {
                        arch.half_at(y + 0.8 - spring, 0.0)
                    };
                    if hw < 0.2 {
                        continue;
                    }
                    let p = prism(
                        &[
                            v2(-1.55, y + 0.75),
                            v2(-0.95, y),
                            v2(-0.92, y + 0.08),
                            v2(-1.52, y + 0.83),
                        ],
                        u - hw,
                        u + hw,
                        0.0,
                    );
                    let mut p = p;
                    for v in &mut p.vertices {
                        // section (z, y) along u
                        let [z, y, x] = v.pos.map(f64::from);
                        v.pos = c.at(x, y, z).as_vec3().to_array();
                        let [z, y, x] = v.normal.map(f64::from);
                        v.normal = c.dir(v3(x, y, z)).as_vec3().to_array();
                    }
                    m.once(crate::roman_arch::outward(flip(p)), Stuff::Slate);
                }
                m.bears = was;
            }
            let gaps = us.map(|u| Gap::Arch {
                u,
                sill,
                spring,
                arch: whole,
                d: 0.0,
            });
            panels(m, |m| {
                wall_round(
                    m,
                    &c,
                    [0.0, w],
                    [a, b],
                    [-1.6, 0.0],
                    PANELS,
                    &gaps,
                    0.006,
                    ROCK,
                )
            });
            string_course(
                m,
                &c,
                [0.0, w],
                b - 1.55,
                0.0,
                &cornice(0.45, 0.7),
                1.3,
                ROCK,
            );
            string_course(
                m,
                &c,
                [0.0, w],
                sill - 0.45,
                0.0,
                &drip(0.35, 0.42),
                1.3,
                ROCK,
            );
            // corner buttresses with leaves up their edges
            for (u0, u1) in [(-0.45, corner * 0.80), (w - corner * 0.80, w + 0.45)] {
                for q in crate::roman_arch::courses(a, b - 1.1, 1.05) {
                    stone(
                        m,
                        &c,
                        &[v2(u0, q[0]), v2(u1, q[0]), v2(u1, q[1]), v2(u0, q[1])],
                        [0.0, 0.45],
                        0.012,
                        ROCK,
                    );
                }
            }
            for u in [corner * 0.80, w - corner * 0.80, -0.45] {
                let c_turn =
                    cell_turn(&c) * DMat3::from_rotation_y(if u < 0.0 { -PI * 0.25 } else { 0.0 });
                let was = m.bears;
                m.bears = false;
                for j in 0..((b - a - 2.0) / 1.15) as u32 {
                    m.place(
                        kit.leaf,
                        c.at(u, a + 0.6 + 1.15 * f64::from(j), 0.40),
                        c_turn,
                        DVec3::splat(0.55),
                    );
                }
                m.bears = was;
            }
        }
        string_course(
            m,
            &c.moved(-0.45, 0.0),
            [-0.0, w],
            top - 0.4,
            0.0,
            &cornice(0.75, 1.0),
            1.3,
            ROCK,
        );
        let e = Cell::flat(c.at(-0.9, 0.0, 0.9), c.at(w + 0.9, 0.0, 0.9));
        parapet(m, &e, [0.0, e.width()], top + 0.1, -0.1, 1.25, 4, ROCK);
    }
    for (y, st) in [(foot - 0.6, Stuff::Paving), (top - 0.4, Stuff::Lead)] {
        panels(m, |m| {
            m.block(
                v3(-half.x - 0.6, y, -half.y - 0.6),
                v3(half.x + 0.6, y + 0.5, half.y + 0.6),
                0.0,
                st,
            );
        });
    }
    // the oak frame that carries the bells
    let b = half * 0.60;
    m.block(
        v3(-b.x, foot, -b.y),
        v3(b.x, top - 3.0, b.y),
        0.05,
        Stuff::Timber,
    );
    // corners of the parapet
    for (i, p) in pts.iter().enumerate() {
        let o = v3(p.x.signum(), 0.0, p.z.signum());
        kit.pinnacle(
            m,
            *p + o * 0.55 + DVec3::Y * (top + 0.1),
            DMat3::IDENTITY,
            1.0,
            if s.tower_spire > 0.0 { 11.0 } else { 2.9 },
        );
        if s.tower_spire == 0.0 {
            m.place(
                kit.gargoyle,
                *p + o * 0.6 + DVec3::Y * (top - 0.5),
                DMat3::from_rotation_y(o.x.atan2(o.z)),
                DVec3::splat(1.9),
            );
        }
        let _ = i;
    }
    if s.tower_spire > 0.0 {
        // open octagon under a pierced spire
        let r = half.min_element() * 0.98;
        let base = top + 0.1;
        let oct = (s.tower_spire - base) * 0.20;
        let side = 2.0 * r * (PI / 8.0).sin();
        for i in 0..8 {
            let a = [f64::from(i), f64::from(i) + 1.0].map(|i| TAU * (i + 0.5) / 8.0);
            let p = a.map(|a| v3(a.sin(), 0.0, a.cos()) * r + DVec3::Y * base);
            let c = Cell::flat(p[0], p[1]);
            let arch = Pointed::equilateral(side - 1.6);
            let spring = oct - 1.2 - arch.rise(0.4);
            ring_of(m, &c, side * 0.5, spring, &arch, [0.0, 0.4], [-0.6, 0.1], 7);
            wall_round(
                m,
                &c,
                [0.0, side],
                [0.0, oct],
                [-0.6, 0.0],
                v2(1.4, 0.8),
                &[Gap::Arch {
                    u: side * 0.5,
                    sill: 0.4,
                    spring,
                    arch,
                    d: 0.4,
                }],
                0.006,
                ROCK,
            );
            window(
                m,
                &c,
                side * 0.5,
                &WindowSpec {
                    sill: 0.4,
                    spring,
                    arch,
                    lights: 2,
                    bar: 0.3,
                    z: [-0.45, -0.15],
                    glazed: false,
                    stuff: ROCK,
                },
            );
            gable(
                m,
                &kit,
                &c,
                side * 0.5,
                spring + arch.rise(0.0) * 0.6,
                side * 0.42,
                side * 1.05,
                0.30,
            );
            kit.pinnacle(m, p[0], cell_turn(&c), 0.9, oct + 4.5);
        }
        spire(
            m,
            &kit,
            DVec3::Y * (base + oct),
            r * 0.96,
            s.tower_spire - base - oct,
            8,
            0.0,
            16,
            true,
            ROCK,
        );
    }
    std::mem::take(m)
}

fn flip(mut m: crate::building_pieces::PieceMesh) -> crate::building_pieces::PieceMesh {
    m.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
    m
}

/// The west front below the free towers.
fn west_front(m: &mut BuildingModel, kit: &Kit, s: &CathedralSpec) {
    let f = s.front_height / 45.0;
    let y = [0.0, 15.3 * f, 20.6 * f, 34.6 * f, 43.4 * f];
    let half = s.front * 0.5;
    let b = s.front * 0.060;
    let z0 = -2.3;
    let c = axis_cell(v3(0.0, 0.0, z0), DVec3::Z);
    let inner = half - s.tower_width() + b * 0.5;
    let at = [-half + b * 0.5, -inner, inner, half - b * 0.5];
    for x in at {
        for (y, z, w) in [
            ([y[0], y[1]], 2.3, b),
            ([y[1], y[2]], 0.70, b * 0.96),
            ([y[2], y[3]], 1.65, b * 0.92),
            ([y[3], s.front_height], 0.55, b * 0.90),
        ] {
            buttress(
                m,
                v3(x, 0.0, z0),
                DVec3::Z,
                &[[y[0], y[1], -0.2, z, w]],
                0.62,
                ROCK,
            );
        }
        // niche with a figure on the buttress
        let q = c.at(x, y[1] * 0.40, 2.32);
        kit.block(m, q - DVec3::Y * 0.5, v3(1.3, 0.5, 0.9), DMat3::IDENTITY);
        kit.figure(m, q, DMat3::IDENTITY, 3.1 * f, 3);
        for e in [-1.0, 1.0] {
            kit.colonnette(
                m,
                q + v3(0.62 * e, 0.0, 0.26),
                0.07,
                3.3 * f,
                DMat3::IDENTITY,
            );
        }
        m.place(
            kit.canopy,
            q + DVec3::Y * 3.3 * f,
            DMat3::IDENTITY,
            DVec3::splat(1.45),
        );
    }
    let spans = [
        (-half + b, -inner - b * 0.5),
        (-inner + b * 0.5, inner - b * 0.5),
        (inner + b * 0.5, half - b),
    ];
    for (i, (u0, u1)) in spans.into_iter().enumerate() {
        let (u, w) = ((u0 + u1) * 0.5, u1 - u0);
        let mid = i == 1;
        // portals
        let wide = (w - 0.7).min(y[1] * 0.80);
        let p = PortalSpec {
            door: wide * if mid { 0.50 } else { 0.48 },
            lintel: y[1] - 1.1 - Pointed::new(wide, if mid { 0.72 } else { 0.76 }).rise(0.35),
            wide,
            orders: if mid { 6 } else { 5 },
            ratio: if mid { 0.72 } else { 0.76 },
            z: [-1.9, 1.35],
            trumeau: true,
        };
        portal(m, kit, &c, u, &p);
        pointed_ring(
            m,
            &c,
            u,
            p.lintel,
            &p.arch(),
            &hood_section(0.0, 1.33, 0.34),
            9,
            ROCK,
        );
        wall_round(
            m,
            &c,
            [u0, u1],
            [0.0, y[1]],
            [0.2, 1.35],
            v2(1.05, 0.55),
            &[Gap::Arch {
                u,
                sill: 0.0,
                spring: p.lintel,
                arch: p.arch(),
                d: 0.0,
            }],
            0.008,
            ROCK,
        );
        // wall behind the kings
        panels(m, |m| {
            wall_round(
                m,
                &c,
                [u0, u1],
                [y[1], y[2]],
                [-1.4, 0.0],
                v2(1.2, 0.6),
                &[],
                0.006,
                ROCK,
            )
        });
        let (y0, y1) = (y[2], y[3]);
        if mid {
            let r = s.west_rose * 0.5;
            let yc = y0 + (y1 - y0) * 0.54;
            wall_round(
                m,
                &c,
                [u0, u1],
                [y0, y1],
                [-1.4, 0.0],
                v2(1.1, 0.6),
                &[Gap::Round {
                    u,
                    y: yc,
                    r: r + 0.95,
                }],
                0.008,
                ROCK,
            );
            round_ring(
                m,
                &c,
                u,
                yc,
                r,
                &order_section(0.5, [-1.3, -0.45]),
                32,
                ROCK,
            );
            round_ring(
                m,
                &c,
                u,
                yc,
                r + 0.48,
                &order_section(0.5, [-1.3, 0.06]),
                32,
                ROCK,
            );
            rose(
                m,
                &c,
                u,
                yc,
                &RoseSpec {
                    radius: r,
                    petals: 12,
                    rings: 2,
                    z: [-1.15, -0.65],
                    bar: 0.17,
                    stuff: ROCK,
                },
            );
            // the Virgin between two angels
            for (x, h) in [(0.0, 3.3), (-2.3, 2.8), (2.3, 2.8)] {
                kit.block(m, c.at(u + x, y0, 1.0), v3(0.95, 1.5, 0.9), DMat3::IDENTITY);
                kit.figure(
                    m,
                    c.at(u + x, y0 + 1.5, 1.0),
                    DMat3::from_rotation_y(-x * 0.18),
                    h * f,
                    if x == 0.0 { 1 } else { 2 },
                );
            }
        } else {
            // one great arch over two windows and a blind rose
            let big = Pointed::new(w * 0.88, 0.62);
            let spring = y1 - 1.5 - big.rise(0.6);
            ring_of(m, &c, u, spring, &big, [0.0, 0.6], [-0.75, 0.10], 10);
            wall_round(
                m,
                &c,
                [u0, u1],
                [y0, y1],
                [-0.7, 0.0],
                v2(1.1, 0.6),
                &[Gap::Arch {
                    u,
                    sill: y0 + 1.0,
                    spring,
                    arch: big,
                    d: 0.58,
                }],
                0.008,
                ROCK,
            );
            let back = c.moved(0.72, 0.0);
            let arch = Pointed::equilateral(w * 0.30);
            let us = [u - w * 0.215, u + w * 0.215];
            let sp = spring - arch.rise(0.0) * 0.35;
            let yc = spring + big.rise(0.0) * 0.62;
            let r = w * 0.13;
            let gaps = [
                Gap::Arch {
                    u: us[0],
                    sill: y0 + 1.3,
                    spring: sp,
                    arch,
                    d: 0.42,
                },
                Gap::Arch {
                    u: us[1],
                    sill: y0 + 1.3,
                    spring: sp,
                    arch,
                    d: 0.42,
                },
            ];
            wall_round(
                m,
                &back,
                [u - w * 0.46, u + w * 0.46],
                [y0 + 0.5, y1 - 1.0],
                [-0.7, 0.0],
                v2(1.1, 0.6),
                &gaps,
                0.008,
                ROCK,
            );
            for x in us {
                ring_of(m, &back, x, sp, &arch, [0.0, 0.42], [-0.5, 0.12], 7);
                window(
                    m,
                    &back,
                    x,
                    &WindowSpec {
                        sill: y0 + 1.3,
                        spring: sp,
                        arch,
                        lights: 1,
                        bar: 0.22,
                        z: [-0.45, -0.15],
                        glazed: true,
                        stuff: ROCK,
                    },
                );
                for e in [-1.0, 1.0] {
                    kit.colonnette(
                        m,
                        back.at(x + e * (arch.span * 0.5 + 0.22), y0 + 1.1, 0.10),
                        0.11,
                        sp - y0 - 1.1,
                        DMat3::IDENTITY,
                    );
                }
            }
            for e in [-1.0, 1.0] {
                kit.colonnette(
                    m,
                    c.at(u + e * (big.span * 0.5 + 0.18), y0 + 1.1, -0.02),
                    0.15,
                    spring - y0 - 1.1,
                    DMat3::IDENTITY,
                );
            }
            round_ring(
                m,
                &back,
                u,
                yc,
                r,
                &order_section(0.30, [0.0, 0.22]),
                16,
                ROCK,
            );
            let blind: Vec<DVec2> = (0..36)
                .map(|i| DVec2::from_angle(TAU * f64::from(i) / 36.0) * r)
                .collect();
            let sh = m.shape(
                pierced(
                    &blind,
                    &[Light::Foil {
                        c: DVec2::ZERO,
                        r: r - 0.12,
                        n: 6,
                        turn: 0.0,
                    }],
                    [0.0, 0.14],
                    0.06,
                ),
                ROCK,
            );
            m.place(sh, back.at(u, yc, 0.0), cell_turn(&back), DVec3::ONE);
        }
    }
    // gallery of kings, belts and parapets
    let e = half + 0.15;
    let slab = |m: &mut BuildingModel, y: f64, h: f64, z: [f64; 2]| {
        let k = (2.0 * e / 1.45).round();
        for i in 0..k as u32 {
            let u = [i, i + 1].map(|i| -e + 2.0 * e * f64::from(i) / k);
            stone(
                m,
                &c,
                &[v2(u[0], y), v2(u[1], y), v2(u[1], y + h), v2(u[0], y + h)],
                z,
                0.01,
                ROCK,
            );
        }
    };
    slab(m, y[1], 0.42, [0.0, 2.25]);
    string_course(
        m,
        &c,
        [-e, e],
        y[1] - 0.10,
        2.24,
        &cornice(0.40, 0.55),
        1.4,
        ROCK,
    );
    niche_gallery(
        m,
        kit,
        &c,
        [-half + 0.1, half - 0.1],
        [y[1] + 0.45, y[2] - 0.42],
        1.95,
        s.kings,
    );
    slab(m, y[2] - 0.42, 0.42, [0.0, 2.15]);
    string_course(
        m,
        &c,
        [-e, e],
        y[2] - 0.42,
        2.14,
        &cornice(0.40, 0.55),
        1.4,
        ROCK,
    );
    parapet(m, &c, [-e, e], y[2] + 0.12, 2.18, 1.15, 4, ROCK);
    slab(m, y[3], 0.55, [-1.4, 1.75]);
    string_course(
        m,
        &c,
        [-e, e],
        y[3] - 0.15,
        1.72,
        &cornice(0.50, 0.75),
        1.4,
        ROCK,
    );
    screen_gallery(
        m,
        kit,
        &c,
        [-half + 0.35, half - 0.35],
        [y[3] + 0.6, y[4]],
        1.35,
        1.42,
    );
    slab(m, y[4], 0.50, [0.4, 1.75]);
    string_course(
        m,
        &c,
        [-e, e],
        y[4] + 0.05,
        1.72,
        &cornice(0.45, 0.6),
        1.4,
        ROCK,
    );
    parapet(m, &c, [-e, e], s.front_height - 1.05, 1.62, 1.2, 4, ROCK);
    let was = m.bears;
    m.bears = false;
    for x in at {
        m.place(
            kit.gargoyle,
            c.at(x, y[4] + 0.05, 2.0),
            DMat3::IDENTITY,
            DVec3::splat(1.6),
        );
    }
    m.bears = was;
}

/// Front of a transept arm, `w` wide.
fn transept_front(s: &CathedralSpec, l: &Levels) -> BuildingModel {
    let mut m = blank();
    let m = &mut m;
    let kit = Kit::new(m, ROCK);
    let w = s.transept;
    let c = axis_cell(DVec3::ZERO, DVec3::Z);
    let (half, f) = (w * 0.5, s.vault / 33.0);
    let r = s.transept_rose * 0.5;
    let yc = l.wall - 1.9 - r;
    let belt = yc - r - 0.7;
    let row = (belt * 0.22).min(4.6);
    let low = belt - row - 0.5;
    // doorway with a gable
    let wide = (w * 0.62).min(low * 0.78);
    let p = PortalSpec {
        door: wide * 0.46,
        lintel: low - 1.6 - Pointed::new(wide, 0.85).rise(0.3),
        wide,
        orders: 4,
        ratio: 0.85,
        z: [-1.3, 0.5],
        trumeau: true,
    };
    portal(m, &kit, &c, 0.0, &p);
    panels(m, |m| {
        wall_round(
            m,
            &c,
            [-half, half],
            [0.0, low],
            [-0.5, 0.5],
            PANELS,
            &[Gap::Arch {
                u: 0.0,
                sill: 0.0,
                spring: p.lintel,
                arch: p.arch(),
                d: 0.0,
            }],
            0.006,
            ROCK,
        )
    });
    gable(
        m,
        &kit,
        &c,
        0.0,
        p.lintel + p.arch().rise(0.0) * 0.45,
        wide * 0.5 + 0.7,
        p.arch().rise(0.0) + 3.0 * f,
        0.9,
    );
    // band of lancets under the rose
    let n = (w / 0.95).round() as u32;
    let pitch = (w - 1.0) / f64::from(n);
    let small = Pointed::equilateral(pitch - 0.20);
    let lights: Vec<Light> = (0..n)
        .map(|i| Light::Lancet {
            x: -half + 0.5 + pitch * (f64::from(i) + 0.5),
            sill: low + 0.55,
            spring: belt - 0.35 - small.rise(0.0),
            arch: small,
        })
        .collect();
    let plate = m.shape(
        pierced(
            &[
                v2(-half, low),
                v2(half, low),
                v2(half, belt),
                v2(-half, belt),
            ],
            &lights,
            [-0.35, 0.05],
            0.06,
        ),
        ROCK,
    );
    let turn = cell_turn(&c);
    m.place(plate, DVec3::ZERO, turn, DVec3::ONE);
    for q in &lights {
        let g = m.shape(pane(q, -0.15), Stuff::StainedGlass);
        m.place(g, DVec3::ZERO, turn, DVec3::ONE);
    }
    wall_round(
        m,
        &c,
        [-half, half],
        [belt, l.wall],
        [-0.8, 0.0],
        v2(1.2, 0.6),
        &[Gap::Round {
            u: 0.0,
            y: yc,
            r: r + 0.42,
        }],
        0.006,
        ROCK,
    );
    round_ring(
        m,
        &c,
        0.0,
        yc,
        r,
        &order_section(0.44, [-0.75, 0.16]),
        40,
        ROCK,
    );
    rose(
        m,
        &c,
        0.0,
        yc,
        &RoseSpec {
            radius: r,
            petals: 12,
            rings: 2,
            z: [-0.55, -0.10],
            bar: 0.16,
            stuff: ROCK,
        },
    );
    for (y, o) in [(low - 0.15, 0.55), (belt - 0.1, 0.25), (l.wall - 0.05, 0.6)] {
        string_course(
            m,
            &c,
            [-half - 0.3, half + 0.3],
            y,
            0.02,
            &cornice(o, 0.6),
            1.4,
            ROCK,
        );
    }
    parapet(m, &c, [-half, half], l.wall + 0.6, 0.35, 1.15, 4, ROCK);
    // gable wall before the roof with a small rose
    let (g, top) = (half + 0.55, s.ridge + 0.9);
    let y0 = l.wall + 0.6;
    let h = top - y0;
    let k = (h / 0.8).round();
    let ry = y0 + h * 0.34;
    let rr = (g * 0.26).min(h * 0.2);
    for i in 0..k as u32 {
        let y = [i, i + 1].map(|i| y0 + h * f64::from(i) / k);
        let e = y.map(|y| g * (1.0 - (y - y0) / h));
        for q in [-1.0, 1.0] {
            // leave a square for the rose
            let inner = if y[1] > ry - rr && y[0] < ry + rr {
                rr
            } else {
                0.0
            };
            if e[0] - inner < 0.1 {
                continue;
            }
            let mut p = vec![
                v2(q * inner, y[0]),
                v2(q * e[0], y[0]),
                v2(q * e[1].max(inner), y[1]),
                v2(q * inner, y[1]),
            ];
            if q < 0.0 {
                p.reverse();
            }
            p.dedup_by(|a, b| a.distance(*b) < 0.01);
            stone(m, &c, &p, [-0.9, -0.2], 0.006, ROCK);
        }
    }
    let lo = (0..k as u32)
        .map(|i| y0 + h * f64::from(i) / k)
        .filter(|y| y + h / k > ry - rr)
        .fold(f64::MAX, f64::min);
    let hi = (0..k as u32)
        .map(|i| y0 + h * f64::from(i + 1) / k)
        .filter(|y| y - h / k < ry + rr)
        .fold(f64::MIN, f64::max);
    let sq = [v2(-rr, lo), v2(rr, lo), v2(rr, hi), v2(-rr, hi)];
    let sh = m.shape(
        pierced(
            &sq,
            &[Light::Foil {
                c: v2(0.0, (lo + hi) * 0.5),
                r: rr * 0.86,
                n: 6,
                turn: 0.0,
            }],
            [-0.75, -0.25],
            0.08,
        ),
        ROCK,
    );
    m.place(sh, DVec3::ZERO, turn, DVec3::ONE);
    gable(m, &kit, &c, 0.0, y0, g, h, 0.05);
    // turrets at both sides
    for e in [-1.0, 1.0] {
        let q = v3(e * (half + 0.55), 0.0, 0.0);
        buttress(
            m,
            q,
            DVec3::Z,
            &[
                [-0.9, 0.0, 0.0, 2.05, 2.30],
                [0.0, low, -1.0, 1.9, 1.9],
                [low, belt + r, -1.0, 1.4, 1.75],
                [belt + r, l.wall + 0.6, -1.0, 0.9, 1.6],
            ],
            0.8,
            ROCK,
        );
        kit.pinnacle(
            m,
            q + DVec3::Y * (l.wall + 0.6),
            DMat3::IDENTITY,
            1.7,
            13.0 * f,
        );
        kit.pinnacle(
            m,
            q + v3(0.0, belt + r + 0.0, 1.15),
            DMat3::IDENTITY,
            0.5,
            3.2,
        );
    }
    std::mem::take(m)
}

/// Slender spire of oak and lead over the crossing.
fn fleche(m: &mut BuildingModel, at: DVec3, top: f64) {
    let kit = Kit::new(m, Stuff::Lead);
    let h = top - at.y;
    let mut y = at.y;
    for (r, k) in [(0.052, 0.10), (0.047, 0.17), (0.038, 0.14)] {
        let (r, k) = (r * h, k * h);
        let c = v3(at.x, y, at.z);
        m.once(
            shifted(
                plan_solid(
                    &(0..8)
                        .map(|i| DVec2::from_angle(TAU * (f64::from(i) + 0.5) / 8.0) * r * 1.16)
                        .collect::<Vec<_>>(),
                    &worn(0.0, 0.5, 0.08),
                ),
                c,
            ),
            Stuff::Lead,
        );
        let side = 2.0 * r * (PI / 8.0).sin();
        for i in 0..8 {
            let a = [f64::from(i), f64::from(i) + 1.0].map(|i| TAU * (i + 0.5) / 8.0);
            let p = a.map(|a| c + v3(a.sin(), 0.0, a.cos()) * r + DVec3::Y * 0.5);
            let cell = Cell::flat(p[0], p[1]);
            let arch = Pointed::equilateral(side - 0.34);
            let spring = k - 0.9 - arch.rise(0.0);
            let outer = [
                v2(-side * 0.5, 0.0),
                v2(side * 0.5, 0.0),
                v2(side * 0.5, k - 0.5),
                v2(-side * 0.5, k - 0.5),
            ];
            let mut l = Vec::new();
            window_lights(0.0, 0.35, spring, arch, 2, 0.14, &mut l);
            let sh = m.shape(pierced(&outer, &l, [-0.18, 0.05], 0.04), Stuff::Lead);
            m.place(
                sh,
                cell.at(side * 0.5, 0.0, 0.0),
                cell_turn(&cell),
                DVec3::ONE,
            );
            gable(
                m,
                &kit,
                &cell,
                side * 0.5,
                spring + arch.rise(0.0) * 0.5,
                side * 0.52,
                side * 1.25,
                0.12,
            );
            kit.pinnacle(m, p[0], cell_turn(&cell), 0.34 * r / 2.0, k + 2.0 * r);
        }
        y += k;
    }
    spire(
        m,
        &kit,
        v3(at.x, y, at.z),
        h * 0.036,
        top - y,
        8,
        0.0,
        16,
        false,
        Stuff::Lead,
    );
}

/// Builds the cathedral.
pub fn notre_dame(s: &CathedralSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let l = Levels::new(s);
    let mut model = blank();
    let m = &mut model;
    let kit = Kit::new(m, ROCK);
    let r = s.nave * 0.5;
    let (zc, ze) = (-s.crossing(), -s.choir_end());
    let tw = s.transept * 0.5;
    let full = Sort {
        arcade: true,
        outer: true,
    };

    west_front(m, &kit, s);

    // towers
    let t = s.tower_width();
    let y3 = 34.6 * s.front_height / 45.0 + 0.55;
    let zt = [-2.3 - 0.1, -s.tower_depth];
    let mut tw_stamp = Stamp::new(tower(s, v2(t * 0.5, (zt[0] - zt[1]) * 0.5), [y3, s.tower]));
    for e in [-1.0, 1.0] {
        tw_stamp.put(
            m,
            v3(e * (s.front * 0.5 - t * 0.5), 0.0, (zt[0] + zt[1]) * 0.5),
            0.0,
        );
        let x = e * s.front * 0.5;
        let c = if e > 0.0 {
            Cell::flat(v3(x, 0.0, zt[0]), v3(x, 0.0, zt[1]))
        } else {
            Cell::flat(v3(x, 0.0, zt[1]), v3(x, 0.0, zt[0]))
        };
        let w = c.width();
        // outer side of the tower foot, its back above the aisles, its side to the nave
        let arch = Pointed::equilateral(w * 0.22);
        let mut gaps = Vec::new();
        for (sill, spring) in [(5.0, l.aisle_top(s) - 2.0), (y3 * 0.62, y3 * 0.80)] {
            if spring > sill + 1.0 {
                gaps.push(Gap::Arch {
                    u: w * 0.5,
                    sill,
                    spring,
                    arch,
                    d: 0.42,
                });
                ring_of(m, &c, w * 0.5, spring, &arch, [0.0, 0.42], [-0.5, 0.15], 7);
                window(
                    m,
                    &c,
                    w * 0.5,
                    &WindowSpec {
                        sill,
                        spring,
                        arch,
                        lights: 2,
                        bar: 0.2,
                        z: [-0.45, -0.15],
                        glazed: true,
                        stuff: ROCK,
                    },
                );
            }
        }
        panels(m, |m| {
            wall_round(
                m,
                &c,
                [0.0, w],
                [0.0, y3],
                [-1.4, 0.0],
                PANELS,
                &gaps,
                0.006,
                ROCK,
            )
        });
        for y in [15.3, 20.2, 34.45].map(|y| y * s.front_height / 45.0) {
            string_course(m, &c, [0.0, w], y, 0.0, &cornice(0.45, 0.6), 1.5, ROCK);
        }
        buttress(
            m,
            c.at(if e > 0.0 { w - 1.1 } else { 1.1 }, 0.0, 0.0),
            DVec3::X * e,
            &[
                [-0.9, 0.0, 0.0, 2.35, 2.40],
                [0.0, y3 * 0.45, -0.1, 2.2, 2.0],
                [y3 * 0.45, y3, -0.1, 1.5, 1.9],
            ],
            0.8,
            ROCK,
        );
        let back = [v3(e * (r + 0.6), 0.0, zt[1]), v3(x, 0.0, zt[1])];
        let back = if e > 0.0 {
            Cell::flat(back[1], back[0])
        } else {
            Cell::flat(back[0], back[1])
        };
        panels(m, |m| {
            wall_round(
                m,
                &back,
                [0.0, back.width()],
                [l.terrace - 0.5, y3],
                [-1.2, 0.0],
                PANELS,
                &[],
                0.006,
                ROCK,
            );
            let x = e * (r + 0.6);
            m.block(
                v3(x.min(x + e * 1.0), 0.0, zt[1]),
                v3(x.max(x + e * 1.0), y3, zt[0] - 1.2),
                0.0,
                ROCK,
            );
        });
    }

    // straight bays
    let line = |x: f64, z: f64| v3(x, 0.0, z);
    let mut bays = Stamp::new(bay(
        s,
        &l,
        &Cell::flat(line(-s.bay * 0.5, 0.0), line(s.bay * 0.5, 0.0)),
        full,
    ));
    let mut joints = [true, false].map(|major| Stamp::new(joint(s, &l, full, major)));
    let runs = [(-s.tower_depth, s.nave_bays), (zc - tw, s.choir_bays)];
    for (z, n) in runs {
        for i in 0..=n {
            for e in [-1.0, 1.0] {
                let yaw = e * FRAC_PI_2;
                let at = z - s.bay * f64::from(i);
                if i < n {
                    bays.put(m, line(e * r, at - s.bay * 0.5), yaw);
                }
                let crossing = (at - zc).abs() < tw + 0.1;
                if !crossing && !(at - ze).abs().lt(&0.1) {
                    joints[(i % 2) as usize].put(m, line(e * r, at), yaw);
                }
            }
        }
    }
    // round east end
    let n = s.apse_bays;
    let step = PI / f64::from(n);
    {
        let a = step * 0.5;
        let flank = |e: f64| v3(e * a.sin(), 0.0, a.cos());
        let c = Cell {
            a: flank(-1.0) * r - DVec3::Z * r,
            b: flank(1.0) * r - DVec3::Z * r,
            na: flank(-1.0),
            nb: flank(1.0),
        };
        let mut part = Stamp::new(bay(s, &l, &c, full));
        for i in 0..n {
            let q = step * (f64::from(i) + 0.5);
            let out = v3(q.cos(), 0.0, -q.sin());
            part.put(m, line(0.0, ze) + out * r, out.x.atan2(out.z));
        }
        for i in 0..=n {
            let q = step * f64::from(i);
            let out = v3(q.cos(), 0.0, -q.sin());
            joints[0].put(m, line(0.0, ze) + out * r, out.x.atan2(out.z));
        }
    }
    // transept arms
    let (k, ab) = arms(s);
    {
        let c = Cell::flat(line(-ab * 0.5, 0.0), line(ab * 0.5, 0.0));
        let sorts = [true, false].map(|arcade| Sort {
            arcade,
            outer: false,
        });
        let mut parts = sorts.map(|q| Stamp::new(bay(s, &l, &c, q)));
        let mut posts = sorts.map(|q| Stamp::new(joint(s, &l, q, true)));
        for e in [-1.0, 1.0] {
            for f in [-1.0, 1.0] {
                let yaw = if f > 0.0 { 0.0 } else { PI };
                for i in 0..k {
                    let x = e * (r + ab * (f64::from(i) + 0.5));
                    let inside = usize::from(x.abs() > r + 2.0 * s.aisle);
                    parts[inside].put(m, line(x, zc + f * tw), yaw);
                    if i > 0 {
                        posts[inside].put(m, line(x - e * ab * 0.5, zc + f * tw), yaw);
                    }
                }
            }
        }
        let mut front = Stamp::new(transept_front(s, &l));
        for e in [-1.0, 1.0] {
            front.put(m, line(e * s.transept_length * 0.5, zc), e * FRAC_PI_2);
        }
    }
    // piers of the crossing: bundles of shafts to the full height
    for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let p = line(x * r, zc + z * tw);
        kit.stave(m, p, 0.95, l.ribs - 0.05);
        kit.block(m, p, v3(2.7, 0.7, 2.7), DMat3::from_rotation_y(PI * 0.25));
        for i in 0..12 {
            let a = TAU * f64::from(i) / 12.0;
            kit.colonnette(
                m,
                p + v3(a.sin(), 0.7 / 1.04, a.cos()) * 1.04,
                if i % 3 == 0 { 0.19 } else { 0.12 },
                l.ribs - 0.7,
                DMat3::from_rotation_y(a),
            );
        }
        let c = axis_cell(p, DVec3::Z);
        panels(m, |m| {
            stone(
                m,
                &c,
                &[
                    v2(-0.8, l.ribs),
                    v2(0.8, l.ribs),
                    v2(0.8, l.wall + 0.65),
                    v2(-0.8, l.wall + 0.65),
                ],
                [-0.8, 0.8],
                0.0,
                ROCK,
            );
        });
    }
    for v in high_vaults(s) {
        rib_vault(m, &v);
    }
    roofs(m, &kit, s, &l);
    fleche(m, v3(0.0, s.ridge - 3.6, zc), s.fleche);
    // copper apostles on the roofs round it
    let was = m.bears;
    m.bears = false;
    let saints: Vec<u32> = (0..4)
        .map(|k| m.shape(statue(k + 1, false), Stuff::Verdigris))
        .collect();
    for (q, (x, z)) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)]
        .into_iter()
        .enumerate()
    {
        for i in 0..3 {
            let d = 2.6 + 1.7 * f64::from(i);
            let y = s.ridge - (d / (r + 1.2)) * (s.ridge - l.wall - 0.65);
            let at = v3(x * d, y - 0.3, zc + z * d);
            m.block(
                at - v3(0.5, 1.2, 0.5),
                at + v3(0.5, 0.3, 0.5),
                0.05,
                Stuff::Lead,
            );
            m.place(
                saints[(q + i as usize) % 4],
                at + DVec3::Y * 0.3,
                DMat3::from_rotation_y(x.atan2(z)),
                DVec3::splat(3.4),
            );
        }
    }
    m.bears = was;

    // floor, choir steps and altar
    let outline = footprint(s);
    m.once(
        plan_solid(&outline, &[v2(0.0, -0.9), v2(0.0, 0.0)]),
        Stuff::Paving,
    );
    let mut steps = crate::building_pieces::PieceMesh::default();
    for i in 0..3 {
        let e = 0.45 * f64::from(i);
        join(
            &mut steps,
            &soft_box(
                v3(-3.6 + e, 0.16 * f64::from(i), ze - 1.8 + e),
                v3(3.6 - e, 0.16 * f64::from(i + 1), ze + 2.8 - e),
                0.01,
            ),
        );
    }
    m.once(steps, Stuff::Paving);
    m.block(
        v3(-1.6, 0.48, ze - 0.2),
        v3(1.6, 1.50, ze + 0.9),
        0.02,
        Stuff::Marble,
    );
    m.storeys.push(Storey {
        outline,
        holes: vec![],
        elevation: 0.0,
        height: s.vault,
    });
    Ok(model)
}

impl Levels {
    fn aisle_top(&self, s: &CathedralSpec) -> f64 {
        s.aisle_height.min(self.trib[0])
    }
}

/// Outline of the floor as (x, -z), anticlockwise.
fn footprint(s: &CathedralSpec) -> Vec<DVec2> {
    let (f, w) = (s.front * 0.5, s.width() * 0.5);
    let (r, zc, tw) = (
        s.nave * 0.5 + 2.0 * s.aisle + s.chapel,
        s.crossing(),
        s.transept * 0.5,
    );
    let a = s.transept_length * 0.5;
    let mut half = vec![v2(f, 2.3), v2(f, s.tower_depth), v2(w, s.tower_depth)];
    if a > w + 0.2 {
        half.extend([
            v2(w, zc - tw),
            v2(a, zc - tw),
            v2(a, zc + tw),
            v2(w, zc + tw),
        ]);
    }
    half.push(v2(w, s.choir_end()));
    let mut p = half.clone();
    let n = s.apse_bays * 2;
    p.extend((1..n).map(|i| {
        let a = PI * f64::from(i) / f64::from(n);
        v2(r * a.cos(), s.choir_end() + r * a.sin())
    }));
    p.extend(half.into_iter().rev().map(|q| v2(-q.x, q.y)));
    p
}

/// Bays in each arm of the transept, and the length of one.
fn arms(s: &CathedralSpec) -> (u32, f64) {
    let arm = (s.transept_length - s.nave) * 0.5;
    let k = (arm / s.aisle.min(s.bay * 1.05)).round().max(1.0);
    (k as u32, arm / k)
}

/// The high vaults of a cathedral in the order they are built, for painters. Their pieces are the
/// ones with a vault's tints above [`VaultSpec::supports`].
pub fn high_vaults(s: &CathedralSpec) -> Vec<VaultSpec> {
    let l = Levels::new(s);
    let (arm_bays, ab) = arms(s);
    let mut out = Vec::new();
    let r = s.nave * 0.5 - 0.6;
    let (zc, ze, tw) = (-s.crossing(), -s.choir_end(), s.transept * 0.5);
    let h = s.vault - l.ribs;
    let base = VaultSpec {
        supports: vec![],
        crown: DVec3::ZERO,
        sides: vec![],
        rib: v2(0.46, 0.42),
        thick: 0.25,
        rows: 10,
        swell: 0.22,
        closed: true,
        stuff: ROCK,
    };
    let p = |x: f64, z: f64| v3(x, l.ribs, z);
    // rises: along the walls stilted, across the nave full
    let wall = [h - 0.35, (h * 0.34).max(0.0)];
    let across = [h - 0.12, 0.0];
    let mut strip = |z0: f64, z1: f64, n: u32| {
        let len = (z0 - z1) / f64::from(n);
        let mut i = 0;
        while i < n {
            let k = if i + 1 < n { 2 } else { 1 };
            let (a, b) = (z0 - len * f64::from(i), z0 - len * f64::from(i + k));
            let mid = (a + b) * 0.5;
            let (supports, sides) = if k == 2 {
                (
                    vec![p(-r, a), p(r, a), p(r, mid), p(r, b), p(-r, b), p(-r, mid)],
                    vec![across, wall, wall, across, wall, wall],
                )
            } else {
                (
                    vec![p(-r, a), p(r, a), p(r, b), p(-r, b)],
                    vec![across, wall, across, wall],
                )
            };
            out.push(VaultSpec {
                supports,
                sides,
                crown: v3(0.0, s.vault, mid),
                ..base.clone()
            });
            i += k;
        }
    };
    strip(-2.8, -s.tower_depth, 1);
    strip(-s.tower_depth, zc + tw, s.nave_bays);
    strip(zc + tw, zc - tw, 1);
    strip(zc - tw, ze, s.choir_bays);
    // apse: ribs from every pier to one boss
    let n = s.apse_bays;
    let supports = (0..=n)
        .map(|i| {
            let a = PI * f64::from(i) / f64::from(n);
            p(r * a.cos(), ze - r * a.sin())
        })
        .collect();
    out.push(VaultSpec {
        supports,
        sides: vec![wall; n as usize],
        crown: v3(0.0, s.vault, ze),
        closed: false,
        ..base.clone()
    });
    // arms
    let q = tw - 0.6;
    for e in [-1.0, 1.0] {
        for i in 0..arm_bays {
            let x = [f64::from(i), f64::from(i + 1)].map(|i| s.nave * 0.5 + ab * i);
            let (a, b) = if e > 0.0 {
                (x[0], x[1])
            } else {
                (-x[1], -x[0])
            };
            out.push(VaultSpec {
                supports: vec![p(a, zc + q), p(b, zc + q), p(b, zc - q), p(a, zc - q)],
                sides: vec![wall, across, wall, across],
                crown: v3((a + b) * 0.5, s.vault, zc),
                ..base.clone()
            });
        }
    }
    out
}

fn roofs(m: &mut BuildingModel, kit: &Kit, s: &CathedralSpec, l: &Levels) {
    let (zc, ze, tw) = (-s.crossing(), -s.choir_end(), s.transept * 0.5);
    let e = s.nave * 0.5 + 0.55;
    let y = l.wall + 0.66;
    let z0 = -s.tower_depth + 0.1;
    let sheet = 0.85;
    for k in [-1.0, 1.0] {
        lead_slope(
            m,
            [v3(k * e, y, z0), v3(k * e, y, ze)],
            [v3(0.0, s.ridge, z0), v3(0.0, s.ridge, ze)],
            sheet,
        );
        let end = k * (s.transept_length * 0.5 - 0.3);
        for f in [-1.0, 1.0] {
            let q = zc + f * (tw + 0.55);
            lead_slope(
                m,
                [v3(k * e, y, q), v3(end, y, q)],
                [v3(k * 0.1, s.ridge, zc), v3(end, s.ridge, zc)],
                sheet,
            );
        }
    }
    let n = s.apse_bays;
    let at = |i: u32| {
        let a = PI * f64::from(i) / f64::from(n);
        v3(e * a.cos(), y, ze - e * a.sin())
    };
    for i in 0..n {
        lead_slope(m, [at(i), at(i + 1)], [v3(0.0, s.ridge, ze); 2], sheet);
    }
    // crest along the ridge
    let was = m.bears;
    m.bears = false;
    let k = ((z0 - ze) / 0.9) as u32;
    let crest = m.shape(finial(), Stuff::Lead);
    for i in 0..k {
        let z = z0 - 0.45 - 0.9 * f64::from(i);
        if (z - zc).abs() > 4.0 {
            m.place(
                crest,
                v3(0.0, s.ridge, z),
                DMat3::IDENTITY,
                DVec3::splat(0.85),
            );
        }
    }
    m.bears = was;
    // oak frame
    let (run, rise) = (z0 - ze, s.ridge - y);
    for i in 0..=(run / 3.2) as u32 {
        truss(
            m,
            v3(0.0, y, z0 - 0.6 - 3.2 * f64::from(i)),
            DVec3::X,
            e,
            rise,
        );
    }
    let arm = s.transept_length * 0.5 - e;
    for k in [-1.0, 1.0] {
        for i in 0..(arm / 3.2) as u32 {
            truss(
                m,
                v3(k * (e + 1.4 + 3.2 * f64::from(i)), y, zc),
                DVec3::Z,
                tw + 0.55,
                rise,
            );
        }
    }
    // gable between the towers
    let c = axis_cell(v3(0.0, 0.0, z0), DVec3::Z);
    let h = s.ridge + 0.9 - y;
    let k = (h / 0.7).round();
    for i in 0..k as u32 {
        let q = [i, i + 1].map(|i| f64::from(i) / k);
        let mut p = vec![
            v2(-(e + 0.3) * (1.0 - q[0]), y + h * q[0]),
            v2((e + 0.3) * (1.0 - q[0]), y + h * q[0]),
            v2((e + 0.3) * (1.0 - q[1]), y + h * q[1]),
            v2(-(e + 0.3) * (1.0 - q[1]), y + h * q[1]),
        ];
        p.dedup_by(|a, b| a.distance(*b) < 0.02);
        panels(m, |m| {
            stone(m, &c, &p, [0.0, 0.8], 0.0, ROCK);
        });
    }
    panels(m, |m| {
        m.block(
            v3(-s.nave * 0.5 - 0.6, s.vault + 0.6, z0),
            v3(s.nave * 0.5 + 0.6, y, z0 + 0.8),
            0.0,
            ROCK,
        );
    });
    gable(m, kit, &c, 0.0, y, e + 0.3, h, 1.0);
}
