// SPDX-License-Identifier: MPL-2.0
//! The Palace of Fine Arts, San Francisco, 1915, as rebuilt in concrete in 1964-74 to Bernard
//! Maybeck's design (`foreplay-polyamour::fair_palace_of_fine_arts`).
//!
//! Licensed under `MPL-2.0`.
//!
//! What it is, after the National Register nomination (NPS, npgallery asset
//! 51817f34-fdb5-4b0f-b8cd-f7561356cc1e, 2004) and the HABS record CAL,38-SANFRA,77:
//! an open octagonal rotunda 160 ft across, its dome 162 ft above the floor, on eight piers
//! triangular in plan; eight pairs of russet Corinthian columns outside, one column inside on
//! each pier; angled impost blocks with a rinceau; an attic of eight relief panels between niches
//! with giant figures, volutes and paired urns; a cushion ring with a guilloche under the dome;
//! polygonal coffers inside; a high podium with giant ovoid urns.
//!
//! The height of the dome: older books give 135 ft, the nomination and SAH Archipedia 162 ft. A
//! camera fitted to photo "Palace of Fine Arts - March 2018 (1460)" (Wikimedia Commons) on 25
//! points gives the wall face of the octagon at 20.1 m from the middle when the apex is 49.4 m
//! up; then the corners of the entablature blocks lie 24.4 m out, which is 160 ft across. With a
//! 135 ft dome the same photograph would make the rotunda 133 ft wide. So both 160 and 162 ft hold.
//!
//! Every measure marked "est." below was read off that photograph with the fitted camera (error
//! about 0.2 m) or, where it says so, off a close-up by comparing with the column.
//!
//! Y is up, the middle of the rotunda floor is the origin; +Z looks east over the lagoon, +X north.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_pieces::{PieceLod, PieceMesh};
use crate::building_trim::{join, soft_box};
use crate::classical::*;
use crate::classical_column::{ColumnSpec, lods, stand_column};
use crate::classical_run::{Run, yaw_of};
pub use crate::fair_palace_colonnade::ColonnadeSpec;
use crate::fair_palace_colonnade::{carved, colonnades, hall, round_the_rotunda};
use crate::fair_palace_dome as dome;
use crate::fair_palace_figures::{self as figures, figure_lods};
use crate::fair_palace_ornament::*;
use crate::landmark_set::{Landmark, built};
use crate::roman_arch::{
    ArcadeSpec, ArchRing, BarrelSpec, Cell, arcade_bay, arch_ring, barrel_vault, outward, prism,
    wall_bay,
};
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

/// The entablature breaks forward over each outer column by this, m; est. from "Palace 27".
const BREAK: f64 = 0.34;

/// Half the angle of a side of the octagon.
const H: f64 = PI / 8.0;

/// Colour sets of [`Stuff::Concrete`] and [`Stuff::Plaster`] pieces.
pub mod tint {
    /// Buff concrete like travertine.
    pub const BUFF: f32 = 0.0;
    /// Russet columns, after Numidian marble.
    pub const RUSSET: f32 = 1.0;
    /// Tops of cornices and the outer dome: pale, washed by the rain.
    pub const PALE: f32 = 2.0;
    /// Columns of the colonnades, ochre.
    pub const OCHRE: f32 = 4.0;
    /// Ribs of the dome inside: dark brown plaster. On `Stuff::Plaster`.
    pub const UMBER: f32 = 0.0;
    /// Panels of the dome inside: cream. On `Stuff::Plaster`.
    pub const CREAM: f32 = 1.0;
}

/// Measures of the rotunda in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RotundaSpec {
    /// Across the corners of the entablature blocks: 160 ft (nomination).
    pub across: f64,
    /// Floor to the top of the dome: 162 ft (nomination).
    pub height: f64,
    /// Lower diameter of the outer columns; est.
    pub column: f64,
}

impl Default for RotundaSpec {
    fn default() -> Self {
        Self {
            across: 160.0 * 0.3048,
            height: 162.0 * 0.3048,
            column: 1.86,
        }
    }
}

/// Heights and plan distances that follow from a [`RotundaSpec`].
#[derive(Clone, Copy, Debug)]
pub struct Lines {
    /// From the middle to the wall face of a side; est. 20.0 m.
    pub wall: f64,
    /// The entablature block stands out from the wall by this; est. 2.55 m.
    pub block: f64,
    /// Length of the block along the wall from the corner of the wall; est. 2.75 m.
    pub block_end: f64,
    pub podium: f64,
    /// Foot of the column bases.
    pub column_foot: f64,
    pub column_top: f64,
    /// Top of the main cornice.
    pub cornice: f64,
    pub attic: f64,
    /// Foot of the visible dome and its radius there.
    pub dome_foot: f64,
    pub dome_radius: f64,
    /// Radius of the arches, their springing, and the top of the impost under it.
    pub arch: f64,
    pub spring: f64,
    pub impost: f64,
    /// From the middle to the inner plane of the arches.
    pub inner: f64,
    /// Foot of the inner dome.
    pub ceiling: f64,
    pub top: f64,
}

impl RotundaSpec {
    pub fn lines(&self) -> Lines {
        // plan sizes go with the width, heights with the height
        let k = self.across * 0.5 / 24.384;
        let y = self.height / 49.3776;
        let arch = 5.0 * k;
        Lines {
            wall: 20.0 * k,
            block: (24.384 * H.cos() - 20.0) * k,
            block_end: 2.75 * k,
            podium: 5.6 * y,
            column_foot: 7.9 * y,
            column_top: 24.4 * y,
            cornice: 28.1 * y,
            attic: 35.2 * y,
            dome_foot: 41.2 * y,
            dome_radius: 14.2 * k,
            arch,
            spring: 23.5 * y - arch,
            impost: 17.55 * y,
            inner: arch / H.tan(),
            ceiling: 24.9 * y,
            top: self.height,
        }
    }
}

/// Places every piece of `part` once for each turn about the Y axis, with one set of shapes.
pub(crate) fn repeat(m: &mut BuildingModel, part: &BuildingModel, yaws: impl Iterator<Item = f64>) {
    let base = m.shapes.len() as u32;
    m.shapes.extend_from_slice(&part.shapes);
    for yaw in yaws {
        let t = DMat3::from_rotation_y(yaw);
        for p in &part.pieces {
            let c = [0, 1, 2, 3].map(|k| t * DVec3::from([0, 1, 2].map(|r| f64::from(p.m[r][k]))));
            let mut q = *p;
            q.m = [0, 1, 2].map(|r| c.map(|v| v[r] as f32));
            q.shape += base;
            q.seed = p
                .seed
                .wrapping_add((yaw * 1.0e4) as u32)
                .wrapping_mul(0x9e37_79b1);
            m.pieces.push(q);
        }
    }
}

/// Plan of one pier, its corner on +Z.
#[derive(Clone, Copy)]
struct Corner {
    wall: f64,
}
impl Corner {
    /// Outward normal and the direction into the bay of the wall on one side (+1 = towards +X).
    fn face(side: f64) -> (DVec3, DVec3) {
        let (s, c) = H.sin_cos();
        (v3(side * s, 0.0, c), v3(side * c, 0.0, -s))
    }
    /// Point `along` the wall from its corner and `out` in front of it.
    fn at(&self, side: f64, along: f64, out: f64) -> DVec3 {
        let (n, t) = Self::face(side);
        n * (self.wall + out) + t * (along - self.wall * H.tan())
    }
    /// Corner of the wall moved out by `out`.
    fn tip(&self, out: f64) -> DVec3 {
        v3(0.0, 0.0, (self.wall + out) / H.cos())
    }
    /// Line from the middle of the left bay to the middle of the right one, stepping out round the
    /// pier by `out` over the length `end`.
    fn line(&self, out: f64, end: f64, y: f64) -> Run {
        let half = self.wall * H.tan();
        let p = [
            self.at(-1.0, half, 0.0),
            self.at(-1.0, end, 0.0),
            self.at(-1.0, end, out),
            self.tip(out),
            self.at(1.0, end, out),
            self.at(1.0, end, 0.0),
            self.at(1.0, half, 0.0),
        ];
        Run::new(p.map(|q| q + DVec3::Y * y).to_vec(), false)
    }
}

impl Corner {
    /// The line of the entablature: it breaks forward over each of the two columns by `step` and
    /// runs back between them round the ridge ("Palace of Fine Arts 27", Wikimedia Commons).
    fn broken(&self, out: f64, end: f64, width: f64, step: f64, y: f64) -> Run {
        let half = self.wall * H.tan();
        let mut p = vec![];
        for (side, rev) in [(-1.0, false), (1.0, true)] {
            let mut q = vec![
                self.at(side, half, 0.0),
                self.at(side, end, 0.0),
                self.at(side, end, out),
                self.at(side, end - width, out),
                self.at(side, end - width, out - step),
            ];
            if rev {
                q.reverse();
                p.push(self.tip(out - step));
            }
            p.extend(q);
        }
        Run::new(p.into_iter().map(|q| q + DVec3::Y * y).collect(), false)
    }
}

/// Runs a moulding along a line in stones of about `size`. Points are (out, up) from bottom to top
/// of the front; it reaches `back` behind the line.
pub(crate) fn moulding(
    m: &mut BuildingModel,
    run: &Run,
    front: &[DVec2],
    back: f64,
    size: f64,
    stuff: Stuff,
) {
    let mut p = soften(front, 0.012);
    p.insert(0, v2(-back, front[0].y));
    p.push(v2(-back, front[front.len() - 1].y));
    for (a, b) in run.stones(size, &[]) {
        m.once(run_profile(&p, &run.frames(a, b), false), stuff);
    }
}

/// Lays a band on every straight part of a line. `out` in front of the line, `up` over it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn band_along(
    m: &mut BuildingModel,
    b: &mut Bands,
    kind: Band,
    run: &Run,
    out: f64,
    up: f64,
    h: f64,
    pitch: f64,
    lean: f64,
    stuff: Stuff,
) {
    for s in run.stretches() {
        let (e0, e1) = (s.turns[0], s.turns[1]);
        // at right-angled and blunt corners alike the moved line grows by out * tan(half turn)
        let grow = |e: f64, at: f64| {
            if e == 0.0 {
                return 0.0;
            }
            let (_, o0) = run.at(at - 1e-4);
            let (_, o1) = run.at(at + 1e-4);
            e * out * ((1.0 - o0.dot(o1)) / (1.0 + o0.dot(o1))).max(0.0).sqrt()
        };
        let (p0, o) = run.at(s.from + 1e-6);
        let (p1, _) = run.at(s.to - 1e-6);
        let d = (p1 - p0).normalize_or_zero();
        let a = p0 - d * grow(e0, s.from) + o * out + DVec3::Y * up;
        let c = p1 + d * grow(e1, s.to) + o * out + DVec3::Y * up;
        if (c - a).dot(d) > 0.05 {
            b.lay(m, kind, a, c, o, h, pitch, lean, stuff);
        }
    }
}

/// Square-cut bracket under a cornice with a moulded cap, `w` wide, top at Y = 0, standing out
/// from Z = 0 by `d`.
pub(crate) fn mutule(w: f64, h: f64, d: f64) -> PieceMesh {
    let mut m = soft_box(v3(-w * 0.5, -h, -0.02), v3(w * 0.5, -h * 0.24, d), 0.012);
    join(
        &mut m,
        &soft_box(
            v3(-w * 0.58, -h * 0.26, -0.02),
            v3(w * 0.58, 0.0, d + w * 0.08),
            0.010,
        ),
    );
    m
}

/// The whole entablature of the outside: along the bays a plain sunk frieze, round the piers the
/// impost blocks with their rinceau.
fn entablature(m: &mut BuildingModel, b: &mut Bands, c: &Corner, l: &Lines) {
    let st = Stuff::Concrete;
    let y0 = l.column_top;
    let h = l.cornice - y0;
    // the ridge between the columns lies on the published width; the blocks over the columns
    // stand forward of it
    let (width, step) = (2.30, BREAK);
    let front = l.block + step;
    let run = c.broken(front, l.block_end, width, step, y0);
    m.bears = true;
    // architrave: two flat bands and the bed of the egg moulding, est. from the photograph
    moulding(
        m,
        &run,
        &[
            v2(0.0, 0.0),
            v2(0.0, h * 0.085),
            v2(0.03, h * 0.09),
            v2(0.03, h * 0.185),
            v2(0.06, h * 0.19),
            v2(0.10, h * 0.262),
            v2(0.16, h * 0.268),
            v2(0.16, h * 0.30),
            v2(0.0, h * 0.31),
        ],
        0.45,
        2.6,
        st,
    );
    band_along(
        m,
        b,
        Band::Egg,
        &run,
        0.075,
        h * 0.195,
        h * 0.062,
        0.22,
        0.0,
        st,
    );
    // frieze
    moulding(
        m,
        &run,
        &[v2(0.0, h * 0.31), v2(0.0, h * 0.66)],
        0.45,
        1.8,
        st,
    );
    // bed mould, soffit, corona and gutter
    m.bears = false;
    let o = 0.80;
    let mut p = vec![
        v2(0.0, h * 0.66),
        v2(0.02, h * 0.665),
        v2(0.02, h * 0.725),
        v2(0.10, h * 0.73),
        v2(0.10, h * 0.815),
        v2(o - 0.10, h * 0.815),
        v2(o - 0.10, h * 0.822),
        v2(o - 0.04, h * 0.822),
        v2(o - 0.04, h * 0.808),
        v2(o, h * 0.808),
        v2(o, h * 0.90),
        v2(o + 0.03, h * 0.905),
        v2(o + 0.03, h * 0.918),
    ];
    p.extend(s_curve(
        v2(o + 0.03, h * 0.918),
        v2(o + 0.16, h * 0.985),
        false,
    ));
    p.push(v2(o + 0.16, h));
    moulding(m, &run, &p, 0.45, 1.5, st);
    band_along(
        m,
        b,
        Band::Egg,
        &run,
        0.035,
        h * 0.67,
        h * 0.055,
        0.24,
        0.0,
        st,
    );
    band_along(
        m,
        b,
        Band::Palmette,
        &run,
        o + 0.045,
        h * 0.921,
        h * 0.070,
        0.30,
        0.50,
        st,
    );
    band_along(
        m,
        b,
        Band::Fret,
        &run,
        o - 0.012,
        h * 0.825,
        h * 0.058,
        h * 0.075,
        0.0,
        st,
    );
    band_along(
        m,
        b,
        Band::Bead,
        &run,
        0.028,
        h * 0.150,
        h * 0.026,
        0.13,
        0.0,
        st,
    );
    let mu = m.shape(mutule(0.42, h * 0.085, o * 0.62), st);
    for (p, out, _) in run.spread(0.86, 0.10) {
        m.stand(mu, p + DVec3::Y * h * 0.815, yaw_of(out));
    }
    // the scrolls on the block only; the bays get a frame round their plain field
    for s in run.stretches() {
        let mid = (s.from + s.to) * 0.5;
        let (p, _) = run.at(mid);
        let far = p.x.hypot(p.z);
        let len = s.to - s.from;
        let (a, o) = run.at(s.from + 1e-6);
        let (z, _) = run.at(s.to - 1e-6);
        if len < 0.5 {
            continue;
        }
        if far * H.cos() > l.wall + l.block * 0.30 {
            let r = h * 0.29;
            b.lay(
                m,
                Band::Rinceau,
                a + o * 0.012 + DVec3::Y * h * 0.335,
                z + o * 0.012 + DVec3::Y * h * 0.335,
                o,
                r,
                r * 1.02,
                0.0,
                st,
            );
        } else {
            let inner = if run.at(s.from + 1e-6).0.x < 0.0 && s.from < 0.1 {
                [0.0, len - 0.35]
            } else {
                [0.35, len]
            };
            let d = (z - a).normalize_or_zero();
            for (y, t) in [(h * 0.335, 0.045), (h * 0.625, 0.045)] {
                let (p, q) = (
                    a + d * inner[0] + DVec3::Y * y,
                    a + d * inner[1] + DVec3::Y * y,
                );
                let r = Run::new(vec![p, q], false);
                moulding(
                    m,
                    &r,
                    &[
                        v2(0.0, -t),
                        v2(0.035, -t * 0.8),
                        v2(0.035, t * 0.8),
                        v2(0.0, t),
                    ],
                    0.02,
                    3.0,
                    st,
                );
            }
            let x = if inner[0] > 0.0 {
                a + d * inner[0]
            } else {
                a + d * inner[1]
            };
            let along = d * 0.045;
            m.once(
                outward(prism_between(
                    x - along,
                    x + along,
                    o,
                    [h * 0.335, h * 0.625],
                    0.035,
                )),
                st,
            );
        }
    }
    // what the block is made of between the columns and the wall, with a sunk panel below
    let y1 = l.cornice - 0.02;
    let plan = |out: f64, end: f64| -> Vec<DVec2> {
        [
            c.at(-1.0, end, -0.4),
            c.at(-1.0, end, out),
            c.tip(out),
            c.at(1.0, end, out),
            c.at(1.0, end, -0.4),
            c.tip(-0.4),
        ]
        .iter()
        .map(|p| v2(p.x, -p.z))
        .collect()
    };
    let q = plan(l.block - 0.40, l.block_end - 0.44);
    m.bears = true;
    m.once(outward(flat_solid(&q, y0 + 0.16, y1)), st);
    // weathered top, pale
    m.bears = false;
    m.tint = tint::PALE;
    let lead = o + 0.13;
    m.once(
        outward(flat_solid(
            &plan(l.block + lead, l.block_end + lead),
            l.cornice,
            l.cornice + 0.05,
        )),
        st,
    );
    for side in [-1.0, 1.0] {
        let (a, z) = (l.block_end - width - lead, l.block_end + lead);
        let mut q = vec![
            c.at(side, a, l.block),
            c.at(side, a, front + lead),
            c.at(side, z, front + lead),
            c.at(side, z, l.block),
        ];
        if side > 0.0 {
            q.reverse();
        }
        let q: Vec<DVec2> = q.iter().map(|p| v2(p.x, -p.z)).collect();
        m.once(
            outward(flat_solid(&q, l.cornice + 0.002, l.cornice + 0.052)),
            st,
        );
    }
    for side in [-1.0, 1.0] {
        let half = l.wall * H.tan();
        let mut q = vec![
            c.at(side, l.block_end + lead, -0.4),
            c.at(side, l.block_end + lead, lead),
            c.at(side, half, lead),
            c.at(side, half, -0.4),
        ];
        if side < 0.0 {
            q.reverse();
        }
        let q: Vec<DVec2> = q.iter().map(|p| v2(p.x, -p.z)).collect();
        m.once(outward(flat_solid(&q, l.cornice, l.cornice + 0.05)), st);
    }
    m.tint = tint::BUFF;
}

/// Upright bar of a frame on a wall that looks along `o`.
fn prism_between(a: DVec3, b: DVec3, o: DVec3, y: [f64; 2], d: f64) -> PieceMesh {
    let rows: Vec<Vec<DVec3>> = [y[0], y[1]]
        .iter()
        .map(|y| {
            [a - o * 0.02, a + o * d, b + o * d, b - o * 0.02]
                .map(|p| v3(p.x, p.y + y, p.z))
                .to_vec()
        })
        .collect();
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[0], -DVec3::Y));
    join(&mut m, &lid(&rows[1], DVec3::Y));
    m
}

/// Slab with an outline as `(x, -z)` between two heights.
pub(crate) fn flat_solid(q: &[DVec2], y0: f64, y1: f64) -> PieceMesh {
    let rows: Vec<Vec<DVec3>> = [y0, y1]
        .iter()
        .map(|&y| q.iter().map(|p| v3(p.x, y, -p.y)).collect())
        .collect();
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[0], -DVec3::Y));
    join(&mut m, &lid(&rows[1], DVec3::Y));
    m
}

/// The pair of outer columns on their pedestal, and the podium below it.
fn columns_and_podium(
    m: &mut BuildingModel,
    b: &mut Bands,
    c: &Corner,
    l: &Lines,
    s: &RotundaSpec,
    woman: Option<u32>,
) {
    let st = Stuff::Concrete;
    let d = s.column;
    // each column stands in front of its own wall face
    let out = l.block + BREAK - d * 0.5 * Order::Corinthian.canon().top;
    let along = l.block_end - d * 0.5 * Order::Corinthian.canon().top - 0.10;
    m.bears = true;
    m.tint = tint::RUSSET;
    let mut spec = ColumnSpec::new(Order::Corinthian, d, st);
    spec.height = Some(l.column_top - l.column_foot);
    let shapes = carved(m, &spec, false);
    for side in [-1.0, 1.0] {
        let p = c.at(side, along, out) + DVec3::Y * l.column_foot;
        let ids = stand_column(m, &shapes, p, yaw_of(Corner::face(side).0), DVec3::ONE);
        // base and capital are buff
        m.pieces[ids[0] as usize].tint = tint::BUFF;
        m.pieces[ids[ids.len() - 1] as usize].tint = tint::BUFF;
        if let Some(w) = woman {
            m.tint = tint::BUFF;
            m.bears = false;
            for q in 0..4 {
                let t =
                    DMat3::from_rotation_y(yaw_of(Corner::face(side).0) + FRAC_PI_2 * f64::from(q));
                let foot = l.column_top - d * (7.0 / 6.0 - 0.08) - l.column_foot;
                m.place(
                    w,
                    p + DVec3::Y * foot + t * (DVec3::Z * d * 0.505),
                    t,
                    DVec3::splat(d * 1.04),
                );
            }
            m.tint = tint::RUSSET;
            m.bears = true;
        }
    }
    m.tint = tint::BUFF;
    // pedestal: one block that follows the corner
    let (e, f) = (along + d * 0.70, out + d * 0.70);
    let ring = |o: f64, y: f64| {
        vec![
            c.at(-1.0, e + o, -0.3),
            c.at(-1.0, e + o, f + o),
            c.tip(f + o),
            c.at(1.0, e + o, f + o),
            c.at(1.0, e + o, -0.3),
        ]
        .into_iter()
        .map(|p| p + DVec3::Y * y)
        .collect::<Vec<_>>()
    };
    let h = l.column_foot - l.podium;
    let q: Vec<DVec2> = ring(-0.02, 0.0).iter().map(|p| v2(p.x, -p.z)).collect();
    let mut q6 = q;
    let inner = c.tip(-0.3);
    q6.push(v2(inner.x, -inner.z));
    m.once(outward(flat_solid(&q6, l.podium, l.column_foot)), st);
    let run = Run::new(ring(0.0, l.podium), false);
    let mut p = vec![v2(0.34, 0.0), v2(0.34, h * 0.17), v2(0.30, h * 0.18)];
    p.extend(round(0.20, h * 0.18, h * 0.27));
    p.extend(s_curve(v2(0.20, h * 0.28), v2(0.0, h * 0.40), false));
    p.push(v2(0.0, h * 0.70));
    p.extend(s_curve(v2(0.0, h * 0.70), v2(0.16, h * 0.84), true));
    p.extend([v2(0.20, h * 0.85), v2(0.20, h * 0.96), v2(0.17, h)]);
    moulding(m, &run, &p, 0.05, 2.2, st);
    // sunk flutes on the die
    let half = l.wall * H.tan();
    let _ = half;

    // podium: coursed walls with a key band under the coping, est. 4.2 m in front of the wall
    let far = 3.95 * l.wall / 20.0 + 0.25;
    let end = l.wall * H.tan() - l.arch - 0.02;
    let pts = |o: f64, y: f64| {
        vec![
            c.at(-1.0, end + o, -0.2),
            c.at(-1.0, end + o, far + o),
            c.tip(far + o),
            c.at(1.0, end + o, far + o),
            c.at(1.0, end + o, -0.2),
        ]
        .into_iter()
        .map(|p| p + DVec3::Y * y)
        .collect::<Vec<_>>()
    };
    let top = l.podium;
    let mut q: Vec<DVec2> = pts(-0.5, 0.0).iter().map(|p| v2(p.x, -p.z)).collect();
    let inner = c.tip(-0.2);
    q.push(v2(inner.x, -inner.z));
    m.once(outward(flat_solid(&q, 0.0, top)), st);
    let line = pts(0.0, 0.0);
    for w in line.windows(2) {
        let cell = Cell::flat(w[0], w[1]);
        let mut cell = cell;
        // mitred where two faces meet
        let n = cell.out();
        let corner = c.tip(far);
        for (p, side) in [(w[0], &mut cell.na), (w[1], &mut cell.nb)] {
            if p.distance(corner) < 0.01 {
                *side = v3(0.0, 0.0, 1.0 / H.cos());
            }
        }
        let _ = n;
        wall_bay(
            m,
            &cell,
            [top * 0.125, top * 0.74],
            0.52,
            v2(1.55, 0.86),
            None,
            0.008,
            st,
            &|_| true,
        );
        wall_bay(
            m,
            &cell,
            [top * 0.74, top * 0.90],
            0.52,
            v2(2.4, 1.0),
            None,
            0.005,
            st,
            &|_| true,
        );
    }
    let run = Run::new(pts(0.0, 0.0), false);
    let mut p = vec![v2(0.20, 0.0), v2(0.20, top * 0.07), v2(0.17, top * 0.075)];
    p.extend(s_curve(v2(0.16, top * 0.08), v2(0.02, top * 0.12), false));
    p.push(v2(0.0, top * 0.125));
    moulding(m, &run, &p, 0.5, 2.0, st);
    let mut p = vec![v2(0.0, top * 0.90), v2(0.04, top * 0.905)];
    p.extend(round(0.05, top * 0.907, top * 0.93));
    p.extend([
        v2(0.22, top * 0.94),
        v2(0.24, top * 0.945),
        v2(0.24, top * 0.985),
        v2(0.20, top),
    ]);
    moulding(m, &run, &p, 0.5, 2.0, st);
    // key and roses under the coping, on the two long faces between corner strips
    for side in [-1.0, 1.0] {
        let (n, _) = Corner::face(side);
        let (a, z) = (
            c.at(side, -(far) * H.tan() + 0.75, far + 0.006),
            c.at(side, end - 1.25, far + 0.006),
        );
        let (a, z) = if side < 0.0 { (z, a) } else { (a, z) };
        b.lay(
            m,
            Band::Fret,
            a + DVec3::Y * top * 0.765,
            z + DVec3::Y * top * 0.765,
            n,
            top * 0.105,
            top * 0.15,
            0.0,
            st,
        );
        // roses set into the key, est. 1.7 m apart
        let medal = m.shape_lods(
            lods(rose(0.24, 2), rose(0.24, 1), rose(0.24, 0), [120.0, 40.0]),
            st,
        );
        let span = a.distance(z);
        let k = (span / 1.7).round();
        for i in 0..k as usize {
            let q = a.lerp(z, (i as f64 + 0.5) / k) + DVec3::Y * top * 0.8175;
            m.stand(medal, q + n * 0.06, yaw_of(n));
        }
        for (y, t) in [(top * 0.752, 0.02), (top * 0.885, 0.02)] {
            moulding(
                m,
                &Run::new(vec![a + DVec3::Y * y, z + DVec3::Y * y], false),
                &[v2(0.0, -t), v2(0.04, -t), v2(0.04, t), v2(0.0, t)],
                0.02,
                3.0,
                st,
            );
        }
        // the strip at the passage end stands out a little and has a sunk panel
        let (p, q) = (c.at(side, end - 1.05, far), c.at(side, end + 0.03, far));
        let (p, q) = if side < 0.0 { (q, p) } else { (p, q) };
        m.once(
            outward(prism_between(p, q, n, [top * 0.125, top * 0.90], 0.07)),
            st,
        );
    }
    // two urns at each passage, the taller in front, est. 3.4 m and 3.1 m from the photograph
    let u = m.shape_lods(lods(urn(2), urn(1), urn(0), [220.0, 60.0]), st);
    m.bears = false;
    for side in [-1.0, 1.0] {
        let yaw = yaw_of(Corner::face(side).0);
        for (al, o, h) in [
            (end - 0.70, far - 0.80, 3.40),
            (end - 0.62, far - 3.05, 3.10),
        ] {
            let at = c.at(side, al, o) + DVec3::Y * top;
            let k = m.shape(
                soft_box(v3(-0.52, 0.0, -0.52), v3(0.52, 0.22, 0.52), 0.02),
                st,
            );
            m.stand(k, at, yaw);
            m.place(
                u,
                at + DVec3::Y * 0.22,
                DMat3::from_rotation_y(yaw + 0.35),
                v3(h * 0.84, h, h * 0.84),
            );
        }
    }
    // a round planter on the ground beside every passage
    let tub = m.shape(pot(0.85, 0.95, 40), st);
    for side in [-1.0, 1.0] {
        m.stand(tub, tub_place(c, l, side), 0.0);
    }
    m.bears = true;
}

fn tub_place(c: &Corner, l: &Lines, side: f64) -> DVec3 {
    c.at(
        side,
        l.wall * H.tan() - l.arch - 1.0,
        3.95 * l.wall / 20.0 + 1.75,
    ) - DVec3::Y * 0.03
}

/// Tops of the earth in the sixteen planters round the rotunda, for the planting.
pub fn planters(s: &RotundaSpec) -> Vec<DVec3> {
    let l = s.lines();
    let c = Corner { wall: l.wall };
    (0..8)
        .flat_map(|i| {
            let t = DMat3::from_rotation_y(FRAC_PI_4 * (f64::from(i) + 0.5));
            [-1.0, 1.0].map(|side| t * tub_place(&c, &l, side) + DVec3::Y * 0.76)
        })
        .collect()
}

/// The attic: jambs and niches over the piers, panels over the bays, urns and volutes.
fn attic(
    m: &mut BuildingModel,
    b: &mut Bands,
    c: &Corner,
    l: &Lines,
    man: Option<u32>,
    relief: &[u32],
) {
    let st = Stuff::Concrete;
    let (y0, y1) = (l.cornice + 0.05, l.attic);
    let h = y1 - y0;
    let (out, end, niche) = (1.65, 2.5, 1.16);
    let half = l.wall * H.tan();
    m.bears = true;
    // walls behind everything
    for side in [-1.0, 1.0] {
        let mut q = vec![
            c.at(side, 0.0, -1.1),
            c.at(side, 0.0, -0.06),
            c.at(side, half, -0.06),
            c.at(side, half, -1.1),
        ];
        if side < 0.0 {
            q.reverse();
        }
        let q: Vec<DVec2> = q.iter().map(|p| v2(p.x, -p.z)).collect();
        m.once(outward(flat_solid(&q, y0, y1)), st);
    }
    // plinth: runs round the jambs and closes the foot of the niche
    let run = c.line(out, end, y0);
    let mut p = vec![v2(0.12, 0.0), v2(0.12, h * 0.055), v2(0.09, h * 0.062)];
    p.extend(s_curve(v2(0.08, h * 0.065), v2(0.0, h * 0.10), false));
    p.push(v2(0.0, h * 0.155));
    moulding(m, &run, &p, 0.5, 2.4, st);
    let fill: Vec<DVec2> = [
        c.at(-1.0, end, -0.1),
        c.at(-1.0, end, out),
        c.tip(out),
        c.at(1.0, end, out),
        c.at(1.0, end, -0.1),
        c.tip(-0.1),
    ]
    .iter()
    .map(|p| v2(p.x, -p.z))
    .collect();
    m.once(outward(flat_solid(&fill, y0, y0 + h * 0.150)), st);
    let foot = y0 + h * 0.155;
    // jambs beside the niche
    for side in [-1.0, 1.0] {
        let (n, t) = Corner::face(side);
        let ridge = -out * H.tan();
        let a0 = ridge + niche;
        // plan of a jamb: the side to the niche is parallel to the axis of the pier
        let inner_front = c.at(side, a0, out);
        let inner_back = v3(
            inner_front.x,
            0.0,
            c.tip(-0.1).z - inner_front.x.abs() * H.tan(),
        );
        let mut q = vec![
            inner_back,
            inner_front,
            c.at(side, end, out),
            c.at(side, end, -0.1),
        ];
        if side < 0.0 {
            q.reverse();
        }
        let q: Vec<DVec2> = q.iter().map(|p| v2(p.x, -p.z)).collect();
        // drums of the jamb, est. five courses
        for i in 0..5 {
            let (a, z) = (
                h * (0.155 + 0.149 * f64::from(i)),
                h * (0.155 + 0.149 * f64::from(i + 1)),
            );
            m.once(outward(plan_solid(&q, &worn(y0 + a, y0 + z, 0.007))), st);
        }
        // a sunk strip with three flutes on the front and on the flank
        let w = end - a0;
        let strip = m.shape(fluted_pilaster(w * 0.62, 0.05, [0.0, h * 0.66], 4, 5), st);
        m.place(
            strip,
            inner_front + t * (w * 0.5) + DVec3::Y * (foot + h * 0.03),
            DMat3::from_rotation_y(yaw_of(n)),
            DVec3::ONE,
        );
        let flank = m.shape(fluted_pilaster(0.75, 0.05, [0.0, h * 0.66], 4, 5), st);
        m.place(
            flank,
            c.at(side, end, out * 0.5) + DVec3::Y * (foot + h * 0.03),
            DMat3::from_rotation_y(yaw_of(t)),
            DVec3::ONE,
        );
        // its cap goes round three sides, a little over the cornice of the bay
        let mut line = vec![
            inner_front - v3(0.0, 0.0, 1.0),
            inner_front,
            c.at(side, end, out),
            c.at(side, end, 0.0),
        ];
        if side < 0.0 {
            line.reverse();
        }
        let line = line.into_iter().map(|p| p + DVec3::Y * y0).collect();
        let mut p = vec![v2(0.0, h * 0.90), v2(0.05, h * 0.905), v2(0.05, h * 0.93)];
        p.extend(s_curve(v2(0.06, h * 0.935), v2(0.22, h * 0.98), true));
        p.extend([
            v2(0.30, h * 0.985),
            v2(0.30, h * 1.025),
            v2(0.34, h * 1.03),
            v2(0.34, h * 1.05),
        ]);
        moulding(m, &Run::new(line, false), &p, 0.3, 3.0, st);
        let q2: Vec<DVec2> = q.clone();
        m.once(outward(flat_solid(&q2, y0 + h * 0.90, y0 + h * 1.045)), st);
    }
    // back of the niche, its head, and the volutes over it
    let zb = c.tip(-0.1).z;
    m.once(
        soft_box(
            v3(-niche * 1.1, foot, zb - 0.5),
            v3(niche * 1.1, y0 + h * 0.97, zb + 0.10),
            0.01,
        ),
        st,
    );
    m.bears = false;
    let zf = c.tip(out).z;
    for side in [-1.0, 1.0] {
        let v = volute(0.52, 0.85);
        let at = v3(side * 1.55, y0 + h * 1.05 + 0.36, zf - 0.95);
        m.once(
            outward(turned_by(
                v,
                DMat3::from_rotation_y(if side < 0.0 { 0.0 } else { PI }),
                at,
            )),
            st,
        );
    }
    // the man in the niche: his head comes over the jambs, est. 6.6 m tall
    if let Some(f) = man {
        m.place(
            f,
            v3(0.0, foot - 0.02, zb + 0.95),
            DMat3::IDENTITY,
            DVec3::splat(6.6 * h / 6.95),
        );
    }
    // cornice and frame of the bays; panels keep their field free for the reliefs
    for side in [-1.0, 1.0] {
        let (n, _) = Corner::face(side);
        let ends = |a: f64, z: f64, o: f64| {
            let (p, q) = (c.at(side, a, o), c.at(side, z, o));
            if side < 0.0 { [q, p] } else { [p, q] }
        };
        let [p, q] = ends(end - 0.02, half, 0.0);
        let bay = Run::new([p, q].map(|p| p + DVec3::Y * y0).to_vec(), false);
        // under the cornice: a flat band, a leaf moulding, the corona
        let mut k = vec![
            v2(0.0, h * 0.80),
            v2(0.05, h * 0.805),
            v2(0.05, h * 0.87),
            v2(0.09, h * 0.875),
            v2(0.16, h * 0.90),
            v2(0.42, h * 0.905),
            v2(0.42, h * 0.945),
        ];
        k.extend(s_curve(v2(0.44, h * 0.95), v2(0.56, h * 0.99), false));
        k.push(v2(0.56, h));
        moulding(m, &bay, &k, 0.3, 2.0, st);
        band_along(
            m,
            b,
            Band::Leaf,
            &bay,
            0.10,
            h * 0.876,
            h * 0.026,
            0.16,
            0.3,
            st,
        );
        // buttons along the top edge, est. 0.55 m apart
        let mut top = ends(end + 0.3, half, 0.50);
        top.iter_mut().for_each(|p| p.y = y1);
        let (l0, d) = (
            top[0].distance(top[1]),
            (top[1] - top[0]).normalize_or_zero(),
        );
        let bt = m.shape(
            turned_by(scallop(0.17, 1), DMat3::IDENTITY, DVec3::ZERO),
            st,
        );
        let nb = (l0 / 0.55).round();
        for i in 0..nb as usize {
            m.stand(bt, top[0] + d * (l0 * (i as f64 + 0.5) / nb), yaw_of(n));
        }
        // strips beside the panel, then the frame round it
        let panel = PANEL[0] * 0.5 * l.wall / 20.0;
        let strip = half - panel - 0.22 - end;
        if strip > 0.4 {
            let w = strip * 0.72;
            let sh = m.shape(fluted_pilaster(w, 0.06, [0.0, h * 0.62], 5, 4), st);
            m.stand(
                sh,
                c.at(side, end + strip * 0.5, -0.02) + DVec3::Y * (foot + h * 0.012),
                yaw_of(n),
            );
        }
    }
    // each pier carries the two halves of the reliefs beside it: figures pressed flat to a quarter
    // of their depth; the middle one belongs to the side on the right
    if relief.len() >= 4 {
        let tall = (l.attic - l.cornice) * 0.60;
        let w = PANEL[0] * 0.5 * l.wall / 20.0;
        for side in [-1.0, 1.0] {
            let (n, t) = Corner::face(side);
            // the left and the right half show different men, so no panel is its own mirror image
            let line: &[(usize, f64, f64, f64, f64)] = if side > 0.0 {
                &[
                    (0, 0.0, 0.0, 1.0, 0.0),
                    (1, 0.20, -1.25, 0.98, 0.0),
                    (3, 0.36, 1.10, 0.96, 0.05),
                    (2, 0.50, -1.30, 1.00, 0.0),
                    (1, 0.66, -1.05, 0.97, 0.05),
                    (3, 0.80, -0.60, 0.98, 0.0),
                    (2, 0.93, 1.25, 0.95, 0.04),
                ]
            } else {
                &[
                    (3, 0.17, -1.20, 0.98, 0.0),
                    (2, 0.31, -0.95, 0.98, 0.05),
                    (1, 0.48, -1.35, 0.97, 0.0),
                    (3, 0.62, 0.70, 0.97, 0.05),
                    (1, 0.78, 1.10, 0.98, 0.0),
                    (2, 0.92, -1.20, 1.00, 0.04),
                ]
            };
            for &(k, along, turn, big, back) in line {
                let at = c.at(side, half - w * along, -0.04 - back) + DVec3::Y * (foot + h * 0.020);
                // figures look to the middle of the panel
                let turn = turn * -side;
                let press = DMat3::from_cols(t * side, DVec3::Y, n)
                    * DMat3::from_diagonal(v3(1.0, 1.0, 0.34))
                    * DMat3::from_rotation_y(turn);
                m.place(relief[k], at, press, DVec3::splat(tall * big));
            }
            // raised frame of the panel: foot, side and head
            let q = |a: f64, y: f64| c.at(side, a, 0.0) + DVec3::Y * y;
            let (x0, y0, y1) = (
                half - w - 0.12,
                foot + 0.02,
                foot + h * 0.02 + tall * 1.04 + 0.12,
            );
            for (p, r) in [(q(x0, y0), q(half, y0)), (q(x0, y1), q(half, y1))] {
                let (p, r) = if side < 0.0 { (r, p) } else { (p, r) };
                moulding(
                    m,
                    &Run::new(vec![p, r], false),
                    &[
                        v2(0.0, -0.07),
                        v2(0.07, -0.06),
                        v2(0.09, 0.0),
                        v2(0.07, 0.06),
                        v2(0.0, 0.07),
                    ],
                    0.06,
                    2.5,
                    st,
                );
            }
            let (p, r) = (c.at(side, x0 - 0.07, -0.05), c.at(side, x0 + 0.07, -0.05));
            let (p, r) = if side < 0.0 { (r, p) } else { (p, r) };
            m.once(
                outward(prism_between(p, r, n, [y0 - 0.07, y1 + 0.07], 0.13)),
                st,
            );
        }
    }
    // roof of the attic behind the cornices
    m.tint = tint::PALE;
    let r0 = 14.0 * l.wall / 20.0;
    let mut q: Vec<DVec3> = vec![c.at(-1.0, half, 0.5), c.tip(0.5), c.at(1.0, half, 0.5)];
    let (nl, nr) = (Corner::face(-1.0).0, Corner::face(1.0).0);
    q.extend([nr * r0, nl * r0]);
    let q: Vec<DVec2> = q.iter().map(|p| v2(p.x, -p.z)).collect();
    m.once(outward(flat_solid(&q, y1 - 0.25, y1 - 0.02)), st);
    m.tint = tint::BUFF;
    // the paired urns stand behind the ends of the jambs, est. 1.75 m high
    let u = m.shape_lods(lods(urn(2), urn(1), urn(0), [220.0, 60.0]), st);
    for side in [-1.0, 1.0] {
        let at = c.at(side, end + 0.55, -0.35) + DVec3::Y * (y1 - 0.03);
        m.once(
            soft_box(at - v3(0.45, 0.0, 0.45), at + v3(0.45, 0.42, 0.45), 0.02),
            st,
        );
        m.place(
            u,
            at + DVec3::Y * 0.40,
            DMat3::from_rotation_y(yaw_of(Corner::face(side).0)),
            DVec3::splat(1.85),
        );
    }
}

/// Clear width and height of a relief panel in the attic, m; est.
pub const PANEL: [f64; 2] = [8.5, 4.15];

/// Flat scroll with two turns, radius `r`, `w` thick, lying in the XY plane; its tail runs to +X.
pub(crate) fn volute(r: f64, w: f64) -> PieceMesh {
    let n = 40;
    let mut path: Vec<DVec2> = (0..6)
        .map(|i| {
            v2(
                r * 2.4 * (1.0 - f64::from(i) / 6.0),
                r * (-0.72 + 0.35 * (f64::from(i) / 6.0).powi(2)),
            )
        })
        .collect();
    path.clear();
    for i in 0..10 {
        let t = f64::from(i) / 10.0;
        path.push(v2(
            r * 2.3 * (1.0 - t),
            r * (-0.85 + 1.85 * t * t * (3.0 - 2.0 * t)),
        ));
    }
    path.extend((0..=n).map(|i| {
        let t = i as f64 / f64::from(n);
        let a = FRAC_PI_2 + t * TAU * 1.35;
        v2(a.cos(), a.sin()) * r * (1.0 - 0.72 * t)
    }));
    let k = path.len();
    let rows: Vec<Vec<DVec3>> = (0..k)
        .map(|i| {
            let d = (path[(i + 1).min(k - 1)] - path[i.max(1) - 1]).normalize_or(DVec2::X);
            let nor = v2(-d.y, d.x) * r * 0.23;
            [
                (1.0, 0.5),
                (1.0, 0.40),
                (0.6, 0.34),
                (0.6, -0.34),
                (1.0, -0.40),
                (1.0, -0.5),
                (-1.0, -0.5),
                (-1.0, 0.5),
            ]
            .map(|(s, z)| {
                let q = path[i] + nor * s;
                v3(q.x, q.y, z * w)
            })
            .to_vec()
        })
        .collect();
    let mut m = skin(&rows, true);
    let e = turned(
        &[
            v2(0.0, -w * 0.52),
            v2(r * 0.24, -w * 0.52),
            v2(r * 0.24, w * 0.52),
            v2(0.0, w * 0.52),
        ],
        16,
    );
    join(
        &mut m,
        &turned_by(e, DMat3::from_rotation_x(FRAC_PI_2), DVec3::ZERO),
    );
    m
}

/// One side of the octagon with its arch, from the wall to the inner plane; middle on +Z.
fn bay(m: &mut BuildingModel, b: &mut Bands, l: &Lines) {
    let st = Stuff::Concrete;
    let half = l.wall * H.tan();
    let r = l.arch;
    m.bears = true;
    let mitre = H.tan();
    let cell = Cell {
        a: v3(-half, 0.0, l.wall),
        b: v3(half, 0.0, l.wall),
        na: v3(-mitre, 0.0, 1.0),
        nb: v3(mitre, 0.0, 1.0),
    };
    let thick = 1.3;
    let ring = ArchRing {
        wear: 0.006,
        ..ArchRing::new(2.0 * r, 0.62, 19)
    };
    let wall = ArcadeSpec {
        height: l.cornice,
        spring: l.spring,
        ring,
        thick,
        course: 1.02,
        length: 1.9,
        wear: 0.007,
        impost: 0.0,
        rings: 1,
        stuff: st,
    };
    arcade_bay(m, &cell, &wall, &|_| true);
    // barrel behind it
    let deep = l.wall - l.inner;
    let bar = BarrelSpec {
        along: false,
        thick: 0.45,
        panels: [17, 6],
        coffer: None,
        stuff: st,
    };
    barrel_vault(
        m,
        &cell,
        [half - r, half + r],
        [-deep, -thick],
        l.spring,
        &bar,
    );
    // archivolt: a flat ring, a leaf roll, est. 0.55 m
    let o = v3(0.0, l.spring, l.wall);
    let arch = ArchRing {
        moulded: false,
        wear: 0.004,
        ..ArchRing::new(2.0 * r, 0.34, 25)
    };
    arch_ring(m, &cell, half, l.spring, [0.0, 0.07], &arch, st);
    let outer = ArchRing {
        moulded: false,
        wear: 0.004,
        ..ArchRing::new(2.0 * (r + 0.34), 0.26, 25)
    };
    arch_ring(m, &cell, half, l.spring, [0.0, 0.04], &outer, st);
    m.bears = false;
    b.arc(
        m,
        Band::Egg,
        o + DVec3::Z * 0.05,
        DVec3::X,
        DVec3::Z,
        r + 0.36,
        [0.03, PI - 0.03],
        0.21,
        0.27,
        st,
    );
    // lions at the crown and at both springings
    let lion = m.shape_lods(
        lods(lion_mask(2), lion_mask(1), lion_mask(0), [150.0, 40.0]),
        st,
    );
    for (a, k) in [(FRAC_PI_2, 1.05), (-0.02, 1.0), (PI + 0.02, 1.0)] {
        let at = o + v3(a.cos(), a.sin(), 0.0) * (r + 0.40) + DVec3::Z * 0.04;
        m.place(lion, at, DMat3::IDENTITY, DVec3::splat(k));
    }
    // square frame of eggs round the arch
    let (fx, fy) = (r + 0.86, l.column_top - 0.30);
    let foot = l.spring + 0.25;
    for (p, q, up) in [(v3(-fx, fy, 0.0), v3(fx, fy, 0.0), 0.0)] {
        let _ = up;
        let z = DVec3::Z * l.wall;
        let run = Run::new(vec![p + z, q + z], false);
        moulding(
            m,
            &run,
            &[v2(0.0, 0.0), v2(0.05, 0.01), v2(0.05, 0.27), v2(0.0, 0.28)],
            0.02,
            3.0,
            st,
        );
        b.lay(
            m,
            Band::Egg,
            p + z + v3(0.0, 0.03, 0.05),
            q + z + v3(0.0, 0.03, 0.05),
            DVec3::Z,
            0.21,
            0.26,
            0.0,
            st,
        );
    }
    let len = fy - foot;
    let side = {
        let make = |fine: usize| {
            let mut s = soft_box(v3(-0.13, 0.0, -0.02), v3(0.13, len, 0.05), 0.008);
            let n = (len / 0.26).round() as usize;
            if fine > 0 {
                for i in 0..n {
                    let y = len * (i as f64 + 0.5) / n as f64;
                    join(
                        &mut s,
                        &crate::classical_column::ball(
                            v3(0.0, y, 0.05),
                            v3(0.085, 0.10, 0.065),
                            [0, 5, 9][fine],
                        ),
                    );
                }
            }
            s
        };
        m.shape_lods(lods(make(2), make(1), make(0), [260.0, 90.0]), st)
    };
    for s in [-1.0, 1.0] {
        m.stand(side, v3(s * (fx - 0.13), foot, l.wall), 0.0);
    }
    m.bears = true;

    // reveals: ashlar, two flat columns and an impost entablature on each side
    let y = l.impost;
    let e = y * 0.105;
    let clear = r;
    for s in [-1.0, 1.0] {
        let (front, back) = (
            v3(s * clear, 0.0, l.wall - thick),
            v3(s * clear, 0.0, l.inner + 0.0),
        );
        let face = if s < 0.0 {
            Cell::flat(front, back)
        } else {
            Cell::flat(back, front)
        };
        wall_bay(
            m,
            &face,
            [0.0, l.spring],
            0.6,
            v2(1.6, 1.02),
            None,
            0.007,
            st,
            &|_| true,
        );
        let run = if s < 0.0 {
            vec![
                v3(-clear, y - e, l.wall - 0.55),
                v3(-clear, y - e, l.inner + 0.4),
            ]
        } else {
            vec![
                v3(clear, y - e, l.inner + 0.4),
                v3(clear, y - e, l.wall - 0.55),
            ]
        };
        let run = Run::new(run, false);
        // architrave, plain frieze, brackets and cornice, est. 1.85 m high
        let mut p = vec![
            v2(0.34, 0.0),
            v2(0.34, e * 0.14),
            v2(0.37, e * 0.145),
            v2(0.37, e * 0.29),
            v2(0.42, e * 0.31),
            v2(0.42, e * 0.34),
            v2(0.34, e * 0.35),
            v2(0.34, e * 0.60),
            v2(0.42, e * 0.63),
            v2(0.42, e * 0.74),
            v2(0.78, e * 0.745),
            v2(0.78, e * 0.86),
        ];
        p.extend(s_curve(v2(0.80, e * 0.87), v2(0.90, e * 0.98), false));
        p.push(v2(0.90, e));
        moulding(m, &run, &p, 0.02, 2.0, st);
        band_along(
            m,
            b,
            Band::Leaf,
            &run,
            0.815,
            e * 0.88,
            e * 0.10,
            0.17,
            0.35,
            st,
        );
        let mu = m.shape(mutule(0.24, e * 0.11, 0.30), st);
        for (p, o, _) in run.spread(0.52, 0.42) {
            m.stand(mu, p + DVec3::Y * e * 0.742, yaw_of(o));
        }
        let cap = 1.55;
        let w = 1.32;
        let shaft = m.shape_lods(
            lods(
                fluted_pilaster(w, 0.30, [0.95, y - e - cap], 7, 6),
                fluted_pilaster(w, 0.30, [0.95, y - e - cap], 7, 3),
                fluted_pilaster(w, 0.30, [0.95, y - e - cap], 1, 1),
                [150.0, 40.0],
            ),
            st,
        );
        let mut spec = ColumnSpec::new(Order::Corinthian, w * 0.98, st);
        spec.height = Some(y - e);
        let kit = crate::classical_column::pilaster_shapes(m, &spec, w * 0.98, 0.30);
        let (base, head) = (kit.parts[0].0, kit.parts[kit.parts.len() - 1].0);
        let yaw = -s * FRAC_PI_2;
        for z in [l.wall - 1.65, l.inner + 2.35] {
            let at = v3(s * clear, 0.0, z);
            m.stand(shaft, at, yaw);
            m.stand(base, at, yaw);
            m.place(
                head,
                at + DVec3::Y * (y - e - cap),
                DMat3::from_rotation_y(yaw),
                v3(1.0, cap / (w * 0.98 * 7.0 / 6.0), 1.0),
            );
        }
        // base moulding along the foot
        let mut p = vec![v2(0.10, 0.0), v2(0.10, 0.55)];
        p.extend(s_curve(v2(0.09, 0.57), v2(0.0, 0.80), false));
        let foot: Vec<DVec3> = run
            .frames(0.0, run.length())
            .iter()
            .map(|f| v3(f.at.x, 0.0, f.at.z))
            .collect();
        moulding(m, &Run::new(foot, false), &p, 0.02, 2.5, st);
    }
}

/// Inside of one pier: the single column, the archivolts and the wall up to the ring of the dome.
fn inside(m: &mut BuildingModel, l: &Lines) {
    let st = Stuff::Concrete;
    // the inner plane of the arch of one side, middle on +Z
    let r = l.arch;
    let cell = Cell {
        a: v3(-r, 0.0, l.inner),
        b: v3(r, 0.0, l.inner),
        na: v3(-H.tan(), 0.0, 1.0),
        nb: v3(H.tan(), 0.0, 1.0),
    }
    .back();
    let top = l.ceiling;
    // wall over the arch in two halves
    let n = 14;
    for s in [-1.0, 1.0] {
        let mut p = vec![v2(r, l.spring + r)];
        p.push(v2(r, top));
        p.push(v2(r + s * r, top));
        for i in 0..=n {
            let a = FRAC_PI_2 * f64::from(i) / f64::from(n);
            p.push(v2(r + s * r * a.cos(), l.spring + r * a.sin()));
        }
        p.pop();
        if s > 0.0 {
            p.reverse();
        }
        let p = if signed(&p) < 0.0 {
            p.into_iter().rev().collect()
        } else {
            p
        };
        m.once(outward(cell.bend(prism(&p, -0.45, 0.0, 0.0))), st);
    }
    let ring = ArchRing {
        wear: 0.004,
        moulded: true,
        ..ArchRing::new(2.0 * r, 0.85, 21)
    };
    arch_ring(m, &cell, r, l.spring, [0.0, 0.10], &ring, st);
}

fn signed(p: &[DVec2]) -> f64 {
    (0..p.len())
        .map(|i| p[i].perp_dot(p[(i + 1) % p.len()]))
        .sum()
}

/// Rings of the outside between attic and dome, and the dome.
fn cupola(m: &mut BuildingModel, b: &mut Bands, l: &Lines) {
    let st = Stuff::Concrete;
    let k = l.wall / 20.0;
    let y = |a: f64| l.attic + (l.dome_foot - l.attic) * a;
    let (r0, r1) = (17.4 * k, l.dome_radius);
    // three rings, each cast in 32 lengths: a drum with a cushion, the scaled roll, a cap
    let ring = |m: &mut BuildingModel, p: &[DVec2], inner: f64, tint: f32| {
        let n = 32;
        m.tint = tint;
        let mut q = soften(p, 0.02);
        q.insert(0, v2(inner, p[0].y));
        q.push(v2(inner, p[p.len() - 1].y));
        let f = |a: f64| Frame {
            at: DVec3::ZERO,
            out: v3(a.sin(), 0.0, a.cos()),
            up: DVec3::Y,
        };
        let step = TAU / f64::from(n);
        let fr: Vec<Frame> = (0..=4).map(|i| f(step * f64::from(i) / 4.0)).collect();
        let s = m.shape(outward(run_profile(&q, &fr, false)), Stuff::Concrete);
        for i in 0..n {
            m.stand(s, DVec3::ZERO, step * f64::from(i));
        }
        m.tint = tint::BUFF;
    };
    let mut p = vec![
        v2(r0 + 0.15, y(0.0) - 0.05),
        v2(r0 + 0.15, y(0.10)),
        v2(r0 - 0.05, y(0.12)),
        v2(r0 - 0.05, y(0.22)),
    ];
    p.extend(round(r0 - 0.15, y(0.235), y(0.40)));
    p.extend([v2(r0 - 0.35, y(0.41)), v2(r0 - 0.35, y(0.45))]);
    ring(m, &p, r1 - 1.5, tint::BUFF);
    let r2 = r0 - 0.75;
    ring(
        m,
        &[
            v2(r2, y(0.45)),
            v2(r2, y(0.52)),
            v2(r2 - 0.12, y(0.53)),
            v2(r2 - 0.12, y(0.60)),
            v2(r2 - 0.22, y(0.61)),
            v2(r1 + 1.05, y(0.885)),
            v2(r1 + 1.05, y(0.90)),
        ],
        r1 - 1.5,
        tint::BUFF,
    );
    let mut p = vec![v2(r1 + 1.0, y(0.90))];
    p.extend(round(r1 + 0.92, y(0.90), y(0.945)));
    p.extend([
        v2(r1 + 0.62, y(0.95)),
        v2(r1 + 0.62, y(0.985)),
        v2(r1 + 0.05, y(1.0)),
    ]);
    ring(m, &p, r1 - 1.5, tint::BUFF);
    // scales in three rows on the sloping roll
    for row in 0..3 {
        let t = (f64::from(row) + 0.04) / 3.0;
        let (ra, ya) = (
            r2 - 0.22 + (r1 + 1.05 - r2 + 0.22) * t,
            y(0.615 + 0.268 * t),
        );
        let slope = ((r2 - 0.22 - r1 - 1.05) / (y(0.885) - y(0.61))).atan();
        let n = 72;
        for i in 0..n {
            let (a, z) = (
                TAU * f64::from(i) / f64::from(n),
                TAU * f64::from(i + 1) / f64::from(n),
            );
            let q = |a: f64| v3(a.sin() * ra, ya, a.cos() * ra);
            let mid = (a + z) * 0.5;
            b.lay(
                m,
                Band::Scale,
                q(a),
                q(z),
                v3(mid.sin(), 0.0, mid.cos()),
                (y(0.885) - y(0.61)) / 3.0,
                TAU * ra / f64::from(n) / 3.0,
                -slope,
                st,
            );
        }
    }
    // the shell, sheets in rings: a cap of a sphere through the foot and the top
    let rise = l.top - l.dome_foot;
    let big = (r1 * r1 + rise * rise) / (2.0 * rise);
    let mid = l.top - big;
    let low = ((l.dome_foot - mid) / big).asin();
    m.tint = tint::PALE;
    m.bears = true;
    let rows = 7;
    for j in 0..rows {
        let e = |j: i32| low + (FRAC_PI_2 - low) * f64::from(j) / f64::from(rows);
        let (e0, e1) = (e(j), e(j + 1));
        let n = if j + 1 == rows {
            8
        } else {
            [48, 48, 48, 24, 24, 24, 8][j as usize]
        };
        let step = TAU / f64::from(n);
        let fine = (96 / n).max(4);
        let grid = |r: f64| -> Vec<Vec<DVec3>> {
            (0..=4)
                .map(|v| {
                    (0..=fine)
                        .map(|u| {
                            // drawn without gaps: open joints would let the sky through
                            let gap = 0.0;
                            let el =
                                (e0 + gap / big) + (e1 - e0 - 2.0 * gap / big) * f64::from(v) / 4.0;
                            let a = step * f64::from(u) / f64::from(fine);
                            v3(el.cos() * a.sin(), el.sin(), el.cos() * a.cos()) * r
                                + DVec3::Y * mid
                        })
                        .collect()
                })
                .collect()
        };
        let mut s = skin(&grid(big), false);
        let mut under = skin(&grid(big - 0.18), false);
        under.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
        under
            .vertices
            .iter_mut()
            .for_each(|v| v.normal = v.normal.map(|x| -x));
        join(&mut s, &under);
        let id = m.shape(s, st);
        for i in 0..n {
            m.stand(id, DVec3::ZERO, step * f64::from(i));
        }
    }
    m.tint = tint::BUFF;
}

/// Statues at every level of detail, or nothing where a figure could not be made.
struct Statues {
    man: Vec<PieceLod>,
    woman: Vec<PieceLod>,
    priestess: Vec<PieceLod>,
    relief: Vec<Vec<PieceLod>>,
}

impl Statues {
    fn new() -> Result<Self, String> {
        Ok(Self {
            man: figure_lods(figures::niche_man()?, 1.0),
            woman: figure_lods(figures::capital_woman()?, 1.0),
            priestess: figure_lods(figures::priestess()?, 1.0),
            relief: figures::relief_figures()?
                .into_iter()
                .map(|f| figure_lods(f, 1.0))
                .collect(),
        })
    }
}

/// Builds the rotunda alone.
pub fn rotunda(s: &RotundaSpec) -> Result<BuildingModel, String> {
    check(s).map_err(|e| e.to_string())?;
    let l = s.lines();
    let c = Corner { wall: l.wall };
    let st = Stuff::Concrete;
    let statues = Statues::new()?;
    let new = || BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut m = new();
    let mut pier = new();
    let mut b = Bands::default();
    let woman = pier.shape_lods(statues.woman, st);
    let man = pier.shape_lods(statues.man, st);
    let relief: Vec<u32> = statues
        .relief
        .into_iter()
        .map(|f| pier.shape_lods(f, st))
        .collect();
    entablature(&mut pier, &mut b, &c, &l);
    columns_and_podium(&mut pier, &mut b, &c, &l, s, Some(woman));
    attic(&mut pier, &mut b, &c, &l, Some(man), &relief);
    // inside of the pier
    let d = 1.62 * l.wall / 20.0;
    let mut spec = ColumnSpec::new(Order::Corinthian, d, st);
    spec.height = Some(l.impost * 0.895 - 0.55);
    let shapes = carved(&mut pier, &spec, false);
    let priestess = pier.shape_lods(statues.priestess, st);
    dome::inner_column(&mut pier, &mut b, &l, &shapes, Some(priestess), d);
    repeat(
        &mut m,
        &pier,
        (0..8).map(|i| FRAC_PI_4 * (f64::from(i) + 0.5)),
    );
    let mut side = new();
    let mut b = Bands::default();
    bay(&mut side, &mut b, &l);
    inside(&mut side, &l);
    dome::ring_cornice(&mut side, &mut b, &l);
    dome::dome_sector(&mut side, &mut b, &l);
    repeat(&mut m, &side, (0..8).map(|i| FRAC_PI_4 * f64::from(i)));
    let mut b = Bands::default();
    cupola(&mut m, &mut b, &l);
    dome::dome_crown(&mut m, &l);
    m.storeys.push(Storey {
        outline: (0..8)
            .map(|i| {
                let a = FRAC_PI_4 * (f64::from(i) + 0.5) - FRAC_PI_2;
                v2(a.cos(), a.sin()) * l.inner / H.cos()
            })
            .collect(),
        holes: vec![],
        elevation: 0.0,
        height: l.ceiling,
    });
    Ok(m)
}

fn check(s: &RotundaSpec) -> Result<(), ClassicalError> {
    check_size("width of the rotunda", s.across, 25.0, 80.0)?;
    check_size("height of the dome", s.height, 25.0, 80.0)?;
    check_size("diameter of the columns", s.column, 0.8, 3.2)
}

/// The rotunda with its two colonnades and the hall behind them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PalaceSpec {
    pub rotunda: RotundaSpec,
    pub colonnade: ColonnadeSpec,
}

/// Builds the whole palace.
pub fn palace(s: &PalaceSpec) -> Result<BuildingModel, String> {
    let mut m = rotunda(&s.rotunda)?;
    let maiden = figure_lods(figures::maiden()?, 1.0);
    let c = colonnades(&s.colonnade, Some(maiden)).map_err(|e| e.to_string())?;
    round_the_rotunda(&mut m, &c, &s.colonnade);
    round_the_rotunda(&mut m, &hall(&s.colonnade), &s.colonnade);
    Ok(m)
}

pub const SET: &[Landmark] = &[Landmark {
    id: "palace_of_fine_arts",
    name: "Palace of Fine Arts",
    place: "San Francisco",
    year: 1915,
    style: "Beaux-Arts",
    build: || built(palace(&PalaceSpec::default())),
}];

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    const FT: f64 = 0.3048;

    fn near(what: &str, got: f64, want: f64, share: f64) {
        assert!(
            (got / want - 1.0).abs() <= share,
            "{what}: {got:.2}, wanted {want:.2}"
        );
    }

    /// Low and high corner of every piece, square to the axes.
    fn corners(m: &BuildingModel) -> Vec<(DVec3, DVec3)> {
        m.boxes()
            .iter()
            .map(|b| {
                let r = b.axes[0].abs() * b.half.x
                    + b.axes[1].abs() * b.half.y
                    + b.axes[2].abs() * b.half.z;
                (b.center - r, b.center + r)
            })
            .collect()
    }

    /// Pieces from which no chain of touching boxes leads down to the ground.
    fn hanging(m: &BuildingModel) -> Vec<usize> {
        let b = corners(m);
        let gap = 0.03;
        let cell = 3.0;
        let mut grid: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
        let cells = |i: usize| {
            let (lo, hi) = ((b[i].0 - gap) / cell, (b[i].1 + gap) / cell);
            let (lo, hi) = (lo.floor().as_ivec3(), hi.floor().as_ivec3());
            (lo.x..=hi.x).flat_map(move |x| {
                (lo.y..=hi.y).flat_map(move |y| (lo.z..=hi.z).map(move |z| [x, y, z]))
            })
        };
        for i in 0..b.len() {
            for c in cells(i) {
                grid.entry(c).or_default().push(i as u32);
            }
        }
        let mut held = vec![false; b.len()];
        let mut todo: Vec<usize> = (0..b.len()).filter(|&i| b[i].0.y < 0.05).collect();
        todo.iter().for_each(|&i| held[i] = true);
        while let Some(i) = todo.pop() {
            for c in cells(i) {
                for &j in &grid[&c] {
                    let j = j as usize;
                    if !held[j]
                        && (b[i].0 - gap).cmple(b[j].1).all()
                        && (b[j].0 - gap).cmple(b[i].1).all()
                    {
                        held[j] = true;
                        todo.push(j);
                    }
                }
            }
        }
        (0..b.len()).filter(|&i| !held[i]).collect()
    }

    #[test]
    fn palace_holds_to_published_numbers() {
        let s = PalaceSpec::default();
        let m = palace(&s).unwrap();
        println!(
            "palace: {} pieces, {} shapes, {} triangles",
            m.pieces.len(),
            m.shapes.len(),
            m.triangles(0)
        );
        assert!(m.pieces.len() <= 40_000);
        for q in &m.shapes {
            for l in &q.lods {
                assert!(!l.mesh.indices.is_empty() && l.mesh.indices.len() % 3 == 0);
                assert!(
                    l.mesh
                        .indices
                        .iter()
                        .all(|&i| (i as usize) < l.mesh.vertices.len())
                );
                assert!(
                    l.mesh.vertices.iter().all(|v| v
                        .pos
                        .iter()
                        .chain(&v.normal)
                        .all(|x| x.is_finite()))
                );
            }
        }
        let loose = hanging(&m);
        assert!(
            loose.is_empty(),
            "{} loose, first at {:?}",
            loose.len(),
            loose.first().map(|&i| m.boxes()[i].center)
        );
        // dome 162 ft over the floor
        near("top", m.bounds().unwrap().1.y, 162.0 * FT, 0.02);
        // 160 ft across the corners of the entablature: the outermost points of its bearing stones
        let l = s.rotunda.lines();
        let r = rotunda(&s.rotunda).unwrap();
        let mut out = 0.0f64;
        for p in r.pieces.iter().filter(|p| p.bears) {
            let q = &r.shapes[p.shape as usize];
            let at = |v: [f32; 3]| {
                [0, 1, 2].map(|k| {
                    f64::from(p.m[k][0] * v[0] + p.m[k][1] * v[1] + p.m[k][2] * v[2] + p.m[k][3])
                })
            };
            for v in &q.lods[0].mesh.vertices {
                let w = at(v.pos);
                if w[1] > l.column_top + 0.05
                    && w[1] < l.column_top + (l.cornice - l.column_top) * 0.08
                {
                    out = out.max(w[0].hypot(w[2]));
                }
            }
        }
        near("width", out * 2.0, 160.0 * FT, 0.02);
        // eight piers, sixteen outer columns
        assert_eq!(
            m.pieces
                .iter()
                .filter(|p| p.tint == tint::RUSSET
                    && m.shapes[p.shape as usize].stuff == Stuff::Concrete)
                .count()
                % 16,
            0
        );
        // pergola 1,100 ft along its middle line, from the end boxes round behind the rotunda
        let c = &s.colonnade;
        let model = colonnades(c, None).unwrap();
        let far = model
            .pieces
            .iter()
            .zip(corners(&model))
            .map(|(_, (a, b))| ((a.x + b.x) * 0.5).atan2((a.z + b.z) * 0.5).abs())
            .fold(0.0, f64::max);
        near("pergola", far * 2.0 * c.radius, 1100.0 * FT, 0.02);
    }

    #[test]
    fn palace_builds_at_other_sizes_and_repeats_itself() {
        for k in [0.6, 1.4] {
            let d = RotundaSpec::default();
            let s = RotundaSpec {
                across: d.across * k,
                height: d.height * k,
                column: d.column * k,
            };
            let m = rotunda(&s).unwrap();
            near("top", m.bounds().unwrap().1.y, s.height, 0.02);
            assert!(hanging(&m).is_empty());
            let c = ColonnadeSpec::default();
            let c = ColonnadeSpec {
                length: c.length * k,
                radius: c.radius * k,
                gap: c.gap * k,
                walk: c.walk * k,
                column: c.column * k,
                diameter: c.diameter * k,
                box_side: c.box_side * k,
                box_height: c.box_height * k,
                ..c
            };
            assert!(!colonnades(&c, None).unwrap().pieces.is_empty());
        }
        assert!(
            rotunda(&RotundaSpec {
                across: f64::NAN,
                ..Default::default()
            })
            .is_err()
        );
        let (a, b) = (
            palace(&PalaceSpec::default()).unwrap(),
            palace(&PalaceSpec::default()).unwrap(),
        );
        assert_eq!(a.pieces.len(), b.pieces.len());
        assert!(
            a.pieces
                .iter()
                .zip(&b.pieces)
                .all(|(p, q)| p.m == q.m && p.shape == q.shape && p.seed == q.seed)
        );
        assert!(
            a.shapes
                .iter()
                .zip(&b.shapes)
                .all(|(p, q)| p.lods.iter().zip(&q.lods).all(|(p, q)| {
                    p.mesh.indices == q.mesh.indices
                        && p.mesh
                            .vertices
                            .iter()
                            .zip(&q.mesh.vertices)
                            .all(|(v, w)| v.pos == w.pos && v.normal == w.normal)
                }))
        );
    }
}
