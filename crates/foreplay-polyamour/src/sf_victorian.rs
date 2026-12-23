// SPDX-License-Identifier: MPL-2.0
//! San Francisco Victorian row houses (`foreplay-polyamour::sf_victorian`).
//!
//! Licensed under `MPL-2.0`.
//!
//! The wooden row houses of the Western Addition, Haight and Mission, built 1865-1910 on 25 ft
//! lots: the bay-window Italianate with its slanted bay and false front, the Stick house with its
//! square bay and applied sticks, the gabled Queen Anne row house and the Queen Anne tower house.
//! [`painted_ladies`] is the "Postcard Row" at 710-722 Steiner Street, across from Alamo Square.
//!
//! Frame of every house: x across the lot from 0 to the lot width, the front property line at
//! `z = 0`, the house runs towards `-z`, `y` up with `y = 0` at the sidewalk in front of the middle
//! of the lot. The front setback holds the stoop.
//!
//! Every piece is a closed solid of one [`Stuff`] and its `tint` is one of the [`role`]s, so a
//! renderer paints body, trim and accents of each house in its own colours. What each piece is
//! made of:
//!
//! * siding, wall boarding, trim, sashes, doors, stoop and shingles: [`Stuff::PaintedWood`];
//! * panes and transom lights: [`Stuff::Glass`];
//! * roof cover: dark asphalt-and-slate-grit strip shingles, given as [`Stuff::Slate`]; the roof
//!   deck under them and the floors are [`Stuff::Timber`];
//! * flat bay caps: [`Stuff::Lead`] (tin or lead sheet); knobs: [`Stuff::Bronze`]; finials:
//!   [`Stuff::CastIron`]; foundations: [`Stuff::Brick`]; chimneys: [`Stuff::Brick`].
//!
//! Measures (SF Planning Historic Preservation Bulletin 18; the Alamo Square walking tour; the
//! study notes in `sf-fair/sf-city-study.md`): 25 ft (7.62 m) lots with about 24 ft of house,
//! raised basements of 8-9 ft, floors of 11-12 ft, gable peaks of the Queen Anne row at 40-45 ft
//! above the sidewalk, slanted bays about 9-10 ft wide.

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_4, FRAC_PI_8, PI};

use bevy_math::{DMat3, DVec2, DVec3};

use crate::building_mesh::triangulate_region;
use crate::building_model::{BuildingModel, Contact, ModelPiece, Storey, Stuff};
use crate::building_openings::{OpeningHead, WallFrame};
use crate::building_pieces::{
    HeadCourse, PieceLod, PieceMesh, PieceSet, RoofCoverKind, RoofCoverSpec, WallCover,
    WallCoverSpec, cover_roof, lay_wall,
};
use crate::building_roof::{RoofSurface, SurfaceFace};
use crate::building_trim::{
    TrimPart, cornice_profile, gutter_profile, lathe, panel_door, sash_window, soft_box, sweep,
};
use crate::landmark_set::Landmark;
use crate::skyline_kit::Mesher;

/// One foot in metres.
pub const FT: f64 = 0.3048;

/// What a piece is painted as: the value of its `tint`. A city renderer adds `8 * scheme` per
/// house, so these stay in `0..8`.
pub mod role {
    /// Siding and the wall boarding under it.
    pub const BODY: f32 = 0.0;
    /// Cornices, casings, brackets, corner boards, belts, porch columns.
    pub const TRIM: f32 = 1.0;
    /// Sashes, recessed panels, sunburst field, small details.
    pub const ACCENT: f32 = 2.0;
    /// The fish-scale shingle field of a gable or storey.
    pub const SHINGLE: f32 = 3.0;
    pub const DOOR: f32 = 4.0;
    /// Stoop, landing and stair rails.
    pub const STAIR: f32 = 5.0;
    pub const ROOF: f32 = 6.0;
    /// Raised basement and garage wall.
    pub const BASE: f32 = 7.0;
}

/// Pieces that stay at every detail level.
const CORE: u8 = 0;
/// Balusters, brackets, rails, spindles: left out of the simplified level.
const FINE: u8 = 1;
/// Siding boards, shingles and roof strips over a core that shows the same colour.
const SKIN: u8 = 2;
/// Studs, plates, joists, subfloor and rafters: inside the walls, floors and roof, kept for
/// breaking the house open and left out of the city levels.
const FRAME: u8 = 3;
/// Board sheathing behind the siding; the studs stand behind it.
const SHEATH: f64 = 0.022;
/// A redwood 2x4 stud as milled in the 1880s, dressed to 1 5/8 by 3 5/8 inches.
const STUD: (f64, f64) = (0.041, 0.092);
/// Studs, joists and rafters every 16 inches.
const SPACING: f64 = 0.406;
/// Floor joists 2x10, subfloor boards 7/8 inch.
const JOIST: f64 = 0.235;
const SUBFLOOR: f64 = 0.022;

/// Wall boarding thickness.
const T: f64 = 0.14;
/// Height of the gable overhang under a Queen Anne gable.
const SOFFIT: f64 = 0.35;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowStyle {
    /// 1865-1885: slanted bay, false front with a bracketed cornice, rustic siding.
    Italianate,
    /// 1880-1900: square bay, applied sticks, long brackets, false front with a gablet.
    Stick,
    /// 1885-1910: front gable over a cutaway bay, fish-scale shingles, sunburst, porch columns.
    QueenAnne,
    /// The Queen Anne house with an octagonal corner tower and a hipped roof.
    QueenAnneTower,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BayKind {
    /// Three sides, the two side faces at 45 degrees (Italianate).
    Slanted,
    /// Rectangular box bay (Stick).
    Square,
    /// Slanted below, square above under the gable, with brackets in the cut corners (Queen Anne).
    Cutaway,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaySpec {
    pub kind: BayKind,
    /// Width along the front wall.
    pub width: f64,
    /// How far it stands out of the front wall.
    pub depth: f64,
}

/// Measures of one row house, in metres.
#[derive(Clone, Debug, PartialEq)]
pub struct RowHouseSpec {
    pub style: RowStyle,
    pub lot_width: f64,
    /// Front wall to back wall.
    pub depth: f64,
    /// Storeys over the raised basement, 2 or 3.
    pub storeys: u32,
    /// Height of the raised basement (or garage) to the first floor.
    pub basement: f64,
    /// Floor to floor.
    pub floor: f64,
    pub bay: BaySpec,
    pub garage: bool,
    /// Property line to front wall.
    pub setback: f64,
    /// Bay on the right and entry on the left instead.
    pub mirror: bool,
    pub seed: u64,
    /// Pitch of the main roof and the front gable.
    pub pitch_deg: f64,
    /// Space between the side walls and the lot lines.
    pub side_gap: f64,
    /// Windows in the left side wall, for a house on a corner.
    pub corner: bool,
    /// Two-over-two sashes instead of one-over-one.
    pub two_over_two: bool,
    /// A shop in the ground storey instead of the raised basement, like the Victorians along
    /// Haight Street: storefront at the sidewalk, door to the flats beside it, no stoop.
    pub shop: bool,
}

impl RowHouseSpec {
    /// Gabled Queen Anne row house like 710-720 Steiner: 25 ft lot, 8.5 ft raised basement, two
    /// floors of 11.5 ft, a 9.5 ft cutaway bay and a 48 degree front gable peaking about 45 ft
    /// above the sidewalk.
    pub fn queen_anne(seed: u64) -> Self {
        Self {
            style: RowStyle::QueenAnne,
            lot_width: 25.0 * FT,
            depth: 52.0 * FT,
            storeys: 2,
            basement: 8.5 * FT,
            floor: 11.5 * FT,
            bay: BaySpec {
                kind: BayKind::Cutaway,
                width: 9.5 * FT,
                depth: 2.5 * FT,
            },
            garage: false,
            setback: 15.0 * FT,
            mirror: false,
            seed,
            pitch_deg: 48.0,
            side_gap: 0.5 * FT,
            corner: false,
            two_over_two: false,
            shop: false,
        }
    }

    /// Bay-window Italianate of the 1870s: slanted two-storey bay, false front, rustic siding.
    pub fn italianate(seed: u64) -> Self {
        Self {
            style: RowStyle::Italianate,
            floor: 12.0 * FT,
            bay: BaySpec {
                kind: BayKind::Slanted,
                width: 9.5 * FT,
                depth: 2.5 * FT,
            },
            pitch_deg: 18.0,
            two_over_two: true,
            ..Self::queen_anne(seed)
        }
    }

    /// Stick-Eastlake row house of the 1880s: square bay, sticks, long brackets.
    pub fn stick(seed: u64) -> Self {
        Self {
            style: RowStyle::Stick,
            floor: 12.0 * FT,
            bay: BaySpec {
                kind: BayKind::Square,
                width: 9.0 * FT,
                depth: 3.0 * FT,
            },
            pitch_deg: 18.0,
            two_over_two: true,
            ..Self::queen_anne(seed)
        }
    }

    /// Queen Anne tower house like 722 Steiner: three floors over the basement, octagonal tower
    /// at the left front corner with a bell roof, hipped main roof, fish-scale second storey.
    pub fn queen_anne_tower(seed: u64) -> Self {
        Self {
            style: RowStyle::QueenAnneTower,
            storeys: 3,
            floor: 11.0 * FT,
            depth: 58.0 * FT,
            pitch_deg: 40.0,
            ..Self::queen_anne(seed)
        }
    }

    pub fn new(style: RowStyle, seed: u64) -> Self {
        match style {
            RowStyle::Italianate => Self::italianate(seed),
            RowStyle::Stick => Self::stick(seed),
            RowStyle::QueenAnne => Self::queen_anne(seed),
            RowStyle::QueenAnneTower => Self::queen_anne_tower(seed),
        }
    }

    /// Flats over a shop, as on Haight Street: a 13.5 ft shop storey at the sidewalk, the front
    /// wall on the property line, the bay hanging over the sidewalk. Any style but the tower.
    pub fn over_shop(style: RowStyle, seed: u64) -> Self {
        let style = if style == RowStyle::QueenAnneTower {
            RowStyle::QueenAnne
        } else {
            style
        };
        Self {
            basement: 13.5 * FT,
            setback: 0.0,
            garage: false,
            shop: true,
            ..Self::new(style, seed)
        }
    }

    /// The same house with every length times `k`.
    pub fn scaled(&self, k: f64) -> Self {
        Self {
            lot_width: self.lot_width * k,
            depth: self.depth * k,
            basement: self.basement * k,
            floor: self.floor * k,
            bay: BaySpec {
                width: self.bay.width * k,
                depth: self.bay.depth * k,
                ..self.bay
            },
            setback: self.setback * k,
            side_gap: self.side_gap * k,
            ..self.clone()
        }
    }

    fn check(&self) -> Result<(), String> {
        for (name, v, lo, hi) in [
            ("lot_width", self.lot_width, 3.0, 20.0),
            ("depth", self.depth, 5.0, 40.0),
            ("basement", self.basement, 0.8, 5.0),
            ("floor", self.floor, 2.0, 6.0),
            ("bay.width", self.bay.width, 0.8, 8.0),
            ("bay.depth", self.bay.depth, 0.2, 2.0),
            (
                "setback",
                self.setback,
                if self.shop { 0.0 } else { 1.0 },
                12.0,
            ),
            ("pitch_deg", self.pitch_deg, 8.0, 65.0),
            ("side_gap", self.side_gap, 0.0, 2.0),
        ] {
            if !(v.is_finite() && v >= lo && v <= hi) {
                return Err(format!(
                    "{name} is {v}; give a value from {lo} to {hi} m (or degrees)"
                ));
            }
        }
        if !(1..=4).contains(&self.storeys) {
            return Err(format!("storeys is {}; give 1 to 4", self.storeys));
        }
        if self.shop && self.style == RowStyle::QueenAnneTower {
            return Err("a house over a shop has no corner tower; use QueenAnne".into());
        }
        if self.shop && self.basement < 3.0 {
            return Err(format!(
                "basement is {} m; a shop storey needs 3 m or more",
                self.basement
            ));
        }
        if self.lot_width - 2.0 * self.side_gap < 2.5 {
            return Err("side_gap leaves less than 2.5 m of house; make it smaller".into());
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Meshes
// ---------------------------------------------------------------------------------------------

fn v2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

/// Prism over a flat outline (any winding, concave allowed) moved by `off`: flat sides, sharp
/// edges.
fn extrude(poly: &[DVec3], off: DVec3) -> PieceMesh {
    let mut p: Vec<DVec3> = Vec::with_capacity(poly.len());
    for &q in poly {
        if p.last().is_none_or(|l: &DVec3| l.distance(q) > 1e-7) {
            p.push(q);
        }
    }
    while p.len() > 1 && p[0].distance(p[p.len() - 1]) < 1e-7 {
        p.pop();
    }
    let mut k = Mesher::default();
    if p.len() < 3 || off.length() < 1e-9 {
        return k.done();
    }
    let a = off.normalize();
    let t = a.any_orthonormal_vector();
    let b = a.cross(t);
    let mut q: Vec<DVec2> = p
        .iter()
        .map(|v| v2((*v - p[0]).dot(t), (*v - p[0]).dot(b)))
        .collect();
    let area: f64 = (0..q.len())
        .map(|i| q[i].perp_dot(q[(i + 1) % q.len()]))
        .sum();
    if area.abs() < 1e-10 {
        return k.done();
    }
    if area < 0.0 {
        p.reverse();
        q.reverse();
    }
    let tris = triangulate_region(std::slice::from_ref(&q));
    for (shift, nrm) in [(DVec3::ZERO, -a), (off, a)] {
        let ids: Vec<u32> = p
            .iter()
            .zip(&q)
            .map(|(v, uv)| k.v(*v + shift, nrm, *uv, 0.0))
            .collect();
        for tr in &tris {
            k.tri(tr.map(|i| ids[i as usize]));
        }
    }
    let n = p.len();
    let h = off.length();
    let mut run = 0.0;
    for i in 0..n {
        let (u, w) = (p[i], p[(i + 1) % n]);
        let nrm = (w - u).cross(off).normalize_or_zero();
        let len = u.distance(w);
        let ids = [
            k.v(u, nrm, v2(run, 0.0), 0.5),
            k.v(w, nrm, v2(run + len, 0.0), 0.5),
            k.v(w + off, nrm, v2(run + len, h), 0.5),
            k.v(u + off, nrm, v2(run, h), 0.5),
        ];
        k.quad(ids);
        run += len;
    }
    k.done()
}

/// Upright prism over an outline in plan, as (x, z).
fn prism_y(o: &[DVec2], y0: f64, y1: f64) -> PieceMesh {
    let p: Vec<DVec3> = o.iter().map(|q| v3(q.x, y0, q.y)).collect();
    extrude(&p, DVec3::Y * (y1 - y0))
}

/// Box with lightly worn edges.
fn board(lo: DVec3, hi: DVec3) -> PieceMesh {
    soft_box(lo.min(hi), lo.max(hi), 0.004)
}

/// Sharp box between two corners.
fn block(lo: DVec3, hi: DVec3) -> PieceMesh {
    let (lo, hi) = (lo.min(hi), lo.max(hi));
    extrude(
        &[
            v3(lo.x, lo.y, lo.z),
            v3(hi.x, lo.y, lo.z),
            v3(hi.x, lo.y, hi.z),
            v3(lo.x, lo.y, hi.z),
        ],
        DVec3::Y * (hi.y - lo.y),
    )
}

fn closed(p: Vec<DVec2>) -> Vec<DVec2> {
    let mut p = p;
    if p.first() != p.last() {
        p.push(p[0]);
    }
    p
}

/// Moulding along local x from `a` to `b`, its profile `(out, up)` standing out towards +z.
fn run_x(profile: Vec<DVec2>, a: f64, b: f64) -> PieceMesh {
    sweep(
        &closed(profile),
        &[v3(a, 0.0, 0.0), v3(b, 0.0, 0.0)],
        DVec3::Y,
        false,
    )
}

/// Turned piece about the y axis through `at`; profile (radius, height) from the axis round to
/// the axis.
fn turned(profile: &[(f64, f64)], at: DVec3, sides: usize) -> PieceMesh {
    let p: Vec<DVec2> = profile.iter().map(|q| v2(q.0, q.1)).collect();
    lathe(&p, at, sides)
}

/// Turned baluster or spindle `h` high, `r` at its thickest.
fn baluster(at: DVec3, h: f64, r: f64) -> PieceMesh {
    let s = |a: f64, b: f64| (a * r, b * h);
    turned(
        &[
            s(0.0, 0.0),
            s(0.85, 0.0),
            s(0.85, 0.08),
            s(0.55, 0.12),
            s(0.5, 0.18),
            s(1.0, 0.35),
            s(0.75, 0.55),
            s(0.42, 0.72),
            s(0.5, 0.82),
            s(0.85, 0.88),
            s(0.85, 1.0),
            s(0.0, 1.0),
        ],
        at,
        8,
    )
}

/// Bracket in its own frame: back on `z = 0`, foot at `y = 0`, top `h` high and `d` deep,
/// `w` wide along x. A cove that rolls out to a square top block.
fn bracket(w: f64, h: f64, d: f64) -> PieceMesh {
    let mut o = vec![v2(0.0, 0.0), v2(d * 0.16, 0.0)];
    for i in 1..=10 {
        let t = f64::from(i) / 10.0;
        o.push(v2(
            d * (0.16 + 0.84 * t.powf(1.7)),
            h * (0.03 + 0.79 * t.powf(0.55)),
        ));
    }
    o.push(v2(d, h));
    o.push(v2(0.0, h));
    let p: Vec<DVec3> = o.iter().map(|q| v3(-w * 0.5, q.y, q.x)).collect();
    extrude(&p, DVec3::X * w)
}

/// Moves a mesh.
fn moved(mut m: PieceMesh, by: DVec3) -> PieceMesh {
    for v in &mut m.vertices {
        v.pos = (DVec3::from(v.pos.map(f64::from)) + by)
            .as_vec3()
            .to_array();
    }
    m
}

/// Mirrors a mesh in the plane `x = w / 2`, keeping it closed and facing out.
fn mirror_mesh(mut m: PieceMesh, w: f64) -> PieceMesh {
    for v in &mut m.vertices {
        v.pos[0] = (w - f64::from(v.pos[0])) as f32;
        v.normal[0] = -v.normal[0];
    }
    for t in m.indices.chunks_exact_mut(3) {
        t.swap(1, 2);
    }
    m
}

fn mesh_join(a: &mut PieceMesh, b: &PieceMesh) {
    let k = a.vertices.len() as u32;
    a.vertices.extend_from_slice(&b.vertices);
    a.indices.extend(b.indices.iter().map(|i| i + k));
}

/// A wall plane: `at(u, y, out)` runs `u` along the wall, `y` up and `out` out of its face.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Face {
    o: DVec3,
    a: DVec3,
    n: DVec3,
    len: f64,
}

impl Face {
    /// From `p` to `q` in plan, given as (x, z); the outside is on the right seen from above.
    fn new(p: DVec2, q: DVec2) -> Self {
        let d = v3(q.x - p.x, 0.0, q.y - p.y);
        let len = d.length();
        let a = d / len;
        Self {
            o: v3(p.x, 0.0, p.y),
            a,
            n: a.cross(DVec3::Y),
            len,
        }
    }
    /// The street front at `z`, with `u = x`.
    fn front(z: f64) -> Self {
        Self::new(v2(0.0, z), v2(1.0, z))
    }
    fn at(&self, u: f64, y: f64, out: f64) -> DVec3 {
        self.o + self.a * u + DVec3::Y * y + self.n * out
    }
    fn turn(&self) -> DMat3 {
        DMat3::from_cols(self.a, DVec3::Y, self.n)
    }
    /// Takes a mesh drawn with x along the wall, y up and z out of it to `(u, y)`.
    fn map(&self, mut m: PieceMesh, u: f64, y: f64) -> PieceMesh {
        let r = self.turn();
        for v in &mut m.vertices {
            let p = DVec3::from(v.pos.map(f64::from));
            v.pos = (r * p + self.at(u, y, 0.0)).as_vec3().to_array();
            v.normal = (r * DVec3::from(v.normal.map(f64::from)))
                .as_vec3()
                .to_array();
        }
        m
    }
    fn panel(&self, u0: f64, y0: f64, u1: f64, y1: f64, out0: f64, out1: f64) -> PieceMesh {
        self.poly(
            &[v2(u0, y0), v2(u1, y0), v2(u1, y1), v2(u0, y1)],
            out0,
            out1,
        )
    }
    fn poly(&self, pts: &[DVec2], out0: f64, out1: f64) -> PieceMesh {
        let p: Vec<DVec3> = pts.iter().map(|q| self.at(q.x, q.y, out0)).collect();
        extrude(&p, self.n * (out1 - out0))
    }
    fn frame(&self) -> WallFrame {
        WallFrame {
            origin: v2(self.o.x, -self.o.z),
            along: v2(self.a.x, -self.a.z),
            inward: v2(-self.n.x, self.n.z),
        }
    }
}

/// Left and right end of a convex outline at height `y`.
fn span(o: &[DVec2], y: f64) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    for i in 0..o.len() {
        let (a, b) = (o[i], o[(i + 1) % o.len()]);
        if y < a.y.min(b.y) - 1e-9 || y > a.y.max(b.y) + 1e-9 {
            continue;
        }
        if (b.y - a.y).abs() < 1e-12 {
            lo = lo.min(a.x.min(b.x));
            hi = hi.max(a.x.max(b.x));
        } else {
            let t = ((y - a.y) / (b.y - a.y)).clamp(0.0, 1.0);
            let x = a.x + (b.x - a.x) * t;
            lo = lo.min(x);
            hi = hi.max(x);
        }
    }
    (lo <= hi).then_some((lo, hi))
}

fn y_range(o: &[DVec2]) -> (f64, f64) {
    o.iter()
        .fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p.y), b.max(p.y)))
}

fn area2(c: &[DVec2]) -> f64 {
    (0..c.len())
        .map(|i| c[i].perp_dot(c[(i + 1) % c.len()]))
        .sum::<f64>()
        * 0.5
}

/// Cuts a convex outline with rectangular holes `[u0, y0, u1, y1]` into four-sided cells, band by
/// band, at most `max_w` wide where both sides are upright.
fn cells(o: &[DVec2], holes: &[[f64; 4]], breaks: &[f64], max_w: f64) -> Vec<Vec<DVec2>> {
    let (ylo, yhi) = y_range(o);
    let mut ys: Vec<f64> = o
        .iter()
        .map(|p| p.y)
        .chain(holes.iter().flat_map(|h| [h[1], h[3]]))
        .chain(breaks.iter().copied())
        .filter(|y| *y >= ylo && *y <= yhi)
        .collect();
    ys.sort_by(f64::total_cmp);
    ys.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
    let mut out = Vec::new();
    for w in ys.windows(2) {
        let (ya, yb) = (w[0], w[1]);
        if yb - ya < 1e-6 {
            continue;
        }
        let ym = (ya + yb) * 0.5;
        let (Some(sa), Some(sb), Some(sm)) = (span(o, ya), span(o, yb), span(o, ym)) else {
            continue;
        };
        // (left, right, left is the outline, right is the outline)
        let mut iv = vec![(sm.0, sm.1, true, true)];
        for h in holes.iter().filter(|h| h[1] <= ym && h[3] >= ym) {
            iv = iv
                .into_iter()
                .flat_map(|(l, r, lo, ro)| {
                    let mut v = Vec::new();
                    if h[0] > l + 1e-6 {
                        v.push((l, h[0].min(r), lo, ro && h[0] >= r));
                    }
                    if h[2] < r - 1e-6 {
                        v.push((h[2].max(l), r, lo && h[2] <= l, ro));
                    }
                    v
                })
                .collect();
        }
        for (l, r, lo, ro) in iv {
            let (la, lb) = if lo { (sa.0, sb.0) } else { (l, l) };
            let (ra, rb) = if ro { (sa.1, sb.1) } else { (r, r) };
            let upright = (la - lb).abs() < 1e-9 && (ra - rb).abs() < 1e-9;
            let k = if upright {
                ((ra - la) / max_w).ceil().max(1.0) as usize
            } else {
                1
            };
            for i in 0..k {
                let (a0, a1) = if k == 1 {
                    ((la, lb), (ra, rb))
                } else {
                    let x0 = la + (ra - la) * i as f64 / k as f64;
                    let x1 = la + (ra - la) * (i + 1) as f64 / k as f64;
                    ((x0, x0), (x1, x1))
                };
                let mut c = vec![v2(a0.0, ya), v2(a1.0, ya), v2(a1.1, yb), v2(a0.1, yb)];
                c.dedup_by(|a, b| a.distance(*b) < 1e-7);
                if c.len() > 1 && c[0].distance(c[c.len() - 1]) < 1e-7 {
                    c.pop();
                }
                if c.len() >= 3 && area2(&c) > 1e-5 {
                    out.push(c);
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Cover {
    /// Lap or rustic boards of this exposure.
    Siding(f64),
    FishScale,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hood {
    /// Frieze board and a small cornice.
    Cap,
    /// Cap on two brackets (Italianate).
    Bracketed,
    /// Head board running past the casings, with a sawn crest (Stick).
    Eared,
    /// Small pediment (Queen Anne).
    Pediment,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum OpenKind {
    Window(Hood),
    Door,
    Garage,
    /// Storefront: bulkhead, display glass, transom lights and a recessed entry.
    Shop,
    /// Where a bay or tower opens the wall; nothing is set in it.
    Hole,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Open {
    uc: f64,
    ys: f64,
    w: f64,
    h: f64,
    kind: OpenKind,
}

impl Open {
    fn rect(&self) -> [f64; 4] {
        [
            self.uc - self.w * 0.5,
            self.ys,
            self.uc + self.w * 0.5,
            self.ys + self.h,
        ]
    }
}

#[derive(Clone, Debug)]
struct WallLay {
    face: Face,
    outline: Vec<DVec2>,
    cover: Cover,
    role: f32,
    opens: Vec<Open>,
}

#[derive(Clone, Debug)]
struct BayLay {
    kind: BayKind,
    x0: f64,
    x1: f64,
    d: f64,
    top: f64,
    /// Plan corners (x, z) from the wall on the left round to the wall on the right.
    pts: Vec<DVec2>,
}

#[derive(Clone, Copy, Debug)]
struct TowerLay {
    c: DVec2,
    r: f64,
    /// Apothem: centre to a face.
    a: f64,
    top: f64,
    roof_h: f64,
}

impl TowerLay {
    fn corner(&self, k: usize) -> DVec2 {
        let t = FRAC_PI_8 + FRAC_PI_4 * k as f64;
        self.c + v2(t.cos(), t.sin()) * self.r
    }
    /// Face `k` runs from corner `k + 1` to corner `k`; face 5 is the one on the front wall.
    fn face(&self, k: usize) -> Face {
        Face::new(self.corner((k + 1) % 8), self.corner(k))
    }
}

#[derive(Clone, Debug)]
struct Lay {
    style: RowStyle,
    x0: f64,
    x1: f64,
    zf: f64,
    zb: f64,
    b: f64,
    f: f64,
    n: u32,
    e: f64,
    /// Top of the front wall.
    top: f64,
    bay: Option<BayLay>,
    tower: Option<TowerLay>,
    dc: f64,
    dh: f64,
    lx0: f64,
    lx1: f64,
    p: f64,
    risers: u32,
    rise: f64,
    run: f64,
    sx0: f64,
    sx1: f64,
    pitch: f64,
    ov: f64,
    /// Front gable over the projecting soffit (Queen Anne row house).
    gable: bool,
    zg: f64,
    parapet: Option<f64>,
    /// Shop in the ground storey (no stoop, no bay foot).
    shop: bool,
    walls: Vec<WallLay>,
    levels: Vec<f64>,
}

impl Lay {
    fn xm(&self) -> f64 {
        (self.x0 + self.x1) * 0.5
    }
    fn half(&self) -> f64 {
        (self.x1 - self.x0) * 0.5
    }
    /// Height of the front gable above the wall top.
    fn gable_h(&self) -> f64 {
        self.half() * self.pitch.to_radians().tan()
    }
}

/// Adds a wall cut into bands `(y0, y1, cover, role)`; openings go to the band that holds their
/// middle, holes are clipped to every band they cross.
fn banded(
    walls: &mut Vec<WallLay>,
    face: Face,
    u0: f64,
    u1: f64,
    bands: &[(f64, f64, Cover, f32)],
    opens: &[Open],
) {
    for &(y0, y1, cover, role) in bands {
        if y1 - y0 < 0.05 {
            continue;
        }
        let mut o = Vec::new();
        for p in opens {
            let mid = p.ys + p.h * 0.5;
            if p.kind == OpenKind::Hole {
                let (a, b) = (p.ys.max(y0), (p.ys + p.h).min(y1));
                if b - a > 1e-6 {
                    o.push(Open {
                        ys: a,
                        h: b - a,
                        ..*p
                    });
                }
            } else if mid >= y0 && mid < y1 {
                o.push(*p);
            }
        }
        walls.push(WallLay {
            face,
            outline: vec![v2(u0, y0), v2(u1, y0), v2(u1, y1), v2(u0, y1)],
            cover,
            role,
            opens: o,
        });
    }
}

fn lay(s: &RowHouseSpec) -> Lay {
    let (x0, x1) = (s.side_gap, s.lot_width - s.side_gap);
    let wd = x1 - x0;
    let zf = -s.setback;
    let zb = zf - s.depth;
    let (b, f, n) = (s.basement, s.floor, s.storeys);
    let e = b + f64::from(n) * f;
    let win_h = (f - 1.3).clamp(0.9, 2.3);
    let sill = (f - win_h) * 0.55;
    let qa = matches!(s.style, RowStyle::QueenAnne | RowStyle::QueenAnneTower);
    let exposure = if qa { 0.115 } else { 0.15 };
    let siding = Cover::Siding(exposure);
    // the entry: landing at the first floor on the right, stoop down to the sidewalk
    let dw = (wd * 0.15).clamp(0.85, 1.1);
    let lw = (dw + 0.85).min(wd * 0.4);
    let lx1 = x1 - 0.08;
    let lx0 = lx1 - lw;
    let dc = (lx0 + lx1) * 0.5;
    let p = (s.setback * 0.28).min(1.25);
    let dh = (f * 0.86).clamp(2.2, 3.0);
    let risers = (b / 0.19).ceil().max(2.0) as u32;
    let rise = b / f64::from(risers);
    let run = ((s.setback - p - 0.05) / f64::from(risers - 1)).clamp(0.2, 0.28);
    let sw = (lw - 0.3).max(0.8);
    let (sx0, sx1) = (dc - sw * 0.5, dc + sw * 0.5);
    let hood = match s.style {
        RowStyle::Italianate => Hood::Bracketed,
        RowStyle::Stick => Hood::Eared,
        _ => Hood::Cap,
    };
    let win = |uc: f64, ys: f64, w: f64, h: f64| Open {
        uc,
        ys,
        w,
        h,
        kind: OpenKind::Window(hood),
    };
    let mut walls = Vec::new();
    let levels: Vec<f64> = (0..=n).map(|k| b + f64::from(k) * f).collect();

    let tower = (s.style == RowStyle::QueenAnneTower).then(|| {
        let a = (wd * 0.19).clamp(0.9, 2.2);
        TowerLay {
            c: v2(x0 + a, zf + a),
            r: a / FRAC_PI_8.cos(),
            a,
            top: e + 0.45 * f,
            roof_h: a * 2.7,
        }
    });
    let bay = tower.is_none().then(|| {
        let bw = s.bay.width.min(wd * 0.5);
        let d = s.bay.depth.min(bw * 0.3);
        let bx0 = x0 + 0.3;
        let bx1 = bx0 + bw;
        let kind = s.bay.kind;
        let pts = match kind {
            BayKind::Square => vec![v2(bx0, zf), v2(bx0, zf + d), v2(bx1, zf + d), v2(bx1, zf)],
            _ => vec![
                v2(bx0, zf),
                v2(bx0 + d, zf + d),
                v2(bx1 - d, zf + d),
                v2(bx1, zf),
            ],
        };
        let top = if qa && kind == BayKind::Cutaway {
            e - SOFFIT
        } else {
            e + 0.1 * f
        };
        BayLay {
            kind,
            x0: bx0,
            x1: bx1,
            d,
            top,
            pts,
        }
    });
    let gable = s.style == RowStyle::QueenAnne;
    let zg = match &bay {
        Some(bl) if gable && bl.kind == BayKind::Cutaway => zf + bl.d,
        _ => zf,
    };
    let parapet = (!qa).then_some(e + 0.42 * f);
    let top = if let Some(pp) = parapet {
        pp
    } else if zg > zf + 1e-3 {
        e - SOFFIT
    } else {
        e
    };

    // ---- front: raised basement, then the storeys
    let front = Face::front(zf);
    let mut holes = Vec::new();
    if let Some(bl) = &bay {
        // over a shop the bay hangs from the first floor; otherwise it stands on a foot
        let ys = if s.shop { b } else { -0.4 };
        holes.push(Open {
            uc: (bl.x0 + bl.x1) * 0.5,
            ys,
            w: bl.x1 - bl.x0,
            h: bl.top - ys,
            kind: OpenKind::Hole,
        });
    }
    if let Some(t) = &tower {
        holes.push(Open {
            uc: t.c.x,
            ys: -0.4,
            w: 2.0 * t.r * FRAC_PI_8.sin(),
            h: e + 0.4,
            kind: OpenKind::Hole,
        });
    }
    let mut ground = holes.clone();
    if s.shop {
        // the flats' street door beside the storefront, which takes the rest of the front
        ground.retain(|o| o.ys < b);
        let door_h = (b - 1.1).clamp(2.2, 2.6);
        ground.push(Open {
            uc: dc,
            ys: 0.0,
            w: dw,
            h: door_h,
            kind: OpenKind::Door,
        });
        let (s0, s1) = (x0 + 0.3, dc - dw * 0.5 - 0.4);
        ground.push(Open {
            uc: (s0 + s1) * 0.5,
            ys: 0.0,
            w: s1 - s0,
            h: b - 1.0,
            kind: OpenKind::Shop,
        });
    }
    banded(
        &mut walls,
        front,
        x0,
        x1,
        &[(-0.4, b, siding, role::BASE)],
        &ground,
    );
    let mut opens = holes.clone();
    if s.shop {
        // over a shop the first floor has a window where the entry would be
        opens.push(win(dc, b + sill, dw.min(0.95), win_h));
    } else {
        opens.push(Open {
            uc: dc,
            ys: b,
            w: dw,
            h: dh,
            kind: OpenKind::Door,
        });
    }
    let left = match (&bay, &tower) {
        (Some(bl), _) => bl.x1,
        (_, Some(t)) => t.c.x + t.a,
        _ => x0,
    };
    let (g0, g1) = (left + 0.3, lx0 - 0.22);
    let gap_w = (g1 - g0).min(1.0);
    for k in 0..n {
        let y = levels[k as usize] + sill;
        if g1 - g0 >= 0.7 {
            opens.push(win((g0 + g1) * 0.5, y, gap_w - 0.15, win_h));
        }
        if k > 0 {
            opens.push(win(dc, y, dw.min(0.95), win_h));
        }
    }
    let mut bands: Vec<(f64, f64, Cover, f32)> = (0..n as usize)
        .map(|k| {
            let fish = s.style == RowStyle::QueenAnneTower && k == 1;
            (
                levels[k],
                levels[k + 1],
                if fish { Cover::FishScale } else { siding },
                if fish { role::SHINGLE } else { role::BODY },
            )
        })
        .collect();
    if top > e {
        bands.push((e, top, siding, role::BODY));
    } else if let Some(l) = bands.last_mut() {
        l.1 = top;
    }
    banded(&mut walls, front, x0, x1, &bands, &opens);

    // ---- sides and back
    let body_bands: Vec<(f64, f64, Cover, f32)> = std::iter::once((-0.4, b, siding, role::BASE))
        .chain((0..n as usize).map(|k| (levels[k], levels[k + 1], siding, role::BODY)))
        .collect();
    let side_l = Face::new(v2(x0, zb), v2(x0, zf));
    let mut side_opens = Vec::new();
    if s.corner {
        for k in 0..n as usize {
            for t in [0.2, 0.42, 0.64] {
                side_opens.push(win(s.depth * t, levels[k] + sill, 0.85, win_h));
            }
        }
    }
    banded(&mut walls, side_l, 0.0, s.depth, &body_bands, &side_opens);
    banded(
        &mut walls,
        Face::new(v2(x1, zf), v2(x1, zb)),
        0.0,
        s.depth,
        &body_bands,
        &[],
    );
    let rear: Vec<Open> = (0..n as usize)
        .flat_map(|k| [0.28, 0.72].map(|t| win(wd * t, levels[k] + sill, 0.85, win_h)))
        .collect();
    banded(
        &mut walls,
        Face::new(v2(x1, zb), v2(x0, zb)),
        0.0,
        wd,
        &body_bands,
        &rear,
    );

    // ---- bay: a plain foot in the basement (none over a shop), the bay itself above
    if let Some(bl) = &bay {
        if !s.shop {
            let foot = [
                v2(bl.x0, zf),
                v2(bl.x0, zf + bl.d),
                v2(bl.x1, zf + bl.d),
                v2(bl.x1, zf),
            ];
            for i in 0..3 {
                let fc = Face::new(foot[i], foot[i + 1]);
                let mut o = Vec::new();
                if i == 1 {
                    o.push(if s.garage {
                        Open {
                            uc: fc.len * 0.5,
                            ys: 0.0,
                            w: (fc.len - 0.5).min(2.6),
                            h: (b - 0.35).min(2.3),
                            kind: OpenKind::Garage,
                        }
                    } else {
                        Open {
                            uc: fc.len * 0.5,
                            ys: b * 0.38,
                            w: (fc.len * 0.35).min(1.0),
                            h: b * 0.35,
                            kind: OpenKind::Window(Hood::Cap),
                        }
                    });
                }
                banded(
                    &mut walls,
                    fc,
                    0.0,
                    fc.len,
                    &[(-0.4, b, siding, role::BASE)],
                    &o,
                );
            }
        }
        for i in 0..bl.pts.len() - 1 {
            let fc = Face::new(bl.pts[i], bl.pts[i + 1]);
            let w = (fc.len - 0.36).min(1.05);
            let o: Vec<Open> = if w < 0.38 {
                Vec::new()
            } else {
                (0..n as usize)
                    .map(|k| win(fc.len * 0.5, levels[k] + sill, w, win_h))
                    .collect()
            };
            let bands: Vec<_> = (0..n as usize)
                .map(|k| {
                    (
                        levels[k],
                        if k + 1 == n as usize {
                            bl.top
                        } else {
                            levels[k + 1]
                        },
                        siding,
                        role::BODY,
                    )
                })
                .chain((bl.top > e).then_some((e, bl.top, siding, role::BODY)))
                .map(|mut q| {
                    if q.1 > bl.top {
                        q.1 = bl.top;
                    }
                    q
                })
                .collect();
            banded(&mut walls, fc, 0.0, fc.len, &bands, &o);
        }
    }

    // ---- tower: seven faces, the eighth on the front wall
    if let Some(t) = &tower {
        for k in (0..8).filter(|k| *k != 5) {
            let fc = t.face(k);
            let mut b2: Vec<_> = std::iter::once((-0.4, b, siding, role::BASE))
                .chain(bands.iter().copied().filter(|q| q.0 < e))
                .collect();
            if let Some(l) = b2.last_mut() {
                l.1 = e;
            }
            b2.push((e, t.top, siding, role::BODY));
            let front_ish = fc.n.z > -0.1;
            let w = (fc.len - 0.4).min(0.85);
            let mut o = Vec::new();
            if front_ish && w > 0.4 {
                for k in 0..n as usize {
                    o.push(win(fc.len * 0.5, levels[k] + sill, w, win_h));
                }
                o.push(win(
                    fc.len * 0.5,
                    e + 0.3,
                    w * 0.8,
                    (t.top - e - 0.75).max(0.4),
                ));
            }
            banded(&mut walls, fc, 0.0, fc.len, &b2, &o);
        }
    }

    // ---- Queen Anne gable field below the collar, with a pair of attic windows
    let pitch = s.pitch_deg;
    let mut lay = Lay {
        style: s.style,
        x0,
        x1,
        zf,
        zb,
        b,
        f,
        n,
        e,
        top,
        bay,
        tower,
        dc,
        dh,
        lx0,
        lx1,
        p,
        risers,
        rise,
        run,
        sx0,
        sx1,
        pitch,
        ov: if qa { 0.35 } else { 0.25 },
        gable,
        zg,
        parapet,
        shop: s.shop,
        walls: Vec::new(),
        levels,
    };
    if gable {
        let g = lay.gable_h();
        let yc = e + g * 0.62;
        let hs = lay.half() * (1.0 - 0.62);
        let xm = lay.xm();
        let outline = vec![v2(x0, e), v2(x1, e), v2(xm + hs, yc), v2(xm - hs, yc)];
        let wh = (yc - e - 0.6 - g * 0.08).min(1.4);
        let ww = (lay.half() * 0.2).min(0.62);
        let mut o = Vec::new();
        let ys = e + g * 0.08 + 0.1;
        let fits = span(&outline, ys + wh)
            .is_some_and(|(l, r)| l < xm - ww * 1.6 - 0.2 && r > xm + ww * 1.6 + 0.2);
        if wh > 0.5 && fits {
            for sx in [-1.0, 1.0] {
                o.push(Open {
                    uc: xm + sx * (ww * 0.5 + 0.12),
                    ys,
                    w: ww,
                    h: wh,
                    kind: OpenKind::Window(Hood::Pediment),
                });
            }
        }
        walls.push(WallLay {
            face: Face::front(zg),
            outline,
            cover: Cover::FishScale,
            role: role::SHINGLE,
            opens: o,
        });
    }
    lay.walls = walls;
    lay
}

// ---------------------------------------------------------------------------------------------
// Building
// ---------------------------------------------------------------------------------------------

struct Build<'a> {
    s: &'a RowHouseSpec,
    l: Lay,
    m: BuildingModel,
    detail: Vec<u8>,
    seed: u64,
}

impl Build<'_> {
    fn next(&mut self) -> u64 {
        self.seed = self
            .seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.seed >> 17
    }

    fn add(
        &mut self,
        mesh: PieceMesh,
        stuff: Stuff,
        role: f32,
        bears: bool,
        detail: u8,
    ) -> Option<u32> {
        self.m.tint = role;
        self.m.bears = bears;
        let id = self.m.once(mesh, stuff);
        if id.is_some() {
            self.detail.push(detail);
        }
        id
    }

    fn wood(&mut self, mesh: PieceMesh, role: f32) -> Option<u32> {
        self.add(mesh, Stuff::PaintedWood, role, false, CORE)
    }

    fn fine(&mut self, mesh: PieceMesh, role: f32) -> Option<u32> {
        self.add(mesh, Stuff::PaintedWood, role, false, FINE)
    }

    fn touch(&mut self, a: Option<u32>, b: Option<u32>, point: DVec3, normal: DVec3, area: f64) {
        if let (Some(a), Some(b)) = (a, b) {
            self.m.contacts.push(Contact {
                a,
                b,
                point,
                normal,
                area,
            });
        }
    }

    /// Takes over laid pieces, without their open backing.
    fn laid(&mut self, set: PieceSet, stuff: Stuff, role: f32, lift: f64) {
        let set = set.y_up();
        let base = self.m.shapes.len() as u32;
        for sh in set.shapes {
            self.m.shape_lods(sh.lods, stuff);
        }
        for i in set.instances {
            let mut mm = i.m;
            mm[1][3] += lift as f32;
            self.m.pieces.push(ModelPiece {
                m: mm,
                shape: base + i.shape,
                seed: i.seed,
                tint: role,
                bears: false,
                storey: 0,
            });
            self.detail.push(SKIN);
        }
    }

    fn walls(&mut self) {
        let walls = std::mem::take(&mut self.l.walls);
        for w in &walls {
            let holes: Vec<[f64; 4]> = w.opens.iter().map(Open::rect).collect();
            let levels = self.l.levels.clone();
            for c in cells(&w.outline, &holes, &levels, 3.6) {
                let pts: Vec<DVec3> = c.iter().map(|p| w.face.at(p.x, p.y, 0.0)).collect();
                self.add(
                    extrude(&pts, -w.face.n * SHEATH),
                    Stuff::PaintedWood,
                    w.role,
                    true,
                    CORE,
                );
            }
            match w.cover {
                Cover::Siding(exposure) => {
                    let spec = WallCoverSpec {
                        cover: WallCover::LapSiding {
                            exposure,
                            lap: 0.03,
                            thickness: 0.016,
                            max_length: 3.6,
                        },
                        heads: HeadCourse::None,
                        course_origin: y_range(&w.outline).0,
                        wobble: 0.5,
                        ..WallCoverSpec::lap_siding()
                    };
                    let polys: Vec<Vec<DVec2>> = holes
                        .iter()
                        .map(|h| {
                            vec![
                                v2(h[0], h[1]),
                                v2(h[2], h[1]),
                                v2(h[2], h[3]),
                                v2(h[0], h[3]),
                            ]
                        })
                        .collect();
                    let seed = self.next();
                    if let Ok(set) = lay_wall(&w.face.frame(), &w.outline, &polys, &spec, seed) {
                        self.laid(set, Stuff::PaintedWood, w.role, 0.0);
                    }
                }
                Cover::FishScale => self.fish_scale(&w.face, &w.outline, &holes, w.role),
            }
            for o in &w.opens {
                match o.kind {
                    OpenKind::Window(h) => self.window(&w.face, o, h),
                    OpenKind::Door => self.door(&w.face, o),
                    OpenKind::Garage => self.garage(&w.face, o),
                    OpenKind::Shop => self.storefront(&w.face, o),
                    OpenKind::Hole => {}
                }
            }
        }
        self.l.walls = walls;
    }

    /// Courses of fish-scale shingles, one piece per course between openings.
    fn fish_scale(&mut self, f: &Face, o: &[DVec2], holes: &[[f64; 4]], role: f32) {
        let (g, lap, tw) = (0.125, 0.06, 0.14);
        let (ylo, yhi) = y_range(o);
        let mut yc = ylo;
        let mut k = 0;
        while yc + 0.04 < yhi {
            let yt = (yc + g + lap).min(yhi);
            let yb = (yc + tw * 0.5).min(yt);
            let (Some(sb), Some(st)) = (span(o, yb), span(o, yt)) else {
                break;
            };
            let mut iv = vec![(sb.0, sb.1, st.0, st.1)];
            for h in holes.iter().filter(|h| h[1] < yt && h[3] > yc) {
                iv = iv
                    .into_iter()
                    .flat_map(|(l, r, lt, rt)| {
                        let mut v = Vec::new();
                        if h[0] > l + 0.02 {
                            v.push((l, h[0].min(r), lt, h[0].min(rt)));
                        }
                        if h[2] < r - 0.02 {
                            v.push((h[2].max(l), r, h[2].max(lt), rt));
                        }
                        v
                    })
                    .collect();
            }
            for (l, r, lt, rt) in iv {
                if r - l < 0.05 || rt - lt < 0.01 {
                    continue;
                }
                let kk = ((r - l) / tw).round().max(1.0);
                let ww = (r - l) / kk;
                let off = if k % 2 == 1 { ww * 0.5 } else { 0.0 };
                let mut pts = vec![v2(l, yc + ww * 0.5)];
                let mut i = -1.0;
                while l + ww * (i + 0.5) + off - ww * 0.5 < r {
                    let c = l + ww * (i + 0.5) + off;
                    for s in 0..=6 {
                        let th = PI * f64::from(s) / 6.0;
                        let x = c - ww * 0.5 * th.cos();
                        if x > l + 1e-4 && x < r - 1e-4 {
                            pts.push(v2(x, yc + ww * 0.5 * (1.0 - th.sin())));
                        }
                    }
                    i += 1.0;
                }
                pts.push(v2(r, yc + ww * 0.5));
                pts.push(v2(rt, yt));
                pts.push(v2(lt, yt));
                pts.dedup_by(|a, b| a.distance(*b) < 1e-5);
                let p3: Vec<DVec3> = pts
                    .iter()
                    .map(|q| f.at(q.x, q.y, 0.004 + 0.012 * (yt - q.y) / (yt - yc).max(1e-3)))
                    .collect();
                self.add(
                    extrude(&p3, f.n * 0.011),
                    Stuff::PaintedWood,
                    role,
                    false,
                    SKIN,
                );
            }
            yc += g;
            k += 1;
        }
    }

    fn casing(&mut self, f: &Face, u0: f64, u1: f64, y0: f64, y1: f64, cw: f64, hood: Hood) {
        let ct = 0.045;
        self.wood(f.panel(u0 - cw, y0 - 0.02, u0, y1, 0.0, ct), role::TRIM);
        self.wood(f.panel(u1, y0 - 0.02, u1 + cw, y1, 0.0, ct), role::TRIM);
        let (h0, h1) = match hood {
            Hood::Eared => (u0 - cw - 0.09, u1 + cw + 0.09),
            _ => (u0 - cw - 0.015, u1 + cw + 0.015),
        };
        let head = self.wood(f.panel(h0, y1, h1, y1 + 0.2, 0.0, ct + 0.005), role::TRIM);
        let cap = f.map(
            run_x(cornice_profile(0.085, 0.1), h0 - 0.05 - u0, h1 + 0.05 - u0),
            u0,
            y1 + 0.2,
        );
        let cap = self.wood(cap, role::TRIM);
        match hood {
            Hood::Bracketed => {
                for u in [u0 - cw * 0.5, u1 + cw * 0.5] {
                    let b = self.fine(
                        f.map(
                            moved(bracket(0.07, 0.32, 0.1), v3(0.0, 0.0, ct)),
                            u,
                            y1 - 0.12,
                        ),
                        role::TRIM,
                    );
                    let p = f.at(u, y1 + 0.2, ct + 0.05);
                    self.touch(b, cap, p, DVec3::Y, 0.007);
                }
                // segmental crest over the cap
                let c = (u0 + u1) * 0.5;
                let w = (u1 - u0) * 0.5 + cw + 0.05;
                let arc: Vec<DVec2> = (0..=10)
                    .map(|i| {
                        let t = PI * f64::from(i) / 10.0;
                        v2(c + w * t.cos(), y1 + 0.3 + 0.12 * t.sin())
                    })
                    .collect();
                self.fine(f.poly(&arc, 0.0, ct + 0.02), role::TRIM);
            }
            Hood::Pediment => {
                let c = (u0 + u1) * 0.5;
                let w = (u1 - u0) * 0.5 + cw + 0.05;
                self.fine(
                    f.poly(
                        &[
                            v2(c - w, y1 + 0.3),
                            v2(c + w, y1 + 0.3),
                            v2(c, y1 + 0.3 + w * 0.45),
                        ],
                        0.0,
                        ct + 0.03,
                    ),
                    role::TRIM,
                );
            }
            Hood::Eared => {
                // a sawn crest: three little steps
                let c = (u0 + u1) * 0.5;
                for (i, w) in [(0.0, (u1 - u0) * 0.4), (1.0, (u1 - u0) * 0.25), (2.0, 0.08)] {
                    let y = y1 + 0.3 + i * 0.05;
                    self.fine(f.panel(c - w, y, c + w, y + 0.05, 0.0, ct), role::TRIM);
                }
            }
            Hood::Cap => {}
        }
        self.touch(
            head,
            cap,
            f.at((u0 + u1) * 0.5, y1 + 0.2, ct * 0.5),
            DVec3::Y,
            (u1 - u0) * ct,
        );
    }

    fn window(&mut self, f: &Face, o: &Open, hood: Hood) {
        let panes = if self.s.two_over_two { [2, 1] } else { [1, 1] };
        for (part, mesh) in sash_window(o.w, o.h, OpeningHead::Flat, panes, -0.02) {
            let mesh = f.map(mesh, o.uc, o.ys);
            match part {
                TrimPart::Glass => self.add(mesh, Stuff::Glass, role::ACCENT, false, CORE),
                _ => self.add(mesh, Stuff::PaintedWood, role::ACCENT, false, CORE),
            };
        }
        let (u0, u1) = (o.uc - o.w * 0.5, o.uc + o.w * 0.5);
        let cw = if o.h < 1.0 { 0.07 } else { 0.11 };
        self.casing(f, u0, u1, o.ys, o.ys + o.h, cw, hood);
        // sill and apron
        self.wood(
            f.panel(
                u0 - cw - 0.03,
                o.ys - 0.06,
                u1 + cw + 0.03,
                o.ys,
                0.0,
                0.075,
            ),
            role::TRIM,
        );
        self.wood(
            f.panel(u0, o.ys - 0.22, u1, o.ys - 0.06, 0.0, 0.03),
            role::TRIM,
        );
    }

    fn door(&mut self, f: &Face, o: &Open) {
        let leaf = (o.h - 0.62).max(1.9).min(o.h - 0.15);
        for (part, mesh) in panel_door(o.w, o.h, OpeningHead::Flat, leaf, -0.02) {
            let mesh = f.map(mesh, o.uc, o.ys);
            match part {
                TrimPart::Joinery => self.add(mesh, Stuff::PaintedWood, role::TRIM, false, CORE),
                TrimPart::DoorLeaf => self.add(mesh, Stuff::PaintedWood, role::DOOR, false, CORE),
                TrimPart::Glass => self.add(mesh, Stuff::Glass, role::ACCENT, false, CORE),
                TrimPart::Brass => self.add(mesh, Stuff::Bronze, role::ACCENT, false, FINE),
                TrimPart::Stone => self.add(mesh, Stuff::PaintedWood, role::STAIR, false, CORE),
            };
        }
        let hood = if self.l.style == RowStyle::Stick {
            Hood::Eared
        } else {
            Hood::Cap
        };
        self.casing(
            f,
            o.uc - o.w * 0.5,
            o.uc + o.w * 0.5,
            o.ys,
            o.ys + o.h,
            0.13,
            hood,
        );
    }

    /// Paneled garage doors in sections with a casing.
    fn garage(&mut self, f: &Face, o: &Open) {
        let (u0, u1) = (o.uc - o.w * 0.5, o.uc + o.w * 0.5);
        let k = 4;
        for i in 0..k {
            let y0 = o.ys + o.h * f64::from(i) / f64::from(k);
            let y1 = o.ys + o.h * f64::from(i + 1) / f64::from(k) - 0.006;
            let sec = self.wood(f.panel(u0, y0, u1, y1, -0.09, -0.05), role::DOOR);
            // two raised panels per section
            for j in 0..4 {
                let a = u0 + 0.08 + (o.w - 0.16) * f64::from(j) / 4.0;
                let b = a + (o.w - 0.16) / 4.0 - 0.08;
                let p = self.fine(
                    f.panel(a, y0 + 0.08, b, y1 - 0.08, -0.05, -0.035),
                    role::DOOR,
                );
                self.touch(
                    p,
                    sec,
                    f.at((a + b) * 0.5, (y0 + y1) * 0.5, -0.05),
                    f.n,
                    0.01,
                );
            }
        }
        self.casing(f, u0, u1, o.ys, o.ys + o.h, 0.12, Hood::Cap);
    }

    /// Storefront in the ground storey: panelled bulkhead, plate glass between slim mullions,
    /// a row of transom lights, an entry set back between glass returns, a dim shop room behind,
    /// pilasters, and a sign board under a cornice.
    fn storefront(&mut self, f: &Face, o: &Open) {
        let (u0, u1) = (o.uc - o.w * 0.5, o.uc + o.w * 0.5);
        let (y1, kick, tr) = (o.ys + o.h, 0.5, 0.6);
        let inset = -0.12;
        // entry at the end next to the flats' door, recessed between glass returns
        let ew = 1.0_f64.min(o.w * 0.3);
        let deep = 1.0;
        let (e0, e1) = (u1 - ew - 0.08, u1 - 0.08);
        // the shop room: back wall, floor, ceiling and sides, in a dark finish
        let room = 4.0;
        self.add(
            f.panel(u0, o.ys, u1, y1, -room - 0.05, -room),
            Stuff::Dark,
            role::BASE,
            false,
            CORE,
        );
        self.add(
            f.panel(u0, y1 - 0.02, u1, y1, -room, inset),
            Stuff::Dark,
            role::BASE,
            false,
            CORE,
        );
        self.add(
            f.panel(u0, o.ys - 0.05, u1, o.ys, -room, -0.02),
            Stuff::Timber,
            role::DOOR,
            false,
            CORE,
        );
        for u in [u0, u1 - 0.02] {
            self.add(
                f.panel(u, o.ys, u + 0.02, y1, -room, inset),
                Stuff::Dark,
                role::BASE,
                false,
                CORE,
            );
        }
        // display windows left of the entry, and the transom across the whole front
        let window = |b: &mut Self, a: f64, c: f64, out: f64| {
            b.wood(
                f.panel(a, o.ys, c, o.ys + kick, out - 0.04, out),
                role::TRIM,
            );
            // raised panel in the bulkhead
            if c - a > 0.6 {
                b.fine(
                    f.panel(
                        a + 0.1,
                        o.ys + 0.1,
                        c - 0.1,
                        o.ys + kick - 0.1,
                        out,
                        out + 0.02,
                    ),
                    role::ACCENT,
                );
            }
            b.wood(
                f.panel(
                    a,
                    o.ys + kick,
                    c,
                    o.ys + kick + 0.07,
                    out - 0.04,
                    out + 0.03,
                ),
                role::TRIM,
            );
            b.add(
                f.panel(a, o.ys + kick + 0.07, c, y1 - tr, out - 0.02, out - 0.01),
                Stuff::Glass,
                role::ACCENT,
                false,
                CORE,
            );
            let n = ((c - a) / 1.6).ceil().max(1.0) as usize;
            for k in 1..n {
                let u = a + (c - a) * k as f64 / n as f64;
                b.wood(
                    f.panel(
                        u - 0.03,
                        o.ys + kick,
                        u + 0.03,
                        y1 - tr,
                        out - 0.04,
                        out + 0.01,
                    ),
                    role::ACCENT,
                );
            }
        };
        window(self, u0, e0, inset);
        // glass returns into the entry, then the door
        for u in [e0, e1] {
            self.wood(
                f.panel(u - 0.02, o.ys, u + 0.02, o.ys + kick, inset - deep, inset),
                role::TRIM,
            );
            self.add(
                f.panel(
                    u - 0.01,
                    o.ys + kick,
                    u + 0.01,
                    y1 - tr,
                    inset - deep,
                    inset,
                ),
                Stuff::Glass,
                role::ACCENT,
                false,
                CORE,
            );
            self.wood(
                f.panel(
                    u - 0.035,
                    o.ys + kick,
                    u + 0.035,
                    y1 - tr,
                    inset - 0.04,
                    inset + 0.01,
                ),
                role::ACCENT,
            );
        }
        let dh = (y1 - tr - o.ys).min(2.3);
        let leaf = (dh - 0.5).max(1.9).min(dh - 0.1);
        for (part, mesh) in panel_door(ew - 0.05, dh, OpeningHead::Flat, leaf, inset - deep) {
            let mesh = f.map(mesh, (e0 + e1) * 0.5, o.ys);
            match part {
                TrimPart::DoorLeaf => self.add(mesh, Stuff::PaintedWood, role::DOOR, false, CORE),
                TrimPart::Glass => self.add(mesh, Stuff::Glass, role::ACCENT, false, CORE),
                TrimPart::Brass => self.add(mesh, Stuff::Bronze, role::ACCENT, false, FINE),
                _ => self.add(mesh, Stuff::PaintedWood, role::TRIM, false, CORE),
            };
        }
        self.add(
            f.panel(e0, o.ys - 0.02, e1, o.ys + 0.01, inset - deep, 0.0),
            Stuff::Marble,
            role::STAIR,
            false,
            CORE,
        );
        // transom bar and lights
        self.wood(
            f.panel(u0, y1 - tr, u1, y1 - tr + 0.08, inset - 0.04, inset + 0.04),
            role::TRIM,
        );
        self.add(
            f.panel(u0, y1 - tr + 0.08, u1, y1, inset - 0.02, inset - 0.01),
            Stuff::Glass,
            role::ACCENT,
            false,
            CORE,
        );
        let n = ((u1 - u0) / 0.45).round().max(2.0) as usize;
        for k in 1..n {
            let u = u0 + (u1 - u0) * k as f64 / n as f64;
            self.fine(
                f.panel(
                    u - 0.02,
                    y1 - tr + 0.08,
                    u + 0.02,
                    y1,
                    inset - 0.03,
                    inset + 0.01,
                ),
                role::TRIM,
            );
        }
        // pilasters at the ends and a sign board under a cornice, across the whole front
        for (a, c) in [(u0 - 0.2, u0), (u1, u1 + 0.2)] {
            self.wood(f.panel(a, o.ys, c, y1 + 0.1, 0.0, 0.07), role::TRIM);
            self.fine(
                f.panel(a - 0.03, o.ys, c + 0.03, o.ys + 0.25, 0.0, 0.09),
                role::TRIM,
            );
        }
        let (x0, x1, b) = (self.l.x0, self.l.x1, self.l.b);
        self.wood(
            f.panel(x0 + 0.05, y1 + 0.1, x1 - 0.05, b - 0.22, 0.0, 0.05),
            role::ACCENT,
        );
        self.wood(
            f.panel(x0 + 0.05, y1 + 0.02, x1 - 0.05, y1 + 0.1, 0.0, 0.08),
            role::TRIM,
        );
        let cap = f.map(
            run_x(cornice_profile(0.12, 0.16), x0 - 0.02 - u0, x1 + 0.02 - u0),
            u0,
            b - 0.22,
        );
        self.wood(cap, role::TRIM);
    }

    /// Brick foundation walls under the four walls, from `drop` below the footing up to the
    /// sole plates (the stoop's foot is on the ground by itself).
    fn foundation(&mut self, drop: f64) {
        let l = self.l.clone();
        let (w, y0) = (0.3, -0.9 - drop);
        let (x0, x1, zf, zb) = (l.x0 + SHEATH, l.x1 - SHEATH, l.zf - SHEATH, l.zb + SHEATH);
        for (lo, hi) in [
            (v3(x0, y0, zf - w), v3(x1, 0.0, zf)),
            (v3(x0, y0, zb), v3(x1, 0.0, zb + w)),
            (v3(x0, y0, zb + w), v3(x0 + w, 0.0, zf - w)),
            (v3(x1 - w, y0, zb + w), v3(x1, 0.0, zf - w)),
        ] {
            self.add(block(lo, hi), Stuff::Brick, role::BASE, true, FRAME);
        }
    }

    /// Brick piers under the porch posts and a footing under the stoop's foot, down as far as
    /// the foundation walls go.
    fn porch_footings(&mut self, drop: f64) {
        let l = self.l.clone();
        let (y0, zt) = (-0.9 - drop, l.zf + l.p);
        let zbot = zt + f64::from(l.risers - 1) * l.run + 0.03;
        let zq = (zt + (l.b - 0.55) * l.run / l.rise).min(zbot - 0.05);
        for x in [l.lx0, l.lx1 - 0.14] {
            self.add(
                block(v3(x - 0.04, y0, zt - 0.18), v3(x + 0.18, 0.0, zt + 0.04)),
                Stuff::Brick,
                role::BASE,
                true,
                FRAME,
            );
        }
        self.add(
            block(v3(l.sx0 - 0.1, y0, zq), v3(l.sx1 + 0.1, 0.0, zbot + 0.05)),
            Stuff::Brick,
            role::BASE,
            true,
            FRAME,
        );
    }

    fn stick(&mut self, mesh: PieceMesh) -> Option<u32> {
        self.add(mesh, Stuff::Timber, role::BASE, true, FRAME)
    }

    /// The frame behind every wall: studs every 16 inches on a sole plate, a doubled top plate
    /// under the floor joists, headers over the openings with short studs above and below them;
    /// floor joists side wall to side wall with board subfloor on them; ceiling joists and
    /// rafters under the roof deck.
    fn frame(&mut self) {
        let l = self.l.clone();
        let (sw, sd) = STUD;
        let (o0, o1) = (-SHEATH - sd, -SHEATH);
        // storeys: from each floor to the underside of the joists of the next
        let mut floors = vec![0.0];
        floors.extend(l.levels.iter().copied());
        let tops: Vec<f64> = floors
            .iter()
            .skip(1)
            .map(|y| y - JOIST - SUBFLOOR)
            .collect();
        for w in &l.walls {
            let f = &w.face;
            let (umin, umax) = (
                w.outline.iter().map(|p| p.x).fold(f64::MAX, f64::min),
                w.outline.iter().map(|p| p.x).fold(f64::MIN, f64::max),
            );
            if umax - umin < 0.25 {
                continue;
            }
            let opens: Vec<[f64; 4]> = w.opens.iter().map(Open::rect).collect();
            // the wall's height at a point along it
            let vspan = |u: f64| -> Option<(f64, f64)> {
                let mut ys = Vec::new();
                let n = w.outline.len();
                for i in 0..n {
                    let (a, b) = (w.outline[i], w.outline[(i + 1) % n]);
                    if (a.x - u) * (b.x - u) <= 0.0 && (a.x - b.x).abs() > 1e-9 {
                        ys.push(a.y + (b.y - a.y) * (u - a.x) / (b.x - a.x));
                    } else if (a.x - u).abs() < 1e-9 {
                        ys.push(a.y);
                    }
                }
                let lo = ys.iter().copied().fold(f64::MAX, f64::min);
                let hi = ys.iter().copied().fold(f64::MIN, f64::max);
                (hi - lo > 0.2).then_some((lo.max(0.0), hi))
            };
            // storey bands this wall covers, and the attic above the last floor (gables)
            let (wy0, wy1) = (
                w.outline
                    .iter()
                    .map(|p| p.y)
                    .fold(f64::MAX, f64::min)
                    .max(0.0),
                w.outline.iter().map(|p| p.y).fold(f64::MIN, f64::max),
            );
            let mut bands: Vec<(f64, f64)> =
                floors.iter().zip(&tops).map(|(a, b)| (*a, *b)).collect();
            bands.push((l.e, l.e + 30.0));
            for &(y0, y1) in &bands {
                let (a, b) = (y0.max(wy0), y1.min(wy1));
                if b - a < 0.3 {
                    continue;
                }
                let attic = y0 >= l.e - 1e-6;
                // plates along the full run
                let (u0, u1) = (umin + 0.02, umax - 0.02);
                if !attic {
                    self.stick(f.panel(u0, a, u1, a + sw, o0, o1));
                    if b >= y1 - 1e-6 {
                        self.stick(f.panel(u0, b - 2.0 * sw, u1, b - sw, o0, o1));
                        self.stick(f.panel(u0, b - sw, u1, b, o0, o1));
                    }
                }
                let foot = if attic { a } else { a + sw };
                let head = if !attic && b >= y1 - 1e-6 {
                    b - 2.0 * sw
                } else {
                    b
                };
                // studs, and at each opening a header with cripples
                let n = ((u1 - u0 - sw) / SPACING).floor().max(0.0) as usize;
                let mut at: Vec<f64> = (0..=n)
                    .map(|k| u0 + sw * 0.5 + SPACING * k as f64)
                    .collect();
                at.push(u1 - sw * 0.5);
                for o in &opens {
                    if o[3] > foot && o[1] < head {
                        at.push(o[0] - sw * 0.5);
                        at.push(o[2] + sw * 0.5);
                    }
                }
                at.sort_by(f64::total_cmp);
                at.dedup_by(|x, y| (*x - *y).abs() < sw * 1.2);
                for &u in &at {
                    let Some((lo, hi)) = vspan(u) else { continue };
                    let (s0, s1) = (foot.max(lo), head.min(hi - 0.02));
                    if s1 - s0 < 0.1 {
                        continue;
                    }
                    let mut runs = vec![(s0, s1)];
                    for o in &opens {
                        if u + sw * 0.5 > o[0] && u - sw * 0.5 < o[2] {
                            let hd = o[3] + JOIST;
                            runs = runs
                                .into_iter()
                                .flat_map(|(r0, r1)| [(r0, r1.min(o[1] - sw)), (r0.max(hd), r1)])
                                .filter(|(r0, r1)| r1 - r0 > 0.08)
                                .collect();
                        }
                    }
                    for (r0, r1) in runs {
                        self.stick(f.panel(u - sw * 0.5, r0, u + sw * 0.5, r1, o0, o1));
                    }
                }
                for o in &opens {
                    if o[3] > foot && o[1] < head && o[3] + JOIST <= head + 1e-6 {
                        self.stick(f.panel(o[0] - sw, o[3], o[2] + sw, o[3] + JOIST, o0, o1));
                    }
                    if o[1] - sw > foot + 0.1 && o[1] < head {
                        self.stick(f.panel(o[0], o[1] - sw, o[2], o[1], o0, o1));
                    }
                }
            }
        }
        // floor joists side to side across the house, 16 inches apart front to back, and
        // board subfloor laid on them in strips a sheet wide
        let (jx0, jx1) = (l.x0 + SHEATH, l.x1 - SHEATH);
        let (zf, zb) = (l.zf - SHEATH - sd, l.zb + SHEATH + sd);
        for (k, &y) in floors.iter().enumerate().skip(1) {
            let y0 = y - JOIST - SUBFLOOR;
            let n = ((zf - zb) / SPACING).floor() as usize;
            for j in 0..=n {
                let z = (zb + sw * 0.5 + SPACING * j as f64).min(zf - sw * 0.5);
                self.stick(block(
                    v3(jx0, y0, z - sw * 0.5),
                    v3(jx1, y0 + JOIST, z + sw * 0.5),
                ));
            }
            // rim joists along the front and back
            for z in [zf - sw * 0.5, zb + sw * 0.5] {
                self.stick(block(
                    v3(jx0, y0, z - sw * 0.5),
                    v3(jx1, y0 + JOIST, z + sw * 0.5),
                ));
            }
            let mut z = zb;
            while z < zf - 0.05 {
                let z1 = (z + 1.22).min(zf);
                self.add(
                    block(v3(jx0 + sd, y - SUBFLOOR, z), v3(jx1 - sd, y, z1)),
                    Stuff::Timber,
                    role::BASE,
                    true,
                    FRAME,
                );
                z = z1;
            }
            let _ = k;
        }
        // rafters from the side wall plates up to the ridge (or a hip), under the roof deck
        let p = l.pitch.to_radians();
        let t = p.tan();
        let half = l.half();
        let xm = l.xm();
        let r = 0.14;
        let (zf2, zb2) = (l.zf.min(if l.gable { l.zg } else { l.zf }), l.zb);
        let span = zf2 - zb2;
        let hip = |z: f64| -> f64 {
            // height of the ridge over the plate at this point, lower towards hipped ends
            let back = (z - zb2) * t;
            let front = if l.gable || l.parapet.is_some() {
                f64::MAX
            } else {
                (zf2 - z) * t
            };
            (half * t).min(back).min(front)
        };
        let n = (span / SPACING).floor() as usize;
        for j in 0..=n {
            let z = (zb2 + sw * 0.5 + SPACING * j as f64).min(zf2 - sw * 0.5);
            let h = hip(z);
            if h < 0.15 {
                continue;
            }
            let reach = h / t;
            for (x_eave, dir) in [(l.x0, 1.0), (l.x1, -1.0)] {
                let a = v3(x_eave, l.e, z);
                let b = v3(x_eave + dir * reach, l.e + h, z);
                let along = (b - a).normalize();
                let down = DVec3::new(-along.y * dir, along.x * dir, 0.0).normalize();
                let down = if down.y > 0.0 { -down } else { down };
                let top = [a - down * 0.03, b - down * 0.03];
                let quad = vec![
                    top[0] + down * 0.0,
                    top[1],
                    top[1] + down * r,
                    top[0] + down * r,
                ];
                let quad: Vec<DVec3> = quad
                    .iter()
                    .map(|q| *q + down * 0.03 + DVec3::Z * (-sw * 0.5))
                    .collect();
                self.stick(extrude(&quad, DVec3::Z * sw));
            }
            // ceiling joist tying the feet of the pair
            self.stick(block(
                v3(l.x0 + SHEATH, l.e, z - sw * 0.5),
                v3(l.x1 - SHEATH, l.e + 0.14, z + sw * 0.5),
            ));
            let _ = xm;
        }
    }

    /// Corner boards, belts at the floors, water table, stickwork.
    fn trim(&mut self) {
        let l = self.l.clone();
        let front = Face::front(l.zf);
        let side_l = Face::new(v2(l.x0, l.zb), v2(l.x0, l.zf));
        let side_r = Face::new(v2(l.x1, l.zf), v2(l.x1, l.zb));
        let rear = Face::new(v2(l.x1, l.zb), v2(l.x0, l.zb));
        let depth = l.zf - l.zb;
        let top = l.top;
        let cb = 0.15;
        for (fc, u0, u1, y1) in [
            (front, l.x0, l.x0 + cb, top),
            (front, l.x1 - cb, l.x1, top),
            (side_l, depth - cb, depth, l.e),
            (side_l, 0.0, cb, l.e),
            (side_r, 0.0, cb, l.e),
            (side_r, depth - cb, depth, l.e),
            (rear, 0.0, cb, l.e),
            (rear, l.x1 - l.x0 - cb, l.x1 - l.x0, l.e),
        ] {
            self.wood(fc.panel(u0, -0.4, u1, y1, 0.0, 0.045), role::TRIM);
        }
        // water table over the basement and belts at the floors, on the front
        let (a, b) = match (&l.bay, &l.tower) {
            (Some(bl), _) => (bl.x1, l.x1),
            (_, Some(t)) => (t.c.x + t.a, l.x1),
            _ => (l.x0, l.x1),
        };
        self.wood(
            front.panel(l.x0 + cb, l.b - 0.18, l.x1 - cb, l.b, 0.0, 0.07),
            role::TRIM,
        );
        for k in 1..l.n as usize {
            let y = l.levels[k];
            self.wood(
                front.panel(a, y - 0.12, b - cb, y + 0.1, 0.0, 0.055),
                role::TRIM,
            );
            self.wood(
                front.panel(a, y + 0.1, b - cb, y + 0.14, 0.0, 0.08),
                role::TRIM,
            );
        }
        // foundation: brick under the boarding, seen where the sidewalk falls away
        for (fc, len) in [
            (front, 0.0),
            (side_l, depth),
            (side_r, depth),
            (rear, l.x1 - l.x0),
        ] {
            let (u0, u1) = if len == 0.0 { (l.x0, l.x1) } else { (0.0, len) };
            self.add(
                fc.panel(u0, -0.9, u1, -0.4, -T, 0.02),
                Stuff::Brick,
                role::BASE,
                true,
                CORE,
            );
        }
        // floors
        for &y in &l.levels {
            self.add(
                block(v3(l.x0 + T, y - 0.28, l.zb + T), v3(l.x1 - T, y, l.zf - T)),
                Stuff::Timber,
                role::BODY,
                true,
                CORE,
            );
        }
        if l.style == RowStyle::Stick {
            // sticks: uprights at the wall ends and between the windows, rails at the sills
            let sill_y: Vec<f64> = l
                .walls
                .iter()
                .filter(|w| w.face == front)
                .flat_map(|w| {
                    w.opens
                        .iter()
                        .filter(|o| matches!(o.kind, OpenKind::Window(_)))
                        .map(|o| o.ys)
                })
                .collect();
            for &u in &[a + 0.05, b - cb - 0.12] {
                self.wood(front.panel(u, l.b, u + 0.09, l.e, 0.0, 0.04), role::TRIM);
            }
            for y in sill_y {
                self.wood(
                    front.panel(a + 0.14, y - 0.32, b - cb - 0.12, y - 0.26, 0.0, 0.035),
                    role::TRIM,
                );
            }
        }
    }

    fn bay(&mut self) {
        let Some(bl) = self.l.bay.clone() else { return };
        let l = self.l.clone();
        // the bay stands on the foot's capping board
        let cap = self.wood(
            block(
                v3(bl.x0 - 0.05, l.b - 0.16, l.zf),
                v3(bl.x1 + 0.05, l.b, l.zf + bl.d + 0.07),
            ),
            role::TRIM,
        );
        if l.shop {
            // over a shop the bay hangs out over the sidewalk on scrolled brackets
            let front = Face::front(l.zf);
            let h = (bl.d * 0.9).clamp(0.45, 0.75);
            for u in [bl.x0 + 0.1, (bl.x0 + bl.x1) * 0.5, bl.x1 - 0.1] {
                let br = self.fine(
                    front.map(bracket(0.1, h, bl.d), u, l.b - 0.16 - h),
                    role::TRIM,
                );
                self.touch(
                    br,
                    cap,
                    v3(u, l.b - 0.16, l.zf + bl.d * 0.5),
                    DVec3::Y,
                    0.01,
                );
            }
        }
        let path: Vec<DVec3> = bl.pts.iter().map(|p| v3(p.x, 0.0, p.y)).collect();
        let at = |y: f64| -> Vec<DVec3> { path.iter().map(|p| *p + DVec3::Y * y).collect() };
        let belt = vec![
            v2(0.0, 0.0),
            v2(0.05, 0.0),
            v2(0.05, 0.03),
            v2(0.075, 0.05),
            v2(0.075, 0.17),
            v2(0.0, 0.2),
        ];
        for k in 1..l.n as usize {
            self.wood(
                sweep(
                    &closed(belt.clone()),
                    &at(l.levels[k] - 0.1),
                    DVec3::Y,
                    false,
                ),
                role::TRIM,
            );
        }
        // corner posts
        for p in &bl.pts[1..bl.pts.len() - 1] {
            let post = self.wood(
                prism_y(
                    &[
                        *p + v2(-0.06, -0.06),
                        *p + v2(0.06, -0.06),
                        *p + v2(0.06, 0.06),
                        *p + v2(-0.06, 0.06),
                    ],
                    l.b,
                    bl.top,
                ),
                role::TRIM,
            );
            self.touch(post, cap, v3(p.x, l.b, p.y), -DVec3::Y, 0.014);
        }
        match bl.kind {
            BayKind::Cutaway => {
                // brackets and drops under the square corners of the gable overhang
                for (i, sx) in [(0usize, -1.0), (bl.pts.len() - 2, 1.0)] {
                    let fc = Face::new(bl.pts[i], bl.pts[i + 1]);
                    let reach = bl.d * std::f64::consts::FRAC_1_SQRT_2;
                    let h = (l.f * 0.22).min(0.8);
                    self.fine(
                        fc.map(bracket(0.12, h, reach), fc.len * 0.5, bl.top - h),
                        role::TRIM,
                    );
                    let c = if sx < 0.0 {
                        v3(bl.x0, 0.0, l.zf + bl.d)
                    } else {
                        v3(bl.x1, 0.0, l.zf + bl.d)
                    };
                    let drop = [
                        (0.0, 0.0),
                        (0.03, 0.02),
                        (0.065, 0.12),
                        (0.05, 0.22),
                        (0.07, 0.3),
                        (0.07, 0.36),
                        (0.0, 0.36),
                    ];
                    self.fine(
                        turned(&drop, c + DVec3::Y * (bl.top - 0.36), 10),
                        role::TRIM,
                    );
                }
            }
            _ => {
                // frieze and cornice round the top, brackets at the corners, flat cap
                let fr = vec![v2(0.0, 0.0), v2(0.035, 0.0), v2(0.035, 0.45), v2(0.0, 0.45)];
                let frieze = self.wood(
                    sweep(&closed(fr), &at(bl.top - 0.75), DVec3::Y, false),
                    role::TRIM,
                );
                self.wood(
                    sweep(
                        &closed(cornice_profile(0.32, 0.3)),
                        &at(bl.top - 0.3),
                        DVec3::Y,
                        false,
                    ),
                    role::TRIM,
                );
                let long = bl.kind == BayKind::Square;
                for i in 0..bl.pts.len() - 1 {
                    let fc = Face::new(bl.pts[i], bl.pts[i + 1]);
                    for u in [0.12, fc.len - 0.12] {
                        let h = if long { 0.62 } else { 0.42 };
                        let b = self.fine(
                            fc.map(
                                moved(bracket(0.09, h, 0.26), v3(0.0, 0.0, 0.035)),
                                u,
                                bl.top - 0.3 - h,
                            ),
                            role::TRIM,
                        );
                        self.touch(b, frieze, fc.at(u, bl.top - 0.4, 0.035), -fc.n, 0.01);
                    }
                }
                let mut o = bl.pts.clone();
                o[1] += v2(-0.3, 0.3);
                let k = o.len() - 2;
                o[k] += v2(0.3, 0.3);
                o[0].x -= 0.3;
                o[k + 1].x += 0.3;
                self.add(
                    prism_y(&o, bl.top, bl.top + 0.06),
                    Stuff::Lead,
                    role::ROOF,
                    false,
                    CORE,
                );
            }
        }
    }

    /// Landing on posts, portico on two columns, stoop with closed stringers and turned rails.
    fn porch(&mut self) {
        let l = self.l.clone();
        let (lx0, lx1, zf, zt, b) = (l.lx0, l.lx1, l.zf, l.zf + l.p, l.b);
        let landing = self.add(
            board(v3(lx0, b - 0.14, zf), v3(lx1, b, zt)),
            Stuff::PaintedWood,
            role::STAIR,
            true,
            CORE,
        );
        for x in [lx0, lx1 - 0.14] {
            let post = self.add(
                board(v3(x, 0.0, zt - 0.14), v3(x + 0.14, b - 0.14, zt)),
                Stuff::PaintedWood,
                role::STAIR,
                true,
                CORE,
            );
            self.touch(
                post,
                landing,
                v3(x + 0.07, b - 0.14, zt - 0.07),
                DVec3::Y,
                0.02,
            );
        }
        let yb = b + l.dh + 0.35;
        let cr = 0.1;
        let ch = yb - b;
        let col = [
            (0.0, 0.0),
            (cr + 0.06, 0.0),
            (cr + 0.06, 0.07),
            (cr + 0.03, 0.1),
            (cr + 0.01, 0.15),
            (cr * 0.82, ch - 0.22),
            (cr * 0.9, ch - 0.18),
            (cr + 0.04, ch - 0.1),
            (cr + 0.07, ch - 0.07),
            (cr + 0.07, ch),
            (0.0, ch),
        ];
        let beam = self.wood(
            board(v3(lx0 - 0.04, yb, zf), v3(lx1 + 0.04, yb + 0.34, zt + 0.04)),
            role::TRIM,
        );
        let front = Face::front(zt + 0.04);
        self.wood(
            front.map(
                run_x(cornice_profile(0.13, 0.16), lx0 - 0.1, lx1 + 0.1),
                0.0,
                yb + 0.34,
            ),
            role::TRIM,
        );
        let mut cols = Vec::new();
        for x in [lx0 + 0.16, lx1 - 0.16] {
            let c = self.wood(turned(&col, v3(x, b, zt - 0.16), 16), role::TRIM);
            self.touch(c, landing, v3(x, b, zt - 0.16), -DVec3::Y, PI * cr * cr);
            self.touch(c, beam, v3(x, yb, zt - 0.16), DVec3::Y, PI * cr * cr);
            cols.push(x);
        }
        let top = yb + 0.34 + 0.16;
        match l.style {
            RowStyle::QueenAnne | RowStyle::QueenAnneTower => {
                // pediment with a little roof, spindle frieze between the columns
                let (a, c) = (lx0 - 0.08, lx1 + 0.08);
                let m = (a + c) * 0.5;
                let h = (c - a) * 0.3;
                let tri = [
                    v3(a, top, zt + 0.1),
                    v3(c, top, zt + 0.1),
                    v3(m, top + h, zt + 0.1),
                ];
                self.wood(extrude(&tri, v3(0.0, 0.0, zf - zt - 0.1)), role::TRIM);
                let s = (h / ((c - a) * 0.5)).atan();
                for (p0, p1) in [
                    (v3(a - 0.06, top - 0.04, 0.0), v3(m, top + h + 0.02, 0.0)),
                    (v3(m, top + h + 0.02, 0.0), v3(c + 0.06, top - 0.04, 0.0)),
                ] {
                    let up = v3(0.0, 0.05 / s.cos(), 0.0);
                    let pts = [
                        v3(p0.x, p0.y, zt + 0.16),
                        v3(p1.x, p1.y, zt + 0.16),
                        v3(p1.x, p1.y, zf),
                        v3(p0.x, p0.y, zf),
                    ];
                    self.add(extrude(&pts, up), Stuff::Slate, role::ROOF, false, CORE);
                }
                let rail = self.fine(
                    board(
                        v3(cols[0], yb - 0.4, zt - 0.2),
                        v3(cols[1], yb - 0.35, zt - 0.12),
                    ),
                    role::TRIM,
                );
                let k = ((cols[1] - cols[0] - 0.24) / 0.11).floor().max(1.0) as usize;
                for i in 0..k {
                    let x =
                        cols[0] + 0.12 + (cols[1] - cols[0] - 0.24) * (i as f64 + 0.5) / k as f64;
                    let s = self.fine(
                        baluster(v3(x, yb - 0.35, zt - 0.16), 0.35, 0.025),
                        role::ACCENT,
                    );
                    self.touch(s, rail, v3(x, yb - 0.35, zt - 0.16), -DVec3::Y, 0.002);
                }
            }
            RowStyle::Italianate => {
                // a balustrade on the flat portico roof: the "Juliet balcony"
                self.add(
                    block(
                        v3(lx0 - 0.04, top - 0.02, zf),
                        v3(lx1 + 0.04, top + 0.04, zt + 0.1),
                    ),
                    Stuff::Lead,
                    role::ROOF,
                    false,
                    CORE,
                );
                let rail = self.fine(
                    board(
                        v3(lx0, top + 0.78, zt - 0.02),
                        v3(lx1, top + 0.86, zt + 0.08),
                    ),
                    role::TRIM,
                );
                let k = ((lx1 - lx0) / 0.16).floor() as usize;
                for i in 0..k {
                    let x = lx0 + (lx1 - lx0) * (i as f64 + 0.5) / k as f64;
                    let s = self.fine(
                        baluster(v3(x, top + 0.04, zt + 0.03), 0.74, 0.045),
                        role::TRIM,
                    );
                    self.touch(s, rail, v3(x, top + 0.78, zt + 0.03), DVec3::Y, 0.004);
                }
            }
            RowStyle::Stick => {
                // flat hood with long brackets against the wall
                self.add(
                    block(
                        v3(lx0 - 0.08, top - 0.02, zf),
                        v3(lx1 + 0.08, top + 0.05, zt + 0.12),
                    ),
                    Stuff::Lead,
                    role::ROOF,
                    false,
                    CORE,
                );
                for x in cols {
                    let fc = Face::new(v2(x + 0.04, zt + 0.04), v2(x - 0.04, zt + 0.04));
                    let _ = fc;
                    self.fine(
                        board(
                            v3(x - 0.04, yb - 0.5, zt - 0.06),
                            v3(x + 0.04, yb, zt + 0.02),
                        ),
                        role::TRIM,
                    );
                }
            }
        }
        // stoop
        let (n, rise, run) = (l.risers, l.rise, l.run);
        let (sx0, sx1) = (l.sx0, l.sx1);
        let zbot = zt + f64::from(n - 1) * run + 0.03;
        let mut strs = Vec::new();
        let zq = (zt + (b - 0.55) * run / rise).min(zbot - 0.05);
        let sp = [
            (zbot, 0.0),
            (zbot, rise + 0.12),
            (zt, b + 0.12),
            (zt, b - 0.55),
            (zq, 0.0),
        ];
        for x in [sx0 - 0.05, sx1] {
            let pts: Vec<DVec3> = sp.iter().map(|q| v3(x, q.1, q.0)).collect();
            strs.push(self.add(
                extrude(&pts, DVec3::X * 0.05),
                Stuff::PaintedWood,
                role::STAIR,
                true,
                CORE,
            ));
        }
        for k in 1..n {
            let y = f64::from(k) * rise;
            let zfr = zt + f64::from(n - k) * run;
            let zbk = zfr - run;
            let tread = self.add(
                board(v3(sx0, y - 0.035, zbk), v3(sx1, y, zfr + 0.03)),
                Stuff::PaintedWood,
                role::STAIR,
                true,
                CORE,
            );
            self.add(
                board(v3(sx0, y - rise, zfr - 0.025), v3(sx1, y - 0.035, zfr)),
                Stuff::PaintedWood,
                role::STAIR,
                false,
                CORE,
            );
            self.touch(
                tread,
                strs[0],
                v3(sx0, y - 0.03, (zbk + zfr) * 0.5),
                -DVec3::X,
                run * 0.035,
            );
            self.touch(
                tread,
                strs[1],
                v3(sx1, y - 0.03, (zbk + zfr) * 0.5),
                DVec3::X,
                run * 0.035,
            );
        }
        self.add(
            board(v3(sx0, b - rise, zt - 0.025), v3(sx1, b - 0.14, zt)),
            Stuff::PaintedWood,
            role::STAIR,
            false,
            CORE,
        );
        // rails: newel at the foot, turned balusters on every tread, up to the columns
        for x in [sx0 - 0.025, sx1 + 0.025] {
            let newel = self.add(
                board(
                    v3(x - 0.08, 0.0, zbot - 0.2),
                    v3(x + 0.08, 1.05, zbot - 0.04),
                ),
                Stuff::PaintedWood,
                role::STAIR,
                true,
                CORE,
            );
            self.fine(
                turned(
                    &[
                        (0.0, 0.0),
                        (0.1, 0.0),
                        (0.1, 0.05),
                        (0.06, 0.08),
                        (0.075, 0.14),
                        (0.0, 0.2),
                    ],
                    v3(x, 1.05, zbot - 0.12),
                    10,
                ),
                role::STAIR,
            );
            let cx = if x < l.dc { lx0 + 0.16 } else { lx1 - 0.16 };
            let a = v3(x, 0.95, zbot - 0.12);
            let c = v3(cx, b + 0.92, zt - 0.16);
            let rail = self.fine(
                crate::suspension_bridge::member(a, c, 0.07, 0.09, DVec3::Y),
                role::STAIR,
            );
            self.touch(rail, newel, a, (c - a).normalize(), 0.006);
            for k in 1..n {
                let y = f64::from(k) * rise;
                let z = zt + (f64::from(n - k) - 0.5) * run;
                let t = ((z - a.z) / (c.z - a.z)).clamp(0.0, 1.0);
                let xr = a.x + (c.x - a.x) * t;
                let yr = a.y + (c.y - a.y) * t - 0.05;
                if yr - y > 0.2 {
                    let bal = self.fine(baluster(v3(xr, y, z), yr - y, 0.032), role::STAIR);
                    self.touch(bal, rail, v3(xr, yr, z), DVec3::Y, 0.002);
                }
            }
        }
        // side rails of the landing, from the wall to the columns
        for x in [lx0 + 0.03, lx1 - 0.03] {
            let rail = self.fine(
                board(
                    v3(x - 0.035, b + 0.88, zf),
                    v3(x + 0.035, b + 0.95, zt - 0.26),
                ),
                role::STAIR,
            );
            let k = ((zt - 0.3 - zf) / 0.16).floor().max(1.0) as usize;
            for i in 0..k {
                let z = zf + 0.1 + (zt - 0.36 - zf) * (i as f64 + 0.5) / k as f64;
                let bal = self.fine(baluster(v3(x, b, z), 0.88, 0.032), role::STAIR);
                self.touch(bal, rail, v3(x, b + 0.88, z), DVec3::Y, 0.002);
            }
        }
    }

    /// The Queen Anne gable: overhang box, belt cornice, brackets, sunburst, verge boards.
    fn gable(&mut self) {
        if !self.l.gable {
            return;
        }
        let l = self.l.clone();
        let (x0, x1, xm, e, zg, zf) = (l.x0, l.x1, l.xm(), l.e, l.zg, l.zf);
        let g = l.gable_h();
        let front = Face::front(zg);
        if zg > zf + 1e-3 {
            let soffit = self.add(
                block(v3(x0, e - SOFFIT, zf), v3(x1, e, zg)),
                Stuff::PaintedWood,
                role::TRIM,
                true,
                CORE,
            );
            // brackets under the overhang where no bay holds it up
            let wall = Face::front(zf);
            let h = (l.f * 0.2).min(0.7);
            let from = l.bay.as_ref().map_or(x0, |b| b.x1) + 0.25;
            let k = ((x1 - 0.2 - from) / 0.75).floor().max(1.0) as usize;
            for i in 0..=k {
                let u = from + (x1 - 0.2 - from) * i as f64 / k as f64;
                let b = self.fine(
                    wall.map(bracket(0.1, h, zg - zf), u, e - SOFFIT - h),
                    role::TRIM,
                );
                self.touch(
                    b,
                    soffit,
                    v3(u, e - SOFFIT, zf + (zg - zf) * 0.5),
                    DVec3::Y,
                    0.01,
                );
            }
            if l.bay.as_ref().is_some_and(|b| b.x0 > x0 + 0.2) {
                let b = self.fine(
                    wall.map(bracket(0.1, h, zg - zf), x0 + 0.15, e - SOFFIT - h),
                    role::TRIM,
                );
                self.touch(
                    b,
                    soffit,
                    v3(x0 + 0.15, e - SOFFIT, zf + (zg - zf) * 0.5),
                    DVec3::Y,
                    0.01,
                );
            }
        }
        // frieze with dentils and belt cornice at the foot of the gable
        self.wood(
            front.panel(x0 - 0.02, e - SOFFIT, x1 + 0.02, e - 0.12, 0.0, 0.05),
            role::TRIM,
        );
        let k = ((x1 - x0) / 0.12).floor() as usize;
        for i in 0..k {
            let u = x0 + 0.06 + (x1 - x0 - 0.12) * (i as f64) / (k - 1).max(1) as f64;
            self.fine(
                front.panel(u - 0.035, e - 0.24, u + 0.035, e - 0.14, 0.05, 0.09),
                role::ACCENT,
            );
        }
        self.wood(
            front.map(
                run_x(cornice_profile(0.2, 0.3), x0 - 0.12, x1 + 0.12),
                0.0,
                e - 0.14,
            ),
            role::TRIM,
        );
        // collar, sunburst in the apex
        let yc = e + g * 0.62;
        let hs = l.half() * 0.38;
        let collar = self.wood(
            front.panel(
                xm - hs - 0.05,
                yc - 0.14,
                xm + hs + 0.05,
                yc + 0.02,
                0.0,
                0.06,
            ),
            role::TRIM,
        );
        let apex = [v2(xm - hs, yc), v2(xm + hs, yc), v2(xm, e + g)];
        self.wood(front.poly(&apex, -0.02, 0.01), role::ACCENT);
        let rays = 9;
        for i in 0..rays {
            if i % 2 == 1 {
                continue;
            }
            let t0 = PI * (f64::from(i) + 0.15) / f64::from(rays);
            let t1 = PI * (f64::from(i) + 0.85) / f64::from(rays);
            let reach = |t: f64| -> f64 {
                // to the rakes
                let (c, s) = (t.cos(), t.sin());
                let k = hs / (c.abs() + s * hs / (g * 0.38)).max(1e-6);
                k * 0.95
            };
            let r0 = 0.22;
            let pts = [
                v2(xm + r0 * t0.cos(), yc + r0 * t0.sin()),
                v2(xm + reach(t0) * t0.cos(), yc + reach(t0) * t0.sin()),
                v2(xm + reach(t1) * t1.cos(), yc + reach(t1) * t1.sin()),
                v2(xm + r0 * t1.cos(), yc + r0 * t1.sin()),
            ];
            self.fine(front.poly(&pts, 0.01, 0.035), role::TRIM);
        }
        let hub: Vec<DVec2> = (0..=10)
            .map(|i| {
                let t = PI * f64::from(i) / 10.0;
                v2(xm + 0.26 * t.cos(), yc + 0.26 * t.sin())
            })
            .collect();
        let hub = self.wood(front.poly(&hub, 0.01, 0.05), role::TRIM);
        self.touch(hub, collar, front.at(xm, yc, 0.04), -DVec3::Y, 0.01);
        // verge boards at the front edge of the roof, a drop at each foot and at the peak
        let t = l.pitch.to_radians().tan();
        let (ov, rake) = (l.ov, 0.3);
        let ye = e - ov * t;
        let vf = Face::front(zg + rake);
        let v = 0.3 / l.pitch.to_radians().cos();
        let peak = e + g;
        for (xa, sx) in [(x0 - ov, 1.0), (x1 + ov, -1.0)] {
            let pts = [
                v2(xa, ye - v),
                v2(xm - 0.04 * sx, peak - v - 0.04),
                v2(xm, peak - 0.03),
                v2(xa, ye - 0.03),
            ];
            let pts: Vec<DVec2> = if sx > 0.0 {
                pts.to_vec()
            } else {
                pts.iter().rev().copied().collect()
            };
            let vb = self.wood(vf.poly(&pts, -0.05, 0.0), role::TRIM);
            // scalloped drops along the lower edge
            let n = 6;
            for i in 1..n {
                let x = xa + (xm - xa) * f64::from(i) / f64::from(n);
                let y = ye + (x - xa) * sx * t - v;
                let d = self.fine(
                    turned(
                        &[
                            (0.0, 0.0),
                            (0.035, 0.03),
                            (0.04, 0.08),
                            (0.02, 0.12),
                            (0.0, 0.12),
                        ],
                        v3(x, y - 0.11, zg + rake - 0.025),
                        8,
                    ),
                    role::TRIM,
                );
                self.touch(d, vb, v3(x, y, zg + rake - 0.025), DVec3::Y, 0.001);
            }
            let drop = [
                (0.0, 0.0),
                (0.03, 0.03),
                (0.05, 0.15),
                (0.03, 0.3),
                (0.0, 0.3),
            ];
            self.fine(
                turned(
                    &drop,
                    v3(xa + 0.05 * sx, ye - v - 0.28, zg + rake - 0.025),
                    10,
                ),
                role::TRIM,
            );
        }
        let pend = [
            (0.0, 0.0),
            (0.04, 0.05),
            (0.07, 0.25),
            (0.05, 0.45),
            (0.06, 0.6),
            (0.0, 0.62),
        ];
        self.fine(
            turned(&pend, v3(xm, peak - v - 0.55, zg + rake - 0.025), 12),
            role::TRIM,
        );
        let fin = [
            (0.0, 0.0),
            (0.05, 0.0),
            (0.05, 0.1),
            (0.025, 0.16),
            (0.04, 0.3),
            (0.012, 0.45),
            (0.0, 0.5),
        ];
        self.add(
            turned(&fin, v3(xm, peak + 0.02, zg + rake - 0.03), 10),
            Stuff::CastIron,
            role::ACCENT,
            false,
            FINE,
        );
    }

    /// Main roof: gable over the front of a Queen Anne row house, hips elsewhere; strip shingles
    /// over a boarded deck, fascia and gutters at the eaves, a brick chimney.
    fn roof(&mut self) {
        let l = self.l.clone();
        let p = l.pitch.to_radians();
        let t = p.tan();
        let ov = l.ov;
        let (xa, xb) = (l.x0 - ov, l.x1 + ov);
        let half = l.half() + ov;
        let mut hgt = half * t;
        let ye = l.e - ov * t;
        let zfront = if l.gable {
            l.zg + 0.3
        } else if l.parapet.is_some() {
            l.zf - 0.05
        } else {
            l.zf + ov
        };
        let pf = -zfront;
        let pb = -(l.zb - ov);
        let xm = l.xm();
        let r1 = pb - half;
        let mut r0 = if l.gable { pf } else { pf + half };
        let mut r1 = r1;
        if r0 > r1 {
            let mid = (r0 + r1) * 0.5;
            if l.gable {
                r1 = r0;
            } else {
                (r0, r1) = (mid, mid);
                hgt = hgt.min((pb - pf) * 0.5 * t);
            }
        }
        let points = vec![
            v3(xa, pf, 0.0),
            v3(xb, pf, 0.0),
            v3(xb, pb, 0.0),
            v3(xa, pb, 0.0),
            v3(xm, r0, hgt),
            v3(xm, r1, hgt),
        ];
        let face = |ring: Vec<u32>, wall: usize| SurfaceFace {
            ring,
            wall: Some(wall),
            slope_deg: l.pitch,
        };
        let mut faces = vec![
            face(vec![1, 2, 5, 4], 1),
            face(vec![2, 3, 5], 2),
            face(vec![3, 0, 4, 5], 3),
        ];
        if !l.gable {
            faces.push(face(vec![0, 1, 4], 0));
        }
        let surf = RoofSurface {
            points,
            faces,
            simplified: false,
        };
        let world = |q: DVec3| v3(q.x, ye + q.z, -q.y);
        for fc in &surf.faces {
            let mut pts: Vec<DVec3> = fc
                .ring
                .iter()
                .map(|&i| world(surf.points[i as usize]))
                .collect();
            pts.dedup_by(|a, b| a.distance(*b) < 1e-6);
            if pts.len() < 3 {
                continue;
            }
            let mut nrm = DVec3::ZERO;
            for i in 0..pts.len() {
                nrm += pts[i].cross(pts[(i + 1) % pts.len()]);
            }
            let nrm = nrm.normalize_or(DVec3::Y) * if nrm.y < 0.0 { -1.0 } else { 1.0 };
            self.add(
                extrude(&pts, -nrm * 0.03),
                Stuff::Timber,
                role::ROOF,
                true,
                CORE,
            );
        }
        let spec = RoofCoverSpec {
            width: 1.0,
            cap_wing: 0.15,
            ..RoofCoverSpec::new(RoofCoverKind::AsphaltShingle)
        };
        let seed = self.next();
        if let Ok(set) = cover_roof(&surf, &spec, seed) {
            self.laid(set, Stuff::Slate, role::ROOF, ye);
        }
        // fascia and gutters along the side eaves
        let (zf_, zb_) = (zfront, l.zb - ov);
        for (x, s) in [(xa, -1.0), (xb, 1.0)] {
            self.wood(
                board(v3(x, ye - 0.2, zb_), v3(x - 0.03 * s, ye + 0.01, zf_)),
                role::TRIM,
            );
            let path = if s < 0.0 {
                [v3(x - 0.08, ye - 0.06, zb_), v3(x - 0.08, ye - 0.06, zf_)]
            } else {
                [v3(x + 0.08, ye - 0.06, zf_), v3(x + 0.08, ye - 0.06, zb_)]
            };
            let gut = sweep(&gutter_profile(0.06), &path, DVec3::Y, false);
            self.add(gut, Stuff::PaintedWood, role::TRIM, false, FINE);
        }
        // a brick chimney on the slope, towards the back
        let cz = l.zb + (l.zf - l.zb) * 0.3;
        let cx = l.x1 - 0.9;
        let roof_y = ye + (xb - cx) * t;
        let ctop = (ye + hgt + 0.6).max(roof_y + 1.0);
        self.add(
            block(
                v3(cx - 0.35, roof_y - 0.6, cz - 0.45),
                v3(cx + 0.35, ctop, cz + 0.45),
            ),
            Stuff::Brick,
            role::BASE,
            true,
            CORE,
        );
        self.add(
            block(
                v3(cx - 0.42, ctop, cz - 0.52),
                v3(cx + 0.42, ctop + 0.12, cz + 0.52),
            ),
            Stuff::Brick,
            role::BASE,
            true,
            CORE,
        );
    }

    /// False front with frieze, brackets and cornice (Italianate and Stick).
    fn parapet(&mut self) {
        let Some(yp) = self.l.parapet else { return };
        let l = self.l.clone();
        let front = Face::front(l.zf);
        let frieze = self.wood(
            front.panel(l.x0 - 0.02, yp - 1.0, l.x1 + 0.02, yp - 0.45, 0.0, 0.05),
            role::TRIM,
        );
        let corn = self.wood(
            front.map(
                run_x(cornice_profile(0.5, 0.45), l.x0 - 0.3, l.x1 + 0.3),
                0.0,
                yp - 0.45,
            ),
            role::TRIM,
        );
        self.wood(
            block(
                v3(l.x0 - 0.3, yp, l.zf - T),
                v3(l.x1 + 0.3, yp + 0.05, l.zf + 0.5),
            ),
            role::TRIM,
        );
        let long = l.style == RowStyle::Stick;
        let (bh, bd) = if long { (0.95, 0.42) } else { (0.62, 0.42) };
        let k = ((l.x1 - l.x0) / 1.6).round().max(2.0) as usize;
        for i in 0..=k {
            let u = l.x0 + 0.12 + (l.x1 - l.x0 - 0.24) * i as f64 / k as f64;
            let pair = if long {
                vec![u]
            } else {
                vec![u - 0.09, u + 0.09]
            };
            for u in pair {
                let b = self.fine(
                    front.map(
                        moved(bracket(0.1, bh, bd), v3(0.0, 0.0, 0.05)),
                        u,
                        yp - 0.45 - bh,
                    ),
                    role::TRIM,
                );
                self.touch(b, corn, front.at(u, yp - 0.45, 0.25), DVec3::Y, 0.02);
                self.touch(b, frieze, front.at(u, yp - 0.6, 0.05), -DVec3::Z, 0.02);
            }
        }
        // panels in the frieze between the brackets
        for i in 0..k {
            let a = l.x0 + 0.12 + (l.x1 - l.x0 - 0.24) * i as f64 / k as f64 + 0.25;
            let b = l.x0 + 0.12 + (l.x1 - l.x0 - 0.24) * (i + 1) as f64 / k as f64 - 0.25;
            if b > a {
                self.fine(
                    front.panel(a, yp - 0.9, b, yp - 0.55, 0.05, 0.075),
                    role::ACCENT,
                );
            }
        }
        if long {
            // a gablet over the middle of the cornice, with sticks
            let xm = l.xm();
            let w = (l.x1 - l.x0) * 0.2;
            let tri = [
                v2(xm - w, yp + 0.05),
                v2(xm + w, yp + 0.05),
                v2(xm, yp + 0.05 + w * 0.6),
            ];
            self.wood(front.poly(&tri, -T, 0.1), role::SHINGLE);
            for (a, b) in [(tri[0], tri[2]), (tri[2], tri[1])] {
                let d = (b - a).normalize();
                let nrm = v2(-d.y, d.x) * 0.1;
                self.wood(
                    front.poly(
                        &[
                            a - d * 0.08,
                            b + d * 0.08,
                            b + d * 0.08 + nrm,
                            a - d * 0.08 + nrm,
                        ],
                        0.1,
                        0.16,
                    ),
                    role::TRIM,
                );
            }
            self.wood(
                front.panel(xm - 0.04, yp + 0.05, xm + 0.04, yp + w * 0.55, 0.1, 0.14),
                role::TRIM,
            );
        }
    }

    /// Octagonal tower: cornice round its top and a bell roof with a finial.
    fn tower(&mut self) {
        let Some(t) = self.l.tower else { return };
        let path: Vec<DVec3> = (0..8)
            .rev()
            .map(|k| {
                let c = t.corner(k);
                v3(c.x, 0.0, c.y)
            })
            .collect();
        let at = |y: f64| -> Vec<DVec3> { path.iter().map(|p| *p + DVec3::Y * y).collect() };
        let fr = vec![v2(0.0, 0.0), v2(0.04, 0.0), v2(0.04, 0.4), v2(0.0, 0.4)];
        self.wood(
            sweep(&closed(fr), &at(t.top - 0.65), DVec3::Y, true),
            role::TRIM,
        );
        let corn = self.wood(
            sweep(
                &closed(cornice_profile(0.3, 0.3)),
                &at(t.top - 0.25),
                DVec3::Y,
                true,
            ),
            role::TRIM,
        );
        for k in 1..self.l.n as usize {
            let belt = vec![
                v2(0.0, 0.0),
                v2(0.05, 0.0),
                v2(0.05, 0.03),
                v2(0.075, 0.05),
                v2(0.075, 0.17),
                v2(0.0, 0.2),
            ];
            self.wood(
                sweep(&closed(belt), &at(self.l.levels[k] - 0.1), DVec3::Y, true),
                role::TRIM,
            );
        }
        // bell roof: eight flat faces bending from a flared eave to the point
        let mut k = Mesher::default();
        let y0 = t.top + 0.05;
        let steps = 8;
        let ring = |i: usize| -> Vec<DVec3> {
            let s = i as f64 / steps as f64;
            let r = (t.r + 0.34) * (1.0 - s).powf(1.6) * (1.0 + 0.12 * (1.0 - s) * s);
            let y = y0 + t.roof_h * s;
            (0..8)
                .map(|j| {
                    let a = FRAC_PI_8 + FRAC_PI_4 * j as f64;
                    v3(t.c.x + r * a.cos(), y, t.c.y + r * a.sin())
                })
                .collect()
        };
        for i in 0..steps {
            let (a, b) = (ring(i), ring(i + 1));
            for j in 0..8 {
                let q = [a[j], a[(j + 1) % 8], b[(j + 1) % 8], b[j]];
                let nrm = (q[1] - q[0]).cross(q[3] - q[0]).normalize_or_zero();
                let nrm = if nrm.dot(q[0] - v3(t.c.x, q[0].y, t.c.y)) < 0.0 {
                    -nrm
                } else {
                    nrm
                };
                if i + 1 == steps {
                    k.flat(&[q[0], q[1], q[2]], nrm, 0.3);
                } else {
                    k.flat(&q, nrm, 0.3);
                }
            }
        }
        let base = ring(0);
        k.flat(
            &base.iter().rev().copied().collect::<Vec<_>>(),
            -DVec3::Y,
            0.3,
        );
        let roof = self.add(k.done(), Stuff::Slate, role::ROOF, false, CORE);
        self.touch(roof, corn, v3(t.c.x + t.r, y0, t.c.y), -DVec3::Y, 0.5);
        let fin = [
            (0.0, 0.0),
            (0.07, 0.0),
            (0.07, 0.12),
            (0.04, 0.2),
            (0.09, 0.32),
            (0.03, 0.5),
            (0.05, 0.62),
            (0.012, 1.1),
            (0.0, 1.15),
        ];
        self.add(
            turned(&fin, v3(t.c.x, y0 + t.roof_h - 0.1, t.c.y), 12),
            Stuff::CastIron,
            role::ACCENT,
            false,
            FINE,
        );
    }

    fn finish(mut self) -> (BuildingModel, Vec<u8>) {
        let l = &self.l;
        let outline = vec![
            v2(l.x0, -l.zf),
            v2(l.x1, -l.zf),
            v2(l.x1, -l.zb),
            v2(l.x0, -l.zb),
        ]
        .into_iter()
        .map(|p| v2(p.x, p.y))
        .collect::<Vec<_>>();
        // counter-clockwise as (x, -z)
        let mut o = outline;
        if area2(&o) < 0.0 {
            o.reverse();
        }
        let inner: Vec<DVec2> = vec![
            v2(l.x0 + T, -l.zf + T),
            v2(l.x1 - T, -l.zf + T),
            v2(l.x1 - T, -l.zb - T),
            v2(l.x0 + T, -l.zb - T),
        ];
        let _ = o;
        self.m.storeys.push(Storey {
            outline: inner.clone(),
            holes: Vec::new(),
            elevation: 0.0,
            height: l.b,
        });
        for k in 0..l.n as usize {
            self.m.storeys.push(Storey {
                outline: inner.clone(),
                holes: Vec::new(),
                elevation: l.levels[k],
                height: l.f,
            });
        }
        let levels = l.levels.clone();
        let boxes = self.m.boxes();
        for (p, b) in self.m.pieces.iter_mut().zip(&boxes) {
            // the roof and attic belong to the top floor
            p.storey = (levels.iter().filter(|y| b.center.y >= **y).count() as u16).min(l.n as u16);
        }
        if self.s.mirror {
            mirror_model(&mut self.m, self.s.lot_width);
        }
        self.m.tint = 0.0;
        self.m.bears = false;
        self.m.storey = 0;
        (self.m, self.detail)
    }
}

/// Mirrors a whole model in the plane `x = w / 2`.
fn mirror_model(m: &mut BuildingModel, w: f64) {
    for s in &mut m.shapes {
        for l in &mut s.lods {
            l.mesh = mirror_mesh(std::mem::take(&mut l.mesh), 0.0);
        }
        (s.lo.x, s.hi.x) = (-s.hi.x, -s.lo.x);
    }
    for p in &mut m.pieces {
        // R' = S R S, t' = S t + w
        for r in 0..3 {
            for c in 0..3 {
                if (r == 0) != (c == 0) {
                    p.m[r][c] = -p.m[r][c];
                }
            }
        }
        p.m[0][3] = (w - f64::from(p.m[0][3])) as f32;
    }
    for c in &mut m.contacts {
        c.point.x = w - c.point.x;
        c.normal.x = -c.normal.x;
    }
    for s in &mut m.storeys {
        for q in &mut s.outline {
            q.x = w - q.x;
        }
        s.outline.reverse();
        for h in &mut s.holes {
            for q in h.iter_mut() {
                q.x = w - q.x;
            }
            h.reverse();
        }
    }
}

fn build(s: &RowHouseSpec) -> Result<(BuildingModel, Vec<u8>), String> {
    build_on(s, 0.0)
}

fn build_on(s: &RowHouseSpec, drop: f64) -> Result<(BuildingModel, Vec<u8>), String> {
    s.check()?;
    let mut b = Build {
        s,
        l: lay(s),
        m: BuildingModel::default(),
        detail: Vec::new(),
        seed: s.seed ^ 0x5f_3759_df,
    };
    b.walls();
    b.foundation(drop.max(0.0));
    b.frame();
    b.trim();
    b.bay();
    if !s.shop {
        b.porch();
        b.porch_footings(drop.max(0.0));
    }
    b.gable();
    b.parapet();
    b.tower();
    b.roof();
    debug_assert_eq!(b.detail.len(), b.m.pieces.len());
    Ok(b.finish())
}

/// One row house, piece by piece.
pub fn row_house(s: &RowHouseSpec) -> Result<BuildingModel, String> {
    build(s).map(|r| r.0)
}

/// One row house whose foundation walls reach `drop` metres further down, for a lot above its
/// neighbours on a slope.
pub fn row_house_on(s: &RowHouseSpec, drop: f64) -> Result<BuildingModel, String> {
    build_on(s, drop).map(|r| r.0)
}

// ---------------------------------------------------------------------------------------------
// Postcard Row
// ---------------------------------------------------------------------------------------------

/// One lot of a row.
#[derive(Clone, Debug, PartialEq)]
pub struct RowLot {
    pub address: &'static str,
    /// Left lot line in the frame of the row.
    pub x: f64,
    pub width: f64,
    /// Sidewalk height in front of the middle of the lot.
    pub y: f64,
    /// Colour scheme `k`: the house's pieces have tint `role + 8 * k`.
    pub scheme: u32,
    pub spec: RowHouseSpec,
}

/// The seven lots of 710-722 Steiner Street, in the frame of the row: x along Steiner from Hayes
/// (north, `x = 0`) towards Grove (south), the fronts facing +z, west across Steiner to Alamo
/// Square; `y = 0` at the sidewalk at the south end. The sidewalk climbs `grade` (rise over run)
/// from Grove to Hayes: about 0.044 (a measured segment up Steiner to Alamo Square averages
/// 4.4 %, 37.1 to 50.6 m over 310 m).
pub fn painted_ladies_lots(grade: f64) -> Vec<RowLot> {
    let addr = ["722", "720", "718", "716", "714", "712", "710"];
    let lot = 25.0 * FT;
    let len = lot * addr.len() as f64;
    addr.iter()
        .enumerate()
        .map(|(i, a)| {
            let x = lot * i as f64;
            let mut spec = if i == 0 {
                RowHouseSpec {
                    corner: true,
                    ..RowHouseSpec::queen_anne_tower(722)
                }
            } else {
                RowHouseSpec::queen_anne(700 + i as u64)
            };
            // 714 has a deep two-car garage in its lower level
            spec.garage = *a == "714";
            RowLot {
                address: a,
                x,
                width: lot,
                y: grade * (len - x - lot * 0.5),
                scheme: (addr.len() - i) as u32,
                spec,
            }
        })
        .collect()
}

/// The Painted Ladies, 710-722 Steiner Street (1892-1896, Matthew Kavanaugh): six gabled Queen
/// Anne row houses and the corner tower house at 722, on Steiner's grade of 4.4 %.
///
/// Colour schemes: every piece of the house with scheme `k` (710 = 1, 712 = 2, ... 722 = 7) has
/// tint `role + 8 * k`, so `floor(tint / 8)` is the house and `tint mod 8` the [`role`].
pub fn painted_ladies() -> Result<BuildingModel, String> {
    painted_ladies_on(0.044)
}

/// [`painted_ladies`] on another grade.
pub fn painted_ladies_on(grade: f64) -> Result<BuildingModel, String> {
    let mut row = BuildingModel::default();
    let lots = painted_ladies_lots(grade);
    let low = lots.iter().map(|l| l.y).fold(f64::MAX, f64::min);
    for lot in lots {
        // up the slope a house's foundation walls go down to the foot of the row
        let mut h = row_house_on(&lot.spec, lot.y - low)?;
        for p in &mut h.pieces {
            p.tint += 8.0 * lot.scheme as f32;
        }
        row.append(&h, v3(lot.x, lot.y, 0.0), 0.0);
    }
    Ok(row)
}

pub const SET: &[Landmark] = &[Landmark {
    id: "painted_ladies",
    name: "Painted Ladies (Postcard Row)",
    place: "San Francisco",
    year: 1896,
    style: "Queen Anne row houses",
    build: painted_ladies,
}];

// ---------------------------------------------------------------------------------------------
// Whole neighbourhoods
// ---------------------------------------------------------------------------------------------

/// One merged mesh of a house for drawing a city: all pieces of one stuff and role.
#[derive(Clone, Debug, PartialEq)]
pub struct CityPart {
    pub stuff: Stuff,
    pub role: f32,
    /// Full detail, simplified (no siding boards, shingles, balusters, brackets or rails) and
    /// a massing shell.
    pub lods: Vec<PieceLod>,
}

/// Screen sizes of the whole house, in pixels, at which the three levels are meant.
pub const CITY_PX: [f32; 3] = [420.0, 90.0, 0.0];

/// Piece `i` where it stands, at detail level `level` of its shape (or its last).
fn piece_mesh(m: &BuildingModel, i: usize, level: usize) -> PieceMesh {
    let p = &m.pieces[i];
    let lods = &m.shapes[p.shape as usize].lods;
    let src = &lods[level.min(lods.len() - 1)].mesh;
    let col = |k: usize| DVec3::from([0, 1, 2].map(|r| f64::from(p.m[r][k])));
    let (c0, c1, c2, t) = (col(0), col(1), col(2), col(3));
    let cof = [c1.cross(c2), c2.cross(c0), c0.cross(c1)];
    let mut out = src.clone();
    for v in &mut out.vertices {
        let q = DVec3::from(v.pos.map(f64::from));
        let n = DVec3::from(v.normal.map(f64::from));
        v.pos = (c0 * q.x + c1 * q.y + c2 * q.z + t).as_vec3().to_array();
        v.normal = (cof[0] * n.x + cof[1] * n.y + cof[2] * n.z)
            .normalize_or(DVec3::Y)
            .as_vec3()
            .to_array();
    }
    out
}

/// The massing shell: a few hundred triangles with bay, gable, tower, stoop and windows.
fn massing(l: &Lay) -> Vec<(Stuff, f32, PieceMesh)> {
    let mut out: Vec<(Stuff, f32, PieceMesh)> = Vec::new();
    let mut put = |s: Stuff, r: f32, m: PieceMesh| out.push((s, r, m));
    let (x0, x1, zf, zb, b, e) = (l.x0, l.x1, l.zf, l.zb, l.b, l.e);
    put(
        Stuff::PaintedWood,
        role::BASE,
        block(v3(x0, -0.9, zb), v3(x1, b, zf)),
    );
    put(
        Stuff::PaintedWood,
        role::BODY,
        block(v3(x0, b, zb), v3(x1, e.min(l.top.max(e - SOFFIT)), zf)),
    );
    if l.top > e {
        put(
            Stuff::PaintedWood,
            role::BODY,
            block(v3(x0, e, zf - T), v3(x1, l.top, zf)),
        );
        put(
            Stuff::PaintedWood,
            role::TRIM,
            block(
                v3(x0 - 0.3, l.top - 0.45, zf),
                v3(x1 + 0.3, l.top, zf + 0.45),
            ),
        );
    }
    if let Some(bl) = &l.bay {
        if !l.shop {
            put(
                Stuff::PaintedWood,
                role::BASE,
                block(v3(bl.x0, -0.4, zf), v3(bl.x1, b, zf + bl.d)),
            );
        }
        put(Stuff::PaintedWood, role::BODY, prism_y(&bl.pts, b, bl.top));
        if bl.kind != BayKind::Cutaway {
            put(
                Stuff::PaintedWood,
                role::TRIM,
                prism_y(&bl.pts, bl.top - 0.3, bl.top + 0.06),
            );
        }
    }
    if let Some(t) = &l.tower {
        let o: Vec<DVec2> = (0..8).map(|k| t.corner(k)).collect();
        put(Stuff::PaintedWood, role::BODY, prism_y(&o, -0.4, t.top));
        let mut k = Mesher::default();
        let apex = v3(t.c.x, t.top + t.roof_h, t.c.y);
        for j in 0..8 {
            let (a, c) = (t.corner(j), t.corner((j + 1) % 8));
            let grow = |q: DVec2| t.c + (q - t.c) * ((t.r + 0.3) / t.r);
            let (a, c) = (grow(a), grow(c));
            let q = [v3(a.x, t.top, a.y), v3(c.x, t.top, c.y), apex];
            k.face(&q, 0.3);
        }
        let ring: Vec<DVec3> = (0..8)
            .rev()
            .map(|j| {
                let q = t.c + (t.corner(j) - t.c) * ((t.r + 0.3) / t.r);
                v3(q.x, t.top, q.y)
            })
            .collect();
        k.face(&ring, 0.3);
        put(Stuff::Slate, role::ROOF, k.done());
    }
    if l.gable {
        let g = l.gable_h();
        let xm = l.xm();
        if l.zg > zf + 1e-3 {
            put(
                Stuff::PaintedWood,
                role::TRIM,
                block(v3(x0 - 0.1, e - SOFFIT, zf), v3(x1 + 0.1, e, l.zg + 0.1)),
            );
        }
        let tri = [v3(x0, e, l.zg), v3(x1, e, l.zg), v3(xm, e + g, l.zg)];
        put(
            Stuff::PaintedWood,
            role::SHINGLE,
            extrude(&tri, v3(0.0, 0.0, -0.3)),
        );
    }
    // roof planes
    {
        let t = l.pitch.to_radians().tan();
        let ov = l.ov;
        let (xa, xb) = (x0 - ov, x1 + ov);
        let half = l.half() + ov;
        let ye = e - ov * t;
        let h = half * t;
        let zfront = if l.gable {
            l.zg + 0.3
        } else if l.parapet.is_some() {
            zf - 0.05
        } else {
            zf + ov
        };
        let zback = zb - ov;
        let xm = l.xm();
        let r1 = (zback + half).min(zfront);
        let r0 = if l.gable {
            zfront
        } else {
            (zfront - half).max(r1)
        };
        let (r0, r1, h) = if r0 < r1 {
            let m = (r0 + r1) * 0.5;
            (m, m, h.min((zfront - zback) * 0.5 * t))
        } else {
            (r0, r1, h)
        };
        let p = [
            v3(xa, ye, zfront),
            v3(xb, ye, zfront),
            v3(xb, ye, zback),
            v3(xa, ye, zback),
            v3(xm, ye + h, r0),
            v3(xm, ye + h, r1),
        ];
        let mut k = Mesher::default();
        let mut faces = vec![
            vec![p[1], p[2], p[5], p[4]],
            vec![p[2], p[3], p[5]],
            vec![p[3], p[0], p[4], p[5]],
        ];
        if !l.gable {
            faces.push(vec![p[0], p[1], p[4]]);
        }
        for f in &faces {
            let mut f = f.clone();
            f.dedup_by(|a, b| a.distance(*b) < 1e-6);
            let mut nrm = DVec3::ZERO;
            for i in 0..f.len() {
                nrm += f[i].cross(f[(i + 1) % f.len()]);
            }
            if nrm.y < 0.0 {
                f.reverse();
            }
            k.face(&f, 0.3);
        }
        put(Stuff::Slate, role::ROOF, k.done());
    }
    // porch, stoop
    let zt = zf + l.p;
    if l.shop {
        // no stoop over a shop: skip to the openings
        return openings(l, out);
    }
    put(
        Stuff::PaintedWood,
        role::STAIR,
        block(v3(l.lx0, 0.0, zf), v3(l.lx1, b, zt)),
    );
    let yb = b + l.dh + 0.35;
    for x in [l.lx0 + 0.16, l.lx1 - 0.16] {
        put(
            Stuff::PaintedWood,
            role::TRIM,
            block(v3(x - 0.1, b, zt - 0.26), v3(x + 0.1, yb, zt - 0.06)),
        );
    }
    put(
        Stuff::PaintedWood,
        role::TRIM,
        block(
            v3(l.lx0 - 0.04, yb, zf),
            v3(l.lx1 + 0.04, yb + 0.5, zt + 0.08),
        ),
    );
    let mut steps = vec![v2(zt, 0.0)];
    for k in (1..l.risers).rev() {
        let z = zt + f64::from(l.risers - k) * l.run;
        let y = f64::from(k) * l.rise;
        steps.push(v2(z - l.run, y));
        steps.push(v2(z, y));
    }
    let zbot = zt + f64::from(l.risers - 1) * l.run;
    steps.push(v2(zbot, 0.0));
    let mut pts: Vec<DVec3> = vec![v3(l.sx0, b, zt)];
    pts.extend(steps.iter().skip(1).map(|q| v3(l.sx0, q.y, q.x)));
    pts.push(v3(l.sx0, 0.0, zt));
    put(
        Stuff::PaintedWood,
        role::STAIR,
        extrude(&pts, DVec3::X * (l.sx1 - l.sx0)),
    );
    openings(l, out)
}

/// The openings of the massing: glass and doors as flat panels on the walls.
fn openings(l: &Lay, mut out: Vec<(Stuff, f32, PieceMesh)>) -> Vec<(Stuff, f32, PieceMesh)> {
    let mut put = |s: Stuff, r: f32, m: PieceMesh| out.push((s, r, m));
    // openings
    for w in &l.walls {
        for o in &w.opens {
            let f = &w.face;
            let (u0, u1) = (o.uc - o.w * 0.5, o.uc + o.w * 0.5);
            match o.kind {
                OpenKind::Window(_) => {
                    put(
                        Stuff::PaintedWood,
                        role::TRIM,
                        f.panel(
                            u0 - 0.1,
                            o.ys - 0.06,
                            u1 + 0.1,
                            o.ys + o.h + 0.25,
                            0.0,
                            0.03,
                        ),
                    );
                    put(
                        Stuff::Glass,
                        role::ACCENT,
                        f.panel(u0, o.ys, u1, o.ys + o.h, 0.03, 0.04),
                    );
                }
                OpenKind::Door | OpenKind::Garage => {
                    put(
                        Stuff::PaintedWood,
                        role::TRIM,
                        f.panel(u0 - 0.12, o.ys, u1 + 0.12, o.ys + o.h + 0.25, 0.0, 0.03),
                    );
                    put(
                        Stuff::PaintedWood,
                        role::DOOR,
                        f.panel(u0, o.ys, u1, o.ys + o.h, 0.03, 0.04),
                    );
                }
                OpenKind::Shop => {
                    put(
                        Stuff::Glass,
                        role::ACCENT,
                        f.panel(u0, o.ys + 0.5, u1, o.ys + o.h, 0.03, 0.04),
                    );
                    put(
                        Stuff::PaintedWood,
                        role::ACCENT,
                        f.panel(u0 - 0.2, o.ys + o.h, u1 + 0.2, l.b - 0.1, 0.0, 0.06),
                    );
                }
                OpenKind::Hole => {}
            }
        }
    }
    out
}

/// A row house for drawing whole neighbourhoods: its pieces merged by stuff and role into a
/// few meshes, each with three levels (see [`CityPart`] and [`CITY_PX`]). The tints are bare
/// roles; add `8 * scheme` per house when drawing.
pub fn row_house_city(s: &RowHouseSpec) -> Vec<CityPart> {
    let Ok((m, detail)) = build(s) else {
        return Vec::new();
    };
    let key = |st: Stuff, r: f32| (st, r.round() as i32);
    let mut lods: BTreeMap<(Stuff, i32), [PieceMesh; 3]> = BTreeMap::new();
    for i in 0..m.pieces.len() {
        if detail[i] == FRAME {
            // studs, joists, rafters and footings are hidden behind the skin: only the
            // demolition model needs them
            continue;
        }
        let st = m.shapes[m.pieces[i].shape as usize].stuff;
        // boards and roof strips: their own middle level is plenty for a whole house on screen
        let mesh = piece_mesh(&m, i, usize::from(detail[i] == SKIN));
        let e = lods.entry(key(st, m.pieces[i].tint)).or_default();
        mesh_join(&mut e[0], &mesh);
        if detail[i] == CORE {
            mesh_join(&mut e[1], &mesh);
        }
    }
    for (st, r, mut mesh) in massing(&lay(s)) {
        if s.mirror {
            mesh = mirror_mesh(mesh, s.lot_width);
        }
        mesh_join(&mut lods.entry(key(st, r)).or_default()[2], &mesh);
    }
    lods.into_iter()
        .map(|((stuff, r), [a, b, c])| CityPart {
            stuff,
            role: r as f32,
            lods: vec![
                PieceLod {
                    mesh: a,
                    min_px: CITY_PX[0],
                },
                PieceLod {
                    mesh: b,
                    min_px: CITY_PX[1],
                },
                PieceLod {
                    mesh: c,
                    min_px: CITY_PX[2],
                },
            ],
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iron_glass_landmarks::loose_contacts;

    fn closed_ok(m: &PieceMesh) -> bool {
        // every edge used once each way
        let mut e: BTreeMap<(u32, u32), i32> = BTreeMap::new();
        let key = |v: &crate::building_pieces::PieceVertex| v.pos.map(|x| (x * 1e4).round() as i64);
        let mut ids: BTreeMap<[i64; 3], u32> = BTreeMap::new();
        let idx: Vec<u32> = m
            .vertices
            .iter()
            .map(|v| {
                let n = ids.len() as u32;
                *ids.entry(key(v)).or_insert(n)
            })
            .collect();
        for t in m.indices.chunks_exact(3) {
            for k in 0..3 {
                let (a, b) = (idx[t[k] as usize], idx[t[(k + 1) % 3] as usize]);
                if a == b {
                    continue;
                }
                *e.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
            }
        }
        e.values().all(|v| *v == 0)
    }

    #[test]
    fn sf_victorian_helpers_make_closed_solids() {
        let m = extrude(
            &[
                v3(0.0, 0.0, 0.0),
                v3(1.0, 0.0, 0.0),
                v3(1.0, 0.5, 0.0),
                v3(0.5, 0.2, 0.0),
                v3(0.0, 0.5, 0.0),
            ],
            v3(0.0, 0.0, 0.2),
        );
        assert!(closed_ok(&m));
        assert!(closed_ok(&bracket(0.1, 0.5, 0.3)));
        assert!(closed_ok(&block(DVec3::ZERO, DVec3::ONE)));
        let c = cells(
            &[
                v2(0.0, 0.0),
                v2(4.0, 0.0),
                v2(4.0, 3.0),
                v2(2.0, 5.0),
                v2(0.0, 3.0),
            ],
            &[[1.0, 1.0, 2.0, 2.5]],
            &[],
            3.6,
        );
        let a: f64 = c.iter().map(|c| area2(c)).sum();
        assert!((a - (12.0 + 4.0 - 1.5)).abs() < 1e-6, "{a}");
    }

    #[test]
    fn sf_victorian_painted_ladies_row() {
        let lots = painted_ladies_lots(0.044);
        assert_eq!(lots.len(), 7);
        for l in &lots {
            // 25 ft lots (study section 0 and 1)
            assert!((l.width / (25.0 * FT) - 1.0).abs() < 0.02, "{}", l.address);
        }
        assert!(lots[0].y > lots[6].y, "Steiner climbs from Grove to Hayes");
        let m = painted_ladies().unwrap();
        let (lo, hi) = m.bounds().unwrap();
        let along = hi.x - lo.x;
        assert!((along / (7.0 * 25.0 * FT) - 1.0).abs() < 0.02, "{along}");
        assert!(m.pieces.len() < 40_000, "{} pieces", m.pieces.len());
        assert!(m.pieces.len() > 7_000, "{} pieces", m.pieces.len());
        assert!(loose_contacts(&m, 0.6).is_empty());
        let schemes: std::collections::BTreeSet<i32> = m
            .pieces
            .iter()
            .map(|p| (p.tint / 8.0).floor() as i32)
            .collect();
        assert_eq!(
            schemes.into_iter().collect::<Vec<_>>(),
            (1..=7).collect::<Vec<_>>()
        );
        assert!(
            m.pieces
                .iter()
                .all(|p| p.tint - 8.0 * (p.tint / 8.0).floor() < 8.0)
        );
    }

    #[test]
    fn sf_victorian_queen_anne_peak() {
        let s = RowHouseSpec::queen_anne(1);
        let m = row_house(&s).unwrap();
        let l = lay(&s);
        let peak = l.e + l.gable_h();
        // the Queen Anne row: 40-45 ft to the gable peak (study section 1)
        assert!((12.0..=14.0).contains(&peak), "{peak}");
        let (_, hi) = m.bounds().unwrap();
        assert!(hi.y < peak + 0.8, "{} over {peak}", hi.y);
        assert!(loose_contacts(&m, 0.6).is_empty());
    }

    #[test]
    fn sf_victorian_every_style_builds_at_other_sizes() {
        for style in [
            RowStyle::Italianate,
            RowStyle::Stick,
            RowStyle::QueenAnne,
            RowStyle::QueenAnneTower,
        ] {
            for k in [0.6, 1.0, 1.4] {
                for (mirror, garage) in [(false, false), (true, true)] {
                    let s = RowHouseSpec {
                        mirror,
                        garage,
                        ..RowHouseSpec::new(style, 9).scaled(k)
                    };
                    let m = row_house(&s).unwrap_or_else(|e| panic!("{style:?} x{k}: {e}"));
                    assert!(
                        m.pieces.len() > 300 && m.pieces.len() < 40_000,
                        "{style:?} x{k}: {}",
                        m.pieces.len()
                    );
                    let (lo, hi) = m.bounds().unwrap();
                    assert!(
                        lo.x > -0.8 && hi.x < s.lot_width + 0.8,
                        "{style:?} x{k}: {lo} {hi}"
                    );
                    assert!(hi.z < 0.4, "{style:?} x{k}: stoop past the lot line {hi}");
                    assert!(loose_contacts(&m, 0.6).is_empty(), "{style:?} x{k}");
                    for p in &m.pieces {
                        assert!(p.m.iter().flatten().all(|v| v.is_finite()));
                    }
                }
            }
        }
    }

    #[test]
    fn sf_victorian_is_deterministic() {
        let s = RowHouseSpec::queen_anne(5);
        assert_eq!(row_house(&s).unwrap(), row_house(&s).unwrap());
        assert_eq!(row_house_city(&s), row_house_city(&s));
    }

    #[test]
    fn sf_victorian_demolishable() {
        // every style, a shop, and the whole row on its slope: closed solids that stand
        for spec in [
            RowHouseSpec::queen_anne(1),
            RowHouseSpec::queen_anne_tower(2),
            RowHouseSpec::italianate(3),
            RowHouseSpec::over_shop(RowStyle::Stick, 4),
        ] {
            let m = row_house(&spec).unwrap();
            crate::demolish::demolishable(&m).unwrap();
            assert!(
                m.pieces
                    .iter()
                    .any(|p| m.shapes[p.shape as usize].stuff == Stuff::Timber),
                "no framing"
            );
        }
        let f = crate::demolish::demolishable(&painted_ladies().unwrap()).unwrap();
        assert!(
            f.pieces < 61_000 && f.bearing < 20_000,
            "{} pieces, {} bearing",
            f.pieces,
            f.bearing
        );
    }

    #[test]
    fn sf_victorian_over_shop() {
        for style in [
            RowStyle::Italianate,
            RowStyle::Stick,
            RowStyle::QueenAnne,
            RowStyle::QueenAnneTower,
        ] {
            let s = RowHouseSpec::over_shop(style, 4);
            assert!(s.shop && s.setback == 0.0 && s.style != RowStyle::QueenAnneTower);
            let m = row_house(&s).unwrap();
            // the storefront adds plate glass, transom lights and glass returns
            let glass = |m: &BuildingModel| {
                m.pieces
                    .iter()
                    .filter(|p| m.shapes[p.shape as usize].stuff == Stuff::Glass)
                    .count()
            };
            let plain = row_house(&RowHouseSpec::new(s.style, 4)).unwrap();
            assert!(
                glass(&m) >= glass(&plain) + 4,
                "{style:?}: {} vs {}",
                glass(&m),
                glass(&plain)
            );
            let (lo, hi) = m.bounds().unwrap();
            assert!(lo.y > -1.0 && hi.y > 9.0, "{style:?}: {lo} {hi}");
            assert!(m.pieces.iter().all(|p| p.m[1][3].is_finite()));
            let parts = row_house_city(&s);
            assert!(!parts.is_empty());
        }
        let mut bad = RowHouseSpec::over_shop(RowStyle::Stick, 1);
        bad.style = RowStyle::QueenAnneTower;
        assert!(row_house(&bad).is_err());
    }

    #[test]
    fn sf_victorian_city_levels() {
        for style in [
            RowStyle::Italianate,
            RowStyle::Stick,
            RowStyle::QueenAnne,
            RowStyle::QueenAnneTower,
        ] {
            let parts = row_house_city(&RowHouseSpec::new(style, 3));
            assert!(parts.len() < 20, "{style:?}: {} parts", parts.len());
            let tris = |l: usize| {
                parts
                    .iter()
                    .map(|p| p.lods[l].mesh.indices.len() / 3)
                    .sum::<usize>()
            };
            let (a, b, c) = (tris(0), tris(1), tris(2));
            assert!(c < 1500, "{style:?}: {c} triangles in the shell");
            assert!(c > 100 && b > c && a > b, "{style:?}: {a} {b} {c}");
            assert!(
                parts
                    .iter()
                    .all(|p| p.lods.len() == 3 && p.role >= 0.0 && p.role < 8.0)
            );
        }
    }
}
