// SPDX-License-Identifier: MPL-2.0
//! Suspension bridges (`foreplay-polyamour::suspension_bridge`).
//!
//! Licensed under `MPL-2.0`.
//!
//! [`suspension_bridge`] turns a [`SuspensionSpec`] into a standing [`BuildingModel`]: piers,
//! stepped steel towers with portal struts and bracing under the deck, two main cables over
//! saddles, cable bands with pairs of looped suspender ropes (four falls each), a stiffening truss under the roadway with
//! floor beams, wind bracing, deck slabs, kerbs, a median, railings and lamps, side-span pylons
//! and concrete anchorages. Every member is a piece of its own and the places where pieces press
//! on each other are listed as contacts, so the bridge can come apart.
//!
//! Frame: metres, y up, the bridge runs along x with the middle of the main span at x = 0, the
//! water at y = 0. Cables hang in parabolas (the shape of a cable carrying an even deck load);
//! the side spans get the sag that gives them the same pull as the main span.

use crate::building_model::{BuildingModel, Contact, Stuff};
use crate::building_pieces::{PieceLod, PieceMesh, PieceVertex};
use crate::building_trim::{join, plate, soft_box, tube};
use crate::iron_glass::{Part, part, part_one, put, within};
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::PI;

pub use crate::iron_glass::IronError as BridgeError;

const FT: f64 = 0.3048;
const INCH: f64 = 0.0254;

/// Colour sets written into [`crate::building_model::ModelPiece::tint`].
pub mod tint {
    /// Painted bridge steel (International Orange on the Golden Gate).
    pub const PAINT: f32 = 6.0;
    /// Main cables: wrapped and painted, smooth.
    pub const CABLE: f32 = 6.0;
    /// Plated, riveted tower steel: the material draws plate seams and rivet rows.
    pub const TOWER: f32 = 7.0;
    /// Twisted wire rope of the suspenders.
    pub const ROPE: f32 = 8.0;
    /// Concrete.
    pub const PLAIN: f32 = 0.0;
    /// Road surface.
    pub const ROAD: f32 = 0.0;
    /// Lamp glass.
    pub const LAMP: f32 = 1.0;
}

/// One stage of a tower leg, from the top of the stage below (or the pier) to `top`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LegStage {
    /// Top of the stage above the water.
    pub top: f64,
    /// Size of the leg across the bridge and along it.
    pub across: f64,
    pub along: f64,
}

/// A portal strut between the two legs of a tower, bottom and top above the water.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strut {
    pub bottom: f64,
    pub top: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TowerSpec {
    /// Stages from the pier up; the last one ends at the top of the tower.
    pub stages: Vec<LegStage>,
    /// Portal struts above the deck, lowest first.
    pub struts: Vec<Strut>,
    /// Side of the riveted cells the legs are built of. The legs stand on the cable lines and
    /// each corner steps back a cell at a time.
    pub cell: f64,
    /// Crossed bracing between the legs from the pier to the deck.
    pub braced_below: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SuspensionSpec {
    /// Tower to tower, centre to centre.
    pub main_span: f64,
    /// Tower to the pylon at the end of each side span.
    pub side_span: f64,
    /// Main cables, centre to centre across the bridge.
    pub cable_spacing: f64,
    pub cable_diameter: f64,
    /// Sag of the main cables in the main span.
    pub sag: f64,
    /// Top of the towers above the water.
    pub tower_top: f64,
    /// Top of the piers the legs stand on.
    pub pier_top: f64,
    /// Roadway at the towers, above the water.
    pub roadway_at_tower: f64,
    /// How much the roadway rises from the towers to the middle of the main span.
    pub crown: f64,
    /// How much the roadway falls from the towers to the ends of the side spans.
    pub fall: f64,
    /// Distance between cable bands along the bridge.
    pub hanger_pitch: f64,
    pub hanger_diameter: f64,
    /// Depth of the stiffening truss, chord to chord.
    pub truss_depth: f64,
    /// Roadway between kerbs and each footway.
    pub roadway: f64,
    pub footway: f64,
    pub tower: TowerSpec,
    /// Anchorage block: length along the bridge, width, height above where the cable enters.
    pub anchorage: [f64; 3],
    /// How far behind the side-span pylon the cables enter the anchorage.
    pub anchor_back: f64,
}

/// Published figures for the Golden Gate Bridge (goldengate.org, "Design & Construction
/// Statistics"): main span 4,200 ft, side spans 1,125 ft, towers 746 ft above the water and
/// 500 ft above the roadway, legs 33 by 54 ft at the base, cables 36 3/8 in thick, 90 ft apart,
/// suspenders 2 11/16 in every 50 ft, roadway 62 ft between kerbs, footways 10 ft, clearance
/// 220 ft. Estimated from drawings and photographs: the sag (one ninth of the span, the usual
/// ratio of its time), the 25 ft truss, the heights of the stages and struts, the anchorages.
/// The legs are built of riveted cells 3.5 ft square, 90 ft apart centre to centre on the cable
/// lines; each stage steps back by whole cells. Strut heights are read off photographs.
pub fn golden_gate() -> SuspensionSpec {
    let road = 746.0 * FT - 500.0 * FT; // 246 ft
    // (top, across, along) in feet; the first stage ends under the deck
    let stages = [
        (216.0, 33.0, 54.0),
        (0.0, 27.5, 47.0),
        (0.0, 24.5, 40.0),
        (0.0, 21.0, 33.0),
        (0.0, 17.5, 26.0),
    ];
    let struts = [
        (400.0, 425.0),
        (525.0, 547.0),
        (625.0, 645.0),
        (710.0, 746.0),
    ]
    .map(|(b, t)| Strut {
        bottom: b * FT,
        top: t * FT,
    });
    let mut tops = vec![stages[0].0 * FT];
    tops.extend(struts.iter().map(|s| s.top));
    let stages = stages
        .iter()
        .zip(tops)
        .map(|(s, top)| LegStage {
            top: top.min(746.0 * FT),
            across: s.1 * FT,
            along: s.2 * FT,
        })
        .collect();
    SuspensionSpec {
        main_span: 4200.0 * FT,
        side_span: 1125.0 * FT,
        cable_spacing: 90.0 * FT,
        cable_diameter: 36.375 * INCH,
        sag: 470.0 * FT,
        tower_top: 746.0 * FT,
        pier_top: 12.0,
        roadway_at_tower: road,
        crown: 3.0,
        fall: 7.0,
        hanger_pitch: 50.0 * FT,
        hanger_diameter: 2.6875 * INCH,
        truss_depth: 25.0 * FT,
        roadway: 62.0 * FT,
        footway: 10.0 * FT,
        tower: TowerSpec {
            stages,
            struts: struts.to_vec(),
            cell: 3.5 * FT,
            braced_below: true,
        },
        anchorage: [62.0, 40.0, 14.0],
        anchor_back: 120.0,
    }
}

impl Default for SuspensionSpec {
    fn default() -> Self {
        golden_gate()
    }
}

/// What came out, to check against published figures.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BridgeFacts {
    /// Pylon to pylon.
    pub suspended_length: f64,
    pub towers_above_road: f64,
    /// Lowest point under the truss in the main span.
    pub clearance: f64,
    /// Number of suspender ropes.
    pub ropes: usize,
    /// Length of one main cable, anchorage to anchorage.
    pub cable_length: f64,
    /// Truss panels on one side.
    pub panels: usize,
}

impl SuspensionSpec {
    fn check(&self) -> Result<(), BridgeError> {
        within("main span", self.main_span, 50.0, 3000.0)?;
        within("side span", self.side_span, 0.0, self.main_span)?;
        within("cable spacing", self.cable_spacing, 4.0, 80.0)?;
        within("cable diameter", self.cable_diameter, 0.05, 2.0)?;
        within("sag", self.sag, self.main_span / 30.0, self.main_span / 4.0)?;
        within("hanger pitch", self.hanger_pitch, 2.0, 40.0)?;
        within("truss depth", self.truss_depth, 0.5, 20.0)?;
        within(
            "roadway height",
            self.roadway_at_tower,
            self.pier_top + self.truss_depth + 1.0,
            self.tower_top - 10.0,
        )?;
        within(
            "cable low point",
            self.tower_top - self.sag,
            self.roadway_at_tower + self.crown + 0.5,
            self.tower_top,
        )?;
        if self.tower.stages.is_empty() {
            return Err(BridgeError::EmptyHall);
        }
        let road = self.roadway * 0.5 + self.footway;
        within(
            "legs' inner faces at the roadway",
            self.leg_inner(self.roadway_at_tower),
            self.roadway * 0.5 - 1e-6,
            self.cable_spacing * 0.5,
        )?;
        within(
            "deck half width",
            road,
            self.roadway * 0.5,
            self.cable_spacing * 0.5 + 0.01,
        )?;
        within("cell", self.tower.cell, 0.05, 5.0)?;
        Ok(())
    }

    /// The stage of a tower leg that a height falls in.
    pub fn stage_at(&self, y: f64) -> LegStage {
        let st = &self.tower.stages;
        st.iter()
            .find(|s| s.top >= y)
            .or(st.last())
            .copied()
            .unwrap_or(LegStage {
                top: self.tower_top,
                across: 1.0,
                along: 1.0,
            })
    }

    /// Distance from the bridge's centre line to the inner face of a leg at height `y`.
    pub fn leg_inner(&self, y: f64) -> f64 {
        self.cable_spacing * 0.5 - self.stage_at(y).across * 0.5
    }

    /// Half the length of the bridge to the pylons.
    pub fn half(&self) -> f64 {
        self.main_span * 0.5 + self.side_span
    }

    /// Top of the roadway at `x`.
    pub fn road_at(&self, x: f64) -> f64 {
        let t = self.main_span * 0.5;
        let a = x.abs();
        if a <= t {
            let u = a / t;
            self.roadway_at_tower + self.crown * (1.0 - u * u)
        } else {
            let u = ((a - t) / self.side_span.max(1.0)).min(1.0);
            self.roadway_at_tower - self.fall * u * (2.0 - u) * 0.5 - self.fall * 0.5 * u
        }
    }

    /// Height of the saddle, where the cable sits on a tower.
    pub fn saddle(&self) -> f64 {
        self.tower_top - self.cable_diameter * 0.5 - 1.2
    }

    /// Where the cable enters an anchorage, as (x, y) for the +x side.
    pub fn anchor_point(&self) -> DVec2 {
        let x = self.half() + self.anchor_back;
        DVec2::new(x, self.road_at(self.half()) + 4.0)
    }

    /// Centre of the main cable at `x`.
    pub fn cable_at(&self, x: f64) -> f64 {
        let t = self.main_span * 0.5;
        let top = self.saddle();
        let a = x.abs();
        if a <= t {
            let u = a / t;
            top - self.sag * (1.0 - u * u)
        } else {
            // the same horizontal pull: sag grows with the square of the span
            let end = self.anchor_point();
            let len = end.x - t;
            let f = self.sag * (len / self.main_span).powi(2);
            let u = ((a - t) / len).min(1.0);
            top + (end.y - top) * u - 4.0 * f * u * (1.0 - u)
        }
    }

    /// Positions of the cable bands on the +x half, from the middle out, main span then side span.
    pub fn bands(&self) -> Vec<f64> {
        let t = self.main_span * 0.5;
        let p = self.hanger_pitch;
        let tower_gap = self.stage_at(self.roadway_at_tower).along * 0.5 + p * 0.5;
        let mut out = Vec::new();
        let mut x = p * 0.5 * (((t / p).fract() > 0.25) as u8 as f64);
        while x < t - tower_gap {
            out.push(x);
            x += p;
        }
        let mut x = t + tower_gap;
        while x < self.half() - p * 0.4 {
            out.push(x);
            x += p;
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------
// Small meshes
// ---------------------------------------------------------------------------------------------

fn v2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

/// Moves and turns a mesh.
pub(crate) fn placed(mut m: PieceMesh, turn: DMat3, at: DVec3) -> PieceMesh {
    for v in &mut m.vertices {
        let p = turn * DVec3::from(v.pos.map(f64::from)) + at;
        v.pos = p.as_vec3().to_array();
        v.normal = (turn * DVec3::from(v.normal.map(f64::from)))
            .as_vec3()
            .to_array();
    }
    m
}

/// Upright prism with the outline `o` in plan, as (x, z), from `y0` to `y1`.
pub fn prism(o: &[DVec2], y0: f64, y1: f64, bevel: f64) -> PieceMesh {
    // plate() lays its outline in XY and stands it up along +z; a quarter turn about x takes
    // its z to world y and its y to world -z
    let mut q: Vec<DVec2> = o.iter().map(|p| v2(p.x, -p.y)).collect();
    let area: f64 = (0..q.len())
        .map(|i| q[i].perp_dot(q[(i + 1) % q.len()]))
        .sum();
    if area < 0.0 {
        q.reverse();
    }
    placed(
        plate(&q, y0, y1, bevel),
        DMat3::from_rotation_x(-PI * 0.5),
        DVec3::ZERO,
    )
}

/// Upright column with flat faces and sharp edges, its plan an outline in (x, z) that is
/// star-shaped round its mean point, from `y0` to `y1`.
pub(crate) fn column(o: &[DVec2], y0: f64, y1: f64) -> PieceMesh {
    let mut m = PieceMesh::default();
    let n = o.len();
    if n < 3 {
        return m;
    }
    let area: f64 = (0..n).map(|i| o[i].perp_dot(o[(i + 1) % n])).sum();
    let out = if area > 0.0 { 1.0 } else { -1.0 };
    let vert = |m: &mut PieceMesh, p: DVec3, nrm: DVec3, uv: DVec2| {
        m.vertices.push(PieceVertex {
            pos: p.as_vec3().to_array(),
            normal: nrm.as_vec3().to_array(),
            uv: uv.as_vec2().to_array(),
            edge: 0.5,
        });
        (m.vertices.len() - 1) as u32
    };
    let face = |m: &mut PieceMesh, t: [u32; 3], nrm: DVec3| {
        let p = t.map(|i| DVec3::from(m.vertices[i as usize].pos.map(f64::from)));
        let c = (p[1] - p[0]).cross(p[2] - p[0]);
        if c.length_squared() < 1e-18 {
            return;
        }
        m.indices.extend(if c.dot(nrm) >= 0.0 {
            t
        } else {
            [t[0], t[2], t[1]]
        });
    };
    let mut u = 0.0;
    for i in 0..n {
        let (a, b) = (o[i], o[(i + 1) % n]);
        let d = b - a;
        let nrm = DVec3::new(d.y, 0.0, -d.x).normalize_or(DVec3::X) * out;
        let len = d.length();
        let q = [
            vert(&mut m, DVec3::new(a.x, y0, a.y), nrm, v2(u, y0)),
            vert(&mut m, DVec3::new(b.x, y0, b.y), nrm, v2(u + len, y0)),
            vert(&mut m, DVec3::new(b.x, y1, b.y), nrm, v2(u + len, y1)),
            vert(&mut m, DVec3::new(a.x, y1, a.y), nrm, v2(u, y1)),
        ];
        face(&mut m, [q[0], q[1], q[2]], nrm);
        face(&mut m, [q[0], q[2], q[3]], nrm);
        u += len;
    }
    let mid = o.iter().copied().sum::<DVec2>() / n as f64;
    for (y, nrm) in [(y0, -DVec3::Y), (y1, DVec3::Y)] {
        let c = vert(&mut m, DVec3::new(mid.x, y, mid.y), nrm, mid);
        let ring: Vec<u32> = o
            .iter()
            .map(|p| vert(&mut m, DVec3::new(p.x, y, p.y), nrm, *p))
            .collect();
        for i in 0..n {
            face(&mut m, [c, ring[i], ring[(i + 1) % n]], nrm);
        }
    }
    m
}

/// Rectangle in plan round a centre.
pub(crate) fn rect(c: DVec2, a: f64, b: f64) -> Vec<DVec2> {
    vec![c + v2(-a, -b), c + v2(a, -b), c + v2(a, b), c + v2(-a, b)]
}

/// Plan of a tower leg, `along` by `across`: flat plated faces, each corner stepping back one
/// riveted cell at a time, twice, as the cells of the real legs do.
pub(crate) fn leg_plan(along: f64, across: f64, cell: f64) -> Vec<DVec2> {
    let (hx, hz) = (along * 0.5, across * 0.5);
    let c = cell.min(along / 6.0).min(across / 6.0);
    let corner = [
        v2(hx, hz - 2.0 * c),
        v2(hx - c, hz - 2.0 * c),
        v2(hx - c, hz - c),
        v2(hx - 2.0 * c, hz - c),
        v2(hx - 2.0 * c, hz),
    ];
    let mut o = Vec::new();
    for (sx, sz) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)] {
        let mut q: Vec<DVec2> = corner.iter().map(|p| v2(p.x * sx, p.y * sz)).collect();
        if sx * sz < 0.0 {
            q.reverse();
        }
        o.extend(q);
    }
    o
}

/// Box section from `a` to `b`, `w` wide and `d` deep, its depth towards `up`.
pub(crate) fn member(a: DVec3, b: DVec3, w: f64, d: f64, up: DVec3) -> PieceMesh {
    let dir = (b - a).normalize_or(DVec3::X);
    let side = dir.cross(up).normalize_or(DVec3::Z);
    let up = side.cross(dir);
    let len = a.distance(b);
    let m = soft_box(
        v3(0.0, -d * 0.5, -w * 0.5),
        v3(len, d * 0.5, w * 0.5),
        (w.min(d) * 0.08).min(0.03),
    );
    placed(m, DMat3::from_cols(dir, up, side), a)
}

/// Built-up member with lacing on its two broad faces: two channels and a zigzag of flat bars.
pub(crate) fn laced(a: DVec3, b: DVec3, w: f64, d: f64, up: DVec3, level: u32) -> PieceMesh {
    if level >= 1 {
        return member(a, b, w, d, up);
    }
    let dir = (b - a).normalize_or(DVec3::X);
    let side = dir.cross(up).normalize_or(DVec3::Z);
    let up = side.cross(dir);
    let t = (w * 0.12).max(0.02);
    let mut m = PieceMesh::default();
    for s in [-1.0, 1.0] {
        let o = up * (d * 0.5 - t * 0.5) * s;
        join(&mut m, &member(a + o, b + o, w, t, up));
    }
    // web plates at the ends, lacing between
    let len = a.distance(b);
    let end = (d * 0.9).min(len * 0.2);
    join(&mut m, &member(a, a + dir * end, w * 0.3, d - 2.0 * t, up));
    join(&mut m, &member(b - dir * end, b, w * 0.3, d - 2.0 * t, up));
    let k = ((len - 2.0 * end) / (d * 0.9)).round().max(1.0) as usize;
    for f in [-1.0, 1.0] {
        let o = side * (w * 0.5 - t * 0.3) * f;
        for i in 0..k {
            let x0 = end + (len - 2.0 * end) * i as f64 / k as f64;
            let x1 = end + (len - 2.0 * end) * (i + 1) as f64 / k as f64;
            let (y0, y1) = if i % 2 == 0 { (-1.0, 1.0) } else { (1.0, -1.0) };
            let p = a + dir * x0 + up * (d * 0.5 - t) * y0 + o;
            let q = a + dir * x1 + up * (d * 0.5 - t) * y1 + o;
            join(&mut m, &member(p, q, t * 0.6, t * 2.2, side));
        }
    }
    m
}

pub(crate) fn levels(make: impl Fn(u32) -> PieceMesh, px: [f32; 2]) -> Vec<PieceLod> {
    vec![
        PieceLod {
            mesh: make(0),
            min_px: px[0],
        },
        PieceLod {
            mesh: make(1),
            min_px: px[1],
        },
    ]
}

/// Adds a mesh that already stands where it belongs as one piece.
pub(crate) fn once(
    m: &mut BuildingModel,
    mesh: PieceMesh,
    stuff: Stuff,
    tint: f32,
    bears: bool,
) -> Option<u32> {
    let (t, b) = (m.tint, m.bears);
    (m.tint, m.bears) = (tint, bears);
    let id = m.once(mesh, stuff);
    (m.tint, m.bears) = (t, b);
    id
}

pub(crate) fn place(
    m: &mut BuildingModel,
    p: Part,
    at: DVec3,
    turn: DMat3,
    tint: f32,
    bears: bool,
) -> u32 {
    let (t, b) = (m.tint, m.bears);
    (m.tint, m.bears) = (tint, bears);
    let id = put(m, p, at, turn);
    (m.tint, m.bears) = (t, b);
    id
}

pub(crate) fn touch(
    m: &mut BuildingModel,
    a: Option<u32>,
    b: Option<u32>,
    point: DVec3,
    normal: DVec3,
    area: f64,
) {
    if let (Some(a), Some(b)) = (a, b) {
        m.contacts.push(Contact {
            a,
            b,
            point,
            normal,
            area,
        });
    }
}

// ---------------------------------------------------------------------------------------------
// The bridge
// ---------------------------------------------------------------------------------------------

/// Builds the whole bridge.
pub fn suspension_bridge(s: &SuspensionSpec) -> Result<(BuildingModel, BridgeFacts), BridgeError> {
    s.check()?;
    let mut m = BuildingModel::default();
    let mut facts = BridgeFacts {
        suspended_length: s.half() * 2.0,
        towers_above_road: s.tower_top - s.roadway_at_tower,
        ..BridgeFacts::default()
    };
    let mut tops = Vec::new();
    for side in [-1.0, 1.0] {
        tops.push(suspension_tower(&mut m, s, side * s.main_span * 0.5));
    }
    let deck = stiffened_deck(&mut m, s, &mut facts);
    main_cables(&mut m, s, &tops, &deck, &mut facts);
    for side in [-1.0, 1.0] {
        anchorages(&mut m, s, side, &deck);
    }
    Ok((erection_sections(&m, ERECTION), facts))
}

/// A convex outline cut to the box from `a` to `b` (Sutherland-Hodgman); stays convex.
fn clip_to_box(o: &[DVec2], a: DVec2, b: DVec2) -> Vec<DVec2> {
    let mut poly = o.to_vec();
    for (axis, at, keep_below) in [
        (0, a.x, false),
        (0, b.x, true),
        (1, a.y, false),
        (1, b.y, true),
    ] {
        let inside = |p: DVec2| {
            if keep_below {
                p[axis] <= at
            } else {
                p[axis] >= at
            }
        };
        let mut out = Vec::new();
        for k in 0..poly.len() {
            let (p, q) = (poly[k], poly[(k + 1) % poly.len()]);
            if inside(p) {
                out.push(p);
            }
            if inside(p) != inside(q) {
                let t = (at - p[axis]) / (q[axis] - p[axis]);
                out.push(p + (q - p) * t);
            }
        }
        poly = out;
        if poly.len() < 3 {
            return Vec::new();
        }
    }
    // drop points that are (nearly) the same
    poly.dedup_by(|p, q| p.distance(*q) < 1e-6);
    poly
}

/// Size of the sections the tower steel was raised in (m): legs, struts and portal frames went
/// up in lifts a derrick could swing, each a stack of riveted cells.
const ERECTION: f64 = 7.0;

/// Cuts every bearing piece that is wider than 14 m in two directions into sections of about
/// `cell` metres, closed where they were cut: steel in erection lifts, piers and anchorages in
/// the blocks they were poured in. Contacts on a cut piece move to its section
/// nearest the contact.
fn erection_sections(m: &BuildingModel, cell: f64) -> BuildingModel {
    let boxes = m.boxes();
    let lump = |i: usize| {
        let b = &boxes[i];
        (b.half * 2.0)
            .to_array()
            .iter()
            .filter(|d| **d > 14.0)
            .count()
            >= 2
    };
    let mut out = BuildingModel {
        shapes: m.shapes.clone(),
        storeys: m.storeys.clone(),
        ..BuildingModel::default()
    };
    // old piece -> its new pieces, with their boxes
    let mut map: Vec<Vec<(u32, (DVec3, DVec3))>> = Vec::with_capacity(m.pieces.len());
    for (i, p) in m.pieces.iter().enumerate() {
        if !lump(i) {
            out.pieces.push(*p);
            map.push(vec![(
                out.pieces.len() as u32 - 1,
                (boxes[i].center, boxes[i].center),
            )]);
            continue;
        }
        let shape = &m.shapes[p.shape as usize];
        let r = p.m.map(|row| row.map(f64::from));
        let at = |v: [f32; 3]| {
            let v = v.map(f64::from);
            DVec3::new(
                r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2] + r[0][3],
                r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2] + r[1][3],
                r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2] + r[2][3],
            )
        };
        let turn = |v: [f32; 3]| {
            let v = v.map(f64::from);
            DVec3::new(
                r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
                r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
                r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
            )
            .normalize_or(DVec3::Y)
        };
        let mut world = shape.lods[0].mesh.clone();
        for v in &mut world.vertices {
            v.normal = turn(v.normal).as_vec3().to_array();
            v.pos = at(v.pos).as_vec3().to_array();
        }
        let mut parts = Vec::new();
        (out.tint, out.bears, out.storey) = (p.tint, p.bears, p.storey);
        // each bar of a laced member and each shell is cut by itself; where a cut lands on an
        // edge of the shell and will not close, the sections are made a little longer or shorter,
        // and failing that the piece is cut whole
        let closed = |m: &PieceMesh| crate::take_apart::solid_fault(m).open_edges == 0;
        let cut_part = |part: &PieceMesh| {
            let mut best: Option<Vec<PieceMesh>> = None;
            for k in [
                (1.0, 1.0, 1.0),
                (0.91, 0.94, 1.09),
                (1.09, 1.06, 0.91),
                (0.83, 0.89, 0.95),
                (0.95, 1.11, 0.83),
                (0.87, 0.97, 0.87),
            ] {
                let cut: Vec<PieceMesh> =
                    crate::building_trim::cut_to_cells(part, cell * DVec3::new(k.0, k.1, k.2))
                        .into_iter()
                        .map(crate::take_apart::close)
                        .collect();
                let ok = cut.iter().all(closed);
                if ok || best.is_none() {
                    best = Some(cut);
                }
                if ok {
                    break;
                }
            }
            best.unwrap_or_default()
        };
        let by_part: Vec<PieceMesh> = crate::take_apart::lumps(&world)
            .iter()
            .flat_map(cut_part)
            .collect();
        let open = |v: &[PieceMesh]| v.iter().filter(|m| !closed(m)).count();
        let sects = if open(&by_part) == 0 {
            by_part
        } else {
            let whole = cut_part(&world);
            if open(&whole) < open(&by_part) {
                whole
            } else {
                by_part
            }
        };
        for sect in sects {
            let mid = {
                let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
                for v in &sect.vertices {
                    let q = DVec3::from(v.pos.map(f64::from));
                    (lo, hi) = (lo.min(q), hi.max(q));
                }
                (lo, hi)
            };
            if let Some(id) = out.once(sect, shape.stuff) {
                parts.push((id, mid));
            }
        }
        map.push(parts);
    }
    for c in &m.contacts {
        let near = |old: u32| {
            map[old as usize]
                .iter()
                .min_by(|x, y| {
                    let gap =
                        |b: &(DVec3, DVec3)| c.point.clamp(b.0, b.1).distance_squared(c.point);
                    gap(&x.1).total_cmp(&gap(&y.1))
                })
                .map(|x| x.0)
        };
        if let (Some(a), Some(b)) = (near(c.a), near(c.b)) {
            out.contacts.push(Contact { a, b, ..*c });
        }
    }
    (out.tint, out.bears, out.storey) = (m.tint, m.bears, m.storey);
    out
}

/// Pier, legs, struts, bracing and saddles of the tower at `x`. The legs stand on the cable
/// lines. Returns the saddle pieces, one per cable, -z first.
pub fn suspension_tower(m: &mut BuildingModel, s: &SuspensionSpec, x: f64) -> [Option<u32>; 2] {
    let t = &s.tower;
    let base = t.stages[0];
    let half = s.cable_spacing * 0.5;
    // pier with pointed ends against the current
    let (px, pz) = (base.along * 0.5 + 6.0, half + base.across * 0.5 + 6.0);
    let nose = 9.0;
    let pier_plan = vec![
        v2(x - px - nose, 0.0),
        v2(x - px, -pz),
        v2(x + px, -pz),
        v2(x + px + nose, 0.0),
        v2(x + px, pz),
        v2(x - px, pz),
    ];
    // poured in lifts, each lift in blocks: the plan is convex, so each block is the plan cut
    // to its square, stood up as a prism
    let mut pier_top: Vec<(DVec2, DVec2, Option<u32>)> = Vec::new();
    let (lo_x, hi_x) = (x - px - nose, x + px + nose);
    let lifts = ((s.pier_top + 18.0) / ERECTION).ceil().max(1.0) as usize;
    let (nx, nz) = (
        ((hi_x - lo_x) / ERECTION).ceil() as usize,
        ((2.0 * pz) / ERECTION).ceil() as usize,
    );
    for l in 0..lifts {
        let y0 = -18.0 + (s.pier_top + 18.0) * l as f64 / lifts as f64;
        let y1 = -18.0 + (s.pier_top + 18.0) * (l + 1) as f64 / lifts as f64;
        for i in 0..nx {
            for j in 0..nz {
                let a = v2(
                    lo_x + (hi_x - lo_x) * i as f64 / nx as f64,
                    -pz + 2.0 * pz * j as f64 / nz as f64,
                );
                let b = v2(
                    lo_x + (hi_x - lo_x) * (i + 1) as f64 / nx as f64,
                    -pz + 2.0 * pz * (j + 1) as f64 / nz as f64,
                );
                let cell_plan = clip_to_box(&pier_plan, a, b);
                if cell_plan.len() < 3 {
                    continue;
                }
                let id = once(
                    m,
                    prism(&cell_plan, y0, y1, 0.02),
                    Stuff::Concrete,
                    tint::PLAIN,
                    true,
                );
                // the legs stand on the top lift's blocks under them
                if l + 1 == lifts {
                    pier_top.push((a, b, id));
                }
            }
        }
    }
    let mut saddles = [None, None];
    let road = s.road_at(x);
    // leg pieces per side, with the height each one ends at
    let mut legs: [Vec<(f64, f64, Option<u32>)>; 2] = [Vec::new(), Vec::new()];
    for (i, zs) in [-1.0, 1.0].into_iter().enumerate() {
        let zc = zs * half;
        let mut below = pier_top
            .iter()
            .find(|(a, b, _)| x >= a.x && x <= b.x && zc >= a.y && zc <= b.y)
            .and_then(|p| p.2);
        let mut y0 = s.pier_top;
        for (k, st) in t.stages.iter().enumerate() {
            let plan: Vec<DVec2> = leg_plan(st.along, st.across, t.cell)
                .iter()
                .map(|p| *p + v2(x, zc))
                .collect();
            let leg = once(
                m,
                column(&plan, y0, st.top),
                Stuff::PaintedSteel,
                tint::TOWER,
                true,
            );
            touch(
                m,
                below,
                leg,
                v3(x, y0, zc),
                DVec3::Y,
                st.along * st.across * 0.6,
            );
            legs[i].push((y0, st.top, leg));
            // a sloped ledge where the next stage steps back
            if k + 1 < t.stages.len() {
                let mut cap = column(
                    &leg_plan(st.along + 0.2, st.across + 0.2, t.cell)
                        .iter()
                        .map(|p| *p + v2(x, zc))
                        .collect::<Vec<_>>(),
                    st.top - 0.5,
                    st.top - 0.2,
                );
                let next = t.stages[k + 1];
                join(
                    &mut cap,
                    &column(
                        &leg_plan(
                            (st.along + next.along) * 0.5,
                            (st.across + next.across) * 0.5,
                            t.cell,
                        )
                        .iter()
                        .map(|p| *p + v2(x, zc))
                        .collect::<Vec<_>>(),
                        st.top - 0.2,
                        st.top,
                    ),
                );
                let cap = once(m, cap, Stuff::PaintedSteel, tint::TOWER, true);
                touch(
                    m,
                    leg,
                    cap,
                    v3(x, st.top - 0.5, zc),
                    DVec3::Y,
                    st.along * st.across,
                );
                below = cap;
            } else {
                below = leg;
            }
            y0 = st.top;
        }
        // saddle housing on top of the leg
        let top = t.stages.last().copied().unwrap_or(base);
        let mut hood = prism(
            &rect(v2(x, zc), top.along * 0.32, top.across * 0.42),
            y0,
            s.saddle() - 0.3,
            0.1,
        );
        join(
            &mut hood,
            &prism(
                &rect(v2(x, zc), top.along * 0.22, top.across * 0.3),
                s.saddle() - 0.3,
                s.saddle() + 0.2,
                0.08,
            ),
        );
        let saddle = once(m, hood, Stuff::CastIron, tint::PAINT, true);
        touch(
            m,
            below,
            saddle,
            v3(x, y0, zc),
            DVec3::Y,
            top.along * top.across * 0.3,
        );
        saddles[i] = saddle;
    }
    // the leg piece a height falls in, per side
    let leg_at = |y: f64, i: usize| {
        legs[i]
            .iter()
            .find(|l| l.1 >= y)
            .or(legs[i].last())
            .and_then(|l| l.2)
    };
    // ties a piece that spans between the legs to both legs at height `y`
    let tie = |m: &mut BuildingModel, id: Option<u32>, at: f64, y: f64, area: f64| {
        let inner = s.leg_inner(y);
        for (i, zs) in [-1.0, 1.0].into_iter().enumerate() {
            touch(
                m,
                leg_at(y, i),
                id,
                v3(at, y, zs * inner),
                DVec3::Z * zs,
                area,
            );
        }
    };
    // portal struts above the deck: a deep plated beam between the inner faces, its faces set
    // back from the legs' faces and divided by upright ribs
    for (k, st) in t.struts.iter().enumerate() {
        let (y0, y1) = (st.bottom, st.top);
        let leg = s.stage_at(y0 + 0.1);
        let along = leg.along * 0.8;
        let w = s.leg_inner(y0 + 0.1) + 0.3;
        let mut beam = soft_box(
            v3(x - along * 0.5, y0, -w),
            v3(x + along * 0.5, y1, w),
            0.06,
        );
        let ribs = 9 + 2 * k as i32;
        for f in [-1.0, 1.0] {
            let face = x + f * along * 0.5;
            for (ya, yb) in [(y0, y0 + 0.45), (y1 - 0.6, y1)] {
                join(
                    &mut beam,
                    &soft_box(v3(face - 0.15, ya, -w), v3(face + 0.15, yb, w), 0.03),
                );
            }
            for r in 0..ribs {
                let z = -w + 2.0 * w * (r as f64 + 0.5) / ribs as f64;
                join(
                    &mut beam,
                    &soft_box(
                        v3(face - 0.1, y0 + 0.45, z - 0.16),
                        v3(face + 0.1, y1 - 0.6, z + 0.16),
                        0.02,
                    ),
                );
            }
        }
        let id = once(m, beam, Stuff::PaintedSteel, tint::TOWER, true);
        tie(m, id, x, (y0 + y1) * 0.5, along * (y1 - y0));
    }
    // every portal is framed by stepped frames, each set further back and further into the
    // opening than the one before: the towers' Art Deco outline
    let mut openings = vec![(
        road + 0.3,
        t.struts.first().map_or(s.tower_top, |q| q.bottom),
        false,
    )];
    for w in t.struts.windows(2) {
        openings.push((w[0].top, w[1].bottom, true));
    }
    for (b, top, sill) in openings {
        let leg = s.stage_at(top - 0.1);
        let inner = s.leg_inner(top - 0.1);
        // the opening's sides follow the narrowest stage it passes
        let side = s.leg_inner(b + 0.1).max(inner);
        for j in 0..4 {
            let hx = leg.along * 0.5 - 0.12 - j as f64 * 0.55;
            if hx < 0.8 {
                break;
            }
            let p = 0.45 + j as f64 * 0.5;
            let mut frame = soft_box(v3(x - hx, top - p, -side), v3(x + hx, top, side), 0.03);
            for zs in [-1.0, 1.0] {
                let (za, zb) = (zs * side, zs * (side - p));
                join(
                    &mut frame,
                    &soft_box(
                        v3(x - hx, b, za.min(zb)),
                        v3(x + hx, top - p, za.max(zb)),
                        0.03,
                    ),
                );
            }
            if sill {
                join(
                    &mut frame,
                    &soft_box(
                        v3(x - hx, b, -side + p),
                        v3(x + hx, b + p * 0.6, side - p),
                        0.03,
                    ),
                );
            }
            let id = once(m, frame, Stuff::PaintedSteel, tint::TOWER, true);
            tie(m, id, x, (b + top) * 0.5, hx * 2.0 * p);
        }
    }
    // deck girder and crossed bracing under the deck
    if t.braced_below {
        let girder_top = road - s.truss_depth - 0.2;
        let leg = s.stage_at(girder_top);
        let along = leg.along * 0.6;
        let w = s.leg_inner(girder_top) + 0.3;
        let girder = once(
            m,
            soft_box(
                v3(x - along * 0.5, girder_top - 5.0, -w),
                v3(x + along * 0.5, girder_top, w),
                0.08,
            ),
            Stuff::PaintedSteel,
            tint::TOWER,
            true,
        );
        tie(m, girder, x, girder_top - 2.5, along * 5.0);
        let (lo, hi) = (s.pier_top + 4.0, girder_top - 5.0);
        let bays = 2;
        for b in 0..bays {
            let y0 = lo + (hi - lo) * b as f64 / bays as f64;
            let y1 = lo + (hi - lo) * (b + 1) as f64 / bays as f64;
            let (w0, w1) = (s.leg_inner(y0), s.leg_inner(y1));
            for f in [-1.0, 1.0] {
                let fx = x + f * along * 0.35;
                for d in [-1.0, 1.0] {
                    let a = v3(fx, y0, -w0 * d);
                    let c = v3(fx, y1, w1 * d);
                    let id = once(
                        m,
                        laced(a, c, 1.1, 2.4, DVec3::X.cross(c - a).normalize(), 0),
                        Stuff::PaintedSteel,
                        tint::PAINT,
                        true,
                    );
                    touch(m, leg_at(y0, (d < 0.0) as usize), id, a, DVec3::Y, 1.0);
                }
                let id = once(
                    m,
                    laced(v3(fx, y1, -w1), v3(fx, y1, w1), 1.1, 2.2, DVec3::Y, 0),
                    Stuff::PaintedSteel,
                    tint::PAINT,
                    true,
                );
                tie(m, id, fx, y1, 1.5);
            }
        }
    }
    saddles
}

/// Pieces of the deck the cables need to know about.
#[derive(Debug)]
pub struct Deck {
    /// Band x and the top-chord panel under it on each side.
    /// Top chord node under each band, per cable side (-z, +z), keyed by band x (signed).
    pub nodes: Vec<(f64, [Option<u32>; 2])>,
    /// Last truss panels at each end of the bridge (-x, +x), each per side (-z, +z).
    pub ends: [[Option<u32>; 2]; 2],
}

/// Truss panels, floor beams, wind bracing, slabs, kerbs, median, railings and lamps.
pub fn stiffened_deck(m: &mut BuildingModel, s: &SuspensionSpec, facts: &mut BridgeFacts) -> Deck {
    let t = s.main_span * 0.5;
    let half_w = s.cable_spacing * 0.5;
    let leg_along = s.stage_at(s.roadway_at_tower).along;
    let panel = s.hanger_pitch * 0.5;
    let d = s.truss_depth;
    // panels from the middle out, main span then side span, each ending short of the tower legs
    let mut runs: Vec<(f64, f64)> = Vec::new();
    let gap = leg_along * 0.5 + 0.3;
    runs.push((-(t - gap), t - gap));
    runs.push((t + gap, s.half()));
    runs.push((-s.half(), -(t + gap)));
    // the shapes of one panel are shared: a straight panel, turned to the slope of the road
    let chord = |a: DVec3, b: DVec3, level: u32| laced(a, b, 0.75, 0.95, DVec3::Y, level);
    let truss_panel = |rise: bool, level: u32| {
        let mut p = PieceMesh::default();
        join(
            &mut p,
            &chord(v3(0.0, -0.48, 0.0), v3(panel, -0.48, 0.0), level),
        );
        join(
            &mut p,
            &chord(v3(0.0, -d + 0.48, 0.0), v3(panel, -d + 0.48, 0.0), level),
        );
        join(
            &mut p,
            &laced(
                v3(0.0, -d + 0.95, 0.0),
                v3(0.0, -0.95, 0.0),
                0.6,
                0.7,
                DVec3::X,
                level,
            ),
        );
        let (a, b) = if rise {
            (v3(0.0, -d + 0.95, 0.0), v3(panel, -0.95, 0.0))
        } else {
            (v3(0.0, -0.95, 0.0), v3(panel, -d + 0.95, 0.0))
        };
        let up = (b - a).cross(DVec3::Z).normalize();
        join(&mut p, &laced(a, b, 0.6, 0.75, up, level));
        // gusset plates at the four corners
        for (gx, gy) in [(0.0, -0.95), (0.0, -d + 0.95)] {
            join(
                &mut p,
                &soft_box(
                    v3(gx - 0.9, gy - 0.9, -0.42),
                    v3(gx + 0.9, gy + 0.9, 0.42),
                    0.02,
                ),
            );
        }
        p
    };
    let parts = [
        part(
            m,
            levels(|l| truss_panel(true, l), [60.0, 0.0]),
            Stuff::PaintedSteel,
        ),
        part(
            m,
            levels(|l| truss_panel(false, l), [60.0, 0.0]),
            Stuff::PaintedSteel,
        ),
    ];
    // floor beam across under the slab, at the top chord
    let floor_beam = part_one(
        m,
        laced(
            v3(0.0, -1.15, -half_w + 0.4),
            v3(0.0, -1.15, half_w - 0.4),
            0.55,
            1.8,
            DVec3::Y,
            0,
        ),
        Stuff::PaintedSteel,
    );
    // wind bracing in the plane of the bottom chords
    let diag = |a: DVec3, b: DVec3| member(a, b, 0.35, 0.35, DVec3::Y);
    let mut wind = diag(
        v3(0.0, -d + 0.5, -half_w + 0.4),
        v3(panel, -d + 0.5, half_w - 0.4),
    );
    join(
        &mut wind,
        &diag(
            v3(0.0, -d + 0.5, half_w - 0.4),
            v3(panel, -d + 0.5, -half_w + 0.4),
        ),
    );
    let wind = part_one(m, wind, Stuff::PaintedSteel);
    // slabs: roadway between kerbs, footways and kerbs, the median
    let road_half = s.roadway * 0.5;
    let road_slab = part_one(
        m,
        soft_box(v3(0.0, -0.25, -road_half), v3(panel, 0.0, road_half), 0.02),
        Stuff::Paving,
    );
    let walk = |z0: f64, z1: f64| soft_box(v3(0.0, -0.25, z0), v3(panel, 0.2, z1), 0.03);
    let footway = [
        part_one(m, walk(-road_half - s.footway, -road_half), Stuff::Concrete),
        part_one(m, walk(road_half, road_half + s.footway), Stuff::Concrete),
    ];
    let median = part_one(
        m,
        soft_box(v3(0.05, 0.0, -0.25), v3(panel - 0.05, 0.8, 0.25), 0.05),
        Stuff::Concrete,
    );
    // railing: posts and slender uprights between top and bottom rails
    let rail = |level: u32| {
        let h = 1.25;
        let mut r = member(
            v3(0.0, h - 0.06, 0.0),
            v3(panel, h - 0.06, 0.0),
            0.16,
            0.12,
            DVec3::Y,
        );
        join(
            &mut r,
            &member(
                v3(0.0, 0.12, 0.0),
                v3(panel, 0.12, 0.0),
                0.12,
                0.1,
                DVec3::Y,
            ),
        );
        join(
            &mut r,
            &soft_box(v3(-0.09, 0.0, -0.14), v3(0.09, h + 0.06, 0.14), 0.02),
        );
        let k = if level == 0 {
            (panel / 0.18).round() as usize
        } else {
            (panel / 0.6).round() as usize
        };
        for i in 1..k {
            let x = panel * i as f64 / k as f64;
            join(
                &mut r,
                &soft_box(
                    v3(x - 0.025, 0.17, -0.035),
                    v3(x + 0.025, h - 0.12, 0.035),
                    0.0,
                ),
            );
        }
        r
    };
    let railing = part(m, levels(rail, [40.0, 0.0]), Stuff::PaintedSteel);
    // lamp standard with a stepped deco head
    let lamp = {
        let mut l = tube(&[v3(0.0, 0.0, 0.0), v3(0.0, 7.2, 0.0)], 0.11, 8);
        join(
            &mut l,
            &soft_box(v3(-0.2, 0.0, -0.2), v3(0.2, 0.9, 0.2), 0.04),
        );
        join(
            &mut l,
            &member(v3(0.0, 7.1, 0.0), v3(0.0, 7.1, -1.5), 0.12, 0.16, DVec3::Y),
        );
        join(
            &mut l,
            &soft_box(v3(-0.25, 6.75, -1.85), v3(0.25, 7.25, -1.3), 0.06),
        );
        part_one(m, l, Stuff::PaintedSteel)
    };

    let mut out = Deck {
        nodes: Vec::new(),
        ends: [[None, None]; 2],
    };
    let bands = s.bands();
    let mut band_x: Vec<f64> = bands.iter().flat_map(|&b| [b, -b]).collect();
    band_x.sort_by(f64::total_cmp);
    band_x.dedup();
    let mut nodes: Vec<(f64, [Option<u32>; 2])> =
        band_x.iter().map(|&b| (b, [None, None])).collect();
    for (r, &(x0, x1)) in runs.iter().enumerate() {
        let n = ((x1 - x0) / panel).round().max(1.0) as usize;
        let step = (x1 - x0) / n as f64;
        facts.panels += n;
        let mut prev: [Option<u32>; 2] = [None, None];
        let mut first = [None, None];
        for i in 0..n {
            let a = x0 + step * i as f64;
            let b = a + step;
            let (ya, yb) = (s.road_at(a), s.road_at(b));
            let dir = v3(b - a, yb - ya, 0.0).normalize();
            let turn = DMat3::from_cols(dir, DVec3::Z.cross(dir), DVec3::Z)
                * DMat3::from_diagonal(v3(step / panel, 1.0, 1.0));
            let at = v3(a, ya, 0.0);
            let fb = place(m, floor_beam, at, turn, tint::PAINT, true);
            let rs = place(m, road_slab, at, turn, tint::ROAD, false);
            touch(
                m,
                Some(fb),
                Some(rs),
                at + v3(0.0, -0.25, 0.0),
                DVec3::Y,
                step * s.roadway * 0.1,
            );
            let wb = place(m, wind, at, turn, tint::PAINT, false);
            for (k, zs) in [-1.0, 1.0].into_iter().enumerate() {
                let rise = ((i + r) % 2 == 0) == (zs > 0.0);
                let id = place(
                    m,
                    parts[usize::from(!rise)],
                    at + v3(0.0, 0.0, zs * half_w),
                    turn,
                    tint::PAINT,
                    true,
                );
                touch(
                    m,
                    prev[k],
                    Some(id),
                    at + v3(0.0, -d * 0.5, zs * half_w),
                    dir,
                    1.6,
                );
                prev[k] = Some(id);
                if i == 0 {
                    first[k] = Some(id);
                }
                touch(
                    m,
                    Some(id),
                    Some(fb),
                    at + v3(0.0, -1.0, zs * (half_w - 0.4)),
                    DVec3::Z,
                    1.0,
                );
                touch(
                    m,
                    Some(id),
                    Some(wb),
                    at + v3(0.0, -d + 0.5, zs * (half_w - 0.4)),
                    DVec3::Y,
                    0.2,
                );
                // the band this panel carries, if any
                for nd in nodes.iter_mut() {
                    if nd.0 >= a - 1e-6 && nd.0 < b - 1e-6 && nd.1[k].is_none() {
                        nd.1[k] = Some(id);
                    }
                }
                let fz = zs * (road_half + s.footway * 0.5);
                let fw = place(m, footway[k], at, turn, tint::PLAIN, false);
                touch(
                    m,
                    Some(fb),
                    Some(fw),
                    at + v3(0.0, -0.25, fz),
                    DVec3::Y,
                    0.5,
                );
                let rail_at = at + v3(0.0, 0.2, zs * (road_half + s.footway - 0.15));
                let rl = place(m, railing, rail_at, turn, tint::PAINT, false);
                touch(m, Some(fw), Some(rl), rail_at, DVec3::Y, 0.3);
                // lamps on every fourth panel, on the inner edge of the footway
                if i % 4 == 2 {
                    let lz = zs * (road_half + 0.35);
                    let turn_lamp = if zs > 0.0 {
                        DMat3::from_rotation_y(PI)
                    } else {
                        DMat3::IDENTITY
                    };
                    let lp = place(m, lamp, v3(a, ya + 0.2, lz), turn_lamp, tint::PAINT, false);
                    touch(m, Some(fw), Some(lp), v3(a, ya + 0.2, lz), DVec3::Y, 0.15);
                }
            }
            let md = place(m, median, at, turn, tint::PLAIN, false);
            touch(
                m,
                Some(rs),
                Some(md),
                at + v3(step * 0.5, 0.0, 0.0),
                DVec3::Y,
                0.2,
            );
        }
        match r {
            1 => out.ends[1] = prev,
            2 => out.ends[0] = first,
            _ => {}
        }
    }
    // through each tower: the roadway on a plated girder between the legs with outriggers at
    // its ends, and the footways carried round the outside of the legs
    let road_half = s.roadway * 0.5;
    let fw = s.footway;
    for tx in [-t, t] {
        let y = s.road_at(tx);
        let w = s.leg_inner(y) - 0.05;
        let out_z = half_w + s.stage_at(y).across * 0.5 + 0.3;
        let (x0, x1) = (tx - gap, tx + gap);
        let mut g = soft_box(v3(x0, y - d + 0.5, -w), v3(x1, y - 0.25, w), 0.05);
        for ox in [x0 - fw * 0.5, x1 + fw * 0.5] {
            join(
                &mut g,
                &soft_box(
                    v3(ox - 0.4, y - 1.4, -(out_z + fw)),
                    v3(ox + 0.4, y - 0.25, out_z + fw),
                    0.04,
                ),
            );
        }
        let girder = once(m, g, Stuff::PaintedSteel, tint::PAINT, true);
        let slab = once(
            m,
            soft_box(v3(x0, y - 0.25, -road_half), v3(x1, y, road_half), 0.02),
            Stuff::Paving,
            tint::ROAD,
            false,
        );
        touch(
            m,
            girder,
            slab,
            v3(tx, y - 0.25, 0.0),
            DVec3::Y,
            (x1 - x0) * road_half,
        );
        for zs in [-1.0, 1.0] {
            let zb = |a: f64, b: f64| (zs * a).min(zs * b)..=(zs * a).max(zs * b);
            let boxed = |xa: f64, xb: f64, za: f64, zc: f64, y0: f64, y1: f64| {
                let (r0, r1) = (zb(za, zc), zb(za, zc));
                soft_box(v3(xa, y0, *r0.start()), v3(xb, y1, *r1.end()), 0.03)
            };
            let mut walk = boxed(x0 - fw, x1 + fw, out_z, out_z + fw, y - 0.25, y + 0.2);
            for (xa, xb) in [(x0 - fw, x0 - 0.3), (x1 + 0.3, x1 + fw)] {
                join(
                    &mut walk,
                    &boxed(xa, xb, road_half + fw - 0.3, out_z, y - 0.25, y + 0.2),
                );
            }
            let wk = once(m, walk, Stuff::Concrete, tint::PLAIN, false);
            touch(
                m,
                girder,
                wk,
                v3(x0 - fw * 0.5, y - 0.25, zs * (out_z + fw * 0.5)),
                DVec3::Y,
                0.8,
            );
            // railing on the outer edge: top and bottom rails, flat balusters 0.2 m apart
            let rz = zs * (out_z + fw - 0.15);
            let (ra, rb) = (x0 - fw + 0.1, x1 + fw - 0.1);
            let mut rail = member(
                v3(ra, y + 1.39, rz),
                v3(rb, y + 1.39, rz),
                0.16,
                0.12,
                DVec3::Y,
            );
            join(
                &mut rail,
                &member(
                    v3(ra, y + 0.32, rz),
                    v3(rb, y + 0.32, rz),
                    0.12,
                    0.1,
                    DVec3::Y,
                ),
            );
            let n = ((rb - ra) / 0.2).floor() as usize;
            for k in 0..=n {
                let bx = ra + (rb - ra) * k as f64 / n as f64;
                join(
                    &mut rail,
                    &soft_box(
                        v3(bx - 0.0032, y + 0.37, rz - 0.05),
                        v3(bx + 0.0032, y + 1.33, rz + 0.05),
                        0.0,
                    ),
                );
            }
            let rl = once(m, rail, Stuff::PaintedSteel, tint::PAINT, false);
            touch(m, wk, rl, v3(tx, y + 0.2, rz), DVec3::Y, 0.3);
        }
    }
    out.nodes = nodes;
    out
}

/// Main cables in pieces from band to band, cable bands, suspender ropes, splay to the
/// anchorages.
pub fn main_cables(
    m: &mut BuildingModel,
    s: &SuspensionSpec,
    saddles: &[[Option<u32>; 2]],
    deck: &Deck,
    facts: &mut BridgeFacts,
) {
    let r = s.cable_diameter * 0.5;
    let t = s.main_span * 0.5;
    let anchor = s.anchor_point();
    let rope = part_one(
        m,
        tube(&[DVec3::ZERO, DVec3::Y], s.hanger_diameter * 0.5, 6),
        Stuff::PaintedSteel,
    );
    let band = part_one(
        m,
        {
            let mut b = tube(&[v3(-0.45, 0.0, 0.0), v3(0.45, 0.0, 0.0)], r + 0.07, 14);
            join(
                &mut b,
                &soft_box(v3(-0.38, -r - 0.32, -0.2), v3(0.38, -r + 0.05, 0.2), 0.03),
            );
            b
        },
        Stuff::CastIron,
    );
    for (k, zs) in [-1.0, 1.0].into_iter().enumerate() {
        let z = zs * s.cable_spacing * 0.5;
        // stations along the cable: anchorage, bands, saddles, bands, anchorage
        let mut st: Vec<(f64, bool)> = vec![
            (-anchor.x, false),
            (-t, false),
            (t, false),
            (anchor.x, false),
        ];
        st.extend(deck.nodes.iter().map(|n| (n.0, true)));
        st.sort_by(|a, b| a.0.total_cmp(&b.0));
        let at = |x: f64| -> DVec3 {
            if x.abs() > s.half() {
                // straight from the last band over the pylon down into the anchorage
                let e = s.half();
                let y0 = s.cable_at(e.copysign(x));
                let u = (x.abs() - e) / (anchor.x - e);
                v3(x, y0 + (anchor.y - y0) * u, z)
            } else {
                v3(x, s.cable_at(x), z)
            }
        };
        let mut prev: Option<u32> = None;
        for w in st.windows(2) {
            let (a, b) = (w[0].0, w[1].0);
            let n = ((b - a) / 3.0).ceil().max(1.0) as usize;
            let path: Vec<DVec3> = (0..=n)
                .map(|i| at(a + (b - a) * i as f64 / n as f64))
                .collect();
            let piece = once(
                m,
                tube(&path, r, 18),
                Stuff::PaintedSteel,
                tint::CABLE,
                true,
            );
            facts.cable_length += path.windows(2).map(|p| p[0].distance(p[1])).sum::<f64>();
            touch(
                m,
                prev,
                piece,
                path[0],
                (path[1] - path[0]).normalize(),
                PI * r * r,
            );
            // over the saddles
            for (ti, tx) in [-t, t].into_iter().enumerate() {
                if (a - tx).abs() < 1e-6 || (b - tx).abs() < 1e-6 {
                    touch(
                        m,
                        saddles[ti][k],
                        piece,
                        v3(tx, s.saddle() - r, z),
                        DVec3::Y,
                        2.0 * r,
                    );
                }
            }
            prev = piece;
        }
        // bands and ropes
        for &(x, nodes) in &deck.nodes {
            let c = at(x);
            let slope = (at(x + 0.5).y - at(x - 0.5).y).atan2(1.0);
            let turn = DMat3::from_rotation_z(slope);
            let bd = place(m, band, c, turn, tint::PAINT, false);
            let road = s.road_at(x) + 0.2;
            // each band carries two ropes looped over the cable: four falls round it
            for (dx, dz) in [(-0.2, -0.16), (0.2, -0.16), (-0.2, 0.16), (0.2, 0.16)] {
                let top = c.y - r - 0.3 + dx * slope.tan();
                let len = top - road;
                if len < 0.3 {
                    continue;
                }
                let id = {
                    let (tt, bb) = (m.tint, m.bears);
                    (m.tint, m.bears) = (tint::ROPE, true);
                    let id = m.place(
                        rope.shape,
                        v3(x + dx, road, z + dz) + rope.mid * v3(1.0, len, 1.0),
                        DMat3::IDENTITY,
                        v3(1.0, len, 1.0),
                    );
                    (m.tint, m.bears) = (tt, bb);
                    id
                };
                facts.ropes += 1;
                touch(
                    m,
                    Some(bd),
                    Some(id),
                    v3(x + dx, top, z + dz),
                    DVec3::Y,
                    0.004,
                );
                touch(
                    m,
                    nodes[k],
                    Some(id),
                    v3(x + dx, road, z + dz),
                    DVec3::Y,
                    0.004,
                );
            }
        }
    }
    let low = (0..=100)
        .map(|i| s.road_at(-t + 2.0 * t * f64::from(i) / 100.0))
        .fold(f64::MAX, f64::min);
    facts.clearance = low - s.truss_depth;
}

/// Pylon at the end of a side span and the anchorage block behind it.
pub fn anchorages(m: &mut BuildingModel, s: &SuspensionSpec, side: f64, deck: &Deck) {
    let x = side * s.half();
    let road = s.road_at(x);
    let w = s.cable_spacing * 0.5 + 1.5;
    // pylon: a stepped concrete pier under the end of the deck
    let foot = -12.0;
    let mut py = prism(
        &rect(v2(x + side * 3.0, 0.0), 6.0, w),
        foot,
        road - s.truss_depth - 0.3,
        0.2,
    );
    for k in 0..3 {
        let y = road - s.truss_depth - 0.3 - 4.0 - k as f64 * 9.0;
        join(
            &mut py,
            &prism(
                &rect(v2(x + side * 3.0, 0.0), 6.4, w + 0.4),
                y - 0.8,
                y,
                0.1,
            ),
        );
    }
    let pylon = once(m, py, Stuff::Concrete, tint::PLAIN, true);
    for (k, zs) in [-1.0, 1.0].into_iter().enumerate() {
        let z = zs * s.cable_spacing * 0.5;
        touch(
            m,
            pylon,
            deck.ends[usize::from(side > 0.0)][k],
            v3(x, road - s.truss_depth, z),
            DVec3::Y,
            10.0,
        );
    }
    // tall deco pylons beside the road, the gateway to the bridge
    for zs in [-1.0, 1.0] {
        let z = zs * (w + 2.5);
        let mut t = prism(
            &rect(v2(x + side * 3.0, z), 4.0, 2.5),
            foot,
            road + 18.0,
            0.15,
        );
        for k in 0..4 {
            let y = road + 18.0 + k as f64 * 2.2;
            join(
                &mut t,
                &prism(
                    &rect(
                        v2(x + side * 3.0, z),
                        3.4 - k as f64 * 0.7,
                        2.0 - k as f64 * 0.4,
                    ),
                    y,
                    y + 2.2,
                    0.1,
                ),
            );
        }
        once(m, t, Stuff::Concrete, tint::PLAIN, true);
    }
    // anchorage: a mass of concrete the cables run into, stepped at the top
    let a = s.anchor_point();
    let [len, wid, high] = s.anchorage;
    let cx = side * (a.x + len * 0.25);
    let mut block = prism(
        &rect(v2(cx, 0.0), len * 0.5, wid * 0.5),
        road - 45.0,
        a.y + high * 0.45,
        0.3,
    );
    for k in 0..3 {
        let y = a.y + high * 0.45 + k as f64 * high * 0.18;
        join(
            &mut block,
            &prism(
                &rect(
                    v2(cx + side * k as f64 * 3.0, 0.0),
                    len * 0.5 - 3.0 - k as f64 * 4.0,
                    wid * 0.5 - 1.5 - k as f64 * 2.5,
                ),
                y,
                y + high * 0.18,
                0.15,
            ),
        );
    }
    once(m, block, Stuff::Concrete, tint::PLAIN, true);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iron_glass_landmarks::loose_contacts;
    use std::time::Instant;

    fn near(what: &str, got: f64, want: f64, share: f64) {
        assert!(
            (got / want - 1.0).abs() <= share,
            "{what}: {got:.2}, wanted {want:.2}"
        );
    }

    #[test]
    fn golden_gate_holds_to_published_numbers() {
        let t = Instant::now();
        let (m, f) = suspension_bridge(&golden_gate()).unwrap();
        println!(
            "golden gate: {} pieces, {} shapes, {} triangles, {} contacts, {:.2} s; {f:?}",
            m.pieces.len(),
            m.shapes.len(),
            m.triangles(0),
            m.contacts.len(),
            t.elapsed().as_secs_f64()
        );
        for s in &m.shapes {
            for l in &s.lods {
                assert!(l.mesh.indices.len() % 3 == 0);
                assert!(
                    l.mesh.vertices.iter().all(|v| v
                        .pos
                        .iter()
                        .chain(&v.normal)
                        .all(|x| x.is_finite()))
                );
            }
        }
        assert!(
            m.pieces
                .iter()
                .all(|p| p.m.iter().flatten().all(|x| x.is_finite()))
        );
        let loose = loose_contacts(&m, 0.6);
        for c in loose.iter().step_by(97).take(8) {
            println!(
                "loose {:?} {:?} / {:?} {:?}",
                m.shapes[m.pieces[c.a as usize].shape as usize].stuff,
                c.a,
                m.shapes[m.pieces[c.b as usize].shape as usize].stuff,
                c
            );
        }
        assert!(
            loose.is_empty(),
            "{} loose, first {:?}",
            loose.len(),
            loose.first()
        );
        // goldengate.org: suspension span 6,450 ft, towers 746 ft above water and 500 ft above
        // the roadway, 250 pairs of suspenders, clearance 220 ft, one cable 7,650 ft long
        near("suspended length", f.suspended_length, 6450.0 * FT, 0.001);
        near("tower above road", f.towers_above_road, 500.0 * FT, 0.001);
        near("clearance", f.clearance, 220.0 * FT, 0.04);
        near("suspender pairs", f.ropes as f64 / 4.0, 250.0, 0.04);
        near("cable length", f.cable_length / 2.0, 7650.0 * FT, 0.05);
        let (lo, hi) = m.bounds().unwrap();
        near("top", hi.y, 746.0 * FT, 0.002);
        assert!(lo.y < 0.0);
    }

    #[test]
    fn cable_meets_saddles_and_anchorages() {
        let s = golden_gate();
        let t = s.main_span * 0.5;
        assert!((s.cable_at(t) - s.saddle()).abs() < 1e-9);
        assert!((s.cable_at(-t) - s.saddle()).abs() < 1e-9);
        assert!((s.cable_at(0.0) - (s.saddle() - s.sag)).abs() < 1e-9);
        // the cable always stays above the road
        for i in 0..=400 {
            let x = -s.half() + 2.0 * s.half() * i as f64 / 400.0;
            assert!(
                s.cable_at(x) > s.road_at(x) + 0.5,
                "cable under the road at {x:.0}"
            );
        }
    }

    #[test]
    fn golden_gate_is_demolishable() {
        // towers in erection lifts, piers and anchorages in poured blocks: no lumps, all closed
        let l = crate::sf_fair_landmarks::SET
            .iter()
            .find(|l| l.id == "golden_gate_bridge")
            .unwrap();
        crate::demolish::demolishable(&l.build_solid().unwrap()).unwrap();
    }

    #[test]
    fn bad_specs_are_refused() {
        let mut s = golden_gate();
        s.sag = 1.0;
        assert!(suspension_bridge(&s).is_err());
        let mut s = golden_gate();
        s.roadway_at_tower = 500.0;
        assert!(suspension_bridge(&s).is_err());
    }
}

#[cfg(test)]
mod prism_tests {
    use super::*;

    #[test]
    fn prism_stays_in_its_box() {
        for o in [rect(v2(1000.0, 0.0), 30.0, 20.0), leg_plan(16.0, 10.0, 1.0)] {
            let m = prism(&o, -12.0, 60.0, 0.3);
            for v in &m.vertices {
                let p = DVec3::from(v.pos.map(f64::from));
                assert!(p.y >= -12.01 && p.y <= 60.01, "{p}");
                let inside = o
                    .iter()
                    .fold((f64::MAX, f64::MIN, f64::MAX, f64::MIN), |b, q| {
                        (b.0.min(q.x), b.1.max(q.x), b.2.min(q.y), b.3.max(q.y))
                    });
                assert!(
                    p.x >= inside.0 - 0.01
                        && p.x <= inside.1 + 0.01
                        && p.z >= inside.2 - 0.01
                        && p.z <= inside.3 + 0.01,
                    "{p} {inside:?}"
                );
            }
        }
    }
}

#[cfg(test)]
mod size_tests {
    use super::*;

    /// Every length of a spec times `k`.
    fn scaled(s: &SuspensionSpec, k: f64) -> SuspensionSpec {
        let mut t = s.clone();
        for v in [
            &mut t.main_span,
            &mut t.side_span,
            &mut t.cable_spacing,
            &mut t.cable_diameter,
            &mut t.sag,
            &mut t.tower_top,
            &mut t.pier_top,
            &mut t.roadway_at_tower,
            &mut t.crown,
            &mut t.fall,
            &mut t.hanger_pitch,
            &mut t.truss_depth,
            &mut t.roadway,
            &mut t.footway,
            &mut t.anchor_back,
            &mut t.tower.cell,
        ] {
            *v *= k;
        }
        t.anchorage = t.anchorage.map(|a| a * k);
        for st in &mut t.tower.stages {
            (st.top, st.across, st.along) = (st.top * k, st.across * k, st.along * k);
        }
        for st in &mut t.tower.struts {
            (st.bottom, st.top) = (st.bottom * k, st.top * k);
        }
        t
    }

    #[test]
    fn bridges_forty_percent_smaller_and_larger_still_build() {
        for k in [0.6, 1.4] {
            let (m, f) = suspension_bridge(&scaled(&golden_gate(), k)).unwrap();
            assert!(m.pieces.len() > 1000);
            assert!((f.suspended_length / (6450.0 * FT * k) - 1.0).abs() < 0.002);
        }
    }

    #[test]
    fn the_same_spec_gives_the_same_bridge() {
        let (a, _) = suspension_bridge(&golden_gate()).unwrap();
        let (b, _) = suspension_bridge(&golden_gate()).unwrap();
        assert_eq!(a.pieces, b.pieces);
        assert_eq!(a.contacts.len(), b.contacts.len());
    }
}
