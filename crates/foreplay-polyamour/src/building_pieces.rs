// SPDX-License-Identifier: MPL-2.0
//! Real pieces on roofs and walls (`foreplay-polyamour::building_pieces`).
//!
//! Licensed under `MPL-2.0`.
//!
//! [`cover_roof`] lays slates, plain tiles or shingles in courses on every sloped face of a
//! [`RoofSurface`] and caps its ridges and hips. [`lay_wall`] lays bricks in a bond, or lap
//! siding, over one wall with holes. Both return a [`PieceSet`]: a few small meshes with worn
//! edges and their detail levels, and one placement per piece. Whole pieces share a handful of
//! variants; a piece cut by a hip, an arch or a jamb gets its own mesh.
//!
//! Coordinates are `(x, y, up)` like the rest of the building code; [`PieceSet::y_up`] turns the
//! result over for a Y-up renderer. A piece mesh lies in its own XY plane with +Z out of the
//! wall or roof and is a closed solid, so that it has a weight and can fall.

use crate::building_mesh::triangulate_region;
use crate::building_openings::WallFrame;
use crate::building_roof::{RoofEdgeClass, RoofSurface};
use bevy_math::{DVec2, DVec3};
use std::collections::BTreeMap;

/// What a piece is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum PieceTag {
    Slate,
    PlainTile,
    Shingle,
    RidgeCap,
    HipCap,
    Brick,
    Voussoir,
    Siding,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PieceVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    /// Metres across the face of the piece.
    pub uv: [f32; 2],
    /// 1 on a worn edge, 0 in the middle of a face.
    pub edge: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PieceMesh {
    pub vertices: Vec<PieceVertex>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PieceLod {
    pub mesh: PieceMesh,
    /// Smallest size on screen, in pixels, at which this level is meant to be used.
    pub min_px: f32,
}

/// One mesh with its detail levels, finest first.
#[derive(Clone, Debug, PartialEq)]
pub struct PieceShape {
    pub lods: Vec<PieceLod>,
    pub tag: PieceTag,
}

/// One placed piece.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PieceInstance {
    /// Rows of the 3x4 matrix from piece to building; translation in column 3.
    pub m: [[f32; 4]; 3],
    pub shape: u32,
    pub seed: u32,
    /// Uniform in 0..1, for colour.
    pub rand: f32,
    pub tag: PieceTag,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PieceSet {
    pub shapes: Vec<PieceShape>,
    pub instances: Vec<PieceInstance>,
    /// Mortar behind bricks, boarding behind siding or slates, in building space.
    pub backing: PieceMesh,
    /// Roof faces too flat for pieces.
    pub bare_faces: Vec<usize>,
}

/// Why nothing could be laid, with what to change.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum PieceError {
    #[error("{0} must be a positive finite length; set it to a size in metres")]
    BadSize(&'static str),
    #[error("{0} has a point that is not a number; clean the input points first")]
    NotFinite(&'static str),
    #[error(
        "the wall frame is mirrored; swap the direction of `along` so that `inward` is to its left"
    )]
    MirroredFrame,
    #[error("the wall outline needs at least 3 points counter-clockwise seen from outside")]
    BadOutline,
    #[error(
        "about {0} pieces asked for, over the limit of {1}; use larger pieces or a smaller area"
    )]
    TooMany(usize, usize),
}

/// Most pieces one call may lay.
pub const MAX_PIECES: usize = 4_000_000;

/// Lower end of a slate or tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TailShape {
    Square,
    /// Half round, for fish-scale bands.
    Round,
    Point,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoofCoverKind {
    Slate,
    PlainTile,
    AsphaltShingle,
}

/// Sizes in metres.
#[derive(Clone, Debug, PartialEq)]
pub struct RoofCoverSpec {
    pub kind: RoofCoverKind,
    pub width: f64,
    pub length: f64,
    pub thickness: f64,
    /// Visible length of one course.
    pub gauge: f64,
    /// Space between neighbours in a course.
    pub gap: f64,
    /// Sideways shift of every second course as a share of the width.
    pub stagger: f64,
    /// How far the first course hangs over an eave or a break.
    pub eave_overhang: f64,
    pub rake_overhang: f64,
    /// Bare strip on each side of a valley.
    pub valley_gap: f64,
    /// Courses `from..to` with another tail.
    pub bands: Vec<(u32, u32, TailShape)>,
    /// Width of one wing of a ridge or hip cap; 0 leaves caps out.
    pub cap_wing: f64,
    pub cap_length: f64,
    /// Share of pieces that slid down a little.
    pub slipped: f64,
    /// Face number and convex hole outline on that face (chimneys, dormers).
    pub holes: Vec<(usize, Vec<DVec3>)>,
    /// Faces flatter than this stay bare.
    pub min_slope_deg: f64,
}

impl RoofCoverSpec {
    pub fn new(kind: RoofCoverKind) -> Self {
        let (width, length, thickness, gauge, gap) = match kind {
            RoofCoverKind::Slate => (0.255, 0.51, 0.007, 0.215, 0.003),
            RoofCoverKind::PlainTile => (0.165, 0.265, 0.012, 0.1, 0.002),
            RoofCoverKind::AsphaltShingle => (0.333, 0.305, 0.004, 0.143, 0.007),
        };
        Self {
            kind,
            width,
            length,
            thickness,
            gauge,
            gap,
            stagger: 0.5,
            eave_overhang: 0.045,
            rake_overhang: 0.03,
            valley_gap: 0.05,
            bands: Vec::new(),
            cap_wing: 0.13,
            cap_length: 0.45,
            slipped: 0.004,
            holes: Vec::new(),
            min_slope_deg: 9.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrickBond {
    Running,
    Flemish,
    English,
}

/// What spans an opening. Curved heads always get a ring of wedge bricks unless `None`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadCourse {
    None,
    Soldier,
    /// Wedge bricks leaning out from the middle.
    FlatArch,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WallCover {
    Brick {
        bond: BrickBond,
        length: f64,
        height: f64,
        depth: f64,
        joint: f64,
        /// Mortar face behind the brick face.
        recess: f64,
    },
    LapSiding {
        exposure: f64,
        lap: f64,
        thickness: f64,
        max_length: f64,
    },
}

/// How a wall ends. At a corner the two walls take turns in owning the corner brick: give one
/// `own_even: true` and the other `own_even: false`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WallEnd {
    Stop,
    Corner { own_even: bool },
}

#[derive(Clone, Debug, PartialEq)]
pub struct WallCoverSpec {
    pub cover: WallCover,
    pub heads: HeadCourse,
    /// Left and right end seen from outside.
    pub ends: [WallEnd; 2],
    /// Height of the underside of course 0. Courses count down below it as well.
    pub course_origin: f64,
    /// Scale of the small errors in tilt, depth and length; 1 is ordinary work.
    pub wobble: f64,
}

impl WallCoverSpec {
    /// Metric bricks, 215 x 65 x 102.5 mm with 10 mm joints.
    pub fn brick(bond: BrickBond) -> Self {
        Self {
            cover: WallCover::Brick {
                bond,
                length: 0.215,
                height: 0.065,
                depth: 0.1025,
                joint: 0.01,
                recess: 0.006,
            },
            heads: HeadCourse::FlatArch,
            ends: [WallEnd::Stop; 2],
            course_origin: 0.0,
            wobble: 1.0,
        }
    }

    pub fn lap_siding() -> Self {
        Self {
            cover: WallCover::LapSiding {
                exposure: 0.15,
                lap: 0.032,
                thickness: 0.014,
                max_length: 3.6,
            },
            ..Self::brick(BrickBond::Running)
        }
    }
}

// ---- random numbers ----

#[derive(Clone, Debug)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        let mut r = Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03);
        r.next();
        r
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Between -1 and 1, mostly near 0.
    fn s(&mut self) -> f64 {
        self.f() + self.f() - 1.0
    }
}

// ---- plane polygons, counter-clockwise ----

fn area(p: &[DVec2]) -> f64 {
    (0..p.len())
        .map(|i| p[i].perp_dot(p[(i + 1) % p.len()]))
        .sum::<f64>()
        * 0.5
}

/// Keeps the part of `p` to the left of the line from `a` to `b`.
fn clip_left(p: &[DVec2], a: DVec2, b: DVec2) -> Vec<DVec2> {
    let d = (b - a).normalize_or_zero();
    let side = |q: DVec2| d.perp_dot(q - a);
    let mut out: Vec<DVec2> = Vec::with_capacity(p.len() + 2);
    let mut push = |q: DVec2| {
        if out.last().is_none_or(|l| l.distance_squared(q) > 1e-14) {
            out.push(q);
        }
    };
    for i in 0..p.len() {
        let (q, r) = (p[i], p[(i + 1) % p.len()]);
        let (sq, sr) = (side(q), side(r));
        if sq >= 0.0 {
            push(q);
        }
        if (sq > 0.0 && sr < 0.0) || (sq < 0.0 && sr > 0.0) {
            push(q + (r - q) * (sq / (sq - sr)));
        }
    }
    while out.len() > 1 && out[0].distance_squared(out[out.len() - 1]) <= 1e-14 {
        out.pop();
    }
    if out.len() < 3 { Vec::new() } else { out }
}

/// `p` inside the convex outline `c`. `p` may be any simple outline.
fn clip_convex(p: &[DVec2], c: &[DVec2]) -> Vec<DVec2> {
    let mut q = p.to_vec();
    for i in 0..c.len() {
        if q.is_empty() {
            break;
        }
        q = clip_left(&q, c[i], c[(i + 1) % c.len()]);
    }
    q
}

/// `p` without the convex outline `hole`, in convex-cut parts.
fn subtract_convex(p: &[DVec2], hole: &[DVec2]) -> Vec<Vec<DVec2>> {
    if area(&clip_convex(p, hole)) < 1e-8 {
        return vec![p.to_vec()];
    }
    let mut rest = p.to_vec();
    let mut out = Vec::new();
    for i in 0..hole.len() {
        let (a, b) = (hole[i], hole[(i + 1) % hole.len()]);
        let part = clip_left(&rest, b, a);
        if area(&part) > 1e-6 {
            out.push(part);
        }
        rest = clip_left(&rest, a, b);
        if rest.is_empty() {
            break;
        }
    }
    out
}

/// `p` without the convex outline `hole`, keeping each remaining side in one part, as a mason cuts
/// a brick. Falls back to [`subtract_convex`] when `p` is not convex or the hole lies inside it.
fn notch(p: &[DVec2], hole: &[DVec2]) -> Vec<Vec<DVec2>> {
    let common = clip_convex(p, hole);
    if area(&common) < 1e-8 {
        return vec![p.to_vec()];
    }
    if !is_convex(p) || !is_convex(hole) {
        return subtract_convex(p, hole);
    }
    // walk round `p`; every stretch outside the hole closes along the edge of the hole
    let n = common.len();
    let on = |q: DVec2, c: &[DVec2]| {
        (0..c.len()).any(|i| {
            let (a, b) = (c[i], c[(i + 1) % c.len()]);
            let d = b - a;
            let t = ((q - a).dot(d) / d.length_squared().max(1e-18)).clamp(0.0, 1.0);
            q.distance(a + d * t) < 1e-7
        })
    };
    // edges of the common part that run inside `p` are the cut
    let cut: Vec<bool> = (0..n)
        .map(|i| !on((common[i] + common[(i + 1) % n]) * 0.5, p))
        .collect();
    if cut.iter().all(|c| *c) {
        return subtract_convex(p, hole);
    }
    let place = |q: DVec2| {
        (0..p.len())
            .map(|i| {
                let d = p[(i + 1) % p.len()] - p[i];
                let t = ((q - p[i]).dot(d) / d.length_squared().max(1e-18)).clamp(0.0, 1.0);
                (q.distance(p[i] + d * t), i as f64 + t)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(0.0, |x| x.1)
    };
    let mut out = Vec::new();
    for i in (0..n).filter(|&i| cut[i] && !cut[(i + n - 1) % n]) {
        let mut chain = vec![common[i]];
        let mut j = i;
        while cut[j] {
            j = (j + 1) % n;
            chain.push(common[j]);
        }
        // the cut runs from `chain[0]` to its end with the hole on its left
        let (from, to) = (place(chain[0]), place(chain[chain.len() - 1]));
        let len = p.len() as f64;
        let span = (to - from).rem_euclid(len);
        let mut part: Vec<DVec2> = chain.iter().rev().copied().collect();
        let mut k = from.floor() + 1.0;
        while k - from < span - 1e-9 {
            if k - from > 1e-9 {
                part.push(p[(k as usize) % p.len()]);
            }
            k += 1.0;
        }
        if area(&part) > 1e-6 {
            out.push(part);
        }
    }
    out
}

/// Moves edge `i` (from point `i`) outwards by `d[i]`.
fn move_edges(p: &[DVec2], d: &[f64]) -> Vec<DVec2> {
    let n = p.len();
    (0..n)
        .map(|i| {
            let h = (i + n - 1) % n;
            let na = -(p[i] - p[h]).normalize_or_zero().perp();
            let nb = -(p[(i + 1) % n] - p[i]).normalize_or_zero().perp();
            let c = na.perp_dot(nb);
            if c.abs() < 1e-3 {
                return p[i] + nb * d[i].max(d[h]);
            }
            p[i] + DVec2::new(d[h] * nb.y - d[i] * na.y, d[i] * na.x - d[h] * nb.x) / c
        })
        .collect()
}

fn rect(x0: f64, x1: f64, y0: f64, y1: f64) -> Vec<DVec2> {
    vec![
        DVec2::new(x0, y0),
        DVec2::new(x1, y0),
        DVec2::new(x1, y1),
        DVec2::new(x0, y1),
    ]
}

// ---- piece meshes ----

/// Edge wear of a piece.
#[derive(Clone, Copy, Debug)]
struct Wear {
    bevel: f64,
    /// Length of an edge segment in the finest level.
    segment: f64,
    /// How far edges are nibbled in.
    rough: f64,
    chips: u32,
    chip_size: f64,
    /// How far the middle of the face may stand out or lie back, as clay slumps in its mould.
    dish: f64,
}

impl PieceMesh {
    fn vert(&mut self, p: DVec3, n: DVec3, edge: f64) -> u32 {
        self.vertices.push(PieceVertex {
            pos: p.as_vec3().to_array(),
            normal: n.normalize_or(DVec3::Z).as_vec3().to_array(),
            uv: [p.x as f32, p.y as f32],
            edge: edge as f32,
        });
        (self.vertices.len() - 1) as u32
    }
    fn quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.indices.extend([a, b, c, a, c, d]);
    }
}

/// A flat piece `thick` deep over `poly`: sides, worn front edge and face. Level 0 has nibbled
/// edges and chips, 1 a plain bevel, 2 is a box.
fn slab(poly: &[DVec2], thick: f64, w: &Wear, seed: u64, level: u32) -> PieceMesh {
    let mut m = PieceMesh::default();
    let n = poly.len();
    // sharp cuts have no room for nibbled edges
    let blunt = (0..n).all(|i| {
        let (a, b, c) = (poly[i], poly[(i + 1) % n], poly[(i + 2) % n]);
        (b - a).normalize_or_zero().dot((c - b).normalize_or_zero()) > -0.12
    });
    let level = if level == 0 && !(blunt && is_convex(poly)) {
        1
    } else {
        level
    };
    let mut r = Rng::new(seed);
    // outline, with the outward normal and the piece corner each point belongs to
    let mut pts: Vec<(DVec2, DVec2)> = Vec::new();
    // narrow offcuts get less wear, so that opposite edges never meet
    let round: f64 = (0..n).map(|i| poly[i].distance(poly[(i + 1) % n])).sum();
    let room = 2.0 * area(poly).abs() / round.max(1e-9);
    let w = &Wear {
        rough: w.rough.min(room * 0.12),
        chip_size: w.chip_size.min(room * 0.6),
        ..*w
    };
    let bevel = w.bevel.min(room * 0.14).min(thick * 0.6);
    for i in 0..n {
        let (h, a, b) = (poly[(i + n - 1) % n], poly[i], poly[(i + 1) % n]);
        let na = -(a - h).normalize_or_zero().perp();
        let nb = -(b - a).normalize_or_zero().perp();
        pts.push((a, (na + nb).normalize_or(nb)));
        if level == 0 {
            let k = ((b - a).length() / w.segment).ceil().clamp(1.0, 24.0) as usize;
            for j in 1..k {
                pts.push((a + (b - a) * (j as f64 / k as f64), nb));
            }
        }
    }
    let mut drop = vec![0.0f64; pts.len()];
    let whole = pts.clone();
    if level == 0 {
        for (p, o) in &mut pts {
            *p -= *o * (w.rough * r.f() * r.f());
        }
        // a chip pulls the edge in and lowers it by the same amount
        for _ in 0..w.chips {
            let c = whole[(r.next() % whole.len() as u64) as usize].0;
            let rad = w.chip_size * (0.5 + r.f());
            for (i, (q, _)) in whole.iter().enumerate() {
                let t = 1.0 - q.distance(c) / rad;
                if t > 0.0 {
                    drop[i] = drop[i].max((thick * 0.35).min(rad * 0.26) * t);
                }
            }
        }
        for ((p, o), d) in pts.iter_mut().zip(&drop) {
            *p -= *o * *d;
        }
    }
    let k = pts.len();
    let mid = pts.iter().fold(DVec2::ZERO, |s, p| s + p.0) / k as f64;
    if level < 2 {
        let mut rows = [Vec::new(), Vec::new(), Vec::new()];
        for (i, (p, o)) in pts.iter().enumerate() {
            let b = bevel * if level == 0 { 0.7 + 0.8 * r.f() } else { 1.0 } + drop[i];
            let out = o.extend(0.0);
            rows[0].push(m.vert(p.extend(0.0), out, 0.3));
            rows[1].push(m.vert(p.extend(thick - b), out + DVec3::Z * 0.25, 1.0));
            // corners move in along both edges
            let inset = if level == 1 { b * 1.3 } else { b };
            rows[2].push(m.vert((*p - *o * inset).extend(thick), out * 0.2 + DVec3::Z, 0.85));
        }
        for i in 0..k {
            let j = (i + 1) % k;
            m.quad(rows[0][i], rows[0][j], rows[1][j], rows[1][i]);
            m.quad(rows[1][i], rows[1][j], rows[2][j], rows[2][i]);
        }
        if is_convex(poly) {
            let dish = (r.s() * w.dish).min(bevel * 0.5);
            // an even ring inside the worn one keeps the face flat and free of folds
            let deep = drop.iter().fold(0.0f64, |a, b| a.max(*b));
            let deep = (2.2 * deep + w.rough + 2.0 * bevel).min(room * 0.6);
            let ring: Vec<u32> = if level == 0 {
                (0..k)
                    .map(|i| {
                        let mut q = pts[i].0;
                        for e in 0..n {
                            let (a, b) = (poly[e], poly[(e + 1) % n]);
                            let inn = (b - a).normalize_or_zero().perp();
                            q += inn * (deep - (q - a).dot(inn)).max(0.0);
                        }
                        // clay is never quite flat: every corner sits and leans its own way
                        let lift = dish * 0.4 + r.s() * w.dish * 0.35;
                        let lean = pts[i].1 * (dish * 0.6 / deep.max(0.004));
                        m.vert(q.extend(thick + lift), lean.extend(1.0), 0.0)
                    })
                    .collect()
            } else {
                rows[2].clone()
            };
            let rise = if level == 0 { dish } else { 0.0 };
            let c = m.vert(mid.extend(thick + rise), DVec3::Z, 0.0);
            for i in 0..k {
                let j = (i + 1) % k;
                if level == 0 {
                    m.quad(rows[2][i], rows[2][j], ring[j], ring[i]);
                }
                m.indices.extend([ring[i], ring[j], c]);
            }
        } else {
            let front: Vec<DVec2> = rows[2]
                .iter()
                .map(|&i| {
                    DVec2::new(
                        f64::from(m.vertices[i as usize].pos[0]),
                        f64::from(m.vertices[i as usize].pos[1]),
                    )
                })
                .collect();
            for &i in &rows[2] {
                m.vertices[i as usize].edge = 0.4;
            }
            for t in triangulate_region(&[front]) {
                m.indices.extend(t.map(|i| rows[2][i as usize]));
            }
        }
    } else {
        for i in 0..k {
            let (a, b) = (pts[i].0, pts[(i + 1) % k].0);
            let o = -(b - a).normalize_or_zero().perp().extend(0.0);
            let q = [
                m.vert(a.extend(0.0), o, 0.3),
                m.vert(b.extend(0.0), o, 0.3),
                m.vert(b.extend(thick), o, 0.6),
                m.vert(a.extend(thick), o, 0.6),
            ];
            m.quad(q[0], q[1], q[2], q[3]);
        }
        let top: Vec<u32> = pts
            .iter()
            .map(|p| m.vert(p.0.extend(thick), DVec3::Z, 0.2))
            .collect();
        if is_convex(poly) {
            for i in 1..k - 1 {
                m.indices.extend([top[0], top[i], top[i + 1]]);
            }
        } else {
            for t in triangulate_region(&[poly.to_vec()]) {
                m.indices.extend(t.map(|i| top[i as usize]));
            }
        }
    }
    // the back, turned the other way round
    let under: Vec<DVec2> = pts.iter().map(|p| p.0).collect();
    let back: Vec<u32> = under
        .iter()
        .map(|p| m.vert(p.extend(0.0), -DVec3::Z, 0.0))
        .collect();
    if level > 0 && is_convex(&under) {
        for i in 1..k - 1 {
            m.indices.extend([back[0], back[i + 1], back[i]]);
        }
    } else {
        for t in triangulate_region(&[under]) {
            m.indices
                .extend([t[0], t[2], t[1]].map(|i| back[i as usize]));
        }
    }
    m
}

fn is_convex(p: &[DVec2]) -> bool {
    let n = p.len();
    (0..n).all(|i| {
        let (a, b, c) = (p[i], p[(i + 1) % n], p[(i + 2) % n]);
        (b - a).perp_dot(c - b) >= -1e-9
    })
}

fn slab_shape(
    poly: &[DVec2],
    thick: f64,
    w: &Wear,
    seed: u64,
    px: [f32; 2],
    tag: PieceTag,
) -> PieceShape {
    let lods = (0..3)
        .map(|l| PieceLod {
            mesh: slab(poly, thick, w, seed, l),
            min_px: [px[0], px[1], 0.0][l as usize],
        })
        .collect();
    PieceShape { lods, tag }
}

/// Bent cap over a ridge: two wings `wing` wide falling at `drop` radians and a round roll.
fn cap_shape(wing: f64, drop: f64, thick: f64, length: f64, tag: PieceTag) -> PieceShape {
    let roll = wing * 0.24;
    let profile = |steps: usize| -> Vec<(DVec2, DVec2)> {
        let (s, c) = drop.sin_cos();
        let mut p = Vec::new();
        // right wing, tip to roll
        let (dir, nor) = (DVec2::new(c, -s), DVec2::new(s, c));
        p.push((dir * wing, dir));
        p.push((dir * wing + nor * thick * 0.7, (dir + nor).normalize()));
        p.push((dir * (wing - thick * 0.4) + nor * thick, nor));
        p.push((dir * roll * 1.05 + nor * thick, nor));
        for i in 0..=steps {
            let a = -0.25 + (std::f64::consts::PI + 0.5) * i as f64 / steps as f64;
            let o = DVec2::new(a.cos(), a.sin());
            p.push((DVec2::Y * thick * 1.6 + o * roll, o));
        }
        let half: Vec<_> = p[..4].to_vec();
        p.extend(
            half.iter()
                .rev()
                .map(|(q, n)| (DVec2::new(-q.x, q.y), DVec2::new(-n.x, n.y))),
        );
        // the underside, back over the ridge
        p.push((
            -DVec2::X * c * wing - DVec2::Y * s * wing,
            DVec2::new(s, -c),
        ));
        p.push((DVec2::ZERO, -DVec2::Y));
        p.push((dir * wing, -nor));
        p
    };
    let mesh = |steps: usize| {
        let mut m = PieceMesh::default();
        let p = profile(steps);
        let mut rows: Vec<Vec<u32>> = Vec::new();
        for (y, end, k) in [(0.0, true, 0.96), (0.004, false, 1.0), (length, false, 1.0)] {
            rows.push(
                p.iter()
                    .map(|(q, n)| {
                        let n3 = DVec3::new(n.x, if end { -1.2 } else { 0.0 }, n.y);
                        let q = DVec3::new(q.x * k, y, q.y * k);
                        m.vert(q, n3, if end { 1.0 } else { 0.4 })
                    })
                    .collect(),
            );
        }
        for w in rows.windows(2) {
            for i in 0..p.len() - 1 {
                m.quad(w[0][i], w[1][i], w[1][i + 1], w[0][i + 1]);
            }
        }
        // close both ends
        let ring: Vec<DVec2> = p[..p.len() - 1].iter().map(|q| q.0).collect();
        for (y, k, face) in [(0.0, 0.96, -DVec3::Y), (length, 1.0, DVec3::Y)] {
            let end: Vec<u32> = ring
                .iter()
                .map(|q| m.vert(DVec3::new(q.x * k, y, q.y * k), face, 0.6))
                .collect();
            for t in triangulate_region(std::slice::from_ref(&ring)) {
                let t = t.map(|i| end[i as usize]);
                m.indices
                    .extend(if y > 0.0 { [t[0], t[2], t[1]] } else { t });
            }
        }
        m
    };
    let lods = vec![
        PieceLod {
            mesh: mesh(12),
            min_px: 30.0,
        },
        PieceLod {
            mesh: mesh(5),
            min_px: 0.0,
        },
    ];
    PieceShape { lods, tag }
}

/// Finds or makes shapes and collects placements.
struct Layer {
    set: PieceSet,
    cut: BTreeMap<(u8, Vec<(i32, i32)>), u32>,
    rng: Rng,
}

impl Layer {
    fn new(seed: u64) -> Self {
        Self {
            set: PieceSet::default(),
            cut: BTreeMap::new(),
            rng: Rng::new(seed),
        }
    }
    fn shape(&mut self, s: PieceShape) -> u32 {
        self.set.shapes.push(s);
        (self.set.shapes.len() - 1) as u32
    }
    /// Shape for a cut outline; the same cut (to half a millimetre) is made once.
    fn cut_shape(
        &mut self,
        poly: &[DVec2],
        thick: f64,
        w: &Wear,
        px: [f32; 2],
        tag: PieceTag,
    ) -> u32 {
        // corners a few millimetres apart are one corner
        let mut clean: Vec<DVec2> = Vec::with_capacity(poly.len());
        for p in poly {
            if clean.last().is_none_or(|q| q.distance(*p) > 0.004) {
                clean.push(*p);
            }
        }
        while clean.len() > 3 && clean[0].distance(clean[clean.len() - 1]) <= 0.004 {
            clean.pop();
        }
        let poly: &[DVec2] = if clean.len() >= 3 { &clean } else { poly };
        let key: Vec<(i32, i32)> = poly
            .iter()
            .map(|p| ((p.x * 2000.0).round() as i32, (p.y * 2000.0).round() as i32))
            .collect();
        if let Some(&i) = self.cut.get(&(tag as u8, key.clone())) {
            return i;
        }
        let seed = self.rng.next();
        let i = self.shape(slab_shape(poly, thick, w, seed, px, tag));
        self.cut.insert((tag as u8, key), i);
        i
    }
    fn place(&mut self, shape: u32, at: DVec3, x: DVec3, y: DVec3, z: DVec3, tag: PieceTag) {
        let row = |k: usize| [x[k] as f32, y[k] as f32, z[k] as f32, at[k] as f32];
        let seed = self.rng.next() as u32;
        let rand = self.rng.f() as f32;
        self.set.instances.push(PieceInstance {
            m: [row(0), row(1), row(2)],
            shape,
            seed,
            rand,
            tag,
        });
    }
}

/// The oriented box round one placed piece, for physics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PieceBox {
    pub center: DVec3,
    /// Unit axes: along the course, up the piece and out of the wall or roof; right-handed.
    pub axes: [DVec3; 3],
    pub half: DVec3,
    pub tag: PieceTag,
    /// Index into [`PieceSet::instances`].
    pub instance: u32,
}

impl PieceSet {
    /// One oriented box per placed piece, in the order of the placements. The box of a cut piece
    /// is the box round its outline.
    pub fn boxes(&self) -> Vec<PieceBox> {
        let bounds: Vec<(DVec3, DVec3)> = self
            .shapes
            .iter()
            .map(|s| {
                let points = s.lods.first().map_or(&[][..], |l| &l.mesh.vertices);
                points.iter().fold((DVec3::MAX, DVec3::MIN), |(lo, hi), v| {
                    let p = DVec3::from(v.pos.map(f64::from));
                    (lo.min(p), hi.max(p))
                })
            })
            .collect();
        self.instances
            .iter()
            .enumerate()
            .map(|(k, i)| {
                let col = |c: usize| DVec3::from([0, 1, 2].map(|r| f64::from(i.m[r][c])));
                let (lo, hi) = bounds[i.shape as usize];
                let (mid, half) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
                let (x, y, z) = (col(0), col(1), col(2));
                let ux = x.normalize_or_zero();
                let uz = (z - ux * z.dot(ux)).normalize_or_zero();
                PieceBox {
                    center: col(3) + x * mid.x + y * mid.y + z * mid.z,
                    axes: [ux, uz.cross(ux), uz],
                    half: half * DVec3::new(x.length(), y.length(), z.length()),
                    tag: i.tag,
                    instance: k as u32,
                }
            })
            .collect()
    }

    /// Triangles of all placed pieces at one detail level (or the last one a shape has).
    pub fn triangles(&self, level: usize) -> usize {
        self.instances
            .iter()
            .map(|i| {
                let l = &self.shapes[i.shape as usize].lods;
                l[level.min(l.len() - 1)].mesh.indices.len() / 3
            })
            .sum::<usize>()
            + self.backing.indices.len() / 3
    }

    /// Turns `(x, y, up)` into `(x, up, -y)`.
    #[must_use]
    pub fn y_up(mut self) -> Self {
        for i in &mut self.instances {
            let [x, y, z] = i.m;
            i.m = [x, z, y.map(|v| -v)];
        }
        for v in &mut self.backing.vertices {
            let turn = |p: [f32; 3]| [p[0], p[2], -p[1]];
            v.pos = turn(v.pos);
            v.normal = turn(v.normal);
        }
        self
    }
}

fn check(name: &'static str, v: f64) -> Result<(), PieceError> {
    if v.is_finite() && v > 1e-4 {
        Ok(())
    } else {
        Err(PieceError::BadSize(name))
    }
}

fn tail_outline(w: f64, l: f64, tail: TailShape) -> Vec<DVec2> {
    let h = w * 0.5;
    let mut p = match tail {
        TailShape::Square => vec![DVec2::new(-h, 0.0), DVec2::new(h, 0.0)],
        TailShape::Point => vec![DVec2::new(-h, h * 0.7), DVec2::ZERO, DVec2::new(h, h * 0.7)],
        TailShape::Round => (0..=10)
            .map(|i| {
                let a = std::f64::consts::PI * (1.0 + f64::from(i) / 10.0);
                DVec2::new(h * a.cos(), h * 0.92 * (1.0 + a.sin()))
            })
            .collect(),
    };
    p.push(DVec2::new(h, l));
    p.push(DVec2::new(-h, l));
    p
}

/// Lays courses on every roof face steeper than `min_slope_deg` and caps ridges, hips and breaks.
pub fn cover_roof(
    roof: &RoofSurface,
    spec: &RoofCoverSpec,
    seed: u64,
) -> Result<PieceSet, PieceError> {
    for (n, v) in [
        ("width", spec.width),
        ("length", spec.length),
        ("thickness", spec.thickness),
        ("gauge", spec.gauge),
        ("cap_length", spec.cap_length),
    ] {
        check(n, v)?;
    }
    if roof.points.iter().any(|p| !p.is_finite()) {
        return Err(PieceError::NotFinite("the roof"));
    }
    let (w, len, t) = (spec.width, spec.length.max(spec.gauge), spec.thickness);
    let total: f64 = (0..roof.faces.len())
        .map(|f| {
            let r = &roof.faces[f].ring;
            let o = roof.points[r[0] as usize];
            r[1..]
                .windows(2)
                .map(|e| (roof.points[e[0] as usize] - o).cross(roof.points[e[1] as usize] - o))
                .fold(DVec3::ZERO, |a, b| a + b)
                .length()
                * 0.5
        })
        .sum();
    let want = (total / (w * spec.gauge)) as usize;
    if want > MAX_PIECES {
        return Err(PieceError::TooMany(want, MAX_PIECES));
    }
    let (tag, wear) = match spec.kind {
        RoofCoverKind::Slate => (
            PieceTag::Slate,
            Wear {
                bevel: 0.0025,
                segment: 0.022,
                rough: 0.005,
                chips: 2,
                chip_size: 0.016,
                dish: 0.0,
            },
        ),
        RoofCoverKind::PlainTile => (
            PieceTag::PlainTile,
            Wear {
                bevel: 0.003,
                segment: 0.03,
                rough: 0.0015,
                chips: 1,
                chip_size: 0.009,
                dish: 0.0,
            },
        ),
        RoofCoverKind::AsphaltShingle => (
            PieceTag::Shingle,
            Wear {
                bevel: 0.0015,
                segment: 0.05,
                rough: 0.0015,
                chips: 0,
                chip_size: 0.0,
                dish: 0.0,
            },
        ),
    };
    let px = [70.0, 20.0];
    let mut l = Layer::new(seed);
    // whole pieces: a few variants per tail, one in seven with a corner gone
    let mut variants: Vec<(TailShape, Vec<u32>)> = Vec::new();
    let mut tails = vec![TailShape::Square];
    tails.extend(spec.bands.iter().map(|b| b.2));
    for tail in tails {
        if variants.iter().any(|v| v.0 == tail) {
            continue;
        }
        let poly = tail_outline(w - spec.gap, len, tail);
        let ids = (0..7)
            .map(|i| {
                let mut p = poly.clone();
                if i == 6 && tail == TailShape::Square && spec.kind == RoofCoverKind::Slate {
                    p = clip_left(
                        &p,
                        DVec2::new(-w * 0.5, w * 0.16),
                        DVec2::new(-w * 0.27, 0.0),
                    );
                }
                let s = l.rng.next();
                let shape = slab_shape(
                    &p,
                    t,
                    &Wear {
                        chips: if i % 2 == 0 { wear.chips } else { 0 },
                        ..wear
                    },
                    s,
                    px,
                    tag,
                );
                l.shape(shape)
            })
            .collect();
        variants.push((tail, ids));
    }
    let edges = roof.classed_edges();
    let class_of = |a: u32, b: u32| {
        edges
            .iter()
            .find(|e| (e.a, e.b) == (a, b) || (e.b, e.a) == (a, b))
            .map(|e| e.class)
    };
    // each piece rests on the two courses below it
    let lift = t * len / spec.gauge * 1.12 + 0.0005;
    let tilt = (lift / len).atan();
    for (f, face) in roof.faces.iter().enumerate() {
        let n = roof.normal(f);
        if face.ring.len() < 3 {
            continue;
        }
        // boarding under everything, open at the holes
        let up = (DVec3::Z - n * n.z).try_normalize().unwrap_or(DVec3::Y);
        let side = up.cross(n);
        let o = roof.points[face.ring[0] as usize];
        let flat = |p: DVec3| DVec2::new((p - o).dot(side), (p - o).dot(up));
        let holes: Vec<Vec<DVec2>> = spec
            .holes
            .iter()
            .filter(|h| h.0 == f && h.1.len() >= 3)
            .map(|h| {
                let mut p: Vec<DVec2> = h.1.iter().map(|q| flat(*q)).collect();
                if area(&p) < 0.0 {
                    p.reverse();
                }
                p
            })
            .collect();
        let ring: Vec<DVec2> = face
            .ring
            .iter()
            .map(|&i| flat(roof.points[i as usize]))
            .collect();
        let mut parts = vec![ring.clone()];
        for h in &holes {
            parts = parts.iter().flat_map(|p| subtract_convex(p, h)).collect();
        }
        for p in parts.iter().filter(|p| p.len() >= 3) {
            let base = l.set.backing.vertices.len() as u32;
            for q in p {
                l.set
                    .backing
                    .vert(o + side * q.x + up * q.y - n * 0.004, n, 0.0);
            }
            for t in triangulate_region(std::slice::from_ref(p)) {
                l.set.backing.indices.extend(t.map(|i| base + i));
            }
        }
        if n.z > spec.min_slope_deg.to_radians().cos() {
            l.set.bare_faces.push(f);
            continue;
        }
        let k = ring.len();
        let low = ring.iter().fold(f64::MAX, |m, p| m.min(p.y));
        let d: Vec<f64> = (0..k)
            .map(|i| match class_of(face.ring[i], face.ring[(i + 1) % k]) {
                Some(RoofEdgeClass::Eave) => spec.eave_overhang,
                Some(RoofEdgeClass::Break) if (ring[i].y - low).abs() < 1e-6 => spec.eave_overhang,
                Some(RoofEdgeClass::Rake) => spec.rake_overhang,
                Some(RoofEdgeClass::Valley) => -spec.valley_gap,
                Some(_) => -0.002,
                None => 0.0,
            })
            .collect();
        let ring = move_edges(&ring, &d);
        let (mut lo, mut hi) = (DVec2::MAX, DVec2::MIN);
        for p in &ring {
            (lo, hi) = (lo.min(*p), hi.max(*p));
        }
        let phase = l.rng.f() * w;
        let courses = ((hi.y - lo.y) / spec.gauge).ceil() as i64;
        // course -1 is the short one under the first
        for c in -1..courses {
            let y0 = lo.y + c.max(0) as f64 * spec.gauge;
            let plen = if c < 0 { len - spec.gauge } else { len };
            let tail = spec
                .bands
                .iter()
                .find(|b| c >= i64::from(b.0) && c < i64::from(b.1))
                .map_or(TailShape::Square, |b| b.2);
            let ids = variants
                .iter()
                .find(|v| v.0 == tail)
                .map_or_else(Vec::new, |v| v.1.clone());
            let shift = if c.rem_euclid(2) == 1 {
                spec.stagger * w
            } else {
                0.0
            } - phase;
            let first = ((lo.x - shift) / w).floor() as i64;
            let last = ((hi.x - shift) / w).ceil() as i64;
            for i in first..last {
                let xc = shift + (i as f64 + 0.5) * w;
                let here = DVec2::new(xc, y0);
                let whole: Vec<DVec2> = tail_outline(
                    w - spec.gap,
                    plen,
                    if c < 0 { TailShape::Square } else { tail },
                )
                .iter()
                .map(|p| *p + here)
                .collect();
                let mut parts = vec![clip_convex(&ring, &whole)];
                for h in &holes {
                    parts = parts.iter().flat_map(|p| subtract_convex(p, h)).collect();
                }
                let full = area(&whole);
                for p in parts {
                    let a = area(&p);
                    if p.len() < 3 || a < full * 0.02 {
                        continue;
                    }
                    let is_whole = a > full * 0.9995 && c >= 0;
                    let r = &mut l.rng;
                    let mut spin = r.s() * 0.006;
                    let mut slide = r.s() * 0.003;
                    let lean = r.s() * 0.0022 + tilt;
                    let roll = r.s() * 0.004;
                    let sx = 1.0 + r.s() * 0.004;
                    if is_whole && r.f() < spec.slipped && c > 0 {
                        slide = -0.02 - 0.05 * r.f();
                        spin = r.s() * 0.06;
                    }
                    if !is_whole {
                        spin *= 0.2;
                    }
                    let shape = if is_whole {
                        // the broken corner is rare
                        let q = r.f();
                        ids[if q < 0.02 { 6 } else { (r.next() % 6) as usize }]
                    } else {
                        let local: Vec<DVec2> = p.iter().map(|q| *q - here).collect();
                        l.cut_shape(&local, t, &Wear { chips: 0, ..wear }, px, tag)
                    };
                    let (cs, sn) = (spin.cos(), spin.sin());
                    let x = side * cs + up * sn + n * roll;
                    let y = up * cs - side * sn;
                    let y = (y - n * lean).normalize_or_zero();
                    let z = x.cross(y).normalize_or_zero();
                    let x = y.cross(z);
                    let h = if c < 0 {
                        lift - t * 1.1
                    } else {
                        lift + l.rng.f() * 0.0008
                    };
                    let at = o + side * xc + up * (y0 + slide) + n * h;
                    l.place(shape, at, x * sx, y, z, tag);
                }
            }
        }
    }
    if spec.cap_wing > 1e-3 {
        for e in &edges {
            let Some(g) = e.right else { continue };
            let tag = match e.class {
                RoofEdgeClass::Ridge | RoofEdgeClass::Break => PieceTag::RidgeCap,
                RoofEdgeClass::Hip => PieceTag::HipCap,
                _ => continue,
            };
            let (nf, ng) = (roof.normal(e.left), roof.normal(g));
            let (mut a, mut b) = (roof.points[e.a as usize], roof.points[e.b as usize]);
            if a.z > b.z {
                std::mem::swap(&mut a, &mut b);
            }
            let span = b.distance(a);
            let dir = (b - a).normalize_or_zero();
            let out = (nf + ng).normalize_or(DVec3::Z);
            let drop = nf.dot(ng).clamp(-1.0, 1.0).acos() * 0.5;
            let count = (span / (spec.cap_length - 0.06).max(0.05)).ceil().max(1.0);
            let step = span / count;
            let ct = 0.011;
            let shape = l.shape(cap_shape(spec.cap_wing, drop, ct, step + 0.06, tag));
            let raise = (lift + t) / drop.cos().max(0.5);
            for i in 0..count as usize {
                let lean = ct * 1.6 / step + l.rng.s() * 0.004;
                let y = (dir - out * lean + out.cross(dir) * l.rng.s() * 0.004).normalize_or_zero();
                let x = y.cross(out).normalize_or_zero();
                let z = x.cross(y);
                let at = a + dir * (i as f64 * step - 0.03) + out * (raise + ct * 1.3);
                l.place(shape, at, x, y, z, tag);
            }
        }
    }
    Ok(l.set)
}

// ---- walls ----

/// Part of a convex outline between two heights: its width, and whether it is a plain box there.
fn slab_span(p: &[DVec2], z0: f64, z1: f64) -> Option<(f64, f64, bool)> {
    let q = clip_left(p, DVec2::new(0.0, z0), DVec2::new(1.0, z0));
    let q = if q.is_empty() {
        q
    } else {
        clip_left(&q, DVec2::new(1.0, z1), DVec2::new(0.0, z1))
    };
    let a = area(&q);
    if q.is_empty() || a < 1e-7 {
        return None;
    }
    let (lo, hi) = q
        .iter()
        .fold((f64::MAX, f64::MIN), |m, p| (m.0.min(p.x), m.1.max(p.x)));
    Some((lo, hi, a > (hi - lo) * (z1 - z0) - 1e-6))
}

/// Wedge or upright bricks over an opening and the outline they fill, joints included.
fn head_bricks(
    o: &[DVec2],
    head: HeadCourse,
    length: f64,
    height: f64,
    joint: f64,
) -> Option<(Vec<Vec<DVec2>>, Vec<DVec2>)> {
    if head == HeadCourse::None || o.len() < 4 {
        return None;
    }
    // top of the outline from right to left
    let arc = &o[2..];
    let bottom: Vec<DVec2> = arc.to_vec();
    let straight = arc.len() == 2;
    let run: Vec<f64> = std::iter::once(0.0)
        .chain(arc.windows(2).scan(0.0, |s, w| {
            *s += w[0].distance(w[1]);
            Some(*s)
        }))
        .collect();
    let total = *run.last()?;
    if total < height {
        return None;
    }
    let splay = if head == HeadCourse::FlatArch {
        length * 0.36
    } else {
        0.0
    };
    let at = |s: f64| -> (DVec2, DVec2) {
        let i = run.partition_point(|r| *r < s).clamp(1, run.len() - 1);
        let k = ((s - run[i - 1]) / (run[i] - run[i - 1]).max(1e-12)).clamp(0.0, 1.0);
        let p = bottom[i - 1].lerp(bottom[i], k);
        if straight {
            let x = 1.0 - 2.0 * s / total;
            return (p, DVec2::new(x * splay, length));
        }
        // outward direction, blended between corner directions
        let nor = |j: usize| {
            let a = if j == 0 {
                bottom[1] - bottom[0]
            } else {
                bottom[j] - bottom[j - 1]
            };
            let b = if j + 1 == bottom.len() {
                bottom[j] - bottom[j - 1]
            } else {
                bottom[j + 1] - bottom[j]
            };
            -(a.normalize_or_zero() + b.normalize_or_zero())
                .perp()
                .normalize_or_zero()
        };
        (p, nor(i - 1).lerp(nor(i), k).normalize_or_zero() * length)
    };
    let n = ((total / (height + joint)).round() as usize).max(3) | 1;
    let half = joint * 0.5;
    let bricks = (0..n)
        .map(|i| {
            let (s0, s1) = (
                total * i as f64 / n as f64,
                total * (i + 1) as f64 / n as f64,
            );
            let ((p0, d0), (p1, d1)) = (at(s0), at(s1));
            let e0 = (p1 - p0).normalize_or_zero() * half;
            let e1 = (p1 + d1 - p0 - d0).normalize_or_zero() * half;
            vec![p0 + e0, p0 + d0 + e1, p1 + d1 - e1, p1 - e0]
        })
        .collect();
    let m = if straight { 1 } else { 16 };
    let mut fill = vec![arc[arc.len() - 1], arc[0]];
    for i in 0..=m {
        let (p, d) = at(total * f64::from(i) / f64::from(m));
        fill.push(p + d + d.normalize_or_zero() * joint);
    }
    // side joints
    let d: Vec<f64> = (0..fill.len())
        .map(|i| {
            if i == 1 || i == fill.len() - 1 {
                joint
            } else {
                0.0
            }
        })
        .collect();
    Some((bricks, move_edges(&fill, &d)))
}

/// Brick run of one course from the left end: (length kind, start). `own` courses start with a
/// whole brick, the others with the end of a brick from round the corner and a closer.
fn bond_course(
    bond: BrickBond,
    own: bool,
    x0: f64,
    x1: f64,
    length: f64,
    half: f64,
    joint: f64,
) -> Vec<(f64, f64)> {
    let closer = (length - half - joint - joint) * 0.5;
    let mut out = Vec::new();
    let mut x = x0;
    let mut i = 0usize;
    while x < x1 {
        let l = match (bond, own, i) {
            (BrickBond::Running, true, _) => length,
            (BrickBond::Running, false, 0) => half,
            (BrickBond::Running, false, _) => length,
            (BrickBond::English, true, _) => length,
            (_, false, 0) => half,
            (_, false, 1) => closer,
            (BrickBond::English, false, _) => half,
            (BrickBond::Flemish, _, i) => {
                if i % 2 == 0 {
                    length
                } else {
                    half
                }
            }
        };
        out.push((x, x + l));
        x += l + joint;
        i += 1;
    }
    out
}

/// Lays bricks or boards over a wall. `outline` and the convex `openings` are counter-clockwise
/// in (along, up); openings from [`crate::building_openings::opening_outline`] get brick heads.
/// Bricks end flush with the wall face; siding stands on it.
pub fn lay_wall(
    frame: &WallFrame,
    outline: &[DVec2],
    openings: &[Vec<DVec2>],
    spec: &WallCoverSpec,
    seed: u64,
) -> Result<PieceSet, PieceError> {
    if outline.len() < 3 || outline.iter().any(|p| !p.is_finite()) || area(outline) < 1e-6 {
        return Err(PieceError::BadOutline);
    }
    if openings.iter().flatten().any(|p| !p.is_finite()) || !frame.origin.is_finite() {
        return Err(PieceError::NotFinite("an opening or the wall frame"));
    }
    if frame.along.perp_dot(frame.inward) <= 0.0 {
        return Err(PieceError::MirroredFrame);
    }
    let (mut lo, mut hi) = (DVec2::MAX, DVec2::MIN);
    for p in outline {
        (lo, hi) = (lo.min(*p), hi.max(*p));
    }
    let along = frame.along.normalize_or_zero().extend(0.0);
    let out = -frame.inward.normalize_or_zero().extend(0.0);
    let convex_wall = is_convex(outline);
    let mut holes: Vec<Vec<DVec2>> = openings.iter().filter(|o| o.len() >= 3).cloned().collect();
    let mut l = Layer::new(seed);
    let wob = spec.wobble;
    let (step, piece_h) = match spec.cover {
        WallCover::Brick {
            length,
            height,
            depth,
            joint,
            ..
        } => {
            check("brick length", length)?;
            check("brick height", height)?;
            check("brick depth", depth)?;
            check("joint", joint)?;
            (height + joint, height)
        }
        WallCover::LapSiding {
            exposure,
            lap,
            thickness,
            max_length,
        } => {
            check("exposure", exposure)?;
            check("thickness", thickness)?;
            check("max_length", max_length)?;
            (exposure, exposure + lap.max(0.0))
        }
    };
    let typical = match spec.cover {
        WallCover::Brick { length, joint, .. } => length + joint,
        WallCover::LapSiding { max_length, .. } => max_length,
    };
    let want = (area(outline) / (step * typical)) as usize;
    if want > MAX_PIECES || (hi.y - lo.y) / step > 1e6 {
        return Err(PieceError::TooMany(want, MAX_PIECES));
    }
    let px = [60.0f32, 11.0];
    // whole bricks by length, or boards
    let mut stock: Vec<(f64, Vec<u32>)> = Vec::new();
    let wear;
    match spec.cover {
        WallCover::Brick {
            length,
            height,
            depth,
            joint,
            ..
        } => {
            // beyond ordinary work the bricks themselves are hand-moulded: rounder and less true
            let soft = (wob - 1.0).clamp(0.0, 3.0);
            wear = Wear {
                bevel: (height * 0.05).min(0.006) * (1.0 + 0.32 * soft),
                segment: height * 0.36,
                rough: height * 0.026 * (1.0 + 0.45 * soft),
                chips: 2,
                chip_size: height * 0.2 * (1.0 + 0.25 * soft),
                dish: 0.0009 * soft,
            };
            let half = (length - joint) * 0.5;
            for (len, n) in [
                (length, 10u32),
                (half, 6),
                ((length - half - 2.0 * joint) * 0.5, 4),
            ] {
                let ids = (0..n)
                    .map(|i| {
                        let s = l.rng.next();
                        let wear = Wear {
                            chips: i % 4,
                            ..wear
                        };
                        let poly = rect(-len * 0.5, len * 0.5, -height * 0.5, height * 0.5);
                        l.shape(slab_shape(&poly, depth, &wear, s, px, PieceTag::Brick))
                    })
                    .collect();
                stock.push((len, ids));
            }
            for o in openings {
                if let Some((bricks, fill)) = head_bricks(o, spec.heads, length, height, joint) {
                    for b in bricks {
                        let c = b.iter().fold(DVec2::ZERO, |s, p| s + *p) / b.len() as f64;
                        let mut p: Vec<DVec2> = b.iter().map(|q| *q - c).collect();
                        if area(&p) < 0.0 {
                            p.reverse();
                        }
                        let shape = l.cut_shape(
                            &p,
                            depth,
                            &Wear {
                                chips: 0,
                                rough: wear.rough * 0.4,
                                ..wear
                            },
                            px,
                            PieceTag::Voussoir,
                        );
                        let at = frame.at(c.x, c.y, depth - 0.002 + l.rng.s() * 0.0008 * wob);
                        l.place(shape, at, along, DVec3::Z, out, PieceTag::Voussoir);
                    }
                    holes.push(fill);
                }
            }
        }
        WallCover::LapSiding {
            thickness,
            max_length,
            ..
        } => {
            wear = Wear {
                bevel: 0.003,
                segment: max_length / 12.0,
                rough: 0.001,
                chips: 0,
                chip_size: 0.0,
                dish: 0.0,
            };
            let ids = (0..6)
                .map(|_| {
                    let s = l.rng.next();
                    let poly = rect(-max_length * 0.5, max_length * 0.5, 0.0, piece_h);
                    l.shape(slab_shape(&poly, thickness, &wear, s, px, PieceTag::Siding))
                })
                .collect();
            stock.push((max_length, ids));
        }
    }
    let k0 = ((lo.y - spec.course_origin) / step).floor() as i64;
    let k1 = ((hi.y - spec.course_origin) / step).ceil() as i64;
    for k in k0..k1 {
        let z0 = spec.course_origin + k as f64 * step;
        let z1 = z0
            + if matches!(spec.cover, WallCover::Brick { .. }) {
                piece_h
            } else {
                step
            };
        let (mut a, mut b, mut whole_height) = (lo.x, hi.x, false);
        if convex_wall {
            let Some((sa, sb, boxy)) = slab_span(outline, z0, z1) else {
                continue;
            };
            (a, b, whole_height) = (sa, sb, boxy);
        }
        // free runs, and the holes that need a real cut
        let mut runs = vec![(a, b, false, false)];
        let mut cuts: Vec<&Vec<DVec2>> = Vec::new();
        for h in &holes {
            let Some((ha, hb, boxy)) = slab_span(h, z0, z0 + piece_h) else {
                continue;
            };
            if boxy {
                runs = runs
                    .iter()
                    .flat_map(|&(x, y, l, r)| {
                        [
                            (x, y.min(ha), l, r || ha < y),
                            (x.max(hb), y, l || hb > x, r),
                        ]
                    })
                    .filter(|r| r.1 - r.0 > 0.004)
                    .collect();
            } else {
                cuts.push(h);
            }
        }
        let even = k.rem_euclid(2) == 0;
        let mut pieces: Vec<(f64, f64)> = Vec::new();
        match spec.cover {
            WallCover::Brick {
                bond,
                length,
                depth,
                joint,
                ..
            } => {
                let owns = |e: WallEnd| match e {
                    WallEnd::Stop => even,
                    WallEnd::Corner { own_even } => even == own_even,
                };
                let half = (length - joint) * 0.5;
                let course = bond_course(bond, owns(spec.ends[0]), lo.x, hi.x, length, half, joint);
                // the neighbour's brick stands at a corner this wall does not own
                let room = |e: WallEnd| {
                    if matches!(e, WallEnd::Corner { .. }) && !owns(e) {
                        depth + joint
                    } else {
                        0.0
                    }
                };
                let (ca, cb) = (lo.x + room(spec.ends[0]), hi.x - room(spec.ends[1]));
                let least = 0.2 * length;
                for &(ra, rb, _, _) in &runs {
                    let (ra, rb) = (ra.max(ca), rb.min(cb));
                    let mut p: Vec<(f64, f64)> = course
                        .iter()
                        .map(|c| (c.0.max(ra), c.1.min(rb)))
                        .filter(|c| c.1 - c.0 > 0.0)
                        .collect();
                    if let (Some(f), Some(e)) = (p.first_mut(), rb.is_finite().then_some(rb)) {
                        if f.0 - ra < joint * 1.01 {
                            f.0 = ra;
                        }
                        if let Some(e2) = p.last_mut() {
                            if e - e2.1 < joint * 1.01 {
                                e2.1 = e;
                            }
                        }
                    }
                    // no slivers: share the length with the neighbour
                    for end in 0..2 {
                        if end == 1 {
                            p.reverse();
                        }
                        if p.len() > 1 && p[0].1 - p[0].0 < least {
                            let (x0, x1) = (p[0].0.min(p[1].0), p[0].1.max(p[1].1));
                            if x1 - x0 <= length * 1.03 {
                                p[1] = (x0, x1);
                                p.remove(0);
                            } else {
                                let mid = (x0 + x1) * 0.5;
                                let (l, r) = ((x0, mid - joint * 0.5), (mid + joint * 0.5, x1));
                                (p[0], p[1]) = if end == 0 { (l, r) } else { (r, l) };
                            }
                        }
                    }
                    pieces.extend(p);
                }
            }
            WallCover::LapSiding { max_length, .. } => {
                for &(ra, rb, _, _) in &runs {
                    let mut x = ra;
                    let mut first = true;
                    while x < rb - 1e-6 {
                        let mut len = max_length
                            * if first {
                                0.3 + 0.7 * l.rng.f()
                            } else {
                                0.75 + 0.25 * l.rng.f()
                            };
                        first = false;
                        if rb - x - len < max_length * 0.12 {
                            len = if rb - x <= max_length {
                                rb - x
                            } else {
                                (rb - x) * 0.5
                            };
                        }
                        pieces.push((x, (x + len).min(rb)));
                        x += len + 0.0015;
                    }
                }
            }
        }
        for (x0, x1) in pieces {
            if x1 - x0 < 0.004 {
                continue;
            }
            let box_ = rect(x0, x1, z0, z0 + piece_h);
            let cut = cuts.iter().any(|h| area(&clip_convex(&box_, h)) > 1e-7);
            let mut parts = vec![box_.clone()];
            if !whole_height || (z0 + piece_h > hi.y) {
                parts = vec![clip_convex(outline, &box_)];
            }
            for h in cuts.iter().filter(|_| cut) {
                parts = parts
                    .iter()
                    .filter(|p| p.len() >= 3)
                    .flat_map(|p| notch(p, h))
                    .collect();
            }
            let full = area(&box_);
            for p in parts {
                let a = area(&p);
                // a mason fills splinters with mortar
                let round: f64 = (0..p.len())
                    .map(|i| p[i].distance(p[(i + 1) % p.len()]))
                    .sum();
                if p.len() < 3 || a < full * 0.03 || 2.0 * a / round.max(1e-9) < piece_h * 0.13 {
                    continue;
                }
                let is_box = a > full * 0.9995;
                let r = &mut l.rng;
                let (e, f, g) = (
                    r.s() * 0.007 * wob,
                    r.s() * 0.009 * wob,
                    r.s() * 0.004 * wob,
                );
                let len = x1 - x0;
                match spec.cover {
                    WallCover::Brick { height, depth, .. } => {
                        let push = (r.s() * 0.0014 + r.s().powi(3) * 0.002) * wob;
                        let c = DVec2::new((x0 + x1) * 0.5, z0 + height * 0.5);
                        let at = frame.at(c.x, c.y, depth - push);
                        let k = if is_box { 1.0 } else { 0.2 };
                        let z = (out + along * f * k * 0.5 + DVec3::Z * e * k).normalize_or_zero();
                        let x = (along + DVec3::Z * g * k - z * along.dot(z)).normalize_or_zero();
                        let y = z.cross(x);
                        if is_box {
                            let best = stock
                                .iter()
                                .min_by(|a, b| {
                                    (a.0 / len).ln().abs().total_cmp(&(b.0 / len).ln().abs())
                                })
                                .map(|s| (s.0, s.1[(r.next() % s.1.len() as u64) as usize]));
                            let Some((base, shape)) = best else { continue };
                            let sx = (len + r.s() * 0.002 * wob) / base;
                            let sy = 1.0 + r.s() * 0.02 * wob;
                            // half of them upside down, so variants repeat less
                            let flip = if r.next() & 1 == 0 { 1.0 } else { -1.0 };
                            l.place(shape, at, x * sx * flip, y * sy * flip, z, PieceTag::Brick);
                        } else {
                            let local: Vec<DVec2> = p.iter().map(|q| *q - c).collect();
                            let shape = l.cut_shape(
                                &local,
                                depth,
                                &Wear { chips: 0, ..wear },
                                px,
                                PieceTag::Brick,
                            );
                            l.place(shape, at, x, y, z, PieceTag::Brick);
                        }
                    }
                    WallCover::LapSiding { thickness, .. } => {
                        let lift = thickness * piece_h / step * 1.05;
                        let c = DVec2::new((x0 + x1) * 0.5, z0);
                        let at = frame.at(c.x, c.y, -lift - r.f() * 0.001 * wob);
                        let y = (DVec3::Z - out * (lift / piece_h + e * 0.15) + along * g * 0.04)
                            .normalize_or_zero();
                        let z = (out - y * out.dot(y)).normalize_or_zero();
                        let x = y.cross(z);
                        if is_box {
                            let (base, ids) = &stock[0];
                            let shape = ids[(r.next() % ids.len() as u64) as usize];
                            l.place(shape, at, x * (len / base), y, z, PieceTag::Siding);
                        } else {
                            let local: Vec<DVec2> = p.iter().map(|q| *q - c).collect();
                            let shape = l.cut_shape(&local, thickness, &wear, px, PieceTag::Siding);
                            l.place(shape, at, x, y, z, PieceTag::Siding);
                        }
                    }
                }
            }
        }
    }
    let (back, deep) = match spec.cover {
        WallCover::Brick { depth, recess, .. } => (recess, depth),
        WallCover::LapSiding { .. } => (0.0, 0.05),
    };
    l.set.backing = backing(frame, outline, openings, back, deep, out);
    Ok(l.set)
}

/// Wall behind the pieces, cut for the openings, with a strip into each opening.
fn backing(
    frame: &WallFrame,
    outline: &[DVec2],
    openings: &[Vec<DVec2>],
    back: f64,
    deep: f64,
    out: DVec3,
) -> PieceMesh {
    let mut m = PieceMesh::default();
    // doors reach the edge of the wall, so holes are cut out rather than triangulated round
    let mut parts = vec![outline.to_vec()];
    for o in openings.iter().filter(|o| o.len() >= 3) {
        let grown = move_edges(o, &vec![back; o.len()]);
        parts = parts
            .iter()
            .flat_map(|p| subtract_convex(p, &grown))
            .collect();
        for i in 0..grown.len() {
            let (a, b) = (grown[i], grown[(i + 1) % grown.len()]);
            let inn = (b - a).normalize_or_zero().perp();
            let n = frame.along.extend(0.0) * inn.x + DVec3::Z * inn.y;
            let q = [(a, back), (b, back), (b, deep), (a, deep)]
                .map(|(p, d)| m.vert(frame.at(p.x, p.y, d), n, 0.0));
            // seen from inside the opening
            m.quad(q[0], q[1], q[2], q[3]);
        }
    }
    for p in parts.iter().filter(|p| p.len() >= 3) {
        let base = m.vertices.len() as u32;
        for q in p {
            m.vert(frame.at(q.x, q.y, back), out, 0.0);
        }
        for t in triangulate_region(std::slice::from_ref(p)) {
            m.indices.extend(t.map(|i| base + i));
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::building_openings::{OpeningHead, opening_outline};
    use crate::building_roof::sweep_roof;

    fn wall() -> WallFrame {
        WallFrame {
            origin: DVec2::ZERO,
            along: DVec2::X,
            inward: DVec2::Y,
        }
    }

    fn mansard() -> RoofSurface {
        let p = rect(0.0, 7.0, 0.0, 8.0);
        sweep_roof(
            &[p],
            &[(vec![vec![70.0; 4]], 2.5), (vec![vec![22.0; 4]], 20.0)],
        )
        .unwrap()
    }

    fn sound(s: &PieceSet) {
        for sh in &s.shapes {
            for w in sh.lods.windows(2) {
                assert!(w[0].min_px > w[1].min_px);
            }
            for l in &sh.lods {
                assert!(!l.mesh.indices.is_empty());
                for v in &l.mesh.vertices {
                    assert!(v.pos.iter().chain(&v.normal).all(|x| x.is_finite()));
                }
                // faces agree with their normals; a worn corner may fold by a few square millimetres
                let (mut all, mut folded) = (0.0, 0.0);
                for t in l.mesh.indices.chunks_exact(3) {
                    let p = [0, 1, 2]
                        .map(|i| DVec3::from(l.mesh.vertices[t[i] as usize].pos.map(f64::from)));
                    let n = [0, 1, 2].iter().fold(DVec3::ZERO, |s, &i| {
                        s + DVec3::from(l.mesh.vertices[t[i] as usize].normal.map(f64::from))
                    });
                    let c = (p[1] - p[0]).cross(p[2] - p[0]);
                    let turned = c.dot(n);
                    all += turned.abs();
                    folded += (-turned).max(0.0);
                }
                assert!(folded < all * 0.01, "{:?} {folded} of {all}", sh.tag);
            }
        }
        for i in &s.instances {
            assert!(i.m.iter().flatten().all(|x| x.is_finite()));
            assert!((i.shape as usize) < s.shapes.len());
        }
    }

    /// Area of whole and cut brick faces, seen from the front.
    fn face_area(s: &PieceSet, tag: PieceTag) -> f64 {
        s.instances
            .iter()
            .filter(|i| i.tag == tag)
            .map(|i| {
                let m = &s.shapes[i.shape as usize].lods[2].mesh;
                let a: f64 = m
                    .indices
                    .chunks_exact(3)
                    .filter(|t| m.vertices[t[0] as usize].normal[2] > 0.9)
                    .map(|t| {
                        let p = [0, 1, 2]
                            .map(|k| DVec3::from(m.vertices[t[k] as usize].pos.map(f64::from)));
                        (p[1] - p[0]).cross(p[2] - p[0]).length() * 0.5
                    })
                    .sum();
                let col = |c: usize| {
                    (0..3)
                        .map(|r| f64::from(i.m[r][c]).powi(2))
                        .sum::<f64>()
                        .sqrt()
                };
                a * col(0) * col(1)
            })
            .sum()
    }

    #[test]
    fn pieces_brick_area_fills_the_wall_with_joints() {
        // whole bricks of 215 x 65 in a 225 x 75 grid cover 82.8 % of a running bond
        let w = 0.225 * 20.0 - 0.01;
        let out = rect(0.0, w, 0.0, 3.0);
        for (bond, share) in [
            (BrickBond::Running, 0.828),
            (BrickBond::Flemish, 0.81),
            (BrickBond::English, 0.80),
        ] {
            let s = lay_wall(&wall(), &out, &[], &WallCoverSpec::brick(bond), 3).unwrap();
            sound(&s);
            let got = face_area(&s, PieceTag::Brick) / (w * 3.0);
            assert!((got - share).abs() < 0.02, "{bond:?} {got}");
        }
    }

    #[test]
    fn pieces_bonds_put_joints_over_bricks() {
        for bond in [BrickBond::Running, BrickBond::Flemish, BrickBond::English] {
            let a = bond_course(bond, true, 0.0, 5.0, 0.215, 0.1025, 0.01);
            let b = bond_course(bond, false, 0.0, 5.0, 0.215, 0.1025, 0.01);
            let least = a
                .iter()
                .skip(1)
                .flat_map(|x| b.iter().skip(1).map(move |y| (x.0 - y.0).abs()))
                .fold(f64::MAX, f64::min);
            assert!(least > 0.045, "{bond:?} {least}");
        }
    }

    #[test]
    fn pieces_bricks_stay_out_of_openings() {
        let out = rect(0.0, 4.0, 0.0, 3.6);
        for (head, course) in [
            (OpeningHead::Flat, HeadCourse::FlatArch),
            (OpeningHead::Flat, HeadCourse::Soldier),
            (OpeningHead::Segmental { rise: 0.16 }, HeadCourse::FlatArch),
            (OpeningHead::Round, HeadCourse::FlatArch),
        ] {
            let hole = opening_outline(2.03, 0.75, 1.1, 2.1, head, 16);
            let spec = WallCoverSpec {
                heads: course,
                ..WallCoverSpec::brick(BrickBond::Flemish)
            };
            let s = lay_wall(&wall(), &out, std::slice::from_ref(&hole), &spec, 5).unwrap();
            sound(&s);
            assert!(
                s.instances
                    .iter()
                    .filter(|i| i.tag == PieceTag::Voussoir)
                    .count()
                    >= 13
            );
            let small = move_edges(&hole, &vec![-0.008; hole.len()]);
            for i in &s.instances {
                for v in &s.shapes[i.shape as usize].lods[1].mesh.vertices {
                    let p = [0, 1, 2].map(|r| {
                        f64::from(
                            i.m[r][0] * v.pos[0]
                                + i.m[r][1] * v.pos[1]
                                + i.m[r][2] * v.pos[2]
                                + i.m[r][3],
                        )
                    });
                    let q = DVec2::new(p[0], p[2]);
                    let inside = (0..small.len()).all(|k| {
                        (small[(k + 1) % small.len()] - small[k]).perp_dot(q - small[k]) > 0.0
                    });
                    assert!(!inside, "{head:?} {course:?} at {q}");
                }
            }
        }
    }

    #[test]
    fn pieces_notch_keeps_a_brick_whole_and_loses_no_area() {
        let brick = rect(0.0, 0.215, 0.0, 0.065);
        let circle = |c: DVec2, r: f64| -> Vec<DVec2> {
            (0..48)
                .map(|i| c + DVec2::from_angle(std::f64::consts::TAU * f64::from(i) / 48.0) * r)
                .collect()
        };
        let mut rng = Rng::new(5);
        for _ in 0..2000 {
            let c = DVec2::new(rng.f() * 1.4 - 0.6, rng.f() * 1.2 - 0.6);
            let h = circle(c, 0.05 + 0.6 * rng.f());
            let parts = notch(&brick, &h);
            let left: f64 = parts.iter().map(|p| area(p)).sum();
            let want = area(&brick) - area(&clip_convex(&brick, &h));
            assert!((left - want).abs() < 5e-6, "{left} {want}");
        }
        // an arch taking one corner leaves one piece, not a fan of wedges
        assert_eq!(notch(&brick, &circle(DVec2::new(0.3, -0.1), 0.2)).len(), 1);
        // a narrow hole through the middle leaves two
        assert_eq!(notch(&brick, &rect(0.1, 0.12, -1.0, 1.0)).len(), 2);
    }

    #[test]
    fn pieces_boxes_hold_their_meshes() {
        let door = opening_outline(2.0, 0.0, 1.0, 2.0, OpeningHead::Round, 16);
        let s = lay_wall(
            &wall(),
            &rect(0.0, 4.0, 0.0, 3.0),
            &[door],
            &WallCoverSpec::brick(BrickBond::Flemish),
            3,
        )
        .unwrap();
        let boxes = s.boxes();
        assert_eq!(boxes.len(), s.instances.len());
        for b in &boxes {
            assert!((b.axes[0].cross(b.axes[1]) - b.axes[2]).length() < 1e-6);
            let i = &s.instances[b.instance as usize];
            for v in &s.shapes[i.shape as usize].lods[0].mesh.vertices {
                let p = DVec3::from([0, 1, 2].map(|r| {
                    let m = i.m[r].map(f64::from);
                    m[0] * f64::from(v.pos[0])
                        + m[1] * f64::from(v.pos[1])
                        + m[2] * f64::from(v.pos[2])
                        + m[3]
                })) - b.center;
                for k in 0..3 {
                    assert!(p.dot(b.axes[k]).abs() < b.half[k] + 1e-3);
                }
            }
        }
    }

    #[test]
    fn pieces_corner_walls_take_turns() {
        // two walls round a corner: no two bricks share space near it
        let w = 0.3375 * 6.0 + 0.215;
        let out = rect(0.0, w, 0.0, 1.5);
        let mk = |own| WallCoverSpec {
            ends: [WallEnd::Corner { own_even: own }; 2],
            wobble: 0.0,
            ..WallCoverSpec::brick(BrickBond::Flemish)
        };
        let a = lay_wall(&wall(), &out, &[], &mk(true), 1).unwrap();
        let side = WallFrame {
            origin: DVec2::new(w, 0.0),
            along: DVec2::Y,
            inward: -DVec2::X,
        };
        let b = lay_wall(&side, &out, &[], &mk(false), 2).unwrap();
        let boxes = |s: &PieceSet| -> Vec<(DVec3, DVec3)> {
            s.instances
                .iter()
                .map(|i| {
                    let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
                    for v in &s.shapes[i.shape as usize].lods[2].mesh.vertices {
                        let p = DVec3::from([0, 1, 2].map(|r| {
                            f64::from(
                                i.m[r][0] * v.pos[0]
                                    + i.m[r][1] * v.pos[1]
                                    + i.m[r][2] * v.pos[2]
                                    + i.m[r][3],
                            )
                        }));
                        (lo, hi) = (lo.min(p), hi.max(p));
                    }
                    (lo, hi)
                })
                .collect()
        };
        let (ba, bb) = (boxes(&a), boxes(&b));
        for x in &ba {
            for y in &bb {
                let d = x.1.min(y.1) - x.0.max(y.0);
                assert!(d.min_element() < 0.003, "{x:?} {y:?}");
            }
        }
        // the corner column itself is filled in every course
        for k in 0..20 {
            let c = DVec3::new(w - 0.05, 0.05, f64::from(k) * 0.075 + 0.03);
            let hit = ba
                .iter()
                .chain(&bb)
                .filter(|b| c.cmpge(b.0).all() && c.cmple(b.1).all())
                .count();
            assert_eq!(hit, 1, "course {k}");
        }
    }

    #[test]
    fn pieces_siding_and_gable_outline() {
        let out = vec![
            DVec2::new(0.0, 0.0),
            DVec2::new(5.0, 0.0),
            DVec2::new(5.0, 2.5),
            DVec2::new(2.5, 4.5),
            DVec2::new(0.0, 2.5),
        ];
        let hole = rect(1.0, 2.0, 0.9, 2.2);
        let s = lay_wall(&wall(), &out, &[hole], &WallCoverSpec::lap_siding(), 9).unwrap();
        sound(&s);
        assert!(s.instances.len() > 40);
        for i in &s.instances {
            assert!(i.m[1][3] <= 0.0, "boards stand on the wall");
        }
    }

    #[test]
    fn pieces_roof_courses_cover_every_point_twice() {
        let r = mansard();
        for kind in [
            RoofCoverKind::Slate,
            RoofCoverKind::PlainTile,
            RoofCoverKind::AsphaltShingle,
        ] {
            let spec = RoofCoverSpec {
                slipped: 0.0,
                ..RoofCoverSpec::new(kind)
            };
            let s = cover_roof(&r, &spec, 11).unwrap();
            sound(&s);
            assert!(s.bare_faces.is_empty());
            assert!(s.instances.iter().any(|i| i.tag == PieceTag::HipCap));
            // laid area over roof area is length over gauge, less gaps and ends
            let laid = face_area(
                &s,
                match kind {
                    RoofCoverKind::Slate => PieceTag::Slate,
                    RoofCoverKind::PlainTile => PieceTag::PlainTile,
                    RoofCoverKind::AsphaltShingle => PieceTag::Shingle,
                },
            );
            let area: f64 = (0..r.faces.len())
                .map(|f| {
                    let ring: Vec<DVec3> = r.faces[f]
                        .ring
                        .iter()
                        .map(|&i| r.points[i as usize])
                        .collect();
                    ring[1..]
                        .windows(2)
                        .map(|w| (w[0] - ring[0]).cross(w[1] - ring[0]))
                        .fold(DVec3::ZERO, |a, b| a + b)
                        .length()
                        * 0.5
                })
                .sum();
            let want = spec.length / spec.gauge;
            assert!(
                (laid / area / want - 1.0).abs() < 0.12,
                "{kind:?} {} {want}",
                laid / area
            );
        }
    }

    #[test]
    fn pieces_roof_holes_and_bands() {
        let r = mansard();
        let f = (0..r.faces.len())
            .find(|&f| r.faces[f].slope_deg > 60.0 && r.normal(f).y < -0.5)
            .unwrap();
        let on = |x: f64, z: f64| {
            let (n, o) = (r.normal(f), r.points[r.faces[f].ring[0] as usize]);
            DVec3::new(x, o.y - (n.z * (z - o.z)) / n.y, z)
        };
        let hole = vec![on(2.0, 0.4), on(3.2, 0.4), on(3.2, 1.9), on(2.0, 1.9)];
        let spec = RoofCoverSpec {
            holes: vec![(f, hole)],
            bands: vec![(4, 8, TailShape::Round)],
            ..RoofCoverSpec::new(RoofCoverKind::Slate)
        };
        let s = cover_roof(&r, &spec, 2).unwrap();
        sound(&s);
        for i in s
            .instances
            .iter()
            .filter(|i| i.tag == PieceTag::Slate && i.m[1][3] < 1.2)
        {
            for v in &s.shapes[i.shape as usize].lods[2].mesh.vertices {
                let p = [0, 1, 2].map(|r| {
                    f64::from(
                        i.m[r][0] * v.pos[0]
                            + i.m[r][1] * v.pos[1]
                            + i.m[r][2] * v.pos[2]
                            + i.m[r][3],
                    )
                });
                assert!(
                    !(p[0] > 2.03 && p[0] < 3.17 && p[2] > 0.45 && p[2] < 1.85),
                    "{p:?}"
                );
            }
        }
        assert_eq!(s, cover_roof(&r, &spec, 2).unwrap());
    }

    #[test]
    fn pieces_bad_input_is_an_error() {
        let out = rect(0.0, 1.0, 0.0, 1.0);
        let spec = WallCoverSpec::brick(BrickBond::Running);
        assert_eq!(
            lay_wall(&wall(), &out[..2], &[], &spec, 0),
            Err(PieceError::BadOutline)
        );
        assert_eq!(
            lay_wall(&wall(), &[DVec2::NAN; 4], &[], &spec, 0),
            Err(PieceError::BadOutline)
        );
        let flipped = WallFrame {
            inward: -DVec2::Y,
            ..wall()
        };
        assert_eq!(
            lay_wall(&flipped, &out, &[], &spec, 0),
            Err(PieceError::MirroredFrame)
        );
        assert!(matches!(
            lay_wall(&wall(), &rect(0.0, 1e5, 0.0, 1e5), &[], &spec, 0),
            Err(PieceError::TooMany(..))
        ));
        let zero = RoofCoverSpec {
            gauge: 0.0,
            ..RoofCoverSpec::new(RoofCoverKind::Slate)
        };
        assert_eq!(
            cover_roof(&mansard(), &zero, 0),
            Err(PieceError::BadSize("gauge"))
        );
        assert!(
            cover_roof(
                &RoofSurface::default(),
                &RoofCoverSpec::new(RoofCoverKind::Slate),
                0
            )
            .unwrap()
            .instances
            .is_empty()
        );
    }
}
