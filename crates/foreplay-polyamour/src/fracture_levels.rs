// SPDX-License-Identifier: MPL-2.0
//! Nested fracture levels and piece clusters.
//!
//! [`FractureTree::build`] cuts the source by the first level of
//! [`FractureRecipe::levels`], then cuts the results again for every further level:
//!
//! - every piece keeps its parent, and child volumes add up to the parent;
//! - a cell that falls apart (concave source) becomes several pieces;
//! - ids hash the parent id and the cell site, so an edit of one branch keeps all others;
//! - contacts are exact: both sides of a cut remember which cut made the face, so the shared
//!   area comes from the overlap of real faces and not from sampling. A link keeps the level
//!   of the cut that made it, and its strength is `base * multiplier^level`;
//! - [`cluster_pieces`] groups the coarsest pieces into link-connected bundles, with some
//!   pieces left single;
//! - [`FractureTree::support_desc`] writes the neutral document
//!   ([`foreplay_core::destruction_support`]) that the physics crate turns into its run-time
//!   hierarchy.

use std::collections::{BTreeMap, BTreeSet};

use bevy_math::{DVec2, DVec3, Mat3, Vec3};
use foreplay_core::destruction_support::{SupportBond, SupportChunk, SupportHierarchyDesc};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::constraint_graph::{
    ConstraintGraph, ConstraintOverride, ConstraintSelector, OverrideAction, PieceContact, PieceId,
    stable_hash64,
};
use crate::convex_decompose::{Part, triangulate_poly};
use crate::fracture_asset::{
    ConvexProxy, FractureMaterial, FracturePiece, FractureRecipe, FractureSet, PiecePoly, Rng,
    mass_props, material_sites, piece_id_for_site, planar_uv, polys_of,
};
use crate::geo_detail::{AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail};

/// One nested level.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FractureLevel {
    /// Cells per piece; 0 = the site pattern of the recipe material in the piece bounds.
    pub sites: u32,
    /// Share of the pieces that is cut, 0..1.
    pub ratio: f32,
    pub seed: u64,
}

impl Default for FractureLevel {
    fn default() -> Self {
        Self {
            sites: 5,
            ratio: 1.0,
            seed: 0,
        }
    }
}

/// Cluster settings.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ClusterSpec {
    /// Cluster size, metres.
    pub size: f32,
    /// Irregularity of the clusters, 0..1.
    pub jitter: f32,
    /// Share of the pieces that belongs to no cluster, 0..1.
    pub detach: f32,
    pub seed: u64,
}

impl Default for ClusterSpec {
    fn default() -> Self {
        Self {
            size: 1.0,
            jitter: 1.0,
            detach: 0.15,
            seed: 0,
        }
    }
}

/// Why a tree could not be built.
#[derive(Clone, Debug, PartialEq, Error, Serialize, Deserialize)]
pub enum FractureError {
    #[error("the source has no volume; connect a closed mesh (fill holes or thicken it first)")]
    NoVolume,
    #[error("{name} = {value} is out of range; use {hint}")]
    BadParameter {
        name: String,
        value: f32,
        hint: String,
    },
    #[error(
        "these levels could make {pieces} pieces, more than {limit}; lower `sites` or `ratio` \
         or drop a level"
    )]
    TooManyPieces { pieces: u64, limit: u64 },
}

/// Upper limit of pieces in one tree.
pub const MAX_PIECES: u64 = 50_000;

/// Marks a face tag as "made by cut n".
const CUT: u32 = 1 << 31;

/// Piece of any level.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TreePiece {
    pub piece: FracturePiece,
    /// Index into [`FractureTree::pieces`]; `None` for pieces of the first level.
    pub parent: Option<u32>,
    pub children: Vec<u32>,
    /// Level that made the piece (0 = first).
    pub level: u32,
}

/// Shared face between two leaves.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LevelContact {
    pub contact: PieceContact,
    /// Unit normal from `contact.a` to `contact.b`.
    pub normal: Vec3,
    pub level: u32,
}

/// Counts and errors of one build.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LevelReport {
    pub pieces: u32,
    pub leaves: u32,
    /// Largest `|sum of children - parent| / parent` in volume, root included.
    pub volume_error: f32,
    pub smallest_leaf: f32,
    pub largest_leaf: f32,
    /// Sites whose cell was empty.
    pub empty_cells: u32,
}

/// All levels of a fractured object.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FractureTree {
    pub recipe: FractureRecipe,
    /// Parents come before their children.
    pub pieces: Vec<TreePiece>,
    /// Between leaves, sorted by piece ids.
    pub contacts: Vec<LevelContact>,
    /// Cluster per first-level piece (same order as [`Self::top`]), when asked for.
    pub clusters: Option<Clusters>,
    pub source_volume: f32,
    pub report: LevelReport,
}

struct Cell {
    part: Part,
    site: Vec3,
    id: PieceId,
}

/// Name of a cut inside one parent: sites of both sides (low, high).
type CutKey = (u32, u32);

fn cell_scale(p: &Part) -> (DVec3, DVec3) {
    p.pts
        .iter()
        .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), &q| {
            (l.min(q), h.max(q))
        })
}

/// Uniform points inside a solid (exact for convex solids, close for others).
fn volume_sites(part: &Part, count: u32, seed: u64) -> Vec<Vec3> {
    let c = part.pts.iter().copied().sum::<DVec3>() / part.pts.len().max(1) as f64;
    let mut sum = 0.0;
    let cdf: Vec<f64> = part
        .tris
        .iter()
        .map(|t| {
            let [a, b, d] = part.tri(t).map(|p| p - c);
            sum += (a.dot(b.cross(d)) / 6.0).max(0.0);
            sum
        })
        .collect();
    let mut rng = Rng::new(seed);
    // The first values of a linear generator are close for close seeds.
    for _ in 0..4 {
        rng.f();
    }
    (0..count)
        .map(|_| {
            let u = f64::from(rng.f()) * sum;
            let k = cdf.partition_point(|v| *v <= u).min(cdf.len() - 1);
            let mut w = [0.0; 4].map(|_: f64| -f64::from(rng.f().max(1e-7)).ln());
            let s: f64 = w.iter().sum();
            w.iter_mut().for_each(|x| *x /= s);
            let [a, b, d] = part.tri(&part.tris[k]);
            (c * w[0] + a * w[1] + b * w[2] + d * w[3]).as_vec3()
        })
        .collect()
}

/// Voronoi cells of `sites` inside `part`. Cap tags are indices into the returned cut list
/// (local, without the [`CUT`] bit offset of the caller).
fn shatter(part: &Part, parent: PieceId, sites: &[Vec3]) -> (Vec<Cell>, Vec<CutKey>, u32) {
    let (lo, hi) = cell_scale(part);
    let eps = (hi - lo).length() * 1e-7;
    let n = sites.len();
    // Pair (i, j) has a fixed tag, so that cells can be made in parallel.
    let mut keys = Vec::new();
    let mut tag_of = BTreeMap::new();
    let raw: Vec<(Vec<Part>, Vec<CutKey>)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let s = sites[i].as_dvec3();
            let mut order: Vec<(f64, usize)> = (0..n)
                .filter(|&j| j != i)
                .map(|j| (sites[j].as_dvec3().distance_squared(s), j))
                .filter(|o| o.0 > 0.0)
                .collect();
            order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let mut cell = part.clone();
            let mut used = Vec::new();
            let mut reach = f64::INFINITY;
            for (d2, j) in order {
                // No later site can touch a cell that is closer than half its distance.
                if d2.sqrt() * 0.5 > reach {
                    break;
                }
                let o = sites[j].as_dvec3();
                let normal = (o - s) / d2.sqrt();
                let d = normal.dot((o + s) * 0.5);
                if cell.pts.iter().all(|p| normal.dot(*p) - d <= eps) {
                    continue;
                }
                let tag = CUT | used.len() as u32;
                used.push((i.min(j) as u32, i.max(j) as u32));
                let [behind, _] = cell.cut(normal, d, eps, tag);
                cell = behind;
                if cell.tris.is_empty() {
                    break;
                }
                reach = cell.pts.iter().map(|p| p.distance(s)).fold(0.0, f64::max);
            }
            let parts = cell.components().into_iter().map(|p| p.tidy(eps));
            (parts.collect(), used)
        })
        .collect();
    let mut cells = Vec::new();
    let mut empty = 0;
    let whole = part.volume().max(1e-300);
    for (i, (parts, used)) in raw.into_iter().enumerate() {
        let mut parts: Vec<Part> = parts
            .into_iter()
            .filter(|p| p.volume() > whole * 1e-9)
            .collect();
        if parts.is_empty() {
            empty += 1;
        }
        parts.sort_by(|a, b| {
            let (p, q) = (cell_scale(a).0, cell_scale(b).0);
            p.x.total_cmp(&q.x)
                .then(p.y.total_cmp(&q.y))
                .then(p.z.total_cmp(&q.z))
        });
        for (k, mut p) in parts.into_iter().enumerate() {
            for t in &mut p.tags {
                // Tags of earlier levels were moved out of the way by the caller.
                if *t & CUT != 0 {
                    let key = used[(*t & !CUT) as usize];
                    let next = keys.len() as u32;
                    let id = *tag_of.entry(key).or_insert_with(|| {
                        keys.push(key);
                        next
                    });
                    *t = CUT | id;
                }
            }
            let base = piece_id_for_site(parent.0, sites[i]);
            cells.push(Cell {
                part: p,
                site: sites[i],
                id: if k == 0 {
                    base
                } else {
                    PieceId(stable_hash64(&[base.0, k as u64]))
                },
            });
        }
    }
    (cells, keys, empty)
}

/// Overlap area and centroid (times area) of two coplanar triangles in 2D.
fn overlap(a: [DVec2; 3], b: [DVec2; 3]) -> (f64, DVec2) {
    let ccw = |t: [DVec2; 3]| {
        if (t[1] - t[0]).perp_dot(t[2] - t[0]) < 0.0 {
            [t[0], t[2], t[1]]
        } else {
            t
        }
    };
    // A collapsed triangle has no usable inside: it would clip nothing.
    let flat = |t: &[DVec2; 3]| {
        let e = (0..3)
            .map(|i| t[i].distance_squared(t[(i + 1) % 3]))
            .fold(0.0, f64::max);
        (t[1] - t[0]).perp_dot(t[2] - t[0]).abs() <= e * 1e-12
    };
    if flat(&a) || flat(&b) {
        return (0.0, DVec2::ZERO);
    }
    let b = ccw(b);
    let mut poly = ccw(a).to_vec();
    for e in 0..3 {
        let (p, q) = (b[e], b[(e + 1) % 3]);
        let side = |x: DVec2| (q - p).perp_dot(x - p);
        let mut next = Vec::with_capacity(poly.len() + 1);
        for i in 0..poly.len() {
            let (x, y) = (poly[i], poly[(i + 1) % poly.len()]);
            let (sx, sy) = (side(x), side(y));
            if sx >= 0.0 {
                next.push(x);
            }
            if sx * sy < 0.0 {
                next.push(x.lerp(y, sx / (sx - sy)));
            }
        }
        poly = next;
        if poly.len() < 3 {
            return (0.0, DVec2::ZERO);
        }
    }
    let (mut area, mut first) = (0.0, DVec2::ZERO);
    for i in 1..poly.len() - 1 {
        let ar = (poly[i] - poly[0]).perp_dot(poly[i + 1] - poly[0]) * 0.5;
        area += ar;
        first += (poly[0] + poly[i] + poly[i + 1]) / 3.0 * ar;
    }
    (area, first)
}

struct Source {
    /// Material of a source face tag.
    materials: Vec<u32>,
    cuts: Vec<CutInfo>,
}

struct CutInfo {
    level: u32,
    /// Normal from the low to the high site.
    normal: DVec3,
}

fn finish_piece(cell: &Cell, recipe: &FractureRecipe, src: &Source) -> FracturePiece {
    let p = &cell.part;
    let mid = {
        let (l, h) = cell_scale(p);
        ((l + h) * 0.5).as_vec3()
    };
    let local: Vec<Vec<Vec3>> = p
        .tris
        .iter()
        .map(|t| p.tri(t).iter().map(|q| q.as_vec3() - mid).collect())
        .collect();
    let (_, first, cov) = mass_props(&local);
    let vol = p.volume() as f32;
    let com = first / vol.max(1e-30);
    let c = cov - Mat3::from_cols(com * com.x, com * com.y, com * com.z) * vol;
    let tr = c.x_axis.x + c.y_axis.y + c.z_axis.z;
    let polygons = p
        .tris
        .iter()
        .zip(&p.tags)
        .filter_map(|(t, &tag)| {
            let [a, b, c] = p.tri(t);
            let n = (b - a).cross(c - a).normalize_or_zero().as_vec3();
            if n == Vec3::ZERO {
                return None;
            }
            let verts: Vec<Vec3> = [a, b, c].iter().map(|v| v.as_vec3()).collect();
            let interior = tag & CUT != 0;
            Some(PiecePoly {
                uvs: verts
                    .iter()
                    .map(|&v| planar_uv(v, n, recipe.interior_uv_scale))
                    .collect(),
                verts,
                material_id: if interior {
                    recipe.interior_material_id
                } else {
                    src.materials.get(tag as usize).copied().unwrap_or(0)
                },
                interior,
            })
        })
        .collect();
    let pts: Vec<Vec3> = p.pts.iter().map(|q| q.as_vec3()).collect();
    FracturePiece {
        id: cell.id,
        site: cell.site,
        polygons,
        volume: vol,
        mass: vol * recipe.density,
        centroid: com + mid,
        inertia: (Mat3::from_diagonal(Vec3::splat(tr)) - c) * recipe.density,
        collider: ConvexProxy::from_points(&pts, recipe.max_proxy_points),
        compound: Vec::new(),
    }
}

fn load_source(src: &GeoDetail) -> (Part, Vec<u32>) {
    let polys = polys_of(src);
    let (lo, hi) = src.bounding_box();
    let cell = (f64::from((hi - lo).length()) * 1e-6).max(1e-9);
    let mut weld: BTreeMap<[i64; 3], u32> = BTreeMap::new();
    let mut part = Part::default();
    let mut materials = Vec::new();
    for (_, verts, mat) in polys {
        if verts.iter().any(|v| !v.is_finite()) {
            continue;
        }
        let p: Vec<DVec3> = verts.iter().map(|v| v.as_dvec3()).collect();
        for t in triangulate_poly(&p) {
            let ids = t.map(|i| {
                let q = p[i as usize];
                let k = (q / cell).round();
                *weld
                    .entry([k.x as i64, k.y as i64, k.z as i64])
                    .or_insert_with(|| {
                        part.pts.push(q);
                        part.pts.len() as u32 - 1
                    })
            });
            if ids[0] != ids[1] && ids[1] != ids[2] && ids[2] != ids[0] {
                part.tris.push(ids);
                part.tags.push(materials.len() as u32);
            }
        }
        materials.push(mat);
    }
    if part.volume() < 0.0 {
        part.tris.iter_mut().for_each(|t| t.swap(1, 2));
    }
    (part, materials)
}

impl FractureTree {
    /// Build all levels. Without `recipe.levels`, one level of the material pattern is made.
    ///
    /// # Errors
    /// [`FractureError`].
    pub fn build(src: &GeoDetail, recipe: &FractureRecipe) -> Result<Self, FractureError> {
        let levels = if recipe.levels.is_empty() {
            vec![FractureLevel {
                sites: 0,
                seed: recipe.seed,
                ..Default::default()
            }]
        } else {
            recipe.levels.clone()
        };
        let bad = |name: &str, value: f32, hint: &str| FractureError::BadParameter {
            name: name.into(),
            value,
            hint: hint.into(),
        };
        let mut worst = 1u64;
        for l in &levels {
            if !(0.0..=1.0).contains(&l.ratio) {
                return Err(bad("ratio", l.ratio, "a share from 0 to 1"));
            }
            worst = worst.saturating_mul(u64::from(l.sites.max(1)));
        }
        if worst > MAX_PIECES {
            return Err(FractureError::TooManyPieces {
                pieces: worst,
                limit: MAX_PIECES,
            });
        }
        if !(recipe.level_strength_multiplier.is_finite() && recipe.level_strength_multiplier > 0.0)
        {
            return Err(bad(
                "level_strength_multiplier",
                recipe.level_strength_multiplier,
                "a factor above 0, for example 5",
            ));
        }
        if let Some(c) = &recipe.clusters
            && !(c.size.is_finite() && c.size > 0.0)
        {
            return Err(bad("clusters.size", c.size, "a length above 0"));
        }
        let (root, materials) = load_source(src);
        let source_volume = root.volume();
        let (lo, hi) = cell_scale(&root);
        if root.tris.is_empty()
            || !(source_volume.is_finite() && source_volume > (hi - lo).length().powi(3) * 1e-12)
        {
            return Err(FractureError::NoVolume);
        }
        let mut source = Source {
            materials,
            cuts: Vec::new(),
        };
        let mut report = LevelReport::default();
        // (piece, part) of the pieces that may be cut next; start with the whole object.
        let mut pieces: Vec<TreePiece> = Vec::new();
        let mut open: Vec<(Option<u32>, Cell)> = vec![(
            None,
            Cell {
                part: root,
                site: ((lo + hi) * 0.5).as_vec3(),
                id: PieceId(recipe.asset_id),
            },
        )];
        let mut leaves: Vec<(u32, Part)> = Vec::new();
        for (li, level) in levels.iter().enumerate() {
            // Tags of earlier cuts are parked below the cut bit while the kernel numbers its own.
            let park = source.materials.len() as u32;
            let jobs: Vec<(Vec<Cell>, Vec<CutKey>, u32, Vec<Vec3>)> = open
                .par_iter()
                .map(|(at, cell)| {
                    let pick = stable_hash64(&[level.seed, li as u64, cell.id.0]);
                    let mut rng = Rng::new(pick);
                    for _ in 0..4 {
                        rng.f();
                    }
                    let mut part = cell.part.clone();
                    for t in &mut part.tags {
                        if *t & CUT != 0 {
                            *t = (*t & !CUT) + park;
                        }
                    }
                    let sites = if at.is_some() && rng.f() >= level.ratio {
                        Vec::new()
                    } else if level.sites == 0 {
                        let (l, h) = cell_scale(&part);
                        let seed = if at.is_none() { level.seed } else { pick };
                        material_sites(&recipe.material, seed, l.as_vec3(), h.as_vec3())
                    } else {
                        volume_sites(&part, level.sites, pick)
                    };
                    let (cells, keys, empty) = shatter(&part, cell.id, &sites);
                    (cells, keys, empty, sites)
                })
                .collect();
            let mut next = Vec::new();
            for ((at, cell), (cells, keys, empty, sites)) in open.into_iter().zip(jobs) {
                report.empty_cells += empty;
                if cells.len() < 2 && at.is_some() {
                    // Not cut (by ratio, or one cell took it all): stays a leaf of its level.
                    if let Some(i) = at {
                        leaves.push((i, cell.part));
                    }
                    continue;
                }
                let base = source.cuts.len() as u32;
                source.cuts.extend(keys.iter().map(|&(a, b)| {
                    CutInfo {
                        level: li as u32,
                        normal: (sites[b as usize] - sites[a as usize])
                            .as_dvec3()
                            .normalize_or_zero(),
                    }
                }));
                let before = cell.part.volume();
                let after: f64 = cells.iter().map(|c| c.part.volume()).sum();
                report.volume_error = report
                    .volume_error
                    .max(((after - before).abs() / before) as f32);
                for mut c in cells {
                    for t in &mut c.part.tags {
                        *t = if *t & CUT != 0 {
                            CUT | ((*t & !CUT) + base)
                        } else if *t >= park {
                            CUT | (*t - park)
                        } else {
                            *t
                        };
                    }
                    let index = (pieces.len() + next.len()) as u32;
                    if let Some(p) = at {
                        pieces[p as usize].children.push(index);
                    }
                    next.push((at, c));
                }
            }
            let done: Vec<FracturePiece> = next
                .par_iter()
                .map(|(_, c)| finish_piece(c, recipe, &source))
                .collect();
            open = Vec::with_capacity(next.len());
            for ((parent, cell), piece) in next.into_iter().zip(done) {
                open.push((Some(pieces.len() as u32), cell));
                pieces.push(TreePiece {
                    piece,
                    parent,
                    children: Vec::new(),
                    level: li as u32,
                });
            }
            if pieces.len() as u64 > MAX_PIECES * 2 {
                return Err(FractureError::TooManyPieces {
                    pieces: pieces.len() as u64,
                    limit: MAX_PIECES,
                });
            }
        }
        leaves.extend(open.into_iter().filter_map(|(i, c)| Some((i?, c.part))));
        leaves.sort_by_key(|l| l.0);
        let contacts = leaf_contacts(&pieces, &leaves, &source);
        report.pieces = pieces.len() as u32;
        report.leaves = leaves.len() as u32;
        let vols = leaves.iter().map(|l| pieces[l.0 as usize].piece.volume);
        report.smallest_leaf = vols.clone().fold(f32::INFINITY, f32::min);
        report.largest_leaf = vols.fold(0.0, f32::max);
        let mut tree = Self {
            recipe: recipe.clone(),
            pieces,
            contacts,
            clusters: None,
            source_volume: source_volume as f32,
            report,
        };
        if let Some(spec) = &recipe.clusters {
            let (ids, centers, links) = tree.top_graph();
            tree.clusters = Some(cluster_points(&ids, &centers, &links, spec));
        }
        Ok(tree)
    }

    /// Indices of the first-level pieces.
    pub fn top(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.pieces.len() as u32).filter(|&i| self.pieces[i as usize].parent.is_none())
    }

    /// Indices of the finest pieces.
    pub fn leaves(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.pieces.len() as u32).filter(|&i| self.pieces[i as usize].children.is_empty())
    }

    fn top_of(&self, mut i: u32) -> u32 {
        while let Some(p) = self.pieces[i as usize].parent {
            i = p;
        }
        i
    }

    /// First-level pieces with the links between them.
    fn top_graph(&self) -> (Vec<PieceId>, Vec<Vec3>, Vec<(usize, usize)>) {
        let top: Vec<u32> = self.top().collect();
        let place: BTreeMap<u32, usize> = top.iter().enumerate().map(|(k, &i)| (i, k)).collect();
        let index = self.index_of();
        let links: BTreeSet<(usize, usize)> = self
            .contacts
            .iter()
            .map(|c| {
                let t = |id: PieceId| place[&self.top_of(index[&id])];
                (t(c.contact.a), t(c.contact.b))
            })
            .filter(|(a, b)| a != b)
            .map(|(a, b)| (a.min(b), a.max(b)))
            .collect();
        (
            top.iter()
                .map(|&i| self.pieces[i as usize].piece.id)
                .collect(),
            top.iter()
                .map(|&i| self.pieces[i as usize].piece.centroid)
                .collect(),
            links.into_iter().collect(),
        )
    }

    fn index_of(&self) -> BTreeMap<PieceId, u32> {
        self.pieces
            .iter()
            .enumerate()
            .map(|(i, p)| (p.piece.id, i as u32))
            .collect()
    }

    /// The finest pieces as a flat set (near and far meshes, bodies, ledger).
    #[must_use]
    pub fn leaf_set(&self) -> FractureSet {
        let mut pieces: Vec<FracturePiece> = self
            .leaves()
            .map(|i| self.pieces[i as usize].piece.clone())
            .collect();
        pieces.sort_by_key(|p| p.id);
        FractureSet {
            recipe: self.recipe.clone(),
            pieces,
            contacts: self.contacts.iter().map(|c| c.contact).collect(),
            source_volume: self.source_volume,
        }
    }

    /// Strength factor of links made by `level`.
    #[must_use]
    pub fn level_factor(&self, level: u32) -> f32 {
        self.recipe.level_strength_multiplier.powi(level as i32)
    }

    /// Glue network over the leaves; group `glue_L<k>` holds the links of level k.
    #[must_use]
    pub fn constraint_graph(&self) -> ConstraintGraph {
        let mut g = ConstraintGraph::new();
        for level in self
            .contacts
            .iter()
            .map(|c| c.level)
            .collect::<BTreeSet<_>>()
        {
            let own: Vec<PieceContact> = self
                .contacts
                .iter()
                .filter(|c| c.level == level)
                .map(|c| c.contact)
                .collect();
            let mut part = ConstraintGraph::from_adjacency(&own, &self.recipe.glue);
            for action in [
                OverrideAction::ScaleStrength(self.level_factor(level)),
                OverrideAction::SetGroup(format!("glue_L{level}")),
            ] {
                part.apply_override(&ConstraintOverride {
                    selector: ConstraintSelector::All,
                    action,
                });
            }
            g.constraints.extend(part.constraints);
        }
        g
    }

    /// One mesh of all leaves at rest: `fracture_piece_id` (index into the sorted leaves, as in
    /// [`FractureSet::far_baked`]), `fracture_parent_id` (index of the parent in
    /// [`Self::pieces`], -1 for none) and `cluster_id` (-1 without clusters).
    #[must_use]
    pub fn baked(&self) -> GeoDetail {
        let set = self.leaf_set();
        let mut out = set.far_baked();
        let index = self.index_of();
        let cluster: BTreeMap<u32, i32> = self
            .clusters
            .iter()
            .flat_map(|c| self.top().zip(c.label.iter().map(|&l| l as i32)))
            .collect();
        let per_piece: Vec<[i32; 2]> = set
            .pieces
            .iter()
            .map(|p| {
                let i = index[&p.id];
                [
                    self.pieces[i as usize].parent.map_or(-1, |p| p as i32),
                    cluster.get(&self.top_of(i)).copied().unwrap_or(-1),
                ]
            })
            .collect();
        let owner: Vec<usize> = match out.prim_attrs.get("fracture_piece_id") {
            Some(AttrColumn::I32(c)) => c.iter().map(|v| v.max(0) as usize).collect(),
            _ => Vec::new(),
        };
        for (k, name) in ["fracture_parent_id", "cluster_id"].into_iter().enumerate() {
            out.ensure_attr(
                AttrDomain::Primitive,
                name,
                AttrType::I32,
                AttrInterpRule::CopyParent,
            );
            if let Some(AttrColumn::I32(c)) = out.prim_attrs.get_mut(name) {
                for (prim, &o) in owner.iter().enumerate() {
                    c.set(prim, per_piece.get(o).map_or(-1, |v| v[k]));
                }
            }
        }
        out
    }

    /// Document for the run-time destruction hierarchy. Chunk 0 is the whole object, then come
    /// the clusters, then all pieces in tree order. Leaves lower than `anchor_below` (world y)
    /// are fixed to the world.
    #[must_use]
    pub fn support_desc(&self, anchor_below: Option<f32>) -> SupportHierarchyDesc {
        let groups = self.clusters.as_ref().map_or(0, |c| c.count);
        let first = 1 + groups;
        let label: BTreeMap<u32, u32> = self
            .clusters
            .iter()
            .flat_map(|c| self.top().zip(c.label.iter().copied()))
            .collect();
        let d = self.recipe.density;
        let mut chunks = vec![
            SupportChunk {
                id: 0,
                parent: None,
                stable_id: self.recipe.asset_id,
                centroid: Vec3::ZERO,
                volume: 0.0,
                mass_kg: 0.0,
                anchored: false,
            };
            first as usize
        ];
        for (k, c) in chunks.iter_mut().enumerate().skip(1) {
            c.id = k as u32;
            c.parent = Some(0);
            c.stable_id = self.clusters.as_ref().map_or(0, |c| c.ids[k - 1]);
        }
        let mut fixed = vec![false; self.pieces.len()];
        for i in (0..self.pieces.len()).rev() {
            let p = &self.pieces[i];
            if p.children.is_empty() {
                fixed[i] = anchor_below.is_some_and(|y| p.piece.collider.aabb_min.y <= y);
            }
            if let (true, Some(q)) = (fixed[i], p.parent) {
                fixed[q as usize] = true;
            }
        }
        for (i, p) in self.pieces.iter().enumerate() {
            let parent = match p.parent {
                Some(q) => first + q,
                None => {
                    let g = label.get(&(i as u32)).map_or(0, |l| l + 1);
                    // The group and the whole object get mass and centre from their pieces.
                    for k in BTreeSet::from([0, g]) {
                        let c = &mut chunks[k as usize];
                        c.centroid += p.piece.centroid * p.piece.volume;
                        c.volume += p.piece.volume;
                        c.anchored |= fixed[i];
                    }
                    g
                }
            };
            chunks.push(SupportChunk {
                id: first + i as u32,
                parent: Some(parent),
                stable_id: p.piece.id.0,
                centroid: p.piece.centroid,
                volume: p.piece.volume,
                mass_kg: p.piece.mass,
                anchored: fixed[i],
            });
        }
        for c in &mut chunks[..first as usize] {
            c.centroid /= c.volume.max(1e-30);
            c.mass_kg = c.volume * d;
        }
        let index = self.index_of();
        let graph = self.constraint_graph();
        let impact: BTreeMap<(PieceId, PieceId), f32> = graph
            .constraints
            .values()
            .filter_map(|c| {
                let b = c.b?;
                Some(((c.a.min(b), c.a.max(b)), c.threshold().unwrap_or(-1.0)))
            })
            .collect();
        let (pull, shear) = strength_pa(&self.recipe.material);
        let bonds = self
            .contacts
            .iter()
            .map(|c| {
                let f = self.level_factor(c.level);
                SupportBond {
                    a: first + index[&c.contact.a],
                    b: first + index[&c.contact.b],
                    area: c.contact.area,
                    centroid: c.contact.centroid,
                    normal: c.normal,
                    normal_strength_pa: pull * f,
                    shear_strength_pa: shear * f,
                    impact_strength: impact
                        .get(&(c.contact.a, c.contact.b))
                        .copied()
                        .unwrap_or(-1.0),
                    level: c.level,
                }
            })
            .collect();
        SupportHierarchyDesc { chunks, bonds }
    }
}

/// Starting values for (normal, shear) bond strength of the first level, Pa. Tune per asset.
fn strength_pa(m: &FractureMaterial) -> (f32, f32) {
    match m {
        FractureMaterial::Concrete { .. } => (3.0e6, 4.5e6),
        FractureMaterial::Wood { .. } => (5.0e6, 8.0e6),
        FractureMaterial::Glass { .. } => (40.0e6, 30.0e6),
    }
}

/// Exact shared faces: overlap of the two sides of every cut.
fn leaf_contacts(pieces: &[TreePiece], leaves: &[(u32, Part)], src: &Source) -> Vec<LevelContact> {
    // Cut -> [low side, high side] -> (leaf, triangles).
    type Faces = Vec<(u32, Vec<[DVec3; 3]>)>;
    let mut sides: BTreeMap<u32, [Faces; 2]> = BTreeMap::new();
    for (leaf, part) in leaves {
        let mut faces: BTreeMap<u32, Vec<[DVec3; 3]>> = BTreeMap::new();
        for (t, &tag) in part.tris.iter().zip(&part.tags) {
            if tag & CUT != 0 {
                faces.entry(tag & !CUT).or_default().push(part.tri(t));
            }
        }
        for (cut, tris) in faces {
            // The low side looks along the normal, the high side against it. The whole face
            // decides, because a sliver alone has no reliable direction.
            let n: DVec3 = tris.iter().map(|t| (t[1] - t[0]).cross(t[2] - t[0])).sum();
            let s = usize::from(n.dot(src.cuts[cut as usize].normal) < 0.0);
            sides.entry(cut).or_default()[s].push((*leaf, tris));
        }
    }
    let found: Vec<Vec<((u32, u32), (f64, DVec3, u32, DVec3))>> = sides
        .par_iter()
        .map(|(cut, [low, high])| {
            let info = &src.cuts[*cut as usize];
            let u = info.normal.any_orthonormal_vector();
            let v = info.normal.cross(u);
            let flat = |f: &Faces| -> Vec<(u32, Vec<[DVec2; 3]>, DVec2, DVec2)> {
                f.iter()
                    .map(|(l, t)| {
                        let t: Vec<[DVec2; 3]> = t
                            .iter()
                            .map(|t| t.map(|p| DVec2::new(p.dot(u), p.dot(v))))
                            .collect();
                        let (lo, hi) = t
                            .iter()
                            .flatten()
                            .fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(l, h), &p| {
                                (l.min(p), h.max(p))
                            });
                        (*l, t, lo, hi)
                    })
                    .collect()
            };
            let (low2, high2) = (flat(low), flat(high));
            let mut out = Vec::new();
            for (a, ta, al, ah) in &low2 {
                for (b, tb, bl, bh) in &high2 {
                    if al.cmpgt(*bh).any() || bl.cmpgt(*ah).any() {
                        continue;
                    }
                    let (mut area, mut first) = (0.0, DVec2::ZERO);
                    for x in ta {
                        for y in tb {
                            let o = overlap(*x, *y);
                            area += o.0;
                            first += o.1;
                        }
                    }
                    let extent = (*ah - *al).length().min((*bh - *bl).length());
                    if area > extent * extent * 1e-6 {
                        let c = first / area;
                        let h = low[0].1[0][0].dot(info.normal);
                        let at = u * c.x + v * c.y + info.normal * h;
                        out.push(((*a, *b), (area, at, info.level, info.normal)));
                    }
                }
            }
            out
        })
        .collect();
    let mut acc: BTreeMap<(PieceId, PieceId), (f64, DVec3, u32, DVec3)> = BTreeMap::new();
    for ((a, b), (area, at, level, normal)) in found.into_iter().flatten() {
        let (ia, ib) = (pieces[a as usize].piece.id, pieces[b as usize].piece.id);
        let (key, n) = if ia <= ib {
            ((ia, ib), normal)
        } else {
            ((ib, ia), -normal)
        };
        let e = acc
            .entry(key)
            .or_insert((0.0, DVec3::ZERO, level, DVec3::ZERO));
        e.0 += area;
        e.1 += at * area;
        e.3 += n * area;
    }
    acc.into_iter()
        .map(|((a, b), (area, first, level, n))| LevelContact {
            contact: PieceContact {
                a,
                b,
                area: area as f32,
                centroid: (first / area).as_vec3(),
            },
            normal: n.normalize_or_zero().as_vec3(),
            level,
        })
        .collect()
}

/// Cluster labels.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Clusters {
    /// Cluster per input piece, `0..count`.
    pub label: Vec<u32>,
    pub count: u32,
    /// Stable id per cluster (hash of its smallest piece id).
    pub ids: Vec<u64>,
    /// Pieces taken out of their cluster on purpose.
    pub detached: Vec<bool>,
}

/// Cluster the pieces of a flat set: label by the nearest jittered grid point, take out a
/// random share, then split every label into link-connected parts.
#[must_use]
pub fn cluster_pieces(set: &FractureSet, spec: &ClusterSpec) -> Clusters {
    let ids: Vec<PieceId> = set.pieces.iter().map(|p| p.id).collect();
    let centers: Vec<Vec3> = set.pieces.iter().map(|p| p.centroid).collect();
    let place: BTreeMap<PieceId, usize> = ids.iter().enumerate().map(|(i, &p)| (p, i)).collect();
    let links: Vec<(usize, usize)> = set
        .contacts
        .iter()
        .filter_map(|c| Some((*place.get(&c.a)?, *place.get(&c.b)?)))
        .collect();
    cluster_points(&ids, &centers, &links, spec)
}

fn cluster_points(
    ids: &[PieceId],
    centers: &[Vec3],
    links: &[(usize, usize)],
    spec: &ClusterSpec,
) -> Clusters {
    let size = if spec.size.is_finite() {
        spec.size.max(1e-4)
    } else {
        1.0
    };
    let jitter = if spec.jitter.is_finite() {
        spec.jitter.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let unit = |parts: &[u64], k: u32| {
        let h = stable_hash64(parts).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        ((h ^ (h >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9) >> (k * 20) & 0xf_ffff) as f32
            / 1_048_576.0
    };
    let cell_label = |p: Vec3| {
        let base = (p / size).floor();
        let mut best = (f32::INFINITY, [0i64; 3]);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let c = [base.x as i64 + dx, base.y as i64 + dy, base.z as i64 + dz];
                    let key = [spec.seed, c[0] as u64, c[1] as u64, c[2] as u64];
                    let off = Vec3::new(unit(&key, 0), unit(&key, 1), unit(&key, 2)) - 0.5;
                    let at = Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32) + 0.5 + off * jitter;
                    let d = (at * size).distance_squared(p);
                    if d < best.0 {
                        best = (d, c);
                    }
                }
            }
        }
        best.1
    };
    let detached: Vec<bool> = ids
        .iter()
        .map(|id| unit(&[spec.seed, id.0, 77], 0) < spec.detach)
        .collect();
    let cell: Vec<[i64; 3]> = centers.iter().map(|&p| cell_label(p)).collect();
    // Union only linked pieces with the same label.
    let mut root: Vec<usize> = (0..ids.len()).collect();
    fn find(r: &mut [usize], mut i: usize) -> usize {
        while r[i] != i {
            r[i] = r[r[i]];
            i = r[i];
        }
        i
    }
    for &(a, b) in links {
        if !detached[a] && !detached[b] && cell[a] == cell[b] {
            let (x, y) = (find(&mut root, a), find(&mut root, b));
            root[x.max(y)] = x.min(y);
        }
    }
    let mut dense: BTreeMap<usize, u32> = BTreeMap::new();
    let mut label = Vec::with_capacity(ids.len());
    let mut low: Vec<PieceId> = Vec::new();
    for (i, &id) in ids.iter().enumerate() {
        let r = find(&mut root, i);
        let next = dense.len() as u32;
        let l = *dense.entry(r).or_insert(next);
        if l == next && low.len() == l as usize {
            low.push(id);
        }
        low[l as usize] = low[l as usize].min(id);
        label.push(l);
    }
    Clusters {
        count: dense.len() as u32,
        ids: low.iter().map(|p| stable_hash64(&[p.0, 0xc1])).collect(),
        label,
        detached,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fracture_asset::box_geo;

    fn wall_geo() -> GeoDetail {
        box_geo(Vec3::new(3.0, 0.0, -0.15), Vec3::new(5.0, 2.0, 0.15))
    }

    pub(super) fn wall_recipe() -> FractureRecipe {
        FractureRecipe {
            levels: (0..3)
                .map(|seed| FractureLevel {
                    sites: 5,
                    ratio: 1.0,
                    seed,
                })
                .collect(),
            ..FractureRecipe::new(11, FractureMaterial::concrete(), 1)
        }
    }

    #[test]
    fn three_levels_add_up_and_ids_repeat() {
        let geo = wall_geo();
        let a = FractureTree::build(&geo, &wall_recipe()).unwrap();
        eprintln!("{:?}", a.report);
        assert_eq!(a.top().count(), 5);
        assert_eq!((a.report.leaves, a.report.pieces), (125, 155));
        // Repeated cutting must not pile up slivers: a cell has about 15 faces.
        let tris: usize = a.leaf_set().pieces.iter().map(|p| p.polygons.len()).sum();
        eprintln!("{} triangles per leaf", tris / 125);
        assert!(tris < 125 * 60, "{tris}");
        assert!((a.source_volume - 1.2).abs() < 1e-5);
        // Volume tree: every parent, and the root.
        let sum: f64 = a
            .top()
            .map(|i| f64::from(a.pieces[i as usize].piece.volume))
            .sum();
        assert!((sum / 1.2 - 1.0).abs() < 1e-4);
        for p in a.pieces.iter().filter(|p| !p.children.is_empty()) {
            let s: f64 = p
                .children
                .iter()
                .map(|&c| f64::from(a.pieces[c as usize].piece.volume))
                .sum();
            assert!((s / f64::from(p.piece.volume) - 1.0).abs() < 1e-4);
            // Mass centre follows as well.
            let c: Vec3 = p
                .children
                .iter()
                .map(|&c| &a.pieces[c as usize].piece)
                .map(|q| q.centroid * q.volume)
                .sum::<Vec3>()
                / p.piece.volume;
            assert!(c.distance(p.piece.centroid) < 1e-3);
        }
        for _ in 0..10 {
            assert_eq!(FractureTree::build(&geo, &wall_recipe()).unwrap(), a);
        }
        let ids: BTreeSet<PieceId> = a.pieces.iter().map(|p| p.piece.id).collect();
        assert_eq!(ids.len(), a.pieces.len());
        // Every leaf surface is closed.
        for p in a.leaf_set().pieces {
            let mut n = Vec3::ZERO;
            for q in &p.polygons {
                n += (q.verts[1] - q.verts[0]).cross(q.verts[2] - q.verts[0]);
            }
            assert!(n.length() < 1e-4, "{n}");
        }
    }

    #[test]
    fn contacts_cover_the_cut_faces_exactly() {
        let t = FractureTree::build(&wall_geo(), &wall_recipe()).unwrap();
        // Total interior face area of the leaves = twice the total contact area.
        let set = t.leaf_set();
        let inner: f64 = set
            .pieces
            .iter()
            .flat_map(|p| &p.polygons)
            .filter(|q| q.interior)
            .map(|q| {
                f64::from(
                    (q.verts[1] - q.verts[0])
                        .cross(q.verts[2] - q.verts[0])
                        .length(),
                ) * 0.5
            })
            .sum();
        let shared: f64 = t.contacts.iter().map(|c| f64::from(c.contact.area)).sum();
        assert!(
            (shared * 2.0 / inner - 1.0).abs() < 2e-3,
            "{shared} {inner}"
        );
        // Normals point from a to b.
        let at: BTreeMap<PieceId, Vec3> = set.pieces.iter().map(|p| (p.id, p.centroid)).collect();
        for c in &t.contacts {
            assert!((at[&c.contact.b] - at[&c.contact.a]).dot(c.normal) > 0.0);
        }
        // Strength per area rises five times per level.
        let g = t.constraint_graph();
        assert_eq!(g.constraints.len(), t.contacts.len());
        let groups = g.groups();
        assert_eq!(groups.len(), 3);
        for c in &t.contacts {
            let k = g
                .constraints
                .values()
                .find(|k| k.a == c.contact.a && k.b == Some(c.contact.b))
                .unwrap();
            let want = 400.0 * c.contact.area * 5f32.powi(c.level as i32);
            assert!((k.threshold().unwrap() / want - 1.0).abs() < 1e-4);
            assert_eq!(k.group, format!("glue_L{}", c.level));
        }
    }

    #[test]
    fn ratio_leaves_part_of_a_level_uncut() {
        let mut r = wall_recipe();
        r.levels = vec![
            FractureLevel {
                sites: 60,
                ratio: 1.0,
                seed: 4,
            },
            FractureLevel {
                sites: 4,
                ratio: 0.5,
                seed: 5,
            },
        ];
        let t = FractureTree::build(&wall_geo(), &r).unwrap();
        let cut = t.pieces.iter().filter(|p| !p.children.is_empty()).count();
        assert!((20..=40).contains(&cut), "{cut}");
        assert_eq!(t.top().count(), 60);
        assert!(t.report.volume_error < 1e-6);
        // Changing only the second seed keeps the first level.
        r.levels[1].seed = 6;
        let u = FractureTree::build(&wall_geo(), &r).unwrap();
        let ids = |t: &FractureTree| {
            t.top()
                .map(|i| t.pieces[i as usize].piece.id)
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(&t), ids(&u));
        assert_ne!(t.pieces.len(), u.pieces.len());
    }

    /// U shape: a base with two arms.
    #[test]
    fn cells_of_a_concave_source_are_split_into_connected_pieces() {
        let mut g = GeoDetail::new();
        let outline = [
            [0.0, 0.0],
            [3.0, 0.0],
            [3.0, 3.0],
            [2.0, 3.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [1.0, 3.0],
            [0.0, 3.0f32],
        ];
        let n = outline.len() as u32;
        for z in [0.0, 1.0] {
            for [x, y] in outline {
                g.add_point(Vec3::new(x, y, z));
            }
        }
        let uv = vec![[0.0; 2]; n as usize];
        let front: Vec<u32> = (0..n).map(|i| n + i).collect();
        let back: Vec<u32> = (0..n).rev().collect();
        g.add_polygon(&front, &uv, None, 1, false);
        g.add_polygon(&back, &uv, None, 1, false);
        for i in 0..n {
            let j = (i + 1) % n;
            g.add_polygon(&[i, j, n + j, n + i], &uv[..4], None, 1, false);
        }
        let (part, _) = load_source(&g);
        assert!((part.volume() - 7.0).abs() < 1e-9);
        let one = shatter(&part, PieceId(1), &[Vec3::new(1.5, 0.5, 0.5)]);
        assert_eq!(one.0.len(), 1);
        // The plane y = 2 crosses both arms: base and two tips.
        let sites = [Vec3::new(1.5, 1.0, 0.5), Vec3::new(1.5, 3.0, 0.5)];
        let (cells, ..) = shatter(&part, PieceId(1), &sites);
        assert_eq!(cells.len(), 3);
        let mut v: Vec<f64> = cells.iter().map(|c| c.part.volume()).collect();
        v.sort_by(f64::total_cmp);
        for (got, want) in v.iter().zip([1.0, 1.0, 5.0]) {
            assert!((got - want).abs() < 1e-6, "{v:?}");
        }
        let ids: BTreeSet<PieceId> = cells.iter().map(|c| c.id).collect();
        assert_eq!(ids.len(), 3);
        // A bent source cooks through the whole path without losing volume.
        let r = FractureRecipe { ..wall_recipe() };
        let t = FractureTree::build(&g, &r).unwrap();
        assert!(t.report.volume_error < 1e-6, "{:?}", t.report);
    }

    #[test]
    fn clusters_are_connected_and_the_detached_share_holds() {
        let mut r = wall_recipe();
        r.levels = vec![FractureLevel {
            sites: 500,
            ratio: 1.0,
            seed: 2,
        }];
        let geo = box_geo(Vec3::ZERO, Vec3::new(4.0, 3.0, 2.0));
        let t = FractureTree::build(&geo, &r).unwrap();
        let set = t.leaf_set();
        assert_eq!(set.pieces.len(), 500);
        let spec = ClusterSpec::default();
        let c = cluster_pieces(&set, &spec);
        let share = c.detached.iter().filter(|d| **d).count() as f32 / 500.0;
        eprintln!("{} clusters, detached {share}", c.count);
        assert!((share - spec.detach).abs() < 0.03, "{share}");
        // Connected: flood every cluster over links inside it.
        let place: BTreeMap<PieceId, usize> = set
            .pieces
            .iter()
            .enumerate()
            .map(|(i, p)| (p.id, i))
            .collect();
        for l in 0..c.count {
            let members: Vec<usize> = (0..500).filter(|&i| c.label[i] == l).collect();
            let mut seen = BTreeSet::from([members[0]]);
            loop {
                let before = seen.len();
                for k in &set.contacts {
                    let (a, b) = (place[&k.a], place[&k.b]);
                    if c.label[a] == l
                        && c.label[b] == l
                        && (seen.contains(&a) || seen.contains(&b))
                    {
                        seen.extend([a, b]);
                    }
                }
                if seen.len() == before {
                    break;
                }
            }
            assert_eq!(seen.len(), members.len());
            if members.len() > 1 {
                assert!(members.iter().all(|&m| !c.detached[m]));
            }
        }
        // Real bundles: far fewer groups than pieces.
        assert!(c.count < 250, "{}", c.count);
        assert_eq!(cluster_pieces(&set, &spec), c);
    }

    #[test]
    fn desc_is_valid_and_operator_writes_the_ids() {
        let mut r = wall_recipe();
        r.clusters = Some(ClusterSpec {
            size: 0.8,
            ..Default::default()
        });
        let geo = wall_geo();
        let t = FractureTree::build(&geo, &r).unwrap();
        let d = t.support_desc(Some(0.01));
        d.validate().unwrap();
        assert_eq!(d.chunks[0].parent, None);
        assert!((d.chunks[0].mass_kg - 1.2 * 2400.0).abs() < 0.5);
        assert!((d.chunks[0].centroid - Vec3::new(4.0, 1.0, 0.0)).length() < 1e-3);
        assert!(d.chunks.iter().filter(|c| c.anchored).count() > 2);
        assert_eq!(d.bonds.len(), t.contacts.len());
        let mut dag = crate::sop_dag::SopDag::new();
        let input = dag.add_node("in", crate::sop_dag::SopOp::InputPort { port_index: 0 });
        let op = crate::sop_dag::SopOp::RbdMaterialFracture {
            recipe: Box::new(r.clone()),
        };
        let f = dag.add_node("f", op);
        dag.connect(input, 0, f, 0).unwrap();
        dag.set_display_node(f).unwrap();
        let out = dag
            .cook(
                &mut crate::sop_dag::SopCache::new(),
                &[std::sync::Arc::new(geo)],
                &crate::wrangle_vm::WrangleEvalContext::default(),
            )
            .unwrap();
        for name in ["fracture_piece_id", "fracture_parent_id", "cluster_id"] {
            let AttrColumn::I32(c) = &out.prim_attrs[name] else {
                panic!()
            };
            assert!(c.iter().all(|v| v >= 0), "{name}");
        }
    }

    #[test]
    fn bad_input_is_refused_with_a_fix() {
        let geo = wall_geo();
        let with = |f: &dyn Fn(&mut FractureRecipe)| {
            let mut r = wall_recipe();
            f(&mut r);
            FractureTree::build(&geo, &r).unwrap_err()
        };
        assert!(matches!(
            with(&|r| r.levels = vec![
                FractureLevel {
                    sites: 500,
                    ..Default::default()
                };
                3
            ]),
            FractureError::TooManyPieces { .. }
        ));
        assert!(
            with(&|r| r.levels[0].ratio = f32::NAN)
                .to_string()
                .contains("0 to 1")
        );
        assert!(matches!(
            with(&|r| r.level_strength_multiplier = 0.0),
            FractureError::BadParameter { .. }
        ));
        assert_eq!(
            FractureTree::build(&GeoDetail::new(), &wall_recipe()).unwrap_err(),
            FractureError::NoVolume
        );
    }

    #[test]
    #[ignore = "timing, run in release"]
    fn level_timing() {
        let geo = wall_geo();
        let mut best = f64::INFINITY;
        for _ in 0..10 {
            let t = std::time::Instant::now();
            let tree = FractureTree::build(&geo, &wall_recipe()).unwrap();
            assert_eq!(tree.report.leaves, 125);
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        eprintln!("125 leaves in 3 levels: {best:.2} ms");
        assert!(best < 50.0);
    }
}
