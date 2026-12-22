// SPDX-License-Identifier: MPL-2.0
//! RBD material fracture asset (portfolio row T05).
//!
//! [`FractureSet`] wraps the existing SOP Voronoi kernel
//! (`sop_dag::eval_voronoi_fracture`) with a game-ready asset contract:
//!
//! - material presets that shape the cell sites (clustered concrete, grain-aligned
//!   wood splinters, radial/concentric glass around an impact point);
//! - stable [`PieceId`]s hashed from the asset id and the quantised site position
//!   (independent of site order, so a recook or a re-ordered site list keeps ids);
//! - interior faces tagged with an interior material and planar interior UVs;
//! - per-piece convex collider proxy (bounded support-point cloud for a hull builder);
//! - mass, centre of mass and inertia from density by the divergence theorem, with a
//!   mass ledger against the intact source;
//! - shared-face adjacency feeding [`ConstraintGraph::from_adjacency`];
//! - two detail levels: near (per-piece local meshes + rest transforms) and far
//!   (one baked mesh carrying the same piece ids), with an exact rest-pose match so
//!   swapping levels has no id or position jump.
//!
//! Own design; SideFX manual pages were read for vocabulary only.

use std::collections::BTreeMap;

use bevy_math::{Mat3, Vec3};
use serde::{Deserialize, Serialize};

use crate::constraint_graph::{
    ConstraintGraph, GlueDefaults, PieceContact, PieceId, RigidBodyDesc, stable_hash64,
};
use crate::geo_detail::{AttrColumn, GeoDetail, GeoPrimKind};
use crate::sop_dag::eval_voronoi_fracture;

/// Material preset that decides where Voronoi sites go.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum FractureMaterial {
    /// Clustered cells: `clusters` centres, each with `per_cluster` sites within
    /// `cluster_radius` (fraction of the bounds diagonal). Gives chunky debris with
    /// fine crumbs near cluster centres.
    Concrete {
        clusters: u32,
        per_cluster: u32,
        cluster_radius: f32,
    },
    /// Splinters along `grain` (world axis): few sites along the grain, many across,
    /// so cells are long thin slivers.
    Wood {
        grain: Vec3,
        along: u32,
        across: u32,
    },
    /// Radial wedges and concentric rings around `impact` (world point) in the pane
    /// plane (the bounds' thinnest axis is the pane normal). Rings get finer near the
    /// impact (geometric spacing).
    Glass {
        impact: Vec3,
        rings: u32,
        spokes: u32,
    },
}

impl FractureMaterial {
    /// Named presets.
    #[must_use]
    pub fn concrete() -> Self {
        Self::Concrete {
            clusters: 4,
            per_cluster: 4,
            cluster_radius: 0.12,
        }
    }

    #[must_use]
    pub fn wood(grain: Vec3) -> Self {
        Self::Wood {
            grain,
            along: 2,
            across: 9,
        }
    }

    #[must_use]
    pub fn glass(impact: Vec3) -> Self {
        Self::Glass {
            impact,
            rings: 3,
            spokes: 7,
        }
    }

    /// Typical density (kg/m^3) for the preset family.
    #[must_use]
    pub const fn default_density(&self) -> f32 {
        match self {
            Self::Concrete { .. } => 2400.0,
            Self::Wood { .. } => 600.0,
            Self::Glass { .. } => 2500.0,
        }
    }
}

/// Fracture recipe (serialisable asset parameters).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FractureRecipe {
    /// Stable asset id mixed into every piece id.
    pub asset_id: u64,
    pub material: FractureMaterial,
    pub seed: u64,
    /// kg/m^3.
    pub density: f32,
    pub interior_material_id: u32,
    /// Interior UV texels per metre (planar projection scale).
    pub interior_uv_scale: f32,
    pub glue: GlueDefaults,
    /// Max support points kept per convex proxy.
    pub max_proxy_points: usize,
    /// Distance (m) beyond which the far baked level is used.
    pub far_distance: f32,
    /// Nested fracture levels, coarse to fine (see [`crate::fracture_levels`]). Empty: one flat
    /// level of the material pattern.
    #[serde(default)]
    pub levels: Vec<crate::fracture_levels::FractureLevel>,
    /// Strength of the links made by level k: base x multiplier^k. Above 1 the object breaks
    /// big pieces first.
    #[serde(default = "default_level_multiplier")]
    pub level_strength_multiplier: f32,
    /// Group the coarsest pieces into clusters.
    #[serde(default)]
    pub clusters: Option<crate::fracture_levels::ClusterSpec>,
}

const fn default_level_multiplier() -> f32 {
    5.0
}

impl FractureRecipe {
    #[must_use]
    pub fn new(asset_id: u64, material: FractureMaterial, seed: u64) -> Self {
        Self {
            asset_id,
            material,
            seed,
            density: material.default_density(),
            interior_material_id: 900,
            interior_uv_scale: 1.0,
            glue: GlueDefaults::default(),
            max_proxy_points: 24,
            far_distance: 30.0,
            levels: Vec::new(),
            level_strength_multiplier: default_level_multiplier(),
            clusters: None,
        }
    }
}

pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    pub(crate) fn f(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32) / 16_777_216.0
    }
    fn sym(&mut self) -> f32 {
        self.f() * 2.0 - 1.0
    }
}

fn basis(n: Vec3) -> (Vec3, Vec3) {
    let t = if n.x.abs() < 0.57 { Vec3::X } else { Vec3::Y };
    let u = n.cross(t).normalize_or_zero();
    (u, n.cross(u))
}

/// Generate material-shaped Voronoi sites inside `[bmin, bmax]`.
#[must_use]
pub fn material_sites(material: &FractureMaterial, seed: u64, bmin: Vec3, bmax: Vec3) -> Vec<Vec3> {
    let mut rng = Rng::new(seed);
    let ext = (bmax - bmin).max(Vec3::splat(1e-3));
    let inside = |p: Vec3| p.clamp(bmin + ext * 0.01, bmax - ext * 0.01);
    let mut sites = Vec::new();
    match *material {
        FractureMaterial::Concrete {
            clusters,
            per_cluster,
            cluster_radius,
        } => {
            let r = ext.length() * cluster_radius;
            for _ in 0..clusters.max(1) {
                let c = bmin + Vec3::new(rng.f(), rng.f(), rng.f()) * ext;
                for _ in 0..per_cluster.max(1) {
                    let o = Vec3::new(rng.sym(), rng.sym(), rng.sym()) * r;
                    sites.push(inside(c + o));
                }
            }
        }
        FractureMaterial::Wood {
            grain,
            along,
            across,
        } => {
            let g = grain.normalize_or_zero();
            let (u, v) = basis(g);
            let center = (bmin + bmax) * 0.5;
            let half = |d: Vec3| (ext * 0.5).dot(d.abs());
            let (hg, hu, hv) = (half(g), half(u), half(v));
            let n_across = across.max(1);
            let side = (n_across as f32).sqrt().ceil() as u32;
            for ia in 0..along.max(1) {
                for k in 0..n_across {
                    let (iu, iv) = (k % side, k / side);
                    let fg = (ia as f32 + 0.5 + 0.3 * rng.sym()) / along.max(1) as f32;
                    let fu = (iu as f32 + 0.5 + 0.35 * rng.sym()) / side as f32;
                    let fv = (iv as f32 + 0.5 + 0.35 * rng.sym()) / side as f32;
                    let p = center
                        + g * (fg * 2.0 - 1.0) * hg
                        + u * (fu * 2.0 - 1.0) * hu
                        + v * (fv * 2.0 - 1.0) * hv;
                    sites.push(inside(p));
                }
            }
        }
        FractureMaterial::Glass {
            impact,
            rings,
            spokes,
        } => {
            // Pane normal = thinnest axis of the bounds.
            let axis = if ext.x <= ext.y && ext.x <= ext.z {
                Vec3::X
            } else if ext.y <= ext.z {
                Vec3::Y
            } else {
                Vec3::Z
            };
            let (u, v) = basis(axis);
            let center = (bmin + bmax) * 0.5;
            let rmax = ext.length();
            let mid = center.dot(axis);
            let imp = impact - axis * (impact.dot(axis) - mid);
            sites.push(inside(imp));
            let rings = rings.max(1);
            for ring in 0..rings {
                // Geometric spacing: finer near the impact.
                let r = rmax * 0.08 * 2.6f32.powi(ring as i32);
                let n = spokes.max(3) + ring * 2;
                let phase = rng.f() * std::f32::consts::TAU;
                for s in 0..n {
                    let a =
                        phase + std::f32::consts::TAU * (s as f32 + 0.25 * rng.sym()) / n as f32;
                    let rr = r * (1.0 + 0.15 * rng.sym());
                    let p = imp + (u * a.cos() + v * a.sin()) * rr;
                    let lo = bmin.dot(u).min(bmax.dot(u));
                    let hi = bmin.dot(u).max(bmax.dot(u));
                    let lo2 = bmin.dot(v).min(bmax.dot(v));
                    let hi2 = bmin.dot(v).max(bmax.dot(v));
                    let (pu, pv) = (p.dot(u), p.dot(v));
                    if pu > lo && pu < hi && pv > lo2 && pv < hi2 {
                        sites.push(p);
                    }
                }
            }
        }
    }
    // Drop near-duplicate sites deterministically (keep first).
    let mut out: Vec<Vec3> = Vec::with_capacity(sites.len());
    let eps = ext.length() * 1e-4;
    for s in sites {
        if out.iter().all(|o| o.distance(s) > eps) {
            out.push(s);
        }
    }
    out
}

fn quantise(v: f32) -> u64 {
    (v * 10_000.0).round() as i64 as u64
}

/// Stable piece id from asset id + quantised (0.1 mm) site position.
#[must_use]
pub fn piece_id_for_site(asset_id: u64, site: Vec3) -> PieceId {
    PieceId(stable_hash64(&[
        asset_id,
        quantise(site.x),
        quantise(site.y),
        quantise(site.z),
    ]))
}

/// One polygon of a piece (world rest pose).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PiecePoly {
    pub verts: Vec<Vec3>,
    pub uvs: Vec<[f32; 2]>,
    pub material_id: u32,
    pub interior: bool,
}

/// Convex collider proxy: support points (world rest pose) for a hull builder
/// (e.g. the rapier backend's convex hull) plus a conservative AABB.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConvexProxy {
    pub points: Vec<Vec3>,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
}

impl ConvexProxy {
    /// Reduce `pts` to at most `max_points` support points. Hull vertices alone are kept when
    /// they fit the budget (no loss); otherwise the axis extremes come first, then always the
    /// point farthest outside the hull so far. Flat clouds use farthest-point spacing.
    #[must_use]
    pub fn from_points(pts: &[Vec3], max_points: usize) -> Self {
        let mut aabb_min = Vec3::splat(f32::INFINITY);
        let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
        for &p in pts {
            aabb_min = aabb_min.min(p);
            aabb_max = aabb_max.max(p);
        }
        let mut uniq: Vec<Vec3> = Vec::new();
        for &p in pts {
            if uniq.iter().all(|q| q.distance_squared(p) > 1e-12) {
                uniq.push(p);
            }
        }
        let cap = max_points.max(6);
        if uniq.len() <= cap {
            return Self {
                points: uniq,
                aabb_min,
                aabb_max,
            };
        }
        let full = crate::convex_hull::ConvexHull::from_vec3(&uniq, 0.0, usize::MAX);
        if let Some(h) = &full {
            uniq = h.points.iter().map(|p| p.as_vec3()).collect();
            if uniq.len() <= cap {
                return Self {
                    points: uniq,
                    aabb_min,
                    aabb_max,
                };
            }
        }
        // Keep the six axis extremes first, then fill.
        let mut chosen: Vec<usize> = Vec::new();
        for axis in 0..3 {
            for sign in [1.0f32, -1.0] {
                let best = (0..uniq.len())
                    .max_by(|&i, &j| {
                        (uniq[i][axis] * sign)
                            .partial_cmp(&(uniq[j][axis] * sign))
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then(j.cmp(&i))
                    })
                    .unwrap_or(0);
                if !chosen.contains(&best) {
                    chosen.push(best);
                }
            }
        }
        let mut dist: Vec<f32> = uniq
            .iter()
            .map(|p| {
                chosen
                    .iter()
                    .map(|&c| uniq[c].distance_squared(*p))
                    .fold(f32::INFINITY, f32::min)
            })
            .collect();
        while full.is_some() && chosen.len() < cap {
            let now: Vec<Vec3> = chosen.iter().map(|&i| uniq[i]).collect();
            let Some(h) = crate::convex_hull::ConvexHull::from_vec3(&now, 0.0, usize::MAX) else {
                break;
            };
            let Some((d, i)) = (0..uniq.len())
                .map(|i| (h.plane_distance(uniq[i].as_dvec3()), i))
                .max_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)))
            else {
                break;
            };
            if d <= 1e-7 || chosen.contains(&i) {
                break;
            }
            chosen.push(i);
            dist[i] = 0.0;
        }
        while (full.is_none() || chosen.len() < 4) && chosen.len() < cap {
            let mut best = 0;
            for i in 1..uniq.len() {
                if dist[i] > dist[best] {
                    best = i;
                }
            }
            if dist[best] <= 0.0 {
                break;
            }
            chosen.push(best);
            for (i, d) in dist.iter_mut().enumerate() {
                *d = d.min(uniq[i].distance_squared(uniq[best]));
            }
        }
        chosen.sort_unstable();
        Self {
            points: chosen.into_iter().map(|i| uniq[i]).collect(),
            aabb_min,
            aabb_max,
        }
    }
}

/// One fracture piece.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FracturePiece {
    pub id: PieceId,
    pub site: Vec3,
    pub polygons: Vec<PiecePoly>,
    /// m^3.
    pub volume: f32,
    /// kg.
    pub mass: f32,
    /// Centre of mass (world rest pose).
    pub centroid: Vec3,
    /// Inertia tensor about the centre of mass, world axes, kg*m^2.
    pub inertia: Mat3,
    pub collider: ConvexProxy,
    /// Convex parts for a piece that one hull does not fit. Empty: use `collider` alone.
    #[serde(default)]
    pub compound: Vec<ConvexProxy>,
}

impl FracturePiece {
    /// Convex parts to give to a solver.
    #[must_use]
    pub fn collision_parts(&self) -> &[ConvexProxy] {
        if self.compound.is_empty() {
            std::slice::from_ref(&self.collider)
        } else {
            &self.compound
        }
    }
}

/// Mass conservation receipt.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MassLedger {
    pub source_volume: f32,
    pub pieces_volume: f32,
    pub source_mass: f32,
    pub pieces_mass: f32,
    /// |pieces - source| / source.
    pub relative_error: f32,
}

/// Detail level of a fracture asset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FractureLod {
    /// Individual simulated shards.
    Near,
    /// One baked mesh (piece ids kept per primitive).
    Far,
}

/// Near-level piece: mesh in piece-local space (origin = centre of mass) plus the
/// rest translation.
#[derive(Clone, Debug, PartialEq)]
pub struct NearPiece {
    pub id: PieceId,
    pub rest_translation: Vec3,
    pub local: GeoDetail,
}

/// Fractured, mass-checked destruction asset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FractureSet {
    pub recipe: FractureRecipe,
    /// Sorted by id.
    pub pieces: Vec<FracturePiece>,
    /// Shared interior faces (a < b).
    pub contacts: Vec<PieceContact>,
    pub source_volume: f32,
}

/// Signed volume, first moment and second moment (covariance about origin) of a
/// closed polygon soup (fan-triangulated).
pub(crate) fn mass_props(polys: &[Vec<Vec3>]) -> (f32, Vec3, Mat3) {
    let canon = Mat3::from_cols(
        Vec3::new(2.0, 1.0, 1.0),
        Vec3::new(1.0, 2.0, 1.0),
        Vec3::new(1.0, 1.0, 2.0),
    ) * (1.0 / 120.0);
    let mut vol = 0.0f32;
    let mut first = Vec3::ZERO;
    let mut cov = Mat3::ZERO;
    for p in polys {
        if p.len() < 3 {
            continue;
        }
        for i in 1..p.len() - 1 {
            let (a, b, c) = (p[0], p[i], p[i + 1]);
            let det = a.dot(b.cross(c));
            vol += det / 6.0;
            first += (a + b + c) * (det / 24.0);
            let m = Mat3::from_cols(a, b, c);
            cov += m * canon * m.transpose() * det;
        }
    }
    (vol, first, cov)
}

pub(crate) fn newell(verts: &[Vec3]) -> Vec3 {
    let mut n = Vec3::ZERO;
    for i in 0..verts.len() {
        let (a, b) = (verts[i], verts[(i + 1) % verts.len()]);
        n += Vec3::new(
            (a.y - b.y) * (a.z + b.z),
            (a.z - b.z) * (a.x + b.x),
            (a.x - b.x) * (a.y + b.y),
        );
    }
    n * 0.5 // length = area
}

pub(crate) fn planar_uv(v: Vec3, n: Vec3, scale: f32) -> [f32; 2] {
    let a = n.abs();
    if a.x >= a.y && a.x >= a.z {
        [v.y * scale, v.z * scale]
    } else if a.y >= a.z {
        [v.x * scale, v.z * scale]
    } else {
        [v.x * scale, v.y * scale]
    }
}

pub(crate) fn polys_of(geo: &GeoDetail) -> Vec<(usize, Vec<Vec3>, u32)> {
    let mats = geo.prim_attrs.get("material_id");
    let mut out = Vec::new();
    for (pi, prim) in geo.primitives.iter().enumerate() {
        if let GeoPrimKind::Polygon {
            vert_start,
            vert_count,
        } = *prim
        {
            let verts = (0..vert_count as usize)
                .map(|k| geo.point_position(geo.vertex_point_ref(vert_start as usize + k) as usize))
                .collect();
            let mat = match mats {
                Some(AttrColumn::U32(c)) => c.get_or_default(pi),
                _ => 0,
            };
            out.push((pi, verts, mat));
        }
    }
    out
}

impl FractureSet {
    /// Fracture `src` (closed polygon mesh) with `recipe`.
    #[must_use]
    pub fn build(src: &GeoDetail, recipe: &FractureRecipe) -> Self {
        let (bmin, bmax) = src.bounding_box();
        let sites = material_sites(&recipe.material, recipe.seed, bmin, bmax);
        Self::build_with_sites(src, recipe, &sites)
    }

    /// Fracture with explicit sites (custom cutters / tests).
    #[must_use]
    pub fn build_with_sites(src: &GeoDetail, recipe: &FractureRecipe, sites: &[Vec3]) -> Self {
        let src_polys: Vec<Vec<Vec3>> = polys_of(src).into_iter().map(|p| p.1).collect();
        let (sv, _, _) = mass_props(&src_polys);
        let source_volume = sv.abs();

        let mut site_geo = GeoDetail::new();
        for &s in sites {
            site_geo.add_point(s);
        }
        let shattered = eval_voronoi_fracture(
            src,
            Some(&site_geo),
            sites.len(),
            recipe.seed,
            recipe.interior_material_id,
            0.0,
        );
        let piece_col = shattered.prim_attrs.get("fracture_piece_id");
        let mut by_site: BTreeMap<usize, Vec<(Vec<Vec3>, u32)>> = BTreeMap::new();
        for (pi, verts, mat) in polys_of(&shattered) {
            let site = match piece_col {
                Some(AttrColumn::I32(c)) => c.get_or_default(pi).max(0) as usize,
                _ => 0,
            };
            by_site.entry(site).or_default().push((verts, mat));
        }

        let mut pieces = Vec::new();
        let mut cap_faces: Vec<(usize, Vec3, Vec3, f32)> = Vec::new(); // site, centroid, normal, area
        for (si, polys) in by_site {
            let Some(&site) = sites.get(si) else { continue };
            let raw: Vec<Vec<Vec3>> = polys.iter().map(|p| p.0.clone()).collect();
            let (mut vol, mut first, mut cov) = mass_props(&raw);
            if vol < 0.0 {
                vol = -vol;
                first = -first;
                cov *= -1.0;
            }
            if vol <= 1e-12 {
                continue;
            }
            let com = first / vol;
            let cov_c = cov - Mat3::from_cols(com * com.x, com * com.y, com * com.z) * vol;
            let tr = cov_c.x_axis.x + cov_c.y_axis.y + cov_c.z_axis.z;
            let inertia = (Mat3::from_diagonal(Vec3::splat(tr)) - cov_c) * recipe.density;
            let mut all_pts = Vec::new();
            let mut out_polys = Vec::new();
            for (verts, mat) in polys {
                let interior = mat == recipe.interior_material_id;
                let n = newell(&verts);
                let area = n.length();
                let nn = n.normalize_or_zero();
                if interior && area > 0.0 {
                    let c = verts.iter().copied().sum::<Vec3>() / verts.len() as f32;
                    cap_faces.push((si, c, nn, area));
                }
                let uvs = verts
                    .iter()
                    .map(|&v| planar_uv(v, nn, recipe.interior_uv_scale))
                    .collect();
                all_pts.extend_from_slice(&verts);
                out_polys.push(PiecePoly {
                    verts,
                    uvs,
                    material_id: mat,
                    interior,
                });
            }
            pieces.push((
                si,
                FracturePiece {
                    id: piece_id_for_site(recipe.asset_id, site),
                    site,
                    polygons: out_polys,
                    volume: vol,
                    mass: vol * recipe.density,
                    centroid: com,
                    inertia,
                    collider: ConvexProxy::from_points(&all_pts, recipe.max_proxy_points),
                    compound: Vec::new(),
                },
            ));
        }

        // Adjacency: an interior face of piece i lies on the bisector plane of
        // (site_i, site_j) and faces site_j.
        let scale = (bmax_of(&src_polys) - bmin_of(&src_polys))
            .length()
            .max(1e-3);
        let id_of: BTreeMap<usize, PieceId> = pieces.iter().map(|(si, p)| (*si, p.id)).collect();
        let mut acc: BTreeMap<(PieceId, PieceId), (f32, Vec3)> = BTreeMap::new();
        for (si, c, n, area) in cap_faces {
            let s_i = sites[si];
            let mut best: Option<(f32, usize)> = None;
            for (sj, &s_j) in sites.iter().enumerate() {
                if sj == si || !id_of.contains_key(&sj) {
                    continue;
                }
                let d = (s_j - s_i).normalize_or_zero();
                if d.dot(n).abs() < 0.995 {
                    continue;
                }
                let off = (c - (s_i + s_j) * 0.5).dot(d).abs();
                if off < scale * 1e-3 && best.is_none_or(|(bo, _)| off < bo) {
                    best = Some((off, sj));
                }
            }
            if let Some((_, sj)) = best {
                let (a, b) = (id_of[&si], id_of[&sj]);
                let key = if a <= b { (a, b) } else { (b, a) };
                let e = acc.entry(key).or_insert((0.0, Vec3::ZERO));
                e.0 += area;
                e.1 += c * area;
            }
        }
        let contacts = acc
            .into_iter()
            .map(|((a, b), (area2, cw))| PieceContact {
                a,
                b,
                area: area2 * 0.5, // both sides report the shared face
                centroid: cw / area2,
            })
            .collect();

        let mut pieces: Vec<FracturePiece> = pieces.into_iter().map(|p| p.1).collect();
        pieces.sort_by_key(|p| p.id);
        Self {
            recipe: recipe.clone(),
            pieces,
            contacts,
            source_volume,
        }
    }

    /// Mass conservation receipt.
    #[must_use]
    pub fn mass_ledger(&self) -> MassLedger {
        let pieces_volume: f32 = self.pieces.iter().map(|p| p.volume).sum();
        let d = self.recipe.density;
        let source_mass = self.source_volume * d;
        let pieces_mass: f32 = self.pieces.iter().map(|p| p.mass).sum();
        MassLedger {
            source_volume: self.source_volume,
            pieces_volume,
            source_mass,
            pieces_mass,
            relative_error: (pieces_mass - source_mass).abs() / source_mass.max(1e-12),
        }
    }

    /// Automatic glue network over shared faces (strength scales with face area).
    #[must_use]
    pub fn constraint_graph(&self) -> ConstraintGraph {
        ConstraintGraph::from_adjacency(&self.contacts, &self.recipe.glue)
    }

    /// Bodies for the reference solver (or any adapter) at the rest pose.
    #[must_use]
    pub fn rigid_bodies(&self) -> Vec<RigidBodyDesc> {
        self.pieces
            .iter()
            .map(|p| {
                let radius = p
                    .collider
                    .points
                    .iter()
                    .map(|q| q.distance(p.centroid))
                    .fold(0.0, f32::max);
                let mut b = RigidBodyDesc::uniform(p.id, p.centroid, p.mass, radius);
                b.inertia = p.inertia;
                b
            })
            .collect()
    }

    fn emit(out: &mut GeoDetail, poly: &PiecePoly, offset: Vec3, piece_index: i32) {
        let ids: Vec<u32> = poly
            .verts
            .iter()
            .map(|&v| out.add_point(v - offset))
            .collect();
        let p = out.add_polygon(&ids, &poly.uvs, None, poly.material_id, false);
        if let Some(AttrColumn::I32(c)) = out.prim_attrs.get_mut("fracture_piece_id") {
            c.set(p, piece_index);
        }
    }

    /// Far level: one baked mesh at the rest pose; `fracture_piece_id` is the index
    /// into [`Self::pieces`] (resolve to [`PieceId`] through that list).
    #[must_use]
    pub fn far_baked(&self) -> GeoDetail {
        let mut out = GeoDetail::new();
        for (i, p) in self.pieces.iter().enumerate() {
            for poly in &p.polygons {
                Self::emit(&mut out, poly, Vec3::ZERO, i as i32);
            }
        }
        out
    }

    /// Near level: per-piece meshes in centre-of-mass local space.
    #[must_use]
    pub fn near_pieces(&self) -> Vec<NearPiece> {
        self.pieces
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let mut local = GeoDetail::new();
                for poly in &p.polygons {
                    Self::emit(&mut local, poly, p.centroid, i as i32);
                }
                NearPiece {
                    id: p.id,
                    rest_translation: p.centroid,
                    local,
                }
            })
            .collect()
    }

    /// Pick the level for a viewer distance.
    #[must_use]
    pub fn select_lod(&self, distance: f32, any_piece_awake: bool) -> FractureLod {
        if any_piece_awake || distance < self.recipe.far_distance {
            FractureLod::Near
        } else {
            FractureLod::Far
        }
    }
}

fn bmin_of(p: &[Vec<Vec3>]) -> Vec3 {
    p.iter()
        .flatten()
        .fold(Vec3::splat(f32::INFINITY), |a, &b| a.min(b))
}

fn bmax_of(p: &[Vec<Vec3>]) -> Vec3 {
    p.iter()
        .flatten()
        .fold(Vec3::splat(f32::NEG_INFINITY), |a, &b| a.max(b))
}

/// Closed axis-aligned box mesh with outward winding (test/authoring helper).
#[must_use]
pub fn box_geo(min: Vec3, max: Vec3) -> GeoDetail {
    let mut g = GeoDetail::new();
    let c = |x: bool, y: bool, z: bool| {
        Vec3::new(
            if x { max.x } else { min.x },
            if y { max.y } else { min.y },
            if z { max.z } else { min.z },
        )
    };
    let pts: Vec<u32> = (0..8)
        .map(|i| g.add_point(c(i & 1 != 0, i & 2 != 0, i & 4 != 0)))
        .collect();
    let faces: [[usize; 4]; 6] = [
        [0, 2, 3, 1], // -z
        [4, 5, 7, 6], // +z
        [0, 1, 5, 4], // -y
        [2, 6, 7, 3], // +y
        [0, 4, 6, 2], // -x
        [1, 3, 7, 5], // +x
    ];
    for f in faces {
        let ids: Vec<u32> = f.iter().map(|&i| pts[i]).collect();
        g.add_polygon(&ids, &[[0.0, 0.0]; 4], None, 1, false);
    }
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constraint_graph::{RigidWorld, RigidWorldConfig};

    fn column() -> GeoDetail {
        box_geo(Vec3::new(-0.5, 0.0, -0.5), Vec3::new(0.5, 3.0, 0.5))
    }

    #[test]
    fn presets_conserve_mass_and_build_adjacency() {
        let src = column();
        let pane = box_geo(Vec3::new(-1.0, 0.0, -0.01), Vec3::new(1.0, 2.0, 0.01));
        let cases = [
            (src.clone(), FractureMaterial::concrete()),
            (src.clone(), FractureMaterial::wood(Vec3::Y)),
            (pane, FractureMaterial::glass(Vec3::new(0.2, 1.1, 0.0))),
        ];
        for (geo, mat) in cases {
            let set = FractureSet::build(&geo, &FractureRecipe::new(7, mat, 11));
            let ledger = set.mass_ledger();
            assert!(set.pieces.len() >= 5, "{mat:?}: {}", set.pieces.len());
            assert!(ledger.relative_error < 0.01, "{mat:?}: {ledger:?}");
            assert!(!set.contacts.is_empty());
            assert!(set.contacts.iter().all(|c| c.area > 0.0 && c.a < c.b));
            // Every piece has interior faces with the interior material.
            assert!(set.pieces.iter().all(|p| {
                p.polygons
                    .iter()
                    .any(|q| q.interior && q.material_id == set.recipe.interior_material_id)
            }));
            // Inertia is symmetric positive.
            for p in &set.pieces {
                let d = p.inertia.diagonal();
                assert!(d.min_element() > 0.0, "{d}");
            }
        }
    }

    #[test]
    fn wood_cells_are_elongated_along_grain() {
        let set = FractureSet::build(
            &column(),
            &FractureRecipe::new(1, FractureMaterial::wood(Vec3::Y), 3),
        );
        let mut ratio_sum = 0.0;
        for p in &set.pieces {
            let e = p.collider.aabb_max - p.collider.aabb_min;
            ratio_sum += e.y / e.x.max(e.z);
        }
        assert!(ratio_sum / set.pieces.len() as f32 > 1.5);
    }

    #[test]
    fn piece_ids_are_stable_under_site_reorder_and_recook() {
        let src = column();
        let recipe = FractureRecipe::new(42, FractureMaterial::concrete(), 5);
        let (bmin, bmax) = src.bounding_box();
        let sites = material_sites(&recipe.material, recipe.seed, bmin, bmax);
        let a = FractureSet::build_with_sites(&src, &recipe, &sites);
        let mut rev = sites.clone();
        rev.reverse();
        let b = FractureSet::build_with_sites(&src, &recipe, &rev);
        let ids = |s: &FractureSet| s.pieces.iter().map(|p| p.id).collect::<Vec<_>>();
        assert_eq!(ids(&a), ids(&b));
        let c = FractureSet::build(&src, &recipe);
        assert_eq!(ids(&a), ids(&c));
        assert_eq!(a.contacts.len(), b.contacts.len());
    }

    #[test]
    fn collider_proxies_cover_the_intact_source() {
        let src = column();
        let set = FractureSet::build(
            &src,
            &FractureRecipe::new(3, FractureMaterial::concrete(), 9),
        );
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for p in &set.pieces {
            assert!(p.collider.points.len() <= set.recipe.max_proxy_points.max(6));
            lo = lo.min(p.collider.aabb_min);
            hi = hi.max(p.collider.aabb_max);
        }
        let (smin, smax) = src.bounding_box();
        assert!((lo - smin).length() < 1e-4 && (hi - smax).length() < 1e-4);
    }

    #[test]
    fn far_and_near_levels_agree_on_ids_and_positions() {
        let set = FractureSet::build(
            &column(),
            &FractureRecipe::new(9, FractureMaterial::concrete(), 2),
        );
        let far = set.far_baked();
        let near = set.near_pieces();
        let mut far_pts = Vec::new();
        for (pi, verts, _) in polys_of(&far) {
            let id = match far.prim_attrs.get("fracture_piece_id") {
                Some(AttrColumn::I32(c)) => c.get_or_default(pi),
                _ => -1,
            };
            far_pts.push((id, verts));
        }
        let mut near_pts = Vec::new();
        for np in &near {
            for (pi, verts, _) in polys_of(&np.local) {
                let id = match np.local.prim_attrs.get("fracture_piece_id") {
                    Some(AttrColumn::I32(c)) => c.get_or_default(pi),
                    _ => -1,
                };
                assert_eq!(set.pieces[id as usize].id, np.id);
                near_pts.push((
                    id,
                    verts
                        .iter()
                        .map(|&v| v + np.rest_translation)
                        .collect::<Vec<_>>(),
                ));
            }
        }
        assert_eq!(far_pts.len(), near_pts.len());
        for ((ia, va), (ib, vb)) in far_pts.iter().zip(&near_pts) {
            assert_eq!(ia, ib);
            for (a, b) in va.iter().zip(vb) {
                assert!(a.distance(*b) < 1e-5);
            }
        }
        assert_eq!(set.select_lod(100.0, false), FractureLod::Far);
        assert_eq!(set.select_lod(100.0, true), FractureLod::Near);
    }

    #[test]
    fn glue_breaks_only_above_authored_impulse() {
        // Two-piece slab split by one plane: pull one half off. The glue must carry
        // the reduced-mass impulse mu*v in the first tick.
        let src = box_geo(Vec3::new(-1.0, -0.25, -0.25), Vec3::new(1.0, 0.25, 0.25));
        let sites = [Vec3::new(-0.5, 0.0, 0.0), Vec3::new(0.5, 0.0, 0.0)];
        let mut recipe = FractureRecipe::new(5, FractureMaterial::concrete(), 1);
        recipe.density = 1000.0;
        let set = FractureSet::build_with_sites(&src, &recipe, &sites);
        assert_eq!(set.pieces.len(), 2);
        assert_eq!(set.contacts.len(), 1);
        assert!((set.contacts[0].area - 0.25).abs() < 1e-3);
        let m = set.pieces[0].mass; // 250 kg each
        let v = 2.0;
        let mu = m * 0.5; // reduced mass of equal pieces
        let run = |strength: f32| {
            let mut graph = set.constraint_graph();
            for c in graph.constraints.values_mut() {
                c.kind = crate::constraint_graph::ConstraintKind::Glue {
                    strength,
                    propagation: 0.0,
                };
            }
            let mut bodies = set.rigid_bodies();
            // Pull piece 0 straight away from piece 1 (normal to the shared face).
            let away = (set.pieces[0].centroid - set.pieces[1].centroid).normalize();
            bodies[0].linear_velocity = away * v;
            let cfg = RigidWorldConfig {
                gravity: Vec3::ZERO,
                ..RigidWorldConfig::default()
            };
            let mut w = RigidWorld::new(&graph, &bodies, cfg);
            w.run(30);
            w.break_log()
        };
        assert!(run(2.0 * mu * v).is_empty());
        let log = run(0.5 * mu * v);
        assert_eq!(log.len(), 1);
        assert_eq!(log[0].0, 0);
    }
}

#[cfg(test)]
mod sop_tests {
    use std::sync::Arc;

    use super::*;
    use crate::sop_dag::{SopCache, SopDag, SopOp};
    use crate::wrangle_vm::WrangleEvalContext;

    #[test]
    fn rbd_material_fracture_sop_cooks_and_matches_asset() {
        let src = Arc::new(box_geo(
            Vec3::new(-0.5, 0.0, -0.5),
            Vec3::new(0.5, 2.0, 0.5),
        ));
        let recipe = FractureRecipe::new(77, FractureMaterial::wood(Vec3::Y), 4);
        let mut dag = SopDag::new();
        let input = dag.add_node("in", SopOp::InputPort { port_index: 0 });
        let frac = dag.add_node(
            "rbd_fracture",
            SopOp::RbdMaterialFracture {
                recipe: Box::new(recipe.clone()),
            },
        );
        dag.connect(input, 0, frac, 0).unwrap();
        dag.set_display_node(frac).unwrap();
        let mut cache = SopCache::new();
        let geo = dag
            .cook(
                &mut cache,
                std::slice::from_ref(&src),
                &WrangleEvalContext::default(),
            )
            .unwrap();
        let direct = FractureSet::build(&src, &recipe).far_baked();
        assert_eq!(geo.prim_count, direct.prim_count);
        assert!(geo.prim_attrs.contains_key("fracture_piece_id"));
    }
}
