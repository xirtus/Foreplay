// SPDX-License-Identifier: MPL-2.0
//! Cage bake of high-poly detail into low-poly texture maps (`foreplay-polyamour::cage_bake`).
//!
//! Register row T09. A [`BakeSpec`] names the maps to produce, the cage (an offset of the
//! low-poly surface or an explicit cage mesh with the low-poly's topology), the ray margin and
//! the gutter padding. [`bake`] rasterises the target's UVs, fires one ray per covered texel
//! from the cage through the low-poly surface into the high-poly source (the existing
//! [`SahBvh`]), and writes:
//!
//! * **linear typed images** ([`BakeImage`], `f32`, 1 or 3 channels) for tangent-space normal,
//!   object normal, ambient occlusion, curvature, thickness, position and height, plus an exact
//!   `u32` material-id image;
//! * **diagnostics** per texel: [`TexelStatus`] (empty / hit / miss / gutter), first-hit
//!   distance from the cage, source primitive, and the owning UV chart id. Cage misses are
//!   listed by texel so they can be named in a report, not averaged away;
//! * **gutter dilation by chart id**: empty texels within `padding_px` rings take the value of
//!   the nearest texel of *one* chart (lowest chart id on ties), never a blend of two charts.
//!
//! Chart ids come from the caller (normally [`crate::uv_seams::UvFlattenResult::face_chart`],
//! so persistent seam-graph chart ids drive the bake), or from UV islands via
//! [`uv_island_charts`]. [`rebake_charts`] re-shades only the texels owned by the dirty charts
//! and copies everything else from the previous bake byte for byte.
//!
//! Determinism: rasterisation is serial in primitive order (lowest triangle wins overlaps),
//! shading is a pure function of the texel (sample patterns are hashed from texel coordinates),
//! and the worker split is contiguous, so results are bit-identical for any thread count.
//!
//! Licensed under `MPL-2.0`.

use crate::geo_detail::{AttrColumn, GeoDetail, GeoPrimKind};
use crate::mesh::TriangulatedMesh;
use crate::pathtracer::SahBvh;
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

/// Sentinel for "no chart / no primitive / no id".
pub const NONE_U32: u32 = u32::MAX;
/// First-hit distance of texels without a hit (a finite sentinel keeps results comparable).
pub const NO_HIT: f32 = -1.0;

/// A map the bake can produce.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BakeMap {
    /// High-poly shading normal in the low-poly tangent frame (T, B, N), components in [-1, 1].
    TangentNormal,
    /// High-poly shading normal in object space.
    ObjectNormal,
    /// Fraction of unoccluded cosine-weighted hemisphere rays (1 = open).
    AmbientOcclusion,
    /// Mean curvature estimate of the high-poly surface (1/m, convex positive).
    Curvature,
    /// Mean distance to the opposite surface along the inward hemisphere, divided by
    /// `thickness_distance` (1 = at least that thick).
    Thickness,
    /// High-poly hit position in object space.
    Position,
    /// Signed distance from the low-poly surface to the hit along the low-poly normal.
    Height,
    /// Material id (`material_id` prim attribute) of the hit source primitive; exact `u32`.
    MaterialId,
}

impl BakeMap {
    pub fn channels(self) -> usize {
        match self {
            Self::TangentNormal | Self::ObjectNormal | Self::Position => 3,
            _ => 1,
        }
    }
}

/// Where rays start.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BakeCage {
    /// Offset the low-poly surface along its interpolated vertex normal by this distance (m).
    Offset(f32),
    /// Explicit cage: same point count and primitive layout as the target; cage positions are
    /// read from its points with the target's barycentrics.
    Mesh(Box<GeoDetail>),
}

/// What to bake and how.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BakeSpec {
    pub width: u32,
    pub height: u32,
    pub cage: BakeCage,
    /// Extra ray length beyond the low-poly surface (m): finds detail below the target.
    pub ray_margin: f32,
    pub maps: Vec<BakeMap>,
    /// Gutter rings (texels) dilated around each chart.
    pub padding_px: u32,
    pub ao_samples: u32,
    pub ao_distance: f32,
    pub thickness_samples: u32,
    pub thickness_distance: f32,
    /// Offset along the hit normal for secondary rays (m).
    pub secondary_bias: f32,
    /// Vertex UV attribute on the target.
    pub uv_attr: String,
    /// Worker threads; 0 = available parallelism.
    pub threads: usize,
}

impl Default for BakeSpec {
    fn default() -> Self {
        Self {
            width: 256,
            height: 256,
            cage: BakeCage::Offset(0.05),
            ray_margin: 0.05,
            maps: vec![BakeMap::TangentNormal],
            padding_px: 4,
            ao_samples: 16,
            ao_distance: 0.5,
            thickness_samples: 8,
            thickness_distance: 0.5,
            secondary_bias: 1e-4,
            uv_attr: "uv0".into(),
            threads: 0,
        }
    }
}

/// Linear `f32` image, row-major, `channels` interleaved; row 0 is `v = 0`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BakeImage {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub data: Vec<f32>,
}

impl BakeImage {
    fn new(width: u32, height: u32, channels: u8) -> Self {
        Self {
            width,
            height,
            channels,
            data: vec![0.0; width as usize * height as usize * channels as usize],
        }
    }

    pub fn texel(&self, x: u32, y: u32) -> &[f32] {
        let c = self.channels as usize;
        let i = (y as usize * self.width as usize + x as usize) * c;
        &self.data[i..i + c]
    }
}

/// Per-texel classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum TexelStatus {
    /// Not covered by any chart and outside the padding.
    Empty = 0,
    /// Covered and the cage ray hit the source.
    Hit = 1,
    /// Covered but the cage ray missed the source (values left at 0).
    Miss = 2,
    /// Filled by dilation from the owning chart.
    Gutter = 3,
}

/// Coverage summary.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BakeStats {
    pub covered: usize,
    pub hits: usize,
    pub misses: usize,
    pub gutter: usize,
    /// Texels shaded by this call (all covered texels for a full bake).
    pub shaded: usize,
    /// Charts shaded by this call, ascending.
    pub charts_baked: Vec<u32>,
}

impl BakeStats {
    /// Hit fraction of covered texels.
    pub fn coverage(&self) -> f32 {
        if self.covered == 0 {
            0.0
        } else {
            self.hits as f32 / self.covered as f32
        }
    }
}

/// Bake output: maps plus diagnostics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BakeResult {
    pub width: u32,
    pub height: u32,
    pub maps: BTreeMap<BakeMap, BakeImage>,
    /// Material ids (present when [`BakeMap::MaterialId`] was requested), [`NONE_U32`] = none.
    pub material_id: Option<Vec<u32>>,
    pub status: Vec<TexelStatus>,
    /// Chart owning each texel (gutter texels included), [`NONE_U32`] = none.
    pub chart: Vec<u32>,
    /// Distance from the ray origin (cage) to the first hit; [`NO_HIT`] when not hit.
    pub first_hit: Vec<f32>,
    /// Source primitive of the first hit, [`NONE_U32`] = none.
    pub hit_prim: Vec<u32>,
    /// Covered texels whose ray missed, as `(x, y)`, ascending row-major.
    pub miss_texels: Vec<[u32; 2]>,
    pub stats: BakeStats,
}

impl BakeResult {
    /// True when every texel (maps, ids and diagnostics) matches `other` bit for bit; the
    /// per-call [`BakeStats::shaded`] / [`BakeStats::charts_baked`] are ignored.
    pub fn same_texels(&self, other: &Self) -> bool {
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        self.width == other.width
            && self.height == other.height
            && self.maps.len() == other.maps.len()
            && self
                .maps
                .iter()
                .zip(&other.maps)
                .all(|((ka, a), (kb, b))| ka == kb && bits(&a.data) == bits(&b.data))
            && self.material_id == other.material_id
            && self.status == other.status
            && self.chart == other.chart
            && bits(&self.first_hit) == bits(&other.first_hit)
            && self.hit_prim == other.hit_prim
            && self.miss_texels == other.miss_texels
    }
}

/// Typed bake failures.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum BakeError {
    #[error("bake resolution must be non-zero (got {0}x{1})")]
    BadResolution(u32, u32),
    #[error("source geometry has no polygons")]
    EmptySource,
    #[error("target geometry has no polygons")]
    EmptyTarget,
    #[error("target has no Vec2 vertex attribute '{0}'")]
    MissingUv(String),
    #[error("chart id list has {got} entries; target has {expected} primitives")]
    ChartCountMismatch { expected: usize, got: usize },
    #[error("cage mesh point count {got} differs from target {expected}")]
    CageMismatch { expected: usize, got: usize },
    #[error("previous bake does not match this spec/layout: {0}")]
    LayoutChanged(String),
}

// ---------------------------------------------------------------------------
// Geometry preparation
// ---------------------------------------------------------------------------

/// Fan-triangulated polygon soup with per-corner data and triangle → primitive map.
struct TriSoup {
    mesh: TriangulatedMesh,
    tri_prim: Vec<u32>,
    /// Point index per corner (3 per triangle).
    corner_point: Vec<u32>,
}

fn vec3_vertex(geo: &GeoDetail, name: &str, v: usize) -> Option<Vec3> {
    match geo.vertex_attrs.get(name) {
        Some(AttrColumn::Vec3(c)) => c.get(v).map(Vec3::from_array),
        _ => None,
    }
}

fn polygons(geo: &GeoDetail) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
    geo.primitives
        .iter()
        .enumerate()
        .filter_map(|(p, k)| match *k {
            GeoPrimKind::Polygon {
                vert_start,
                vert_count,
            } if vert_count >= 3 => Some((p, vert_start as usize, vert_count as usize)),
            _ => None,
        })
}

fn triangulate(geo: &GeoDetail, uv_attr: Option<&str>) -> TriSoup {
    let mut mesh = TriangulatedMesh::default();
    let mut tri_prim = Vec::new();
    let mut corner_point = Vec::new();
    for (prim, vs, vc) in polygons(geo) {
        let pts: Vec<u32> = (vs..vs + vc).map(|v| geo.vertex_point_ref(v)).collect();
        let face_n = geo.compute_polygon_normal(&pts);
        for k in 1..vc - 1 {
            for &corner in &[0, k, k + 1] {
                let v = vs + corner;
                let pt = pts[corner];
                mesh.positions.push(geo.point_position(pt as usize));
                let n = vec3_vertex(geo, "N", v)
                    .filter(|n| n.length_squared() > 1e-12)
                    .map(Vec3::normalize)
                    .unwrap_or(face_n);
                mesh.normals.push(n);
                if let Some(attr) = uv_attr {
                    let uv = match geo.vertex_attrs.get(attr) {
                        Some(AttrColumn::Vec2(c)) => c.get_or_default(v),
                        _ => [0.0, 0.0],
                    };
                    mesh.uvs.push(uv);
                }
                mesh.indices.push(mesh.positions.len() as u32 - 1);
                corner_point.push(pt);
            }
            tri_prim.push(prim as u32);
        }
    }
    TriSoup {
        mesh,
        tri_prim,
        corner_point,
    }
}

/// Chart id per target primitive from UV islands (primitives sharing a point with equal UVs
/// are connected). Islands are numbered in order of their lowest primitive index.
pub fn uv_island_charts(target: &GeoDetail, uv_attr: &str) -> Vec<u32> {
    let n = target.prim_count;
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let uv_of = |v: usize| match target.vertex_attrs.get(uv_attr) {
        Some(AttrColumn::Vec2(c)) => c.get_or_default(v),
        _ => [0.0, 0.0],
    };
    let mut seen: BTreeMap<(u32, u32, u32), usize> = BTreeMap::new();
    for (prim, vs, vc) in polygons(target) {
        for v in vs..vs + vc {
            let uv = uv_of(v);
            let key = (target.vertex_point_ref(v), uv[0].to_bits(), uv[1].to_bits());
            match seen.get(&key) {
                Some(&other) => {
                    let (a, b) = (find(&mut parent, prim), find(&mut parent, other));
                    if a != b {
                        let (lo, hi) = (a.min(b), a.max(b));
                        parent[hi] = lo;
                    }
                }
                None => {
                    seen.insert(key, prim);
                }
            }
        }
    }
    let mut ids: BTreeMap<usize, u32> = BTreeMap::new();
    (0..n)
        .map(|p| {
            let r = find(&mut parent, p);
            let next = ids.len() as u32;
            *ids.entry(r).or_insert(next)
        })
        .collect()
}

/// Mean-curvature estimate per source point: average over incident edges of
/// `dot(n_j - n_i, p_j - p_i) / |p_j - p_i|^2` (positive on convex bumps).
fn point_curvature(geo: &GeoDetail) -> Vec<f32> {
    let np = geo.point_count;
    let mut normals = vec![Vec3::ZERO; np];
    for (_, vs, vc) in polygons(geo) {
        let pts: Vec<u32> = (vs..vs + vc).map(|v| geo.vertex_point_ref(v)).collect();
        let face_n = geo.compute_polygon_normal(&pts);
        for (i, v) in (vs..vs + vc).enumerate() {
            let n = vec3_vertex(geo, "N", v)
                .filter(|n| n.length_squared() > 1e-12)
                .unwrap_or(face_n);
            normals[pts[i] as usize] += n.normalize_or_zero();
        }
    }
    for n in &mut normals {
        *n = n.normalize_or_zero();
    }
    let mut edges: BTreeSet<(u32, u32)> = BTreeSet::new();
    for (_, vs, vc) in polygons(geo) {
        for i in 0..vc {
            let a = geo.vertex_point_ref(vs + i);
            let b = geo.vertex_point_ref(vs + (i + 1) % vc);
            if a != b {
                edges.insert((a.min(b), a.max(b)));
            }
        }
    }
    let mut sum = vec![0.0f32; np];
    let mut cnt = vec![0u32; np];
    for &(a, b) in &edges {
        let (pa, pb) = (
            geo.point_position(a as usize),
            geo.point_position(b as usize),
        );
        let d = pb - pa;
        let l2 = d.length_squared();
        if l2 < 1e-20 {
            continue;
        }
        let k = (normals[b as usize] - normals[a as usize]).dot(d) / l2;
        sum[a as usize] += k;
        sum[b as usize] += k;
        cnt[a as usize] += 1;
        cnt[b as usize] += 1;
    }
    sum.iter()
        .zip(&cnt)
        .map(|(s, &c)| if c > 0 { s / c as f32 } else { 0.0 })
        .collect()
}

// ---------------------------------------------------------------------------
// Rasterisation
// ---------------------------------------------------------------------------

struct Raster {
    /// Target triangle per texel ([`NONE_U32`] = uncovered).
    tri: Vec<u32>,
    bary: Vec<[f32; 3]>,
}

fn rasterize(soup: &TriSoup, w: u32, h: u32) -> Raster {
    let n = w as usize * h as usize;
    let mut tri = vec![NONE_U32; n];
    let mut bary = vec![[0.0f32; 3]; n];
    let tri_count = soup.tri_prim.len();
    for t in 0..tri_count {
        let uv = |c: usize| {
            let q = soup.mesh.uvs[t * 3 + c];
            [q[0] * w as f32, q[1] * h as f32]
        };
        let (a, b, c) = (uv(0), uv(1), uv(2));
        let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if area.abs() < 1e-12 {
            continue;
        }
        let min_x = a[0].min(b[0]).min(c[0]).floor().max(0.0) as i64;
        let max_x = (a[0].max(b[0]).max(c[0]).ceil() as i64).min(w as i64 - 1);
        let min_y = a[1].min(b[1]).min(c[1]).floor().max(0.0) as i64;
        let max_y = (a[1].max(b[1]).max(c[1]).ceil() as i64).min(h as i64 - 1);
        let eps = -1e-6f32;
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let p = [x as f32 + 0.5, y as f32 + 0.5];
                let w0 = ((b[0] - p[0]) * (c[1] - p[1]) - (b[1] - p[1]) * (c[0] - p[0])) / area;
                let w1 = ((c[0] - p[0]) * (a[1] - p[1]) - (c[1] - p[1]) * (a[0] - p[0])) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 < eps || w1 < eps || w2 < eps {
                    continue;
                }
                let i = y as usize * w as usize + x as usize;
                if tri[i] == NONE_U32 {
                    tri[i] = t as u32;
                    bary[i] = [w0, w1, w2];
                }
            }
        }
    }
    Raster { tri, bary }
}

// ---------------------------------------------------------------------------
// Shading
// ---------------------------------------------------------------------------

/// Fixed slot layout for per-texel shaded values.
const S_TN: usize = 0;
const S_ON: usize = 3;
const S_AO: usize = 6;
const S_CURV: usize = 7;
const S_THICK: usize = 8;
const S_POS: usize = 9;
const S_HEIGHT: usize = 12;
const SLOTS: usize = 13;

fn slot_of(m: BakeMap) -> usize {
    match m {
        BakeMap::TangentNormal => S_TN,
        BakeMap::ObjectNormal => S_ON,
        BakeMap::AmbientOcclusion => S_AO,
        BakeMap::Curvature => S_CURV,
        BakeMap::Thickness => S_THICK,
        BakeMap::Position => S_POS,
        BakeMap::Height => S_HEIGHT,
        BakeMap::MaterialId => usize::MAX,
    }
}

#[derive(Clone, Copy)]
struct Shaded {
    hit: bool,
    t: f32,
    prim: u32,
    id: u32,
    v: [f32; SLOTS],
}

struct Ctx<'a> {
    spec: &'a BakeSpec,
    target: &'a TriSoup,
    target_tangent: Vec<(Vec3, Vec3)>,
    cage_pts: Option<Vec<Vec3>>,
    src: &'a TriSoup,
    bvh: SahBvh,
    src_material: Vec<u32>,
    curvature: Vec<f32>,
    want: BTreeSet<BakeMap>,
}

fn hash_u32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    h
}

fn rand01(x: u32, y: u32, s: u32, salt: u32) -> f32 {
    let h = hash_u32(
        x.wrapping_mul(0x9E37_79B1) ^ hash_u32(y ^ hash_u32(s ^ salt.wrapping_mul(0x85EB_CA6B))),
    );
    (h >> 8) as f32 / 16_777_216.0
}

fn onb(n: Vec3) -> (Vec3, Vec3) {
    let a = if n.x.abs() > 0.9 { Vec3::Y } else { Vec3::X };
    let t = n.cross(a).normalize();
    (t, n.cross(t))
}

/// Cosine-weighted hemisphere direction around `n`, stratified on a sqrt(N) grid.
fn cosine_dir(n: Vec3, x: u32, y: u32, s: u32, count: u32, salt: u32) -> Vec3 {
    let g = (count as f32).sqrt().ceil().max(1.0) as u32;
    let (sx, sy) = (s % g, s / g);
    let u1 = (sx as f32 + rand01(x, y, s, salt)) / g as f32;
    let u2 = ((sy % g) as f32 + rand01(x, y, s, salt ^ 0xABCD)) / g as f32;
    let r = u1.sqrt();
    let phi = std::f32::consts::TAU * u2;
    let (t, b) = onb(n);
    (t * (r * phi.cos()) + b * (r * phi.sin()) + n * (1.0 - u1).max(0.0).sqrt()).normalize()
}

impl Ctx<'_> {
    fn shade(&self, x: u32, y: u32, t: u32, bary: [f32; 3]) -> Shaded {
        let spec = self.spec;
        let m = &self.target.mesh;
        let base = t as usize * 3;
        let p = m.positions[base] * bary[0]
            + m.positions[base + 1] * bary[1]
            + m.positions[base + 2] * bary[2];
        let mut n = m.normals[base] * bary[0]
            + m.normals[base + 1] * bary[1]
            + m.normals[base + 2] * bary[2];
        n = n.normalize_or(Vec3::Z);
        let cage = match (&spec.cage, &self.cage_pts) {
            (BakeCage::Mesh(_), Some(cp)) => {
                let cpt = |c: usize| cp[self.target.corner_point[base + c] as usize];
                cpt(0) * bary[0] + cpt(1) * bary[1] + cpt(2) * bary[2]
            }
            (BakeCage::Offset(d), _) => p + n * *d,
            _ => p,
        };
        let to_low = p - cage;
        let (origin, dir, tmax) = if to_low.length() > 1e-6 {
            let d = to_low.length();
            (cage, to_low / d, d + spec.ray_margin)
        } else {
            (p + n * spec.ray_margin, -n, 2.0 * spec.ray_margin)
        };
        let mut out = Shaded {
            hit: false,
            t: NO_HIT,
            prim: NONE_U32,
            id: NONE_U32,
            v: [0.0; SLOTS],
        };
        let Some(hit) = self.bvh.ray_closest(origin, dir, 0.0, tmax) else {
            return out;
        };
        out.hit = true;
        out.t = hit.t;
        let tri = hit.triangle as usize;
        out.prim = self.src.tri_prim[tri];
        let hn = hit.shading_normal;
        // Tangent frame at the texel.
        let (tt, tb) = self.target_tangent[t as usize];
        let tan = (tt - n * n.dot(tt)).normalize_or(onb(n).0);
        let sign = if n.cross(tan).dot(tb) < 0.0 {
            -1.0
        } else {
            1.0
        };
        let bit = n.cross(tan) * sign;
        if self.want.contains(&BakeMap::TangentNormal) {
            out.v[S_TN] = hn.dot(tan);
            out.v[S_TN + 1] = hn.dot(bit);
            out.v[S_TN + 2] = hn.dot(n);
        }
        if self.want.contains(&BakeMap::ObjectNormal) {
            out.v[S_ON..S_ON + 3].copy_from_slice(&hn.to_array());
        }
        if self.want.contains(&BakeMap::Position) {
            out.v[S_POS..S_POS + 3].copy_from_slice(&hit.position.to_array());
        }
        if self.want.contains(&BakeMap::Height) {
            out.v[S_HEIGHT] = (hit.position - p).dot(n);
        }
        if self.want.contains(&BakeMap::MaterialId) {
            out.id = self
                .src_material
                .get(out.prim as usize)
                .copied()
                .unwrap_or(0);
        }
        if self.want.contains(&BakeMap::Curvature) {
            let cp = |c: usize| self.curvature[self.src.corner_point[tri * 3 + c] as usize];
            let b = hit.barycentric;
            out.v[S_CURV] = cp(0) * b[0] + cp(1) * b[1] + cp(2) * b[2];
        }
        if self.want.contains(&BakeMap::AmbientOcclusion) && spec.ao_samples > 0 {
            let o = hit.position + hn * spec.secondary_bias;
            let mut open = 0u32;
            for s in 0..spec.ao_samples {
                let d = cosine_dir(hn, x, y, s, spec.ao_samples, 0xA0);
                if self.bvh.ray_closest(o, d, 0.0, spec.ao_distance).is_none() {
                    open += 1;
                }
            }
            out.v[S_AO] = open as f32 / spec.ao_samples as f32;
        }
        if self.want.contains(&BakeMap::Thickness) && spec.thickness_samples > 0 {
            let o = hit.position - hn * spec.secondary_bias;
            let mut acc = 0.0f32;
            for s in 0..spec.thickness_samples {
                let d = cosine_dir(-hn, x, y, s, spec.thickness_samples, 0x7C);
                acc += self
                    .bvh
                    .ray_closest(o, d, 0.0, spec.thickness_distance)
                    .map_or(spec.thickness_distance, |h| h.t);
            }
            out.v[S_THICK] =
                acc / (spec.thickness_samples as f32 * spec.thickness_distance.max(1e-12));
        }
        out
    }
}

/// Per-triangle UV tangent/bitangent, accumulated per (point, chart) so frames are smooth
/// inside a chart and split at seams.
fn target_tangents(soup: &TriSoup, tri_chart: &[u32]) -> Vec<(Vec3, Vec3)> {
    let tri_count = soup.tri_prim.len();
    let mut per_tri = Vec::with_capacity(tri_count);
    for t in 0..tri_count {
        let p = |c: usize| soup.mesh.positions[t * 3 + c];
        let uv = |c: usize| soup.mesh.uvs[t * 3 + c];
        let (e1, e2) = (p(1) - p(0), p(2) - p(0));
        let (d1, d2) = (
            [uv(1)[0] - uv(0)[0], uv(1)[1] - uv(0)[1]],
            [uv(2)[0] - uv(0)[0], uv(2)[1] - uv(0)[1]],
        );
        let det = d1[0] * d2[1] - d2[0] * d1[1];
        if det.abs() < 1e-20 {
            per_tri.push((Vec3::ZERO, Vec3::ZERO));
            continue;
        }
        let r = 1.0 / det;
        let tt = (e1 * d2[1] - e2 * d1[1]) * r;
        let bb = (e2 * d1[0] - e1 * d2[0]) * r;
        per_tri.push((tt, bb));
    }
    let mut acc: BTreeMap<(u32, u32), (Vec3, Vec3)> = BTreeMap::new();
    for t in 0..tri_count {
        for c in 0..3 {
            let e = acc
                .entry((soup.corner_point[t * 3 + c], tri_chart[t]))
                .or_insert((Vec3::ZERO, Vec3::ZERO));
            e.0 += per_tri[t].0;
            e.1 += per_tri[t].1;
        }
    }
    // Per-triangle frame = average of its corners' accumulated frames (cheap, deterministic).
    (0..tri_count)
        .map(|t| {
            let mut a = (Vec3::ZERO, Vec3::ZERO);
            for c in 0..3 {
                let e = acc[&(soup.corner_point[t * 3 + c], tri_chart[t])];
                a.0 += e.0;
                a.1 += e.1;
            }
            (a.0.normalize_or_zero(), a.1.normalize_or_zero())
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Gutter dilation
// ---------------------------------------------------------------------------

/// Ring-by-ring dilation plan: `(texel, source_texel, chart)` in fill order. Ownership depends
/// only on the raster layout, never on map values, so partial re-bakes reuse it.
fn dilation_plan(chart: &[u32], w: u32, h: u32, rings: u32) -> Vec<(usize, usize, u32)> {
    let (w, h) = (w as i64, h as i64);
    let mut owner = chart.to_vec();
    let mut plan = Vec::new();
    let mut frontier: Vec<usize> = (0..owner.len()).filter(|&i| owner[i] != NONE_U32).collect();
    const NB: [(i64, i64); 8] = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (1, -1),
        (-1, 1),
        (1, 1),
    ];
    for _ in 0..rings {
        // Candidates: empty texels adjacent to the frontier.
        let mut cand: BTreeSet<usize> = BTreeSet::new();
        for &i in &frontier {
            let (x, y) = (i as i64 % w, i as i64 / w);
            for (dx, dy) in NB {
                let (nx, ny) = (x + dx, y + dy);
                if nx >= 0 && ny >= 0 && nx < w && ny < h {
                    let j = (ny * w + nx) as usize;
                    if owner[j] == NONE_U32 {
                        cand.insert(j);
                    }
                }
            }
        }
        let mut ring = Vec::with_capacity(cand.len());
        for &j in &cand {
            let (x, y) = (j as i64 % w, j as i64 / w);
            // Lowest chart id wins; within a chart the first neighbour in NB order (4-neighbours
            // before diagonals) is the source.
            let mut best: Option<(u32, usize)> = None;
            for (dx, dy) in NB {
                let (nx, ny) = (x + dx, y + dy);
                if nx >= 0 && ny >= 0 && nx < w && ny < h {
                    let k = (ny * w + nx) as usize;
                    let c = owner[k];
                    if c != NONE_U32 && best.is_none_or(|(bc, _)| c < bc) {
                        best = Some((c, k));
                    }
                }
            }
            if let Some((c, k)) = best {
                ring.push((j, k, c));
            }
        }
        if ring.is_empty() {
            break;
        }
        for &(j, _, c) in &ring {
            owner[j] = c;
        }
        frontier = ring.iter().map(|r| r.0).collect();
        plan.extend(ring);
    }
    plan
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

fn validate(
    source: &GeoDetail,
    target: &GeoDetail,
    spec: &BakeSpec,
    charts: &[u32],
) -> Result<(), BakeError> {
    if spec.width == 0 || spec.height == 0 {
        return Err(BakeError::BadResolution(spec.width, spec.height));
    }
    if polygons(source).next().is_none() {
        return Err(BakeError::EmptySource);
    }
    if polygons(target).next().is_none() {
        return Err(BakeError::EmptyTarget);
    }
    if !matches!(
        target.vertex_attrs.get(&spec.uv_attr),
        Some(AttrColumn::Vec2(_))
    ) {
        return Err(BakeError::MissingUv(spec.uv_attr.clone()));
    }
    if charts.len() != target.prim_count {
        return Err(BakeError::ChartCountMismatch {
            expected: target.prim_count,
            got: charts.len(),
        });
    }
    if let BakeCage::Mesh(c) = &spec.cage
        && c.point_count != target.point_count
    {
        return Err(BakeError::CageMismatch {
            expected: target.point_count,
            got: c.point_count,
        });
    }
    Ok(())
}

struct Prepared<'a> {
    raster: Raster,
    texel_chart: Vec<u32>,
    target: TriSoup,
    tri_chart: Vec<u32>,
    src: TriSoup,
    source: &'a GeoDetail,
}

fn prepare<'a>(
    source: &'a GeoDetail,
    target: &GeoDetail,
    spec: &BakeSpec,
    charts: &[u32],
) -> Result<Prepared<'a>, BakeError> {
    validate(source, target, spec, charts)?;
    let target_soup = triangulate(target, Some(&spec.uv_attr));
    let src = triangulate(source, None);
    let raster = rasterize(&target_soup, spec.width, spec.height);
    let tri_chart: Vec<u32> = target_soup
        .tri_prim
        .iter()
        .map(|&p| charts[p as usize])
        .collect();
    let texel_chart = raster
        .tri
        .iter()
        .map(|&t| {
            if t == NONE_U32 {
                NONE_U32
            } else {
                tri_chart[t as usize]
            }
        })
        .collect();
    Ok(Prepared {
        raster,
        texel_chart,
        target: target_soup,
        tri_chart,
        src,
        source,
    })
}

fn empty_result(spec: &BakeSpec) -> BakeResult {
    let n = spec.width as usize * spec.height as usize;
    let mut maps = BTreeMap::new();
    for &m in &spec.maps {
        if m != BakeMap::MaterialId {
            maps.insert(
                m,
                BakeImage::new(spec.width, spec.height, m.channels() as u8),
            );
        }
    }
    BakeResult {
        width: spec.width,
        height: spec.height,
        maps,
        material_id: spec
            .maps
            .contains(&BakeMap::MaterialId)
            .then(|| vec![NONE_U32; n]),
        status: vec![TexelStatus::Empty; n],
        chart: vec![NONE_U32; n],
        first_hit: vec![NO_HIT; n],
        hit_prim: vec![NONE_U32; n],
        miss_texels: Vec::new(),
        stats: BakeStats::default(),
    }
}

fn copy_texel(r: &mut BakeResult, dst: usize, src: &BakeResult, s: usize) {
    for (m, img) in &mut r.maps {
        let c = img.channels as usize;
        let from = &src.maps[m].data[s * c..s * c + c];
        img.data[dst * c..dst * c + c].copy_from_slice(from);
    }
    if let (Some(d), Some(sv)) = (&mut r.material_id, &src.material_id) {
        d[dst] = sv[s];
    }
    r.status[dst] = src.status[s];
    r.chart[dst] = src.chart[s];
    r.first_hit[dst] = src.first_hit[s];
    r.hit_prim[dst] = src.hit_prim[s];
}

fn run(
    prep: Prepared<'_>,
    spec: &BakeSpec,
    dirty: Option<&BTreeSet<u32>>,
    prev: Option<&BakeResult>,
) -> BakeResult {
    let n = spec.width as usize * spec.height as usize;
    let w = spec.width;
    let src_material: Vec<u32> = match prep.source.prim_attrs.get("material_id") {
        Some(AttrColumn::U32(c)) => (0..prep.source.prim_count)
            .map(|i| c.get_or_default(i))
            .collect(),
        Some(AttrColumn::I32(c)) => (0..prep.source.prim_count)
            .map(|i| c.get_or_default(i) as u32)
            .collect(),
        _ => vec![0; prep.source.prim_count],
    };
    let want: BTreeSet<BakeMap> = spec.maps.iter().copied().collect();
    let curvature = if want.contains(&BakeMap::Curvature) {
        point_curvature(prep.source)
    } else {
        Vec::new()
    };
    let cage_pts = match &spec.cage {
        BakeCage::Mesh(c) => Some((0..c.point_count).map(|i| c.point_position(i)).collect()),
        BakeCage::Offset(_) => None,
    };
    let ctx = Ctx {
        spec,
        target_tangent: target_tangents(&prep.target, &prep.tri_chart),
        target: &prep.target,
        cage_pts,
        src: &prep.src,
        bvh: SahBvh::build(&prep.src.mesh),
        src_material,
        curvature,
        want,
    };

    let in_scope = |c: u32| dirty.is_none_or(|d| d.contains(&c));
    let work: Vec<usize> = (0..n)
        .filter(|&i| prep.raster.tri[i] != NONE_U32 && in_scope(prep.texel_chart[i]))
        .collect();

    let threads = if spec.threads == 0 {
        std::thread::available_parallelism().map_or(1, |v| v.get())
    } else {
        spec.threads
    }
    .clamp(1, 64);
    let chunk = work.len().div_ceil(threads).max(1);
    let shaded: Vec<Shaded> = std::thread::scope(|s| {
        let handles: Vec<_> = work
            .chunks(chunk)
            .map(|part| {
                let ctx = &ctx;
                let raster = &prep.raster;
                s.spawn(move || {
                    part.iter()
                        .map(|&i| {
                            let (x, y) = ((i % w as usize) as u32, (i / w as usize) as u32);
                            ctx.shade(x, y, raster.tri[i], raster.bary[i])
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_default())
            .collect()
    });

    let mut r = empty_result(spec);
    // Untouched charts: copy covered texels from the previous bake.
    if let Some(p) = prev {
        for i in 0..n {
            if prep.raster.tri[i] != NONE_U32 && !in_scope(prep.texel_chart[i]) {
                copy_texel(&mut r, i, p, i);
            }
        }
    }
    for (&i, s) in work.iter().zip(&shaded) {
        r.chart[i] = prep.texel_chart[i];
        r.status[i] = if s.hit {
            TexelStatus::Hit
        } else {
            TexelStatus::Miss
        };
        r.first_hit[i] = s.t;
        r.hit_prim[i] = s.prim;
        for (m, img) in &mut r.maps {
            let c = img.channels as usize;
            let slot = slot_of(*m);
            img.data[i * c..i * c + c].copy_from_slice(&s.v[slot..slot + c]);
        }
        if let Some(ids) = &mut r.material_id {
            ids[i] = s.id;
        }
    }
    // Gutters (plan is layout-only; values come from the chart's own texels).
    for (j, k, c) in dilation_plan(&prep.texel_chart, spec.width, spec.height, spec.padding_px) {
        if in_scope(c) || prev.is_none() {
            // Copy within the same result (sources are filled in earlier rings).
            for img in r.maps.values_mut() {
                let ch = img.channels as usize;
                for q in 0..ch {
                    img.data[j * ch + q] = img.data[k * ch + q];
                }
            }
            if let Some(ids) = &mut r.material_id {
                ids[j] = ids[k];
            }
            r.chart[j] = c;
            r.status[j] = TexelStatus::Gutter;
            r.first_hit[j] = NO_HIT;
            r.hit_prim[j] = r.hit_prim[k];
        } else if let Some(p) = prev {
            copy_texel(&mut r, j, p, j);
        }
    }
    // Stats and miss list over the whole image.
    let mut st = BakeStats {
        shaded: work.len(),
        charts_baked: work
            .iter()
            .map(|&i| prep.texel_chart[i])
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect(),
        ..BakeStats::default()
    };
    for i in 0..n {
        match r.status[i] {
            TexelStatus::Hit => {
                st.covered += 1;
                st.hits += 1;
            }
            TexelStatus::Miss => {
                st.covered += 1;
                st.misses += 1;
                r.miss_texels
                    .push([(i % w as usize) as u32, (i / w as usize) as u32]);
            }
            TexelStatus::Gutter => st.gutter += 1,
            TexelStatus::Empty => {}
        }
    }
    r.stats = st;
    r
}

/// Full bake of `source` (high poly) onto `target` (low poly with UVs).
///
/// `charts` holds one chart id per target primitive (e.g. from
/// [`crate::uv_seams::UvFlattenResult::face_chart`] or [`uv_island_charts`]).
pub fn bake(
    source: &GeoDetail,
    target: &GeoDetail,
    spec: &BakeSpec,
    charts: &[u32],
) -> Result<BakeResult, BakeError> {
    let prep = prepare(source, target, spec, charts)?;
    Ok(run(prep, spec, None, None))
}

/// Re-bakes only texels owned by `dirty` charts (covered and gutter); every other texel is
/// copied from `prev` unchanged. The UV layout must be the one `prev` was baked with.
pub fn rebake_charts(
    prev: &BakeResult,
    source: &GeoDetail,
    target: &GeoDetail,
    spec: &BakeSpec,
    charts: &[u32],
    dirty: &BTreeSet<u32>,
) -> Result<BakeResult, BakeError> {
    if prev.width != spec.width || prev.height != spec.height {
        return Err(BakeError::LayoutChanged("resolution differs".into()));
    }
    let prev_maps: BTreeSet<BakeMap> = prev.maps.keys().copied().collect();
    let want: BTreeSet<BakeMap> = spec
        .maps
        .iter()
        .copied()
        .filter(|m| *m != BakeMap::MaterialId)
        .collect();
    if prev_maps != want || prev.material_id.is_some() != spec.maps.contains(&BakeMap::MaterialId) {
        return Err(BakeError::LayoutChanged("map set differs".into()));
    }
    let prep = prepare(source, target, spec, charts)?;
    for (i, &c) in prep.texel_chart.iter().enumerate() {
        let was = prev.chart[i];
        let prev_covered = matches!(prev.status[i], TexelStatus::Hit | TexelStatus::Miss);
        if (c != NONE_U32) != prev_covered || (c != NONE_U32 && c != was) {
            return Err(BakeError::LayoutChanged(format!(
                "texel ({}, {}) changed chart",
                i % spec.width as usize,
                i / spec.width as usize
            )));
        }
    }
    Ok(run(prep, spec, Some(dirty), Some(prev)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uv_seams::{UvFlattenOptions, UvSeamGraph, UvSeamMesh, flatten_seam_graph};
    use std::time::Instant;

    const AMP: f32 = 0.05;

    fn h(x: f32, y: f32, bump_b: bool) -> f32 {
        let base = AMP * (std::f32::consts::PI * x).sin() * (std::f32::consts::PI * y).sin();
        if bump_b && x > 1.0 {
            base + 0.03
                * (std::f32::consts::PI * (x - 1.0)).sin().powi(2)
                * (std::f32::consts::PI * y).sin().powi(2)
        } else {
            base
        }
    }

    fn grad(x: f32, y: f32, bump_b: bool) -> (f32, f32) {
        let e = 1e-3;
        (
            (h(x + e, y, bump_b) - h(x - e, y, bump_b)) / (2.0 * e),
            (h(x, y + e, bump_b) - h(x, y - e, bump_b)) / (2.0 * e),
        )
    }

    fn analytic_n(x: f32, y: f32, bump_b: bool) -> Vec3 {
        let (gx, gy) = grad(x, y, bump_b);
        Vec3::new(-gx, -gy, 1.0).normalize()
    }

    /// High-poly height-field over [0,2]x[0,1] with analytic vertex normals and
    /// `material_id` 3 for x<1 and 7 for x>=1.
    fn high_poly(res: usize, bump_b: bool) -> GeoDetail {
        let mut g = GeoDetail::new();
        let (nx, ny) = (2 * res, res);
        for j in 0..=ny {
            for i in 0..=nx {
                let (x, y) = (i as f32 / res as f32, j as f32 / res as f32);
                g.add_point(Vec3::new(x, y, h(x, y, bump_b)));
            }
        }
        let id = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
        for j in 0..ny {
            for i in 0..nx {
                let pts = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
                let ns: Vec<Vec3> = pts
                    .iter()
                    .map(|&p| {
                        let q = g.point_position(p as usize);
                        // The edit only touches points over chart B (x > 1).
                        analytic_n(q.x, q.y, bump_b && q.x > 1.0)
                    })
                    .collect();
                let mat = if i < res { 3 } else { 7 };
                g.add_polygon(&pts, &[], Some(&ns), mat, true);
            }
        }
        g
    }

    /// Low-poly: two unit quads (charts A, B) at z=0 with separate UV islands.
    fn low_poly() -> GeoDetail {
        let mut g = GeoDetail::new();
        for j in 0..2 {
            for i in 0..3 {
                g.add_point(Vec3::new(i as f32, j as f32, 0.0));
            }
        }
        // Quad A: points 0,1,4,3 ; quad B: 1,2,5,4 (CCW from +z).
        let a_uv = [[0.04, 0.29], [0.46, 0.29], [0.46, 0.71], [0.04, 0.71]];
        let b_uv = [[0.54, 0.29], [0.96, 0.29], [0.96, 0.71], [0.54, 0.71]];
        g.add_polygon(&[0, 1, 4, 3], &a_uv, None, 0, false);
        g.add_polygon(&[1, 2, 5, 4], &b_uv, None, 0, false);
        g
    }

    /// Chart ids from the wave-1 persistent seam graph (seam on the shared edge 1-4).
    fn seam_charts() -> Vec<u32> {
        let low = low_poly();
        let positions: Vec<[f32; 3]> = (0..low.point_count)
            .map(|i| low.point_position(i).to_array())
            .collect();
        let tris = vec![[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]];
        let mesh = UvSeamMesh::with_index_ids(positions, tris);
        let mut graph = UvSeamGraph::default();
        graph.add_seam(1, 4);
        let r =
            flatten_seam_graph(&mesh, &graph, None, &UvFlattenOptions::default()).expect("flatten");
        // Triangles 0,1 belong to prim 0; 2,3 to prim 1.
        assert_eq!(r.face_chart[0], r.face_chart[1]);
        assert_eq!(r.face_chart[2], r.face_chart[3]);
        assert_ne!(r.face_chart[0], r.face_chart[2]);
        vec![r.face_chart[0], r.face_chart[2]]
    }

    fn spec(size: u32, maps: Vec<BakeMap>) -> BakeSpec {
        BakeSpec {
            width: size,
            height: size,
            cage: BakeCage::Offset(0.2),
            ray_margin: 0.2,
            maps,
            padding_px: 4,
            ao_samples: 16,
            ao_distance: 0.3,
            thickness_samples: 4,
            thickness_distance: 0.3,
            threads: 4,
            ..BakeSpec::default()
        }
    }

    fn all_maps() -> Vec<BakeMap> {
        vec![
            BakeMap::TangentNormal,
            BakeMap::ObjectNormal,
            BakeMap::AmbientOcclusion,
            BakeMap::Curvature,
            BakeMap::Thickness,
            BakeMap::Position,
            BakeMap::Height,
            BakeMap::MaterialId,
        ]
    }

    #[test]
    fn two_chart_slab_matches_analytic_normals_ids_and_height() {
        let (src, low, charts) = (high_poly(48, false), low_poly(), seam_charts());
        let r = bake(&src, &low, &spec(128, all_maps()), &charts).expect("bake");
        assert_eq!(
            r.stats.misses,
            0,
            "misses: {:?}",
            &r.miss_texels[..r.miss_texels.len().min(4)]
        );
        assert!(r.stats.coverage() > 0.999);
        assert!(r.stats.covered > 2 * 50 * 50);
        let tn = &r.maps[&BakeMap::TangentNormal];
        let pos = &r.maps[&BakeMap::Position];
        let ht = &r.maps[&BakeMap::Height];
        let ao = &r.maps[&BakeMap::AmbientOcclusion];
        let ids = r.material_id.as_ref().expect("ids");
        let mut max_err = 0.0f32;
        for y in 0..r.height {
            for x in 0..r.width {
                let i = (y * r.width + x) as usize;
                if r.status[i] != TexelStatus::Hit {
                    continue;
                }
                let p = pos.texel(x, y);
                let want = analytic_n(p[0], p[1], false);
                let got = Vec3::from_slice(tn.texel(x, y));
                // Flat low poly: T = +x, B = +y, N = +z, so tangent normal == object normal.
                max_err = max_err.max((got - want).length());
                assert!((got.length() - 1.0).abs() < 1e-3);
                // Height equals the analytic height at the hit (ray is vertical).
                assert!((ht.texel(x, y)[0] - h(p[0], p[1], false)).abs() < 2e-3);
                // Material ids are exact and follow the chart's side of the slab.
                let side = if r.chart[i] == charts[0] { 3 } else { 7 };
                assert_eq!(ids[i], side);
                // Open, gently curved surface: almost fully unoccluded.
                assert!(ao.texel(x, y)[0] > 0.8);
            }
        }
        assert!(max_err < 0.02, "max tangent-normal error {max_err}");
        // Handedness: a +x slope tilts the tangent normal towards -x (consistent T, B, N).
        let (x, y) = (16u32, 64u32); // u ~ 0.13 -> object x ~ 0.21: dh/dx > 0
        assert!(tn.texel(x, y)[0] < 0.0);
        // Curvature is positive (convex) at the dome centre.
        let c = &r.maps[&BakeMap::Curvature];
        assert!(c.texel(32, 64)[0] > 0.0);
    }

    #[test]
    fn gutter_dilation_stays_inside_each_chart() {
        let (src, low, charts) = (high_poly(16, false), low_poly(), seam_charts());
        let r = bake(
            &src,
            &low,
            &spec(64, vec![BakeMap::ObjectNormal, BakeMap::MaterialId]),
            &charts,
        )
        .expect("bake");
        assert!(r.stats.gutter > 0);
        let on = &r.maps[&BakeMap::ObjectNormal];
        let ids = r.material_id.as_ref().expect("ids");
        let w = r.width as i64;
        for i in 0..r.status.len() {
            if r.status[i] != TexelStatus::Gutter {
                continue;
            }
            let c = r.chart[i];
            assert_ne!(c, NONE_U32);
            // The gutter value equals a covered texel of the same chart within padding range.
            let (x, y) = (i as i64 % w, i as i64 / w);
            let pad = 4i64;
            let mut found = false;
            for dy in -pad..=pad {
                for dx in -pad..=pad {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= w || ny >= w {
                        continue;
                    }
                    let j = (ny * w + nx) as usize;
                    if r.status[j] == TexelStatus::Hit
                        && r.chart[j] == c
                        && on.texel(nx as u32, ny as u32) == on.texel(x as u32, y as u32)
                        && ids[j] == ids[i]
                    {
                        found = true;
                    }
                }
            }
            assert!(found, "gutter texel {x},{y} has no source in chart {c}");
        }
        // Ownership is the nearest covered chart (Chebyshev rings), lowest id on ties: never a
        // blend, and the gap between the islands is split at its middle.
        for i in 0..r.status.len() {
            if r.status[i] != TexelStatus::Gutter {
                continue;
            }
            let (x, y) = (i as i64 % w, i as i64 / w);
            let mut best = (i64::MAX, NONE_U32);
            for j in 0..r.status.len() {
                if matches!(r.status[j], TexelStatus::Hit | TexelStatus::Miss) {
                    let d = (j as i64 % w - x).abs().max((j as i64 / w - y).abs());
                    if (d, r.chart[j]) < best {
                        best = (d, r.chart[j]);
                    }
                }
            }
            assert_eq!(r.chart[i], best.1, "gutter owner at {x},{y}");
        }
        // Mip check: every 2x2 block whose four texels are covered or gutter of one chart
        // averages to a valid (near unit) normal, so padding survives one mip level.
        let mut checked = 0;
        for by in 0..(r.height / 2) {
            for bx in 0..(r.width / 2) {
                let idx: Vec<usize> = [(0, 0), (1, 0), (0, 1), (1, 1)]
                    .iter()
                    .map(|(dx, dy)| ((by * 2 + dy) * r.width + bx * 2 + dx) as usize)
                    .collect();
                let c0 = r.chart[idx[0]];
                if c0 == NONE_U32 || idx.iter().any(|&k| r.chart[k] != c0) {
                    continue;
                }
                let mut s = Vec3::ZERO;
                for &k in &idx {
                    s += Vec3::from_slice(&on.data[k * 3..k * 3 + 3]);
                }
                assert!((s / 4.0).length() > 0.95);
                checked += 1;
            }
        }
        assert!(checked > 100);
    }

    #[test]
    fn partial_rebake_leaves_untouched_chart_byte_identical() {
        let (low, charts) = (low_poly(), seam_charts());
        // Ray-local maps only: AO / thickness rays from chart A can see an edit over chart B,
        // and curvature has a one-ring halo, so with those maps the caller must also mark
        // neighbouring charts dirty (the per-texel checks above still hold for them).
        let maps = vec![
            BakeMap::TangentNormal,
            BakeMap::Height,
            BakeMap::Position,
            BakeMap::MaterialId,
        ];
        let sp = spec(64, maps);
        let before = bake(&high_poly(16, false), &low, &sp, &charts).expect("bake");
        // Edit only the detail over chart B.
        let edited = high_poly(16, true);
        let dirty: BTreeSet<u32> = [charts[1]].into_iter().collect();
        let partial = rebake_charts(&before, &edited, &low, &sp, &charts, &dirty).expect("rebake");
        let full = bake(&edited, &low, &sp, &charts).expect("full");
        assert_eq!(partial.stats.charts_baked, vec![charts[1]]);
        assert!(partial.stats.shaded < before.stats.shaded);
        // Byte-identical outside the dirty chart, and equal to a full bake inside it.
        let bits = |r: &BakeResult, i: usize| -> Vec<u32> {
            let mut v: Vec<u32> = r
                .maps
                .values()
                .flat_map(|img| {
                    let c = img.channels as usize;
                    img.data[i * c..i * c + c]
                        .iter()
                        .map(|f| f.to_bits())
                        .collect::<Vec<_>>()
                })
                .collect();
            v.push(r.material_id.as_ref().map_or(0, |m| m[i]));
            v.push(r.first_hit[i].to_bits());
            v
        };
        let mut changed_b = 0;
        for i in 0..partial.status.len() {
            if partial.chart[i] == charts[1] {
                assert_eq!(bits(&partial, i), bits(&full, i));
                if bits(&partial, i) != bits(&before, i) {
                    changed_b += 1;
                }
            } else {
                assert_eq!(
                    bits(&partial, i),
                    bits(&before, i),
                    "texel {i} changed outside chart B"
                );
                assert_eq!(partial.status[i], before.status[i]);
            }
        }
        assert!(changed_b > 100);
        assert!(
            partial.same_texels(&full),
            "partial re-bake differs from a full bake"
        );
        // A changed layout is refused rather than silently mixed.
        let mut moved = low_poly();
        if let Some(AttrColumn::Vec2(c)) = moved.vertex_attrs.get_mut("uv0") {
            c.set(0, [0.0, 0.0]);
        }
        assert!(matches!(
            rebake_charts(&before, &edited, &moved, &sp, &charts, &dirty),
            Err(BakeError::LayoutChanged(_))
        ));
    }

    #[test]
    fn cage_mesh_misses_are_named_and_results_are_thread_independent() {
        let (src, low, charts) = (high_poly(16, false), low_poly(), seam_charts());
        // A cage that is too tight (inside the dome) with no margin misses the peaks.
        let mut cage = low.clone();
        for p in 0..cage.point_count {
            let q = cage.point_position(p);
            cage.set_point_position(p, q + Vec3::Z * 0.01);
        }
        let mut sp = spec(32, vec![BakeMap::Height]);
        sp.cage = BakeCage::Mesh(Box::new(cage));
        sp.ray_margin = 0.0;
        let r1 = bake(&src, &low, &sp, &charts).expect("bake");
        assert!(r1.stats.misses > 0);
        assert_eq!(r1.miss_texels.len(), r1.stats.misses);
        for &[x, y] in &r1.miss_texels {
            assert_eq!(r1.status[(y * r1.width + x) as usize], TexelStatus::Miss);
        }
        sp.threads = 1;
        let r2 = bake(&src, &low, &sp, &charts).expect("bake");
        assert!(r1 == r2, "thread count changed the result");
        // Typed errors.
        let mut bad = sp.clone();
        bad.width = 0;
        assert!(matches!(
            bake(&src, &low, &bad, &charts),
            Err(BakeError::BadResolution(0, 32))
        ));
        assert!(matches!(
            bake(&src, &low, &sp, &[0]),
            Err(BakeError::ChartCountMismatch { .. })
        ));
        // UV islands give the same partition as the seam graph.
        let isl = uv_island_charts(&low, "uv0");
        assert_ne!(isl[0], isl[1]);
    }

    #[test]
    fn bake_1024_timing() {
        let (src, low, charts) = (high_poly(64, false), low_poly(), seam_charts());
        let sp = spec(
            1024,
            vec![
                BakeMap::TangentNormal,
                BakeMap::Position,
                BakeMap::Height,
                BakeMap::MaterialId,
                BakeMap::Curvature,
            ],
        );
        let t0 = Instant::now();
        let r = bake(&src, &low, &sp, &charts).expect("bake");
        let full_ms = t0.elapsed().as_secs_f64() * 1e3;
        let dirty: BTreeSet<u32> = [charts[1]].into_iter().collect();
        let t1 = Instant::now();
        let p = rebake_charts(&r, &src, &low, &sp, &charts, &dirty).expect("rebake");
        let part_ms = t1.elapsed().as_secs_f64() * 1e3;
        println!(
            "cage_bake 1024^2: full {full_ms:.0} ms ({} texels, {} tris), one-chart rebake {part_ms:.0} ms",
            r.stats.covered,
            src.prim_count * 2
        );
        assert_eq!(r.stats.misses, 0);
        assert!(p.same_texels(&r), "no-op rebake differs");
    }
}
