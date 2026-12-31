// SPDX-License-Identifier: MPL-2.0

//! Shared garment/body contact measurement kernel (G0).
//!
//! This is a clean-room Rust port of the metric definitions used by
//! `scripts/verify_persona_wardrobe_clearance.py` (the Blender/Python
//! whole-surface audit) and by the Player-side contact helper in
//! `crates/foreplay-player/src/portable_persona/body_controls_tests.rs`:
//!
//! * **Classifier join** — weld coincident positions (rounded to 1e-5 m),
//!   match the two open neck boundaries one-to-one, merge the boundary
//!   indices, and require the joined surface to be closed.
//! * **Parity** — three fixed non-axis-aligned ray directions per probe; a
//!   probe is inside when at least two rays report odd parity. After every
//!   hit the ray origin advances `7e-6 m` along the ray so coincident hits
//!   at the same triangle are passed.
//! * **Signed clearance** — probe set = all garment vertices, all triangle
//!   centroids, and all edge midpoints (`V + T + 3T`); the distance is the
//!   nearest-point distance to the *unwelded* head+body triangle surface,
//!   with the sign taken from the welded classifier.
//! * **Edge crossing** — a garment triangle edge is counted when a ray cast
//!   from `a + dir * margin` over `len - 2 * margin` hits a body triangle,
//!   with `margin = min(len * 0.01, 1e-4)`. This mirrors the existing Player
//!   contact helper.
//! * **Triangle overlap pairs** — every garment triangle / body triangle pair
//!   that actually intersects (not merely an AABB overlap).
//!
//! All internal geometry uses `f64` after conversion from the `f32` inputs.
//! Query results and skip decisions are deterministic: the BVH order is
//! derived only from triangle centroids and triangle index, never from a
//! hash map iteration.
//!
//! No physics dependency: this module lives in `foreplay-persona` and only
//! uses `bevy_math`, `serde`, and `thiserror`.

use std::collections::{BTreeMap, BTreeSet};

use bevy_math::{DVec3, Vec3};
use serde::{Deserialize, Serialize};

/// The three unnormalised parity ray directions used by the Blender audit.
///
/// They are normalised on use (`classify_point` / `ray_parity_vote`).
pub const PARITY_RAY_SOURCE_DIRECTIONS: [[f64; 3]; 3] = [
    [-0.066, 0.081, 1.0],
    [1.0, 0.013, 0.085],
    [-0.81, -0.095, -0.57],
];

/// Maximum ray distance (metres) used by the Blender audit (`ray_cast(..., 2.0)`).
pub const PARITY_RAY_MAX_DISTANCE: f64 = 2.0;

/// Distance (metres) a parity ray advances after each hit to skip duplicates.
pub const PARITY_RAY_ESCAPE_STEP: f64 = 0.000_007;

/// The Blender audit raises after more than 40 parity crossings.
pub const MAX_PARITY_RAY_HITS: usize = 40;

/// Largest allowed gap (metres) between the paired head and body neck vertices.
pub const MAX_NECK_GAP_M: f64 = 0.000_018;

/// Weld quantisation: positions are rounded to `1e-5 m` before welding.
const WELD_QUANTISATION: f64 = 100_000.0;

/// Maximum triangles per BVH leaf.
const BVH_LEAF_SIZE: usize = 4;

/// Errors from building or querying the contact kernel.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum GarmentContactError {
    /// A triangle references a vertex outside the supplied position slice.
    #[error(
        "triangle {triangle} references vertex {vertex} but there are only {vertex_count} vertices"
    )]
    InvalidTriangleIndex {
        /// Index of the offending triangle.
        triangle: usize,
        /// Out-of-range vertex index.
        vertex: u32,
        /// Number of supplied positions.
        vertex_count: usize,
    },
    /// A supplied position is not finite.
    #[error("vertex {vertex} is not finite")]
    NonFiniteVertex {
        /// Index of the offending vertex.
        vertex: usize,
    },
    /// The surface has no triangles (queries cannot be answered).
    #[error("the triangle surface is empty")]
    EmptySurface,
    /// A welded triangle collapsed to a repeated vertex.
    #[error("welded triangle {triangle} is degenerate")]
    DegenerateWeldTriangle {
        /// Original triangle index.
        triangle: usize,
    },
    /// The welded skin has an edge shared by more than two triangles.
    #[error("welded skin edge ({a}, {b}) is shared by {adjacent} triangles")]
    NonManifoldEdge {
        /// First vertex of the edge.
        a: u32,
        /// Second vertex of the edge.
        b: u32,
        /// Number of triangles using the edge.
        adjacent: u32,
    },
    /// One of the skins has no open boundary loop.
    #[error("expected an open neck boundary on both head and body")]
    NeckBoundaryMissing,
    /// The two neck boundaries have different vertex counts.
    #[error("neck boundary vertex count differs: head {head}, body {body}")]
    NeckBoundaryCountMismatch {
        /// Head boundary vertex count.
        head: usize,
        /// Body boundary vertex count.
        body: usize,
    },
    /// The nearest head/body neck pairing is too far apart.
    #[error("neck pairing gap {max_gap_mm:.6} mm exceeds {allowed_mm:.6} mm")]
    NeckGapTooLarge {
        /// Largest nearest-neighbour gap (millimetres).
        max_gap_mm: f64,
        /// Allowed maximum (millimetres).
        allowed_mm: f64,
    },
    /// Two body neck vertices chose the same head neck vertex.
    #[error(
        "neck pairing is not one-to-one: {matched} head vertices matched for {boundary} body boundary vertices"
    )]
    NeckMatchNotOneToOne {
        /// Number of head boundary vertices that were chosen.
        matched: usize,
        /// Number of body boundary vertices.
        boundary: usize,
    },
    /// The joined surface still has boundary vertices.
    #[error("joined head+body surface is not closed ({boundary_vertices} boundary vertices)")]
    JoinedSurfaceNotClosed {
        /// Remaining boundary vertex count.
        boundary_vertices: usize,
    },
    /// A parity ray crossed more than [`MAX_PARITY_RAY_HITS`] times.
    #[error("parity ray exceeded {max} crossings")]
    ParityRayOverflow {
        /// Crossing count reached before the limit.
        hits: usize,
        /// The configured limit.
        max: usize,
    },
    /// A triangle has zero area in a shape comparison.
    #[error("triangle {triangle} is collapsed")]
    CollapsedTriangle {
        /// Index of the collapsed triangle.
        triangle: usize,
    },
}

/// A genus-0-style triangle surface with a deterministic AABB BVH.
///
/// The surface owns a copy of the input positions (f32, as in the captures)
/// and triangle indices. Internal distance/ray math is performed in `f64`.
#[derive(Debug, Clone)]
pub struct GarmentContactSurface {
    positions: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
    nodes: Vec<BvhNode>,
    bvh_tris: Vec<BvhTri>,
}

#[derive(Debug, Clone, Copy)]
struct BvhNode {
    min: DVec3,
    max: DVec3,
    start: u32,
    count: u32,
    left: u32,
    right: u32,
}

#[derive(Debug, Clone, Copy)]
struct BvhTri {
    a: DVec3,
    b: DVec3,
    c: DVec3,
    tri_index: u32,
}

/// Inline stack with heap overflow fallback so normal BVH traversals never
/// allocate and arbitrarily deep/degenerate BVHs never panic.
struct BvhStack<T: Copy> {
    inline: [T; 128],
    inline_len: usize,
    overflow: Vec<T>,
}

impl<T: Copy + Default> BvhStack<T> {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [T::default(); 128],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, value: T) {
        if self.overflow.is_empty() && self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = value;
            self.inline_len += 1;
        } else {
            self.overflow.push(value);
        }
    }

    #[inline]
    fn pop(&mut self) -> Option<T> {
        if let Some(value) = self.overflow.pop() {
            Some(value)
        } else if self.inline_len > 0 {
            self.inline_len -= 1;
            Some(self.inline[self.inline_len])
        } else {
            None
        }
    }
}

#[inline]
fn ray_inv_dir(dir: DVec3) -> DVec3 {
    DVec3::new(
        if dir.x.abs() > 1e-30 {
            1.0 / dir.x
        } else {
            1e300
        },
        if dir.y.abs() > 1e-30 {
            1.0 / dir.y
        } else {
            1e300
        },
        if dir.z.abs() > 1e-30 {
            1.0 / dir.z
        } else {
            1e300
        },
    )
}

#[inline]
fn normalized_parity_ray_dirs() -> [(DVec3, DVec3); 3] {
    PARITY_RAY_SOURCE_DIRECTIONS.map(|raw| {
        let d = DVec3::new(
            raw[0] as f32 as f64,
            raw[1] as f32 as f64,
            raw[2] as f32 as f64,
        );
        let dir = d / d.length();
        (dir, ray_inv_dir(dir))
    })
}

/// Result of the nearest-point query against a [`GarmentContactSurface`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClosestPoint {
    /// Euclidean distance from the query point to the nearest triangle (metres).
    pub distance_m: f64,
    /// Index of the nearest triangle.
    pub triangle: u32,
    /// Nearest point on the triangle.
    pub point: Vec3,
    /// Barycentric coordinates of `point` on the triangle (sums to 1).
    pub barycentric: [f32; 3],
    /// Unit geometric normal of the nearest triangle (orientation not interpreted).
    pub normal: Vec3,
}

/// Three-ray parity vote for one point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RayParityVote {
    /// True when at least two of the three rays report odd parity.
    pub inside: bool,
    /// Number of rays (0..=3) reporting odd parity.
    pub inside_directions: u8,
    /// True when the rays disagree (votes 1 or 2), as the Blender audit counts.
    pub disagreement: bool,
}

/// Signed closest-point result.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SignedClosest {
    /// Nearest-point record on the distance surface.
    pub closest: ClosestPoint,
    /// True when the classifier's majority vote says inside.
    pub inside: bool,
    /// Number of parity rays reporting odd parity (0..=3).
    pub inside_directions: u8,
    /// True when the parity rays disagree (votes 1 or 2).
    pub direction_disagreement: bool,
}

/// Probe set used by the whole-surface clearance audit.
///
/// The Blender report uses the largest variant: for the top,
/// `5,184 vertices + 6,656 centroids + 3 * 6,656 edge midpoints = 31,808`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContactSampling {
    /// Garment vertices only.
    Vertices,
    /// Vertices plus triangle centroids.
    VerticesAndCentroids,
    /// Vertices, triangle centroids, and all three edge midpoints per triangle.
    VerticesCentroidsAndEdgeMidpoints,
}

impl ContactSampling {
    /// Number of probes this sampling produces for the given counts.
    #[must_use]
    pub const fn probe_count(self, vertex_count: usize, triangle_count: usize) -> usize {
        match self {
            Self::Vertices => vertex_count,
            Self::VerticesAndCentroids => vertex_count + triangle_count,
            Self::VerticesCentroidsAndEdgeMidpoints => vertex_count + 4 * triangle_count,
        }
    }

    /// Generate probes in the exact Blender audit order: all vertices, all
    /// centroids, then `(a+b)/2`, `(b+c)/2`, `(c+a)/2` for every triangle.
    #[must_use]
    pub fn probes(self, points: &[Vec3], triangles: &[[u32; 3]]) -> Vec<Vec3> {
        let mut out = Vec::with_capacity(self.probe_count(points.len(), triangles.len()));
        out.extend_from_slice(points);
        if matches!(self, Self::Vertices) {
            return out;
        }
        let centroid = |a: Vec3, b: Vec3, c: Vec3| (a + b + c) / 3.0;
        out.extend(triangles.iter().map(|&[a, b, c]| {
            let (a, b, c) = (points[a as usize], points[b as usize], points[c as usize]);
            centroid(a, b, c)
        }));
        if matches!(self, Self::VerticesAndCentroids) {
            return out;
        }
        out.extend(triangles.iter().flat_map(|&[a, b, c]| {
            let (a, b, c) = (points[a as usize], points[b as usize], points[c as usize]);
            [(a + b) / 2.0, (b + c) / 2.0, (c + a) / 2.0]
        }));
        out
    }
}

/// Signed clearance report, matching the keys of the Blender audit's
/// `clearance()` dictionary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClearanceReport {
    /// Number of probes evaluated.
    pub signed_samples: usize,
    /// Minimum signed clearance (millimetres); negative means inside.
    pub worst_clearance_mm: f64,
    /// Number of probes deeper than 0.5 mm inside.
    pub sample_count_inside_by_0_5_mm: usize,
    /// Number of probes deeper than 3 mm inside.
    pub sample_count_inside_by_3_mm: usize,
    /// Number of probes whose three parity rays did not agree (votes 1 or 2).
    pub direction_disagreements: usize,
}

/// Combined receipt emitted by [`measure_garment_contact`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarmentContactReport {
    /// Number of probes.
    pub signed_samples: usize,
    /// Worst signed clearance (millimetres).
    pub worst_clearance_mm: f64,
    /// Probes deeper than 0.5 mm inside.
    pub sample_count_inside_by_0_5_mm: usize,
    /// Probes deeper than 3 mm inside.
    pub sample_count_inside_by_3_mm: usize,
    /// Probes whose three parity rays disagreed.
    pub direction_disagreements: usize,
    /// Garment triangle edges crossing the body surface.
    pub edge_crossings: usize,
    /// Garment triangle / head triangle intersecting pairs.
    pub head_overlap_pairs: usize,
    /// Garment triangle / body triangle intersecting pairs.
    pub body_overlap_pairs: usize,
}

/// Per-triangle orientation and area comparison between two poses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShapeReport {
    /// Number of triangles compared.
    pub triangles: usize,
    /// Triangles whose normal dot product with the reference is `<= 0`.
    pub flipped: usize,
    /// Minimum cosine between reference and candidate triangle normals.
    pub minimum_normal_dot: f64,
    /// Minimum candidate/reference triangle area ratio.
    pub minimum_area_ratio: f64,
    /// Maximum candidate/reference triangle area ratio.
    pub maximum_area_ratio: f64,
}

/// A welded skin (coincident positions rounded to 1e-5 m merged).
#[derive(Debug, Clone, PartialEq)]
pub struct WeldedSkin {
    /// One position per welded vertex (first source occurrence retained).
    pub positions: Vec<Vec3>,
    /// Triangles re-indexed into [`WeldedSkin::positions`].
    pub triangles: Vec<[u32; 3]>,
    /// Source vertex index -> welded vertex index.
    pub source_to_welded: Vec<u32>,
}

/// Summary returned by [`join_open_skins`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JoinedSkinReport {
    /// Number of paired neck boundary vertices (92 in the accepted audit).
    pub joined_neck_vertices: usize,
    /// Largest nearest-neighbour neck gap (millimetres).
    pub largest_pair_gap_mm: f64,
}

/// The closed head+body classifier plus its join report.
#[derive(Debug, Clone)]
pub struct JoinedSkin {
    /// Closed, joined classifier surface used for parity inside tests.
    pub classifier: GarmentContactSurface,
    /// Join statistics (mirrors the Blender `classifier` entry).
    pub report: JoinedSkinReport,
}

// ---------------------------------------------------------------------------
// Small deterministic geometric helpers
// ---------------------------------------------------------------------------

#[inline]
fn dv(p: Vec3) -> DVec3 {
    DVec3::new(p.x as f64, p.y as f64, p.z as f64)
}

#[inline]
fn vec3(d: DVec3) -> Vec3 {
    Vec3::new(d.x as f32, d.y as f32, d.z as f32)
}

#[inline]
fn component(v: DVec3, axis: usize) -> f64 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

fn point_aabb_distance_squared(p: DVec3, min: DVec3, max: DVec3) -> f64 {
    let dx = if p.x < min.x {
        min.x - p.x
    } else if p.x > max.x {
        p.x - max.x
    } else {
        0.0
    };
    let dy = if p.y < min.y {
        min.y - p.y
    } else if p.y > max.y {
        p.y - max.y
    } else {
        0.0
    };
    let dz = if p.z < min.z {
        min.z - p.z
    } else if p.z > max.z {
        p.z - max.z
    } else {
        0.0
    };
    dx * dx + dy * dy + dz * dz
}

/// Nearest point on a triangle (Voronoi-region algorithm, Ericson). Returns
/// the point and its barycentric coordinates. Degenerate triangles fall back
/// to the nearest point over the three edges.
fn closest_point_on_triangle(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> (DVec3, [f64; 3]) {
    let ab = b - a;
    let ac = c - a;
    let n = ab.cross(ac);
    if n.length_squared() <= 1e-30 {
        // Degenerate: nearest over the three segments.
        let mut best = (a, [1.0, 0.0, 0.0]);
        let mut best_d = (p - a).length_squared();
        let segments = [
            (a, b, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            (b, c, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            (c, a, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ];
        for (s0, s1, w0, w1) in segments {
            let e = s1 - s0;
            let len2 = e.length_squared();
            let t = if len2 <= 1e-30 {
                0.0
            } else {
                ((p - s0).dot(e) / len2).clamp(0.0, 1.0)
            };
            let q = s0 + e * t;
            let d = (p - q).length_squared();
            if d < best_d {
                best_d = d;
                best = (
                    q,
                    [
                        w0[0] + (w1[0] - w0[0]) * t,
                        w0[1] + (w1[1] - w0[1]) * t,
                        w0[2] + (w1[2] - w0[2]) * t,
                    ],
                );
            }
        }
        return best;
    }

    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (a + ab * v, [1.0 - v, v, 0.0]);
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (a + ac * w, [1.0 - w, 0.0, w]);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b + (c - b) * w, [0.0, 1.0 - w, w]);
    }

    let denom = va + vb + vc;
    if !denom.is_finite() || denom.abs() <= 1e-30 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let v = vb / denom;
    let w = vc / denom;
    (a + ab * v + ac * w, [1.0 - v - w, v, w])
}

/// Möller–Trumbore ray/triangle intersection. Returns the ray parameter `t`
/// when `0 <= t <= max_t` and the barycentric coordinates are inside
/// (with a small inclusive tolerance so edges count as hits).
fn ray_triangle_t(o: DVec3, d: DVec3, a: DVec3, b: DVec3, c: DVec3, max_t: f64) -> Option<f64> {
    let e1 = b - a;
    let e2 = c - a;
    let pvec = d.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() < 1e-20 {
        return None;
    }
    let inv = 1.0 / det;
    let tvec = o - a;
    let u = tvec.dot(pvec) * inv;
    if !(-1e-12..=1.0 + 1e-12).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = d.dot(qvec) * inv;
    if v < -1e-12 || u + v > 1.0 + 1e-12 {
        return None;
    }
    let t = e2.dot(qvec) * inv;
    if t >= -1e-12 && t <= max_t {
        Some(t.max(0.0))
    } else {
        None
    }
}

fn segment_crosses_triangle(p: DVec3, q: DVec3, a: DVec3, b: DVec3, c: DVec3) -> bool {
    let d = q - p;
    ray_triangle_t(p, d, a, b, c, 1.0).is_some()
}

fn triangle_plane_distance(tri: [DVec3; 3], unit_normal: DVec3, origin: DVec3) -> [f64; 3] {
    [
        (tri[0] - origin).dot(unit_normal),
        (tri[1] - origin).dot(unit_normal),
        (tri[2] - origin).dot(unit_normal),
    ]
}

/// 2D separating-axis overlap for coplanar triangles (projected on the
/// dominant normal axis). Touch counts as overlap.
fn coplanar_triangles_overlap(a: [DVec3; 3], b: [DVec3; 3], normal: DVec3) -> bool {
    let ax = normal.x.abs();
    let ay = normal.y.abs();
    let az = normal.z.abs();
    let (ia, ib) = if ax >= ay && ax >= az {
        (1usize, 2usize)
    } else if ay >= az {
        (0usize, 2usize)
    } else {
        (0usize, 1usize)
    };
    let pa: Vec<(f64, f64)> = a
        .iter()
        .map(|p| (component(*p, ia), component(*p, ib)))
        .collect();
    let pb: Vec<(f64, f64)> = b
        .iter()
        .map(|p| (component(*p, ia), component(*p, ib)))
        .collect();
    let mut axes: Vec<(f64, f64)> = Vec::with_capacity(6);
    for tri in [&pa, &pb] {
        for i in 0..3 {
            let p0 = tri[i];
            let p1 = tri[(i + 1) % 3];
            let ex = p1.0 - p0.0;
            let ey = p1.1 - p0.1;
            axes.push((-ey, ex));
        }
    }
    for (nx, ny) in axes {
        let mut amin = f64::INFINITY;
        let mut amax = f64::NEG_INFINITY;
        let mut bmin = f64::INFINITY;
        let mut bmax = f64::NEG_INFINITY;
        for &(x, y) in &pa {
            let d = x * nx + y * ny;
            amin = amin.min(d);
            amax = amax.max(d);
        }
        for &(x, y) in &pb {
            let d = x * nx + y * ny;
            bmin = bmin.min(d);
            bmax = bmax.max(d);
        }
        if amax < bmin - 1e-12 || bmax < amin - 1e-12 {
            return false;
        }
    }
    true
}

/// Exact triangle / triangle intersection test: plane-side culling, edge /
/// triangle crossing, and a 2D SAT fallback for the coplanar case.
fn triangle_triangle_intersects(a: [DVec3; 3], b: [DVec3; 3]) -> bool {
    // Cheap AABB reject.
    let amin = a[0].min(a[1]).min(a[2]);
    let amax = a[0].max(a[1]).max(a[2]);
    let bmin = b[0].min(b[1]).min(b[2]);
    let bmax = b[0].max(b[1]).max(b[2]);
    if amax.x < bmin.x
        || bmax.x < amin.x
        || amax.y < bmin.y
        || bmax.y < amin.y
        || amax.z < bmin.z
        || bmax.z < amin.z
    {
        return false;
    }

    let na = (a[1] - a[0]).cross(a[2] - a[0]);
    let nb = (b[1] - b[0]).cross(b[2] - b[0]);
    let la = na.length();
    let lb = nb.length();
    if la <= 1e-18 || lb <= 1e-18 {
        // Degenerate triangle: only edge/triangle crossings are meaningful.
        for e in 0..3 {
            if segment_crosses_triangle(a[e], a[(e + 1) % 3], b[0], b[1], b[2]) {
                return true;
            }
            if segment_crosses_triangle(b[e], b[(e + 1) % 3], a[0], a[1], a[2]) {
                return true;
            }
        }
        return false;
    }
    let nua = na / la;
    let nub = nb / lb;
    let eps = 1e-9;

    let da = triangle_plane_distance(a, nub, b[0]);
    if da[0] > eps && da[1] > eps && da[2] > eps {
        return false;
    }
    if da[0] < -eps && da[1] < -eps && da[2] < -eps {
        return false;
    }
    let db = triangle_plane_distance(b, nua, a[0]);
    if db[0] > eps && db[1] > eps && db[2] > eps {
        return false;
    }
    if db[0] < -eps && db[1] < -eps && db[2] < -eps {
        return false;
    }

    let coplanar = da.iter().all(|d| d.abs() <= eps) && db.iter().all(|d| d.abs() <= eps);
    if coplanar {
        return coplanar_triangles_overlap(a, b, nua);
    }

    for e in 0..3 {
        if segment_crosses_triangle(a[e], a[(e + 1) % 3], b[0], b[1], b[2]) {
            return true;
        }
        if segment_crosses_triangle(b[e], b[(e + 1) % 3], a[0], a[1], a[2]) {
            return true;
        }
    }
    false
}

#[inline]
fn ray_aabb_enter(origin: DVec3, inv_dir: DVec3, min: DVec3, max: DVec3, max_t: f64) -> Option<f64> {
    let t0 = (min - origin) * inv_dir;
    let t1 = (max - origin) * inv_dir;
    let tmin = t0.min(t1);
    let tmax = t0.max(t1);
    let enter = tmin.x.max(tmin.y).max(tmin.z).max(0.0);
    let exit = tmax.x.min(tmax.y).min(tmax.z).min(max_t);
    (enter <= exit).then_some(enter)
}

#[inline]
fn ray_aabb_bounds(origin: DVec3, inv_dir: DVec3, min: DVec3, max: DVec3) -> Option<(f64, f64)> {
    let t0 = (min - origin) * inv_dir;
    let t1 = (max - origin) * inv_dir;
    let tmin = t0.min(t1);
    let tmax = t0.max(t1);
    let enter = tmin.x.max(tmin.y).max(tmin.z).max(0.0);
    let exit = tmax.x.min(tmax.y).min(tmax.z);
    (enter <= exit).then_some((enter, exit))
}

// ---------------------------------------------------------------------------
// Surface construction, BVH and queries
// ---------------------------------------------------------------------------

impl GarmentContactSurface {
    /// Build a contact surface, panicking on invalid input.
    ///
    /// Use [`Self::try_new`] when the input comes from untrusted data.
    #[must_use]
    pub fn new(positions: &[Vec3], triangles: &[[u32; 3]]) -> Self {
        Self::try_new(positions, triangles).expect("valid garment contact surface input")
    }

    /// Validate and build a contact surface.
    ///
    /// # Errors
    /// Returns [`GarmentContactError`] for non-finite positions, out-of-range
    /// triangle indices, or an empty triangle list.
    pub fn try_new(
        positions: &[Vec3],
        triangles: &[[u32; 3]],
    ) -> Result<Self, GarmentContactError> {
        for (i, p) in positions.iter().enumerate() {
            if !p.is_finite() {
                return Err(GarmentContactError::NonFiniteVertex { vertex: i });
            }
        }
        for (ti, tri) in triangles.iter().enumerate() {
            for &vi in tri {
                if vi as usize >= positions.len() {
                    return Err(GarmentContactError::InvalidTriangleIndex {
                        triangle: ti,
                        vertex: vi,
                        vertex_count: positions.len(),
                    });
                }
            }
        }
        if triangles.is_empty() {
            return Err(GarmentContactError::EmptySurface);
        }

        let d_positions: Vec<DVec3> = positions.iter().copied().map(dv).collect();
        let mut order: Vec<u32> = (0..triangles.len() as u32).collect();
        let mut nodes = Vec::with_capacity(triangles.len().saturating_mul(2));
        build_bvh_node(&mut nodes, &mut order, 0, &d_positions, triangles);
        let bvh_tris: Vec<BvhTri> = order
            .iter()
            .map(|&tri_index| {
                let tri = triangles[tri_index as usize];
                BvhTri {
                    a: d_positions[tri[0] as usize],
                    b: d_positions[tri[1] as usize],
                    c: d_positions[tri[2] as usize],
                    tri_index,
                }
            })
            .collect();
        Ok(Self {
            positions: positions.to_vec(),
            triangles: triangles.to_vec(),
            nodes,
            bvh_tris,
        })
    }

    /// Source positions in the order given to the constructor.
    #[must_use]
    pub fn positions(&self) -> &[Vec3] {
        &self.positions
    }

    /// Triangle indices.
    #[must_use]
    pub fn triangles(&self) -> &[[u32; 3]] {
        &self.triangles
    }

    /// Number of triangles.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// Root AABB `(min, max)` of this surface in `f32`, or `None` if empty.
    #[must_use]
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        self.nodes
            .first()
            .map(|root| (vec3(root.min), vec3(root.max)))
    }

    #[inline]
    fn root_contains_d(&self, p: DVec3) -> bool {
        let Some(root) = self.nodes.first() else {
            return false;
        };
        p.x >= root.min.x
            && p.x <= root.max.x
            && p.y >= root.min.y
            && p.y <= root.max.y
            && p.z >= root.min.z
            && p.z <= root.max.z
    }

    #[inline]
    fn closest_point_with_bound(&self, query: Vec3, initial_best_sq: f64) -> Option<ClosestPoint> {
        if self.nodes.is_empty() || !query.is_finite() {
            return None;
        }
        let p = dv(query);
        let root_dist_sq = point_aabb_distance_squared(p, self.nodes[0].min, self.nodes[0].max);
        if root_dist_sq > initial_best_sq {
            return None;
        }

        let mut best: Option<ClosestPoint> = None;
        let mut best_sq = initial_best_sq;
        let mut stack: BvhStack<(u32, f64)> = BvhStack::new();
        stack.push((0, root_dist_sq));

        while let Some((node_idx, node_dist_sq)) = stack.pop() {
            if node_dist_sq > best_sq {
                continue;
            }
            let node = self.nodes[node_idx as usize];
            if node.count > 0 {
                let start = node.start as usize;
                let end = start + node.count as usize;
                for bt in &self.bvh_tris[start..end] {
                    let (q, bary) = closest_point_on_triangle(p, bt.a, bt.b, bt.c);
                    let d2 = (p - q).length_squared();
                    if d2 < best_sq {
                        best_sq = d2;
                        let normal = (bt.b - bt.a).cross(bt.c - bt.a).normalize_or_zero();
                        best = Some(ClosestPoint {
                            distance_m: d2.sqrt(),
                            triangle: bt.tri_index,
                            point: vec3(q),
                            barycentric: [bary[0] as f32, bary[1] as f32, bary[2] as f32],
                            normal: vec3(normal),
                        });
                    }
                }
            } else {
                let left = &self.nodes[node.left as usize];
                let right = &self.nodes[node.right as usize];
                let dl = point_aabb_distance_squared(p, left.min, left.max);
                let dr = point_aabb_distance_squared(p, right.min, right.max);
                if dl <= dr {
                    if dr <= best_sq {
                        stack.push((node.right, dr));
                    }
                    if dl <= best_sq {
                        stack.push((node.left, dl));
                    }
                } else {
                    if dl <= best_sq {
                        stack.push((node.left, dl));
                    }
                    if dr <= best_sq {
                        stack.push((node.right, dr));
                    }
                }
            }
        }
        best
    }

    /// Nearest point on the surface (Euclidean distance, no sign).
    #[must_use]
    pub fn closest_point(&self, query: Vec3) -> Option<ClosestPoint> {
        self.closest_point_with_bound(query, f64::INFINITY)
    }

    /// [`Self::closest_point`] limited to `max_distance_m`, or `None` when
    /// nothing is that close. Much faster for points near the surface: it
    /// starts with the bound and visits the nearer child box first. Where two
    /// triangles are equally near it may name the other one.
    #[must_use]
    pub fn closest_point_within(&self, query: Vec3, max_distance_m: f64) -> Option<ClosestPoint> {
        if !max_distance_m.is_finite() || max_distance_m < 0.0 {
            return None;
        }
        self.closest_point_with_bound(query, max_distance_m * max_distance_m)
    }

    /// First ray hit distance in `0..=max_distance`, or `None`.
    ///
    /// `direction` is normalised internally; a zero-length direction returns
    /// `None`.
    #[must_use]
    pub fn first_ray_hit(&self, origin: Vec3, direction: Vec3, max_distance: f32) -> Option<f32> {
        let d = dv(direction);
        let len = d.length();
        if !len.is_finite()
            || len <= 0.0
            || !origin.is_finite()
            || max_distance.is_nan()
            || max_distance < 0.0
        {
            return None;
        }
        self.first_ray_hit_d(dv(origin), d / len, max_distance as f64)
            .map(|t| t as f32)
    }

    /// f64-precision near-first ray walk returning the nearest hit distance in `0..=max_t`.
    fn first_ray_hit_d(&self, o: DVec3, dir: DVec3, max_t: f64) -> Option<f64> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv = ray_inv_dir(dir);
        let root_enter = ray_aabb_enter(o, inv, self.nodes[0].min, self.nodes[0].max, max_t)?;
        let mut best = max_t;
        let mut found = false;
        let mut stack: BvhStack<(u32, f64)> = BvhStack::new();
        stack.push((0, root_enter));
        while let Some((node_idx, enter)) = stack.pop() {
            if enter > best {
                continue;
            }
            let node = self.nodes[node_idx as usize];
            if node.count > 0 {
                let start = node.start as usize;
                let end = start + node.count as usize;
                for bt in &self.bvh_tris[start..end] {
                    if let Some(t) = ray_triangle_t(o, dir, bt.a, bt.b, bt.c, best)
                        && t < best
                    {
                        best = t;
                        found = true;
                    }
                }
            } else {
                let left = &self.nodes[node.left as usize];
                let right = &self.nodes[node.right as usize];
                let tl = ray_aabb_enter(o, inv, left.min, left.max, best);
                let tr = ray_aabb_enter(o, inv, right.min, right.max, best);
                match (tl, tr) {
                    (Some(el), Some(er)) => {
                        if el <= er {
                            stack.push((node.right, er));
                            stack.push((node.left, el));
                        } else {
                            stack.push((node.left, el));
                            stack.push((node.right, er));
                        }
                    }
                    (Some(el), None) => stack.push((node.left, el)),
                    (None, Some(er)) => stack.push((node.right, er)),
                    (None, None) => {}
                }
            }
        }
        found.then_some(best)
    }

    /// Single-pass BVH ray hit collector along `(o, dir)` within `0..=max_t`.
    /// Appends every triangle hit parameter `t` into `inline_hits`/`overflow_hits`.
    #[allow(clippy::too_many_arguments)]
    fn collect_ray_hits_in_window(
        &self,
        o: DVec3,
        dir: DVec3,
        inv: DVec3,
        max_t: f64,
        inline_hits: &mut [f64; 64],
        inline_len: &mut usize,
        overflow_hits: &mut Vec<f64>,
    ) {
        if self.nodes.is_empty() {
            return;
        }
        if ray_aabb_enter(o, inv, self.nodes[0].min, self.nodes[0].max, max_t).is_none() {
            return;
        }
        let mut stack: BvhStack<u32> = BvhStack::new();
        stack.push(0);
        while let Some(node_idx) = stack.pop() {
            let node = self.nodes[node_idx as usize];
            if node.count > 0 {
                let start = node.start as usize;
                let end = start + node.count as usize;
                for bt in &self.bvh_tris[start..end] {
                    if let Some(t) = ray_triangle_t(o, dir, bt.a, bt.b, bt.c, max_t) {
                        if overflow_hits.is_empty() && *inline_len < inline_hits.len() {
                            inline_hits[*inline_len] = t;
                            *inline_len += 1;
                        } else {
                            if overflow_hits.is_empty() {
                                overflow_hits.extend_from_slice(&inline_hits[..*inline_len]);
                            }
                            overflow_hits.push(t);
                        }
                    }
                }
            } else {
                let left = &self.nodes[node.left as usize];
                let right = &self.nodes[node.right as usize];
                if ray_aabb_enter(o, inv, right.min, right.max, max_t).is_some() {
                    stack.push(node.right);
                }
                if ray_aabb_enter(o, inv, left.min, left.max, max_t).is_some() {
                    stack.push(node.left);
                }
            }
        }
    }

    fn parity_ray_hits_d(
        &self,
        mut origin: DVec3,
        dir: DVec3,
        inv: DVec3,
    ) -> Result<usize, GarmentContactError> {
        if self.nodes.is_empty() {
            return Ok(0);
        }
        let mut total_hits = 0_usize;
        let mut inline_hits = [0.0_f64; 64];
        let mut overflow_hits = Vec::new();
        loop {
            let Some((_enter, exit)) =
                ray_aabb_bounds(origin, inv, self.nodes[0].min, self.nodes[0].max)
            else {
                return Ok(total_hits);
            };
            let mut inline_len = 0_usize;
            overflow_hits.clear();
            self.collect_ray_hits_in_window(
                origin,
                dir,
                inv,
                PARITY_RAY_MAX_DISTANCE,
                &mut inline_hits,
                &mut inline_len,
                &mut overflow_hits,
            );
            let ts: &mut [f64] = if overflow_hits.is_empty() {
                &mut inline_hits[..inline_len]
            } else {
                overflow_hits.as_mut_slice()
            };
            if ts.is_empty() {
                return Ok(total_hits);
            }
            if ts.len() == 1 {
                total_hits += 1;
                if total_hits > MAX_PARITY_RAY_HITS {
                    return Err(GarmentContactError::ParityRayOverflow {
                        hits: total_hits,
                        max: MAX_PARITY_RAY_HITS,
                    });
                }
                if exit <= PARITY_RAY_MAX_DISTANCE {
                    return Ok(total_hits);
                }
                origin += dir * (ts[0] + PARITY_RAY_ESCAPE_STEP);
                continue;
            }
            ts.sort_unstable_by(f64::total_cmp);
            let mut min_t = 0.0_f64;
            let mut last_t = 0.0_f64;
            let mut advanced = false;
            for &t in ts.iter() {
                if t < min_t {
                    continue;
                }
                total_hits += 1;
                if total_hits > MAX_PARITY_RAY_HITS {
                    return Err(GarmentContactError::ParityRayOverflow {
                        hits: total_hits,
                        max: MAX_PARITY_RAY_HITS,
                    });
                }
                last_t = t;
                min_t = t + PARITY_RAY_ESCAPE_STEP - 1e-12;
                advanced = true;
            }
            if exit <= PARITY_RAY_MAX_DISTANCE || !advanced {
                return Ok(total_hits);
            }
            origin += dir * (last_t + PARITY_RAY_ESCAPE_STEP);
        }
    }

    /// Number of crossings of one parity ray (same walk as the Blender
    /// `inside_by_ray` function), evaluated in a single BVH traversal for
    /// human-scale meshes.
    ///
    /// Returns `Err(ParityRayOverflow)` after more than
    /// [`MAX_PARITY_RAY_HITS`] crossings, matching the audit's failure.
    pub fn parity_ray_hits(
        &self,
        point: Vec3,
        direction: [f32; 3],
    ) -> Result<usize, GarmentContactError> {
        if !point.is_finite() {
            return Ok(0);
        }
        let mut dir = DVec3::new(
            direction[0] as f64,
            direction[1] as f64,
            direction[2] as f64,
        );
        let len = dir.length();
        if !len.is_finite() || len <= 0.0 {
            return Ok(0);
        }
        dir /= len;
        let inv = ray_inv_dir(dir);
        self.parity_ray_hits_d(dv(point), dir, inv)
    }

    /// Three-ray parity vote (the audit's `votes = sum(inside_by_ray(...))`).
    ///
    /// # Errors
    /// Propagates a parity ray overflow from [`Self::parity_ray_hits`].
    pub fn ray_parity_vote(&self, point: Vec3) -> Result<RayParityVote, GarmentContactError> {
        if !point.is_finite() {
            return Ok(RayParityVote {
                inside: false,
                inside_directions: 0,
                disagreement: false,
            });
        }
        let p = dv(point);
        let mut votes = 0u8;
        for (dir, inv) in normalized_parity_ray_dirs() {
            let hits = self.parity_ray_hits_d(p, dir, inv)?;
            if hits % 2 == 1 {
                votes += 1;
            }
        }
        Ok(RayParityVote {
            inside: votes >= 2,
            inside_directions: votes,
            disagreement: votes == 1 || votes == 2,
        })
    }

    /// Fast majority-vote interior test for closed surfaces.
    ///
    /// Rejects points outside the root AABB in O(1) and short-circuits after
    /// the first two parity rays agree (avoiding the third ray in >99% of calls).
    ///
    /// # Errors
    /// Propagates a parity ray overflow from the cast rays.
    pub fn is_inside_fast(&self, point: Vec3) -> Result<bool, GarmentContactError> {
        if self.nodes.is_empty() || !point.is_finite() {
            return Ok(false);
        }
        let p = dv(point);
        if !self.root_contains_d(p) {
            return Ok(false);
        }
        let rays = normalized_parity_ray_dirs();
        let h0 = self.parity_ray_hits_d(p, rays[0].0, rays[0].1)?;
        let v0 = h0 % 2 == 1;
        let h1 = self.parity_ray_hits_d(p, rays[1].0, rays[1].1)?;
        let v1 = h1 % 2 == 1;
        if v0 == v1 {
            return Ok(v0);
        }
        let h2 = self.parity_ray_hits_d(p, rays[2].0, rays[2].1)?;
        Ok(h2 % 2 == 1)
    }

    /// Closest point on this surface plus the classifier's signed inside vote.
    ///
    /// The distance is always measured on `self` (the unwelded head+body
    /// distance surface); `classifier` only supplies the interior sign.
    ///
    /// # Errors
    /// Returns [`GarmentContactError::EmptySurface`] when `self` has no
    /// triangles, or a parity overflow from the classifier.
    pub fn signed_closest(
        &self,
        classifier: &Self,
        point: Vec3,
    ) -> Result<SignedClosest, GarmentContactError> {
        let closest = self
            .closest_point(point)
            .ok_or(GarmentContactError::EmptySurface)?;
        let vote = classifier.ray_parity_vote(point)?;
        Ok(SignedClosest {
            closest,
            inside: vote.inside,
            inside_directions: vote.inside_directions,
            direction_disagreement: vote.disagreement,
        })
    }

    /// Fast bounded signed-closest query for contact projection.
    ///
    /// Returns `Ok(Some(signed))` whenever the signed clearance (`-distance_m`
    /// if inside, `+distance_m` if outside) is strictly less than
    /// `max_clearance_m`, and `Ok(None)` when the point is outside and at least
    /// `max_clearance_m` away. Uses O(1) root-AABB rejection, bounded
    /// near-first `closest_point_within`, and 2-of-3 early-out single-pass
    /// parity rays.
    ///
    /// # Errors
    /// Returns [`GarmentContactError::EmptySurface`] when `self` has no
    /// triangles, or a parity overflow from `classifier`.
    pub fn signed_closest_within(
        &self,
        classifier: &Self,
        point: Vec3,
        max_clearance_m: f64,
    ) -> Result<Option<SignedClosest>, GarmentContactError> {
        if self.nodes.is_empty() {
            return Err(GarmentContactError::EmptySurface);
        }
        if !point.is_finite() || max_clearance_m.is_nan() {
            return Ok(None);
        }
        if max_clearance_m == f64::INFINITY {
            let closest = self
                .closest_point(point)
                .ok_or(GarmentContactError::EmptySurface)?;
            let inside = classifier.is_inside_fast(point)?;
            return Ok(Some(SignedClosest {
                closest,
                inside,
                inside_directions: if inside { 3 } else { 0 },
                direction_disagreement: false,
            }));
        }
        if max_clearance_m == f64::NEG_INFINITY {
            return Ok(None);
        }
        let p = dv(point);
        let clearance = max_clearance_m.max(0.0);
        let in_classifier_aabb = classifier.root_contains_d(p);
        let dist_root = &self.nodes[0];
        let dist_aabb_sq = point_aabb_distance_squared(p, dist_root.min, dist_root.max);
        if !in_classifier_aabb && dist_aabb_sq >= clearance * clearance {
            return Ok(None);
        }

        if clearance > 0.0
            && let Some(closest) = self.closest_point_within(point, clearance)
        {
            let inside = classifier.is_inside_fast(point)?;
            let signed_m = if inside {
                -closest.distance_m
            } else {
                closest.distance_m
            };
            if signed_m >= max_clearance_m {
                return Ok(None);
            }
            return Ok(Some(SignedClosest {
                closest,
                inside,
                inside_directions: if inside { 3 } else { 0 },
                direction_disagreement: false,
            }));
        }

        // Distance is >= clearance: only an interior point can have signed_m < max_clearance_m.
        if !in_classifier_aabb {
            return Ok(None);
        }
        let inside = classifier.is_inside_fast(point)?;
        if !inside {
            return Ok(None);
        }
        let closest = self
            .closest_point(point)
            .ok_or(GarmentContactError::EmptySurface)?;
        if -closest.distance_m >= max_clearance_m {
            return Ok(None);
        }
        Ok(Some(SignedClosest {
            closest,
            inside: true,
            inside_directions: 3,
            direction_disagreement: false,
        }))
    }

    /// Triangle / triangle overlap pairs between `self` and `other`.
    ///
    /// Each returned pair is `(self_triangle_index, other_triangle_index)`.
    /// The vector is sorted for deterministic ordering.
    #[must_use]
    pub fn overlapping_triangle_pairs(&self, other: &Self) -> Vec<(u32, u32)> {
        let mut pairs = Vec::new();
        if self.nodes.is_empty() || other.triangles.is_empty() {
            return pairs;
        }
        for (other_index, tri) in other.triangles.iter().enumerate() {
            let oa = [
                dv(other.positions[tri[0] as usize]),
                dv(other.positions[tri[1] as usize]),
                dv(other.positions[tri[2] as usize]),
            ];
            let min = oa[0].min(oa[1]).min(oa[2]);
            let max = oa[0].max(oa[1]).max(oa[2]);
            self.collect_overlaps(min, max, other_index as u32, oa, &mut pairs);
        }
        pairs.sort_unstable();
        pairs
    }

    /// Number of intersecting `(self triangle, other triangle)` pairs.
    #[must_use]
    pub fn count_triangle_overlaps(&self, other: &Self) -> usize {
        self.overlapping_triangle_pairs(other).len()
    }

    fn collect_overlaps(
        &self,
        qmin: DVec3,
        qmax: DVec3,
        other_index: u32,
        oa: [DVec3; 3],
        out: &mut Vec<(u32, u32)>,
    ) {
        let mut stack: BvhStack<u32> = BvhStack::new();
        stack.push(0);
        while let Some(node_index) = stack.pop() {
            let node = self.nodes[node_index as usize];
            if node.max.x < qmin.x
                || qmax.x < node.min.x
                || node.max.y < qmin.y
                || qmax.y < node.min.y
                || node.max.z < qmin.z
                || qmax.z < node.min.z
            {
                continue;
            }
            if node.count > 0 {
                let start = node.start as usize;
                let end = start + node.count as usize;
                for bt in &self.bvh_tris[start..end] {
                    if triangle_triangle_intersects([bt.a, bt.b, bt.c], oa) {
                        out.push((bt.tri_index, other_index));
                    }
                }
            } else {
                stack.push(node.right);
                stack.push(node.left);
            }
        }
    }

    /// Count the garment edges that pierce this surface, using the existing
    /// Player helper's margin definition.
    ///
    /// For every edge `(a, b)` of every garment triangle: skip edges shorter
    /// than `1e-7 m`; set `margin = min(len * 0.01, 1e-4)`; if the remaining
    /// ray from `a + dir * margin` over `len - 2 * margin` hits a body
    /// triangle, count the edge once.
    #[must_use]
    pub fn count_garment_edge_crossings(
        &self,
        garment_positions: &[Vec3],
        garment_triangles: &[[u32; 3]],
    ) -> usize {
        let mut crossings = 0_usize;
        for tri in garment_triangles {
            let pts = [
                garment_positions[tri[0] as usize],
                garment_positions[tri[1] as usize],
                garment_positions[tri[2] as usize],
            ];
            for e in 0..3 {
                let a = pts[e];
                let b = pts[(e + 1) % 3];
                let d = b - a;
                let len = d.length();
                if len < 1e-7 {
                    continue;
                }
                let dir = d / len;
                let margin = (len * 0.01).min(1e-4);
                if len > 2.0 * margin
                    && self
                        .first_ray_hit(a + dir * margin, dir, len - 2.0 * margin)
                        .is_some()
                {
                    crossings += 1;
                }
            }
        }
        crossings
    }
}

fn build_bvh_node(
    nodes: &mut Vec<BvhNode>,
    order: &mut [u32],
    base: usize,
    positions: &[DVec3],
    triangles: &[[u32; 3]],
) -> u32 {
    let mut bmin = DVec3::splat(f64::INFINITY);
    let mut bmax = DVec3::splat(f64::NEG_INFINITY);
    for &ti in order.iter() {
        let tri = triangles[ti as usize];
        for vi in tri {
            let p = positions[vi as usize];
            bmin = bmin.min(p);
            bmax = bmax.max(p);
        }
    }
    let node_index = nodes.len() as u32;
    nodes.push(BvhNode {
        min: bmin,
        max: bmax,
        start: 0,
        count: 0,
        left: 0,
        right: 0,
    });
    let count = order.len();
    if count <= BVH_LEAF_SIZE {
        nodes[node_index as usize].start = base as u32;
        nodes[node_index as usize].count = count as u32;
        return node_index;
    }

    // Centroid bounds for a balanced median split on the widest centroid axis.
    let mut cmin = DVec3::splat(f64::INFINITY);
    let mut cmax = DVec3::splat(f64::NEG_INFINITY);
    for &ti in order.iter() {
        let tri = triangles[ti as usize];
        let centroid =
            (positions[tri[0] as usize] + positions[tri[1] as usize] + positions[tri[2] as usize])
                / 3.0;
        cmin = cmin.min(centroid);
        cmax = cmax.max(centroid);
    }
    let extent = cmax - cmin;
    let axis = if extent.x >= extent.y && extent.x >= extent.z {
        0
    } else if extent.y >= extent.z {
        1
    } else {
        2
    };
    if extent[axis] <= 0.0 {
        nodes[node_index as usize].start = base as u32;
        nodes[node_index as usize].count = count as u32;
        return node_index;
    }

    let mid = count / 2;
    order.select_nth_unstable_by(mid, |&a, &b| {
        let ca = {
            let tri = triangles[a as usize];
            (positions[tri[0] as usize] + positions[tri[1] as usize] + positions[tri[2] as usize])
                / 3.0
        };
        let cb = {
            let tri = triangles[b as usize];
            (positions[tri[0] as usize] + positions[tri[1] as usize] + positions[tri[2] as usize])
                / 3.0
        };
        component(ca, axis)
            .total_cmp(&component(cb, axis))
            .then_with(|| a.cmp(&b))
    });
    let (left_order, right_order) = order.split_at_mut(mid);
    let left = build_bvh_node(nodes, left_order, base, positions, triangles);
    let right = build_bvh_node(nodes, right_order, base + mid, positions, triangles);
    nodes[node_index as usize].left = left;
    nodes[node_index as usize].right = right;
    node_index
}

// ---------------------------------------------------------------------------
// Welding, opening joining, and the audit metric wrappers
// ---------------------------------------------------------------------------

fn weld_key(p: Vec3) -> [i64; 3] {
    [
        (p.x as f64 * WELD_QUANTISATION).round() as i64,
        (p.y as f64 * WELD_QUANTISATION).round() as i64,
        (p.z as f64 * WELD_QUANTISATION).round() as i64,
    ]
}

/// Weld coincident positions (rounded to 1e-5 m) and re-index triangles.
///
/// Mirrors the audit's `welded_skin`: positions are quantised to `1e-5 m`,
/// coincident vertices collapse to the first occurrence, then any triangle
/// with a repeated welded vertex is rejected.
///
/// # Errors
/// Propagates non-finite positions, invalid indices (via index checks below),
/// or [`GarmentContactError::DegenerateWeldTriangle`].
pub fn weld_skin(
    positions: &[Vec3],
    triangles: &[[u32; 3]],
) -> Result<WeldedSkin, GarmentContactError> {
    for (i, p) in positions.iter().enumerate() {
        if !p.is_finite() {
            return Err(GarmentContactError::NonFiniteVertex { vertex: i });
        }
    }
    for (ti, tri) in triangles.iter().enumerate() {
        for &vi in tri {
            if vi as usize >= positions.len() {
                return Err(GarmentContactError::InvalidTriangleIndex {
                    triangle: ti,
                    vertex: vi,
                    vertex_count: positions.len(),
                });
            }
        }
    }
    let mut key_to_index: BTreeMap<[i64; 3], u32> = BTreeMap::new();
    let mut welded_positions: Vec<Vec3> = Vec::new();
    let mut source_to_welded = Vec::with_capacity(positions.len());
    for &p in positions {
        let key = weld_key(p);
        match key_to_index.get(&key) {
            Some(&index) => source_to_welded.push(index),
            None => {
                let index = welded_positions.len() as u32;
                key_to_index.insert(key, index);
                welded_positions.push(p);
                source_to_welded.push(index);
            }
        }
    }
    let mut welded_triangles = Vec::with_capacity(triangles.len());
    for (ti, tri) in triangles.iter().enumerate() {
        let mapped = [
            source_to_welded[tri[0] as usize],
            source_to_welded[tri[1] as usize],
            source_to_welded[tri[2] as usize],
        ];
        if mapped[0] == mapped[1] || mapped[1] == mapped[2] || mapped[0] == mapped[2] {
            return Err(GarmentContactError::DegenerateWeldTriangle { triangle: ti });
        }
        welded_triangles.push(mapped);
    }
    Ok(WeldedSkin {
        positions: welded_positions,
        triangles: welded_triangles,
        source_to_welded,
    })
}

/// Vertices incident to boundary edges (`count == 1`), sorted ascending.
///
/// # Errors
/// Returns [`GarmentContactError::NonManifoldEdge`] when an edge appears in
/// three or more triangles (the audit rejects this for the classifier skin).
pub fn boundary_vertices(triangles: &[[u32; 3]]) -> Result<Vec<u32>, GarmentContactError> {
    let mut edge_counts: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for tri in triangles {
        for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }
    let mut boundary = BTreeSet::new();
    for ((a, b), count) in edge_counts {
        if count > 2 {
            return Err(GarmentContactError::NonManifoldEdge {
                a,
                b,
                adjacent: count,
            });
        }
        if count == 1 {
            boundary.insert(a);
            boundary.insert(b);
        }
    }
    Ok(boundary.into_iter().collect())
}

/// Join two open skins (head and body) into the closed parity classifier.
///
/// This mirrors the audit's `joined_skin`: weld both skins, pair their open
/// boundary loops by nearest position (one-to-one, gap at most 18 µm), merge
/// the matched boundary indices, then require the joined triangle surface to
/// have no boundary vertices.
///
/// # Errors
/// Returns a [`GarmentContactError`] for any unmatched or separated neck
/// boundary, or when the joined surface is not closed.
pub fn join_open_skins(
    head_positions: &[Vec3],
    head_triangles: &[[u32; 3]],
    body_positions: &[Vec3],
    body_triangles: &[[u32; 3]],
) -> Result<JoinedSkin, GarmentContactError> {
    let head = weld_skin(head_positions, head_triangles)?;
    let body = weld_skin(body_positions, body_triangles)?;
    let head_neck = boundary_vertices(&head.triangles)?;
    let body_neck = boundary_vertices(&body.triangles)?;
    if head_neck.is_empty() || body_neck.is_empty() {
        return Err(GarmentContactError::NeckBoundaryMissing);
    }
    if head_neck.len() != body_neck.len() {
        return Err(GarmentContactError::NeckBoundaryCountMismatch {
            head: head_neck.len(),
            body: body_neck.len(),
        });
    }

    let hp: Vec<DVec3> = head.positions.iter().copied().map(dv).collect();
    let bp: Vec<DVec3> = body.positions.iter().copied().map(dv).collect();
    let mut nearest = Vec::with_capacity(body_neck.len());
    let mut matched_head = vec![false; head_neck.len()];
    let mut max_gap_sq = 0.0_f64;
    for &body_vertex in &body_neck {
        let p = bp[body_vertex as usize];
        let mut best_dist_sq = f64::INFINITY;
        let mut best_index = 0_usize;
        for (j, &head_vertex) in head_neck.iter().enumerate() {
            let d = (p - hp[head_vertex as usize]).length_squared();
            if d < best_dist_sq {
                best_dist_sq = d;
                best_index = j;
            }
        }
        max_gap_sq = max_gap_sq.max(best_dist_sq);
        matched_head[best_index] = true;
        nearest.push(best_index);
    }

    let max_gap = max_gap_sq.sqrt();
    if max_gap > MAX_NECK_GAP_M {
        return Err(GarmentContactError::NeckGapTooLarge {
            max_gap_mm: max_gap * 1000.0,
            allowed_mm: MAX_NECK_GAP_M * 1000.0,
        });
    }
    let matched_count = matched_head.iter().filter(|&&m| m).count();
    if matched_count != body_neck.len() {
        return Err(GarmentContactError::NeckMatchNotOneToOne {
            matched: matched_count,
            boundary: body_neck.len(),
        });
    }

    let head_count = head.positions.len();
    let mut map: Vec<u32> = (0..body.positions.len() as u32)
        .map(|i| i + head_count as u32)
        .collect();
    for (i, &body_vertex) in body_neck.iter().enumerate() {
        map[body_vertex as usize] = head_neck[nearest[i]];
    }
    let mut joined_positions = head.positions.clone();
    joined_positions.extend_from_slice(&body.positions);
    let mut joined_triangles = head.triangles.clone();
    joined_triangles.extend(
        body.triangles
            .iter()
            .map(|&[a, b, c]| [map[a as usize], map[b as usize], map[c as usize]]),
    );
    let remaining_boundary = boundary_vertices(&joined_triangles)?;
    if !remaining_boundary.is_empty() {
        return Err(GarmentContactError::JoinedSurfaceNotClosed {
            boundary_vertices: remaining_boundary.len(),
        });
    }
    let classifier = GarmentContactSurface::try_new(&joined_positions, &joined_triangles)?;
    Ok(JoinedSkin {
        classifier,
        report: JoinedSkinReport {
            joined_neck_vertices: body_neck.len(),
            largest_pair_gap_mm: max_gap * 1000.0,
        },
    })
}

/// Measure the signed clearance of a garment against a welded classifier.
///
/// `distance_surface` supplies unsigned nearest-point distances (the audit
/// uses the original *unwelded* head+body triangles); `classifier` supplies
/// the inside sign.
///
/// # Errors
/// Propagates out-of-range index errors from probe generation and parity
/// overflows.
pub fn measure_signed_clearance(
    distance_surface: &GarmentContactSurface,
    classifier: &GarmentContactSurface,
    garment_positions: &[Vec3],
    garment_triangles: &[[u32; 3]],
    sampling: ContactSampling,
) -> Result<ClearanceReport, GarmentContactError> {
    for (ti, tri) in garment_triangles.iter().enumerate() {
        for &vi in tri {
            if vi as usize >= garment_positions.len() {
                return Err(GarmentContactError::InvalidTriangleIndex {
                    triangle: ti,
                    vertex: vi,
                    vertex_count: garment_positions.len(),
                });
            }
        }
    }
    let probes = sampling.probes(garment_positions, garment_triangles);
    let mut worst = f64::INFINITY;
    let mut inside_count_0p5 = 0_usize;
    let mut inside_count_3 = 0_usize;
    let mut disagreements = 0_usize;
    for p in &probes {
        let vote = classifier.ray_parity_vote(*p)?;
        let Some(closest) = distance_surface.closest_point(*p) else {
            return Err(GarmentContactError::EmptySurface);
        };
        if vote.disagreement {
            disagreements += 1;
        }
        let signed_mm = if vote.inside {
            -closest.distance_m * 1000.0
        } else {
            closest.distance_m * 1000.0
        };
        worst = worst.min(signed_mm);
        if signed_mm < -0.5 {
            inside_count_0p5 += 1;
        }
        if signed_mm < -3.0 {
            inside_count_3 += 1;
        }
    }
    Ok(ClearanceReport {
        signed_samples: probes.len(),
        worst_clearance_mm: worst,
        sample_count_inside_by_0_5_mm: inside_count_0p5,
        sample_count_inside_by_3_mm: inside_count_3,
        direction_disagreements: disagreements,
    })
}

/// Combined convenience measurement used by the G0 receipts.
///
/// Builds the unwelded head+body distance surface and the garment surface,
/// then computes clearance, edge crossings, and head/body triangle overlap
/// pairs. `classifier` must be the closed joined skin from
/// [`join_open_skins`]. The caller keeps ownership of the classifier because
/// it is usually shared by several garments/poses.
///
/// # Errors
/// Propagates surface construction, probe, and parity errors.
#[allow(clippy::too_many_arguments)]
pub fn measure_garment_contact(
    garment_positions: &[Vec3],
    garment_triangles: &[[u32; 3]],
    head_positions: &[Vec3],
    head_triangles: &[[u32; 3]],
    body_positions: &[Vec3],
    body_triangles: &[[u32; 3]],
    classifier: &GarmentContactSurface,
    sampling: ContactSampling,
) -> Result<GarmentContactReport, GarmentContactError> {
    let garment = GarmentContactSurface::try_new(garment_positions, garment_triangles)?;
    let head = GarmentContactSurface::try_new(head_positions, head_triangles)?;
    let body = GarmentContactSurface::try_new(body_positions, body_triangles)?;

    let head_count = head_positions.len();
    let mut distance_positions = head_positions.to_vec();
    distance_positions.extend_from_slice(body_positions);
    let mut distance_triangles = head_triangles.to_vec();
    distance_triangles.extend(body_triangles.iter().map(|&[a, b, c]| {
        [
            a + head_count as u32,
            b + head_count as u32,
            c + head_count as u32,
        ]
    }));
    let distance_surface =
        GarmentContactSurface::try_new(&distance_positions, &distance_triangles)?;

    let clearance = measure_signed_clearance(
        &distance_surface,
        classifier,
        garment_positions,
        garment_triangles,
        sampling,
    )?;
    let edge_crossings = body.count_garment_edge_crossings(garment_positions, garment_triangles)
        + head.count_garment_edge_crossings(garment_positions, garment_triangles);
    let head_overlap_pairs = head.count_triangle_overlaps(&garment);
    let body_overlap_pairs = body.count_triangle_overlaps(&garment);

    Ok(GarmentContactReport {
        signed_samples: clearance.signed_samples,
        worst_clearance_mm: clearance.worst_clearance_mm,
        sample_count_inside_by_0_5_mm: clearance.sample_count_inside_by_0_5_mm,
        sample_count_inside_by_3_mm: clearance.sample_count_inside_by_3_mm,
        direction_disagreements: clearance.direction_disagreements,
        edge_crossings,
        head_overlap_pairs,
        body_overlap_pairs,
    })
}

/// Per-triangle area / normal comparison between a reference and candidate
/// garment pose (the audit's `top_shape` entry).
///
/// # Errors
/// Returns [`GarmentContactError::CollapsedTriangle`] when either pose has a
/// zero-area triangle, mirroring the audit.
pub fn compare_shape(
    reference: &[Vec3],
    candidate: &[Vec3],
    triangles: &[[u32; 3]],
) -> Result<ShapeReport, GarmentContactError> {
    if reference.len() != candidate.len() {
        return Err(GarmentContactError::InvalidTriangleIndex {
            triangle: 0,
            vertex: candidate.len() as u32,
            vertex_count: reference.len(),
        });
    }
    let mut flipped = 0_usize;
    let mut min_dot = f64::INFINITY;
    let mut min_area_ratio = f64::INFINITY;
    let mut max_area_ratio = 0.0_f64;
    for (ti, tri) in triangles.iter().enumerate() {
        let r = [
            dv(reference[tri[0] as usize]),
            dv(reference[tri[1] as usize]),
            dv(reference[tri[2] as usize]),
        ];
        let c = [
            dv(candidate[tri[0] as usize]),
            dv(candidate[tri[1] as usize]),
            dv(candidate[tri[2] as usize]),
        ];
        let rn = (r[1] - r[0]).cross(r[2] - r[0]);
        let cn = (c[1] - c[0]).cross(c[2] - c[0]);
        let ra = rn.length();
        let ca = cn.length();
        if ra <= 0.0 || ca <= 0.0 {
            return Err(GarmentContactError::CollapsedTriangle { triangle: ti });
        }
        let dot = rn.dot(cn) / (ra * ca);
        if dot <= 0.0 {
            flipped += 1;
        }
        min_dot = min_dot.min(dot);
        let ratio = ca / ra;
        min_area_ratio = min_area_ratio.min(ratio);
        max_area_ratio = max_area_ratio.max(ratio);
    }
    Ok(ShapeReport {
        triangles: triangles.len(),
        flipped,
        minimum_normal_dot: min_dot,
        minimum_area_ratio: min_area_ratio,
        maximum_area_ratio: max_area_ratio,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_closest_point_agrees_with_the_full_search() {
        // A 20 x 20 wavy sheet.
        let at = |i: usize, j: usize| {
            let (x, z) = (i as f32 * 0.01, j as f32 * 0.01);
            Vec3::new(x, 0.01 * (x * 40.0).sin() * (z * 30.0).cos(), z)
        };
        let positions: Vec<Vec3> = (0..400).map(|k| at(k / 20, k % 20)).collect();
        let triangles: Vec<[u32; 3]> = (0..19 * 19)
            .flat_map(|k| {
                let v = (k / 19 * 20 + k % 19) as u32;
                [[v, v + 1, v + 20], [v + 1, v + 21, v + 20]]
            })
            .collect();
        let surface = GarmentContactSurface::try_new(&positions, &triangles).unwrap();
        for k in 0..500 {
            let u = |m: u32| ((k * m) % 997) as f32 / 997.0;
            let point = Vec3::new(u(37) * 0.19, u(101) * 0.06 - 0.03, u(211) * 0.19);
            let full = surface.closest_point(point).unwrap();
            match surface.closest_point_within(point, 0.01) {
                Some(near) => assert!((near.distance_m - full.distance_m).abs() < 1e-12),
                None => assert!(full.distance_m >= 0.01),
            }
        }
    }

    fn cube(size: f32) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let h = size * 0.5;
        let positions = vec![
            Vec3::new(-h, -h, -h),
            Vec3::new(h, -h, -h),
            Vec3::new(h, h, -h),
            Vec3::new(-h, h, -h),
            Vec3::new(-h, -h, h),
            Vec3::new(h, -h, h),
            Vec3::new(h, h, h),
            Vec3::new(-h, h, h),
        ];
        let triangles = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ];
        (positions, triangles)
    }

    fn tetra() -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let positions = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let triangles = vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];
        (positions, triangles)
    }

    #[test]
    fn cube_signed_clearance_and_probe_counts() {
        let (positions, triangles) = cube(1.0);
        let surface = GarmentContactSurface::new(&positions, &triangles);
        let inside = Vec3::new(0.1, -0.2, 0.05);
        let signed = surface.signed_closest(&surface, inside).unwrap();
        assert!(signed.inside);
        assert_eq!(signed.inside_directions, 3);
        assert!(!signed.direction_disagreement);
        // The nearest cube face is y = -0.5, so distance is 0.3 m.
        assert!((signed.closest.distance_m - 0.3).abs() < 1e-6, "{signed:?}");

        let outside = Vec3::new(2.0, 0.0, 0.0);
        let signed = surface.signed_closest(&surface, outside).unwrap();
        assert!(!signed.inside);
        assert_eq!(signed.inside_directions, 0);
        assert!((signed.closest.distance_m - 1.5).abs() < 1e-6);

        assert_eq!(ContactSampling::Vertices.probe_count(8, 12), 8);
        assert_eq!(ContactSampling::VerticesAndCentroids.probe_count(8, 12), 20);
        assert_eq!(
            ContactSampling::VerticesCentroidsAndEdgeMidpoints.probe_count(8, 12),
            8 + 12 + 36
        );
        let probes =
            ContactSampling::VerticesCentroidsAndEdgeMidpoints.probes(&positions, &triangles);
        assert_eq!(probes.len(), 56);
        assert_eq!(probes[..8], positions[..]);
    }

    #[test]
    fn tetrahedron_clearance_matches_recorded_audit_formula() {
        let (positions, triangles) = tetra();
        let surface = GarmentContactSurface::new(&positions, &triangles);
        let report = measure_signed_clearance(
            &surface,
            &surface,
            &positions,
            &triangles,
            ContactSampling::VerticesCentroidsAndEdgeMidpoints,
        )
        .unwrap();
        assert_eq!(report.signed_samples, 4 + 4 + 12);
        // The tetrahedron surface itself is the probe set, so its own
        // vertices/centroids/midpoints lie on the surface (worst ~ 0), but
        // the parity vote is what decides the sign. The centroid of the
        // faces is inside the tetra and the vertices/edges are on it.
        assert!(report.worst_clearance_mm <= 0.0001);
        assert_eq!(report.sample_count_inside_by_3_mm, 0);
    }

    #[test]
    fn closest_point_matches_brute_force_for_random_queries() {
        let (positions, triangles) = cube(1.3);
        let surface = GarmentContactSurface::new(&positions, &triangles);
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f32) / (u32::MAX >> 1) as f32
        };
        for _ in 0..64 {
            let q = Vec3::new(next() * 4.0 - 2.0, next() * 4.0 - 2.0, next() * 4.0 - 2.0);
            let got = surface.closest_point(q).unwrap();
            let mut best = f64::INFINITY;
            for tri in &triangles {
                let (p, _) = closest_point_on_triangle(
                    dv(q),
                    dv(positions[tri[0] as usize]),
                    dv(positions[tri[1] as usize]),
                    dv(positions[tri[2] as usize]),
                );
                best = best.min((dv(q) - p).length());
            }
            assert!(
                (got.distance_m - best).abs() < 1e-6,
                "q={q:?} got={} best={best}",
                got.distance_m
            );
            let b = got.barycentric;
            assert!((b[0] + b[1] + b[2] - 1.0).abs() < 1e-5);
            assert!(b[0] >= -1e-5 && b[1] >= -1e-5 && b[2] >= -1e-5);
        }
    }

    #[test]
    fn closest_point_triangle_regions_have_expected_barycentrics() {
        let a = DVec3::new(0.0, 0.0, 0.0);
        let b = DVec3::new(1.0, 0.0, 0.0);
        let c = DVec3::new(0.0, 1.0, 0.0);
        for (p, expect) in [
            (DVec3::new(-1.0, -1.0, 0.0), [1.0, 0.0, 0.0]),
            (DVec3::new(2.0, -1.0, 0.0), [0.0, 1.0, 0.0]),
            (DVec3::new(-1.0, 2.0, 0.0), [0.0, 0.0, 1.0]),
            (DVec3::new(0.25, 0.25, 5.0), [0.5, 0.25, 0.25]),
        ] {
            let (q, bary) = closest_point_on_triangle(p, a, b, c);
            assert!((q - (a * bary[0] + b * bary[1] + c * bary[2])).length() < 1e-12);
            for i in 0..3 {
                assert!((bary[i] - expect[i]).abs() < 1e-9, "p={p:?} bary={bary:?}");
            }
        }
    }

    #[test]
    fn ray_parity_vote_is_three_ray_majority() {
        let (positions, triangles) = cube(1.0);
        let surface = GarmentContactSurface::new(&positions, &triangles);
        let inside = surface.ray_parity_vote(Vec3::new(0.0, 0.0, 0.0)).unwrap();
        assert!(inside.inside);
        assert_eq!(inside.inside_directions, 3);
        assert!(!inside.disagreement);
        let outside = surface.ray_parity_vote(Vec3::new(3.0, 0.0, 0.0)).unwrap();
        assert!(!outside.inside);
        assert_eq!(outside.inside_directions, 0);
        // A point exactly on the surface is an edge case; the vote must not
        // panic and the hit walk must terminate.
        let _ = surface.ray_parity_vote(Vec3::new(0.5, 0.0, 0.0)).unwrap();
    }

    #[test]
    fn ray_first_hit_returns_nearest_intersection() {
        let (positions, triangles) = cube(1.0);
        let surface = GarmentContactSurface::new(&positions, &triangles);
        let hit = surface
            .first_ray_hit(Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), 10.0)
            .unwrap();
        assert!((hit - 0.5).abs() < 1e-5, "hit={hit}");
        assert!(
            surface
                .first_ray_hit(Vec3::new(2.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), 10.0)
                .is_none()
        );
    }

    #[test]
    fn edge_crossing_matches_ray_margin_definition() {
        // A horizontal plane made of two triangles at y=0.
        let plane_positions = vec![
            Vec3::new(-1.0, 0.0, -1.0),
            Vec3::new(1.0, 0.0, -1.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(-1.0, 0.0, 1.0),
        ];
        let plane_triangles = vec![[0, 2, 1], [0, 3, 2]];
        let plane = GarmentContactSurface::new(&plane_positions, &plane_triangles);
        // One vertex below, two above: both edges from the lower vertex cross.
        let crossing = vec![
            Vec3::new(0.0, -0.5, 0.0),
            Vec3::new(0.0, 0.5, 0.0),
            Vec3::new(1.0, 0.5, 0.0),
        ];
        assert_eq!(
            plane.count_garment_edge_crossings(&crossing, &[[0, 1, 2]]),
            2
        );
        // A triangle entirely above the plane does not cross.
        let above = vec![
            Vec3::new(0.0, 0.2, 0.0),
            Vec3::new(0.0, 0.8, 0.0),
            Vec3::new(1.0, 0.8, 0.0),
        ];
        assert_eq!(plane.count_garment_edge_crossings(&above, &[[0, 1, 2]]), 0);
    }

    #[test]
    fn triangle_overlap_pairs_are_actual_intersections() {
        let tri_a = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let shared = vec![
            Vec3::new(0.2, 0.2, -0.5),
            Vec3::new(0.2, 0.2, 0.5),
            Vec3::new(0.4, 0.3, 0.0),
        ];
        let surface_a = GarmentContactSurface::new(&tri_a, &[[0, 1, 2]]);
        let surface_b = GarmentContactSurface::new(&shared, &[[0, 1, 2]]);
        assert_eq!(surface_a.count_triangle_overlaps(&surface_b), 1);

        let separated = vec![
            Vec3::new(0.0, 5.0, 0.0),
            Vec3::new(1.0, 5.0, 0.0),
            Vec3::new(0.0, 6.0, 0.0),
        ];
        let surface_sep = GarmentContactSurface::new(&separated, &[[0, 1, 2]]);
        assert_eq!(surface_a.count_triangle_overlaps(&surface_sep), 0);

        // Coplanar, one triangle fully inside the other.
        let inside = vec![
            Vec3::new(0.1, 0.1, 0.0),
            Vec3::new(0.2, 0.1, 0.0),
            Vec3::new(0.1, 0.2, 0.0),
        ];
        let surface_inside = GarmentContactSurface::new(&inside, &[[0, 1, 2]]);
        assert_eq!(surface_a.count_triangle_overlaps(&surface_inside), 1);
    }

    #[test]
    fn welded_join_rebuilds_a_closed_octahedral_skin() {
        // Two four-sided pyramids meeting at the equator ring.
        let top = vec![
            Vec3::new(0.0, 1.0, 0.0), // apex
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
        ];
        let top_triangles = vec![[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]];
        let bottom = vec![
            Vec3::new(0.0, -1.0, 0.0), // apex
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
        ];
        let bottom_triangles = vec![[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]];
        let joined = join_open_skins(&top, &top_triangles, &bottom, &bottom_triangles).unwrap();
        assert_eq!(joined.report.joined_neck_vertices, 4);
        assert!(joined.report.largest_pair_gap_mm < 1e-6);
        let inside = joined
            .classifier
            .ray_parity_vote(Vec3::new(0.0, 0.0, 0.0))
            .unwrap();
        assert!(inside.inside, "{inside:?}");
        let outside = joined
            .classifier
            .ray_parity_vote(Vec3::new(0.0, 0.0, 3.0))
            .unwrap();
        assert!(!outside.inside);

        // A boundary vertex moved 40 µm out of match (above the 18 µm gate).
        let mut shifted = bottom.clone();
        shifted[1] = Vec3::new(1.0 + 0.000_040, 0.0, 0.0);
        assert!(matches!(
            join_open_skins(&top, &top_triangles, &shifted, &bottom_triangles),
            Err(GarmentContactError::NeckGapTooLarge { .. })
        ));

        // A 10 µm gap is matched by nearest pairing and accepted.
        shifted[1] = Vec3::new(1.0 + 0.000_010, 0.0, 0.0);
        assert!(join_open_skins(&top, &top_triangles, &shifted, &bottom_triangles).is_ok());
    }

    #[test]
    fn weld_merges_coincident_positions_and_rejects_collapsed_triangles() {
        let positions = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 0.000_001), // rounds to the same 1e-5 bucket
        ];
        let triangles = vec![[0, 1, 2], [3, 1, 2]];
        let welded = weld_skin(&positions, &triangles).unwrap();
        assert_eq!(welded.positions.len(), 3);
        assert_eq!(welded.triangles, vec![[0, 1, 2], [0, 1, 2]]);
        assert_eq!(welded.source_to_welded[3], 0);

        let collapsed = vec![[0, 0, 1]];
        assert!(matches!(
            weld_skin(&positions, &collapsed),
            Err(GarmentContactError::DegenerateWeldTriangle { .. })
        ));
    }

    #[test]
    fn boundary_and_nonmanifold_edges_are_reported() {
        let (_, cube_triangles) = cube(1.0);
        assert!(boundary_vertices(&cube_triangles).unwrap().is_empty());
        let nonmanifold = vec![[0, 1, 2], [0, 1, 3], [0, 1, 4]];
        assert!(matches!(
            boundary_vertices(&nonmanifold),
            Err(GarmentContactError::NonManifoldEdge { adjacent: 3, .. })
        ));
    }

    #[test]
    fn shape_report_matches_expected_ratios_and_flips() {
        let (positions, triangles) = tetra();
        let report = compare_shape(&positions, &positions, &triangles).unwrap();
        assert_eq!(report.triangles, 4);
        assert_eq!(report.flipped, 0);
        assert!((report.minimum_normal_dot - 1.0).abs() < 1e-6);
        assert!((report.minimum_area_ratio - 1.0).abs() < 1e-6);
        assert!((report.maximum_area_ratio - 1.0).abs() < 1e-6);

        let scaled: Vec<Vec3> = positions.iter().map(|p| *p * 2.0).collect();
        let report = compare_shape(&positions, &scaled, &triangles).unwrap();
        assert!((report.minimum_area_ratio - 4.0).abs() < 1e-6);
        assert!((report.maximum_area_ratio - 4.0).abs() < 1e-6);
    }

    #[test]
    fn reports_round_trip_json() {
        let report = GarmentContactReport {
            signed_samples: 31_808,
            worst_clearance_mm: 0.2545,
            sample_count_inside_by_0_5_mm: 0,
            sample_count_inside_by_3_mm: 0,
            direction_disagreements: 0,
            edge_crossings: 0,
            head_overlap_pairs: 0,
            body_overlap_pairs: 0,
        };
        let text = serde_json::to_string(&report).unwrap();
        let back: GarmentContactReport = serde_json::from_str(&text).unwrap();
        assert_eq!(report, back);
    }

    fn uv_sphere(rings: usize, sectors: usize, radius: f32) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let mut positions = Vec::with_capacity((rings - 1) * sectors + 2);
        positions.push(Vec3::new(0.0, radius, 0.0));
        for r in 1..rings {
            let theta = std::f32::consts::PI * r as f32 / rings as f32;
            let sin_t = theta.sin();
            let cos_t = theta.cos();
            for s in 0..sectors {
                let phi = 2.0 * std::f32::consts::PI * s as f32 / sectors as f32;
                positions.push(Vec3::new(
                    radius * sin_t * phi.cos(),
                    radius * cos_t,
                    radius * sin_t * phi.sin(),
                ));
            }
        }
        let south = positions.len() as u32;
        positions.push(Vec3::new(0.0, -radius, 0.0));

        let mut triangles = Vec::new();
        for s in 0..sectors {
            let next = (s + 1) % sectors;
            triangles.push([0, (1 + next) as u32, (1 + s) as u32]);
        }
        for r in 0..(rings - 2) {
            let row0 = 1 + r * sectors;
            let row1 = 1 + (r + 1) * sectors;
            for s in 0..sectors {
                let next = (s + 1) % sectors;
                let a = (row0 + s) as u32;
                let b = (row0 + next) as u32;
                let c = (row1 + s) as u32;
                let d = (row1 + next) as u32;
                triangles.push([a, b, d]);
                triangles.push([a, d, c]);
            }
        }
        let last_row = 1 + (rings - 2) * sectors;
        for s in 0..sectors {
            let next = (s + 1) % sectors;
            triangles.push([south, (last_row + s) as u32, (last_row + next) as u32]);
        }
        (positions, triangles)
    }

    #[test]
    fn deep_skewed_bvh_over_128_levels_does_not_panic() {
        // Construct a synthetic right-skewed chain of 160 internal BVH levels
        // (> old fixed 128-entry stack) and verify every query succeeds cleanly.
        let depth = 160_usize;
        let mut positions = Vec::with_capacity(depth * 3);
        let mut triangles = Vec::with_capacity(depth);
        for i in 0..depth {
            let x = i as f32 * 0.01;
            let base = (i * 3) as u32;
            positions.push(Vec3::new(x, 0.0, 0.0));
            positions.push(Vec3::new(x + 0.005, 0.01, 0.0));
            positions.push(Vec3::new(x, 0.0, 0.01));
            triangles.push([base, base + 1, base + 2]);
        }
        let mut surface = GarmentContactSurface::try_new(&positions, &triangles).unwrap();
        let mut nodes = Vec::with_capacity(depth * 2);
        let mut bvh_tris = Vec::with_capacity(depth);
        for (i, &tri) in triangles.iter().enumerate() {
            let a = dv(positions[tri[0] as usize]);
            let b = dv(positions[tri[1] as usize]);
            let c = dv(positions[tri[2] as usize]);
            bvh_tris.push(BvhTri {
                a,
                b,
                c,
                tri_index: i as u32,
            });
        }
        for i in 0..(depth - 1) {
            let t = bvh_tris[i];
            let mut bmin = t.a.min(t.b).min(t.c);
            let mut bmax = t.a.max(t.b).max(t.c);
            for bt in &bvh_tris[(i + 1)..depth] {
                bmin = bmin.min(bt.a).min(bt.b).min(bt.c);
                bmax = bmax.max(bt.a).max(bt.b).max(bt.c);
            }
            let leaf_idx = (nodes.len() + 1) as u32;
            let next_idx = (nodes.len() + 2) as u32;
            nodes.push(BvhNode {
                min: bmin,
                max: bmax,
                start: 0,
                count: 0,
                left: leaf_idx,
                right: next_idx,
            });
            nodes.push(BvhNode {
                min: t.a.min(t.b).min(t.c),
                max: t.a.max(t.b).max(t.c),
                start: i as u32,
                count: 1,
                left: 0,
                right: 0,
            });
        }
        let last = bvh_tris[depth - 1];
        nodes.push(BvhNode {
            min: last.a.min(last.b).min(last.c),
            max: last.a.max(last.b).max(last.c),
            start: (depth - 1) as u32,
            count: 1,
            left: 0,
            right: 0,
        });
        surface.nodes = nodes;
        surface.bvh_tris = bvh_tris;

        let cp = surface.closest_point(Vec3::new(1.5, 0.002, 0.002)).unwrap();
        assert!(cp.distance_m < 0.02);
        let cpw = surface
            .closest_point_within(Vec3::new(1.5, 0.002, 0.002), 0.05)
            .unwrap();
        assert!((cpw.distance_m - cp.distance_m).abs() < 1e-12);
        let _ = surface.first_ray_hit(Vec3::new(-0.1, 0.002, 0.002), Vec3::X, 5.0);
        let hits = surface
            .parity_ray_hits(Vec3::new(-0.1, 0.002, 0.002), [1.0, 0.0, 0.0])
            .unwrap_or(MAX_PARITY_RAY_HITS + 1);
        assert!(hits > 0);
        let _ = surface.overlapping_triangle_pairs(&surface);
    }

    #[test]
    fn single_pass_parity_and_signed_closest_within_match_brute_force_and_report_perf() {
        use std::hint::black_box;
        use std::time::Instant;

        // 48 x 64 sphere = 6,016 triangles (realistic garment-body scale).
        let (positions, triangles) = uv_sphere(48, 64, 0.25);
        let surface = GarmentContactSurface::try_new(&positions, &triangles).unwrap();
        let clearance = 0.002_f64;

        // Generate 2,000 probes: mix of outside-far, outside-near-surface, within clearance, and inside.
        let mut seed = 0x1234_5678_9abc_def0_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f32) / (u32::MAX >> 1) as f32
        };
        let mut probes = Vec::with_capacity(2_000);
        for k in 0..2_000 {
            let dir = Vec3::new(next() * 2.0 - 1.0, next() * 2.0 - 1.0, next() * 2.0 - 1.0)
                .normalize_or(Vec3::Y);
            let r = match k % 10 {
                0 => 0.247 + next() * 0.003,
                1 => 0.250 + next() * 0.002,
                2..=7 => 0.254 + next() * 0.03,
                _ => 0.40 + next() * 0.20,
            };
            probes.push(dir * r);
        }

        // Pre-optimization reference: unordered BVH closest_point + multi-pass unordered parity.
        let old_first_ray_unordered =
            |s: &GarmentContactSurface, o: DVec3, dir: DVec3, max_t: f64| -> Option<f64> {
                let inv = ray_inv_dir(dir);
                let mut best = max_t;
                let mut found = false;
                let mut stack = [0_u32; 128];
                let mut len = 1_usize;
                while len > 0 {
                    len -= 1;
                    let node = s.nodes[stack[len] as usize];
                    if ray_aabb_enter(o, inv, node.min, node.max, best).is_none() {
                        continue;
                    }
                    if node.count > 0 {
                        let start = node.start as usize;
                        let end = start + node.count as usize;
                        for bt in &s.bvh_tris[start..end] {
                            let tri = s.triangles[bt.tri_index as usize];
                            let a = dv(s.positions[tri[0] as usize]);
                            let b = dv(s.positions[tri[1] as usize]);
                            let c = dv(s.positions[tri[2] as usize]);
                            if let Some(t) = ray_triangle_t(o, dir, a, b, c, best)
                                && t < best
                            {
                                best = t;
                                found = true;
                            }
                        }
                    } else {
                        stack[len] = node.left;
                        stack[len + 1] = node.right;
                        len += 2;
                    }
                }
                found.then_some(best)
            };

        let multi_pass_parity = |s: &GarmentContactSurface, p: Vec3| -> bool {
            let mut votes = 0_u8;
            for dir_raw in PARITY_RAY_SOURCE_DIRECTIONS {
                let d = DVec3::new(
                    dir_raw[0] as f32 as f64,
                    dir_raw[1] as f32 as f64,
                    dir_raw[2] as f32 as f64,
                );
                let dir = d / d.length();
                let mut o = dv(p);
                let mut hits = 0_usize;
                while let Some(t) = old_first_ray_unordered(s, o, dir, PARITY_RAY_MAX_DISTANCE) {
                    hits += 1;
                    if hits > MAX_PARITY_RAY_HITS {
                        break;
                    }
                    o += dir * (t + PARITY_RAY_ESCAPE_STEP);
                }
                if hits % 2 == 1 {
                    votes += 1;
                }
            }
            votes >= 2
        };

        let old_closest_unordered = |s: &GarmentContactSurface, q: Vec3| -> ClosestPoint {
            let p = dv(q);
            let mut best: Option<ClosestPoint> = None;
            let mut best_sq = f64::INFINITY;
            let mut stack = [0_u32; 128];
            let mut len = 1_usize;
            while len > 0 {
                len -= 1;
                let node = s.nodes[stack[len] as usize];
                if point_aabb_distance_squared(p, node.min, node.max) > best_sq {
                    continue;
                }
                if node.count > 0 {
                    let start = node.start as usize;
                    let end = start + node.count as usize;
                    for bt in &s.bvh_tris[start..end] {
                        let tri = s.triangles[bt.tri_index as usize];
                        let a = dv(s.positions[tri[0] as usize]);
                        let b = dv(s.positions[tri[1] as usize]);
                        let c = dv(s.positions[tri[2] as usize]);
                        let (qp, bary) = closest_point_on_triangle(p, a, b, c);
                        let d2 = (p - qp).length_squared();
                        if d2 < best_sq {
                            best_sq = d2;
                            best = Some(ClosestPoint {
                                distance_m: d2.sqrt(),
                                triangle: bt.tri_index,
                                point: vec3(qp),
                                barycentric: [bary[0] as f32, bary[1] as f32, bary[2] as f32],
                                normal: vec3((b - a).cross(c - a).normalize_or_zero()),
                            });
                        }
                    }
                } else {
                    stack[len] = node.left;
                    stack[len + 1] = node.right;
                    len += 2;
                }
            }
            best.unwrap()
        };

        // Verify exact parity on all 2,000 probes.
        for &p in &probes {
            let full = surface.signed_closest(&surface, p).unwrap();
            let mp_inside = multi_pass_parity(&surface, p);
            assert_eq!(full.inside, mp_inside, "parity mismatch at {p:?}");
            let full_signed = if full.inside {
                -full.closest.distance_m
            } else {
                full.closest.distance_m
            };
            let fast = surface.signed_closest_within(&surface, p, clearance).unwrap();
            if full_signed < clearance - 1e-12 {
                let got = fast.expect("expected contact hit");
                assert_eq!(got.inside, full.inside);
                assert!((got.closest.distance_m - full.closest.distance_m).abs() < 1e-12);
            } else if full_signed > clearance + 1e-12 {
                assert!(fast.is_none(), "unexpected contact hit at {p:?}: {fast:?}");
            }
        }

        let t0 = Instant::now();
        let mut before_hits = 0_usize;
        for &p in &probes {
            let cp = old_closest_unordered(black_box(&surface), black_box(p));
            let inside = multi_pass_parity(black_box(&surface), black_box(p));
            let signed_m = if inside { -cp.distance_m } else { cp.distance_m };
            if signed_m < clearance {
                before_hits += 1;
            }
        }
        let before_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let mut after_hits = 0_usize;
        for &p in &probes {
            if surface
                .signed_closest_within(black_box(&surface), black_box(p), clearance)
                .unwrap()
                .is_some()
            {
                after_hits += 1;
            }
        }
        let after_ms = t1.elapsed().as_secs_f64() * 1e3;

        assert_eq!(before_hits, after_hits);
        eprintln!(
            "GARMENT_CONTACT_BENCH (6016 tris x 2000 probes): before={before_ms:.2}ms -> after={after_ms:.2}ms ({:.1}x) hits={after_hits}",
            before_ms / after_ms.max(1e-9)
        );
    }

    #[test]
    fn nan_and_inf_bounds_on_ray_and_signed_closest_within_behave_safely() {
        let (positions, triangles) = cube(1.0);
        let surface = GarmentContactSurface::new(&positions, &triangles);

        // NaN / negative max_distance on first_ray_hit must return None (never false hit).
        assert_eq!(surface.first_ray_hit(Vec3::ZERO, Vec3::X, f32::NAN), None);
        assert_eq!(surface.first_ray_hit(Vec3::ZERO, Vec3::X, -1.0), None);
        assert!(surface.first_ray_hit(Vec3::ZERO, Vec3::X, f32::INFINITY).is_some());

        // signed_closest_within edge bounds: NaN -> None, -Inf -> None, +Inf -> matches signed_closest.
        let outside = Vec3::new(2.0, 0.0, 0.0);
        let inside = Vec3::new(0.1, 0.0, 0.0);
        assert_eq!(
            surface.signed_closest_within(&surface, outside, f64::NAN).unwrap(),
            None
        );
        assert_eq!(
            surface.signed_closest_within(&surface, inside, f64::NAN).unwrap(),
            None
        );
        assert_eq!(
            surface
                .signed_closest_within(&surface, inside, f64::NEG_INFINITY)
                .unwrap(),
            None
        );
        let inf_out = surface
            .signed_closest_within(&surface, outside, f64::INFINITY)
            .unwrap()
            .expect("+Inf clearance must return outside hit");
        assert!(!inf_out.inside);
        assert!((inf_out.closest.distance_m - 1.5).abs() < 1e-6);

        // Negative clearance only returns points deeper inside than max_clearance_m.
        assert!(
            surface
                .signed_closest_within(&surface, inside, -0.5)
                .unwrap()
                .is_none()
        );
        assert!(
            surface
                .signed_closest_within(&surface, inside, -0.2)
                .unwrap()
                .is_some()
        );
    }

    /// Fixture-gated validation against the stored Blender audit receipts.
    ///
    /// Set `FOREPLAY_PERSONA_CLOTH_FRAME_DIR` to `/tmp/cloth_frames` (or
    /// another directory with `Baseline/Player-XXXX.meshdata` and
    /// `Fitted/Player-XXXX.meshdata` children). Set
    /// `FOREPLAY_PERSONA_CLOTH_EXPECTED_JSON` to the downloaded
    /// `Nine Frame Signed Clearance.json` (defaults to the checkout path).
    /// The test runs only for frames present in both directions.
    fn read_player_draws(path: &std::path::Path) -> Vec<(Vec<Vec3>, Vec<[u32; 3]>)> {
        let bytes = std::fs::read(path).unwrap();
        let mut offset = 0_usize;
        let mut draws = Vec::new();
        for _ in 0..4 {
            let vertex_count =
                u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
            let index_count =
                u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap()) as usize;
            offset += 8;
            let mut positions = Vec::with_capacity(vertex_count);
            for i in 0..vertex_count {
                let base = offset + i * 24;
                let x = f32::from_le_bytes(bytes[base..base + 4].try_into().unwrap());
                let y = f32::from_le_bytes(bytes[base + 4..base + 8].try_into().unwrap());
                let z = f32::from_le_bytes(bytes[base + 8..base + 12].try_into().unwrap());
                positions.push(Vec3::new(x, y, z));
            }
            offset += vertex_count * 24;
            let mut triangles = Vec::with_capacity(index_count / 3);
            for i in 0..index_count / 3 {
                let base = offset + i * 12;
                let a = u32::from_le_bytes(bytes[base..base + 4].try_into().unwrap());
                let b = u32::from_le_bytes(bytes[base + 4..base + 8].try_into().unwrap());
                let c = u32::from_le_bytes(bytes[base + 8..base + 12].try_into().unwrap());
                triangles.push([a, b, c]);
            }
            offset += index_count * 4;
            draws.push((positions, triangles));
        }
        assert_eq!(offset, bytes.len());
        draws
    }

    #[test]
    #[ignore = "requires extracted Player wardrobe frame captures"]
    fn player_frame_metrics_match_recorded_blender_receipt() {
        let Some(root) = std::env::var_os("FOREPLAY_PERSONA_CLOTH_FRAME_DIR") else {
            return;
        };
        let root = std::path::PathBuf::from(root);
        let expected_path = std::env::var_os("FOREPLAY_PERSONA_CLOTH_EXPECTED_JSON")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../port_mounts/persona-tina-whole-skin-fit/Nine Frame Signed Clearance.json")
            });
        let expected: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&expected_path).unwrap()).unwrap();

        let sampling = ContactSampling::VerticesCentroidsAndEdgeMidpoints;
        let mut checked = 0_usize;
        let mut disagreement_mismatches = 0_usize;
        for entry in expected.as_object().unwrap() {
            let frame = entry.0;
            let frame_number: u32 = frame.parse().unwrap();
            let before_path = root
                .join("Baseline")
                .join(format!("Player-{frame_number:04}.meshdata"));
            let after_path = root
                .join("Fitted")
                .join(format!("Player-{frame_number:04}.meshdata"));
            if !before_path.exists() || !after_path.exists() {
                continue;
            }
            let before = read_player_draws(&before_path);
            let after = read_player_draws(&after_path);
            let joined =
                join_open_skins(&before[0].0, &before[0].1, &before[1].0, &before[1].1).unwrap();
            assert_eq!(
                joined.report.joined_neck_vertices,
                entry.1["classifier"]["joined_neck_vertices"]
                    .as_u64()
                    .unwrap() as usize
            );
            let expected_gap = entry.1["classifier"]["largest_pair_gap_mm"]
                .as_f64()
                .unwrap();
            assert!((joined.report.largest_pair_gap_mm - expected_gap).abs() < 1e-5);

            for (name, draws) in [("baseline", &before), ("candidate", &after)] {
                let report = measure_garment_contact(
                    &draws[2].0,
                    &draws[2].1,
                    &draws[0].0,
                    &draws[0].1,
                    &draws[1].0,
                    &draws[1].1,
                    &joined.classifier,
                    sampling,
                )
                .unwrap();
                let want = &entry.1[name];
                eprintln!("{frame} {name}: {report:?}");
                assert_eq!(
                    report.head_overlap_pairs,
                    want["head_overlap_pairs"].as_u64().unwrap() as usize,
                    "{frame} {name} head pairs"
                );
                assert_eq!(
                    report.body_overlap_pairs,
                    want["body_overlap_pairs"].as_u64().unwrap() as usize,
                    "{frame} {name} body pairs"
                );
                assert_eq!(
                    report.signed_samples,
                    want["signed_samples"].as_u64().unwrap() as usize,
                    "{frame} {name} signed samples"
                );
                assert_eq!(
                    report.sample_count_inside_by_0_5_mm,
                    want["sample_count_inside_by_0_5_mm"].as_u64().unwrap() as usize,
                    "{frame} {name} 0.5 mm"
                );
                assert_eq!(
                    report.sample_count_inside_by_3_mm,
                    want["sample_count_inside_by_3_mm"].as_u64().unwrap() as usize,
                    "{frame} {name} 3 mm"
                );
                // The disagreement counter is a diagnostic over near-grazing
                // rays: the Blender float32 walk and an f64 walk can count a
                // different number of repeated hits on a single triangle at
                // the same probe. Every geometric/pass-fail metric above is
                // asserted exactly; this diagnostic gets a one-probe
                // tolerance (observed: 4 of 18 reports differ by exactly 1).
                let got_dis = report.direction_disagreements;
                let want_dis = want["direction_disagreements"].as_u64().unwrap() as usize;
                assert!(
                    got_dis.abs_diff(want_dis) <= 1,
                    "{frame} {name} disagreements: got {got_dis} want {want_dis}"
                );
                if got_dis != want_dis {
                    disagreement_mismatches += 1;
                    eprintln!(
                        "{frame} {name} grazing disagreement count: got {got_dis} want {want_dis}"
                    );
                }
                let expected_worst = want["worst_clearance_mm"].as_f64().unwrap();
                assert!(
                    (report.worst_clearance_mm - expected_worst).abs() < 0.01,
                    "{frame} {name} worst clearance: got {} want {expected_worst}",
                    report.worst_clearance_mm
                );
            }
            let shape = compare_shape(&before[2].0, &after[2].0, &before[2].1).unwrap();
            let want_shape = &entry.1["top_shape"];
            assert_eq!(
                shape.triangles,
                want_shape["triangles"].as_u64().unwrap() as usize
            );
            assert_eq!(
                shape.flipped,
                want_shape["flipped"].as_u64().unwrap() as usize
            );
            assert!(
                (shape.minimum_normal_dot - want_shape["minimum_normal_dot"].as_f64().unwrap())
                    .abs()
                    < 1e-5
            );
            assert!(
                (shape.minimum_area_ratio - want_shape["minimum_area_ratio"].as_f64().unwrap())
                    .abs()
                    < 1e-5
            );
            assert!(
                (shape.maximum_area_ratio - want_shape["maximum_area_ratio"].as_f64().unwrap())
                    .abs()
                    < 1e-5
            );
            checked += 1;
        }
        assert!(checked > 0, "no frames were found in {root:?}");
        eprintln!(
            "validated {checked} frames against {expected_path:?}; disagreement-counter reports differing: {disagreement_mismatches}"
        );
    }

    /// Fixture-gated: compare the all-121-frame overlap/shape receipt.
    ///
    /// `121 Frame Contact.json` contains only triangle-overlap pairs and the
    /// top shape statistics per frame, so this pass is much cheaper than the
    /// nine-frame signed-clearance test. It validates that the Rust overlap
    /// and shape metrics reproduce Blender's for every captured frame.
    #[test]
    #[ignore = "requires extracted Player wardrobe frame captures"]
    fn player_121_frame_overlap_receipt_matches_recorded_blender_receipt() {
        let Some(root) = std::env::var_os("FOREPLAY_PERSONA_CLOTH_FRAME_DIR") else {
            return;
        };
        let root = std::path::PathBuf::from(root);
        let expected_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/persona-tina-whole-skin-fit/121 Frame Contact.json");
        let expected: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&expected_path).unwrap()).unwrap();
        let mut checked = 0_usize;
        for entry in expected.as_object().unwrap() {
            let frame_number: u32 = entry.0.parse().unwrap();
            let bp = root
                .join("Baseline")
                .join(format!("Player-{frame_number:04}.meshdata"));
            let ap = root
                .join("Fitted")
                .join(format!("Player-{frame_number:04}.meshdata"));
            if !bp.exists() || !ap.exists() {
                continue;
            }
            let before = read_player_draws(&bp);
            let after = read_player_draws(&ap);
            let shape = compare_shape(&before[2].0, &after[2].0, &before[2].1).unwrap();
            let want_shape = &entry.1["top_shape"];
            assert_eq!(
                shape.triangles,
                want_shape["triangles"].as_u64().unwrap() as usize
            );
            assert_eq!(
                shape.flipped,
                want_shape["flipped"].as_u64().unwrap() as usize
            );
            assert!(
                (shape.minimum_normal_dot - want_shape["minimum_normal_dot"].as_f64().unwrap())
                    .abs()
                    < 1e-5
            );
            assert!(
                (shape.minimum_area_ratio - want_shape["minimum_area_ratio"].as_f64().unwrap())
                    .abs()
                    < 1e-5
            );
            assert!(
                (shape.maximum_area_ratio - want_shape["maximum_area_ratio"].as_f64().unwrap())
                    .abs()
                    < 1e-5
            );
            let head = GarmentContactSurface::new(&before[0].0, &before[0].1);
            let body = GarmentContactSurface::new(&before[1].0, &before[1].1);
            for (name, draws) in [("baseline", &before), ("candidate", &after)] {
                let garment = GarmentContactSurface::new(&draws[2].0, &draws[2].1);
                let want = &entry.1[name];
                assert_eq!(
                    head.count_triangle_overlaps(&garment),
                    want["head_overlap_pairs"].as_u64().unwrap() as usize,
                    "{frame_number} {name} head pairs"
                );
                assert_eq!(
                    body.count_triangle_overlaps(&garment),
                    want["body_overlap_pairs"].as_u64().unwrap() as usize,
                    "{frame_number} {name} body pairs"
                );
            }
            checked += 1;
        }
        assert!(checked > 0, "no frames were found in {root:?}");
        eprintln!("validated {checked} recorded frames against {expected_path:?}");
    }
}
