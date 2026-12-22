//! Clean-room Surface Nets 3D SDF Cave Chunk Mesher (`foreplay-core::sdf_caves`).
//!
//! Adapts dual-contouring / Surface Nets extraction (`tartarus` + `ProceduralCaves` style)
//! with 1D profile-curve tunnel modulation (`CaveTunnelCurve`), smooth central-difference
//! SDF-gradient normals, deterministic quad triangulation winding, and a per-frame
//! budgeted `CaveChunkScheduler`.

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// A single control point on a 1D cave tunnel radius profile curve.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CaveProfilePoint {
    /// Normalized position along the tunnel spine (`0.0..=1.0`).
    pub t: f32,
    /// Target tunnel radius at parameter `t` in world units.
    pub radius: f32,
}

/// 1D profile-curve radius modulation along a cave tunnel spline or axis.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct CaveTunnelCurve {
    /// Control points sorted by ascending `t`.
    control_points: Vec<CaveProfilePoint>,
    /// When true, applies cubic smoothstep easing between control points.
    pub smooth_interpolation: bool,
}

impl Default for CaveTunnelCurve {
    fn default() -> Self {
        Self::from_points(
            vec![
                CaveProfilePoint {
                    t: 0.0,
                    radius: 2.2,
                },
                CaveProfilePoint {
                    t: 0.3,
                    radius: 3.6,
                },
                CaveProfilePoint {
                    t: 0.65,
                    radius: 2.4,
                },
                CaveProfilePoint {
                    t: 1.0,
                    radius: 4.0,
                },
            ],
            true,
        )
    }
}

impl CaveTunnelCurve {
    /// Construct a profile curve from arbitrary control points (sorted by `t`).
    #[must_use]
    pub fn from_points(mut points: Vec<CaveProfilePoint>, smooth_interpolation: bool) -> Self {
        points.sort_by(|a, b| a.t.total_cmp(&b.t));
        Self {
            control_points: points,
            smooth_interpolation,
        }
    }

    /// Construct a constant-radius tunnel curve.
    #[must_use]
    pub fn constant(radius: f32) -> Self {
        Self {
            control_points: vec![
                CaveProfilePoint { t: 0.0, radius },
                CaveProfilePoint { t: 1.0, radius },
            ],
            smooth_interpolation: false,
        }
    }

    /// Read-only access to the sorted control points.
    #[must_use]
    pub fn control_points(&self) -> &[CaveProfilePoint] {
        &self.control_points
    }

    /// Sample the modulated tunnel radius at normalized spine parameter `t`.
    #[must_use]
    pub fn sample_radius(&self, t: f32) -> f32 {
        if self.control_points.is_empty() {
            return 1.0;
        }
        if self.control_points.len() == 1 || t <= self.control_points[0].t {
            return self.control_points[0].radius;
        }
        let last = self.control_points[self.control_points.len() - 1];
        if t >= last.t {
            return last.radius;
        }

        for pair in self.control_points.windows(2) {
            let a = pair[0];
            let b = pair[1];
            if t >= a.t && t <= b.t {
                let span = (b.t - a.t).max(1e-6);
                let mut u = ((t - a.t) / span).clamp(0.0, 1.0);
                if self.smooth_interpolation {
                    u = u * u * (3.0 - 2.0 * u);
                }
                return a.radius + (b.radius - a.radius) * u;
            }
        }

        last.radius
    }
}

/// 3D Signed Distance Field contract.
///
/// Sign convention:
/// - `sample(p) < 0.0`: inside solid volume (rock / geometry)
/// - `sample(p) >= 0.0`: empty space / air
/// - `gradient(p, eps)`: outward surface normal pointing from solid into air
pub trait SdfField {
    /// Evaluate signed distance at world-space position `pos`.
    fn sample(&self, pos: Vec3) -> f32;

    /// Smooth unit normal estimated via central differences of the SDF.
    fn gradient(&self, pos: Vec3, eps: f32) -> Vec3 {
        let e = eps.max(1e-4);
        let dx =
            self.sample(pos + Vec3::new(e, 0.0, 0.0)) - self.sample(pos - Vec3::new(e, 0.0, 0.0));
        let dy =
            self.sample(pos + Vec3::new(0.0, e, 0.0)) - self.sample(pos - Vec3::new(0.0, e, 0.0));
        let dz =
            self.sample(pos + Vec3::new(0.0, 0.0, e)) - self.sample(pos - Vec3::new(0.0, 0.0, e));
        let g = Vec3::new(dx, dy, dz);
        let len = g.length();
        if len > 1e-6 { g / len } else { Vec3::Y }
    }
}

/// Analytic solid sphere SDF (`< 0` inside sphere, `> 0` outside).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SphereSdf {
    pub center: Vec3,
    pub radius: f32,
}

impl SdfField for SphereSdf {
    fn sample(&self, pos: Vec3) -> f32 {
        (pos - self.center).length() - self.radius
    }
}

/// Procedural 3D cave SDF carved around a 3D waypoint spline with 1D profile-curve
/// radius modulation and deterministic multi-octave value noise wall displacement.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ProceduralCaveSdf {
    /// Deterministic noise seed.
    pub seed: u64,
    /// Ordered 3D spline waypoints defining the cave tunnel centerline.
    pub spline_points: Vec<Vec3>,
    /// 1D radius profile curve evaluated along the spline `[0.0..=1.0]`.
    pub radius_curve: CaveTunnelCurve,
    /// Amplitude of wall roughness noise in world units.
    pub noise_amplitude: f32,
    /// Base frequency of wall roughness noise.
    pub noise_frequency: f32,
    /// Number of fBm noise octaves (`1..=6`).
    pub noise_octaves: u32,
    /// Optional flat floor plane height (carved flat when `Some`).
    pub floor_y: Option<f32>,
}

impl Default for ProceduralCaveSdf {
    fn default() -> Self {
        Self {
            seed: 0xC47E_5EED,
            spline_points: vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(2.0, -0.5, 8.0),
                Vec3::new(-1.5, 0.5, 16.0),
                Vec3::new(1.0, 0.0, 24.0),
            ],
            radius_curve: CaveTunnelCurve::default(),
            noise_amplitude: 0.45,
            noise_frequency: 0.35,
            noise_octaves: 3,
            floor_y: None,
        }
    }
}

impl ProceduralCaveSdf {
    /// Compute the closest distance from `pos` to the tunnel spline and the normalized
    /// parameter `t` in `0.0..=1.0` along total spline arc length.
    #[must_use]
    pub fn closest_spline_distance_and_t(&self, pos: Vec3) -> (f32, f32) {
        if self.spline_points.is_empty() {
            return (pos.length(), 0.0);
        }
        if self.spline_points.len() == 1 {
            return ((pos - self.spline_points[0]).length(), 0.0);
        }

        let mut total_len = 0.0_f32;
        for seg in self.spline_points.windows(2) {
            total_len += (seg[1] - seg[0]).length();
        }
        let inv_total = if total_len > 1e-6 {
            1.0 / total_len
        } else {
            0.0
        };

        let mut best_dist_sq = f32::INFINITY;
        let mut best_t = 0.0_f32;
        let mut accum_len = 0.0_f32;

        for seg in self.spline_points.windows(2) {
            let a = seg[0];
            let b = seg[1];
            let ab = b - a;
            let seg_len_sq = ab.length_squared();
            let seg_len = seg_len_sq.sqrt();
            let local_u = if seg_len_sq > 1e-8 {
                ((pos - a).dot(ab) / seg_len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let closest = a + ab * local_u;
            let dist_sq = (pos - closest).length_squared();
            if dist_sq < best_dist_sq {
                best_dist_sq = dist_sq;
                best_t = ((accum_len + seg_len * local_u) * inv_total).clamp(0.0, 1.0);
            }
            accum_len += seg_len;
        }

        (best_dist_sq.sqrt(), best_t)
    }

    /// Deterministic 3D fBm value noise in `[-1.0, 1.0]`.
    #[must_use]
    pub fn fbm_noise(&self, pos: Vec3) -> f32 {
        let octaves = self.noise_octaves.clamp(1, 6);
        let mut sum = 0.0_f32;
        let mut amp = 1.0_f32;
        let mut freq = self.noise_frequency.max(1e-4);
        let mut norm = 0.0_f32;

        for oct in 0..octaves {
            let n = value_noise_3d(
                pos * freq,
                self.seed.wrapping_add(u64::from(oct) * 0x9E37_79B9),
            );
            sum += n * amp;
            norm += amp;
            amp *= 0.5;
            freq *= 2.0;
        }

        if norm > 0.0 {
            (sum / norm) * 2.0 - 1.0
        } else {
            0.0
        }
    }
}

impl SdfField for ProceduralCaveSdf {
    fn sample(&self, pos: Vec3) -> f32 {
        let (dist, t) = self.closest_spline_distance_and_t(pos);
        let radius = self.radius_curve.sample_radius(t);
        let noise = if self.noise_amplitude.abs() > 1e-6 {
            self.fbm_noise(pos) * self.noise_amplitude
        } else {
            0.0
        };
        // Positive inside tunnel cavity (air), negative in surrounding rock (solid).
        let mut d = radius - dist + noise;
        if let Some(floor_y) = self.floor_y {
            // Below floor_y becomes solid rock (`< 0`).
            let floor_sdf = pos.y - floor_y;
            d = d.min(floor_sdf);
        }
        d
    }
}

/// Deterministic integer hash for 3D lattice value noise.
#[inline]
fn hash_lattice_3d(ix: i32, iy: i32, iz: i32, seed: u64) -> f32 {
    let mut h = seed;
    h ^= (ix as u64).wrapping_mul(0x9E37_79B1_85EB_CA87);
    h = h.rotate_left(27).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    h ^= (iy as u64).wrapping_mul(0x1656_67B1_9E37_79F9);
    h = h.rotate_left(31).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= (iz as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    ((h >> 40) as f32) / ((1u32 << 24) as f32)
}

/// Smooth trilinear 3D value noise in `[0.0, 1.0]`.
fn value_noise_3d(p: Vec3, seed: u64) -> f32 {
    let x0 = p.x.floor() as i32;
    let y0 = p.y.floor() as i32;
    let z0 = p.z.floor() as i32;

    let fx = p.x - x0 as f32;
    let fy = p.y - y0 as f32;
    let fz = p.z - z0 as f32;

    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let uz = fz * fz * (3.0 - 2.0 * fz);

    let c000 = hash_lattice_3d(x0, y0, z0, seed);
    let c100 = hash_lattice_3d(x0 + 1, y0, z0, seed);
    let c010 = hash_lattice_3d(x0, y0 + 1, z0, seed);
    let c110 = hash_lattice_3d(x0 + 1, y0 + 1, z0, seed);
    let c001 = hash_lattice_3d(x0, y0, z0 + 1, seed);
    let c101 = hash_lattice_3d(x0 + 1, y0, z0 + 1, seed);
    let c011 = hash_lattice_3d(x0, y0 + 1, z0 + 1, seed);
    let c111 = hash_lattice_3d(x0 + 1, y0 + 1, z0 + 1, seed);

    let x00 = c000 + (c100 - c000) * ux;
    let x10 = c010 + (c110 - c010) * ux;
    let x01 = c001 + (c101 - c001) * ux;
    let x11 = c011 + (c111 - c011) * ux;

    let y0v = x00 + (x10 - x00) * uy;
    let y1v = x01 + (x11 - x01) * uy;

    y0v + (y1v - y0v) * uz
}

/// Extracted Surface Nets triangle mesh for a single 3D SDF chunk.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct SdfChunkMesh {
    /// World-space minimum corner of the chunk.
    pub origin: Vec3,
    /// Number of voxel cells along `[X, Y, Z]`.
    pub dims: [usize; 3],
    /// Side length of one voxel cell in world units.
    pub voxel_size: f32,
    /// Vertex positions (edge-crossing centroids per active cell).
    pub positions: Vec<Vec3>,
    /// Smooth unit normals derived from the SDF gradient at each vertex.
    pub normals: Vec<Vec3>,
    /// Triangle index buffer (CCW front-facing winding matching `+grad(sdf)`).
    pub indices: Vec<u32>,
}

impl SdfChunkMesh {
    /// Number of vertices in the chunk mesh.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// Number of triangles in the chunk mesh.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Whether the chunk contains no surface geometry.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
}

/// The 8 corner offsets of a unit voxel cell.
const CUBE_CORNERS: [[usize; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];

/// The 12 undirected edges of a unit voxel cell, indexing into `CUBE_CORNERS`.
const CUBE_EDGES: [[usize; 2]; 12] = [
    // X-parallel
    [0, 1],
    [2, 3],
    [4, 5],
    [6, 7],
    // Y-parallel
    [0, 2],
    [1, 3],
    [4, 6],
    [5, 7],
    // Z-parallel
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
];

const CUBE_FACES: [([usize; 4], [usize; 4]); 6] = [
    ([0, 1, 3, 2], [0, 5, 1, 4]),
    ([4, 5, 7, 6], [2, 7, 3, 6]),
    ([0, 1, 5, 4], [0, 9, 2, 8]),
    ([2, 3, 7, 6], [1, 11, 3, 10]),
    ([0, 2, 6, 4], [4, 10, 6, 8]),
    ([1, 3, 7, 5], [5, 11, 7, 9]),
];

fn crossing_group_root(roots: &[usize; 12], mut edge: usize) -> usize {
    while roots[edge] != edge {
        edge = roots[edge];
    }
    edge
}

/// Resolve ambiguous grid faces in a common orientation for both cells.
/// Separate disconnected patches get distinct vertices within the dual cell.
fn surface_crossing_groups(values: &[f32; 8], crossings: &[Option<Vec3>; 12]) -> [usize; 12] {
    let mut parents = std::array::from_fn(|i| i);
    let mut join = |a, b| {
        let a = crossing_group_root(&parents, a);
        let b = crossing_group_root(&parents, b);
        parents[b.max(a)] = b.min(a);
    };
    for (corners, edges) in CUBE_FACES {
        let mut present = [0; 4];
        let mut count = 0;
        for edge in edges {
            if crossings[edge].is_some() {
                present[count] = edge;
                count += 1;
            }
        }
        if count == 2 {
            join(present[0], present[1]);
        } else if count == 4 {
            let [a, b, c, d] = corners.map(|i| f64::from(values[i]));
            // Asymptotic decider for a bilinear saddle. The tie uses the
            // first corner from the shared canonical face orientation.
            let determinant = a * c - b * d;
            if determinant >= 0.0 {
                join(edges[0], edges[1]);
                join(edges[2], edges[3]);
            } else {
                join(edges[3], edges[0]);
                join(edges[1], edges[2]);
            }
        }
    }
    std::array::from_fn(|edge| crossing_group_root(&parents, edge))
}

/// Extract a 3D Surface Nets chunk mesh from any [`SdfField`].
///
/// - `origin`: world-space minimum corner `(0, 0, 0)` of the chunk.
/// - `dims`: `[nx, ny, nz]` cell counts along each axis (samples `(nx+1)*(ny+1)*(nz+1)` corners).
/// - `voxel_size`: world-space width of each voxel cell.
/// - `sdf`: signed distance field (`< 0` solid, `>= 0` air).
#[must_use]
pub fn extract_surface_nets_chunk<F: SdfField + ?Sized>(
    origin: Vec3,
    dims: [usize; 3],
    voxel_size: f32,
    sdf: &F,
) -> SdfChunkMesh {
    extract_surface_nets(origin, [0; 3], dims, voxel_size, sdf, false)
}

/// Extract a globally addressed tile using a one-cell halo on the lower faces.
/// Adjacent tiles evaluate shared corners and vertices in the same integer grid
/// frame. Only the tile owning an edge emits its quad.
#[must_use]
pub fn extract_surface_nets_tile<F: SdfField + ?Sized>(
    coord: [i32; 3],
    dims: [usize; 3],
    voxel_size: f32,
    sdf: &F,
) -> SdfChunkMesh {
    if dims.into_iter().any(|n| !(1..=128).contains(&n)) {
        return SdfChunkMesh::default();
    }
    let first_cell = std::array::from_fn(|axis| i64::from(coord[axis]) * dims[axis] as i64);
    extract_surface_nets(Vec3::ZERO, first_cell, dims, voxel_size, sdf, true)
}

/// Extract one complete shell with the same face disambiguation as a joined
/// tile. The field should have clearance from the sides of the sample box.
#[must_use]
pub fn extract_surface_nets_shell<F: SdfField + ?Sized>(
    origin: Vec3,
    dims: [usize; 3],
    voxel_size: f32,
    sdf: &F,
) -> SdfChunkMesh {
    if dims.into_iter().any(|n| !(1..=128).contains(&n)) {
        return SdfChunkMesh::default();
    }
    extract_surface_nets(origin, [0; 3], dims, voxel_size, sdf, true)
}

fn extract_surface_nets<F: SdfField + ?Sized>(
    grid_origin: Vec3,
    first_cell: [i64; 3],
    dims: [usize; 3],
    voxel_size: f32,
    sdf: &F,
    joined: bool,
) -> SdfChunkMesh {
    let halo = usize::from(joined);
    let point = |x: usize, y: usize, z: usize| {
        let coords = [x, y, z];
        grid_origin
            + Vec3::from_array(std::array::from_fn(|axis| {
                (first_cell[axis] + coords[axis] as i64 - halo as i64) as f32
            })) * voxel_size
    };
    let origin = point(halo, halo, halo);
    let [nx, ny, nz] = dims;
    let mut mesh = SdfChunkMesh {
        origin,
        dims,
        voxel_size,
        positions: Vec::new(),
        normals: Vec::new(),
        indices: Vec::new(),
    };

    if nx == 0 || ny == 0 || nz == 0 || voxel_size <= 0.0 || !voxel_size.is_finite() {
        return mesh;
    }
    let [nx, ny, nz] = dims.map(|n| n + halo);

    let gx = nx + 1;
    let gy = ny + 1;
    let gz = nz + 1;
    let sample_idx = |x: usize, y: usize, z: usize| -> usize { (z * gy + y) * gx + x };
    let cell_idx = |x: usize, y: usize, z: usize| -> usize { (z * ny + y) * nx + x };

    // 1. Sample SDF on all grid corners.
    let mut samples = vec![0.0_f32; gx * gy * gz];
    for z in 0..gz {
        for y in 0..gy {
            for x in 0..gx {
                let p = point(x, y, z);
                samples[sample_idx(x, y, z)] = sdf.sample(p);
            }
        }
    }

    // 2. For every cell with a sign change, place a dual vertex at the centroid of its
    //    sign-changing edge crossings, with a smooth SDF-gradient normal.
    let mut cell_vertices: Vec<Option<u32>> = vec![None; nx * ny * nz];
    let mut joined_vertices: Vec<[u32; 12]> = Vec::new();
    let grad_eps = (voxel_size * 0.5).max(1e-4);

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let mut corner_vals = [0.0_f32; 8];
                let mut inside_mask: u8 = 0;
                for (i, &[ox, oy, oz]) in CUBE_CORNERS.iter().enumerate() {
                    let v = samples[sample_idx(x + ox, y + oy, z + oz)];
                    corner_vals[i] = v;
                    if v < 0.0 {
                        inside_mask |= 1 << i;
                    }
                }

                if inside_mask == 0 || inside_mask == 0xFF {
                    continue;
                }

                let mut crossings = [None; 12];

                for (edge, &[c0, c1]) in CUBE_EDGES.iter().enumerate() {
                    let v0 = corner_vals[c0];
                    let v1 = corner_vals[c1];
                    if (v0 < 0.0) != (v1 < 0.0) {
                        let denom = v1 - v0;
                        let t = if denom.abs() > 1e-8 {
                            (-v0 / denom).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                        let o0 = CUBE_CORNERS[c0];
                        let o1 = CUBE_CORNERS[c1];
                        let cell = Vec3::new(x as f32, y as f32, z as f32);
                        let corner = |offset: [usize; 3]| {
                            Vec3::new(offset[0] as f32, offset[1] as f32, offset[2] as f32)
                        };
                        let base = if joined { Vec3::ZERO } else { cell };
                        let p0 = base + corner(o0);
                        let p1 = base + corner(o1);
                        crossings[edge] = Some(p0 + (p1 - p0) * t);
                    }
                }

                let cell_origin = if joined { point(x, y, z) } else { origin };
                let mut append = |accum: Vec3, count: u32| {
                    let world_pos = cell_origin + (accum / count as f32) * voxel_size;
                    let vid = mesh.positions.len() as u32;
                    mesh.positions.push(world_pos);
                    mesh.normals.push(sdf.gradient(world_pos, grad_eps));
                    vid
                };
                if joined {
                    let group = surface_crossing_groups(&corner_vals, &crossings);
                    let mut accum = [Vec3::ZERO; 12];
                    let mut counts = [0; 12];
                    for (edge, crossing) in crossings.iter().enumerate() {
                        if let Some(p) = crossing {
                            accum[group[edge]] += *p;
                            counts[group[edge]] += 1;
                        }
                    }
                    let ids: [u32; 12] = std::array::from_fn(|i| {
                        if counts[i] > 0 {
                            append(accum[i], counts[i])
                        } else {
                            u32::MAX
                        }
                    });
                    cell_vertices[cell_idx(x, y, z)] = Some(joined_vertices.len() as u32);
                    joined_vertices.push(std::array::from_fn(|edge| ids[group[edge]]));
                } else {
                    let mut accum = Vec3::ZERO;
                    let mut count = 0;
                    for p in crossings.into_iter().flatten() {
                        accum += p;
                        count += 1;
                    }
                    if count > 0 {
                        cell_vertices[cell_idx(x, y, z)] = Some(append(accum, count));
                    }
                }
            }
        }
    }

    let cell_vertex = |x, y, z, edge| {
        cell_vertices[cell_idx(x, y, z)].and_then(|id| {
            let id = if joined {
                joined_vertices[id as usize][edge]
            } else {
                id
            };
            (id != u32::MAX).then_some(id)
        })
    };

    // Helper to triangulate a CCW quad `[v0, v1, v2, v3]` deterministically.
    let mut emit_quad = |v0: u32, v1: u32, v2: u32, v3: u32, flip: bool| {
        if !flip {
            mesh.indices.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
        } else {
            mesh.indices.extend_from_slice(&[v0, v3, v2, v0, v2, v1]);
        }
    };

    // 3a. Emit quads for interior X-aligned edges `(x, y, z) -> (x+1, y, z)`.
    for z in 1..nz {
        for y in 1..ny {
            for x in halo..nx {
                let v0 = samples[sample_idx(x, y, z)];
                let v1 = samples[sample_idx(x + 1, y, z)];
                if (v0 < 0.0) == (v1 < 0.0) {
                    continue;
                }
                if let (Some(c00), Some(c10), Some(c11), Some(c01)) = (
                    cell_vertex(x, y - 1, z - 1, 3),
                    cell_vertex(x, y, z - 1, 2),
                    cell_vertex(x, y, z, 0),
                    cell_vertex(x, y - 1, z, 1),
                ) {
                    // Normal points +X when v0 < 0 (solid at x, air at x+1).
                    emit_quad(c00, c10, c11, c01, v0 >= 0.0);
                }
            }
        }
    }

    // 3b. Emit quads for interior Y-aligned edges `(x, y, z) -> (x, y+1, z)`.
    for z in 1..nz {
        for y in halo..ny {
            for x in 1..nx {
                let v0 = samples[sample_idx(x, y, z)];
                let v1 = samples[sample_idx(x, y + 1, z)];
                if (v0 < 0.0) == (v1 < 0.0) {
                    continue;
                }
                if let (Some(c00), Some(c01), Some(c11), Some(c10)) = (
                    cell_vertex(x - 1, y, z - 1, 7),
                    cell_vertex(x - 1, y, z, 5),
                    cell_vertex(x, y, z, 4),
                    cell_vertex(x, y, z - 1, 6),
                ) {
                    // Normal points +Y when v0 < 0 (solid at y, air at y+1).
                    emit_quad(c00, c01, c11, c10, v0 >= 0.0);
                }
            }
        }
    }

    // 3c. Emit quads for interior Z-aligned edges `(x, y, z) -> (x, y, z+1)`.
    for z in halo..nz {
        for y in 1..ny {
            for x in 1..nx {
                let v0 = samples[sample_idx(x, y, z)];
                let v1 = samples[sample_idx(x, y, z + 1)];
                if (v0 < 0.0) == (v1 < 0.0) {
                    continue;
                }
                if let (Some(c00), Some(c10), Some(c11), Some(c01)) = (
                    cell_vertex(x - 1, y - 1, z, 11),
                    cell_vertex(x, y - 1, z, 10),
                    cell_vertex(x, y, z, 8),
                    cell_vertex(x - 1, y, z, 9),
                ) {
                    // Normal points +Z when v0 < 0 (solid at z, air at z+1).
                    emit_quad(c00, c10, c11, c01, v0 >= 0.0);
                }
            }
        }
    }

    mesh
}

/// Incremental surface-mesh delta emitted for a single dirty 3D SDF brick.
///
/// Designed to feed directly into GPU meshlet-DAG page-pool & CWBVH8 BLAS mutators
/// without rebuilding unchanged bricks across the world.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct SdfBrickDelta {
    /// Brick grid coordinate `[bx, by, bz]`.
    pub brick_key: [i32; 3],
    /// World-space minimum corner of the brick AABB.
    pub aabb_min: [f32; 3],
    /// World-space maximum corner of the brick AABB.
    pub aabb_max: [f32; 3],
    /// Cumulative number of blast/carve operations that dirtied this brick.
    pub carve_op_count: u32,
    /// Extracted Surface Nets vertex positions in world space.
    pub positions: Vec<[f32; 3]>,
    /// Extracted smooth SDF-gradient vertex normals.
    pub normals: Vec<[f32; 3]>,
    /// Triangle index buffer (CCW front-facing winding matching `+grad(sdf)`).
    pub indices: Vec<u32>,
    /// Monotonically increasing per-brick generation counter (starts at 1).
    pub generation: u32,
}

impl SdfBrickDelta {
    /// Number of vertices in the extracted brick delta.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// Number of triangles in the extracted brick delta.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Whether the brick now contains no surface geometry (fully carved or fully solid).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
}

/// Live CSG destruction or deposition operation applied to a [`DestructibleSdfVolume`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum SdfCarveOp {
    /// Carve a spherical crater out of solid geometry (turns interior to air `> 0`).
    SphereCarve { center: Vec3, radius: f32 },
    /// Deposit a solid sphere (turns interior to solid `< 0`).
    SphereAdd { center: Vec3, radius: f32 },
    /// Carve an axis-aligned box breach out of solid geometry.
    BoxCarve { center: Vec3, half_extents: Vec3 },
}

impl SdfCarveOp {
    /// World-space AABB `(min, max)` affected by this operation.
    #[must_use]
    pub fn world_aabb(&self) -> (Vec3, Vec3) {
        match *self {
            Self::SphereCarve { center, radius } | Self::SphereAdd { center, radius } => {
                let r = Vec3::splat(radius.max(0.0));
                (center - r, center + r)
            }
            Self::BoxCarve {
                center,
                half_extents,
            } => {
                let h = half_extents.max(Vec3::ZERO);
                (center - h, center + h)
            }
        }
    }

    /// Combine this operation with an existing SDF sample `d` (`< 0` solid, `>= 0` air).
    #[inline]
    #[must_use]
    pub fn apply(&self, pos: Vec3, d: f32) -> f32 {
        match *self {
            Self::SphereCarve { center, radius } => {
                let cavity = radius - (pos - center).length();
                d.max(cavity)
            }
            Self::SphereAdd { center, radius } => {
                let solid = (pos - center).length() - radius;
                d.min(solid)
            }
            Self::BoxCarve {
                center,
                half_extents,
            } => {
                let q = (pos - center).abs() - half_extents;
                let box_sdf = q.max(Vec3::ZERO).length() + q.max_element().min(0.0);
                d.max(-box_sdf)
            }
        }
    }
}

/// Compute the inclusive brick coordinate range overlapping world AABB `[min, max]`
/// expanded by a 1-voxel Surface Nets boundary margin.
fn overlapping_brick_range(
    brick_dims: [usize; 3],
    voxel_size: f32,
    aabb_min: Vec3,
    aabb_max: Vec3,
) -> ([i32; 3], [i32; 3]) {
    let vs = voxel_size.max(1e-4);
    let margin = Vec3::splat(vs);
    let lo = aabb_min - margin;
    let hi = aabb_max + margin;
    let bx = ((brick_dims[0].max(1) as f32) * vs).max(1e-4);
    let by = ((brick_dims[1].max(1) as f32) * vs).max(1e-4);
    let bz = ((brick_dims[2].max(1) as f32) * vs).max(1e-4);

    let min_c = [
        (lo.x / bx).floor() as i32,
        (lo.y / by).floor() as i32,
        (lo.z / bz).floor() as i32,
    ];
    let max_c = [
        (hi.x / bx).floor() as i32,
        (hi.y / by).floor() as i32,
        (hi.z / bz).floor() as i32,
    ];
    (min_c, max_c)
}

/// Incremental destructible SDF volume wrapping any base [`SdfField`].
///
/// Tracks per-brick dirty flags, carve operation counts, and monotonic generation counters
/// so blasts and digging only re-extract affected bricks instead of rebuilding the world.
#[derive(Clone, Debug)]
pub struct DestructibleSdfVolume<F: SdfField> {
    base: F,
    /// Cell dimensions of each brick `[nx, ny, nz]`.
    pub brick_dims: [usize; 3],
    /// World-space size of one voxel cell.
    pub voxel_size: f32,
    ops: Vec<SdfCarveOp>,
    dirty_bricks: BTreeSet<[i32; 3]>,
    brick_generations: BTreeMap<[i32; 3], u32>,
    brick_op_counts: BTreeMap<[i32; 3], u32>,
}

impl<F: SdfField> DestructibleSdfVolume<F> {
    /// Wrap a base SDF field into a live destructible brick volume.
    #[must_use]
    pub fn new(base: F, brick_dims: [usize; 3], voxel_size: f32) -> Self {
        Self {
            base,
            brick_dims,
            voxel_size: voxel_size.max(1e-4),
            ops: Vec::new(),
            dirty_bricks: BTreeSet::new(),
            brick_generations: BTreeMap::new(),
            brick_op_counts: BTreeMap::new(),
        }
    }

    /// Borrow the underlying base SDF field.
    #[must_use]
    pub fn base(&self) -> &F {
        &self.base
    }

    /// Mutably borrow the underlying base SDF field.
    pub fn base_mut(&mut self) -> &mut F {
        &mut self.base
    }

    /// World-space minimum corner of brick `brick_key`.
    #[must_use]
    pub fn brick_origin(&self, brick_key: [i32; 3]) -> Vec3 {
        Vec3::new(
            (brick_key[0] as f32) * (self.brick_dims[0] as f32) * self.voxel_size,
            (brick_key[1] as f32) * (self.brick_dims[1] as f32) * self.voxel_size,
            (brick_key[2] as f32) * (self.brick_dims[2] as f32) * self.voxel_size,
        )
    }

    /// World-space `(min, max)` AABB of brick `brick_key`.
    #[must_use]
    pub fn brick_bounds(&self, brick_key: [i32; 3]) -> ([f32; 3], [f32; 3]) {
        let min = self.brick_origin(brick_key);
        let max = min
            + Vec3::new(
                (self.brick_dims[0] as f32) * self.voxel_size,
                (self.brick_dims[1] as f32) * self.voxel_size,
                (self.brick_dims[2] as f32) * self.voxel_size,
            );
        (min.to_array(), max.to_array())
    }

    /// Mark an explicit brick coordinate dirty (e.g., for initial region seeding).
    pub fn mark_brick_dirty(&mut self, brick_key: [i32; 3]) {
        self.dirty_bricks.insert(brick_key);
    }

    /// Apply a CSG carve/deposit operation and mark only overlapping bricks dirty.
    ///
    /// Returns the number of bricks affected by this operation.
    pub fn apply_op(&mut self, op: SdfCarveOp) -> usize {
        self.ops.push(op);
        let (aabb_min, aabb_max) = op.world_aabb();
        let (min_c, max_c) =
            overlapping_brick_range(self.brick_dims, self.voxel_size, aabb_min, aabb_max);
        let mut affected = 0usize;
        for bz in min_c[2]..=max_c[2] {
            for by in min_c[1]..=max_c[1] {
                for bx in min_c[0]..=max_c[0] {
                    let key = [bx, by, bz];
                    self.dirty_bricks.insert(key);
                    let count = self.brick_op_counts.entry(key).or_insert(0);
                    *count = count.saturating_add(1);
                    affected += 1;
                }
            }
        }
        affected
    }

    /// Carve a spherical crater at `center` with `radius` and dirty only overlapping bricks.
    pub fn carve_sphere(&mut self, center: Vec3, radius: f32) -> usize {
        self.apply_op(SdfCarveOp::SphereCarve { center, radius })
    }

    /// Deposit a solid sphere at `center` with `radius` and dirty only overlapping bricks.
    pub fn add_sphere(&mut self, center: Vec3, radius: f32) -> usize {
        self.apply_op(SdfCarveOp::SphereAdd { center, radius })
    }

    /// Carve an axis-aligned box breach and dirty only overlapping bricks.
    pub fn carve_box(&mut self, center: Vec3, half_extents: Vec3) -> usize {
        self.apply_op(SdfCarveOp::BoxCarve {
            center,
            half_extents,
        })
    }

    /// Total number of CSG operations recorded in this volume.
    #[must_use]
    pub fn op_count(&self) -> usize {
        self.ops.len()
    }

    /// Number of bricks currently awaiting extraction.
    #[must_use]
    pub fn dirty_brick_count(&self) -> usize {
        self.dirty_bricks.len()
    }

    /// Read-only view of the currently dirty brick coordinates.
    #[must_use]
    pub fn dirty_bricks(&self) -> &BTreeSet<[i32; 3]> {
        &self.dirty_bricks
    }

    /// Current extraction generation of `brick_key` (`0` if never extracted).
    #[must_use]
    pub fn brick_generation(&self, brick_key: [i32; 3]) -> u32 {
        self.brick_generations.get(&brick_key).copied().unwrap_or(0)
    }

    /// Cumulative carve/blast operation count that has touched `brick_key`.
    #[must_use]
    pub fn brick_op_count(&self, brick_key: [i32; 3]) -> u32 {
        self.brick_op_counts.get(&brick_key).copied().unwrap_or(0)
    }

    /// Drain all dirty bricks, extract their Surface Nets meshes incrementally,
    /// advance their per-brick generation counters, and return the resulting deltas.
    pub fn drain_dirty_brick_deltas(&mut self) -> Vec<SdfBrickDelta> {
        let dirty: Vec<[i32; 3]> = std::mem::take(&mut self.dirty_bricks).into_iter().collect();
        let mut deltas = Vec::with_capacity(dirty.len());

        for brick_key in dirty {
            let origin = self.brick_origin(brick_key);
            let (aabb_min, aabb_max) = self.brick_bounds(brick_key);
            let mesh = extract_surface_nets_chunk(origin, self.brick_dims, self.voxel_size, self);
            let gen_entry = self.brick_generations.entry(brick_key).or_insert(0);
            *gen_entry = gen_entry.saturating_add(1);
            let generation = *gen_entry;
            let carve_op_count = self.brick_op_counts.get(&brick_key).copied().unwrap_or(0);

            deltas.push(SdfBrickDelta {
                brick_key,
                aabb_min,
                aabb_max,
                carve_op_count,
                positions: mesh.positions.into_iter().map(|p| p.to_array()).collect(),
                normals: mesh.normals.into_iter().map(|n| n.to_array()).collect(),
                indices: mesh.indices,
                generation,
            });
        }

        deltas
    }
}

impl<F: SdfField> SdfField for DestructibleSdfVolume<F> {
    fn sample(&self, pos: Vec3) -> f32 {
        let mut d = self.base.sample(pos);
        for op in &self.ops {
            d = op.apply(pos, d);
        }
        d
    }
}

/// Budgeted per-frame streaming scheduler for 3D SDF cave chunks.
#[derive(Clone, Debug)]
pub struct CaveChunkScheduler {
    /// Cell dimensions of each chunk `[nx, ny, nz]`.
    pub chunk_dims: [usize; 3],
    /// World-space size of one voxel cell.
    pub voxel_size: f32,
    /// Maximum number of chunks meshed and installed per `step_frame` call.
    pub max_chunks_per_frame: usize,
    joined_boundaries: bool,
    pending_queue: VecDeque<[i32; 3]>,
    pending_set: BTreeSet<[i32; 3]>,
    installed: BTreeMap<[i32; 3], SdfChunkMesh>,
    dirty_bricks: BTreeSet<[i32; 3]>,
    brick_generations: BTreeMap<[i32; 3], u32>,
    brick_op_counts: BTreeMap<[i32; 3], u32>,
}

impl CaveChunkScheduler {
    /// Create a new cave chunk scheduler with an explicit per-frame install budget.
    #[must_use]
    pub fn new(chunk_dims: [usize; 3], voxel_size: f32, max_chunks_per_frame: usize) -> Self {
        Self {
            chunk_dims,
            voxel_size,
            max_chunks_per_frame: max_chunks_per_frame.max(1),
            joined_boundaries: false,
            pending_queue: VecDeque::new(),
            pending_set: BTreeSet::new(),
            installed: BTreeMap::new(),
            dirty_bricks: BTreeSet::new(),
            brick_generations: BTreeMap::new(),
            brick_op_counts: BTreeMap::new(),
        }
    }

    /// Use shared boundary vertices and single ownership of seam quads across
    /// the entire scheduled volume. Call before requesting or installing tiles.
    #[must_use]
    pub fn with_joined_boundaries(mut self) -> Self {
        self.joined_boundaries = true;
        self
    }

    fn extract<F: SdfField + ?Sized>(&self, coord: [i32; 3], sdf: &F) -> SdfChunkMesh {
        if self.joined_boundaries {
            extract_surface_nets_tile(coord, self.chunk_dims, self.voxel_size, sdf)
        } else {
            extract_surface_nets_chunk(
                self.chunk_origin(coord),
                self.chunk_dims,
                self.voxel_size,
                sdf,
            )
        }
    }

    /// World-space origin of chunk coordinate `coord`.
    #[must_use]
    pub fn chunk_origin(&self, coord: [i32; 3]) -> Vec3 {
        Vec3::new(
            (coord[0] as f32) * (self.chunk_dims[0] as f32) * self.voxel_size,
            (coord[1] as f32) * (self.chunk_dims[1] as f32) * self.voxel_size,
            (coord[2] as f32) * (self.chunk_dims[2] as f32) * self.voxel_size,
        )
    }

    /// World-space `(min, max)` AABB of chunk coordinate `coord`.
    #[must_use]
    pub fn chunk_bounds(&self, coord: [i32; 3]) -> ([f32; 3], [f32; 3]) {
        let min = self.chunk_origin(coord);
        let max = min
            + Vec3::new(
                (self.chunk_dims[0] as f32) * self.voxel_size,
                (self.chunk_dims[1] as f32) * self.voxel_size,
                (self.chunk_dims[2] as f32) * self.voxel_size,
            );
        (min.to_array(), max.to_array())
    }

    /// Enqueue a chunk coordinate for meshing if not already installed or queued.
    pub fn request_chunk(&mut self, coord: [i32; 3]) {
        if !self.installed.contains_key(&coord) && self.pending_set.insert(coord) {
            self.pending_queue.push_back(coord);
        }
    }

    /// Enqueue a cubic region of chunks around `center` within Chebyshev `radius_chunks`.
    pub fn request_region(&mut self, center: [i32; 3], radius_chunks: i32) {
        let r = radius_chunks.max(0);
        for dz in -r..=r {
            for dy in -r..=r {
                for dx in -r..=r {
                    self.request_chunk([center[0] + dx, center[1] + dy, center[2] + dz]);
                }
            }
        }
    }

    /// Force an already-installed chunk to be re-meshed on a subsequent frame and mark it dirty.
    pub fn mark_dirty(&mut self, coord: [i32; 3]) {
        if self.pending_set.insert(coord) {
            self.pending_queue.push_back(coord);
        }
        self.dirty_bricks.insert(coord);
        let count = self.brick_op_counts.entry(coord).or_insert(0);
        *count = count.saturating_add(1);
    }

    /// Mark all bricks overlapping world-space AABB `[min, max]` dirty for incremental extraction.
    ///
    /// Returns the number of bricks marked dirty.
    pub fn mark_region_dirty_aabb(&mut self, min: Vec3, max: Vec3) -> usize {
        let (min, max) = if self.joined_boundaries {
            // A change can affect a shared halo cell or its finite-difference normal.
            let gradient_support = Vec3::splat(self.voxel_size * 0.5);
            (min - gradient_support, max + gradient_support * 3.0)
        } else {
            (min, max)
        };
        let (min_c, max_c) = overlapping_brick_range(self.chunk_dims, self.voxel_size, min, max);
        let mut count = 0usize;
        for bz in min_c[2]..=max_c[2] {
            for by in min_c[1]..=max_c[1] {
                for bx in min_c[0]..=max_c[0] {
                    self.mark_dirty([bx, by, bz]);
                    count += 1;
                }
            }
        }
        count
    }

    /// Mark all bricks overlapping a spherical blast/carve region dirty.
    pub fn mark_sphere_dirty(&mut self, center: Vec3, radius: f32) -> usize {
        let r = Vec3::splat(radius.max(0.0));
        self.mark_region_dirty_aabb(center - r, center + r)
    }

    /// Number of bricks currently marked dirty for incremental delta extraction.
    #[must_use]
    pub fn dirty_brick_count(&self) -> usize {
        self.dirty_bricks.len()
    }

    /// Current delta extraction generation of chunk `coord` (`0` if never extracted as a delta).
    #[must_use]
    pub fn brick_generation(&self, coord: [i32; 3]) -> u32 {
        self.brick_generations.get(&coord).copied().unwrap_or(0)
    }

    /// Drain all dirty bricks, re-extract only those chunks from `sdf`, update `installed`,
    /// and return their [`SdfBrickDelta`] payloads for downstream GPU meshlet/CWBVH8 mutation.
    pub fn drain_dirty_brick_deltas<F: SdfField + ?Sized>(
        &mut self,
        sdf: &F,
    ) -> Vec<SdfBrickDelta> {
        let dirty: Vec<[i32; 3]> = std::mem::take(&mut self.dirty_bricks).into_iter().collect();
        let mut deltas = Vec::with_capacity(dirty.len());

        for coord in dirty {
            // Remove from pending queue if it was also queued via `mark_dirty`.
            if self.pending_set.remove(&coord) {
                self.pending_queue.retain(|&c| c != coord);
            }

            let (aabb_min, aabb_max) = self.chunk_bounds(coord);
            let mesh = self.extract(coord, sdf);
            let positions: Vec<[f32; 3]> = mesh.positions.iter().map(|p| p.to_array()).collect();
            let normals: Vec<[f32; 3]> = mesh.normals.iter().map(|n| n.to_array()).collect();
            let indices = mesh.indices.clone();
            self.installed.insert(coord, mesh);

            let gen_entry = self.brick_generations.entry(coord).or_insert(0);
            *gen_entry = gen_entry.saturating_add(1);
            let generation = *gen_entry;
            let carve_op_count = self.brick_op_counts.get(&coord).copied().unwrap_or(0);

            deltas.push(SdfBrickDelta {
                brick_key: coord,
                aabb_min,
                aabb_max,
                carve_op_count,
                positions,
                normals,
                indices,
                generation,
            });
        }

        deltas
    }

    /// Process up to `max_chunks_per_frame` queued chunks and install their extracted meshes.
    /// Returns the list of chunk coordinates installed during this frame.
    pub fn step_frame<F: SdfField + ?Sized>(&mut self, sdf: &F) -> Vec<[i32; 3]> {
        let budget = self.max_chunks_per_frame.max(1);
        let mut installed_this_frame = Vec::with_capacity(budget.min(self.pending_queue.len()));

        for _ in 0..budget {
            let Some(coord) = self.pending_queue.pop_front() else {
                break;
            };
            self.pending_set.remove(&coord);
            let mesh = self.extract(coord, sdf);
            self.installed.insert(coord, mesh);
            installed_this_frame.push(coord);
        }

        installed_this_frame
    }

    /// Evict installed and pending chunks outside Chebyshev `keep_radius` from `center`.
    /// Returns the number of installed chunks removed.
    pub fn evict_outside(&mut self, center: [i32; 3], keep_radius: i32) -> usize {
        let r = keep_radius.max(0);
        let is_inside = |c: [i32; 3]| -> bool {
            (c[0] - center[0]).abs() <= r
                && (c[1] - center[1]).abs() <= r
                && (c[2] - center[2]).abs() <= r
        };

        let before = self.installed.len();
        self.installed.retain(|&coord, _| is_inside(coord));
        self.pending_queue.retain(|&coord| is_inside(coord));
        self.pending_set.retain(|&coord| is_inside(coord));
        before - self.installed.len()
    }

    /// Retrieve an installed chunk mesh by chunk coordinate.
    #[must_use]
    pub fn get_chunk(&self, coord: [i32; 3]) -> Option<&SdfChunkMesh> {
        self.installed.get(&coord)
    }

    /// Number of chunks waiting in the build queue.
    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.pending_queue.len()
    }

    /// Number of chunks currently installed.
    #[must_use]
    pub fn installed_count(&self) -> usize {
        self.installed.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tunnel_curve_interpolates_and_clamps_radii() {
        let curve = CaveTunnelCurve::from_points(
            vec![
                CaveProfilePoint {
                    t: 1.0,
                    radius: 5.0,
                },
                CaveProfilePoint {
                    t: 0.0,
                    radius: 1.0,
                },
                CaveProfilePoint {
                    t: 0.5,
                    radius: 3.0,
                },
            ],
            false,
        );
        assert!((curve.sample_radius(-0.5) - 1.0).abs() < 1e-6);
        assert!((curve.sample_radius(0.0) - 1.0).abs() < 1e-6);
        assert!((curve.sample_radius(0.25) - 2.0).abs() < 1e-6);
        assert!((curve.sample_radius(0.5) - 3.0).abs() < 1e-6);
        assert!((curve.sample_radius(0.75) - 4.0).abs() < 1e-6);
        assert!((curve.sample_radius(1.5) - 5.0).abs() < 1e-6);
    }

    #[test]
    fn surface_nets_sphere_has_valid_outward_winding_and_normals() {
        let sphere = SphereSdf {
            center: Vec3::splat(4.0),
            radius: 2.5,
        };
        let mesh = extract_surface_nets_chunk(Vec3::ZERO, [8, 8, 8], 1.0, &sphere);

        assert!(mesh.vertex_count() > 20, "sphere should generate vertices");
        assert!(
            mesh.triangle_count() > 40,
            "sphere should generate triangles"
        );
        assert_eq!(mesh.positions.len(), mesh.normals.len());
        assert_eq!(mesh.indices.len() % 3, 0);

        // Every vertex normal should point radially outward from sphere center.
        for (&pos, &n) in mesh.positions.iter().zip(mesh.normals.iter()) {
            let radial = (pos - sphere.center).normalize();
            assert!(
                n.dot(radial) > 0.9,
                "vertex normal {n:?} should align with outward radial {radial:?}"
            );
            assert!((n.length() - 1.0).abs() < 1e-3);
        }

        // Every triangle's geometric face normal must agree with outward radial direction.
        for tri in mesh.indices.chunks_exact(3) {
            let p0 = mesh.positions[tri[0] as usize];
            let p1 = mesh.positions[tri[1] as usize];
            let p2 = mesh.positions[tri[2] as usize];
            let face_n = (p1 - p0).cross(p2 - p0);
            let centroid = (p0 + p1 + p2) / 3.0;
            let radial = centroid - sphere.center;
            assert!(
                face_n.dot(radial) > 0.0,
                "triangle winding must face outward (dot={})",
                face_n.dot(radial)
            );
        }
    }

    #[test]
    fn surface_nets_extraction_is_deterministic() {
        let cave = ProceduralCaveSdf::default();
        let a = extract_surface_nets_chunk(Vec3::new(-4.0, -4.0, 0.0), [8, 8, 8], 1.0, &cave);
        let b = extract_surface_nets_chunk(Vec3::new(-4.0, -4.0, 0.0), [8, 8, 8], 1.0, &cave);
        assert_eq!(a, b);
        assert!(!a.is_empty(), "default cave tunnel should intersect chunk");
    }

    #[test]
    fn procedural_cave_tunnel_carves_open_interior_and_solid_walls() {
        let cave = ProceduralCaveSdf {
            seed: 42,
            spline_points: vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 16.0)],
            radius_curve: CaveTunnelCurve::constant(3.0),
            noise_amplitude: 0.0,
            noise_frequency: 0.25,
            noise_octaves: 2,
            floor_y: Some(-2.0),
        };
        // Center of tunnel is open air (> 0), bounded by floor_y = -2.0 (exact SDF = 2.0)
        assert!((cave.sample(Vec3::new(0.0, 0.0, 8.0)) - 2.0).abs() < 1e-5);
        // Slightly above center: 2.5m from floor and 2.5m from tunnel wall
        assert!((cave.sample(Vec3::new(0.0, 0.5, 8.0)) - 2.5).abs() < 1e-5);
        // Far outside tunnel is solid rock (< 0)
        assert!(cave.sample(Vec3::new(6.0, 0.0, 8.0)) < -2.5);
        // Below floor_y is solid rock (< 0)
        assert!(cave.sample(Vec3::new(0.0, -2.5, 8.0)) < 0.0);
    }

    #[test]
    fn chunk_scheduler_respects_per_frame_budget_and_eviction() {
        let cave = ProceduralCaveSdf::default();
        let mut scheduler = CaveChunkScheduler::new([4, 4, 4], 1.0, 2);

        scheduler.request_region([0, 0, 0], 1); // 3x3x3 = 27 chunks
        assert_eq!(scheduler.pending_count(), 27);
        assert_eq!(scheduler.installed_count(), 0);

        let frame1 = scheduler.step_frame(&cave);
        assert_eq!(frame1.len(), 2);
        assert_eq!(scheduler.installed_count(), 2);
        assert_eq!(scheduler.pending_count(), 25);

        let frame2 = scheduler.step_frame(&cave);
        assert_eq!(frame2.len(), 2);
        assert_eq!(scheduler.installed_count(), 4);
        assert_eq!(scheduler.pending_count(), 23);

        // Evict everything outside center [10, 10, 10] radius 0
        let evicted = scheduler.evict_outside([10, 10, 10], 0);
        assert_eq!(evicted, 4);
        assert_eq!(scheduler.installed_count(), 0);
        assert_eq!(scheduler.pending_count(), 0);
    }

    /// Helper solid rock half-space (`y < 16.0` is solid `< 0`, `y >= 16.0` is air).
    struct SolidRockBlock;
    impl SdfField for SolidRockBlock {
        fn sample(&self, pos: Vec3) -> f32 {
            pos.y - 16.0
        }
    }

    #[test]
    fn destructible_sdf_volume_tracks_only_affected_bricks_and_keeps_unchanged_clean() {
        let mut vol = DestructibleSdfVolume::new(SolidRockBlock, [8, 8, 8], 1.0);

        // Carve a small sphere well inside brick [0, 0, 0] (world [0..8]^3).
        let affected = vol.carve_sphere(Vec3::new(4.0, 4.0, 4.0), 2.0);
        assert_eq!(
            affected, 1,
            "central blast should only dirty brick [0, 0, 0]"
        );
        assert_eq!(vol.dirty_brick_count(), 1);
        assert!(vol.dirty_bricks().contains(&[0, 0, 0]));
        assert!(!vol.dirty_bricks().contains(&[2, 0, 0]));

        let deltas = vol.drain_dirty_brick_deltas();
        assert_eq!(deltas.len(), 1);
        assert_eq!(vol.dirty_brick_count(), 0);

        let d = &deltas[0];
        assert_eq!(d.brick_key, [0, 0, 0]);
        assert_eq!(d.aabb_min, [0.0, 0.0, 0.0]);
        assert_eq!(d.aabb_max, [8.0, 8.0, 8.0]);
        assert_eq!(d.carve_op_count, 1);
        assert_eq!(d.generation, 1);
        assert!(
            d.vertex_count() > 12,
            "crater should extract surface vertices"
        );
        assert!(
            d.triangle_count() > 20,
            "crater should extract surface triangles"
        );

        // Unchanged distant brick remains at generation 0 and op count 0.
        assert_eq!(vol.brick_generation([2, 0, 0]), 0);
        assert_eq!(vol.brick_op_count([2, 0, 0]), 0);
        // Center of blast is now open air (> 0), outside blast in rock is still solid (< 0).
        assert!(vol.sample(Vec3::new(4.0, 4.0, 4.0)) > 1.5);
        assert!(vol.sample(Vec3::new(20.0, 4.0, 4.0)) < -10.0);
    }

    #[test]
    fn destructible_sdf_volume_multi_blast_crater_extraction_and_generations() {
        let mut vol = DestructibleSdfVolume::new(SolidRockBlock, [8, 8, 8], 1.0);

        // First blast inside brick [0, 0, 0]
        vol.carve_sphere(Vec3::new(3.5, 4.0, 4.0), 1.8);
        let batch1 = vol.drain_dirty_brick_deltas();
        assert_eq!(batch1.len(), 1);
        assert_eq!(batch1[0].generation, 1);
        assert_eq!(batch1[0].carve_op_count, 1);

        // Second blast overlapping the same brick + a third blast in brick [3, 0, 0]
        vol.carve_sphere(Vec3::new(4.5, 4.0, 4.0), 1.8);
        vol.carve_box(Vec3::new(28.0, 4.0, 4.0), Vec3::splat(1.5));
        assert_eq!(vol.op_count(), 3);

        let batch2 = vol.drain_dirty_brick_deltas();
        assert_eq!(batch2.len(), 2);

        let b0 = batch2.iter().find(|d| d.brick_key == [0, 0, 0]).unwrap();
        let b3 = batch2.iter().find(|d| d.brick_key == [3, 0, 0]).unwrap();
        assert_eq!(b0.generation, 2);
        assert_eq!(b0.carve_op_count, 2);
        assert!(!b0.is_empty());
        assert_eq!(b3.generation, 1);
        assert_eq!(b3.carve_op_count, 1);
        assert!(!b3.is_empty());

        // Intermediate bricks [1, 0, 0] and [2, 0, 0] were never dirtied.
        assert_eq!(vol.brick_generation([1, 0, 0]), 0);
        assert_eq!(vol.brick_generation([2, 0, 0]), 0);
    }

    #[test]
    fn chunk_scheduler_drain_dirty_brick_deltas_incremental() {
        let mut vol = DestructibleSdfVolume::new(ProceduralCaveSdf::default(), [6, 6, 6], 1.0);
        let mut scheduler = CaveChunkScheduler::new([6, 6, 6], 1.0, 4);

        // Seed 2 installed chunks
        scheduler.request_chunk([0, 0, 0]);
        scheduler.request_chunk([5, 0, 0]);
        let installed = scheduler.step_frame(&vol);
        assert_eq!(installed.len(), 2);

        // Carve near [0, 0, 0] and notify scheduler
        let blast_center = Vec3::new(3.0, 3.0, 3.0);
        vol.carve_sphere(blast_center, 1.5);
        let marked = scheduler.mark_sphere_dirty(blast_center, 1.5);
        assert_eq!(marked, 1);
        assert_eq!(scheduler.dirty_brick_count(), 1);

        let deltas = scheduler.drain_dirty_brick_deltas(&vol);
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].brick_key, [0, 0, 0]);
        assert_eq!(deltas[0].generation, 1);
        assert_eq!(deltas[0].carve_op_count, 1);
        assert_eq!(scheduler.dirty_brick_count(), 0);
        assert_eq!(scheduler.brick_generation([0, 0, 0]), 1);
        assert_eq!(scheduler.brick_generation([5, 0, 0]), 0);
    }
}
