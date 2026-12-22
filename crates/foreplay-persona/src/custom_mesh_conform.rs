// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Reference-character mesh-to-Persona custom mesh conformer.
//!
//! Fits a neutral Persona template topology onto an arbitrary target scan mesh
//! using:
//! 1. Closed-form rigid + uniform-scale landmark alignment (Horn's 1987 unit
//!    quaternion method with exact symmetric 4×4 Jacobi eigensolver).
//! 2. Flat AABB BVH closest-point-on-triangle projection with vertex-normal
//!    compatibility filtering within `max_projection_dist_m`.
//! 3. Displacement-space umbrella Laplacian regularization (shrink-free) and
//!    weighted landmark pinning.
//! 4. Optional UV/split boundary-loop seam welding and aligned-space bilateral
//!    X-axis symmetrization.
//! 5. Quality reporting (`mean_surface_error_mm`, `max_landmark_error_mm`,
//!    `matched_landmarks`, `is_finite_and_bounded`) and sparse morph delta
//!    extraction ready for [`crate::PersonaBodySolver`].

#![forbid(unsafe_code)]

use std::collections::HashMap;

use bevy_math::{DVec3, Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Minimum dot product between template and target normals for a surface
/// projection candidate to be accepted (rejects opposing back-faces while
/// tolerating strong local curvature changes).
const NORMAL_COMPAT_MIN_DOT: f32 = 0.15;

/// Threshold (meters) below which per-vertex morph deltas are omitted from
/// [`ConformResult::sparse_morph_deltas`].
const SPARSE_DELTA_EPSILON_M: f32 = 1e-6;

/// Rest-space coincidence tolerance (meters) for welding duplicate boundary
/// seam vertices when [`TopologyConformConfig::weld_boundary_loops`] is enabled.
const BOUNDARY_SEAM_WELD_TOL_M: f32 = 1e-4;

/// Maximum triangles stored inside a single BVH leaf node.
const BVH_LEAF_MAX_TRIS: usize = 8;

/// Target scan mesh and landmark correspondences supplied to
/// [`CustomMeshConformer::conform_template_to_scan`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CustomMeshInput {
    /// Target mesh vertex positions in meters.
    pub positions: Vec<Vec3>,
    /// Optional per-vertex normals (unit length expected). If the length does
    /// not match `positions`, area-weighted vertex normals are computed from
    /// `indices`.
    pub normals: Vec<Vec3>,
    /// Target mesh triangle index buffer.
    pub indices: Vec<[u32; 3]>,
    /// Landmark correspondences mapping `(template_vertex_idx, target_world_pos)`.
    pub landmark_correspondences: Vec<(u32, Vec3)>,
}

/// Configuration controlling iterative non-rigid topology conforming.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TopologyConformConfig {
    /// Number of Laplacian-regularized projection iterations to execute.
    pub laplacian_iterations: u32,
    /// Relative weight `[0.0, 1.0]` of displacement-space Laplacian smoothing.
    /// Higher values yield smoother, more rigid wraps; lower values hug the scan
    /// more tightly.
    pub stiffness: f32,
    /// Pinning weight for landmark correspondences during each iteration.
    pub landmark_weight: f32,
    /// Maximum allowed distance (meters) when projecting a template vertex onto
    /// a normal-compatible target triangle.
    pub max_projection_dist_m: f32,
    /// Enforces bilateral X-axis symmetry in the aligned template frame after
    /// conforming.
    pub symmetrize: bool,
    /// Welds coincident/split boundary-loop seam vertices so UV or patch seams
    /// remain watertight.
    pub weld_boundary_loops: bool,
}

impl Default for TopologyConformConfig {
    fn default() -> Self {
        Self {
            laplacian_iterations: 20,
            stiffness: 0.35,
            landmark_weight: 12.0,
            max_projection_dist_m: 0.25,
            symmetrize: false,
            weld_boundary_loops: true,
        }
    }
}

/// Quality metrics produced by [`CustomMeshConformer::conform_template_to_scan`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct ConformQualityReport {
    /// Mean distance from conformed template vertices to the target surface in millimeters.
    pub mean_surface_error_mm: f32,
    /// Maximum distance from matched landmark vertices to their target positions in millimeters.
    pub max_landmark_error_mm: f32,
    /// Count of valid, finite landmark correspondences matched onto the template.
    pub matched_landmarks: usize,
    /// `true` if all output vertices, deltas, and metrics are finite and within sanity bounds.
    pub is_finite_and_bounded: bool,
}

/// Output of [`CustomMeshConformer::conform_template_to_scan`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ConformResult {
    /// Conformed vertex positions matching the input template vertex order.
    pub conformed_positions: Vec<Vec3>,
    /// Non-zero `(template_vertex_idx, delta)` displacements such that
    /// `template_positions[idx] + delta == conformed_positions[idx]`, ready
    /// for [`crate::PersonaBodySolver`] sparse morph quantization.
    pub sparse_morph_deltas: Vec<(u32, Vec3)>,
    /// Geometric fit and validity report.
    pub report: ConformQualityReport,
}

/// Stateless conformer that wraps a Persona template topology onto a custom
/// target scan mesh.
#[derive(Debug, Clone, Copy, Default)]
pub struct CustomMeshConformer;

impl CustomMeshConformer {
    /// Computes the optimal least-squares similarity transform
    /// `(translation, rotation, uniform_scale)` mapping template landmark
    /// vertices onto target world positions:
    ///
    /// `p_target ≈ rotation * (uniform_scale * p_template) + translation`.
    ///
    /// Uses Horn's (1987) closed-form unit quaternion formulation solved via a
    /// symmetric 4×4 Jacobi eigensolver in `f64`, guaranteeing a proper rotation
    /// (`det = +1`, never a reflection).
    #[must_use]
    pub fn rigid_landmark_align(
        template: &[Vec3],
        correspondences: &[(u32, Vec3)],
    ) -> (Vec3, Quat, f32) {
        let mut pairs: Vec<(DVec3, DVec3)> = Vec::with_capacity(correspondences.len());
        for &(idx, target) in correspondences {
            if let Some(&src) = template.get(idx as usize)
                && src.is_finite()
                && target.is_finite()
            {
                pairs.push((src.as_dvec3(), target.as_dvec3()));
            }
        }

        if pairs.is_empty() {
            return (Vec3::ZERO, Quat::IDENTITY, 1.0);
        }

        let inv_n = 1.0 / (pairs.len() as f64);
        let mut c_src = DVec3::ZERO;
        let mut c_dst = DVec3::ZERO;
        for &(s, d) in &pairs {
            c_src += s;
            c_dst += d;
        }
        c_src *= inv_n;
        c_dst *= inv_n;

        if pairs.len() == 1 {
            return ((c_dst - c_src).as_vec3(), Quat::IDENTITY, 1.0);
        }

        // Cross-covariance matrix S = sum (x_i * y_i^T) and source variance.
        let mut sxx = 0.0_f64;
        let mut sxy = 0.0_f64;
        let mut sxz = 0.0_f64;
        let mut syx = 0.0_f64;
        let mut syy = 0.0_f64;
        let mut syz = 0.0_f64;
        let mut szx = 0.0_f64;
        let mut szy = 0.0_f64;
        let mut szz = 0.0_f64;
        let mut var_x = 0.0_f64;

        for &(s, d) in &pairs {
            let x = s - c_src;
            let y = d - c_dst;
            var_x += x.length_squared();
            sxx += x.x * y.x;
            sxy += x.x * y.y;
            sxz += x.x * y.z;
            syx += x.y * y.x;
            syy += x.y * y.y;
            syz += x.y * y.z;
            szx += x.z * y.x;
            szy += x.z * y.y;
            szz += x.z * y.z;
        }

        if var_x <= 1e-18 {
            return ((c_dst - c_src).as_vec3(), Quat::IDENTITY, 1.0);
        }

        // Horn's 4x4 symmetric matrix N in [w, qx, qy, qz] order.
        let n_mat = [
            [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
            [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
            [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
            [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
        ];

        let (max_eigval, mut q_vec) = dominant_eigenvector_4x4(n_mat);
        if q_vec[0] < 0.0 {
            for c in &mut q_vec {
                *c = -*c;
            }
        }

        let rot_raw = Quat::from_xyzw(
            q_vec[1] as f32,
            q_vec[2] as f32,
            q_vec[3] as f32,
            q_vec[0] as f32,
        );
        let rotation = if rot_raw.length_squared() > 1e-12 && rot_raw.is_finite() {
            rot_raw.normalize()
        } else {
            Quat::IDENTITY
        };

        let scale_f64 = if max_eigval.is_finite() && max_eigval > 1e-12 {
            (max_eigval / var_x).clamp(1e-6, 1e6)
        } else {
            1.0
        };
        let scale = scale_f64 as f32;
        let translation = (c_dst - scale_f64 * (rotation.as_dquat() * c_src)).as_vec3();

        if !translation.is_finite() || !rotation.is_finite() || !scale.is_finite() {
            return (Vec3::ZERO, Quat::IDENTITY, 1.0);
        }
        (translation, rotation, scale)
    }

    /// Conforms `template_positions` (with topology `template_tris`) onto
    /// `target` according to `config`.
    #[must_use]
    pub fn conform_template_to_scan(
        template_positions: &[Vec3],
        template_tris: &[[u32; 3]],
        target: &CustomMeshInput,
        config: &TopologyConformConfig,
    ) -> ConformResult {
        let vert_count = template_positions.len();
        if vert_count == 0 {
            return ConformResult {
                conformed_positions: Vec::new(),
                sparse_morph_deltas: Vec::new(),
                report: ConformQualityReport {
                    mean_surface_error_mm: 0.0,
                    max_landmark_error_mm: 0.0,
                    matched_landmarks: 0,
                    is_finite_and_bounded: true,
                },
            };
        }

        // Collect valid finite landmark correspondences for both rigid alignment
        // and per-vertex pinning (averaging duplicates targeting the same vertex).
        let mut landmark_accum: HashMap<usize, (DVec3, u32)> = HashMap::new();
        let mut matched_landmarks = 0usize;
        for &(idx, pos) in &target.landmark_correspondences {
            let i = idx as usize;
            if i < vert_count && template_positions[i].is_finite() && pos.is_finite() {
                let entry = landmark_accum.entry(i).or_insert((DVec3::ZERO, 0));
                entry.0 += pos.as_dvec3();
                entry.1 += 1;
                matched_landmarks += 1;
            }
        }
        let mut landmark_targets: Vec<Option<Vec3>> = vec![None; vert_count];
        for (i, (sum, count)) in landmark_accum {
            landmark_targets[i] = Some((sum / f64::from(count)).as_vec3());
        }

        // 1. Rigid + uniform-scale landmark alignment.
        let (translation, rotation, scale) = if matched_landmarks > 0 {
            Self::rigid_landmark_align(template_positions, &target.landmark_correspondences)
        } else {
            (Vec3::ZERO, Quat::IDENTITY, 1.0)
        };
        let aligned_positions: Vec<Vec3> = template_positions
            .iter()
            .map(|&p| {
                if p.is_finite() {
                    rotation * (scale * p) + translation
                } else {
                    Vec3::ZERO
                }
            })
            .collect();

        // 2. Build template topology (adjacency + boundary vertices).
        let (neighbors, is_boundary) = build_template_adjacency(vert_count, template_tris);

        // 3. Build target surface BVH with resolved vertex normals.
        let target_normals = resolve_target_normals(target);
        let bvh = TargetSurfaceBvh::build(&target.positions, &target_normals, &target.indices);

        // 4. Iterative displacement-space Laplacian regularization + surface
        //    projection + landmark pinning.
        let mut positions = aligned_positions.clone();
        let mut next_positions = positions.clone();
        let mut tpl_normals = vec![Vec3::ZERO; vert_count];

        let base_stiffness = if config.stiffness.is_finite() {
            config.stiffness.clamp(0.0, 1.0)
        } else {
            0.35
        };
        let landmark_weight = if config.landmark_weight.is_finite() {
            config.landmark_weight.max(0.0)
        } else {
            0.0
        };
        let max_proj_dist = if config.max_projection_dist_m.is_finite() {
            config.max_projection_dist_m.max(0.0)
        } else {
            0.0
        };

        let iters = config.laplacian_iterations;
        let seam_pairs = if config.weld_boundary_loops {
            find_coincident_boundary_clusters(template_positions, &is_boundary)
        } else {
            Vec::new()
        };

        for iter in 0..iters {
            compute_vertex_normals(&positions, template_tris, &mut tpl_normals);

            // Coarse-to-fine annealing: stay stiffer early, tighten gently on
            // later iterations while still respecting configured stiffness.
            let progress = if iters > 1 {
                (iter as f32) / ((iters - 1) as f32)
            } else {
                1.0
            };
            let w_lap = base_stiffness * (1.0 - 0.6 * progress);

            for i in 0..vert_count {
                let cur = positions[i];
                let aligned = aligned_positions[i];

                // Displacement-space umbrella Laplacian preserves rest curvature
                // without shrinking convex surfaces.
                let reg_pos = if neighbors[i].is_empty() {
                    cur
                } else {
                    let mut avg_delta = Vec3::ZERO;
                    for &nbr in &neighbors[i] {
                        let nbr_i = nbr as usize;
                        avg_delta += positions[nbr_i] - aligned_positions[nbr_i];
                    }
                    avg_delta /= neighbors[i].len() as f32;
                    aligned + avg_delta
                };

                let surf_hit = if max_proj_dist > 0.0 {
                    bvh.closest_compatible_point(cur, tpl_normals[i], max_proj_dist)
                } else {
                    None
                };

                let mut accum = Vec3::ZERO;
                let mut total_w = 0.0_f32;

                if w_lap > 0.0 && !neighbors[i].is_empty() {
                    accum += reg_pos * w_lap;
                    total_w += w_lap;
                }
                if let Some(proj) = surf_hit {
                    accum += proj;
                    total_w += 1.0;
                }
                if let Some(lm) = landmark_targets[i]
                    && landmark_weight > 0.0
                {
                    accum += lm * landmark_weight;
                    total_w += landmark_weight;
                }

                let updated = if total_w > 0.0 { accum / total_w } else { cur };
                next_positions[i] = if updated.is_finite() { updated } else { cur };
            }

            std::mem::swap(&mut positions, &mut next_positions);

            if config.weld_boundary_loops && !seam_pairs.is_empty() {
                weld_clusters(&mut positions, &seam_pairs);
            }
        }

        // 5. Optional bilateral X-axis symmetrization in aligned template space.
        if config.symmetrize {
            symmetrize_in_aligned_frame(
                template_positions,
                &mut positions,
                translation,
                rotation,
                scale,
            );
            if config.weld_boundary_loops && !seam_pairs.is_empty() {
                weld_clusters(&mut positions, &seam_pairs);
            }
        }

        // 6. Compute surface and landmark quality metrics.
        let mut final_normals = vec![Vec3::ZERO; vert_count];
        compute_vertex_normals(&positions, template_tris, &mut final_normals);

        let mut surface_err_sum_m = 0.0_f64;
        let mut all_finite = true;
        if bvh.has_triangles() {
            for (i, &p) in positions.iter().enumerate() {
                if !p.is_finite() {
                    all_finite = false;
                    continue;
                }
                let dist = bvh
                    .closest_compatible_point(p, final_normals[i], f32::MAX)
                    .map(|q| p.distance(q))
                    .or_else(|| bvh.closest_point_any(p).map(|q| p.distance(q)))
                    .unwrap_or(0.0);
                if dist.is_finite() {
                    surface_err_sum_m += f64::from(dist);
                } else {
                    all_finite = false;
                }
            }
        } else {
            for &p in &positions {
                if !p.is_finite() {
                    all_finite = false;
                }
            }
        }
        let mean_surface_error_mm = ((surface_err_sum_m / (vert_count as f64)) * 1000.0) as f32;

        let mut max_landmark_error_mm = 0.0_f32;
        for &(idx, target_pos) in &target.landmark_correspondences {
            let i = idx as usize;
            if i < vert_count && template_positions[i].is_finite() && target_pos.is_finite() {
                let err_mm = positions[i].distance(target_pos) * 1000.0;
                if err_mm.is_finite() {
                    max_landmark_error_mm = max_landmark_error_mm.max(err_mm);
                } else {
                    all_finite = false;
                }
            }
        }

        // 7. Extract non-zero sparse morph deltas relative to the original template.
        let mut sparse_morph_deltas = Vec::new();
        for (i, (&tpl, &conf)) in template_positions.iter().zip(positions.iter()).enumerate() {
            let delta = conf - tpl;
            if !delta.is_finite() {
                all_finite = false;
                continue;
            }
            if delta.length() > SPARSE_DELTA_EPSILON_M {
                sparse_morph_deltas.push((i as u32, delta));
            }
        }

        let is_finite_and_bounded = all_finite
            && mean_surface_error_mm.is_finite()
            && max_landmark_error_mm.is_finite()
            && positions_within_bounds(
                template_positions,
                &target.positions,
                &positions,
                max_proj_dist,
            );

        ConformResult {
            conformed_positions: positions,
            sparse_morph_deltas,
            report: ConformQualityReport {
                mean_surface_error_mm,
                max_landmark_error_mm,
                matched_landmarks,
                is_finite_and_bounded,
            },
        }
    }
}

/// Exact symmetric 4×4 Jacobi eigensolver returning `(max_eigenvalue, eigenvector)`.
fn dominant_eigenvector_4x4(mut a: [[f64; 4]; 4]) -> (f64, [f64; 4]) {
    let mut v = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    for _ in 0..50 {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = a[0][1].abs();
        for (i, row) in a.iter().enumerate() {
            for (j, &val_raw) in row.iter().enumerate().skip(i + 1) {
                let val = val_raw.abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }

        if max_off <= 1e-15 {
            break;
        }

        let apq = a[p][q];
        let diff = a[q][q] - a[p][p];
        let t = if apq.abs() < diff.abs() * 1e-36 {
            apq / diff
        } else {
            let phi = diff / (2.0 * apq);
            let denom = phi.abs() + (1.0 + phi * phi).sqrt();
            if phi < 0.0 { -1.0 / denom } else { 1.0 / denom }
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let tau = s / (1.0 + c);

        a[p][p] -= t * apq;
        a[q][q] += t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        let mut new_col_p = a[p];
        let mut new_col_q = a[q];
        for (r, row) in a.iter_mut().enumerate() {
            if r != p && r != q {
                let arp = row[p];
                let arq = row[q];
                let new_rp = arp - s * (arq + tau * arp);
                let new_rq = arq + s * (arp - tau * arq);
                row[p] = new_rp;
                row[q] = new_rq;
                new_col_p[r] = new_rp;
                new_col_q[r] = new_rq;
            }
        }
        a[p] = new_col_p;
        a[q] = new_col_q;

        for row in &mut v {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = vrp - s * (vrq + tau * vrp);
            row[q] = vrq + s * (vrp - tau * vrq);
        }
    }

    let mut best_k = 0;
    let mut best_val = a[0][0];
    for (k, row) in a.iter().enumerate().skip(1) {
        if row[k] > best_val {
            best_val = row[k];
            best_k = k;
        }
    }

    let mut vec = [v[0][best_k], v[1][best_k], v[2][best_k], v[3][best_k]];
    let len = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2] + vec[3] * vec[3]).sqrt();
    if len > 1e-18 {
        for c in &mut vec {
            *c /= len;
        }
    } else {
        vec = [1.0, 0.0, 0.0, 0.0];
    }
    (best_val, vec)
}

fn build_template_adjacency(vert_count: usize, tris: &[[u32; 3]]) -> (Vec<Vec<u32>>, Vec<bool>) {
    let mut neighbors = vec![Vec::new(); vert_count];
    let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::new();

    for &[a, b, c] in tris {
        let (ai, bi, ci) = (a as usize, b as usize, c as usize);
        if ai >= vert_count || bi >= vert_count || ci >= vert_count {
            continue;
        }
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if u == v {
                continue;
            }
            let key = if u < v { (u, v) } else { (v, u) };
            *edge_counts.entry(key).or_insert(0) += 1;
            let un = &mut neighbors[u as usize];
            if !un.contains(&v) {
                un.push(v);
            }
            let vn = &mut neighbors[v as usize];
            if !vn.contains(&u) {
                vn.push(u);
            }
        }
    }

    let mut is_boundary = vec![false; vert_count];
    for ((u, v), count) in edge_counts {
        if count == 1 {
            is_boundary[u as usize] = true;
            is_boundary[v as usize] = true;
        }
    }

    (neighbors, is_boundary)
}

fn compute_vertex_normals(positions: &[Vec3], tris: &[[u32; 3]], out: &mut [Vec3]) {
    out.fill(Vec3::ZERO);
    let n = positions.len();
    for &[a, b, c] in tris {
        let (ai, bi, ci) = (a as usize, b as usize, c as usize);
        if ai >= n || bi >= n || ci >= n {
            continue;
        }
        let pa = positions[ai];
        let pb = positions[bi];
        let pc = positions[ci];
        if !pa.is_finite() || !pb.is_finite() || !pc.is_finite() {
            continue;
        }
        // Area-weighted face normal (magnitude = 2 * triangle area).
        let fn_w = (pb - pa).cross(pc - pa);
        if fn_w.is_finite() {
            out[ai] += fn_w;
            out[bi] += fn_w;
            out[ci] += fn_w;
        }
    }
    for normal in out.iter_mut() {
        *normal = normal.normalize_or_zero();
    }
}

fn resolve_target_normals(target: &CustomMeshInput) -> Vec<Vec3> {
    if target.normals.len() == target.positions.len() {
        target
            .normals
            .iter()
            .map(|&n| {
                if n.is_finite() {
                    n.normalize_or_zero()
                } else {
                    Vec3::ZERO
                }
            })
            .collect()
    } else {
        let mut computed = vec![Vec3::ZERO; target.positions.len()];
        compute_vertex_normals(&target.positions, &target.indices, &mut computed);
        computed
    }
}

fn find_coincident_boundary_clusters(
    template_positions: &[Vec3],
    is_boundary: &[bool],
) -> Vec<Vec<usize>> {
    let mut bverts: Vec<usize> = is_boundary
        .iter()
        .enumerate()
        .filter_map(|(i, &flag)| (flag && template_positions[i].is_finite()).then_some(i))
        .collect();
    if bverts.len() < 2 {
        return Vec::new();
    }

    bverts.sort_by(|&a, &b| template_positions[a].x.total_cmp(&template_positions[b].x));

    let mut parent: Vec<usize> = (0..bverts.len()).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    for i in 0..bverts.len() {
        let pi = template_positions[bverts[i]];
        for j in (i + 1)..bverts.len() {
            let pj = template_positions[bverts[j]];
            if pj.x - pi.x > BOUNDARY_SEAM_WELD_TOL_M {
                break;
            }
            if pi.distance_squared(pj) <= BOUNDARY_SEAM_WELD_TOL_M * BOUNDARY_SEAM_WELD_TOL_M {
                let ri = find(&mut parent, i);
                let rj = find(&mut parent, j);
                if ri != rj {
                    parent[rj] = ri;
                }
            }
        }
    }

    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for (local_idx, &vert_idx) in bverts.iter().enumerate() {
        let root = find(&mut parent, local_idx);
        groups.entry(root).or_default().push(vert_idx);
    }

    groups
        .into_values()
        .filter(|cluster| cluster.len() > 1)
        .collect()
}

fn weld_clusters(positions: &mut [Vec3], clusters: &[Vec<usize>]) {
    for cluster in clusters {
        let mut sum = DVec3::ZERO;
        let mut count = 0u32;
        for &idx in cluster {
            let p = positions[idx];
            if p.is_finite() {
                sum += p.as_dvec3();
                count += 1;
            }
        }
        if count == 0 {
            continue;
        }
        let avg = (sum / f64::from(count)).as_vec3();
        for &idx in cluster {
            positions[idx] = avg;
        }
    }
}

fn symmetrize_in_aligned_frame(
    template_positions: &[Vec3],
    positions: &mut [Vec3],
    translation: Vec3,
    rotation: Quat,
    scale: f32,
) {
    let vert_count = template_positions.len();
    if vert_count == 0 || scale <= 1e-6 || !scale.is_finite() {
        return;
    }

    let mut min_p = Vec3::splat(f32::INFINITY);
    let mut max_p = Vec3::splat(f32::NEG_INFINITY);
    for &p in template_positions {
        if p.is_finite() {
            min_p = min_p.min(p);
            max_p = max_p.max(p);
        }
    }
    let diag = if min_p.is_finite() && max_p.is_finite() {
        (max_p - min_p).length()
    } else {
        0.0
    };
    let sym_tol = (diag * 0.005).max(1e-4);
    let sym_tol_sq = sym_tol * sym_tol;

    // Sort indices by template X so mirror lookup is O(V * k) instead of O(V^2).
    let mut sorted_x: Vec<usize> = (0..vert_count)
        .filter(|&i| template_positions[i].is_finite())
        .collect();
    sorted_x.sort_by(|&a, &b| template_positions[a].x.total_cmp(&template_positions[b].x));

    let mut nearest: Vec<Option<usize>> = vec![None; vert_count];
    for &i in &sorted_x {
        let p = template_positions[i];
        let mirrored = Vec3::new(-p.x, p.y, p.z);
        let start =
            sorted_x.partition_point(|&idx| template_positions[idx].x < mirrored.x - sym_tol);
        let mut best_j = None;
        let mut best_d2 = sym_tol_sq;
        for &j in &sorted_x[start..] {
            let q = template_positions[j];
            if q.x > mirrored.x + sym_tol {
                break;
            }
            let d2 = mirrored.distance_squared(q);
            if d2 <= best_d2 {
                best_d2 = d2;
                best_j = Some(j);
            }
        }
        nearest[i] = best_j;
    }

    let inv_rot = rotation.inverse();
    let inv_scale = 1.0 / scale;
    let mut local: Vec<Vec3> = positions
        .iter()
        .map(|&p| (inv_rot * (p - translation)) * inv_scale)
        .collect();

    for i in 0..vert_count {
        let Some(j) = nearest[i] else {
            continue;
        };
        if nearest[j] != Some(i) {
            continue;
        }
        if i == j {
            local[i].x = 0.0;
        } else if i < j {
            let pi = local[i];
            let pj = local[j];
            let sym_x = 0.5 * (pi.x - pj.x);
            let sym_y = 0.5 * (pi.y + pj.y);
            let sym_z = 0.5 * (pi.z + pj.z);
            local[i] = Vec3::new(sym_x, sym_y, sym_z);
            local[j] = Vec3::new(-sym_x, sym_y, sym_z);
        }
    }

    for (dst, &lp) in positions.iter_mut().zip(local.iter()) {
        let wp = rotation * (scale * lp) + translation;
        if wp.is_finite() {
            *dst = wp;
        }
    }
}

fn positions_within_bounds(
    template_positions: &[Vec3],
    target_positions: &[Vec3],
    conformed: &[Vec3],
    max_proj_dist: f32,
) -> bool {
    let mut min_p = Vec3::splat(f32::INFINITY);
    let mut max_p = Vec3::splat(f32::NEG_INFINITY);
    for &p in template_positions.iter().chain(target_positions.iter()) {
        if p.is_finite() {
            min_p = min_p.min(p);
            max_p = max_p.max(p);
        }
    }
    if !min_p.is_finite() || !max_p.is_finite() {
        return false;
    }
    let center = 0.5 * (min_p + max_p);
    let diag = (max_p - min_p).length();
    let max_radius = diag.max(1.0) * 8.0 + max_proj_dist.min(1e4) * 2.0 + 1.0;

    conformed
        .iter()
        .all(|&p| p.is_finite() && (p - center).length() <= max_radius)
}

#[derive(Debug, Clone, Copy)]
struct SurfaceTri {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    na: Vec3,
    nb: Vec3,
    nc: Vec3,
    face_normal: Vec3,
    centroid: Vec3,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

#[derive(Debug, Clone)]
struct BvhNode {
    aabb_min: Vec3,
    aabb_max: Vec3,
    /// If `count > 0`, leaf spanning `tri_indices[first..first + count]`.
    /// Otherwise interior node with children at `first` and `first + 1`.
    first: usize,
    count: usize,
}

#[derive(Debug, Clone)]
struct TargetSurfaceBvh {
    tris: Vec<SurfaceTri>,
    tri_indices: Vec<usize>,
    nodes: Vec<BvhNode>,
}

impl TargetSurfaceBvh {
    fn build(positions: &[Vec3], normals: &[Vec3], indices: &[[u32; 3]]) -> Self {
        let mut tris = Vec::with_capacity(indices.len());
        let n = positions.len();
        for &[i0, i1, i2] in indices {
            let (a_idx, b_idx, c_idx) = (i0 as usize, i1 as usize, i2 as usize);
            if a_idx >= n || b_idx >= n || c_idx >= n {
                continue;
            }
            let (a, b, c) = (positions[a_idx], positions[b_idx], positions[c_idx]);
            if !a.is_finite() || !b.is_finite() || !c.is_finite() {
                continue;
            }
            let cross = (b - a).cross(c - a);
            if cross.length_squared() <= 1e-20 || !cross.is_finite() {
                continue;
            }
            let face_normal = cross.normalize();
            let aabb_min = a.min(b).min(c);
            let aabb_max = a.max(b).max(c);
            tris.push(SurfaceTri {
                a,
                b,
                c,
                na: normals[a_idx],
                nb: normals[b_idx],
                nc: normals[c_idx],
                face_normal,
                centroid: (a + b + c) * (1.0 / 3.0),
                aabb_min,
                aabb_max,
            });
        }

        let tri_indices: Vec<usize> = (0..tris.len()).collect();
        let mut bvh = Self {
            tris,
            tri_indices,
            nodes: Vec::new(),
        };
        if !bvh.tris.is_empty() {
            let count = bvh.tri_indices.len();
            bvh.nodes.push(BvhNode {
                aabb_min: Vec3::ZERO,
                aabb_max: Vec3::ZERO,
                first: 0,
                count,
            });
            bvh.subdivide(0);
        }
        bvh
    }

    fn has_triangles(&self) -> bool {
        !self.nodes.is_empty()
    }

    fn subdivide(&mut self, node_idx: usize) {
        let first = self.nodes[node_idx].first;
        let count = self.nodes[node_idx].count;
        let end = first + count;

        let mut aabb_min = Vec3::splat(f32::INFINITY);
        let mut aabb_max = Vec3::splat(f32::NEG_INFINITY);
        let mut c_min = Vec3::splat(f32::INFINITY);
        let mut c_max = Vec3::splat(f32::NEG_INFINITY);
        for &ti in &self.tri_indices[first..end] {
            let tri = &self.tris[ti];
            aabb_min = aabb_min.min(tri.aabb_min);
            aabb_max = aabb_max.max(tri.aabb_max);
            c_min = c_min.min(tri.centroid);
            c_max = c_max.max(tri.centroid);
        }
        self.nodes[node_idx].aabb_min = aabb_min;
        self.nodes[node_idx].aabb_max = aabb_max;

        if count <= BVH_LEAF_MAX_TRIS {
            return;
        }

        let extent = c_max - c_min;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        if extent[axis] <= 1e-12 {
            return;
        }

        let mid = first + count / 2;
        self.tri_indices[first..end].select_nth_unstable_by(count / 2, |&lhs, &rhs| {
            self.tris[lhs].centroid[axis].total_cmp(&self.tris[rhs].centroid[axis])
        });

        let left_idx = self.nodes.len();
        self.nodes.push(BvhNode {
            aabb_min: Vec3::ZERO,
            aabb_max: Vec3::ZERO,
            first,
            count: mid - first,
        });
        self.nodes.push(BvhNode {
            aabb_min: Vec3::ZERO,
            aabb_max: Vec3::ZERO,
            first: mid,
            count: end - mid,
        });
        self.nodes[node_idx].first = left_idx;
        self.nodes[node_idx].count = 0;

        self.subdivide(left_idx);
        self.subdivide(left_idx + 1);
    }

    fn closest_compatible_point(
        &self,
        query: Vec3,
        query_normal: Vec3,
        max_dist: f32,
    ) -> Option<Vec3> {
        let check_normal = query_normal.length_squared() > 1e-8;
        self.query_closest(query, query_normal, check_normal, max_dist)
    }

    fn closest_point_any(&self, query: Vec3) -> Option<Vec3> {
        self.query_closest(query, Vec3::ZERO, false, f32::MAX)
    }

    fn query_closest(
        &self,
        query: Vec3,
        query_normal: Vec3,
        check_normal: bool,
        max_dist: f32,
    ) -> Option<Vec3> {
        if self.nodes.is_empty() || !query.is_finite() {
            return None;
        }

        let mut best_dist_sq = if max_dist < f32::MAX.sqrt() {
            max_dist * max_dist
        } else {
            f32::INFINITY
        };
        let mut best_point: Option<Vec3> = None;

        // Visit the closer child first so `best_dist_sq` shrinks rapidly.
        let mut stack = vec![0usize];
        while let Some(node_idx) = stack.pop() {
            let node = &self.nodes[node_idx];
            if aabb_distance_sq(query, node.aabb_min, node.aabb_max) > best_dist_sq {
                continue;
            }

            if node.count > 0 {
                for &ti in &self.tri_indices[node.first..node.first + node.count] {
                    let tri = &self.tris[ti];
                    if aabb_distance_sq(query, tri.aabb_min, tri.aabb_max) > best_dist_sq {
                        continue;
                    }
                    let (pt, bary) = closest_point_on_triangle(query, tri.a, tri.b, tri.c);
                    let d2 = query.distance_squared(pt);
                    if d2 > best_dist_sq {
                        continue;
                    }
                    if check_normal {
                        let interp_n = (bary[0] * tri.na + bary[1] * tri.nb + bary[2] * tri.nc)
                            .normalize_or_zero();
                        let tri_n = if interp_n.length_squared() > 1e-8 {
                            interp_n
                        } else {
                            tri.face_normal
                        };
                        if query_normal.dot(tri_n) < NORMAL_COMPAT_MIN_DOT {
                            continue;
                        }
                    }
                    best_dist_sq = d2;
                    best_point = Some(pt);
                }
            } else {
                let left = node.first;
                let right = left + 1;
                let dl =
                    aabb_distance_sq(query, self.nodes[left].aabb_min, self.nodes[left].aabb_max);
                let dr = aabb_distance_sq(
                    query,
                    self.nodes[right].aabb_min,
                    self.nodes[right].aabb_max,
                );
                if dl <= dr {
                    if dr <= best_dist_sq {
                        stack.push(right);
                    }
                    if dl <= best_dist_sq {
                        stack.push(left);
                    }
                } else {
                    if dl <= best_dist_sq {
                        stack.push(left);
                    }
                    if dr <= best_dist_sq {
                        stack.push(right);
                    }
                }
            }
        }

        best_point
    }
}

#[inline]
fn aabb_distance_sq(p: Vec3, bmin: Vec3, bmax: Vec3) -> f32 {
    let clamped = p.clamp(bmin, bmax);
    p.distance_squared(clamped)
}

/// Closest point on triangle `(a, b, c)` to `p` along with its barycentric
/// coordinates `[u, v, w]` (Ericson, *Real-Time Collision Detection*, 5.1.5).
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, [f32; 3]) {
    let ab = b - a;
    let ac = c - a;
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
        let denom = d1 - d3;
        let v = if denom.abs() > 1e-20 { d1 / denom } else { 0.0 };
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
        let denom = d2 - d6;
        let w = if denom.abs() > 1e-20 { d2 / denom } else { 0.0 };
        return (a + ac * w, [1.0 - w, 0.0, w]);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom.abs() > 1e-20 {
            (d4 - d3) / denom
        } else {
            0.0
        };
        return (b + (c - b) * w, [0.0, 1.0 - w, w]);
    }

    let sum = va + vb + vc;
    if sum.abs() <= 1e-20 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let denom = 1.0 / sum;
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    (a + ab * v + ac * w, [u, v, w])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Generates a unit subdivided icosphere with outward counter-clockwise winding.
    fn make_icosphere(subdivisions: u32, radius: f32) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let phi = (1.0 + 5.0_f32.sqrt()) * 0.5;
        let mut verts = vec![
            Vec3::new(-1.0, phi, 0.0),
            Vec3::new(1.0, phi, 0.0),
            Vec3::new(-1.0, -phi, 0.0),
            Vec3::new(1.0, -phi, 0.0),
            Vec3::new(0.0, -1.0, phi),
            Vec3::new(0.0, 1.0, phi),
            Vec3::new(0.0, -1.0, -phi),
            Vec3::new(0.0, 1.0, -phi),
            Vec3::new(phi, 0.0, -1.0),
            Vec3::new(phi, 0.0, 1.0),
            Vec3::new(-phi, 0.0, -1.0),
            Vec3::new(-phi, 0.0, 1.0),
        ];
        for v in &mut verts {
            *v = v.normalize();
        }
        let mut tris: Vec<[u32; 3]> = vec![
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ];

        for _ in 0..subdivisions {
            let mut mid_cache: HashMap<(u32, u32), u32> = HashMap::new();
            let mut next_tris = Vec::with_capacity(tris.len() * 4);
            let mut get_mid = |a: u32, b: u32| -> u32 {
                let key = if a < b { (a, b) } else { (b, a) };
                if let Some(&idx) = mid_cache.get(&key) {
                    return idx;
                }
                let mid = (verts[a as usize] + verts[b as usize]).normalize();
                let idx = verts.len() as u32;
                verts.push(mid);
                mid_cache.insert(key, idx);
                idx
            };
            for [a, b, c] in tris {
                let ab = get_mid(a, b);
                let bc = get_mid(b, c);
                let ca = get_mid(c, a);
                next_tris.push([a, ab, ca]);
                next_tris.push([b, bc, ab]);
                next_tris.push([c, ca, bc]);
                next_tris.push([ab, bc, ca]);
            }
            tris = next_tris;
        }

        // Guarantee outward CCW winding for every triangle.
        for tri in &mut tris {
            let a = verts[tri[0] as usize];
            let b = verts[tri[1] as usize];
            let c = verts[tri[2] as usize];
            let center = (a + b + c) * (1.0 / 3.0);
            if (b - a).cross(c - a).dot(center) < 0.0 {
                tri.swap(1, 2);
            }
        }
        for v in &mut verts {
            *v *= radius;
        }
        (verts, tris)
    }

    fn make_grid(nx: usize, nz: usize, span: f32) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let mut verts = Vec::with_capacity((nx + 1) * (nz + 1));
        for iz in 0..=nz {
            let z = ((iz as f32) / (nz as f32) - 0.5) * span;
            for ix in 0..=nx {
                let x = ((ix as f32) / (nx as f32) - 0.5) * span;
                verts.push(Vec3::new(x, 0.0, z));
            }
        }
        let stride = (nx + 1) as u32;
        let mut tris = Vec::with_capacity(nx * nz * 2);
        for iz in 0..(nz as u32) {
            for ix in 0..(nx as u32) {
                let a = iz * stride + ix;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                // +Y outward CCW winding.
                tris.push([a, c, b]);
                tris.push([b, c, d]);
            }
        }
        (verts, tris)
    }

    #[test]
    fn rigid_landmark_align_recovers_known_similarity_transform() {
        let template = vec![
            Vec3::new(-0.20, 0.05, 0.12),
            Vec3::new(0.20, 0.05, 0.12),
            Vec3::new(0.00, 0.35, 0.18),
            Vec3::new(-0.14, -0.25, -0.10),
            Vec3::new(0.14, -0.25, -0.10),
            Vec3::new(0.00, 0.10, -0.22),
            Vec3::new(-0.30, -0.05, 0.04),
            Vec3::new(0.30, -0.05, 0.04),
        ];

        let true_rot = Quat::from_euler(bevy_math::EulerRot::YXZ, 0.85, -0.42, 0.61).normalize();
        let true_scale = 1.73_f32;
        let true_trans = Vec3::new(1.4, -0.8, 2.6);

        let correspondences: Vec<(u32, Vec3)> = template
            .iter()
            .enumerate()
            .map(|(i, &p)| (i as u32, true_rot * (true_scale * p) + true_trans))
            .collect();

        let (est_trans, est_rot, est_scale) =
            CustomMeshConformer::rigid_landmark_align(&template, &correspondences);

        assert!(
            (est_scale - true_scale).abs() < 1e-4,
            "scale mismatch: expected {true_scale}, got {est_scale}"
        );
        assert!(
            est_trans.distance(true_trans) < 1e-4,
            "translation mismatch: expected {true_trans:?}, got {est_trans:?}"
        );
        let angle_err = est_rot.angle_between(true_rot);
        assert!(
            angle_err < 1e-4,
            "rotation angle error too large: {angle_err} rad"
        );

        for &(idx, target) in &correspondences {
            let mapped = est_rot * (est_scale * template[idx as usize]) + est_trans;
            assert!(mapped.distance(target) < 1e-4);
        }
    }

    #[test]
    fn conform_icosphere_to_deformed_target_low_error_and_sparse_deltas() {
        let (tpl_pos, tpl_tris) = make_icosphere(2, 0.15);

        // Anisotropically scaled, softly bumped, rigidly transformed target scan.
        let target_rot = Quat::from_euler(bevy_math::EulerRot::YXZ, 0.35, -0.2, 0.15).normalize();
        let target_trans = Vec3::new(0.25, 1.65, -0.10);
        let deform = |p: Vec3| -> Vec3 {
            let shaped = Vec3::new(p.x * 1.18, p.y * 0.92, p.z * 1.12);
            let bump = 0.012 * (p.y * 18.0).sin() * (p.x * 14.0).cos();
            target_rot * (shaped + p.normalize() * bump) + target_trans
        };

        let target_positions: Vec<Vec3> = tpl_pos.iter().copied().map(deform).collect();
        let mut target_normals = vec![Vec3::ZERO; target_positions.len()];
        compute_vertex_normals(&target_positions, &tpl_tris, &mut target_normals);

        // Sparse landmarks (first 12 icosahedron poles/corners).
        let landmark_correspondences: Vec<(u32, Vec3)> =
            (0..12).map(|i| (i as u32, target_positions[i])).collect();

        let target = CustomMeshInput {
            positions: target_positions,
            normals: target_normals,
            indices: tpl_tris.clone(),
            landmark_correspondences,
        };

        let config = TopologyConformConfig {
            laplacian_iterations: 25,
            stiffness: 0.3,
            landmark_weight: 16.0,
            max_projection_dist_m: 0.25,
            symmetrize: false,
            weld_boundary_loops: true,
        };

        let result =
            CustomMeshConformer::conform_template_to_scan(&tpl_pos, &tpl_tris, &target, &config);

        assert_eq!(result.conformed_positions.len(), tpl_pos.len());
        assert_eq!(result.report.matched_landmarks, 12);
        assert!(result.report.is_finite_and_bounded);
        assert!(
            result.report.mean_surface_error_mm < 2.0,
            "mean_surface_error_mm too high: {}",
            result.report.mean_surface_error_mm
        );
        assert!(
            result.report.max_landmark_error_mm < 2.0,
            "max_landmark_error_mm too high: {}",
            result.report.max_landmark_error_mm
        );
        assert!(
            !result.sparse_morph_deltas.is_empty(),
            "expected non-empty sparse_morph_deltas"
        );

        // Verify sparse morph delta reconstruction invariant.
        let mut dense = vec![Vec3::ZERO; tpl_pos.len()];
        for &(idx, delta) in &result.sparse_morph_deltas {
            dense[idx as usize] = delta;
            let recon = tpl_pos[idx as usize] + delta;
            assert!(recon.distance(result.conformed_positions[idx as usize]) < 1e-5);
        }
        let basis = crate::PersonaBodySolver::quantize_dense_basis(&dense, SPARSE_DELTA_EPSILON_M);
        assert!(!basis.deltas.is_empty());
    }

    #[test]
    fn conform_grid_symmetrize_and_normal_compatibility() {
        let (tpl_pos, tpl_tris) = make_grid(6, 6, 0.6);

        // Symmetric dome target plus an inverted back-face sheet sitting very
        // close underneath with opposite (-Y) normals that must be rejected.
        let deform = |p: Vec3| -> Vec3 {
            let r2 = p.x * p.x + p.z * p.z;
            let h = 0.04 * (-r2 * 18.0).exp();
            Vec3::new(p.x * 1.1, h, p.z * 1.1)
        };
        let mut target_positions: Vec<Vec3> = tpl_pos.iter().copied().map(deform).collect();
        let mut target_tris = tpl_tris.clone();
        let mut target_normals = vec![Vec3::ZERO; target_positions.len()];
        compute_vertex_normals(&target_positions, &target_tris, &mut target_normals);

        // Append opposing -Y sheet slightly offset (1 mm) below the dome.
        let back_offset = target_positions.len() as u32;
        for p in &tpl_pos {
            let d = deform(*p);
            target_positions.push(Vec3::new(d.x, d.y + 0.002, d.z));
            target_normals.push(Vec3::NEG_Y);
        }
        for [a, b, c] in &tpl_tris {
            target_tris.push([a + back_offset, c + back_offset, b + back_offset]);
        }

        // Four corner landmarks + center vertex.
        let landmarks = vec![
            (0, deform(tpl_pos[0])),
            (6, deform(tpl_pos[6])),
            (42, deform(tpl_pos[42])),
            (48, deform(tpl_pos[48])),
            (24, deform(tpl_pos[24])),
        ];
        let target = CustomMeshInput {
            positions: target_positions,
            normals: target_normals,
            indices: target_tris,
            landmark_correspondences: landmarks,
        };
        let config = TopologyConformConfig {
            laplacian_iterations: 20,
            stiffness: 0.25,
            landmark_weight: 20.0,
            max_projection_dist_m: 0.2,
            symmetrize: true,
            weld_boundary_loops: true,
        };

        let result =
            CustomMeshConformer::conform_template_to_scan(&tpl_pos, &tpl_tris, &target, &config);

        assert!(result.report.is_finite_and_bounded);
        assert!(
            result.report.mean_surface_error_mm < 1.5,
            "mean_surface_error_mm too high: {}",
            result.report.mean_surface_error_mm
        );
        assert!(
            result.report.max_landmark_error_mm < 1.5,
            "max_landmark_error_mm too high: {}",
            result.report.max_landmark_error_mm
        );
        assert!(!result.sparse_morph_deltas.is_empty());

        // Midline column (ix == 3) should have x == 0 after symmetrization.
        for iz in 0..=6 {
            let idx = iz * 7 + 3;
            assert!(
                result.conformed_positions[idx].x.abs() < 1e-5,
                "midline vertex {idx} drifted off X=0: {}",
                result.conformed_positions[idx].x
            );
        }
    }
}
