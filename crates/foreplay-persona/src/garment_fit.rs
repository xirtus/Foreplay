// SPDX-License-Identifier: MPL-2.0

//! Offline rest-space smooth garment fit solver (G1).
//!
//! The solver is the next step after [`crate::garment_contact`]. It fits a
//! per-vertex *rest-space* offset field `Δ_i` (metres) for a garment so that,
//! when each training pose applies its linear skinning operator
//! `A_{p,i}` to the offset, the posed garment clears the body:
//!
//! ```text
//! x_{p,i}(Δ) = base_{p,i} + A_{p,i} · Δ_i
//! ```
//!
//! `base_{p,i}` is the authored (or previously accepted) posed garment
//! position for that pose, and `A_{p,i}` is the 3×3 linear part of the
//! weighted skinning matrix from the source GLB. The relation is exact for
//! linear blend skinning (verified on the stored Tina clip to ≤ 4.4e-7 m);
//! see `garment_fit_glb` for the GLB operator reader.
//!
//! The solver is a deterministic fixed-point projection:
//!
//! 1. evaluate the signed clearance of every configured sample (vertices,
//!    optionally triangle centroids and edge midpoints) on each training pose
//!    using the shared [`GarmentContactSurface`] kernel;
//! 2. for a sample with signed clearance below the target, push it outward
//!    by `target − clearance`; distribute that push to its defining vertices
//!    and pull it back to rest space through the local inverse skinning
//!    operator (the transpose is used if the operator is singular);
//! 3. average the per-pose corrections, add them to `Δ`, run one or more
//!    uniform Laplacian smoothing passes over the garment edge graph, and
//!    clamp each `|Δ_i|` to the configured maximum;
//! 4. repeat until no sample violates the target or the iteration cap.
//!
//! The smoothing term is the "smooth rest-space field" requirement: without
//! it the projection would be per-vertex and would not generalise across
//! poses. The solver never changes topology, UVs, weights or materials and
//! does not touch the Player path; it is an offline authoring tool.

use std::collections::BTreeSet;

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

use crate::garment_contact::{
    ContactSampling, GarmentContactError, GarmentContactSurface, join_open_skins,
};

/// Configuration for [`solve_rest_fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarmentFitConfig {
    /// Target signed clearance (metres). The accepted whole-surface fit used
    /// `Winner.json`'s 0.7 mm goal.
    pub target_clearance_m: f32,
    /// Hard iteration cap.
    pub iterations: usize,
    /// Fixed-point step size (0..=1).
    pub step: f32,
    /// Uniform Laplacian smoothing strength per pass (0..=1).
    pub smoothness: f32,
    /// Number of Laplacian passes applied after each projection step.
    pub smooth_passes: usize,
    /// Per-vertex norm clamp for the rest-space offset field (metres).
    pub max_offset_m: f32,
    /// Which garment samples are constrained. The whole-surface audit uses
    /// [`ContactSampling::VerticesCentroidsAndEdgeMidpoints`] (31,808 probes
    /// for the 5,184-vertex / 6,656-triangle top).
    pub sampling: ContactSampling,
    /// Stop when this many consecutive iterations have no violating samples.
    pub required_clean_iterations: usize,
}

impl Default for GarmentFitConfig {
    fn default() -> Self {
        Self {
            // Config measured on the Tina top audit: a 0.7 mm goal left too
            // much triangle-area distortion after smoothing (min ratio 0.394);
            // 1.0 mm with 24 iterations and 0.5×2 smoothing gives clearance
            // margin with area ratios in 0.877..1.194 (see the G1 receipt).
            target_clearance_m: 0.001,
            iterations: 24,
            step: 0.5,
            smoothness: 0.5,
            smooth_passes: 2,
            max_offset_m: 0.030,
            sampling: ContactSampling::VerticesCentroidsAndEdgeMidpoints,
            required_clean_iterations: 2,
        }
    }
}

/// Errors from the offline fit path.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum GarmentFitError {
    /// An error from the shared contact kernel.
    #[error(transparent)]
    Contact(#[from] GarmentContactError),
    /// A pose vector length does not match the garment vertex count.
    #[error("pose {pose} has {found} vertices but the garment has {expected}")]
    DimensionMismatch {
        /// Pose index or label.
        pose: String,
        /// Observed length.
        found: usize,
        /// Expected length.
        expected: usize,
    },
    /// A configuration value is outside its useful range.
    #[error("invalid fit config: {0}")]
    InvalidConfig(String),
    /// A GLB could not be parsed or a requested skin/animation item was absent.
    #[error("GLB skinning: {0}")]
    Glb(String),
}

/// One training pose for [`solve_rest_fit`].
///
/// `base_positions` is the posed garment before applying `Δ`
/// (`A_{p,i} · Δ_i` is added to it). The body/head surfaces are the *posed*
/// surfaces for that frame, exactly as the contact kernel expects them.
#[derive(Debug, Clone)]
pub struct GarmentFitPose {
    /// Human-readable label, e.g. `"frame-0000"` or `"rest"`.
    pub label: String,
    /// Posed garment positions before the rest-space offset (metres).
    pub base_positions: Vec<Vec3>,
    /// Per-vertex 3×3 linear skinning operator, row-major (`y = A x`).
    pub linear_skinning: Vec<[[f32; 3]; 3]>,
    /// Unwelded head+body distance surface (nearest-point distances).
    pub distance_surface: GarmentContactSurface,
    /// Closed welded head+body classifier (interior sign).
    pub classifier: GarmentContactSurface,
}

impl GarmentFitPose {
    /// Build a pose from the posed head and body triangle surfaces.
    ///
    /// The classifier is produced with the same weld/neck join as the
    /// whole-surface audit ([`join_open_skins`]); the distance surface is the
    /// original, unwelded head+body triangle union.
    pub fn from_head_body(
        label: impl Into<String>,
        base_positions: Vec<Vec3>,
        linear_skinning: Vec<[[f32; 3]; 3]>,
        head_positions: &[Vec3],
        head_triangles: &[[u32; 3]],
        body_positions: &[Vec3],
        body_triangles: &[[u32; 3]],
    ) -> Result<Self, GarmentFitError> {
        if base_positions.len() != linear_skinning.len() {
            return Err(GarmentFitError::DimensionMismatch {
                pose: label.into(),
                found: linear_skinning.len(),
                expected: base_positions.len(),
            });
        }
        let joined = join_open_skins(
            head_positions,
            head_triangles,
            body_positions,
            body_triangles,
        )?;
        let head_count = head_positions.len() as u32;
        let mut distance_positions = head_positions.to_vec();
        distance_positions.extend_from_slice(body_positions);
        let mut distance_triangles = head_triangles.to_vec();
        distance_triangles.extend(
            body_triangles
                .iter()
                .map(|&[a, b, c]| [a + head_count, b + head_count, c + head_count]),
        );
        let distance_surface =
            GarmentContactSurface::try_new(&distance_positions, &distance_triangles)?;
        Ok(Self {
            label: label.into(),
            base_positions,
            linear_skinning,
            distance_surface,
            classifier: joined.classifier,
        })
    }
}

/// Statistics for one scan of the training poses at a given offset field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitEvaluation {
    /// Number of constrained samples below the target.
    pub violating_samples: usize,
    /// Sum of squared clearance violations (m²).
    pub hinge_loss: f64,
    /// Largest single-sample violation (millimetres; 0 when clean).
    pub max_violation_mm: f64,
    /// Largest per-vertex offset norm (millimetres).
    pub max_offset_mm: f64,
    /// Number of training poses scanned.
    pub poses: usize,
    /// Number of samples per pose.
    pub samples_per_pose: usize,
    /// Number of iterations actually run.
    pub iterations: usize,
}

/// One solver iteration record (evaluated before its update was applied).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarmentFitIteration {
    /// Zero-based iteration index.
    pub iteration: usize,
    /// Statistics at the start of the iteration.
    pub evaluation: FitEvaluation,
}

/// Result of [`solve_rest_fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GarmentFitResult {
    /// Fitted rest-space offsets (`rest + offsets` gives the candidate rest
    /// positions).
    pub offsets_m: Vec<Vec3>,
    /// One entry per evaluated iteration (before update).
    pub history: Vec<GarmentFitIteration>,
    /// Evaluation of the returned offset field after the last update.
    pub final_evaluation: FitEvaluation,
    /// True when `final_evaluation.violating_samples == 0`.
    pub converged: bool,
}

#[derive(Debug, Clone, Copy)]
struct FitSample {
    indices: [usize; 3],
    weights: [f64; 3],
    weight_sq: f64,
}

fn build_fit_samples(
    vertex_count: usize,
    triangles: &[[u32; 3]],
    sampling: ContactSampling,
) -> Vec<FitSample> {
    let mut out = Vec::with_capacity(sampling.probe_count(vertex_count, triangles.len()));
    if matches!(sampling, ContactSampling::Vertices) {
        for i in 0..vertex_count {
            out.push(FitSample {
                indices: [i, i, i],
                weights: [1.0, 0.0, 0.0],
                weight_sq: 1.0,
            });
        }
        return out;
    }
    for i in 0..vertex_count {
        out.push(FitSample {
            indices: [i, i, i],
            weights: [1.0, 0.0, 0.0],
            weight_sq: 1.0,
        });
    }
    let third = 1.0 / 3.0;
    for &tri in triangles {
        let [a, b, c] = tri.map(|v| v as usize);
        out.push(FitSample {
            indices: [a, b, c],
            weights: [third, third, third],
            weight_sq: 3.0 * third * third,
        });
    }
    if matches!(sampling, ContactSampling::VerticesAndCentroids) {
        return out;
    }
    for &tri in triangles {
        let [a, b, c] = tri.map(|v| v as usize);
        out.push(FitSample {
            indices: [a, b, b],
            weights: [0.5, 0.5, 0.0],
            weight_sq: 0.5,
        });
        out.push(FitSample {
            indices: [b, c, c],
            weights: [0.5, 0.5, 0.0],
            weight_sq: 0.5,
        });
        out.push(FitSample {
            indices: [c, a, a],
            weights: [0.5, 0.5, 0.0],
            weight_sq: 0.5,
        });
    }
    out
}

fn uniform_neighbours(vertex_count: usize, triangles: &[[u32; 3]]) -> Vec<Vec<usize>> {
    let mut sets: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); vertex_count];
    for &[a, b, c] in triangles {
        let (a, b, c) = (a as usize, b as usize, c as usize);
        sets[a].insert(b);
        sets[a].insert(c);
        sets[b].insert(a);
        sets[b].insert(c);
        sets[c].insert(a);
        sets[c].insert(b);
    }
    sets.into_iter()
        .map(|set| set.into_iter().collect())
        .collect()
}

/// Invert a row-major 3×3 matrix, or return `None` when it is near-singular.
fn inverse3(m: &[[f32; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let a = m[0][0] as f64;
    let b = m[0][1] as f64;
    let c = m[0][2] as f64;
    let d = m[1][0] as f64;
    let e = m[1][1] as f64;
    let f = m[1][2] as f64;
    let g = m[2][0] as f64;
    let h = m[2][1] as f64;
    let i = m[2][2] as f64;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        [
            (e * i - f * h) * inv,
            (c * h - b * i) * inv,
            (b * f - c * e) * inv,
        ],
        [
            (f * g - d * i) * inv,
            (a * i - c * g) * inv,
            (c * d - a * f) * inv,
        ],
        [
            (d * h - e * g) * inv,
            (b * g - a * h) * inv,
            (a * e - b * d) * inv,
        ],
    ])
}

#[inline]
fn apply3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn linear_apply(m: &[[f32; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] as f64 * v[0] + m[0][1] as f64 * v[1] + m[0][2] as f64 * v[2],
        m[1][0] as f64 * v[0] + m[1][1] as f64 * v[1] + m[1][2] as f64 * v[2],
        m[2][0] as f64 * v[0] + m[2][1] as f64 * v[1] + m[2][2] as f64 * v[2],
    ]
}

fn clamp_norm(delta: &mut [f64; 3], max: f64) {
    let norm = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
    if norm > max && norm > 0.0 {
        let scale = max / norm;
        delta[0] *= scale;
        delta[1] *= scale;
        delta[2] *= scale;
    }
}

fn pose_posed_vertices(pose: &GarmentFitPose, offsets: &[[f64; 3]]) -> Vec<[f64; 3]> {
    pose.base_positions
        .iter()
        .zip(offsets)
        .enumerate()
        .map(|(i, (base, offset))| {
            let d = linear_apply(&pose.linear_skinning[i], *offset);
            [
                base.x as f64 + d[0],
                base.y as f64 + d[1],
                base.z as f64 + d[2],
            ]
        })
        .collect()
}

/// Evaluate the training poses at `offsets` and also return the rest-space
/// correction vectors that the projection would apply.
fn scan_offsets(
    pose_count: usize,
    samples: &[FitSample],
    poses: &[GarmentFitPose],
    offsets: &[[f64; 3]],
    target_clearance_m: f64,
) -> Result<(FitEvaluation, Vec<[f64; 3]>), GarmentFitError> {
    let vertex_count = offsets.len();
    let mut corrections = vec![[0.0_f64; 3]; vertex_count];
    let mut violating = 0_usize;
    let mut hinge = 0.0_f64;
    let mut max_violation = 0.0_f64;

    for pose in poses {
        let posed = pose_posed_vertices(pose, offsets);
        for sample in samples {
            let mut x = [0.0_f64; 3];
            for k in 0..3 {
                let w = sample.weights[k];
                if w != 0.0 {
                    let p = posed[sample.indices[k]];
                    x[0] += w * p[0];
                    x[1] += w * p[1];
                    x[2] += w * p[2];
                }
            }
            let query = Vec3::new(x[0] as f32, x[1] as f32, x[2] as f32);
            let signed = pose
                .distance_surface
                .signed_closest(&pose.classifier, query)?;
            let distance = signed.closest.distance_m;
            let signed_m = if signed.inside { -distance } else { distance };
            if signed_m >= target_clearance_m {
                continue;
            }
            let violation = target_clearance_m - signed_m;
            violating += 1;
            hinge += violation * violation;
            max_violation = max_violation.max(violation);

            let mut dir = [
                query.x as f64 - signed.closest.point.x as f64,
                query.y as f64 - signed.closest.point.y as f64,
                query.z as f64 - signed.closest.point.z as f64,
            ];
            if signed.inside {
                dir = [-dir[0], -dir[1], -dir[2]];
            }
            let len_sq = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
            if len_sq <= 1e-24 {
                // On the surface: use the triangle normal as a fallback.
                let n = signed.closest.normal;
                dir = [n.x as f64, n.y as f64, n.z as f64];
                if signed.inside {
                    dir = [-dir[0], -dir[1], -dir[2]];
                }
            }
            let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
            if !len.is_finite() || len <= 0.0 {
                continue;
            }
            let push = [dir[0] / len, dir[1] / len, dir[2] / len];
            for k in 0..3 {
                let w = sample.weights[k];
                if w == 0.0 {
                    continue;
                }
                let vertex = sample.indices[k];
                // A sample push of `violation` needs each contributing vertex
                // to move by w_k * violation / sum(w²) so the sample itself
                // moves by the full violation.
                let scale = w * violation / sample.weight_sq;
                let inverse = inverse3(&pose.linear_skinning[vertex]).unwrap_or_else(|| {
                    // Rotation-dominated but numerically singular operator:
                    // the transpose of the linear part is the closest to an
                    // inverse for an orthogonal matrix.
                    let m = &pose.linear_skinning[vertex];
                    [
                        [m[0][0] as f64, m[1][0] as f64, m[2][0] as f64],
                        [m[0][1] as f64, m[1][1] as f64, m[2][1] as f64],
                        [m[0][2] as f64, m[1][2] as f64, m[2][2] as f64],
                    ]
                });
                let local = apply3(
                    &inverse,
                    [push[0] * scale, push[1] * scale, push[2] * scale],
                );
                corrections[vertex][0] += local[0];
                corrections[vertex][1] += local[1];
                corrections[vertex][2] += local[2];
            }
        }
    }

    let max_offset = offsets
        .iter()
        .map(|o| (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]).sqrt())
        .fold(0.0_f64, f64::max);
    Ok((
        FitEvaluation {
            violating_samples: violating,
            hinge_loss: hinge,
            max_violation_mm: max_violation * 1000.0,
            max_offset_mm: max_offset * 1000.0,
            poses: pose_count,
            samples_per_pose: samples.len(),
            iterations: 0,
        },
        corrections,
    ))
}

fn smooth_offsets(
    offsets: &mut [[f64; 3]],
    neighbours: &[Vec<usize>],
    smoothness: f64,
    passes: usize,
) {
    if passes == 0 || smoothness <= 0.0 {
        return;
    }
    let mut next = offsets.to_vec();
    for _ in 0..passes {
        for (i, nbrs) in neighbours.iter().enumerate() {
            if nbrs.is_empty() {
                continue;
            }
            let mut avg = [0.0_f64; 3];
            for &j in nbrs {
                avg[0] += offsets[j][0];
                avg[1] += offsets[j][1];
                avg[2] += offsets[j][2];
            }
            let inv = 1.0 / nbrs.len() as f64;
            for c in 0..3 {
                let mean = avg[c] * inv;
                next[i][c] = offsets[i][c] + smoothness * (mean - offsets[i][c]);
            }
        }
        offsets.copy_from_slice(&next);
    }
}

/// Solve for a smooth rest-space offset field using the given training poses.
///
/// `initial_offsets` is the starting field (`&vec![Vec3::ZERO; n]` for a
/// fresh fit); passing a previous result lets a caller stage e.g. a
/// cheap vertices-only solve followed by a refine on centroids and edge
/// midpoints. The returned field has the same vertex order as
/// `rest_positions`, the garment triangles and every pose.
///
/// # Errors
/// Dimension mismatches, invalid configuration, or contact kernel errors.
pub fn solve_rest_fit(
    rest_positions: &[Vec3],
    triangles: &[[u32; 3]],
    poses: &[GarmentFitPose],
    initial_offsets: &[Vec3],
    config: &GarmentFitConfig,
) -> Result<GarmentFitResult, GarmentFitError> {
    let vertex_count = rest_positions.len();
    if poses.is_empty() {
        return Err(GarmentFitError::InvalidConfig(
            "at least one training pose is required".to_owned(),
        ));
    }
    if initial_offsets.len() != vertex_count {
        return Err(GarmentFitError::DimensionMismatch {
            pose: "initial_offsets".to_owned(),
            found: initial_offsets.len(),
            expected: vertex_count,
        });
    }
    for (pi, pose) in poses.iter().enumerate() {
        if pose.base_positions.len() != vertex_count || pose.linear_skinning.len() != vertex_count {
            return Err(GarmentFitError::DimensionMismatch {
                pose: pose.label.clone(),
                found: pose.base_positions.len(),
                expected: vertex_count,
            });
        }
        if pose.linear_skinning.len() != vertex_count {
            return Err(GarmentFitError::DimensionMismatch {
                pose: format!("{} skinning", pose.label),
                found: pose.linear_skinning.len(),
                expected: vertex_count,
            });
        }
        let _ = pi;
    }
    if !(config.iterations > 0 && config.iterations <= 10_000) {
        return Err(GarmentFitError::InvalidConfig(
            "iterations must be in 1..=10000".to_owned(),
        ));
    }
    if !(0.0..=1.0).contains(&config.step)
        || !(0.0..=1.0).contains(&config.smoothness)
        || config.target_clearance_m <= 0.0
        || !config.target_clearance_m.is_finite()
        || config.max_offset_m <= 0.0
        || !config.max_offset_m.is_finite()
    {
        return Err(GarmentFitError::InvalidConfig(
            "step/smoothness must be in 0..=1, target and max offset must be positive".to_owned(),
        ));
    }

    let samples = build_fit_samples(vertex_count, triangles, config.sampling);
    let neighbours = uniform_neighbours(vertex_count, triangles);
    let mut offsets: Vec<[f64; 3]> = initial_offsets
        .iter()
        .map(|p| [p.x as f64, p.y as f64, p.z as f64])
        .collect();

    let mut history = Vec::with_capacity(config.iterations);
    let mut clean_streak = 0_usize;
    let mut iterations_run = 0_usize;
    for iteration in 0..config.iterations {
        let (mut evaluation, corrections) = scan_offsets(
            poses.len(),
            &samples,
            poses,
            &offsets,
            config.target_clearance_m as f64,
        )?;
        evaluation.iterations = iteration;
        let clean = evaluation.violating_samples == 0;
        history.push(GarmentFitIteration {
            iteration,
            evaluation: evaluation.clone(),
        });
        iterations_run = iteration + 1;
        if clean {
            clean_streak += 1;
            if clean_streak >= config.required_clean_iterations.max(1) {
                break;
            }
        } else {
            clean_streak = 0;
        }

        let inverse_poses = 1.0 / poses.len() as f64;
        let step = config.step as f64 * inverse_poses;
        for i in 0..vertex_count {
            for c in 0..3 {
                offsets[i][c] += step * corrections[i][c];
            }
        }
        smooth_offsets(
            &mut offsets,
            &neighbours,
            config.smoothness as f64,
            config.smooth_passes,
        );
        let clamp = config.max_offset_m as f64;
        for offset in &mut offsets {
            clamp_norm(offset, clamp);
        }
    }

    let (mut final_evaluation, _) = scan_offsets(
        poses.len(),
        &samples,
        poses,
        &offsets,
        config.target_clearance_m as f64,
    )?;
    final_evaluation.iterations = iterations_run;
    let converged = final_evaluation.violating_samples == 0;

    Ok(GarmentFitResult {
        offsets_m: offsets
            .iter()
            .map(|d| Vec3::new(d[0] as f32, d[1] as f32, d[2] as f32))
            .collect(),
        history,
        final_evaluation,
        converged,
    })
}

/// Apply a rest-space offset field to rest positions.
#[must_use]
pub fn apply_rest_offsets(rest_positions: &[Vec3], offsets: &[Vec3]) -> Vec<Vec3> {
    rest_positions
        .iter()
        .zip(offsets)
        .map(|(&rest, &offset)| rest + offset)
        .collect()
}

/// Apply a rest-space offset field through per-vertex linear skinning at one
/// pose: `base + A · offset`.
///
/// This is the same operation the solver evaluates in its inner loop; it is
/// exposed for fitting tools and for the gate evaluator.
#[must_use]
pub fn skin_rest_offsets(
    base_positions: &[Vec3],
    linear_skinning: &[[[f32; 3]; 3]],
    offsets: &[Vec3],
) -> Vec<Vec3> {
    base_positions
        .iter()
        .zip(linear_skinning)
        .zip(offsets)
        .map(|((&base, matrix), &offset)| {
            let d = linear_apply(matrix, [offset.x as f64, offset.y as f64, offset.z as f64]);
            Vec3::new(
                base.x + d[0] as f32,
                base.y + d[1] as f32,
                base.z + d[2] as f32,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::garment_contact::{
        compare_shape, measure_garment_contact, measure_signed_clearance,
    };

    /// A straight garment sheet two triangles wide/tall at y=0.5, above a body
    /// box whose top is at y=0 (so every sheet point is 0.5 m above the
    /// surface and there are no violations). The test then pushes the sheet
    /// into the box with a linear operator and expects the solver to pull it
    /// out.
    fn sheet() -> (Vec<Vec3>, Vec<[u32; 3]>) {
        // A 0.4 m square above the middle of the 1 m box (top at y=0.5).
        let positions = vec![
            Vec3::new(-0.2, 0.8, -0.2),
            Vec3::new(0.2, 0.8, -0.2),
            Vec3::new(0.2, 0.8, 0.2),
            Vec3::new(-0.2, 0.8, 0.2),
        ];
        let triangles = vec![[0, 1, 2], [0, 2, 3]];
        (positions, triangles)
    }

    fn solid_box() -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let h = 0.5_f32;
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

    /// A closed box (6 faces, 12 tris) forming a body; the garment sheet lies
    /// on the top face (y=0.5) at rest. We use the same box for "body" and a
    /// slightly smaller head-like box offset upward is not needed: the
    /// classifier needs a closed head+body surface, so weld two identical
    /// boxes? Instead build a single closed box as body and a tiny closed
    /// box above it as head, joined by matching boundaries is complex.
    /// The tests here use the box itself as both distance surface and
    /// classifier (it is closed), which is enough for the solver contract.
    fn closed_box_pose(label: &str, base: Vec<Vec3>, skin: Vec<[[f32; 3]; 3]>) -> GarmentFitPose {
        let (box_positions, box_triangles) = solid_box();
        let surface = GarmentContactSurface::new(&box_positions, &box_triangles);
        GarmentFitPose {
            label: label.to_owned(),
            base_positions: base,
            linear_skinning: skin,
            distance_surface: surface.clone(),
            classifier: surface,
        }
    }

    #[test]
    fn solver_pushes_a_sheet_out_of_a_box_and_smooths_the_field() {
        let (sheet_rest, sheet_triangles) = sheet();
        let _ = sheet_triangles;
        // Start with the sheet 0.2 m *below* its rest (i.e. intersecting the
        // box top): base = rest - 0.7 m would be inside; use base y=0.05,
        // so all four vertices are inside the box (top at 0.5).
        let mut base = sheet_rest.clone();
        for p in &mut base {
            p.y = 0.2;
        }
        let identity = [[1.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let skin = vec![identity; sheet_rest.len()];
        let pose = closed_box_pose("inside-box", base, skin);
        let config = GarmentFitConfig {
            target_clearance_m: 0.005,
            iterations: 12,
            step: 0.5,
            smoothness: 0.2,
            smooth_passes: 1,
            max_offset_m: 0.5,
            sampling: ContactSampling::VerticesCentroidsAndEdgeMidpoints,
            required_clean_iterations: 1,
        };
        let result = solve_rest_fit(
            &sheet_rest,
            &sheet_triangles,
            &[pose],
            &vec![Vec3::ZERO; sheet_rest.len()],
            &config,
        )
        .unwrap();
        assert!(
            result.final_evaluation.violating_samples == 0,
            "solver did not clear the box: {:?}",
            result.final_evaluation
        );
        // Pushed upward out of the box, and the field is not trivially zero.
        let moved = result
            .offsets_m
            .iter()
            .map(|o| o.length())
            .fold(0.0_f32, f32::max);
        assert!(moved > 0.05, "expected the sheet to move, got {moved}");
        assert!(result.converged);
    }

    #[test]
    fn solver_leaves_a_clear_rest_pose_unchanged() {
        let (sheet_rest, sheet_triangles) = sheet();
        let identity = [[1.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let skin = vec![identity; sheet_rest.len()];
        let pose = closed_box_pose("clear", sheet_rest.clone(), skin);
        let config = GarmentFitConfig {
            target_clearance_m: 0.005,
            iterations: 4,
            ..Default::default()
        };
        let result = solve_rest_fit(
            &sheet_rest,
            &sheet_triangles,
            &[pose],
            &vec![Vec3::ZERO; sheet_rest.len()],
            &config,
        )
        .unwrap();
        assert_eq!(result.final_evaluation.violating_samples, 0);
        assert!(result.offsets_m.iter().all(|offset| offset.length() == 0.0));
    }

    #[test]
    fn skinning_operator_applies_rotated_offsets() {
        let base = vec![Vec3::new(1.0, 2.0, 3.0)];
        // 90° rotation about z: (x, y) -> (-y, x).
        let rot = [[0.0_f32, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let offsets = vec![Vec3::new(0.1, 0.0, 0.0)];
        let posed = skin_rest_offsets(&base, &[rot], &offsets);
        assert!((posed[0].x - 1.0).abs() < 1e-6);
        assert!((posed[0].y - 2.1).abs() < 1e-6);
        assert!((posed[0].z - 3.0).abs() < 1e-6);
    }

    #[test]
    fn signed_clearance_reports_zero_when_field_clears() {
        let (sheet_rest, sheet_triangles) = sheet();
        let (box_positions, box_triangles) = solid_box();
        let surface = GarmentContactSurface::new(&box_positions, &box_triangles);
        let report = measure_signed_clearance(
            &surface,
            &surface,
            &sheet_rest,
            &sheet_triangles,
            ContactSampling::VerticesCentroidsAndEdgeMidpoints,
        )
        .unwrap();
        assert!(report.worst_clearance_mm > 290.0);
    }

    // ---------------------------------------------------------------------
    // Fixture-gated G1 audit (needs extracted Player frames + Character.glb)
    // ---------------------------------------------------------------------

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

    fn max_abs_diff(a: &[Vec3], b: &[Vec3]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (*x - *y).abs().max_element())
            .fold(0.0_f32, f32::max)
    }

    #[test]
    #[ignore = "requires extracted Player frame captures and Character.glb"]
    fn rest_fit_solver_training_gate_and_held_out_audit() {
        let Some(root) = std::env::var_os("FOREPLAY_PERSONA_CLOTH_FRAME_DIR") else {
            return;
        };
        let root = std::path::PathBuf::from(root);
        let glb_path = std::env::var_os("FOREPLAY_PERSONA_CLOTH_GLB")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from(
                    "/Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Top Contact Study/Character.glb",
                )
            });
        if !glb_path.exists() {
            eprintln!("G1 fixture skipped: GLB not found at {glb_path:?}");
            return;
        }
        let glb = std::fs::read(&glb_path).unwrap();

        // Captured labels, sorted by their frame index.
        let mut labels: Vec<u32> = std::fs::read_dir(root.join("Baseline"))
            .unwrap()
            .filter_map(|entry| {
                let name = entry.ok()?.file_name().into_string().ok()?;
                name.strip_prefix("Player-")?
                    .strip_suffix(".meshdata")?
                    .parse()
                    .ok()
            })
            .collect();
        labels.sort_unstable();
        assert_eq!(labels.len(), 121, "expected the 121 captured frames");
        let label_to_index: std::collections::HashMap<u32, usize> = labels
            .iter()
            .enumerate()
            .map(|(i, label)| (*label, i))
            .collect();

        let times: Vec<f32> = (0..labels.len()).map(|i| i as f32 / 120.0).collect();
        let skinning = crate::garment_fit_glb::read_glb_linear_skinning(
            &glb,
            "tt101",
            "Persona wardrobe fit check",
            &times,
        )
        .expect("GLB linear skinning");
        assert_eq!(skinning.linear_skinning.len(), 121);
        assert_eq!(skinning.influence_sets, 2);
        assert_eq!(skinning.source_positions.len(), 5184);

        let read_frame = |label: u32| -> Vec<(Vec<Vec3>, Vec<[u32; 3]>)> {
            read_player_draws(
                &root
                    .join("Baseline")
                    .join(format!("Player-{label:04}.meshdata")),
            )
        };
        let read_fitted = |label: u32| -> Vec<(Vec<Vec3>, Vec<[u32; 3]>)> {
            read_player_draws(
                &root
                    .join("Fitted")
                    .join(format!("Player-{label:04}.meshdata")),
            )
        };

        // Vertex order / topology agreement between GLB and capture.
        let frame0 = read_frame(0);
        let fitted0 = read_fitted(0);
        let top_tris = frame0[2].1.clone();
        assert_eq!(skinning.triangles, top_tris);
        let rest = frame0[2].0.clone();
        let accepted_offsets: Vec<Vec3> = fitted0[2]
            .0
            .iter()
            .zip(&rest)
            .map(|(f, b)| *f - *b)
            .collect();
        let max_offset_mm = accepted_offsets
            .iter()
            .map(|o| o.length() * 1000.0)
            .fold(0.0_f32, f32::max);
        eprintln!("accepted winner field max offset = {max_offset_mm:.4} mm");

        // Reproducer: accepted rest-space field through the GLB skin operator
        // must reproduce the captured Fitted poses.
        let mut worst_skin_error = 0.0_f32;
        for &label in &[0_u32, 125, 250, 375, 500, 625, 750, 875, 1000] {
            let idx = *label_to_index.get(&label).unwrap();
            let base = read_frame(label)[2].0.clone();
            let fitted = read_fitted(label)[2].0.clone();
            let predicted =
                skin_rest_offsets(&base, &skinning.linear_skinning[idx], &accepted_offsets);
            let error = max_abs_diff(&predicted, &fitted);
            worst_skin_error = worst_skin_error.max(error);
        }
        eprintln!(
            "accepted field / GLB skinning vs captured Fitted: worst abs error = {worst_skin_error:.3e} m"
        );
        assert!(
            worst_skin_error < 2e-5,
            "GLB skin operator does not reproduce accepted Fitted poses: {worst_skin_error} m"
        );

        // ---- training split: the accepted protocol's rest (0) and mid-clip (500)
        let training_labels = [0_u32, 500];
        let mut training_poses = Vec::new();
        for label in training_labels {
            let idx = *label_to_index.get(&label).unwrap();
            let draws = read_frame(label);
            let pose = GarmentFitPose::from_head_body(
                format!("train-{label}"),
                draws[2].0.clone(),
                skinning.linear_skinning[idx].clone(),
                &draws[0].0,
                &draws[0].1,
                &draws[1].0,
                &draws[1].1,
            )
            .unwrap();
            training_poses.push(pose);
        }
        let env_f32 = |name: &str, default: f32| -> f32 {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(default)
        };
        let config = GarmentFitConfig {
            target_clearance_m: env_f32("G1_TARGET_MM", 1.0) / 1000.0,
            iterations: env_f32("G1_ITERATIONS", 24.0) as usize,
            step: env_f32("G1_STEP", 0.5),
            smoothness: env_f32("G1_SMOOTH", 0.5),
            smooth_passes: env_f32("G1_SMOOTH_PASSES", 2.0) as usize,
            max_offset_m: 0.030,
            sampling: ContactSampling::VerticesCentroidsAndEdgeMidpoints,
            required_clean_iterations: 2,
        };
        let solve_start = std::time::Instant::now();
        let result = solve_rest_fit(
            &rest,
            &top_tris,
            &training_poses,
            &vec![Vec3::ZERO; rest.len()],
            &config,
        )
        .unwrap();
        eprintln!(
            "G1 solve wall time = {:.1}s",
            solve_start.elapsed().as_secs_f64()
        );
        for record in &result.history {
            let e = &record.evaluation;
            eprintln!(
                "iter {:2}: violating {:5} hinge {:.6e} max_violation {:.3} mm max_offset {:.3} mm",
                record.iteration,
                e.violating_samples,
                e.hinge_loss,
                e.max_violation_mm,
                e.max_offset_mm
            );
        }
        eprintln!("final evaluation: {:?}", result.final_evaluation);
        let max_offset_mm = result
            .offsets_m
            .iter()
            .map(|o| o.length() * 1000.0)
            .fold(0.0_f32, f32::max);
        eprintln!("solver max offset = {max_offset_mm:.3} mm");
        assert!(max_offset_mm <= 30.0);

        // Round-12 artifact export: little-endian f32 xyz per vertex.
        if let Some(path) = std::env::var_os("G1_OFFSETS_OUT") {
            let mut bytes = Vec::with_capacity(result.offsets_m.len() * 12);
            for offset in &result.offsets_m {
                bytes.extend_from_slice(&offset.x.to_le_bytes());
                bytes.extend_from_slice(&offset.y.to_le_bytes());
                bytes.extend_from_slice(&offset.z.to_le_bytes());
            }
            std::fs::write(&path, &bytes).unwrap();
            eprintln!("wrote {} bytes of G1 offsets to {path:?}", bytes.len());
        }

        // Rest-shape distortion diagnostics.
        let rest_candidate = apply_rest_offsets(&rest, &result.offsets_m);
        let rest_shape = compare_shape(&rest, &rest_candidate, &top_tris).unwrap();
        eprintln!("rest shape: {:?}", rest_shape);
        let mut below = 0usize;
        let mut above = 0usize;
        let mut worst_ratio = 1.0_f32;
        let mut worst_tri = 0usize;
        for (ti, tri) in top_tris.iter().enumerate() {
            let a = [
                rest[tri[0] as usize],
                rest[tri[1] as usize],
                rest[tri[2] as usize],
            ];
            let b = [
                rest_candidate[tri[0] as usize],
                rest_candidate[tri[1] as usize],
                rest_candidate[tri[2] as usize],
            ];
            let ra = (a[1] - a[0]).cross(a[2] - a[0]).length();
            let rb = (b[1] - b[0]).cross(b[2] - b[0]).length();
            let ratio = rb / ra;
            if ratio < 0.8 {
                below += 1;
            }
            if ratio > 1.35 {
                above += 1;
            }
            if ratio < worst_ratio {
                worst_ratio = ratio;
                worst_tri = ti;
            }
        }
        eprintln!(
            "rest area ratios: <0.8 {below}, >1.35 {above}, worst {worst_ratio:.3} at triangle {worst_tri}"
        );

        // ---- gate evaluation: training labels and the held-out audit labels
        let sampling = ContactSampling::VerticesCentroidsAndEdgeMidpoints;
        let mut gate_failed = 0_usize;
        let mut worst_held_out_signed = f64::INFINITY;
        let mut held_out_checked = 0_usize;
        for &label in &[0_u32, 125, 250, 375, 500, 625, 750, 875, 1000] {
            let idx = *label_to_index.get(&label).unwrap();
            let is_training = training_labels.contains(&label);
            let draws = read_frame(label);
            let base = draws[2].0.clone();
            let candidate =
                skin_rest_offsets(&base, &skinning.linear_skinning[idx], &result.offsets_m);
            let joined =
                join_open_skins(&draws[0].0, &draws[0].1, &draws[1].0, &draws[1].1).unwrap();
            let report = measure_garment_contact(
                &candidate,
                &top_tris,
                &draws[0].0,
                &draws[0].1,
                &draws[1].0,
                &draws[1].1,
                &joined.classifier,
                sampling,
            )
            .unwrap();
            let shape = compare_shape(&base, &candidate, &top_tris).unwrap();
            let ok = report.head_overlap_pairs == 0
                && report.body_overlap_pairs == 0
                && report.worst_clearance_mm >= 0.20
                && shape.flipped == 0
                && shape.minimum_area_ratio >= 0.80
                && shape.maximum_area_ratio <= 1.35;
            if !is_training {
                worst_held_out_signed = worst_held_out_signed.min(report.worst_clearance_mm);
                held_out_checked += 1;
            }
            if !ok {
                gate_failed += 1;
            }
            eprintln!(
                "gate {label:04} {}: overlaps {}/{} worst {:.3} mm ratio {:.3}..{:.3} flip {} dot {:.3} -> {}",
                if is_training { "TRAIN" } else { "HELD " },
                report.head_overlap_pairs,
                report.body_overlap_pairs,
                report.worst_clearance_mm,
                shape.minimum_area_ratio,
                shape.maximum_area_ratio,
                shape.flipped,
                shape.minimum_normal_dot,
                if ok { "PASS" } else { "FAIL" }
            );
        }
        eprintln!(
            "held-out audit labels checked: {held_out_checked}, worst signed {worst_held_out_signed:.3} mm, failed gate frames {gate_failed}"
        );
        assert_eq!(gate_failed, 0, "G1 gate failed on some audit labels");

        // ---- full held-out split: every captured frame except 0 and 500
        let training_index: std::collections::HashSet<usize> = training_labels
            .iter()
            .map(|label| *label_to_index.get(label).unwrap())
            .collect();
        let mut full_worst_signed = f64::INFINITY;
        let mut full_min_ratio = f64::INFINITY;
        let mut full_max_ratio = 0.0_f64;
        let mut full_min_dot = f64::INFINITY;
        let mut full_failed = Vec::new();
        let mut full_checked = 0_usize;
        let full_start = std::time::Instant::now();
        for (idx, &label) in labels.iter().enumerate() {
            if training_index.contains(&idx) {
                continue;
            }
            let draws = read_frame(label);
            let base = draws[2].0.clone();
            let candidate =
                skin_rest_offsets(&base, &skinning.linear_skinning[idx], &result.offsets_m);
            let joined =
                join_open_skins(&draws[0].0, &draws[0].1, &draws[1].0, &draws[1].1).unwrap();
            let report = measure_garment_contact(
                &candidate,
                &top_tris,
                &draws[0].0,
                &draws[0].1,
                &draws[1].0,
                &draws[1].1,
                &joined.classifier,
                sampling,
            )
            .unwrap();
            let shape = compare_shape(&base, &candidate, &top_tris).unwrap();
            full_worst_signed = full_worst_signed.min(report.worst_clearance_mm);
            full_min_ratio = full_min_ratio.min(shape.minimum_area_ratio);
            full_max_ratio = full_max_ratio.max(shape.maximum_area_ratio);
            full_min_dot = full_min_dot.min(shape.minimum_normal_dot);
            let ok = report.head_overlap_pairs == 0
                && report.body_overlap_pairs == 0
                && report.worst_clearance_mm >= 0.20
                && shape.flipped == 0
                && shape.minimum_area_ratio >= 0.80
                && shape.maximum_area_ratio <= 1.35;
            if !ok {
                full_failed.push((
                    label,
                    report.worst_clearance_mm,
                    report.head_overlap_pairs,
                    report.body_overlap_pairs,
                    shape.minimum_area_ratio,
                    shape.maximum_area_ratio,
                    shape.flipped,
                ));
            }
            full_checked += 1;
        }
        eprintln!(
            "full held-out split: {full_checked} frames checked in {:.1}s, worst signed {full_worst_signed:.3} mm, ratio {full_min_ratio:.3}..{full_max_ratio:.3}, min dot {full_min_dot:.3}, failed {}",
            full_start.elapsed().as_secs_f64(),
            full_failed.len()
        );
        for failure in &full_failed {
            eprintln!("  FAILED frame {failure:?}");
        }
        assert!(full_failed.is_empty(), "G1 gate failed on held-out frames");
    }

    /// Read the four raw draw chunks (their vertex + index byte payloads) from
    /// a Player `.meshdata` capture. Chunk order: head, body, top, shorts.
    fn read_player_draw_chunks(path: &std::path::Path) -> Vec<Vec<u8>> {
        let bytes = std::fs::read(path).unwrap();
        let mut offset = 0_usize;
        let mut chunks = Vec::new();
        for _ in 0..4 {
            let start = offset;
            let vertex_count =
                u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
            let index_count =
                u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap()) as usize;
            offset += 8 + vertex_count * 24 + index_count * 4;
            chunks.push(bytes[start..offset].to_vec());
        }
        assert_eq!(offset, bytes.len());
        chunks
    }

    #[test]
    #[ignore = "requires baseline + G1 Player frame captures and the G1 derivative artifacts"]
    fn g1_derivative_player_capture_round_trip() {
        let Some(frame_root) = std::env::var_os("FOREPLAY_PERSONA_CLOTH_FRAME_DIR") else {
            return;
        };
        let frame_root = std::path::PathBuf::from(frame_root);
        let Some(g1_dir) = std::env::var_os("G1_CAPTURE_DIR") else {
            eprintln!("G1 round-trip skipped: G1_CAPTURE_DIR is not set");
            return;
        };
        let g1_dir = std::path::PathBuf::from(g1_dir);
        let Some(offsets_path) = std::env::var_os("G1_OFFSETS_BIN") else {
            eprintln!("G1 round-trip skipped: G1_OFFSETS_BIN is not set");
            return;
        };
        let offsets_path = std::path::PathBuf::from(offsets_path);
        let glb_path = std::env::var_os("G1_DERIVATIVE_GLB")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../port_mounts/persona-tina-g1-runtime/Character.glb")
            });
        if !glb_path.exists() || !offsets_path.exists() {
            eprintln!("G1 round-trip skipped: derivative GLB or offsets missing");
            return;
        }

        let raw_offsets = std::fs::read(&offsets_path).unwrap();
        assert_eq!(raw_offsets.len() % 12, 0);
        let offsets: Vec<Vec3> = raw_offsets
            .chunks_exact(12)
            .map(|c| {
                Vec3::new(
                    f32::from_le_bytes(c[0..4].try_into().unwrap()),
                    f32::from_le_bytes(c[4..8].try_into().unwrap()),
                    f32::from_le_bytes(c[8..12].try_into().unwrap()),
                )
            })
            .collect();
        assert_eq!(offsets.len(), 5184);

        let mut labels: Vec<u32> = std::fs::read_dir(frame_root.join("Baseline"))
            .unwrap()
            .filter_map(|entry| {
                let name = entry.ok()?.file_name().into_string().ok()?;
                name.strip_prefix("Player-")?
                    .strip_suffix(".meshdata")?
                    .parse()
                    .ok()
            })
            .collect();
        labels.sort_unstable();
        assert_eq!(labels.len(), 121);
        let times: Vec<f32> = (0..labels.len()).map(|i| i as f32 / 120.0).collect();
        let glb = std::fs::read(&glb_path).unwrap();
        let skinning = crate::garment_fit_glb::read_glb_linear_skinning(
            &glb,
            "tt101",
            "Persona wardrobe fit check",
            &times,
        )
        .expect("derivative GLB skinning");
        assert_eq!(skinning.linear_skinning.len(), 121);

        let sampling = ContactSampling::VerticesCentroidsAndEdgeMidpoints;
        let mut worst_signed = f64::INFINITY;
        let mut min_ratio = f64::INFINITY;
        let mut max_ratio = 0.0_f64;
        let mut min_dot = f64::INFINITY;
        let mut flips = 0_usize;
        let mut overlap_head = 0_usize;
        let mut overlap_body = 0_usize;
        let mut edge_crossings = 0_usize;
        let mut worst_capture_vs_prediction = 0.0_f32;
        let mut top_changed_frames = 0_usize;
        let mut unchanged_draws_verified = 0_usize;
        let mut failed = Vec::new();
        let start = std::time::Instant::now();

        for (idx, &label) in labels.iter().enumerate() {
            let base_path = frame_root
                .join("Baseline")
                .join(format!("Player-{label:04}.meshdata"));
            let g1_path = g1_dir.join(format!("Player-{label:04}.meshdata"));
            let chunks_base = read_player_draw_chunks(&base_path);
            let chunks_g1 = read_player_draw_chunks(&g1_path);
            // Head, body and shorts must be byte-identical between captures.
            for draw in [0_usize, 1, 3] {
                assert_eq!(
                    chunks_base[draw], chunks_g1[draw],
                    "frame {label} draw {draw} changed"
                );
                unchanged_draws_verified += 1;
            }
            if chunks_base[2] != chunks_g1[2] {
                top_changed_frames += 1;
            }

            let baseline = read_player_draws(&base_path);
            let g1 = read_player_draws(&g1_path);
            let (head, body, base_top, _) =
                (&baseline[0], &baseline[1], &baseline[2], &baseline[3]);
            let g1_top = &g1[2].0;

            // The captured derivative top must equal the G1 skinning prediction
            // (baseline top + A_t * offsets) from the byte-exact capture path.
            let predicted =
                skin_rest_offsets(&base_top.0, &skinning.linear_skinning[idx], &offsets);
            let capture_err = max_abs_diff(&predicted, g1_top);
            worst_capture_vs_prediction = worst_capture_vs_prediction.max(capture_err);

            let joined = join_open_skins(&head.0, &head.1, &body.0, &body.1).unwrap();
            let report = measure_garment_contact(
                g1_top,
                &g1[2].1,
                &head.0,
                &head.1,
                &body.0,
                &body.1,
                &joined.classifier,
                sampling,
            )
            .unwrap();
            let shape = compare_shape(&base_top.0, g1_top, &g1[2].1).unwrap();
            worst_signed = worst_signed.min(report.worst_clearance_mm);
            min_ratio = min_ratio.min(shape.minimum_area_ratio);
            max_ratio = max_ratio.max(shape.maximum_area_ratio);
            min_dot = min_dot.min(shape.minimum_normal_dot);
            flips += shape.flipped;
            overlap_head += report.head_overlap_pairs;
            overlap_body += report.body_overlap_pairs;
            edge_crossings += report.edge_crossings;
            let ok = report.head_overlap_pairs == 0
                && report.body_overlap_pairs == 0
                && report.worst_clearance_mm >= 0.20
                && shape.flipped == 0
                && shape.minimum_area_ratio >= 0.80
                && shape.maximum_area_ratio <= 1.35;
            if !ok {
                failed.push((
                    label,
                    report.worst_clearance_mm,
                    shape.minimum_area_ratio,
                    shape.maximum_area_ratio,
                ));
            }
        }
        let seconds = start.elapsed().as_secs_f64();
        let passed = labels.len() - failed.len();
        eprintln!(
            "G1 Player round-trip: {passed}/121 frames gate pass, worst signed {worst_signed:.3} mm, ratio {min_ratio:.3}..{max_ratio:.3}, min dot {min_dot:.3}, flips {flips}, head/body overlaps {overlap_head}/{overlap_body}, edge crossings {edge_crossings}, max capture-vs-prediction {worst_capture_vs_prediction:.3e} m, top changed in {top_changed_frames}/121, unchanged draws verified {unchanged_draws_verified}, {seconds:.1}s"
        );
        for failure in &failed {
            eprintln!("  failed frame {failure:?}");
        }
        assert!(
            failed.is_empty(),
            "G1 Player capture gate failures: {failed:?}"
        );
        assert_eq!(overlap_head, 0);
        assert_eq!(overlap_body, 0);
        assert_eq!(flips, 0);
        assert!(worst_signed >= 0.20);
        assert!(min_ratio >= 0.80 && max_ratio <= 1.35);
        assert!(top_changed_frames == 121);
        assert!(
            worst_capture_vs_prediction < 2e-5,
            "captured G1 top differs from the skinning prediction by {worst_capture_vs_prediction} m"
        );

        if let Some(path) = std::env::var_os("G1_ROUNDTRIP_RECEIPT_OUT") {
            let receipt = serde_json::json!({
                "schema": "foreplay.persona.g1-player-roundtrip-receipt/1",
                "frames": labels.len(),
                "gate_failed_frames": failed.len(),
                "worst_signed_clearance_mm": worst_signed,
                "minimum_area_ratio": min_ratio,
                "maximum_area_ratio": max_ratio,
                "minimum_normal_dot": min_dot,
                "flipped_triangles": flips,
                "head_overlap_pairs_total": overlap_head,
                "body_overlap_pairs_total": overlap_body,
                "edge_crossings_total": edge_crossings,
                "max_capture_vs_prediction_m": worst_capture_vs_prediction,
                "top_changed_frames": top_changed_frames,
                "unchanged_head_body_shorts_draws": unchanged_draws_verified,
                "seconds": seconds,
                "sampling": "VerticesCentroidsAndEdgeMidpoints",
            });
            std::fs::write(path, serde_json::to_vec_pretty(&receipt).unwrap()).unwrap();
            eprintln!("wrote round-trip receipt");
        }
    }
}
