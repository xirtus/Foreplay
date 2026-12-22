// SPDX-License-Identifier: MPL-2.0
//! Pose-space corrective shapes (`foreplay-polyamour::pose_corrective`, register T20).
//!
//! Licensed under `MPL-2.0`. Clean-room design (see
//! `docs/design/polymour-overhaul/rea/pose-correctives.md`).
//!
//! Evaluation order is fixed: **linear blend skinning → correctives → normals**.
//!
//! * A [`CorrectiveSpec`] names one driver joint and a pose reader: a signed hinge angle
//!   (swing–twist decomposition with the hinge as twist axis) read against sorted angle keys, or
//!   an interpolating Gaussian RBF over swing + weighted twist.
//! * Key deltas live in **bind space** and are stored compactly as Persona's quantised sparse
//!   shape bases: the rig owns one [`foreplay_persona::identity_morph::PersonaMorphSpace`], and
//!   the corrective sum is evaluated by Persona's evaluator (`sample`) — no second blendshape
//!   evaluator lives here.
//! * After LBS each vertex's bind-space corrective delta is carried by that vertex's blended skin
//!   matrix (`M_v = Σ w_b M_b`), which is what "sculpt in pose, store in bind" requires:
//!   [`bind_targets_from_posed_sculpt`] turns a sculpt made on the posed mesh into a bind-space
//!   target.
//! * Weights are inspectable ([`CorrectiveWeights`]); a missing driver joint yields zero weights
//!   and is flagged instead of failing.

use crate::sculpt_rig::SkinVertexInfluence;
use bevy_math::{Mat3, Mat4, Quat, Vec3};
use foreplay_persona::body_mhr::PersonaBodySolver;
use foreplay_persona::identity_morph::{PersonaMorphError, PersonaMorphSpace};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// How a driver joint's local rotation is turned into a scalar or pose feature.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PoseReader {
    /// Signed rotation angle about `axis` (driver-local), from the twist part of a swing–twist
    /// decomposition about that axis. Keys are angles in degrees.
    Hinge { axis: [f32; 3] },
    /// Gaussian RBF over the swing of `bone_axis` plus `twist_weight` × twist angle; keys are
    /// whole local rotations. Exact at keys (interpolating), clamped to `[0, 1]`.
    SwingTwistRbf {
        bone_axis: [f32; 3],
        twist_weight: f32,
        radius_deg: f32,
    },
}

/// Shape of the blend between neighbouring hinge keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AngleFalloff {
    Linear,
    /// Smoothstep between keys: weights are flat (zero slope) at each key.
    Smooth,
}

/// One corrective key: the driver pose and the bind-space target positions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CorrectiveKey {
    /// Hinge readers: the key angle in degrees.
    pub angle_deg: f32,
    /// RBF readers: the driver local rotation (xyzw) relative to rest.
    pub pose: [f32; 4],
}

/// A corrective: driver, reader, falloff and an optional per-vertex mask.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CorrectiveSpec {
    pub name: String,
    pub driver_joint: String,
    pub reader: PoseReader,
    pub falloff: AngleFalloff,
    pub keys: Vec<CorrectiveKey>,
    /// Per-vertex mask in `[0, 1]` (seam anchoring); `None` = everywhere.
    pub mask: Option<Vec<f32>>,
}

/// Errors from building correctives.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum CorrectiveError {
    #[error("persona morph space: {0}")]
    Morph(#[from] PersonaMorphError),
    #[error("corrective '{0}' needs one target per key")]
    KeyCount(String),
    #[error("corrective '{0}' has an RBF system that cannot be solved")]
    Singular(String),
}

#[derive(Clone, Debug)]
struct Compiled {
    spec: CorrectiveSpec,
    /// Morph-space basis index per key.
    bases: Vec<usize>,
    /// Hinge: key order sorted by angle (indices into keys).
    order: Vec<usize>,
    /// RBF: coefficient matrix `coef[key][center]`, centers = rest + keys.
    coef: Vec<Vec<f32>>,
}

/// Per-corrective weights for one pose (inspectable).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CorrectiveWeights {
    pub name: String,
    /// Hinge angle (deg) or RBF distance to the nearest key (deg).
    pub driver_value: f32,
    pub missing_driver: bool,
    pub key_weights: Vec<f32>,
}

/// Mesh after LBS: positions plus each vertex's blended linear part.
#[derive(Clone, Debug, PartialEq)]
pub struct SkinnedMesh {
    pub positions: Vec<Vec3>,
    pub linear: Vec<Mat3>,
}

/// Correctives sharing one Persona morph space over a bind mesh.
#[derive(Debug)]
pub struct CorrectiveRig {
    rest: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
    space: PersonaMorphSpace,
    basis_count: usize,
    stored_entries: usize,
    correctives: Vec<Compiled>,
}

fn swing_twist(qr: Quat, axis: Vec3) -> (Quat, f32) {
    let axis = axis.normalize_or_zero();
    let p = Vec3::new(qr.x, qr.y, qr.z).dot(axis);
    let twist_angle = 2.0 * p.atan2(qr.w);
    let twist_angle = if twist_angle > std::f32::consts::PI {
        twist_angle - std::f32::consts::TAU
    } else if twist_angle < -std::f32::consts::PI {
        twist_angle + std::f32::consts::TAU
    } else {
        twist_angle
    };
    let twist = Quat::from_axis_angle(axis, twist_angle);
    let swing = (qr * twist.inverse()).normalize();
    (swing, twist_angle)
}

fn quat_angle_deg(a: Quat, b: Quat) -> f32 {
    (2.0 * a.dot(b).abs().clamp(0.0, 1.0).acos()).to_degrees()
}

fn rbf_distance(reader: &PoseReader, a: Quat, b: Quat) -> f32 {
    match reader {
        PoseReader::SwingTwistRbf {
            bone_axis,
            twist_weight,
            ..
        } => {
            let axis = Vec3::from_array(*bone_axis);
            let (sa, ta) = swing_twist(a, axis);
            let (sb, tb) = swing_twist(b, axis);
            quat_angle_deg(sa, sb) + twist_weight * (ta - tb).abs().to_degrees()
        }
        PoseReader::Hinge { .. } => quat_angle_deg(a, b),
    }
}

fn gaussian(d: f32, r: f32) -> f32 {
    let x = d / r.max(1e-3);
    (-x * x).exp()
}

/// Solves `A x = b` for several right-hand sides (Gaussian elimination, partial pivoting).
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<Vec<f64>>) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    for col in 0..n {
        let piv = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for row in 0..n {
            if row != col {
                let f = a[row][col] / a[col][col];
                if f != 0.0 {
                    for k in col..n {
                        a[row][k] -= f * a[col][k];
                    }
                    for k in 0..b[row].len() {
                        b[row][k] -= f * b[col][k];
                    }
                }
            }
        }
    }
    for row in 0..n {
        let d = a[row][row];
        for x in b[row].iter_mut() {
            *x /= d;
        }
    }
    Some(b)
}

impl CorrectiveRig {
    pub fn new(rest: Vec<Vec3>, triangles: Vec<[u32; 3]>) -> Result<Self, CorrectiveError> {
        let space = PersonaMorphSpace::new(rest.clone(), triangles.clone())?;
        Ok(Self {
            rest,
            triangles,
            space,
            basis_count: 0,
            stored_entries: 0,
            correctives: Vec::new(),
        })
    }

    pub fn rest(&self) -> &[Vec3] {
        &self.rest
    }

    /// Adds a corrective; `targets[k]` is the bind-space target mesh for `spec.keys[k]`.
    pub fn add(
        &mut self,
        spec: CorrectiveSpec,
        targets: &[Vec<Vec3>],
    ) -> Result<usize, CorrectiveError> {
        if targets.len() != spec.keys.len() || spec.keys.is_empty() {
            return Err(CorrectiveError::KeyCount(spec.name.clone()));
        }
        let mut bases = Vec::with_capacity(targets.len());
        for t in targets {
            let idx = self
                .space
                .add_sculpt(t, &self.triangles, spec.mask.as_deref())?;
            // Count the stored sparse entries (same quantiser Persona uses internally).
            let deltas: Vec<Vec3> = t
                .iter()
                .zip(&self.rest)
                .enumerate()
                .map(|(i, (p, r))| (*p - *r) * spec.mask.as_ref().map_or(1.0, |m| m[i]))
                .collect();
            self.stored_entries += PersonaBodySolver::quantize_dense_basis(&deltas, 1e-6)
                .deltas
                .len();
            bases.push(idx);
            self.basis_count += 1;
        }
        let mut order: Vec<usize> = (0..spec.keys.len()).collect();
        order.sort_by(|&a, &b| spec.keys[a].angle_deg.total_cmp(&spec.keys[b].angle_deg));
        let mut coef = Vec::new();
        if let PoseReader::SwingTwistRbf { radius_deg, .. } = spec.reader {
            let mut centers = vec![Quat::IDENTITY];
            centers.extend(
                spec.keys
                    .iter()
                    .map(|k| Quat::from_array(k.pose).normalize()),
            );
            let n = centers.len();
            let a: Vec<Vec<f64>> = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| {
                            f64::from(gaussian(
                                rbf_distance(&spec.reader, centers[i], centers[j]),
                                radius_deg,
                            )) + if i == j { 1e-9 } else { 0.0 }
                        })
                        .collect()
                })
                .collect();
            // Right-hand side: column k+1 is key k's indicator (rest row is all zero).
            let b: Vec<Vec<f64>> = (0..n)
                .map(|i| {
                    (0..spec.keys.len())
                        .map(|k| if i == k + 1 { 1.0 } else { 0.0 })
                        .collect()
                })
                .collect();
            let x = solve(a, b).ok_or_else(|| CorrectiveError::Singular(spec.name.clone()))?;
            coef = (0..spec.keys.len())
                .map(|k| (0..n).map(|i| x[i][k] as f32).collect())
                .collect();
        }
        self.correctives.push(Compiled {
            spec,
            bases,
            order,
            coef,
        });
        Ok(self.correctives.len() - 1)
    }

    /// Bytes of compact delta storage (`u32` index + 3 × `i16` per entry, `f32` scale per basis).
    pub fn delta_storage_bytes(&self) -> usize {
        self.stored_entries * 10 + self.basis_count * 4
    }

    /// Reads every corrective's key weights. `driver_rot(joint)` returns the driver's local
    /// rotation relative to its rest, or `None` when the joint is missing.
    pub fn weights(&self, driver_rot: &dyn Fn(&str) -> Option<Quat>) -> Vec<CorrectiveWeights> {
        self.correctives
            .iter()
            .map(|c| {
                let nkeys = c.spec.keys.len();
                let Some(qr) = driver_rot(&c.spec.driver_joint) else {
                    return CorrectiveWeights {
                        name: c.spec.name.clone(),
                        driver_value: 0.0,
                        missing_driver: true,
                        key_weights: vec![0.0; nkeys],
                    };
                };
                let qr = qr.normalize();
                let mut w = vec![0.0f32; nkeys];
                let value;
                match &c.spec.reader {
                    PoseReader::Hinge { axis } => {
                        let (_, ang) = swing_twist(qr, Vec3::from_array(*axis));
                        let x = ang.to_degrees();
                        value = x;
                        // Anchors: rest (0°, no key) plus sorted keys.
                        let mut anchors: Vec<(f32, Option<usize>)> = vec![(0.0, None)];
                        anchors
                            .extend(c.order.iter().map(|&k| (c.spec.keys[k].angle_deg, Some(k))));
                        anchors.sort_by(|a, b| a.0.total_cmp(&b.0));
                        let first = anchors[0];
                        let last = anchors[anchors.len() - 1];
                        let mut set = |a: Option<usize>, val: f32| {
                            if let Some(k) = a {
                                w[k] += val;
                            }
                        };
                        if x <= first.0 {
                            set(first.1, 1.0);
                        } else if x >= last.0 {
                            set(last.1, 1.0);
                        } else {
                            for pair in anchors.windows(2) {
                                let (a, b) = (pair[0], pair[1]);
                                if x >= a.0 && x <= b.0 {
                                    let t = if b.0 > a.0 {
                                        (x - a.0) / (b.0 - a.0)
                                    } else {
                                        0.0
                                    };
                                    let s = match c.spec.falloff {
                                        AngleFalloff::Linear => t,
                                        AngleFalloff::Smooth => t * t * (3.0 - 2.0 * t),
                                    };
                                    set(a.1, 1.0 - s);
                                    set(b.1, s);
                                    break;
                                }
                            }
                        }
                    }
                    PoseReader::SwingTwistRbf { radius_deg, .. } => {
                        let mut centers = vec![Quat::IDENTITY];
                        centers.extend(
                            c.spec
                                .keys
                                .iter()
                                .map(|k| Quat::from_array(k.pose).normalize()),
                        );
                        let phi: Vec<f32> = centers
                            .iter()
                            .map(|cq| gaussian(rbf_distance(&c.spec.reader, qr, *cq), *radius_deg))
                            .collect();
                        value = centers[1..]
                            .iter()
                            .map(|cq| rbf_distance(&c.spec.reader, qr, *cq))
                            .fold(f32::INFINITY, f32::min);
                        for (k, wk) in w.iter_mut().enumerate() {
                            *wk = c.coef[k]
                                .iter()
                                .zip(&phi)
                                .map(|(a, b)| a * b)
                                .sum::<f32>()
                                .clamp(0.0, 1.0);
                        }
                    }
                }
                CorrectiveWeights {
                    name: c.spec.name.clone(),
                    driver_value: value,
                    missing_driver: false,
                    key_weights: w,
                }
            })
            .collect()
    }

    /// Bind-space corrective delta per vertex for `weights` (Persona evaluator).
    pub fn bind_deltas(&self, weights: &[CorrectiveWeights]) -> Result<Vec<Vec3>, CorrectiveError> {
        let mut flat = vec![0.0f32; self.basis_count];
        for (c, w) in self.correctives.iter().zip(weights) {
            for (b, kw) in c.bases.iter().zip(&w.key_weights) {
                flat[*b] = (flat[*b] + kw).clamp(-1.0, 1.0);
            }
        }
        let sampled = self.space.sample(&flat)?;
        Ok(sampled
            .iter()
            .zip(&self.rest)
            .map(|(s, r)| *s - *r)
            .collect())
    }

    /// Applies correctives to an LBS result in place (call before recomputing normals).
    pub fn apply(
        &self,
        weights: &[CorrectiveWeights],
        skinned: &mut SkinnedMesh,
    ) -> Result<(), CorrectiveError> {
        if weights
            .iter()
            .all(|w| w.key_weights.iter().all(|x| *x == 0.0))
        {
            return Ok(());
        }
        let d = self.bind_deltas(weights)?;
        for ((p, m), dv) in skinned.positions.iter_mut().zip(&skinned.linear).zip(&d) {
            *p += *m * *dv;
        }
        Ok(())
    }
}

/// Linear blend skinning. `skin_mats[b] = posed_world[b] · rest_world[b]⁻¹`.
pub fn linear_blend_skin(
    rest: &[Vec3],
    influences: &[SkinVertexInfluence],
    skin_mats: &[Mat4],
) -> SkinnedMesh {
    let mut positions = Vec::with_capacity(rest.len());
    let mut linear = Vec::with_capacity(rest.len());
    for (i, p) in rest.iter().enumerate() {
        let inf = influences.get(i).copied().unwrap_or_default();
        let mut m = Mat4::ZERO;
        for k in 0..4 {
            let w = inf.weights[k];
            if w != 0.0
                && let Some(sm) = skin_mats.get(inf.bone_indices[k] as usize)
            {
                m += *sm * w;
            }
        }
        positions.push(m.transform_point3(*p));
        linear.push(Mat3::from_mat4(m));
    }
    SkinnedMesh { positions, linear }
}

/// Converts a sculpt made on the posed (LBS) mesh into bind-space target positions:
/// `rest + M_v⁻¹ (sculpt − lbs)`.
pub fn bind_targets_from_posed_sculpt(
    rest: &[Vec3],
    skinned: &SkinnedMesh,
    sculpt: &[Vec3],
) -> Vec<Vec3> {
    rest.iter()
        .enumerate()
        .map(|(i, r)| {
            let m = skinned.linear[i];
            let inv = if m.determinant().abs() > 1e-8 {
                m.inverse()
            } else {
                Mat3::IDENTITY
            };
            *r + inv * (sculpt[i] - skinned.positions[i])
        })
        .collect()
}

/// Area-weighted vertex normals.
pub fn vertex_normals(positions: &[Vec3], triangles: &[[u32; 3]]) -> Vec<Vec3> {
    let mut n = vec![Vec3::ZERO; positions.len()];
    for t in triangles {
        let [a, b, c] = t.map(|i| i as usize);
        let f = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
        n[a] += f;
        n[b] += f;
        n[c] += f;
    }
    n.into_iter().map(|x| x.normalize_or_zero()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const ELBOW: Vec3 = Vec3::new(1.0, 0.0, 0.0);
    const R: f32 = 0.2;

    /// Tube along +X from 0 to 2 (21 rings × 16 segments), elbow at x = 1.
    fn arm() -> (Vec<Vec3>, Vec<[u32; 3]>, Vec<SkinVertexInfluence>) {
        let (rings, segs) = (21usize, 16usize);
        let mut p = Vec::new();
        let mut inf = Vec::new();
        for r in 0..rings {
            let x = 2.0 * r as f32 / (rings - 1) as f32;
            let t = ((x - 0.75) / 0.5).clamp(0.0, 1.0);
            let w1 = t * t * (3.0 - 2.0 * t);
            for s in 0..segs {
                let a = std::f32::consts::TAU * s as f32 / segs as f32;
                p.push(Vec3::new(x, R * a.cos(), R * a.sin()));
                inf.push(SkinVertexInfluence {
                    bone_indices: [0, 1, 0, 0],
                    weights: [1.0 - w1, w1, 0.0, 0.0],
                });
            }
        }
        let mut tris = Vec::new();
        for r in 0..rings - 1 {
            for s in 0..segs {
                let a = (r * segs + s) as u32;
                let b = (r * segs + (s + 1) % segs) as u32;
                let c = a + segs as u32;
                let d = b + segs as u32;
                tris.push([a, b, d]);
                tris.push([a, d, c]);
            }
        }
        (p, tris, inf)
    }

    fn mats(deg: f32) -> Vec<Mat4> {
        let r = Mat4::from_translation(ELBOW)
            * Mat4::from_rotation_z(deg.to_radians())
            * Mat4::from_translation(-ELBOW);
        vec![Mat4::IDENTITY, r]
    }

    /// The "sculpted" target: every vertex turns rigidly about the elbow by its own weight.
    fn ideal(rest: &[Vec3], inf: &[SkinVertexInfluence], deg: f32) -> Vec<Vec3> {
        rest.iter()
            .zip(inf)
            .map(|(p, i)| {
                ELBOW + Quat::from_rotation_z(deg.to_radians() * i.weights[1]) * (*p - ELBOW)
            })
            .collect()
    }

    fn mid_ring_radius(pos: &[Vec3]) -> f32 {
        let segs = 16;
        let r = 10;
        (0..segs)
            .map(|s| (pos[r * segs + s] - ELBOW).length())
            .sum::<f32>()
            / segs as f32
    }

    fn rig(
        reader: PoseReader,
        falloff: AngleFalloff,
    ) -> (CorrectiveRig, Vec<Vec3>, Vec<SkinVertexInfluence>) {
        let (rest, tris, inf) = arm();
        let mut rig = CorrectiveRig::new(rest.clone(), tris).unwrap();
        let mut targets = Vec::new();
        let mut keys = Vec::new();
        for deg in [90.0f32, 135.0] {
            let lbs = linear_blend_skin(&rest, &inf, &mats(deg));
            targets.push(bind_targets_from_posed_sculpt(
                &rest,
                &lbs,
                &ideal(&rest, &inf, deg),
            ));
            keys.push(CorrectiveKey {
                angle_deg: deg,
                pose: Quat::from_rotation_z(deg.to_radians()).to_array(),
            });
        }
        rig.add(
            CorrectiveSpec {
                name: "elbow_bend".into(),
                driver_joint: "forearm".into(),
                reader,
                falloff,
                keys,
                mask: None,
            },
            &targets,
        )
        .unwrap();
        (rig, rest, inf)
    }

    fn eval(
        rig: &CorrectiveRig,
        rest: &[Vec3],
        inf: &[SkinVertexInfluence],
        deg: f32,
    ) -> (Vec<Vec3>, Vec<CorrectiveWeights>) {
        let mut sk = linear_blend_skin(rest, inf, &mats(deg));
        let q = Quat::from_rotation_z(deg.to_radians());
        let w = rig.weights(&|j| (j == "forearm").then_some(q));
        rig.apply(&w, &mut sk).unwrap();
        (sk.positions, w)
    }

    #[test]
    fn hinge_corrective_hits_targets_and_is_smooth_between() {
        let (rig, rest, inf) = rig(
            PoseReader::Hinge {
                axis: [0.0, 0.0, 1.0],
            },
            AngleFalloff::Linear,
        );
        for deg in [90.0f32, 135.0] {
            let (p, _) = eval(&rig, &rest, &inf, deg);
            let target = ideal(&rest, &inf, deg);
            let err = p
                .iter()
                .zip(&target)
                .map(|(a, b)| (*a - *b).length())
                .fold(0.0, f32::max);
            assert!(err < 1e-4, "{deg}: {err}");
        }
        let (_, w) = eval(&rig, &rest, &inf, 112.5);
        assert!(
            (w[0].key_weights[0] - 0.5).abs() < 1e-3 && (w[0].key_weights[1] - 0.5).abs() < 1e-3
        );
        assert!((w[0].driver_value - 112.5).abs() < 1e-2);
        // Held-out angles: elbow collapse is smaller than plain LBS.
        // Below the first key the 90° delta is only partly right, so require a plain gain there
        // and a strong one between keys.
        for (deg, gain) in [(60.0f32, 0.9), (112.5, 0.6), (125.0, 0.6)] {
            let lbs = linear_blend_skin(&rest, &inf, &mats(deg)).positions;
            let (p, _) = eval(&rig, &rest, &inf, deg);
            let e_lbs = (mid_ring_radius(&lbs) - R).abs();
            let e_cor = (mid_ring_radius(&p) - R).abs();
            assert!(e_cor < e_lbs * gain, "{deg}: lbs {e_lbs} corrected {e_cor}");
        }
        // Smooth sweep: no jumps.
        let mut prev = eval(&rig, &rest, &inf, 0.0).0;
        for d in 1..=150 {
            let (p, _) = eval(&rig, &rest, &inf, d as f32);
            let step = p
                .iter()
                .zip(&prev)
                .map(|(a, b)| (*a - *b).length())
                .fold(0.0, f32::max);
            assert!(step < 0.03, "{d}: {step}");
            prev = p;
        }
        // Compact storage.
        let dense = rest.len() * 12 * 2;
        assert!(rig.delta_storage_bytes() > 0 && rig.delta_storage_bytes() < dense);
        // Normals are computed after correctives on the final positions.
        let (p, _) = eval(&rig, &rest, &inf, 90.0);
        let n = vertex_normals(&p, &arm().1);
        assert!(
            n.iter()
                .all(|x| x.is_finite() && (x.length() - 1.0).abs() < 1e-3)
        );
    }

    #[test]
    fn missing_driver_falls_back_to_lbs() {
        let (rig, rest, inf) = rig(
            PoseReader::Hinge {
                axis: [0.0, 0.0, 1.0],
            },
            AngleFalloff::Smooth,
        );
        let mut sk = linear_blend_skin(&rest, &inf, &mats(90.0));
        let before = sk.positions.clone();
        let w = rig.weights(&|_| None);
        assert!(w[0].missing_driver);
        rig.apply(&w, &mut sk).unwrap();
        assert_eq!(sk.positions, before);
    }

    #[test]
    fn rbf_reader_is_exact_at_keys_and_deterministic() {
        let reader = PoseReader::SwingTwistRbf {
            bone_axis: [1.0, 0.0, 0.0],
            twist_weight: 0.5,
            radius_deg: 60.0,
        };
        let (rig, rest, inf) = rig(reader, AngleFalloff::Linear);
        let (_, w90) = eval(&rig, &rest, &inf, 90.0);
        assert!((w90[0].key_weights[0] - 1.0).abs() < 1e-3 && w90[0].key_weights[1].abs() < 1e-3);
        let (p135, w135) = eval(&rig, &rest, &inf, 135.0);
        assert!((w135[0].key_weights[1] - 1.0).abs() < 1e-3);
        let target = ideal(&rest, &inf, 135.0);
        let err = p135
            .iter()
            .zip(&target)
            .map(|(a, b)| (*a - *b).length())
            .fold(0.0, f32::max);
        assert!(err < 1e-3, "{err}");
        let (p0, _) = eval(&rig, &rest, &inf, 0.0);
        let e0 = p0
            .iter()
            .zip(&rest)
            .map(|(a, b)| (*a - *b).length())
            .fold(0.0, f32::max);
        assert!(e0 < 1e-5, "{e0}");
        assert_eq!(
            eval(&rig, &rest, &inf, 100.0).0,
            eval(&rig, &rest, &inf, 100.0).0
        );
    }
}
