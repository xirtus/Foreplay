// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The GNM shape model: template + identity + expression, then skinning.

use crate::{GnmError, Npz, bad};

type V3 = [f32; 3];
type M3 = [V3; 3];

/// Half angle squared below which twist uses a Taylor series
/// (`_SMALL_HALF_ANGLE_SQUARED` in `gnm_deformation_rig.py`).
const SMALL_HALF_ANGLE_SQ: f32 = 1e-5;

/// One linear shape, stored only where it moves something. GNM's expression
/// shapes are regional, so most of them touch a small part of the mesh.
#[derive(Clone, Debug, Default)]
pub struct SparseShape {
    pub index: Vec<u32>,
    /// Metres per unit coefficient for each vertex in `index`.
    pub delta: Vec<V3>,
}

impl SparseShape {
    fn from_dense(d: &[f32]) -> Self {
        let mut s = Self::default();
        for (i, p) in d.as_chunks::<3>().0.iter().enumerate() {
            if *p != [0.0; 3] {
                s.index.push(u32::try_from(i).expect("vertex index"));
                s.delta.push(*p);
            }
        }
        s
    }

    #[inline]
    fn add_into(&self, out: &mut [V3], w: f32) {
        if w == 0.0 {
            return;
        }
        for (&i, d) in self.index.iter().zip(&self.delta) {
            let o = &mut out[i as usize];
            o[0] += d[0] * w;
            o[1] += d[1] * w;
            o[2] += d[2] * w;
        }
    }
}

/// Static identity baked once for a character (`template + identity` vertices and
/// joints), avoiding dense identity basis evaluation on every animation frame.
#[derive(Clone, Debug)]
pub struct BakedIdentity {
    /// Unposed vertices with identity coefficients already applied.
    vertices: Vec<V3>,
    /// Unposed joints with identity coefficients already applied.
    joints: Vec<V3>,
    /// Precomputed parent-relative joint offsets (`joints[j] - joints[parent[j]]`).
    joint_offsets: Vec<V3>,
}

impl BakedIdentity {
    /// Unposed vertices with identity coefficients already applied.
    #[must_use]
    pub fn vertices(&self) -> &[V3] {
        &self.vertices
    }

    /// Unposed joint positions with identity coefficients already applied.
    #[must_use]
    pub fn joints(&self) -> &[V3] {
        &self.joints
    }
}

/// Reusable per-frame scratch buffers for zero-allocation GNM evaluation.
#[derive(Clone, Debug, Default)]
pub struct GnmScratch {
    /// Output vertices written by `evaluate_into` / `evaluate_baked_into`.
    pub vertices: Vec<V3>,
    rot: Vec<V3>,
    local: Vec<M3>,
    world: Vec<(M3, V3)>,
    skin: Vec<(M3, V3)>,
    joints: Vec<V3>,
}

impl GnmScratch {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-allocates all scratch buffers sized for `model` so subsequent
    /// `evaluate_into` / `evaluate_baked_into` calls perform zero heap allocations.
    #[must_use]
    pub fn for_model(model: &GnmModel) -> Self {
        let nv = model.template.len();
        let nj = model.template_joints.len();
        let ns = model.skin_joints.len();
        Self {
            vertices: Vec::with_capacity(nv),
            rot: Vec::with_capacity(nj),
            local: Vec::with_capacity(nj),
            world: Vec::with_capacity(nj),
            skin: Vec::with_capacity(ns),
            joints: Vec::with_capacity(nj),
        }
    }
}

/// Joint rotations (axis-angle, radians, one per joint) and a translation.
/// Missing rotations count as rest.
#[derive(Clone, Debug, Default)]
pub struct Pose {
    pub rotations: Vec<V3>,
    pub translation: V3,
}

/// One joint that carries skin: a control joint, or a twist helper.
#[derive(Clone, Copy, Debug)]
struct SkinJoint {
    control: usize,
    /// Joint whose twist drives this one, and the fraction of it.
    twist: Option<(usize, f32)>,
}

/// A loaded GNM head or body.
#[derive(Clone, Debug)]
pub struct GnmModel {
    /// `head`, `body` or `openxr_head`.
    pub variant: String,
    pub version: String,
    /// Template vertices, metres.
    pub template: Vec<V3>,
    pub template_joints: Vec<V3>,
    pub identity: Vec<SparseShape>,
    pub identity_names: Vec<String>,
    /// `[component][joint]`
    pub joint_identity: Vec<Vec<V3>>,
    pub expression: Vec<SparseShape>,
    pub expression_names: Vec<String>,
    pub joint_names: Vec<String>,
    pub joint_parents: Vec<usize>,
    pub triangles: Vec<[u32; 3]>,
    pub vertex_groups: Vec<(String, Vec<f32>)>,
    /// The vertex on the other side of the face, if the file has it.
    pub mirror: Vec<u32>,
    /// CSR offsets into `skin_entries` (length `nv + 1`).
    skin_offsets: Vec<u32>,
    /// Contiguous `(skin_joint, weight)` entries for all vertices.
    skin_entries: Vec<(u16, f32)>,
    skin_joints: Vec<SkinJoint>,
    bone_axes: Vec<M3>,
    bone_aligned: bool,
    /// Linear pose correctives: `9 * joints` rows, sparse per row.
    correctives: Vec<SparseShape>,
}

const KEYS: [&str; 22] = [
    "version",
    "variant",
    "template_vertex_positions",
    "template_joint_positions",
    "vertex_identity_basis",
    "joint_identity_basis",
    "expression_basis",
    "identity_names",
    "joint_names",
    "expression_names",
    "joint_parent_indices",
    "skinning_weights",
    "triangles",
    "mirror_indices",
    "pose_correctives_regressor",
    "bone_aligned_template_joint_orientations",
    "vertex_groups",
    "vertex_group_names",
    "rotation_frame",
    "deformation_rig/skinning_weights",
    "deformation_rig/control_joint_indices",
    "deformation_rig/twist_driver_indices",
];

impl GnmModel {
    /// Reads `gnm_head.npz` or `gnm_body.npz`.
    ///
    /// # Errors
    /// When the file cannot be read or does not hold a consistent model.
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self, GnmError> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    /// Reads a model from the bytes of its `.npz` file.
    ///
    /// # Errors
    /// When the bytes do not hold a consistent model.
    #[allow(clippy::too_many_lines)]
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GnmError> {
        let z = Npz::from_bytes(bytes, |n| {
            KEYS.contains(&n) || n == "deformation_rig/twist_fractions"
        })?;
        let text = |k: &str| Ok::<_, GnmError>(z.strings(k)?.first().cloned().unwrap_or_default());
        let vec3s = |k: &str| -> Result<Vec<V3>, GnmError> {
            let (s, d) = z.floats(k)?;
            if s.len() != 2 || s[1] != 3 {
                return Err(bad(k, format!("shape {s:?} is not N x 3")));
            }
            Ok(d.as_chunks::<3>().0.to_vec())
        };
        let template = vec3s("template_vertex_positions")?;
        let template_joints = vec3s("template_joint_positions")?;
        let (nv, nj) = (template.len(), template_joints.len());
        if nv == 0 || nj == 0 {
            return Err(bad("template_vertex_positions", "empty model"));
        }

        let basis = |k: &str, n: usize| -> Result<Vec<&[f32]>, GnmError> {
            let (s, d) = z.floats(k)?;
            if s.len() != 3 || s[1] != n || s[2] != 3 {
                return Err(bad(k, format!("shape {s:?} does not fit {n} points")));
            }
            Ok(d.chunks_exact(n * 3).collect())
        };
        let sparse = |k: &str| -> Result<Vec<SparseShape>, GnmError> {
            Ok(basis(k, nv)?
                .into_iter()
                .map(SparseShape::from_dense)
                .collect())
        };
        let identity = sparse("vertex_identity_basis")?;
        let expression = sparse("expression_basis")?;
        let joint_identity: Vec<Vec<V3>> = basis("joint_identity_basis", nj)?
            .into_iter()
            .map(|c| c.as_chunks::<3>().0.to_vec())
            .collect();
        let names = |k: &'static str, expected: usize| -> Result<Vec<String>, GnmError> {
            let n = z.strings(k)?.to_vec();
            if n.len() == expected {
                Ok(n)
            } else {
                Err(GnmError::Length {
                    what: k,
                    expected,
                    got: n.len(),
                })
            }
        };
        if joint_identity.len() != identity.len() {
            return Err(bad(
                "joint_identity_basis",
                "a different number of components than the vertex basis",
            ));
        }

        let index = |k: &str, max: usize| -> Result<Vec<usize>, GnmError> {
            z.ints(k)?
                .1
                .iter()
                .map(|&i| {
                    usize::try_from(i)
                        .ok()
                        .filter(|&i| i < max)
                        .ok_or_else(|| bad(k, format!("index {i} out of range")))
                })
                .collect()
        };
        // The root's own entry is a sentinel (0 or -1); only the rest is used.
        let raw_parents = z.ints("joint_parent_indices")?.1;
        if raw_parents.len() != nj {
            return Err(bad("joint_parent_indices", "one entry per joint expected"));
        }
        let mut joint_parents = vec![0usize; nj];
        for (j, &p) in raw_parents.iter().enumerate().skip(1) {
            joint_parents[j] = usize::try_from(p)
                .ok()
                .filter(|&p| p < j)
                .ok_or_else(|| bad("joint_parent_indices", "a parent must come first"))?;
        }

        let (weights_key, skin_joints) = if z.has("deformation_rig/skinning_weights") {
            let control = index("deformation_rig/control_joint_indices", nj)?;
            let driver = z.ints("deformation_rig/twist_driver_indices")?.1;
            let fraction = z.floats("deformation_rig/twist_fractions")?.1;
            if driver.len() != control.len() || fraction.len() != control.len() {
                return Err(bad("deformation_rig/twist_fractions", "uneven rig arrays"));
            }
            let mut rig = Vec::with_capacity(control.len());
            for ((&control, &d), &f) in control.iter().zip(driver).zip(fraction) {
                let twist = if d == -1 {
                    None
                } else {
                    let d = usize::try_from(d).ok().filter(|&d| d < nj);
                    let d = d.ok_or_else(|| {
                        bad("deformation_rig/twist_driver_indices", "out of range")
                    })?;
                    Some((d, f))
                };
                rig.push(SkinJoint { control, twist });
            }
            ("deformation_rig/skinning_weights", rig)
        } else {
            let plain = (0..nj).map(|control| SkinJoint {
                control,
                twist: None,
            });
            ("skinning_weights", plain.collect())
        };
        let (s, w) = z.floats(weights_key)?;
        if s != [skin_joints.len(), nv] {
            return Err(bad(weights_key, format!("unexpected shape {s:?}")));
        }
        if skin_joints.len() > usize::from(u16::MAX) + 1 {
            return Err(bad(weights_key, "too many joints"));
        }
        // Build contiguous CSR (`skin_offsets` + `skin_entries`) in 2 passes with
        // zero per-vertex heap allocations, preserving ascending joint order per vertex.
        let mut counts = vec![0u32; nv];
        for row in w.chunks_exact(nv) {
            for (v, &weight) in row.iter().enumerate() {
                if weight != 0.0 {
                    counts[v] = counts[v]
                        .checked_add(1)
                        .ok_or_else(|| bad(weights_key, "skin weight count overflow"))?;
                }
            }
        }
        let mut skin_offsets = vec![0u32; nv + 1];
        let mut total_skin = 0u32;
        for v in 0..nv {
            skin_offsets[v] = total_skin;
            total_skin = total_skin
                .checked_add(counts[v])
                .ok_or_else(|| bad(weights_key, "skin weight table overflow"))?;
        }
        skin_offsets[nv] = total_skin;
        let mut cursor = skin_offsets[..nv].to_vec();
        let mut skin_entries = vec![(0u16, 0.0f32); total_skin as usize];
        for (j, row) in w.chunks_exact(nv).enumerate() {
            let j = u16::try_from(j).map_err(|_| bad(weights_key, "too many joints"))?;
            for (v, &weight) in row.iter().enumerate() {
                if weight != 0.0 {
                    let slot = cursor[v] as usize;
                    skin_entries[slot] = (j, weight);
                    cursor[v] += 1;
                }
            }
        }

        let identity_m3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let bone_key = "bone_aligned_template_joint_orientations";
        let bone_axes = if z.has(bone_key) {
            let (s, d) = z.floats(bone_key)?;
            if s != [nj, 3, 3] {
                return Err(bad(bone_key, format!("unexpected shape {s:?}")));
            }
            d.as_chunks::<3>().0.as_chunks::<3>().0.to_vec()
        } else {
            vec![identity_m3; nj]
        };
        let corr_key = "pose_correctives_regressor";
        let correctives = if z.has(corr_key) {
            let (s, d) = z.floats(corr_key)?;
            if s != [9 * nj, 3 * nv] {
                return Err(bad(corr_key, format!("unexpected shape {s:?}")));
            }
            d.chunks_exact(3 * nv)
                .map(SparseShape::from_dense)
                .collect()
        } else {
            Vec::new()
        };

        let to_u32 = |v: usize| u32::try_from(v).expect("vertex index");
        let triangles = index("triangles", nv)?
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| t.map(to_u32))
            .collect();
        let mirror = if z.has("mirror_indices") {
            let m = index("mirror_indices", nv)?;
            m.into_iter().map(to_u32).collect()
        } else {
            Vec::new()
        };
        let vertex_groups = if z.has("vertex_groups") {
            let (s, d) = z.floats("vertex_groups")?;
            if s.len() != 2 || s[1] != nv {
                return Err(bad("vertex_groups", format!("unexpected shape {s:?}")));
            }
            let names = names("vertex_group_names", s[0])?;
            let rows = d.chunks_exact(nv).map(<[f32]>::to_vec);
            names.into_iter().zip(rows).collect()
        } else {
            Vec::new()
        };

        Ok(Self {
            variant: text("variant")?,
            version: text("version")?,
            identity_names: names("identity_names", identity.len())?,
            expression_names: names("expression_names", expression.len())?,
            joint_names: names("joint_names", nj)?,
            bone_aligned: z.has("rotation_frame") && text("rotation_frame")? == "bone_aligned",
            template,
            template_joints,
            identity,
            joint_identity,
            expression,
            joint_parents,
            triangles,
            vertex_groups,
            mirror,
            skin_offsets,
            skin_entries,
            skin_joints,
            bone_axes,
            correctives,
        })
    }

    /// Per-vertex weights of a named part, such as `skin` or `left_eye`.
    #[must_use]
    pub fn group(&self, name: &str) -> Option<&[f32]> {
        let g = self.vertex_groups.iter().find(|(n, _)| n == name)?;
        Some(&g.1)
    }

    /// The unposed mesh. Short coefficient lists are filled with zeros.
    #[must_use]
    pub fn bind_pose(&self, identity: &[f32], expression: &[f32]) -> Vec<V3> {
        let mut v = self.template.clone();
        for (s, &w) in self.identity.iter().zip(identity) {
            s.add_into(&mut v, w);
        }
        for (s, &w) in self.expression.iter().zip(expression) {
            s.add_into(&mut v, w);
        }
        v
    }

    /// Joint positions of the unposed mesh.
    #[must_use]
    pub fn joints(&self, identity: &[f32]) -> Vec<V3> {
        let mut j = self.template_joints.clone();
        for (shape, &w) in self.joint_identity.iter().zip(identity) {
            for (o, d) in j.iter_mut().zip(shape) {
                for (o, d) in o.iter_mut().zip(d) {
                    *o += d * w;
                }
            }
        }
        j
    }

    /// Pre-applies static identity shapes and joints once for a character.
    #[must_use]
    pub fn bake_identity(&self, identity: &[f32]) -> BakedIdentity {
        let mut vertices = self.template.clone();
        for (s, &w) in self.identity.iter().zip(identity) {
            s.add_into(&mut vertices, w);
        }
        let joints = self.joints(identity);
        let joint_offsets = (0..joints.len())
            .map(|j| {
                if j == 0 {
                    [0.0; 3]
                } else {
                    sub(joints[j], joints[self.joint_parents[j]])
                }
            })
            .collect();
        BakedIdentity {
            vertices,
            joints,
            joint_offsets,
        }
    }

    /// Evaluates expression, pose correctives, and linear blend skinning from a
    /// pre-baked identity into reusable `scratch` buffers (zero heap allocations
    /// once `scratch` is sized for this model). Output is stored in `scratch.vertices`.
    ///
    /// # Errors
    /// Returns [`GnmError::Length`] if `baked` was produced for a model with a
    /// different vertex or joint count.
    pub fn evaluate_baked_into(
        &self,
        baked: &BakedIdentity,
        expression: &[f32],
        pose: &Pose,
        scratch: &mut GnmScratch,
    ) -> Result<(), GnmError> {
        if baked.vertices.len() != self.template.len() {
            return Err(GnmError::Length {
                what: "baked identity vertices",
                expected: self.template.len(),
                got: baked.vertices.len(),
            });
        }
        if baked.joints.len() != self.template_joints.len() {
            return Err(GnmError::Length {
                what: "baked identity joints",
                expected: self.template_joints.len(),
                got: baked.joints.len(),
            });
        }
        if baked.joint_offsets.len() != self.template_joints.len() {
            return Err(GnmError::Length {
                what: "baked identity joint offsets",
                expected: self.template_joints.len(),
                got: baked.joint_offsets.len(),
            });
        }
        scratch.vertices.clear();
        scratch.vertices.extend_from_slice(&baked.vertices);
        for (s, &w) in self.expression.iter().zip(expression) {
            s.add_into(&mut scratch.vertices, w);
        }
        self.apply_pose_and_skin_into(
            &baked.joints,
            Some(&baked.joint_offsets),
            pose,
            scratch,
        );
        Ok(())
    }

    /// Convenience wrapper over [`Self::evaluate_baked_into`] returning an owned vertex buffer.
    ///
    /// # Errors
    /// Returns [`GnmError::Length`] if `baked` was produced for a model with a
    /// different vertex or joint count.
    pub fn evaluate_baked(
        &self,
        baked: &BakedIdentity,
        expression: &[f32],
        pose: &Pose,
    ) -> Result<Vec<V3>, GnmError> {
        let mut scratch = GnmScratch::for_model(self);
        self.evaluate_baked_into(baked, expression, pose, &mut scratch)?;
        Ok(scratch.vertices)
    }

    /// Evaluates the full model (identity, expression, pose correctives, and linear
    /// blend skinning) into reusable `scratch` buffers with zero heap allocations
    /// once `scratch` is sized for this model. Output is stored in `scratch.vertices`.
    pub fn evaluate_into(
        &self,
        identity: &[f32],
        expression: &[f32],
        pose: &Pose,
        scratch: &mut GnmScratch,
    ) {
        scratch.vertices.clear();
        scratch.vertices.extend_from_slice(&self.template);
        for (s, &w) in self.identity.iter().zip(identity) {
            s.add_into(&mut scratch.vertices, w);
        }
        for (s, &w) in self.expression.iter().zip(expression) {
            s.add_into(&mut scratch.vertices, w);
        }

        scratch.joints.clear();
        scratch.joints.extend_from_slice(&self.template_joints);
        for (shape, &w) in self.joint_identity.iter().zip(identity) {
            if w == 0.0 {
                continue;
            }
            for (o, d) in scratch.joints.iter_mut().zip(shape) {
                o[0] += d[0] * w;
                o[1] += d[1] * w;
                o[2] += d[2] * w;
            }
        }

        // Split borrow: temporarily move `scratch.joints` out so we can pass `&[V3]`
        // alongside `&mut GnmScratch` with zero cloning or reallocation.
        let joints = std::mem::take(&mut scratch.joints);
        self.apply_pose_and_skin_into(&joints, None, pose, scratch);
        scratch.joints = joints;
    }

    fn apply_pose_and_skin_into(
        &self,
        joints: &[V3],
        joint_offsets: Option<&[V3]>,
        pose: &Pose,
        scratch: &mut GnmScratch,
    ) {
        let nj = joints.len();
        scratch.rot.clear();
        let copy_n = pose.rotations.len().min(nj);
        scratch.rot.extend_from_slice(&pose.rotations[..copy_n]);
        scratch.rot.resize(nj, [0.0; 3]);
        if self.bone_aligned {
            for (r, b) in scratch.rot.iter_mut().zip(&self.bone_axes) {
                *r = apply(b, *r);
            }
        }

        scratch.local.clear();
        scratch.local.extend(scratch.rot.iter().map(|&r| rotation(r)));

        for (j, rows) in self.correctives.chunks_exact(9).enumerate() {
            if scratch.rot[j] == [0.0; 3] {
                continue;
            }
            let loc = &scratch.local[j];
            for (k, row) in rows.iter().enumerate() {
                let rest = if k % 4 == 0 { 1.0 } else { 0.0 };
                let w = loc[k / 3][k % 3] - rest;
                if w != 0.0 {
                    row.add_into(&mut scratch.vertices, w);
                }
            }
        }

        // Forward kinematics: world rotation and world position per joint.
        scratch.world.clear();
        for j in 0..nj {
            let entry = if j == 0 {
                (scratch.local[0], add(joints[0], pose.translation))
            } else {
                let p = self.joint_parents[j];
                let offset = match joint_offsets {
                    Some(offs) => offs[j],
                    None => sub(joints[j], joints[p]),
                };
                let (r, t) = &scratch.world[p];
                (mul(r, &scratch.local[j]), add(apply(r, offset), *t))
            };
            scratch.world.push(entry);
        }

        // Bind-to-world transform per skin joint, twist helpers included.
        scratch.skin.clear();
        for s in &self.skin_joints {
            let (mut r, t) = scratch.world[s.control];
            if let Some((driver, fraction)) = s.twist {
                let axis = self.bone_axes[s.control].map(|row| row[2]);
                let own = if driver == s.control { 1.0 } else { 0.0 };
                let angle = (fraction - own) * twist_angle(scratch.rot[driver], axis);
                r = mul(&r, &rotation(axis.map(|a| a * angle)));
            }
            scratch.skin.push((r, sub(t, apply(&r, joints[s.control]))));
        }

        // Contiguous CSR linear blend skinning.
        let offsets = &self.skin_offsets;
        let entries = &self.skin_entries;
        let skin = &scratch.skin;
        for (vi, v) in scratch.vertices.iter_mut().enumerate() {
            let start = offsets[vi] as usize;
            let end = offsets[vi + 1] as usize;
            let vx = v[0];
            let vy = v[1];
            let vz = v[2];
            let mut ox = 0.0f32;
            let mut oy = 0.0f32;
            let mut oz = 0.0f32;
            for &(j, w) in &entries[start..end] {
                let (r, t) = &skin[usize::from(j)];
                let px = r[0][0] * vx + r[0][1] * vy + r[0][2] * vz + t[0];
                let py = r[1][0] * vx + r[1][1] * vy + r[1][2] * vz + t[1];
                let pz = r[2][0] * vx + r[2][1] * vy + r[2][2] * vz + t[2];
                ox += w * px;
                oy += w * py;
                oz += w * pz;
            }
            *v = [ox, oy, oz];
        }
    }

    /// The full model: shape, pose correctives and linear blend skinning.
    #[must_use]
    pub fn evaluate(&self, identity: &[f32], expression: &[f32], pose: &Pose) -> Vec<V3> {
        let mut scratch = GnmScratch::for_model(self);
        self.evaluate_into(identity, expression, pose, &mut scratch);
        scratch.vertices
    }
}

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn apply(m: &M3, v: V3) -> V3 {
    m.map(|row| dot(row, v))
}
fn mul(a: &M3, b: &M3) -> M3 {
    let col = |c: usize| [b[0][c], b[1][c], b[2][c]];
    a.map(|row| [dot(row, col(0)), dot(row, col(1)), dot(row, col(2))])
}

/// Rodrigues' formula (`axis_angle_to_rotation_matrix`).
#[inline]
fn rotation(r: V3) -> M3 {
    let sq = dot(r, r);
    if sq == 0.0 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let angle = sq.max(1e-8).sqrt();
    let [x, y, z] = r.map(|c| c / angle);
    let (s, c) = angle.sin_cos();
    let k: M3 = [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]];
    let kk = mul(&k, &k);
    let mut m = [[0.0; 3]; 3];
    for (i, row) in m.iter_mut().enumerate() {
        for (j, o) in row.iter_mut().enumerate() {
            let one = if i == j { 1.0 } else { 0.0 };
            *o = one + s * k[i][j] + (1.0 - c) * kk[i][j];
        }
    }
    m
}

/// Swing-twist angle of `r` about the unit `axis` (`twist_angles`).
fn twist_angle(r: V3, axis: V3) -> f32 {
    let h2 = 0.25 * dot(r, r);
    let (real, scale) = if h2 <= SMALL_HALF_ANGLE_SQ {
        (
            1.0 - h2 * (0.5 - h2 / 24.0),
            0.5 * (1.0 - h2 * (1.0 / 6.0 - h2 / 120.0)),
        )
    } else {
        let h = h2.sqrt();
        (h.cos(), 0.5 * h.sin() / h)
    };
    2.0 * (scale * dot(r, axis)).atan2(real)
}

#[cfg(test)]
mod bench_tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    fn synthetic_large_model(nv: usize, nj: usize, n_id: usize, n_expr: usize) -> GnmModel {
        let identity_m3: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let template: Vec<V3> = (0..nv)
            .map(|i| {
                let f = i as f32 * 0.001;
                [f.sin(), f.cos(), (f * 0.5).sin()]
            })
            .collect();
        let template_joints: Vec<V3> = (0..nj).map(|j| [0.0, j as f32 * 0.08, 0.0]).collect();
        let identity: Vec<SparseShape> = (0..n_id)
            .map(|c| {
                let index: Vec<u32> = (0..nv as u32).collect();
                let delta: Vec<V3> = (0..nv)
                    .map(|i| {
                        let s = ((c + 1) * 31 + i) as f32 * 1e-5;
                        [s.sin() * 0.01, s.cos() * 0.01, (s * 0.7).sin() * 0.01]
                    })
                    .collect();
                SparseShape { index, delta }
            })
            .collect();
        let joint_identity: Vec<Vec<V3>> = (0..n_id)
            .map(|c| {
                (0..nj)
                    .map(|j| [(c + j) as f32 * 1e-4, 0.0, 0.0])
                    .collect()
            })
            .collect();
        let expression: Vec<SparseShape> = (0..n_expr)
            .map(|c| {
                // Regional expression (~12% of vertices).
                let step = 8;
                let offset = c % step;
                let mut index = Vec::with_capacity(nv / step + 1);
                let mut delta = Vec::with_capacity(nv / step + 1);
                for i in (offset..nv).step_by(step) {
                    index.push(i as u32);
                    let s = ((c + 1) * 17 + i) as f32 * 1e-4;
                    delta.push([s.sin() * 0.005, s.cos() * 0.005, 0.002]);
                }
                SparseShape { index, delta }
            })
            .collect();
        let joint_parents: Vec<usize> = (0..nj).map(|j| j.saturating_sub(1)).collect();
        let skin_joints: Vec<SkinJoint> = (0..nj)
            .map(|control| SkinJoint {
                control,
                twist: None,
            })
            .collect();
        let mut skin_offsets = Vec::with_capacity(nv + 1);
        let mut skin_entries = Vec::with_capacity(nv * 3);
        for v in 0..nv {
            skin_offsets.push(skin_entries.len() as u32);
            let j0 = (v % nj) as u16;
            let j1 = ((v + 1) % nj) as u16;
            let j2 = ((v + 2) % nj) as u16;
            skin_entries.push((j0, 0.6));
            skin_entries.push((j1, 0.3));
            skin_entries.push((j2, 0.1));
        }
        skin_offsets.push(skin_entries.len() as u32);
        GnmModel {
            variant: "bench_body".into(),
            version: "1.0".into(),
            template,
            template_joints,
            identity,
            identity_names: (0..n_id).map(|i| format!("id_{i}")).collect(),
            joint_identity,
            expression,
            expression_names: (0..n_expr).map(|i| format!("ex_{i}")).collect(),
            joint_names: (0..nj).map(|i| format!("j_{i}")).collect(),
            joint_parents,
            triangles: Vec::new(),
            vertex_groups: Vec::new(),
            mirror: Vec::new(),
            skin_offsets,
            skin_entries,
            skin_joints,
            bone_axes: vec![identity_m3; nj],
            bone_aligned: false,
            correctives: Vec::new(),
        }
    }

    #[test]
    fn bench_gnm_frame_evaluate() {
        // Realistic GNM scale: 10,000 verts, 24 joints, 128 identity shapes, 32 expression shapes.
        let model = synthetic_large_model(10_000, 24, 128, 32);
        let id_w: Vec<f32> = (0..128).map(|i| (i as f32 * 0.13).sin() * 0.5).collect();
        let ex_w: Vec<f32> = (0..32)
            .map(|i| if i % 4 == 0 { 0.4 } else { 0.0 })
            .collect();
        let pose = Pose {
            rotations: (0..24)
                .map(|j| [0.05 * (j as f32).sin(), 0.03 * (j as f32).cos(), 0.02])
                .collect(),
            translation: [0.1, -0.05, 0.2],
        };

        let ref_out = model.evaluate(&id_w, &ex_w, &pose);
        let baked = model.bake_identity(&id_w);
        assert_eq!(baked.vertices().len(), model.template.len());
        assert_eq!(baked.joints().len(), model.template_joints.len());
        let mut scratch = GnmScratch::for_model(&model);
        model.evaluate_into(&id_w, &ex_w, &pose, &mut scratch);
        assert_eq!(scratch.vertices, ref_out, "evaluate_into must be bit-exact with evaluate");
        model
            .evaluate_baked_into(&baked, &ex_w, &pose, &mut scratch)
            .unwrap();
        assert_eq!(
            scratch.vertices, ref_out,
            "evaluate_baked_into must be bit-exact with evaluate"
        );

        // Mismatched BakedIdentity must return Err instead of panicking.
        let small_model = synthetic_large_model(16, 4, 2, 2);
        let small_baked = small_model.bake_identity(&[0.1, 0.2]);
        assert!(matches!(
            model.evaluate_baked_into(&small_baked, &ex_w, &pose, &mut scratch),
            Err(GnmError::Length { .. })
        ));
        assert!(matches!(
            model.evaluate_baked(&small_baked, &ex_w, &pose),
            Err(GnmError::Length { .. })
        ));

        const ITERS: usize = 30;
        let start_full = Instant::now();
        let mut checksum_full = 0.0f32;
        for _ in 0..ITERS {
            model.evaluate_into(&id_w, &ex_w, &pose, &mut scratch);
            checksum_full += scratch.vertices[0][0] + scratch.vertices[scratch.vertices.len() - 1][2];
            black_box(&scratch.vertices);
        }
        let us_full = start_full.elapsed().as_secs_f64() * 1e6 / (ITERS as f64);

        const BAKED_ITERS: usize = 300;
        let start_baked = Instant::now();
        let mut checksum_baked = 0.0f32;
        for _ in 0..BAKED_ITERS {
            model
                .evaluate_baked_into(&baked, &ex_w, &pose, &mut scratch)
                .unwrap();
            checksum_baked += scratch.vertices[0][0] + scratch.vertices[scratch.vertices.len() - 1][2];
            black_box(&scratch.vertices);
        }
        let us_baked = start_baked.elapsed().as_secs_f64() * 1e6 / (BAKED_ITERS as f64);
        eprintln!(
            "GNM_EVAL_BENCH_AFTER us_full_into={us_full:.1} us_baked_into={us_baked:.1} checksum_full={checksum_full:.6} checksum_baked={:.6}",
            checksum_baked * (ITERS as f32 / BAKED_ITERS as f32)
        );
    }
}
