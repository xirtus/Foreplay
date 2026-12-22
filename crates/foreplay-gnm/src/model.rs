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

    fn add_into(&self, out: &mut [V3], w: f32) {
        if w == 0.0 {
            return;
        }
        for (&i, d) in self.index.iter().zip(&self.delta) {
            for (o, d) in out[i as usize].iter_mut().zip(d) {
                *o += d * w;
            }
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
    /// Per vertex: skin joint and weight.
    skin: Vec<Vec<(u16, f32)>>,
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
        let mut skin = vec![Vec::new(); nv];
        for (j, row) in w.chunks_exact(nv).enumerate() {
            let j = u16::try_from(j).map_err(|_| bad(weights_key, "too many joints"))?;
            for (v, &w) in row.iter().enumerate() {
                if w != 0.0 {
                    skin[v].push((j, w));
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
            skin,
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

    /// The full model: shape, pose correctives and linear blend skinning.
    #[must_use]
    pub fn evaluate(&self, identity: &[f32], expression: &[f32], pose: &Pose) -> Vec<V3> {
        let mut verts = self.bind_pose(identity, expression);
        let joints = self.joints(identity);
        let nj = joints.len();
        let mut rot = pose.rotations.clone();
        rot.resize(nj, [0.0; 3]);
        if self.bone_aligned {
            for (r, b) in rot.iter_mut().zip(&self.bone_axes) {
                *r = apply(b, *r);
            }
        }
        let local: Vec<M3> = rot.iter().map(|r| rotation(*r)).collect();

        for (j, rows) in self.correctives.chunks_exact(9).enumerate() {
            for (k, row) in rows.iter().enumerate() {
                let rest = if k % 4 == 0 { 1.0 } else { 0.0 };
                row.add_into(&mut verts, local[j][k / 3][k % 3] - rest);
            }
        }

        // Forward kinematics: world rotation and world position per joint.
        let mut world: Vec<(M3, V3)> = Vec::with_capacity(nj);
        for j in 0..nj {
            world.push(if j == 0 {
                (local[0], add(joints[0], pose.translation))
            } else {
                let p = self.joint_parents[j];
                let offset = sub(joints[j], joints[p]);
                let (r, t) = &world[p];
                (mul(r, &local[j]), add(apply(r, offset), *t))
            });
        }
        // Bind-to-world transform per skin joint, twist helpers included.
        let skin: Vec<(M3, V3)> = self
            .skin_joints
            .iter()
            .map(|s| {
                let (mut r, t) = world[s.control];
                if let Some((driver, fraction)) = s.twist {
                    let axis = self.bone_axes[s.control].map(|row| row[2]);
                    let own = if driver == s.control { 1.0 } else { 0.0 };
                    let angle = (fraction - own) * twist_angle(rot[driver], axis);
                    r = mul(&r, &rotation(axis.map(|a| a * angle)));
                }
                (r, sub(t, apply(&r, joints[s.control])))
            })
            .collect();
        for (v, weights) in verts.iter_mut().zip(&self.skin) {
            let mut o = [0.0; 3];
            for &(j, w) in weights {
                let (r, t) = &skin[usize::from(j)];
                let p = add(apply(r, *v), *t);
                for (o, p) in o.iter_mut().zip(p) {
                    *o += w * p;
                }
            }
            *v = o;
        }
        verts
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
fn rotation(r: V3) -> M3 {
    let angle = dot(r, r).max(1e-8).sqrt();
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
