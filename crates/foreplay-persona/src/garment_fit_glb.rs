// SPDX-License-Identifier: MPL-2.0

//! Read per-vertex linear skinning operators from a source GLB (G1 input).
//!
//! The offline rest-space fit needs to know how a rest-space offset `Δ_i`
//! maps into each training pose. Under linear blend skinning that map is the
//! weighted 3×3 linear part of the joint palette, which depends only on the
//! skeleton animation and the vertex's skin influences:
//!
//! ```text
//! x_{p,i} = base_{p,i} + A_{p,i} · Δ_i
//! A_{p,i} = Σ_j w_{i,j} · linear3x3(world_p[joint_j] · inverseBind[j])
//! ```
//!
//! This module reads one skinned glTF mesh, resolves the node hierarchy and
//! one named animation, samples it at caller-supplied times, and returns the
//! per-vertex linear operator for each time. It is a small, deliberately
//! limited reader for authoring tools: linear/step interpolation, rotations
//! interpolated by slerp; no morph targets, no cubic splines, no external
//! buffers. It does not change the runtime skinning path.

use bevy_math::Vec3;

use crate::garment_fit::GarmentFitError;

type Mat4 = [[f64; 4]; 4];

/// Per-vertex linear skinning operators sampled at a list of times.
#[derive(Debug, Clone)]
pub struct GlbLinearSkinning {
    /// Rest positions of the selected mesh primitive in GLB space.
    pub source_positions: Vec<Vec3>,
    /// Triangle indices of the selected mesh primitive.
    pub triangles: Vec<[u32; 3]>,
    /// Requested sample times in seconds (same order as [`Self::linear_skinning`]).
    pub times_s: Vec<f32>,
    /// For each time, one row-major 3×3 linear operator per vertex.
    pub linear_skinning: Vec<Vec<[[f32; 3]; 3]>>,
    /// Number of joint influence sets read from the primitive.
    pub influence_sets: usize,
    /// Selected mesh name (from the glTF document).
    pub mesh_name: String,
    /// Selected skin joint count.
    pub joint_count: usize,
}

fn identity4() -> Mat4 {
    let mut m = [[0.0_f64; 4]; 4];
    m[0][0] = 1.0;
    m[1][1] = 1.0;
    m[2][2] = 1.0;
    m[3][3] = 1.0;
    m
}

fn mul4(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [[0.0_f64; 4]; 4];
    for row in 0..4 {
        for col in 0..4 {
            let mut sum = 0.0;
            for k in 0..4 {
                sum += a[row][k] * b[k][col];
            }
            out[row][col] = sum;
        }
    }
    out
}

fn quat_to_matrix(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [x, y, z, w] = q;
    let n = x * x + y * y + z * z + w * w;
    if !n.is_finite() || n <= 1e-24 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let s = 2.0 / n;
    let (xx, yy, zz) = (x * x * s, y * y * s, z * z * s);
    let (xy, xz, yz) = (x * y * s, x * z * s, y * z * s);
    let (wx, wy, wz) = (w * x * s, w * y * s, w * z * s);
    [
        [1.0 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1.0 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1.0 - (xx + yy)],
    ]
}

fn trs(translation: [f64; 3], rotation: [f64; 4], scale: [f64; 3]) -> Mat4 {
    let r = quat_to_matrix(rotation);
    let mut m = identity4();
    for row in 0..3 {
        for col in 0..3 {
            m[row][col] = r[row][col] * scale[col];
        }
        m[row][3] = translation[row];
    }
    m
}

fn quat_normalize(q: [f64; 4]) -> [f64; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n > 1e-20 {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

fn quat_slerp(a: [f64; 4], b: [f64; 4], t: f64) -> [f64; 4] {
    let a = quat_normalize(a);
    let mut b = quat_normalize(b);
    let mut dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if dot < 0.0 {
        dot = -dot;
        b = [-b[0], -b[1], -b[2], -b[3]];
    }
    if dot > 0.9995 {
        return quat_normalize([
            a[0] + t * (b[0] - a[0]),
            a[1] + t * (b[1] - a[1]),
            a[2] + t * (b[2] - a[2]),
            a[3] + t * (b[3] - a[3]),
        ]);
    }
    let theta = dot.clamp(-1.0, 1.0).acos();
    let sin_theta = theta.sin();
    if sin_theta.abs() < 1e-12 {
        return a;
    }
    let wa = ((1.0 - t) * theta).sin() / sin_theta;
    let wb = (t * theta).sin() / sin_theta;
    [
        wa * a[0] + wb * b[0],
        wa * a[1] + wb * b[1],
        wa * a[2] + wb * b[2],
        wa * a[3] + wb * b[3],
    ]
}

fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        a[2] + t * (b[2] - a[2]),
    ]
}

fn column_major_to_row_major(m: [[f32; 4]; 4]) -> Mat4 {
    let mut out = [[0.0_f64; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            out[row][col] = m[col][row] as f64;
        }
    }
    out
}

#[derive(Clone, Copy)]
enum TrackProperty {
    Translation,
    Rotation,
    Scale,
}

#[derive(Clone)]
enum TrackValues {
    Translation(Vec<[f64; 3]>),
    Rotation(Vec<[f64; 4]>),
    Scale(Vec<[f64; 3]>),
}

#[derive(Clone)]
struct Track {
    target: usize,
    property: TrackProperty,
    times: Vec<f32>,
    values: TrackValues,
    step: bool,
}

fn segment(times: &[f32], time: f32) -> (usize, usize, f64) {
    let right = times.partition_point(|key| *key <= time);
    if right == 0 {
        return (0, 0, 0.0);
    }
    let left = right - 1;
    if right == times.len() {
        return (left, left, 0.0);
    }
    (
        left,
        right,
        ((time - times[left]) / (times[right] - times[left])) as f64,
    )
}

/// Read the selected mesh's rest positions/triangles and its linear skinning
/// operator at each requested time.
///
/// `mesh_name_contains` is a case-sensitive substring match on the glTF
/// mesh name (for Tina's top use `"tt101"`). `clip_name` must match exactly
/// one animation. Only `.glb`/embedded buffers are supported.
///
/// # Errors
/// Returns [`GarmentFitError::Glb`] with a message if the mesh, skin,
/// animation, attributes or interpolation mode are unsupported or absent.
pub fn read_glb_linear_skinning(
    glb: &[u8],
    mesh_name_contains: &str,
    clip_name: &str,
    times_s: &[f32],
) -> Result<GlbLinearSkinning, GarmentFitError> {
    let gltf = crate::gltf_checked::parse_gltf_from_slice_checked(glb)
        .map_err(|error| GarmentFitError::Glb(format!("parse GLB: {error}")))?;
    let document = gltf.document;
    let blob = gltf
        .blob
        .ok_or_else(|| GarmentFitError::Glb("GLB has no binary chunk".to_owned()))?;

    let mut buffers = Vec::with_capacity(document.buffers().len());
    for buffer in document.buffers() {
        match buffer.source() {
            gltf::buffer::Source::Bin => buffers.push(blob.clone()),
            gltf::buffer::Source::Uri(uri) => {
                return Err(GarmentFitError::Glb(format!(
                    "external buffer URI is not supported: {uri}"
                )));
            }
        }
    }
    let get_buffer_data = |buffer: gltf::Buffer<'_>| -> Option<&[u8]> {
        buffers.get(buffer.index()).map(Vec::as_slice)
    };

    // ---- node hierarchy and base local transforms -------------------------
    let node_count = document.nodes().len();
    let mut parent = vec![None::<usize>; node_count];
    for node in document.nodes() {
        let parent_index = node.index();
        for child in node.children() {
            if child.index() < node_count {
                parent[child.index()] = Some(parent_index);
            }
        }
    }
    type LocalTrs = ([f64; 3], [f64; 4], [f64; 3]);
    let mut base_trs: Vec<LocalTrs> = Vec::with_capacity(node_count);
    for node in document.nodes() {
        let (t, q, s) = node.transform().decomposed();
        base_trs.push((
            [t[0] as f64, t[1] as f64, t[2] as f64],
            [q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64],
            [s[0] as f64, s[1] as f64, s[2] as f64],
        ));
    }

    // ---- animation tracks ---------------------------------------------------
    let mut animations = document
        .animations()
        .filter(|a| a.name() == Some(clip_name));
    let animation = animations
        .next()
        .ok_or_else(|| GarmentFitError::Glb(format!("animation '{clip_name}' not found")))?;
    if animations.next().is_some() {
        return Err(GarmentFitError::Glb(format!(
            "animation '{clip_name}' appears more than once"
        )));
    }
    let mut tracks = Vec::new();
    for channel in animation.channels() {
        let target = channel.target().node().index();
        let property = match channel.target().property() {
            gltf::animation::Property::Translation => TrackProperty::Translation,
            gltf::animation::Property::Rotation => TrackProperty::Rotation,
            gltf::animation::Property::Scale => TrackProperty::Scale,
            gltf::animation::Property::MorphTargetWeights => {
                return Err(GarmentFitError::Glb(
                    "morph-target animation is not supported".to_owned(),
                ));
            }
        };
        let step = match channel.sampler().interpolation() {
            gltf::animation::Interpolation::Linear => false,
            gltf::animation::Interpolation::Step => true,
            gltf::animation::Interpolation::CubicSpline => {
                return Err(GarmentFitError::Glb(
                    "cubic-spline interpolation is not supported".to_owned(),
                ));
            }
        };
        let reader = channel.reader(get_buffer_data);
        let times: Vec<f32> = reader
            .read_inputs()
            .ok_or_else(|| GarmentFitError::Glb("channel has no input times".to_owned()))?
            .collect();
        if times.is_empty() {
            return Err(GarmentFitError::Glb("channel has no keyframes".to_owned()));
        }
        let outputs = reader
            .read_outputs()
            .ok_or_else(|| GarmentFitError::Glb("channel has no output values".to_owned()))?;
        let values = match outputs {
            gltf::animation::util::ReadOutputs::Translations(iter) => TrackValues::Translation(
                iter.map(|v| [v[0] as f64, v[1] as f64, v[2] as f64])
                    .collect(),
            ),
            gltf::animation::util::ReadOutputs::Rotations(iter) => TrackValues::Rotation(
                iter.into_f32()
                    .map(|v| [v[0] as f64, v[1] as f64, v[2] as f64, v[3] as f64])
                    .collect(),
            ),
            gltf::animation::util::ReadOutputs::Scales(iter) => TrackValues::Scale(
                iter.map(|v| [v[0] as f64, v[1] as f64, v[2] as f64])
                    .collect(),
            ),
            gltf::animation::util::ReadOutputs::MorphTargetWeights(_) => {
                return Err(GarmentFitError::Glb(
                    "morph-target weights are not supported".to_owned(),
                ));
            }
        };
        tracks.push(Track {
            target,
            property,
            times,
            values,
            step,
        });
    }

    // ---- mesh + skin -------------------------------------------------------
    let mut meshes = document.meshes().filter(|m| {
        m.name()
            .is_some_and(|name| name.contains(mesh_name_contains))
    });
    let mesh = meshes.next().ok_or_else(|| {
        GarmentFitError::Glb(format!("no mesh name contains '{mesh_name_contains}'"))
    })?;
    let mesh_index = mesh.index();
    let mesh_name = mesh.name().unwrap_or_default().to_owned();
    let mut primitives = mesh.primitives();
    let primitive = primitives
        .next()
        .ok_or_else(|| GarmentFitError::Glb("selected mesh has no primitive".to_owned()))?;
    if primitives.next().is_some() {
        return Err(GarmentFitError::Glb(
            "selected mesh has multiple primitives".to_owned(),
        ));
    }
    if primitive.mode() != gltf::mesh::Mode::Triangles {
        return Err(GarmentFitError::Glb(
            "selected primitive is not a triangle list".to_owned(),
        ));
    }
    let reader = primitive.reader(get_buffer_data);
    let source_positions: Vec<Vec3> = reader
        .read_positions()
        .ok_or_else(|| GarmentFitError::Glb("primitive has no POSITION".to_owned()))?
        .map(|v| Vec3::new(v[0], v[1], v[2]))
        .collect();
    let indices: Vec<u32> = reader
        .read_indices()
        .ok_or_else(|| GarmentFitError::Glb("primitive has no indices".to_owned()))?
        .into_u32()
        .collect();
    if !indices.len().is_multiple_of(3) {
        return Err(GarmentFitError::Glb(
            "triangle index count is not divisible by three".to_owned(),
        ));
    }
    let triangles: Vec<[u32; 3]> = indices
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();

    // Influence sets, all that the primitive exposes.
    let mut joint_sets: Vec<Vec<u16>> = Vec::new();
    let mut weight_sets: Vec<Vec<f32>> = Vec::new();
    for set in 0..8_u32 {
        let Some(joints) = reader.read_joints(set) else {
            break;
        };
        let Some(weights) = reader.read_weights(set) else {
            return Err(GarmentFitError::Glb(format!(
                "JOINTS_{set} present without WEIGHTS_{set}"
            )));
        };
        let j: Vec<[u16; 4]> = joints.into_u16().collect();
        let w: Vec<[f32; 4]> = weights.into_f32().collect();
        if j.len() != source_positions.len() || w.len() != source_positions.len() {
            return Err(GarmentFitError::Glb(format!(
                "influence set {set} length mismatch"
            )));
        }
        joint_sets.push(j.into_iter().flatten().collect());
        weight_sets.push(w.into_iter().flatten().collect());
    }
    let influence_sets = joint_sets.len();
    if influence_sets == 0 {
        return Err(GarmentFitError::Glb(
            "selected mesh has no JOINTS/WEIGHTS attributes".to_owned(),
        ));
    }

    let node = document
        .nodes()
        .find(|n| n.mesh().map(|m| m.index()) == Some(mesh_index) && n.skin().is_some())
        .ok_or_else(|| {
            GarmentFitError::Glb("no node references this mesh with a skin".to_owned())
        })?;
    let skin = node
        .skin()
        .ok_or_else(|| GarmentFitError::Glb("mesh node has no skin".to_owned()))?;
    let joint_nodes: Vec<usize> = skin.joints().map(|n| n.index()).collect();
    let inverse_binds: Vec<Mat4> = skin
        .reader(get_buffer_data)
        .read_inverse_bind_matrices()
        .ok_or_else(|| GarmentFitError::Glb("skin has no inverse bind matrices".to_owned()))?
        .map(column_major_to_row_major)
        .collect();
    if joint_nodes.len() != inverse_binds.len() {
        return Err(GarmentFitError::Glb(
            "skin joint count differs from inverse bind matrix count".to_owned(),
        ));
    }
    let joint_count = joint_nodes.len();

    let mut linear_skinning = Vec::with_capacity(times_s.len());
    for &time in times_s {
        let mut locals: Vec<Mat4> = base_trs.iter().map(|&(t, q, s)| trs(t, q, s)).collect();
        // Apply animation channels.
        let mut animated: Vec<Option<LocalTrs>> = vec![None; node_count];
        for track in &tracks {
            let (left, right, fraction) = segment(&track.times, time);
            let fraction = if track.step { 0.0 } else { fraction };
            match (&track.values, track.property) {
                (TrackValues::Translation(values), TrackProperty::Translation) => {
                    let entry = animated[track.target].get_or_insert(base_trs[track.target]);
                    entry.0 = lerp3(values[left], values[right], fraction);
                }
                (TrackValues::Rotation(values), TrackProperty::Rotation) => {
                    let entry = animated[track.target].get_or_insert(base_trs[track.target]);
                    entry.1 = quat_slerp(values[left], values[right], fraction);
                }
                (TrackValues::Scale(values), TrackProperty::Scale) => {
                    let entry = animated[track.target].get_or_insert(base_trs[track.target]);
                    entry.2 = lerp3(values[left], values[right], fraction);
                }
                _ => {
                    return Err(GarmentFitError::Glb(
                        "track property/value pair mismatch".to_owned(),
                    ));
                }
            }
        }
        for (index, animated_trs) in animated.into_iter().enumerate() {
            if let Some((t, q, s)) = animated_trs {
                locals[index] = trs(t, q, s);
            }
        }

        // Resolve world matrices with memoisation along parent chains.
        let mut cache: Vec<Option<Mat4>> = vec![None; node_count];
        fn resolve(
            index: usize,
            parent: &[Option<usize>],
            locals: &[Mat4],
            cache: &mut [Option<Mat4>],
        ) -> Mat4 {
            if let Some(m) = cache[index] {
                return m;
            }
            let world = match parent[index] {
                Some(p) => mul4(&resolve(p, parent, locals, cache), &locals[index]),
                None => locals[index],
            };
            cache[index] = Some(world);
            world
        }
        for index in 0..node_count {
            resolve(index, &parent, &locals, &mut cache);
        }
        let world: Vec<Mat4> = cache
            .into_iter()
            .map(|m| m.unwrap_or_else(identity4))
            .collect();

        // Palette: world[joint] * inverse_bind.
        let palette: Vec<Mat4> = (0..joint_count)
            .map(|j| mul4(&world[joint_nodes[j]], &inverse_binds[j]))
            .collect();

        let vertex_count = source_positions.len();
        let mut matrices = Vec::with_capacity(vertex_count);
        for vertex in 0..vertex_count {
            let mut a = [[0.0_f64; 3]; 3];
            for set in 0..influence_sets {
                for component in 0..4 {
                    let joint = joint_sets[set][vertex * 4 + component] as usize;
                    let weight = weight_sets[set][vertex * 4 + component] as f64;
                    if weight == 0.0 {
                        continue;
                    }
                    if joint >= joint_count {
                        return Err(GarmentFitError::Glb(format!(
                            "joint index {joint} out of range for vertex {vertex}"
                        )));
                    }
                    let m = &palette[joint];
                    for row in 0..3 {
                        for col in 0..3 {
                            a[row][col] += weight * m[row][col];
                        }
                    }
                }
            }
            matrices.push([
                [a[0][0] as f32, a[0][1] as f32, a[0][2] as f32],
                [a[1][0] as f32, a[1][1] as f32, a[1][2] as f32],
                [a[2][0] as f32, a[2][1] as f32, a[2][2] as f32],
            ]);
        }
        linear_skinning.push(matrices);
    }

    Ok(GlbLinearSkinning {
        source_positions,
        triangles,
        times_s: times_s.to_vec(),
        linear_skinning,
        influence_sets,
        mesh_name,
        joint_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quaternion_slerp_matches_rotation_matrix() {
        let a = quat_normalize([0.0, 0.0, 0.0, 1.0]);
        let b = quat_normalize([
            0.0,
            0.0,
            std::f64::consts::FRAC_1_SQRT_2,
            std::f64::consts::FRAC_1_SQRT_2,
        ]);
        let h = quat_slerp(a, b, 0.5);
        let m = quat_to_matrix(h);
        // Halfway from identity to a +90° z rotation is a +45° z rotation.
        assert!((m[0][0] - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert!((m[0][1] + std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    }

    #[test]
    fn trs_composes_translation_rotation_scale_in_order() {
        let t = [1.0, 2.0, 3.0];
        let q = quat_normalize([
            0.0,
            0.0,
            std::f64::consts::FRAC_1_SQRT_2,
            std::f64::consts::FRAC_1_SQRT_2,
        ]);
        let s = [2.0, 3.0, 4.0];
        let m = trs(t, q, s);
        // Point (1, 0, 0): scale -> (2,0,0), rotate z+90 -> (0,2,0), translate -> (1,4,3).
        let x = m[0][0] * 1.0 + m[0][1] * 0.0 + m[0][2] * 0.0 + m[0][3];
        let y = m[1][0] * 1.0 + m[1][1] * 0.0 + m[1][2] * 0.0 + m[1][3];
        let z = m[2][0] * 1.0 + m[2][1] * 0.0 + m[2][2] * 0.0 + m[2][3];
        assert!((x - 1.0).abs() < 1e-5);
        assert!((y - 4.0).abs() < 1e-5);
        assert!((z - 3.0).abs() < 1e-5);
    }
}
