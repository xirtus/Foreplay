// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use bevy_math::{Mat4, Quat, Vec3};
use serde_json::{Value, json};

use crate::dna_v28::{DnaV28Document, DnaV28MeshGeometry};
use crate::dna_v28_skin::neutral_world_matrices;

use super::{DccError, PreviewGlb};

const POSE_CLIP: &str = "Persona forearm check";
pub(super) const NECK_CLIP: &str = "Persona neck check";

pub(super) struct PreviewRig {
    part: &'static str,
    joints: Vec<PreviewJoint>,
    bind_joint: Option<u16>,
}

struct PreviewJoint {
    name: String,
    parent: Option<usize>,
    translation: Vec3,
    rotation: Quat,
    inverse_bind: Mat4,
}

pub(super) struct RigNodes {
    root: usize,
    joint_nodes: Vec<usize>,
}

impl PreviewRig {
    pub(super) fn new(part: &'static str, document: &DnaV28Document) -> Result<Self, DccError> {
        let definition = &document.definition;
        let joint_count = definition.joint_names.len();
        if joint_count == 0 || joint_count > usize::from(u16::MAX) {
            return Err(DccError::Joint {
                part,
                joint: format!("invalid joint count {joint_count}"),
            });
        }
        let x = if document.descriptor.coordinate_system.x == 0 {
            -1.0
        } else {
            1.0
        };
        let meters = if document.descriptor.translation_unit == 0 {
            0.01
        } else {
            1.0
        };
        let basis = Mat4::from_scale(Vec3::new(x, 1.0, 1.0) * meters);
        let native = basis.inverse();
        let worlds = neutral_world_matrices(document)?
            .iter()
            // The DNA helper flattens by row. Mat4's constructor takes columns.
            .map(|world| basis * Mat4::from_cols_array(world).transpose() * native)
            .collect::<Vec<_>>();
        let mut joints: Vec<PreviewJoint> = Vec::with_capacity(joint_count);
        for (index, name) in definition.joint_names.iter().enumerate() {
            let invalid = || DccError::Joint {
                part,
                joint: name.clone(),
            };
            let source_parent = usize::from(definition.joint_hierarchy[index]);
            let parent = (source_parent < index).then_some(source_parent);
            let world = worlds[index];
            if !world.is_finite() || world.determinant().abs() < 1.0e-6 {
                return Err(invalid());
            }
            let local = parent.map_or(world, |parent| joints[parent].inverse_bind * world);
            let (scale, rotation, translation) = local.to_scale_rotation_translation();
            if !scale.abs_diff_eq(Vec3::ONE, 1.0e-3) || !rotation.is_finite() {
                return Err(invalid());
            }
            joints.push(PreviewJoint {
                name: name.clone(),
                parent,
                translation,
                rotation: rotation.normalize(),
                inverse_bind: world.inverse(),
            });
        }
        Ok(Self {
            part,
            joints,
            bind_joint: None,
        })
    }

    fn static_bind_joint(&mut self) -> u16 {
        // Preserve vertices that DNA leaves in bind space. glTF expects
        // normalized weights even for these vertices.
        *self.bind_joint.get_or_insert_with(|| {
            let index = self.joints.len() as u16;
            self.joints.push(PreviewJoint {
                name: "Persona static bind".into(),
                parent: None,
                translation: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                inverse_bind: Mat4::IDENTITY,
            });
            index
        })
    }

    pub(super) fn add_attributes(
        &mut self,
        builder: &mut PreviewGlb,
        attributes: &mut Value,
        mesh: &DnaV28MeshGeometry,
        name: &str,
    ) -> Result<(), DccError> {
        let invalid = || DccError::Mesh(format!("{name}: invalid skin influences"));
        let joint_count = self.bind_joint.map_or(self.joints.len(), usize::from);
        let mut weights_by_position = Vec::with_capacity(mesh.positions.len());
        for position in 0..mesh.positions.len() {
            let mut influences: Vec<(u16, f32)> = Vec::new();
            if let Some(weights) = mesh.skin_weights.get(position) {
                if weights.weights.len() != weights.joint_indices.len() {
                    return Err(invalid());
                }
                for (&joint, &weight) in weights.joint_indices.iter().zip(&weights.weights) {
                    if !weight.is_finite() || weight < 0.0 || usize::from(joint) >= joint_count {
                        return Err(invalid());
                    }
                    if weight > 0.0 {
                        if let Some((_, existing)) =
                            influences.iter_mut().find(|(j, _)| *j == joint)
                        {
                            *existing += weight;
                        } else {
                            influences.push((joint, weight));
                        }
                    }
                }
            }
            if influences.is_empty() {
                influences.push((self.static_bind_joint(), 1.0));
            } else {
                let total = influences.iter().map(|(_, weight)| *weight).sum::<f32>();
                if !total.is_finite() {
                    return Err(invalid());
                }
                for (_, weight) in &mut influences {
                    *weight /= total;
                }
            }
            weights_by_position.push(influences);
        }
        let max_influences = weights_by_position.iter().map(Vec::len).max().unwrap_or(0);
        for (set, start) in (0..max_influences).step_by(4).enumerate() {
            let mut joints = Vec::with_capacity(mesh.vertex_layouts.len());
            let mut weights = Vec::with_capacity(mesh.vertex_layouts.len());
            for layout in &mesh.vertex_layouts {
                let influences = &weights_by_position[layout.position_index as usize];
                let mut vertex_joints = [0; 4];
                let mut vertex_weights = [0.0; 4];
                for (slot, &(joint, weight)) in influences.iter().skip(start).take(4).enumerate() {
                    vertex_joints[slot] = joint;
                    vertex_weights[slot] = weight;
                }
                joints.push(vertex_joints);
                weights.push(vertex_weights);
            }
            let bytes = joints
                .iter()
                .flatten()
                .flat_map(|joint| joint.to_le_bytes())
                .collect::<Vec<_>>();
            let view = builder.view(&bytes)?;
            attributes[format!("JOINTS_{set}")] = json!(builder.accessors.len());
            builder.accessors.push(
                json!({"bufferView":view,"componentType":5123,"count":joints.len(),"type":"VEC4"}),
            );
            attributes[format!("WEIGHTS_{set}")] = json!(builder.float_accessor(&weights, false)?);
        }
        Ok(())
    }

    /// Only reuse the source bones when the corresponding bind and parent
    /// relationships agree. A name match alone is common in a mismatched pair
    /// of reference-character assets and does not establish an authored attachment.
    pub(super) fn shared_binds(&self, body: &Self) -> Option<Vec<Option<usize>>> {
        let mut matches = Vec::with_capacity(self.joints.len());
        for joint in &self.joints {
            let mut candidates = body
                .joints
                .iter()
                .enumerate()
                .filter(|(_, b)| b.name == joint.name);
            let Some((index, body_joint)) = candidates.next() else {
                matches.push(None);
                continue;
            };
            if candidates.next().is_some()
                || !body_joint
                    .inverse_bind
                    .abs_diff_eq(joint.inverse_bind, 2.0e-5)
                || joint.parent.is_some_and(|parent| {
                    matches[parent].is_none() || matches[parent] != body_joint.parent
                })
            {
                return None;
            }
            matches.push(Some(index));
        }
        for name in ["spine_04", "spine_05", "neck_01", "neck_02", "head"] {
            if !self
                .joints
                .iter()
                .zip(&matches)
                .any(|(joint, bind)| joint.name == name && bind.is_some())
            {
                return None;
            }
        }
        Some(matches)
    }

    pub(super) fn append(
        &self,
        builder: &mut PreviewGlb,
        nodes: &mut Vec<Value>,
        scene_nodes: &mut Vec<usize>,
        shared: Option<(&RigNodes, &[Option<usize>])>,
    ) -> Result<(RigNodes, Value), DccError> {
        let root = if let Some((body, _)) = shared {
            body.root
        } else {
            let root = nodes.len();
            nodes.push(json!({"name":format!("MetaHuman {} Rig", self.part)}));
            scene_nodes.push(root);
            root
        };
        let mut joint_nodes = Vec::with_capacity(self.joints.len());
        let mut matrices = Vec::with_capacity(self.joints.len());
        for (index, joint) in self.joints.iter().enumerate() {
            matrices.push(joint.inverse_bind.to_cols_array());
            if let Some((body, matches)) = shared
                && let Some(body_joint) = matches[index]
            {
                joint_nodes.push(body.joint_nodes[body_joint]);
                continue;
            }
            let node = nodes.len();
            let parent = joint.parent.map_or(root, |parent| joint_nodes[parent]);
            joint_nodes.push(node);
            nodes.push(json!({
                "name": joint.name,
                "translation": joint.translation.to_array(),
                "rotation": joint.rotation.to_array(),
            }));
            let children = &mut nodes[parent]["children"];
            if children.is_null() {
                *children = json!([]);
            }
            children
                .as_array_mut()
                .expect("joint children is an array")
                .push(json!(node));
        }
        let binds = builder.float_accessor(&matrices, false)?;
        let skin = json!({
            "name":self.part,
            "skeleton":root,
            "joints":joint_nodes,
            "inverseBindMatrices":binds,
        });
        Ok((RigNodes { root, joint_nodes }, skin))
    }

    fn forearm(&self) -> Option<usize> {
        if self.part == "Body" {
            self.joints
                .iter()
                .position(|joint| joint.name == "lowerarm_l")
        } else {
            None
        }
    }

    pub(super) fn pose_clip_name(&self) -> Option<&'static str> {
        self.forearm().map(|_| POSE_CLIP)
    }

    pub(super) fn animation(
        &self,
        builder: &mut PreviewGlb,
        nodes: &RigNodes,
        neck_shared: bool,
    ) -> Result<Vec<Value>, DccError> {
        let mut clips = Vec::new();
        if let Some(arm) = self.forearm() {
            let bend = Quat::from_rotation_z(35_f32.to_radians());
            clips.push(self.rotation_clip(builder, nodes, arm, bend, POSE_CLIP)?);
        }
        if neck_shared
            && let Some(neck) = self.joints.iter().position(|joint| joint.name == "neck_01")
        {
            let bend = Quat::from_rotation_x(15_f32.to_radians());
            clips.push(self.rotation_clip(builder, nodes, neck, bend, NECK_CLIP)?);
        }
        Ok(clips)
    }

    fn rotation_clip(
        &self,
        builder: &mut PreviewGlb,
        nodes: &RigNodes,
        joint: usize,
        offset: Quat,
        name: &'static str,
    ) -> Result<Value, DccError> {
        let rest = self.joints[joint].rotation;
        let bend = (rest * offset).normalize();
        let time = builder.float_accessor(&[[0.0], [0.6], [1.2]], true)?;
        let rotation =
            builder.float_accessor(&[rest.to_array(), bend.to_array(), rest.to_array()], false)?;
        Ok(json!({
            "name":name,
            "samplers":[{"input":time,"output":rotation,"interpolation":"LINEAR"}],
            "channels":[{"sampler":0,"target":{"node":nodes.joint_nodes[joint],"path":"rotation"}}],
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spine_rig(part: &'static str, with_body_root: bool) -> PreviewRig {
        let mut names = vec!["spine_04", "spine_05", "neck_01", "neck_02", "head"];
        if with_body_root {
            names.insert(0, "spine_03");
        }
        let joints = names
            .into_iter()
            .enumerate()
            .map(|(index, name)| PreviewJoint {
                name: name.into(),
                parent: index.checked_sub(1),
                translation: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                inverse_bind: Mat4::IDENTITY,
            })
            .collect();
        PreviewRig {
            part,
            joints,
            bind_joint: None,
        }
    }

    #[test]
    fn shared_neck_uses_the_body_chain_only_when_binds_and_parentage_match() {
        let head = spine_rig("Head", false);
        let mut body = spine_rig("Body", true);
        assert_eq!(
            head.shared_binds(&body).unwrap(),
            (1..6).map(Some).collect::<Vec<_>>()
        );
        body.joints[3].inverse_bind = Mat4::from_translation(Vec3::Y * 0.1);
        assert!(head.shared_binds(&body).is_none());
        body.joints[3].inverse_bind = Mat4::IDENTITY;
        body.joints[3].parent = Some(1);
        assert!(head.shared_binds(&body).is_none());
    }
}
