// SPDX-License-Identifier: MPL-2.0
//! KineFX / APEX Rigs-as-Geometry (`foreplay-polyamour::kinefx`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Represents skeletal rigs directly inside GA4 [`GeoDetail`] (`Point` joints with `@P`,
//! `i@parent`, `s@name`, `4@rest_transform`, `f@bone_radius`; `Primitive` polyline bones),
//! enabling any `AttrWrangle` or `SopDag` node to procedurally mirror, scale, or deform rigs,
//! auto-compute heat-diffusion skinning weights via [`crate::sculpt_rig::compute_heat_bone_weights`],
//! and emit [`PackedCharacterFolder`]s.

use crate::geo_detail::{
    AttrColumn, AttrDomain, AttrInterpRule, AttrType, GeoDetail, PackedGeoKind, PackedGeoPayload,
};
use crate::sculpt_rig::{RigBoneSegment, SkinVertexInfluence, compute_heat_bone_weights};
use bevy_math::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;
use thiserror::Error;

/// Errors returned by KineFX rig-as-geometry operations.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum KineFxError {
    #[error("skeleton GeoDetail missing required point attribute '{0}'")]
    MissingAttribute(String),
    #[error("invalid parent index {parent} for joint {joint}")]
    InvalidParent { joint: usize, parent: i32 },
}

/// A single joint in a KineFX skeleton definition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KineJoint {
    pub name: String,
    pub parent: i32,
    pub position: [f32; 3],
    pub rest_transform: [f32; 16],
    pub bone_radius: f32,
}

impl KineJoint {
    pub fn new(name: impl Into<String>, parent: i32, position: Vec3, bone_radius: f32) -> Self {
        let rest = Mat4::from_translation(position).to_cols_array();
        Self {
            name: name.into(),
            parent,
            position: position.to_array(),
            rest_transform: rest,
            bone_radius: bone_radius.max(0.05),
        }
    }
}

/// Converts a slice of [`KineJoint`]s into a [`GeoDetail`] rig-as-geometry representation:
/// - `Point` attributes: `P` (`Vec3`), `parent` (`I32`), `name` (`InternedStr`),
///   `rest_transform` (`Mat4`), `bone_radius` (`F32`).
/// - `Primitive` polylines: `[parent_pt, child_pt]` for every joint with `parent >= 0`.
pub fn skeleton_to_geo(joints: &[KineJoint]) -> GeoDetail {
    let mut geo = GeoDetail::new();
    geo.ensure_attr(
        AttrDomain::Point,
        "parent",
        AttrType::I32,
        AttrInterpRule::CopyParent,
    );
    geo.ensure_attr(
        AttrDomain::Point,
        "name",
        AttrType::InternedStr,
        AttrInterpRule::CopyParent,
    );
    geo.ensure_attr(
        AttrDomain::Point,
        "rest_transform",
        AttrType::Mat4,
        AttrInterpRule::Lerp,
    );
    geo.ensure_attr(
        AttrDomain::Point,
        "bone_radius",
        AttrType::F32,
        AttrInterpRule::Lerp,
    );

    for j in joints {
        let pt = geo.add_point(Vec3::from_array(j.position)) as usize;
        let name_id = geo.interner.intern(&j.name);
        if let Some(AttrColumn::I32(c)) = geo.point_attrs.get_mut("parent") {
            c.set(pt, j.parent);
        }
        if let Some(AttrColumn::InternedStr(c)) = geo.point_attrs.get_mut("name") {
            c.set(pt, name_id);
        }
        if let Some(AttrColumn::Mat4(c)) = geo.point_attrs.get_mut("rest_transform") {
            c.set(pt, j.rest_transform);
        }
        if let Some(AttrColumn::F32(c)) = geo.point_attrs.get_mut("bone_radius") {
            c.set(pt, j.bone_radius);
        }
    }

    for (idx, j) in joints.iter().enumerate() {
        if j.parent >= 0 && (j.parent as usize) < joints.len() {
            geo.add_polyline(&[j.parent as u32, idx as u32]);
        }
    }

    geo
}

/// Extracts [`KineJoint`] definitions back from a rig-as-geometry [`GeoDetail`].
pub fn geo_to_skeleton(geo: &GeoDetail) -> Result<Vec<KineJoint>, KineFxError> {
    let parent_col = geo
        .point_attrs
        .get("parent")
        .ok_or_else(|| KineFxError::MissingAttribute("parent".into()))?;
    let name_col = geo
        .point_attrs
        .get("name")
        .ok_or_else(|| KineFxError::MissingAttribute("name".into()))?;
    let rest_col = geo.point_attrs.get("rest_transform");
    let rad_col = geo.point_attrs.get("bone_radius");

    let mut out = Vec::with_capacity(geo.point_count);
    for pt in 0..geo.point_count {
        let pos = geo.point_position(pt).to_array();
        let parent = match parent_col {
            AttrColumn::I32(c) => c.get_or_default(pt),
            _ => -1,
        };
        if parent >= geo.point_count as i32 {
            return Err(KineFxError::InvalidParent { joint: pt, parent });
        }
        let name = match name_col {
            AttrColumn::InternedStr(c) => geo.interner.resolve(c.get_or_default(pt)).to_string(),
            _ => format!("joint_{pt}"),
        };
        let rest_transform = match rest_col {
            Some(AttrColumn::Mat4(c)) => c.get_or_default(pt),
            _ => Mat4::from_translation(Vec3::from_array(pos)).to_cols_array(),
        };
        let bone_radius = match rad_col {
            Some(AttrColumn::F32(c)) => c.get_or_default(pt).max(0.05),
            _ => 0.35,
        };
        out.push(KineJoint {
            name,
            parent,
            position: pos,
            rest_transform,
            bone_radius,
        });
    }
    Ok(out)
}

/// Mirrors a KineFX rig across X=0 (`left_prefix` -> `right_prefix`) while preserving
/// hierarchy links and polyline bone primitives.
pub fn rig_mirror_x(
    geo: &GeoDetail,
    left_prefix: &str,
    right_prefix: &str,
) -> Result<GeoDetail, KineFxError> {
    let mut joints = geo_to_skeleton(geo)?;
    let mut name_to_idx: BTreeMap<String, usize> = BTreeMap::new();
    for (i, j) in joints.iter().enumerate() {
        name_to_idx.insert(j.name.clone(), i);
    }

    let orig_count = joints.len();
    let mut mirrored_indices: BTreeMap<usize, usize> = BTreeMap::new();

    for i in 0..orig_count {
        let j = &joints[i];
        if !j.name.starts_with(left_prefix) {
            continue;
        }
        let new_name = format!("{right_prefix}{}", &j.name[left_prefix.len()..]);
        if name_to_idx.contains_key(&new_name) {
            continue;
        }
        let new_pos = [-j.position[0], j.position[1], j.position[2]];
        let mut mat = Mat4::from_cols_array(&j.rest_transform);
        mat.w_axis.x = -mat.w_axis.x;

        let new_parent = if j.parent >= 0 {
            let p_idx = j.parent as usize;
            if let Some(&mp) = mirrored_indices.get(&p_idx) {
                mp as i32
            } else {
                j.parent
            }
        } else {
            -1
        };

        let new_idx = joints.len();
        mirrored_indices.insert(i, new_idx);
        name_to_idx.insert(new_name.clone(), new_idx);
        joints.push(KineJoint {
            name: new_name,
            parent: new_parent,
            position: new_pos,
            rest_transform: mat.to_cols_array(),
            bone_radius: j.bone_radius,
        });
    }

    Ok(skeleton_to_geo(&joints))
}

/// Converts a rig-as-geometry [`GeoDetail`] into [`RigBoneSegment`]s for heat-diffusion skinning.
pub fn to_rig_bone_segments(skel_geo: &GeoDetail) -> Result<Vec<RigBoneSegment>, KineFxError> {
    let joints = geo_to_skeleton(skel_geo)?;
    let mut segments = Vec::new();
    for j in &joints {
        let tail = Vec3::from_array(j.position);
        let head = if j.parent >= 0 && (j.parent as usize) < joints.len() {
            Vec3::from_array(joints[j.parent as usize].position)
        } else {
            tail
        };
        segments.push(RigBoneSegment::new(
            j.name.clone(),
            head,
            tail,
            j.bone_radius,
        ));
    }
    Ok(segments)
}

/// Computes normalized 4-bone skinning weights for `mesh_geo` from `skel_geo` using
/// [`compute_heat_bone_weights`] and writes `bone_indices` (`Vec4`) & `bone_weights` (`Vec4`)
/// onto `mesh_geo`'s `Point` domain.
pub fn compute_kinefx_skin_weights(
    mesh_geo: &mut GeoDetail,
    skel_geo: &GeoDetail,
) -> Result<Vec<SkinVertexInfluence>, KineFxError> {
    let bones = to_rig_bone_segments(skel_geo)?;
    let polymesh = mesh_geo.to_polymesh();
    let influences = compute_heat_bone_weights(&polymesh, &bones);

    mesh_geo.ensure_attr(
        AttrDomain::Point,
        "bone_indices",
        AttrType::Vec4,
        AttrInterpRule::CopyParent,
    );
    mesh_geo.ensure_attr(
        AttrDomain::Point,
        "bone_weights",
        AttrType::Vec4,
        AttrInterpRule::Lerp,
    );

    for (pt, inf) in influences.iter().enumerate() {
        if let Some(AttrColumn::Vec4(c)) = mesh_geo.point_attrs.get_mut("bone_indices") {
            c.set(
                pt,
                [
                    inf.bone_indices[0] as f32,
                    inf.bone_indices[1] as f32,
                    inf.bone_indices[2] as f32,
                    inf.bone_indices[3] as f32,
                ],
            );
        }
        if let Some(AttrColumn::Vec4(c)) = mesh_geo.point_attrs.get_mut("bone_weights") {
            c.set(pt, inf.weights);
        }
    }

    Ok(influences)
}

/// APEX / KineFX Packed Character Folder bundling skin mesh, rig geometry, and optional LODs
/// as packed GA4 primitives inside a single [`GeoDetail`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PackedCharacterFolder {
    pub character_name: String,
    pub folder_geo: GeoDetail,
    pub joint_count: usize,
    pub mesh_point_count: usize,
    pub lod_count: usize,
}

/// Emits a [`PackedCharacterFolder`] containing packed primitives (`PackedGeoKind::Geometry`)
/// for the rigged character mesh, KineFX skeleton, and LOD meshes.
pub fn emit_packed_character_folder(
    character_name: impl Into<String>,
    skinned_mesh: Arc<GeoDetail>,
    skeleton: Arc<GeoDetail>,
    lod_meshes: Vec<Arc<GeoDetail>>,
) -> PackedCharacterFolder {
    let character_name = character_name.into();
    let mut folder_geo = GeoDetail::new();
    folder_geo.ensure_attr(
        AttrDomain::Detail,
        "character_name",
        AttrType::InternedStr,
        AttrInterpRule::CopyParent,
    );
    let char_id = folder_geo.interner.intern(&character_name);
    if let Some(AttrColumn::InternedStr(c)) = folder_geo.detail_attrs.get_mut("character_name") {
        c.set(0, char_id);
    }

    let joint_count = skeleton.point_count;
    let mesh_point_count = skinned_mesh.point_count;
    let lod_count = lod_meshes.len();

    folder_geo.add_packed_primitive(PackedGeoPayload {
        kind: PackedGeoKind::Geometry,
        label: format!("{character_name}/Base.shp"),
        disk_path: None,
        fragment_id: 0,
        position: [0.0, 0.0, 0.0],
        orient: Quat::IDENTITY.to_array(),
        scale: [1.0, 1.0, 1.0],
        geo: Some(skinned_mesh),
    });

    folder_geo.add_packed_primitive(PackedGeoPayload {
        kind: PackedGeoKind::Geometry,
        label: format!("{character_name}/Base.skel"),
        disk_path: None,
        fragment_id: 1,
        position: [0.0, 0.0, 0.0],
        orient: Quat::IDENTITY.to_array(),
        scale: [1.0, 1.0, 1.0],
        geo: Some(skeleton),
    });

    for (li, lod) in lod_meshes.into_iter().enumerate() {
        folder_geo.add_packed_primitive(PackedGeoPayload {
            kind: PackedGeoKind::Fragment,
            label: format!("{character_name}/LOD{}.shp", li + 1),
            disk_path: None,
            fragment_id: (li + 2) as i32,
            position: [0.0, 0.0, 0.0],
            orient: Quat::IDENTITY.to_array(),
            scale: [1.0, 1.0, 1.0],
            geo: Some(lod),
        });
    }

    PackedCharacterFolder {
        character_name,
        folder_geo,
        joint_count,
        mesh_point_count,
        lod_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::primitive_cylinder;
    use crate::wrangle_vm::{CompiledWrangle, WrangleEvalContext};

    #[test]
    fn kinefx_rig_as_geometry_wrangle_mirror_skinning_and_packed_folder() {
        let joints = vec![
            KineJoint::new("Root", -1, Vec3::new(0.0, -1.5, 0.0), 1.0),
            KineJoint::new("Spine", 0, Vec3::new(0.0, 0.5, 0.0), 1.0),
            KineJoint::new("L_Arm", 1, Vec3::new(-0.8, 0.5, 0.0), 0.8),
        ];
        let mut skel_geo = skeleton_to_geo(&joints);
        assert_eq!(skel_geo.point_count, 3);
        assert_eq!(skel_geo.prim_count, 2); // 2 polyline bones

        // Procedural rig modification via WrangleVM (shift rig upward by +0.5)
        let wrangle = CompiledWrangle::compile("@P.y += 0.5;", AttrDomain::Point).unwrap();
        wrangle
            .execute(&mut skel_geo, &WrangleEvalContext::default())
            .unwrap();
        assert!((skel_geo.point_position(0).y - (-1.0)).abs() < 1e-5);

        // Mirror L_ -> R_
        let mirrored_skel = rig_mirror_x(&skel_geo, "L_", "R_").unwrap();
        assert_eq!(mirrored_skel.point_count, 4);

        // Compute heat bone weights on cylinder mesh
        let mut body_geo = GeoDetail::from_polymesh(&primitive_cylinder(0.8, 3.0, 8));
        let influences = compute_kinefx_skin_weights(&mut body_geo, &mirrored_skel).unwrap();
        assert_eq!(influences.len(), body_geo.point_count);
        for inf in &influences {
            let sum: f32 = inf.weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-4);
        }

        // Emit PackedCharacterFolder
        let folder = emit_packed_character_folder(
            "Hero",
            Arc::new(body_geo),
            Arc::new(mirrored_skel),
            vec![],
        );
        assert_eq!(folder.folder_geo.packed_payloads.len(), 2);
        assert_eq!(folder.joint_count, 4);
    }
}
