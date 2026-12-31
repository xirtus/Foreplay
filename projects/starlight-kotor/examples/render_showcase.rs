// SPDX-License-Identifier: MPL-2.0
//! Hardware Metal / `wgpu 30` AAA 3D PBR Showcase Renderer & Screenshot Capture Harness
//! for **The Vibe (Project Starlight — KOTOR 3)**.
//!
//! Powered by the shared `renderer_pbr` engine (2048×2048 3×3 PCF soft shadow map, 6-material
//! world-space triplanar PBR, Neptune animated Gerstner water + Fresnel + caustics + foam,
//! and seamless atmospheric horizon fog).
//!
//! Renders 8 real 1280×720 4×-MSAA GPU PNG screenshots + `platinum_dove_interior.obj`
//! + `capture_manifest.json`:
//! 1. `01_platinum_dove_exterior.png` — Meshy 4K-textured `platinum_dove_exterior.glb` + thruster glow
//! 2. `02_platinum_dove_interior_ebon_hawk.png` — Enclosed starship cabin interior with bulkheads,
//!    ceiling ribs, warm amber & cyan lights, holographic galaxy table, + real GLB party (Mutan, Star Light, Bramble)!
//! 3. `03_bramble_sasquatch_hero.png` — Rigged Sasquatch GLB (`SharedAnimRuntime` idle + grounded shadow)
//! 4. `04_dobrai_boss_overlord.png` — `dobrai_boss_ue5.glb` (`SharedAnimRuntime` idle + grounded shadow)
//! 5. `05_waldaria_river_waterfall.png` — Promoted `foreplay_player::rainline` + Neptune GPU waterfall + real GLB party!
//! 6. `06_ahto_pacific_arcology.png` — Multi-tier ocean arcology, glass atrium dome, radial piers & seamless Neptune ocean
//! 7. `07_helios_dust_canyons.png` — Wind-rippled dunes, extended canyon track, Star-Skimmer, recessed oasis, twin suns
//! 8. `08_starlight_genny_party_closeup.png` — Real PBR GLB Hero Party (`chime01_mutan.glb` + `star_light_jem.glb` + `bramble_sasquatch.glb`)!
//!
//! Usage:
//!   cargo run --release --features interactive --example render_showcase -- \
//!     --output <dir> [--only 02,05,08] [--mutan <glb>] [--starlight <glb>] [--sasquatch <glb>]

#![forbid(unsafe_code)]

#[cfg(not(feature = "interactive"))]
use starlight_kotor::world_water;

#[cfg(not(feature = "interactive"))]
#[path = "../src/renderer_pbr.rs"]
#[allow(dead_code)]
mod renderer_pbr;

#[cfg(feature = "interactive")]
use starlight_kotor::renderer_pbr;

use std::collections::BTreeMap;
use std::env;
#[cfg(not(feature = "interactive"))]
use std::f32::consts::PI;
use std::f32::consts::TAU;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use bevy_math::{Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
use foreplay_assets::{GlbPrimitiveMode, GlbSkin, LoadedGlbAsset, load_glb_or_gltf_bytes};
use foreplay_core::locomotion_crafter::JointTrs;
#[cfg(not(feature = "interactive"))]
use foreplay_core::pcg_biome_assemblies::RiverSegmentKind;
use foreplay_core::pcg_botanical_tree::{
    BotanicalTreeConfig, BotanicalTreeGenerator, BotanicalTreeMeshOutput, TreeSeasonState,
    TreeSpeciesPreset,
};
use foreplay_core::rock_forge::{RockArchetype, RockForgeConfig, RockForgeGenerator, RockForgeMesh};
use foreplay_core::shared_anim::{
    CanonicalRigBone, CoordFrame, RigSkeletonMap, SharedAnimInput, SharedAnimRuntime,
};
use foreplay_rpg::kotor_modules::WalkmeshSurfaceKind;
use image::{ImageBuffer, Rgba};
#[cfg(not(feature = "interactive"))]
use renderer_pbr::water_uniforms_from_state;
use renderer_pbr::{
    DecodedRgbaImage, GpuVertex, MAT_ID_DESERT_SAND, MAT_ID_EMISSIVE_FX, MAT_ID_NEPTUNE_WATER,
    MAT_ID_STARSHIP_METAL, MAT_ID_TERRAIN_ROCK_MOSS, MAT_ID_TEXTURED_GLB, MSAA_SAMPLES,
    MaterialTextures, MeshBatch, PbrRenderer, SceneUniforms, append_beam_segment, append_box_mesh,
    append_prism_cylinder, append_torus_ring, append_uv_sphere, compute_directional_light_vp,
    make_camera_uniforms,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
#[cfg(feature = "interactive")]
use starlight_kotor::persona_cast::CookedMeshCache;
use starlight_kotor::platinum_dove_interior::{
    MAT_CANOPY_GLASS, MAT_CHROME_ACCENT, MAT_DECK_PLATE, MAT_EMISSIVE_AMBER, MAT_HOLO_CYAN,
    MAT_LOUNGE_CARPET, MAT_PLATINUM_HULL, MAT_WARM_WOOD, build_enclosed_cabin_shell,
    build_platinum_dove_ebon_hawk_package, build_platinum_dove_procedural_geometry,
    export_platinum_dove_mesh_obj,
};
#[cfg(not(feature = "interactive"))]
use starlight_kotor::procedural_worlds::{
    cook_ahto_pacific_arcology, cook_waldaria_river_gorge,
};
use starlight_kotor::procedural_worlds::cook_helios_dust_canyons;
#[cfg(not(feature = "interactive"))]
use starlight_kotor::world_water::{WaterBiomeKind, WaterGameplayState};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;

#[derive(Debug)]
struct SceneData {
    batches: Vec<MeshBatch>,
    uniforms: SceneUniforms,
    pose: Option<String>,
}

impl SceneData {
    fn counts(&self) -> (usize, usize) {
        let verts: usize = self.batches.iter().map(|b| b.vertices.len()).sum();
        let tris: usize = self.batches.iter().map(|b| b.indices.len() / 3).sum();
        (verts, tris)
    }
}

// ============================================================================
// GLB Loader + Embedded PBR Texture Extractor + SharedAnimRuntime Skinning
// ============================================================================

fn extract_glb_chunks(bytes: &[u8]) -> Result<(Value, &[u8]), String> {
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return Err("file is not a valid GLB 2.0 container".into());
    }
    let c0_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    if &bytes[16..20] != b"JSON" || 20 + c0_len > bytes.len() {
        return Err("GLB JSON chunk invalid or truncated".into());
    }
    let json: Value = serde_json::from_slice(&bytes[20..20 + c0_len])
        .map_err(|e| format!("GLB JSON parse failed: {e}"))?;

    let bin_offset = 20 + c0_len;
    let bin_slice = if bin_offset + 8 <= bytes.len() && &bytes[bin_offset + 4..bin_offset + 8] == b"BIN\0" {
        let bin_len = u32::from_le_bytes([
            bytes[bin_offset],
            bytes[bin_offset + 1],
            bytes[bin_offset + 2],
            bytes[bin_offset + 3],
        ]) as usize;
        let data_start = bin_offset + 8;
        let data_end = (data_start + bin_len).min(bytes.len());
        &bytes[data_start..data_end]
    } else {
        &[]
    };
    Ok((json, bin_slice))
}

fn decode_gltf_texture_by_index(
    json: &Value,
    bin: &[u8],
    tex_index: usize,
) -> Result<DecodedRgbaImage, String> {
    let textures = json
        .get("textures")
        .and_then(Value::as_array)
        .ok_or_else(|| "glTF missing `textures` array".to_string())?;
    let tex = textures
        .get(tex_index)
        .ok_or_else(|| format!("glTF texture index {tex_index} out of bounds"))?;
    let img_idx = tex
        .get("source")
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("glTF texture {tex_index} missing `source`"))? as usize;
    let images = json
        .get("images")
        .and_then(Value::as_array)
        .ok_or_else(|| "glTF missing `images` array".to_string())?;
    let img = images
        .get(img_idx)
        .ok_or_else(|| format!("glTF image index {img_idx} out of bounds"))?;
    let bv_idx = img
        .get("bufferView")
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("glTF image {img_idx} has no embedded bufferView"))?
        as usize;
    let bvs = json
        .get("bufferViews")
        .and_then(Value::as_array)
        .ok_or_else(|| "glTF missing `bufferViews` array".to_string())?;
    let bv = bvs
        .get(bv_idx)
        .ok_or_else(|| format!("glTF bufferView {bv_idx} out of bounds"))?;
    let byte_offset = bv.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let byte_length = bv
        .get("byteLength")
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("glTF bufferView {bv_idx} missing byteLength"))?
        as usize;
    if byte_offset + byte_length > bin.len() {
        return Err(format!("glTF image bufferView {bv_idx} out of BIN bounds"));
    }
    let decoded = image::load_from_memory(&bin[byte_offset..byte_offset + byte_length])
        .map_err(|e| format!("failed to decode embedded GLB image {img_idx}: {e}"))?
        .to_rgba8();
    Ok(DecodedRgbaImage {
        width: decoded.width(),
        height: decoded.height(),
        pixels: decoded.into_raw(),
    })
}

#[derive(Clone, Copy, Debug)]
struct SharedAnimIdleConfig {
    arm_drop_scale: f32,
    clavicle_share: f32,
    elbow_bend_rad: f32,
    head_yaw_rad: f32,
    head_pitch_rad: f32,
}

#[derive(Clone, Copy, Debug)]
enum GlbPoseConfig {
    BindTPose,
    SharedAnimIdle(SharedAnimIdleConfig),
}

#[derive(Debug)]
struct LoadedGlbModel {
    batches: Vec<MeshBatch>,
    min: Vec3,
    max: Vec3,
    pose_label: &'static str,
}

impl LoadedGlbModel {
    fn translated_scaled(mut self, offset: Vec3, uniform_scale: f32) -> Vec<MeshBatch> {
        for b in &mut self.batches {
            for v in &mut b.vertices {
                v.position = [
                    v.position[0] * uniform_scale + offset.x,
                    v.position[1] * uniform_scale + offset.y,
                    v.position[2] * uniform_scale + offset.z,
                ];
            }
        }
        self.batches
    }
}

fn compute_shared_anim_idle_skin_matrices(
    model_tag: &str,
    asset: &LoadedGlbAsset,
    skin: &GlbSkin,
    bind_world_mats: &[Mat4],
    cfg: SharedAnimIdleConfig,
) -> Result<Vec<Mat4>, String> {
    let n_joints = skin.joints.len();
    if n_joints == 0 {
        return Err(format!("{model_tag}: skin has zero joints"));
    }

    let mut node_to_joint: BTreeMap<usize, usize> = BTreeMap::new();
    for (ji, &node_idx) in skin.joints.iter().enumerate() {
        node_to_joint.insert(node_idx, ji);
    }

    let mut bone_names = Vec::with_capacity(n_joints);
    let mut joint_parents: Vec<Option<usize>> = Vec::with_capacity(n_joints);
    let mut bind_joint_pos: Vec<Vec3> = Vec::with_capacity(n_joints);

    for &node_idx in &skin.joints {
        let node = asset
            .nodes
            .get(node_idx)
            .ok_or_else(|| format!("{model_tag}: skin joint node {node_idx} out of bounds"))?;
        bone_names.push(
            node.name
                .clone()
                .unwrap_or_else(|| format!("joint_{node_idx}")),
        );
        bind_joint_pos.push(
            bind_world_mats
                .get(node_idx)
                .copied()
                .unwrap_or(Mat4::IDENTITY)
                .w_axis
                .truncate(),
        );

        let mut cur = node.parent;
        let mut found_parent = None;
        let mut guard = 0usize;
        while let Some(p_idx) = cur {
            if let Some(&p_ji) = node_to_joint.get(&p_idx) {
                found_parent = Some(p_ji);
                break;
            }
            cur = asset.nodes.get(p_idx).and_then(|n| n.parent);
            guard += 1;
            if guard > asset.nodes.len() {
                break;
            }
        }
        joint_parents.push(found_parent);
    }

    let mut left_arm_x = None;
    let mut right_arm_x = None;
    for (ji, name) in bone_names.iter().enumerate() {
        match CanonicalRigBone::from_alias(name) {
            Some(CanonicalRigBone::LeftArm) if left_arm_x.is_none() => {
                left_arm_x = Some(bind_joint_pos[ji].x);
            }
            Some(CanonicalRigBone::RightArm) if right_arm_x.is_none() => {
                right_arm_x = Some(bind_joint_pos[ji].x);
            }
            _ => {}
        }
    }
    let coord_frame = match (left_arm_x, right_arm_x) {
        (Some(lx), Some(rx)) if lx < rx => CoordFrame::PersonaMeshyYUpMinusXLeft,
        _ => CoordFrame::ForeplayYUpPlusXLeft,
    };

    let mut rest_trs = Vec::with_capacity(n_joints);
    for ji in 0..n_joints {
        let local_t = match joint_parents[ji] {
            Some(p_ji) => bind_joint_pos[ji] - bind_joint_pos[p_ji],
            None => bind_joint_pos[ji],
        };
        rest_trs.push(JointTrs::from_translation(local_t));
    }

    let rig = RigSkeletonMap::from_skeleton(
        model_tag,
        coord_frame,
        bone_names,
        joint_parents,
        rest_trs,
    )
    .map_err(|e| format!("{model_tag}: RigSkeletonMap failed: {e}"))?;

    let mut runtime = SharedAnimRuntime::new(rig.clone());
    let anim_out = runtime.step(&SharedAnimInput::default(), 0.45);
    let sx = coord_frame.left_x_sign();

    let mut node_deltas: Vec<Quat> = vec![Quat::IDENTITY; asset.nodes.len()];
    let rt_rot = |bone: CanonicalRigBone| -> Quat {
        rig.joint_index(bone)
            .and_then(|ji| anim_out.local_pose.joints.get(ji))
            .map_or(Quat::IDENTITY, |j| j.rotation.normalize())
    };

    let (_, rt_left_angle) = rt_rot(CanonicalRigBone::LeftArm).to_axis_angle();
    let (_, rt_right_angle) = rt_rot(CanonicalRigBone::RightArm).to_axis_angle();
    let left_total_drop = (rt_left_angle * cfg.arm_drop_scale).clamp(0.85, 1.32);
    let right_total_drop = (rt_right_angle * cfg.arm_drop_scale).clamp(0.85, 1.32);
    let clav_share = cfg.clavicle_share.clamp(0.0, 0.30);

    let set_bone_delta = |deltas: &mut [Quat], bone: CanonicalRigBone, q: Quat| {
        if let Some(ji) = rig.joint_index(bone)
            && let Some(&node_idx) = skin.joints.get(ji)
            && node_idx < deltas.len()
        {
            deltas[node_idx] = q.normalize();
        }
    };

    set_bone_delta(&mut node_deltas, CanonicalRigBone::Spine, rt_rot(CanonicalRigBone::Spine));
    set_bone_delta(&mut node_deltas, CanonicalRigBone::Spine1, rt_rot(CanonicalRigBone::Spine1));
    set_bone_delta(&mut node_deltas, CanonicalRigBone::Spine2, rt_rot(CanonicalRigBone::Spine2));
    set_bone_delta(
        &mut node_deltas,
        CanonicalRigBone::Head,
        rt_rot(CanonicalRigBone::Head)
            * Quat::from_rotation_y(cfg.head_yaw_rad)
            * Quat::from_rotation_x(cfg.head_pitch_rad),
    );

    let l_clav_drop = left_total_drop * clav_share;
    let l_arm_drop = left_total_drop * (1.0 - clav_share);
    let r_clav_drop = right_total_drop * clav_share;
    let r_arm_drop = right_total_drop * (1.0 - clav_share);

    set_bone_delta(
        &mut node_deltas,
        CanonicalRigBone::LeftShoulder,
        Quat::from_rotation_z(-sx * l_clav_drop) * rt_rot(CanonicalRigBone::LeftShoulder),
    );
    set_bone_delta(
        &mut node_deltas,
        CanonicalRigBone::LeftArm,
        Quat::from_rotation_y(sx * 0.05) * Quat::from_rotation_z(-sx * l_arm_drop),
    );
    set_bone_delta(
        &mut node_deltas,
        CanonicalRigBone::RightShoulder,
        Quat::from_rotation_z(sx * r_clav_drop) * rt_rot(CanonicalRigBone::RightShoulder),
    );
    set_bone_delta(
        &mut node_deltas,
        CanonicalRigBone::RightArm,
        Quat::from_rotation_y(-sx * 0.05) * Quat::from_rotation_z(sx * r_arm_drop),
    );

    let elbow = cfg.elbow_bend_rad.clamp(0.05, 0.45);
    set_bone_delta(
        &mut node_deltas,
        CanonicalRigBone::LeftForeArm,
        Quat::from_rotation_x(-elbow) * Quat::from_rotation_z(-sx * 0.07),
    );
    set_bone_delta(
        &mut node_deltas,
        CanonicalRigBone::RightForeArm,
        Quat::from_rotation_x(-elbow) * Quat::from_rotation_z(sx * 0.07),
    );
    set_bone_delta(
        &mut node_deltas,
        CanonicalRigBone::LeftHand,
        Quat::from_rotation_z(-sx * 0.10) * Quat::from_rotation_y(-sx * 0.10),
    );
    set_bone_delta(
        &mut node_deltas,
        CanonicalRigBone::RightHand,
        Quat::from_rotation_z(sx * 0.10) * Quat::from_rotation_y(sx * 0.10),
    );

    let n_nodes = asset.nodes.len();
    let mut posed_pos: Vec<Option<Vec3>> = vec![None; n_nodes];
    let mut posed_rot: Vec<Option<Quat>> = vec![None; n_nodes];
    let mut visiting = vec![false; n_nodes];

    fn resolve_posed(
        idx: usize,
        nodes: &[foreplay_assets::GlbNode],
        bind_world: &[Mat4],
        deltas: &[Quat],
        posed_pos: &mut [Option<Vec3>],
        posed_rot: &mut [Option<Quat>],
        visiting: &mut [bool],
    ) {
        if posed_pos[idx].is_some() || visiting[idx] {
            return;
        }
        visiting[idx] = true;
        let p_bind = bind_world[idx].w_axis.truncate();
        let q_delta = deltas[idx];
        let (p_out, q_out) = if let Some(parent_idx) = nodes[idx].parent
            && parent_idx < nodes.len()
            && !visiting[parent_idx]
        {
            resolve_posed(parent_idx, nodes, bind_world, deltas, posed_pos, posed_rot, visiting);
            let p_parent_posed = posed_pos[parent_idx].unwrap_or_else(|| bind_world[parent_idx].w_axis.truncate());
            let q_parent_posed = posed_rot[parent_idx].unwrap_or(Quat::IDENTITY);
            let p_parent_bind = bind_world[parent_idx].w_axis.truncate();
            let offset_bind = p_bind - p_parent_bind;
            (
                p_parent_posed + q_parent_posed * offset_bind,
                (q_delta * q_parent_posed).normalize(),
            )
        } else {
            (p_bind, q_delta.normalize())
        };
        visiting[idx] = false;
        posed_pos[idx] = Some(p_out);
        posed_rot[idx] = Some(q_out);
    }

    for i in 0..n_nodes {
        resolve_posed(i, &asset.nodes, bind_world_mats, &node_deltas, &mut posed_pos, &mut posed_rot, &mut visiting);
    }

    // Per glTF 2.0 §3.7.3.2, skinned vertices transform directly into world space via
    // `M_posed_world * IBM` (independent of any 0.01x scale ancestor on the mesh node!).
    let ibms = skin.inverse_bind_mat4s();
    let mut skin_mats = Vec::with_capacity(n_joints);
    for (ji, &node_idx) in skin.joints.iter().enumerate() {
        let m_bind = bind_world_mats[node_idx];
        let p_bind = m_bind.w_axis.truncate();
        let p_posed = posed_pos[node_idx].unwrap_or(p_bind);
        let q_posed = posed_rot[node_idx].unwrap_or(Quat::IDENTITY);
        let m_delta =
            Mat4::from_translation(p_posed) * Mat4::from_quat(q_posed) * Mat4::from_translation(-p_bind);
        let m_posed_world = m_delta * m_bind;
        let ibm = ibms.get(ji).copied().unwrap_or(Mat4::IDENTITY);
        skin_mats.push(m_posed_world * ibm);
    }

    Ok(skin_mats)
}

fn load_glb_render_model(
    path: &Path,
    yaw_rad: f32,
    ground_at_y0: bool,
    center_xz: bool,
    pose_cfg: GlbPoseConfig,
) -> Result<LoadedGlbModel, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
    let asset = load_glb_or_gltf_bytes(&bytes)
        .map_err(|e| format!("load_glb_or_gltf_bytes failed for `{}`: {e}", path.display()))?;
    let (json, bin) = extract_glb_chunks(&bytes)?;

    let mut mat_textures: BTreeMap<usize, MaterialTextures> = BTreeMap::new();
    if let Some(materials) = json.get("materials").and_then(Value::as_array) {
        for (mat_idx, mat_val) in materials.iter().enumerate() {
            let pbr = mat_val.get("pbrMetallicRoughness");
            let albedo = pbr
                .and_then(|p| p.get("baseColorTexture"))
                .and_then(|t| t.get("index"))
                .and_then(Value::as_u64)
                .map(|idx| decode_gltf_texture_by_index(&json, bin, idx as usize))
                .transpose()?;
            let metallic_roughness = pbr
                .and_then(|p| p.get("metallicRoughnessTexture"))
                .and_then(|t| t.get("index"))
                .and_then(Value::as_u64)
                .map(|idx| decode_gltf_texture_by_index(&json, bin, idx as usize))
                .transpose()?;
            let normal = mat_val
                .get("normalTexture")
                .and_then(|t| t.get("index"))
                .and_then(Value::as_u64)
                .map(|idx| decode_gltf_texture_by_index(&json, bin, idx as usize))
                .transpose()?;
            mat_textures.insert(
                mat_idx,
                MaterialTextures {
                    albedo,
                    metallic_roughness,
                    normal,
                },
            );
        }
    }

    let world_mats = asset.compute_node_world_matrices();
    let mut mesh_instances: Vec<(usize, Option<usize>, Mat4)> = Vec::new();
    for node in &asset.nodes {
        if let Some(mesh_idx) = node.mesh_index {
            let m = world_mats.get(node.index).copied().unwrap_or(Mat4::IDENTITY);
            mesh_instances.push((mesh_idx, node.skin_index, m));
        }
    }
    if mesh_instances.is_empty() {
        for mesh_idx in 0..asset.meshes.len() {
            mesh_instances.push((mesh_idx, None, Mat4::IDENTITY));
        }
    }

    let model_tag = path.file_stem().and_then(|s| s.to_str()).unwrap_or("glb_model");
    struct PreppedPrim {
        material_index: Option<usize>,
        world_mat: Mat4,
        positions: Vec<Vec3>,
        normals: Vec<Vec3>,
        uvs: Vec<[f32; 2]>,
        indices: Vec<u32>,
        has_authored_normals: bool,
    }

    let mut prepped_prims = Vec::new();
    let mut applied_shared_anim = false;

    for &(mesh_idx, skin_idx_opt, world_mat) in &mesh_instances {
        let Some(mesh) = asset.meshes.get(mesh_idx) else {
            continue;
        };
        let skin_mats: Option<Vec<Mat4>> = match (pose_cfg, skin_idx_opt) {
            (GlbPoseConfig::SharedAnimIdle(idle_cfg), Some(skin_idx)) => asset
                .skins
                .get(skin_idx)
                .map(|skin| {
                    compute_shared_anim_idle_skin_matrices(
                        model_tag,
                        &asset,
                        skin,
                        &world_mats,
                        idle_cfg,
                    )
                })
                .transpose()?,
            _ => None,
        };

        for prim in &mesh.primitives {
            let indices = unpack_triangle_indices(prim);
            if indices.is_empty() {
                continue;
            }
            let has_authored_normals = prim.normals.len() == prim.positions.len();
            let can_skin = skin_mats.is_some()
                && prim.joints_0.len() == prim.positions.len()
                && prim.weights_0.len() == prim.positions.len();

            let mut positions = Vec::with_capacity(prim.positions.len());
            let mut normals = Vec::with_capacity(prim.positions.len());

            if let (true, Some(jmats)) = (can_skin, &skin_mats) {
                applied_shared_anim = true;
                for i in 0..prim.positions.len() {
                    let p = Vec3::from_array(prim.positions[i]);
                    let j = prim.joints_0[i];
                    let w = prim.weights_0[i];
                    let w_sum = w[0] + w[1] + w[2] + w[3];
                    let skin_mat = if w_sum > 1e-6 {
                        let inv_w = 1.0 / w_sum;
                        let mut acc = Mat4::ZERO;
                        for k in 0..4 {
                            let wk = w[k] * inv_w;
                            if wk > 0.0 {
                                acc += jmats.get(j[k] as usize).copied().unwrap_or(Mat4::IDENTITY) * wk;
                            }
                        }
                        acc
                    } else {
                        Mat4::IDENTITY
                    };
                    positions.push(skin_mat.transform_point3(p));
                    if has_authored_normals {
                        let n = Vec3::from_array(prim.normals[i]);
                        let m3 = Mat3::from_mat4(skin_mat);
                        let det = m3.determinant();
                        let sn = if det.abs() > 1e-6 && det.is_finite() {
                            (m3.inverse().transpose() * n).normalize_or(Vec3::Y)
                        } else {
                            (m3 * n).normalize_or(Vec3::Y)
                        };
                        normals.push(sn);
                    }
                }
            } else {
                for &p in &prim.positions {
                    positions.push(Vec3::from_array(p));
                }
                if has_authored_normals {
                    for &n in &prim.normals {
                        normals.push(Vec3::from_array(n));
                    }
                }
            }

            prepped_prims.push(PreppedPrim {
                material_index: prim.material_index,
                world_mat: if can_skin { Mat4::IDENTITY } else { world_mat },
                positions,
                normals,
                uvs: prim.uvs.clone(),
                indices,
                has_authored_normals,
            });
        }
    }

    let mut raw_min = Vec3::splat(f32::INFINITY);
    let mut raw_max = Vec3::splat(f32::NEG_INFINITY);
    let yaw_mat = Mat4::from_rotation_y(yaw_rad);
    for pp in &prepped_prims {
        let m = yaw_mat * pp.world_mat;
        for &p in &pp.positions {
            let wp = m.transform_point3(p);
            raw_min = raw_min.min(wp);
            raw_max = raw_max.max(wp);
        }
    }
    // Kintsugi 0.01x Blender/Mixamo root-scale guard: restore centimeter-scaled character GLBs
    // (e.g. unskinned `chime01_mutan.glb` 0.008225 m -> 0.8225 m) cleanly back to canonical meters.
    let raw_span = raw_max - raw_min;
    let unit_scale = if raw_span.y > 1e-4 && raw_span.max_element() < 0.08 {
        100.0
    } else {
        1.0
    };
    let scaled_min = raw_min * unit_scale;
    let scaled_max = raw_max * unit_scale;
    let shift = Vec3::new(
        if center_xz { -0.5 * (scaled_min.x + scaled_max.x) } else { 0.0 },
        if ground_at_y0 { -scaled_min.y } else { -0.5 * (scaled_min.y + scaled_max.y) },
        if center_xz { -0.5 * (scaled_min.z + scaled_max.z) } else { 0.0 },
    );
    let post_mat =
        Mat4::from_translation(shift) * Mat4::from_scale(Vec3::splat(unit_scale)) * yaw_mat;

    let mut batches = Vec::new();
    let mut final_min = Vec3::splat(f32::INFINITY);
    let mut final_max = Vec3::splat(f32::NEG_INFINITY);

    for pp in prepped_prims {
        let xform = post_mat * pp.world_mat;
        let det = xform.determinant();
        let norm_mat = Mat3::from_mat4(xform).inverse().transpose();
        let mat = pp.material_index.and_then(|idx| asset.materials.get(idx));
        let base_color = mat.map_or([1.0, 1.0, 1.0, 1.0], |m| m.base_color_factor);
        let roughness = mat.map_or(0.55, |m| m.roughness_factor);
        let metallic = mat.map_or(0.15, |m| m.metallic_factor);
        let tex_set = pp
            .material_index
            .and_then(|idx| mat_textures.get(&idx))
            .cloned()
            .unwrap_or_default();
        let tex_flags = if tex_set.albedo.is_some()
            && tex_set.metallic_roughness.is_some()
            && tex_set.normal.is_some()
        {
            3.0
        } else if tex_set.albedo.is_some() && tex_set.metallic_roughness.is_some() {
            2.0
        } else if tex_set.albedo.is_some() {
            1.0
        } else {
            0.0
        };

        let positions: Vec<Vec3> = pp
            .positions
            .iter()
            .map(|&p| {
                let wp = xform.transform_point3(p);
                final_min = final_min.min(wp);
                final_max = final_max.max(wp);
                wp
            })
            .collect();

        let mut normals: Vec<Vec3> = if pp.has_authored_normals {
            pp.normals
                .iter()
                .map(|&n| (norm_mat * n).normalize_or(Vec3::Y))
                .collect()
        } else {
            vec![Vec3::ZERO; positions.len()]
        };

        let mut indices = pp.indices;
        if det < 0.0 {
            for tri in indices.chunks_exact_mut(3) {
                tri.swap(1, 2);
            }
        }
        if !pp.has_authored_normals {
            for tri in indices.chunks_exact(3) {
                let a = positions[tri[0] as usize];
                let b = positions[tri[1] as usize];
                let c = positions[tri[2] as usize];
                let fnrm = (b - a).cross(c - a);
                normals[tri[0] as usize] += fnrm;
                normals[tri[1] as usize] += fnrm;
                normals[tri[2] as usize] += fnrm;
            }
            for n in &mut normals {
                *n = n.normalize_or(Vec3::Y);
            }
        }

        let mut vertices = Vec::with_capacity(positions.len());
        for i in 0..positions.len() {
            vertices.push(GpuVertex {
                position: positions[i].to_array(),
                normal: normals[i].to_array(),
                uv: pp.uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                color: base_color,
                mat_params: [roughness, metallic, 0.0, 0.0],
                extra: [MAT_ID_TEXTURED_GLB, tex_flags, 1.0, 1.0],
            });
        }

        batches.push(MeshBatch {
            vertices,
            indices,
            textures: tex_set,
            translucent: false,
            casts_shadow: true,
        });
    }

    Ok(LoadedGlbModel {
        batches,
        min: final_min,
        max: final_max,
        pose_label: if applied_shared_anim { "shared_anim_idle" } else { "bind_tpose" },
    })
}

fn unpack_triangle_indices(prim: &foreplay_assets::GlbPrimitive) -> Vec<u32> {
    let raw: Vec<u32> = prim
        .indices
        .clone()
        .unwrap_or_else(|| (0..prim.positions.len() as u32).collect());
    match prim.mode {
        GlbPrimitiveMode::Triangles => raw,
        GlbPrimitiveMode::TriangleStrip => {
            let mut out = Vec::new();
            for i in 0..raw.len().saturating_sub(2) {
                if i % 2 == 0 {
                    out.extend_from_slice(&[raw[i], raw[i + 1], raw[i + 2]]);
                } else {
                    out.extend_from_slice(&[raw[i + 1], raw[i], raw[i + 2]]);
                }
            }
            out
        }
        GlbPrimitiveMode::TriangleFan => {
            let mut out = Vec::new();
            for i in 1..raw.len().saturating_sub(1) {
                out.extend_from_slice(&[raw[0], raw[i], raw[i + 1]]);
            }
            out
        }
        _ => Vec::new(),
    }
}

fn append_rock_mesh_instance(
    batch: &mut MeshBatch,
    rock_mesh: &RockForgeMesh,
    pos: Vec3,
    yaw_deg: f32,
    scale_xz: f32,
    scale_y: f32,
    base_rgb: Vec3,
    moss_rgb: Vec3,
    wetness: f32,
) {
    let rot = Quat::from_rotation_y(yaw_deg.to_radians());
    let base_idx = batch.vertices.len() as u32;
    let rough = (0.86 - wetness * 0.42).clamp(0.22, 0.94);

    for v in &rock_mesh.vertices {
        let local = Vec3::new(v.position.x * scale_xz, v.position.y * scale_y, v.position.z * scale_xz);
        let wp = pos + rot * local;
        let wn = (rot * Vec3::new(v.normal.x / scale_xz.max(0.1), v.normal.y / scale_y.max(0.1), v.normal.z / scale_xz.max(0.1)))
            .normalize_or(Vec3::Y);
        let ao = 0.52 + 0.48 * v.crevice_ao.clamp(0.0, 1.0);
        let mineral_tint = 0.85 + 0.30 * v.mineral;
        let moss_w = (v.deposition * 0.7 + wn.y.max(0.0) * 0.35 * wetness).clamp(0.0, 0.85);
        let col = (base_rgb * mineral_tint).lerp(moss_rgb, moss_w) * ao;
        batch.vertices.push(GpuVertex {
            position: wp.to_array(),
            normal: wn.to_array(),
            uv: [v.mineral, v.deposition],
            color: [col.x, col.y, col.z, 1.0],
            mat_params: [rough, 0.04, 0.0, 0.0],
            extra: [MAT_ID_TERRAIN_ROCK_MOSS, 0.0, 1.25, ao],
        });
    }
    for &idx in &rock_mesh.indices {
        batch.indices.push(base_idx + idx);
    }
}

fn append_botanical_tree_instance(
    batch: &mut MeshBatch,
    tree: &BotanicalTreeMeshOutput,
    pos: Vec3,
    yaw_deg: f32,
    scale: f32,
) {
    let rot = Quat::from_rotation_y(yaw_deg.to_radians());
    let bark_base = batch.vertices.len() as u32;
    for i in 0..tree.bark_mesh.positions.len() {
        let wp = pos + rot * (Vec3::from_array(tree.bark_mesh.positions[i]) * scale);
        let wn = (rot * Vec3::from_array(tree.bark_mesh.normals[i])).normalize_or(Vec3::Y);
        let c = tree.bark_mesh.colors.get(i).copied().unwrap_or([0.24, 0.16, 0.11, 1.0]);
        let ao = c[3].clamp(0.45, 1.0);
        batch.vertices.push(GpuVertex::new(
            wp.to_array(),
            wn.to_array(),
            tree.bark_mesh.uvs.get(i).copied().unwrap_or([0.0, 0.0]),
            [c[0] * ao, c[1] * ao, c[2] * ao, 1.0],
            0.88,
            0.0,
            0.0,
            MAT_ID_TERRAIN_ROCK_MOSS,
        ));
    }
    for &idx in &tree.bark_mesh.indices {
        batch.indices.push(bark_base + idx);
    }

    let canopy_base = batch.vertices.len() as u32;
    for i in 0..tree.canopy_mesh.positions.len() {
        let wp = pos + rot * (Vec3::from_array(tree.canopy_mesh.positions[i]) * scale);
        let wn = (rot * Vec3::from_array(tree.canopy_mesh.normals[i])).normalize_or(Vec3::Y);
        let c = tree.canopy_mesh.colors.get(i).copied().unwrap_or([0.12, 0.34, 0.14, 1.0]);
        let ao = (0.55 + 0.45 * c[3]).clamp(0.45, 1.0);
        batch.vertices.push(GpuVertex::new(
            wp.to_array(),
            wn.to_array(),
            tree.canopy_mesh.uvs.get(i).copied().unwrap_or([0.0, 0.0]),
            [c[0] * ao * 1.15, c[1] * ao * 1.22, c[2] * ao * 1.05, 1.0],
            0.72,
            0.0,
            0.0,
            MAT_ID_TEXTURED_GLB,
        ));
    }
    for &idx in &tree.canopy_mesh.indices {
        batch.indices.push(canopy_base + idx);
    }
}

// ============================================================================
// Shot 01: Platinum Dove Exterior (Meshy 4K PBR GLB + Engine Thruster Glow + Shadows)
// ============================================================================

fn build_shot_01_platinum_dove_exterior(dove_path: &Path) -> Result<SceneData, String> {
    let model = load_glb_render_model(dove_path, 0.0, false, true, GlbPoseConfig::BindTPose)?;
    let size = model.max - model.min;
    let radius = size.length() * 0.5;

    let stern_x_thresh = model.max.x - 0.14;
    let (mut left_sum, mut left_n) = (Vec3::ZERO, 0usize);
    let (mut right_sum, mut right_n) = (Vec3::ZERO, 0usize);
    for b in &model.batches {
        for v in &b.vertices {
            if v.position[0] >= stern_x_thresh {
                let p = Vec3::from_array(v.position);
                if p.z < 0.0 {
                    left_sum += p;
                    left_n += 1;
                } else {
                    right_sum += p;
                    right_n += 1;
                }
            }
        }
    }
    let port_thruster = if left_n > 0 {
        left_sum / left_n as f32 + Vec3::new(0.03, 0.0, 0.0)
    } else {
        Vec3::new(model.max.x, -0.02, -0.22)
    };
    let stbd_thruster = if right_n > 0 {
        right_sum / right_n as f32 + Vec3::new(0.03, 0.0, 0.0)
    } else {
        Vec3::new(model.max.x, -0.02, 0.22)
    };

    // Subtle translucent ion thruster plumes extending cleanly behind stern nacelles
    let mut thruster_fx = MeshBatch::new_vertex_colored(true);
    thruster_fx.casts_shadow = false;
    for &(tp, col) in &[
        (port_thruster, [0.16, 0.92, 1.0, 0.72]),
        (stbd_thruster, [0.94, 0.34, 0.96, 0.68]),
    ] {
        append_beam_segment(&mut thruster_fx, tp, tp + Vec3::new(0.28, 0.0, 0.0), 0.065, 14, col, 4.2);
        append_uv_sphere(&mut thruster_fx, tp + Vec3::new(0.04, 0.0, 0.0), Vec3::new(0.09, 0.07, 0.07), 10, 12, [0.85, 0.98, 1.0, 0.90], 0.1, 0.0, 5.5, MAT_ID_EMISSIVE_FX);
    }

    let mut batches = model.batches;
    batches.push(thruster_fx);

    let eye = Vec3::new(radius * 1.24, radius * 0.66, radius * 1.32);
    let target = Vec3::new(0.0, -0.02 * radius, 0.0);
    let mut u = make_camera_uniforms(eye, target, 35.0, WIDTH as f32 / HEIGHT as f32, 0.05, 100.0, 0.0);
    let key_dir = Vec3::new(-0.55, 0.68, 0.48).normalize();
    u.key_light_dir = Vec4::from((key_dir, 3.8)).to_array();
    u.key_light_color = [1.0, 0.90, 0.72, 1.12];
    u.light_view_proj = compute_directional_light_vp(Vec3::ZERO, radius * 1.5, key_dir).to_cols_array_2d();
    u.shadow_params = [0.0015, 0.008, 0.72, 1.0 / 2048.0];
    u.rim_light_dir = Vec4::from((Vec3::new(0.75, 0.35, -0.56).normalize(), 3.6)).to_array();
    u.rim_light_color = [0.20, 0.88, 1.0, 0.95];
    u.fill_light_dir = Vec4::from((Vec3::new(-0.25, -0.50, 0.82).normalize(), 1.25)).to_array();
    u.fill_light_color = [0.78, 0.30, 0.96, 0.75];
    u.sky_zenith = [0.004, 0.008, 0.030, 0.42];
    u.sky_horizon = [0.015, 0.022, 0.062, 0.92];
    u.sky_ground = [0.006, 0.006, 0.020, 0.35];
    u.point_light_0_pos = [port_thruster.x + 0.28, port_thruster.y + 0.08, port_thruster.z, 1.35];
    u.point_light_0_color = [0.14, 0.94, 1.0, 5.0];
    u.point_light_1_pos = [stbd_thruster.x + 0.28, stbd_thruster.y + 0.08, stbd_thruster.z, 1.35];
    u.point_light_1_color = [0.96, 0.28, 0.92, 4.6];
    u.point_light_2_pos = [model.min.x - 0.25, 0.12, 0.0, 1.40];
    u.point_light_2_color = [0.22, 0.86, 1.0, 3.6];

    Ok(SceneData { batches, uniforms: u, pose: None })
}

// ============================================================================
// Shot 02: Platinum Dove Enclosed Interior Cabin (Fixes Dollhouse Defect!)
// ============================================================================

fn build_shot_02_platinum_dove_interior(
    mutan_path: &Path,
    starlight_path: &Path,
    sasquatch_path: &Path,
) -> Result<SceneData, String> {
    let geo = build_platinum_dove_procedural_geometry();
    let cabin_shell = build_enclosed_cabin_shell();
    let pkg = build_platinum_dove_ebon_hawk_package();

    let mut opaque = MeshBatch::new_vertex_colored(false);
    let mut translucent = MeshBatch::new_vertex_colored(true);
    translucent.casts_shadow = false;

    let push_poly = |tri: &foreplay_polyamour::TriangulatedMesh,
                     opaque: &mut MeshBatch,
                     translucent: &mut MeshBatch| {
        for chunk in tri.indices.chunks_exact(3) {
            let slot = tri
                .material_slots
                .get(chunk[0] as usize)
                .copied()
                .unwrap_or(MAT_PLATINUM_HULL);
            let (color, rough, metal, emissive, mat_id, is_glass) = match slot {
                MAT_PLATINUM_HULL => ([0.52, 0.58, 0.68, 1.0], 0.34, 0.72, 0.0, MAT_ID_STARSHIP_METAL, false),
                MAT_DECK_PLATE => ([0.18, 0.22, 0.28, 1.0], 0.46, 0.56, 0.0, MAT_ID_STARSHIP_METAL, false),
                MAT_LOUNGE_CARPET => ([0.44, 0.13, 0.20, 1.0], 0.88, 0.02, 0.0, MAT_ID_TEXTURED_GLB, false),
                MAT_HOLO_CYAN => ([0.14, 0.94, 1.0, 1.0], 0.14, 0.10, 3.2, MAT_ID_EMISSIVE_FX, false),
                MAT_WARM_WOOD => ([0.52, 0.30, 0.14, 1.0], 0.56, 0.04, 0.0, MAT_ID_TEXTURED_GLB, false),
                MAT_CANOPY_GLASS => ([0.16, 0.82, 1.0, 0.24], 0.08, 0.18, 0.85, MAT_ID_EMISSIVE_FX, true),
                MAT_CHROME_ACCENT => ([0.82, 0.86, 0.92, 1.0], 0.18, 0.92, 0.0, MAT_ID_STARSHIP_METAL, false),
                MAT_EMISSIVE_AMBER => ([1.0, 0.66, 0.20, 1.0], 0.16, 0.10, 3.2, MAT_ID_EMISSIVE_FX, false),
                _ => ([0.52, 0.56, 0.62, 1.0], 0.50, 0.35, 0.0, MAT_ID_STARSHIP_METAL, false),
            };
            let target_batch: &mut MeshBatch = if is_glass { &mut *translucent } else { &mut *opaque };
            let v = |idx: u32| -> GpuVertex {
                let i = idx as usize;
                GpuVertex {
                    position: tri.positions[i].to_array(),
                    normal: tri.normals[i].normalize_or(Vec3::Y).to_array(),
                    uv: tri.uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                    color,
                    mat_params: [rough, metal, emissive, 0.0],
                    extra: [mat_id, 0.0, 1.0, 0.0],
                }
            };
            target_batch.push_tri(v(chunk[0]), v(chunk[1]), v(chunk[2]));
        }
    };

    push_poly(&geo.triangulated, &mut opaque, &mut translucent);
    push_poly(&cabin_shell.triangulate(), &mut opaque, &mut translucent);

    for wtri in &pkg.walkmesh {
        let a = Vec3::from_array(wtri.vertices[0]) - Vec3::Y * 0.02;
        let b = Vec3::from_array(wtri.vertices[1]) - Vec3::Y * 0.02;
        let c = Vec3::from_array(wtri.vertices[2]) - Vec3::Y * 0.02;
        let mut n = (b - a).cross(c - a).normalize_or(Vec3::Y);
        if n.y < 0.0 {
            n = -n;
        }
        let (col, rough, metal, mat_id) = match wtri.surface {
            WalkmeshSurfaceKind::Carpet => ([0.36, 0.12, 0.18, 1.0], 0.90, 0.0, MAT_ID_TEXTURED_GLB),
            WalkmeshSurfaceKind::Wood => ([0.44, 0.25, 0.12, 1.0], 0.72, 0.04, MAT_ID_TEXTURED_GLB),
            WalkmeshSurfaceKind::NeonGlass => ([0.12, 0.34, 0.50, 1.0], 0.22, 0.42, MAT_ID_STARSHIP_METAL),
            _ => ([0.14, 0.18, 0.24, 1.0], 0.46, 0.52, MAT_ID_STARSHIP_METAL),
        };
        opaque.push_tri(
            GpuVertex::new(a.to_array(), n.to_array(), [0.0, 0.0], col, rough, metal, 0.0, mat_id),
            GpuVertex::new(b.to_array(), n.to_array(), [1.0, 0.0], col, rough, metal, 0.0, mat_id),
            GpuVertex::new(c.to_array(), n.to_array(), [0.5, 1.0], col, rough, metal, 0.0, mat_id),
        );
    }

    // Populate the enclosed Platinum Dove Main Hold with REAL textured PBR GLBs:
    // Mutan (`chime01_mutan.glb`, 0.8225 m), Star Light (`star_light_jem.glb`, 1.70 m),
    // and Bramble (`bramble_sasquatch.glb`, 2.02 m) standing grounded around the glowing holo-table!
    let mut batches = vec![opaque];

    let star_light = load_glb_render_model(
        starlight_path,
        0.16,
        true,
        true,
        GlbPoseConfig::SharedAnimIdle(SharedAnimIdleConfig {
            arm_drop_scale: 1.08,
            clavicle_share: 0.16,
            elbow_bend_rad: 0.22,
            head_yaw_rad: -0.08,
            head_pitch_rad: -0.02,
        }),
    )?;
    let star_h = (star_light.max.y - star_light.min.y).max(0.5);
    batches.extend(star_light.translated_scaled(Vec3::new(-1.72, -0.35, 1.05), 1.70 / star_h));

    let mutan = load_glb_render_model(
        mutan_path,
        -0.18,
        true,
        true,
        GlbPoseConfig::SharedAnimIdle(SharedAnimIdleConfig {
            arm_drop_scale: 0.98,
            clavicle_share: 0.16,
            elbow_bend_rad: 0.24,
            head_yaw_rad: 0.08,
            head_pitch_rad: -0.04,
        }),
    )?;
    let mutan_h = (mutan.max.y - mutan.min.y).max(0.25);
    batches.extend(mutan.translated_scaled(Vec3::new(-0.78, -0.35, 1.72), 0.8225 / mutan_h));

    let bramble = load_glb_render_model(
        sasquatch_path,
        -0.75,
        true,
        true,
        GlbPoseConfig::SharedAnimIdle(SharedAnimIdleConfig {
            arm_drop_scale: 0.87,
            clavicle_share: 0.18,
            elbow_bend_rad: 0.26,
            head_yaw_rad: -0.10,
            head_pitch_rad: -0.02,
        }),
    )?;
    let bramble_h = (bramble.max.y - bramble.min.y).max(0.5);
    batches.extend(bramble.translated_scaled(Vec3::new(2.25, -0.35, -0.95), 2.02 / bramble_h));
    batches.push(translucent);

    // Interior camera INSIDE the enclosed Main Hold looking forward past the glowing holo-table,
    // arched ceiling ribs, brushed titanium bulkheads, and bevelled bow portal straight into
    // the Cockpit Bridge panoramic glass & starfield!
    let eye = Vec3::new(-3.2, 2.25, 6.2);
    let target = Vec3::new(0.2, 1.38, -7.8);
    let mut u = make_camera_uniforms(eye, target, 56.0, WIDTH as f32 / HEIGHT as f32, 0.2, 140.0, 0.0);
    let key_dir = Vec3::new(0.24, 0.90, -0.36).normalize();
    u.key_light_dir = Vec4::from((key_dir, 1.85)).to_array();
    u.key_light_color = [1.0, 0.88, 0.74, 0.84];
    u.light_view_proj = compute_directional_light_vp(Vec3::new(0.0, 1.0, -4.0), 16.0, key_dir).to_cols_array_2d();
    u.shadow_params = [0.0014, 0.035, 0.78, 1.0 / 2048.0];
    u.rim_light_dir = Vec4::from((Vec3::new(-0.55, 0.45, 0.70).normalize(), 1.2)).to_array();
    u.rim_light_color = [0.16, 0.86, 1.0, 0.34];
    u.fill_light_dir = Vec4::from((Vec3::new(0.35, 0.50, 0.78).normalize(), 0.65)).to_array();
    u.fill_light_color = [0.46, 0.42, 0.64, 0.34];
    u.sky_zenith = [0.004, 0.008, 0.028, 0.48];
    u.sky_horizon = [0.014, 0.022, 0.060, 0.96];
    u.sky_ground = [0.006, 0.008, 0.018, 0.0];
    // Rich moody sci-fi starship cabin lighting pools:
    u.point_light_0_pos = [0.0, 1.45, 0.0, 7.5];
    u.point_light_0_color = [0.12, 0.94, 1.0, 4.6];
    u.point_light_1_pos = [-3.6, 2.1, 3.4, 8.5];
    u.point_light_1_color = [1.0, 0.62, 0.22, 3.4];
    u.point_light_2_pos = [4.2, 2.1, 1.8, 8.5];
    u.point_light_2_color = [1.0, 0.58, 0.20, 3.2];
    u.point_light_3_pos = [0.0, 1.7, -15.5, 11.0];
    u.point_light_3_color = [0.16, 0.84, 1.0, 3.8];

    Ok(SceneData { batches, uniforms: u, pose: Some("enclosed_cabin_real_glb_party".into()) })
}

// ============================================================================
// Shot 03: Bramble the Crimson Sasquatch Hero (SharedAnimRuntime Idle + Grounded PCF Shadow)
// ============================================================================

fn build_shot_03_bramble_sasquatch(sasquatch_path: &Path) -> Result<SceneData, String> {
    let model = load_glb_render_model(
        sasquatch_path,
        0.0,
        true,
        true,
        GlbPoseConfig::SharedAnimIdle(SharedAnimIdleConfig {
            arm_drop_scale: 0.87,
            clavicle_share: 0.18,
            elbow_bend_rad: 0.28,
            head_yaw_rad: 0.07,
            head_pitch_rad: -0.03,
        }),
    )?;
    let height = (model.max.y - model.min.y).max(1.0);

    let mut plinth = MeshBatch::new_vertex_colored(false);
    append_prism_cylinder(&mut plinth, Vec3::new(0.0, -0.14, 0.0), 1.32, 1.20, 0.14, 12, [0.13, 0.13, 0.15, 1.0], 0.36, 0.60, 0.0, MAT_ID_STARSHIP_METAL);
    append_prism_cylinder(&mut plinth, Vec3::new(0.0, -0.26, 0.0), 1.54, 1.38, 0.12, 12, [0.08, 0.08, 0.10, 1.0], 0.44, 0.45, 0.0, MAT_ID_STARSHIP_METAL);
    append_torus_ring(&mut plinth, Vec3::new(0.0, -0.01, 0.0), 1.22, 0.024, 48, 12, [0.16, 0.94, 1.0, 1.0], 0.16, 0.20, 3.0, MAT_ID_EMISSIVE_FX);

    let mut batches = model.batches;
    batches.push(plinth);

    let eye = Vec3::new(1.18, height * 0.54, 3.85);
    let target = Vec3::new(0.0, height * 0.45, 0.0);
    let mut u = make_camera_uniforms(eye, target, 36.0, WIDTH as f32 / HEIGHT as f32, 0.05, 60.0, 1.0);
    let key_dir = Vec3::new(0.58, 0.65, 0.49).normalize();
    u.key_light_dir = Vec4::from((key_dir, 3.6)).to_array();
    u.key_light_color = [1.0, 0.91, 0.78, 1.12];
    u.light_view_proj = compute_directional_light_vp(Vec3::new(0.0, height * 0.45, 0.0), 2.4, key_dir).to_cols_array_2d();
    u.shadow_params = [0.0012, 0.012, 0.85, 1.0 / 2048.0];
    u.rim_light_dir = Vec4::from((Vec3::new(-0.75, 0.42, -0.52).normalize(), 3.0)).to_array();
    u.rim_light_color = [0.24, 0.88, 1.0, 0.78];
    u.fill_light_dir = Vec4::from((Vec3::new(-0.55, 0.25, 0.80).normalize(), 1.25)).to_array();
    u.fill_light_color = [0.76, 0.58, 0.48, 0.76];
    u.sky_zenith = [0.009, 0.016, 0.026, 0.08];
    u.sky_horizon = [0.028, 0.044, 0.058, 0.12];
    u.sky_ground = [0.010, 0.013, 0.018, 0.0];
    u.point_light_0_pos = [0.0, 0.25, 1.25, 2.8];
    u.point_light_0_color = [0.18, 0.92, 1.0, 1.5];

    Ok(SceneData { batches, uniforms: u, pose: Some(model.pose_label.to_string()) })
}

// ============================================================================
// Shot 04: Dobrai Boss Overlord (SharedAnimRuntime Idle + Grounded PCF Shadow)
// ============================================================================

fn build_shot_04_dobrai_boss(dobrai_path: &Path) -> Result<SceneData, String> {
    let model = load_glb_render_model(
        dobrai_path,
        0.0,
        true,
        true,
        GlbPoseConfig::SharedAnimIdle(SharedAnimIdleConfig {
            arm_drop_scale: 0.86,
            clavicle_share: 0.15,
            elbow_bend_rad: 0.25,
            head_yaw_rad: -0.06,
            head_pitch_rad: 0.05,
        }),
    )?;
    let height = (model.max.y - model.min.y).max(1.0);

    let mut dais = MeshBatch::new_vertex_colored(false);
    append_prism_cylinder(&mut dais, Vec3::new(0.0, -0.18, 0.0), 1.48, 1.34, 0.18, 12, [0.07, 0.06, 0.10, 1.0], 0.26, 0.74, 0.0, MAT_ID_STARSHIP_METAL);
    append_prism_cylinder(&mut dais, Vec3::new(0.0, -0.34, 0.0), 1.76, 1.56, 0.16, 12, [0.14, 0.10, 0.05, 1.0], 0.28, 0.86, 0.0, MAT_ID_STARSHIP_METAL);
    append_torus_ring(&mut dais, Vec3::new(0.0, -0.01, 0.0), 1.36, 0.024, 48, 12, [0.74, 0.24, 1.0, 1.0], 0.16, 0.20, 3.4, MAT_ID_EMISSIVE_FX);
    append_torus_ring(&mut dais, Vec3::new(0.0, -0.17, 0.0), 1.58, 0.020, 48, 12, [1.0, 0.76, 0.24, 1.0], 0.18, 0.65, 2.6, MAT_ID_EMISSIVE_FX);

    let mut batches = model.batches;
    batches.push(dais);

    let eye = Vec3::new(-1.42, height * 0.34, 4.35);
    let target = Vec3::new(0.0, height * 0.49, 0.0);
    let mut u = make_camera_uniforms(eye, target, 36.0, WIDTH as f32 / HEIGHT as f32, 0.05, 60.0, 1.0);
    let key_dir = Vec3::new(0.55, 0.58, 0.60).normalize();
    u.key_light_dir = Vec4::from((key_dir, 3.8)).to_array();
    u.key_light_color = [1.0, 0.84, 0.54, 1.15];
    u.light_view_proj = compute_directional_light_vp(Vec3::new(0.0, height * 0.45, 0.0), 2.8, key_dir).to_cols_array_2d();
    u.shadow_params = [0.0012, 0.012, 0.85, 1.0 / 2048.0];
    u.rim_light_dir = Vec4::from((Vec3::new(-0.72, 0.38, -0.58).normalize(), 4.0)).to_array();
    u.rim_light_color = [0.76, 0.24, 1.0, 1.15];
    u.fill_light_dir = Vec4::from((Vec3::new(0.68, 0.18, -0.71).normalize(), 2.0)).to_array();
    u.fill_light_color = [1.0, 0.72, 0.24, 0.76];
    u.sky_zenith = [0.008, 0.004, 0.024, 0.22];
    u.sky_horizon = [0.036, 0.014, 0.064, 0.35];
    u.sky_ground = [0.010, 0.006, 0.018, 0.0];
    u.point_light_0_pos = [0.0, 0.30, 1.15, 2.8];
    u.point_light_0_color = [0.78, 0.25, 1.0, 2.6];
    u.point_light_1_pos = [1.45, 1.65, 0.90, 3.0];
    u.point_light_1_color = [1.0, 0.78, 0.32, 2.2];

    Ok(SceneData { batches, uniforms: u, pose: Some(model.pose_label.to_string()) })
}

// ============================================================================
// Shot 05: Waldaria River Waterfall (Grounded Rocks, ZERO Neon Discs, Clear Vista, Bramble Overlook!)
// ============================================================================

#[cfg(not(feature = "interactive"))]
fn build_shot_05_waldaria_river_gorge(sasquatch_path: &Path) -> Result<SceneData, String> {
    let cook = cook_waldaria_river_gorge().map_err(|e| format!("cook_waldaria_river_gorge: {e}"))?;
    let ground = &cook.ground;
    let river = cook
        .river
        .as_ref()
        .ok_or_else(|| "Waldaria cook missing river".to_string())?;

    let mut opaque = MeshBatch::new_vertex_colored(false);
    let mut water = MeshBatch::new_vertex_colored(true);
    water.casts_shadow = false;

    // Elevated canyon camera framing Bramble clearly on the mossy basalt overlook beside BOTH foaming waterfalls!
    let eye = Vec3::new(-4.5, 16.5, -47.0);
    let target = Vec3::new(15.5, 10.6, -3.0);

    // 1. Triplanar Rock/Moss/Loam Terrain from SharedGroundField
    let gw = ground.grid_w;
    let gh = ground.grid_h;
    let base_v = opaque.vertices.len() as u32;
    for gz in 0..gh {
        let z = ground.bounds_min_xz[1] + gz as f32 * ground.cell_size_m;
        for gx in 0..gw {
            let x = ground.bounds_min_xz[0] + gx as f32 * ground.cell_size_m;
            let h = ground.heights[gz * gw + gx];
            let moist = ground.moisture[gz * gw + gx];
            let n = ground.sample_normal(x, z);
            let slope = 1.0 - n.y.clamp(0.0, 1.0);
            let carve = river.evaluate_river_terrain_carve(x, z, h);

            let forest_floor = Vec3::new(0.042, 0.125, 0.038);
            let moss_bank = Vec3::new(0.032, 0.175, 0.068);
            let wet_basalt = Vec3::new(0.028, 0.036, 0.048);
            let cliff_stone = Vec3::new(0.088, 0.095, 0.110);
            let trail_loam = Vec3::new(0.165, 0.110, 0.060);

            let mut col = forest_floor.lerp(moss_bank, moist * 0.85);
            col = col.lerp(cliff_stone, (slope * 2.8).clamp(0.0, 1.0));
            if carve.is_submerged {
                col = wet_basalt * 0.72;
            } else if carve.is_levee_bank {
                col = col.lerp(wet_basalt.lerp(moss_bank, 0.55), 0.72);
            }
            if let Some(trail) = ground.corridors.first()
                && trail.distance_to_centerline_xz(x, z) < trail.half_width_m * 0.85
            {
                col = col.lerp(trail_loam, 0.65);
            }
            let rough = if carve.is_submerged {
                0.32
            } else if carve.is_levee_bank && slope < 0.32 {
                0.48
            } else {
                0.86
            };
            opaque.vertices.push(GpuVertex {
                position: [x, h, z],
                normal: n.to_array(),
                uv: [gx as f32 / gw as f32, gz as f32 / gh as f32],
                color: [col.x, col.y, col.z, 1.0],
                mat_params: [rough, 0.03, 0.0, 0.0],
                extra: [MAT_ID_TERRAIN_ROCK_MOSS, 0.0, 1.0, 1.0],
            });
        }
    }
    for gz in 0..gh - 1 {
        for gx in 0..gw - 1 {
            let i00 = base_v + (gz * gw + gx) as u32;
            opaque.indices.extend_from_slice(&[i00, i00 + gw as u32, i00 + gw as u32 + 1, i00, i00 + gw as u32 + 1, i00 + 1]);
        }
    }

    // 2. Foaming Neptune-Shader Multi-Tier Waterfall & River Ribbon (smooth cascade-to-pool flow)
    let stations = river.stations();
    let cross_steps = 12usize;
    let ribbon_base = water.vertices.len() as u32;
    for st in stations {
        let half_w = st.width * 0.56;
        let is_waterfall = st.segment_kind == RiverSegmentKind::WaterfallDrop;
        let is_rapids = st.segment_kind == RiverSegmentKind::WhitewaterRapids;
        let base_col = if is_waterfall {
            Vec3::new(0.20, 0.62, 0.78)
        } else if is_rapids {
            Vec3::new(0.08, 0.44, 0.60)
        } else {
            Vec3::new(0.02, 0.28, 0.44)
        };
        let n_up = st.horizontal_right.cross(st.tangent).normalize_or(Vec3::Y);
        let n = if n_up.y < 0.0 { -n_up } else { n_up };

        for cs in 0..=cross_steps {
            let u_frac = cs as f32 / cross_steps as f32;
            let lat = (u_frac - 0.5) * 2.0;
            let edge_taper = (1.0 - lat.abs().powf(2.4)).clamp(0.0, 1.0);
            let depth_aux = if is_waterfall {
                // Smoothly taper cascade energy toward riverbanks so waterfall edges blend naturally
                -(0.75 + 2.65 * edge_taper)
            } else if is_rapids {
                0.28 + 1.35 * edge_taper
            } else {
                0.16 + 2.40 * edge_taper
            };
            let alpha = if is_waterfall {
                0.72 + 0.20 * edge_taper
            } else {
                0.68 + 0.22 * edge_taper
            };
            let p = st.pos + st.horizontal_right * (lat * half_w) + Vec3::Y * 0.28;
            water.vertices.push(GpuVertex {
                position: p.to_array(),
                normal: n.to_array(),
                uv: [u_frac, st.spline_distance_m * 0.14],
                color: [base_col.x, base_col.y, base_col.z, alpha],
                mat_params: [0.08, 0.10, 0.0, 0.0],
                extra: [MAT_ID_NEPTUNE_WATER, 0.0, 0.42, depth_aux],
            });
        }
    }
    let row_stride = (cross_steps + 1) as u32;
    for s in 0..stations.len().saturating_sub(1) {
        let r0 = ribbon_base + s as u32 * row_stride;
        let r1 = r0 + row_stride;
        for c in 0..cross_steps as u32 {
            water.indices.extend_from_slice(&[r0 + c, r1 + c, r1 + c + 1, r0 + c, r1 + c + 1, r0 + c + 1]);
        }
    }

    // 3. Natural Neptune Plunge Pool Water Surface (soft feathered oval basin — ZERO hard circular rim or arch artifacts!)
    for pool in &cook.plunge_pools {
        let rx_pool = pool.pool_radius_m.max(4.6) * 0.92;
        let rz_pool = pool.pool_radius_m.max(4.6) * 1.28;
        let pool_y = pool.position.y + 0.24;
        let p = Vec3::new(pool.position.x, pool_y, pool.position.z);
        let rings = 6usize;
        let segs = 28usize;
        let center_idx = water.vertices.len() as u32;
        water.vertices.push(GpuVertex {
            position: p.to_array(),
            normal: [0.0, 1.0, 0.0],
            uv: [0.5, 0.5],
            color: [0.14, 0.52, 0.66, 0.86],
            mat_params: [0.08, 0.10, 0.0, 0.0],
            extra: [MAT_ID_NEPTUNE_WATER, 0.0, 0.45, 0.40],
        });
        for ri in 1..=rings {
            let frac = ri as f32 / rings as f32;
            // Smooth positive depth profile across the whole basin (no abrupt negative/positive sign flip!)
            let smooth_depth = 0.35 + (1.0 - frac) * 2.05;
            let foam_tint = (1.0 - frac).powf(1.8);
            let col = Vec3::new(0.02, 0.30, 0.45).lerp(Vec3::new(0.20, 0.60, 0.72), foam_tint * 0.55);
            // Feather outer edge alpha cleanly to 0.0 so the basin blends seamlessly into the river & banks
            let alpha = (0.86 * (1.0 - frac.powf(2.4))).clamp(0.0, 0.86);
            for si in 0..segs {
                let ang = TAU * (si as f32 / segs as f32);
                let wx = p.x + rx_pool * frac * ang.cos();
                let wz = p.z + rz_pool * frac * ang.sin();
                // Tuck outer vertices gently below steep back cliff walls so zero arch rim pokes through rock!
                let terrain_y = ground.sample_height(wx, wz);
                let vy = if terrain_y > pool_y + 0.35 {
                    pool_y - (terrain_y - pool_y).min(1.6) * 0.45
                } else {
                    pool_y
                };
                water.vertices.push(GpuVertex {
                    position: [wx, vy, wz],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.5 + 0.5 * frac * ang.cos(), 0.5 + 0.5 * frac * ang.sin()],
                    color: [col.x, col.y, col.z, alpha],
                    mat_params: [0.08, 0.10, 0.0, 0.0],
                    extra: [MAT_ID_NEPTUNE_WATER, 0.0, 0.45, smooth_depth],
                });
            }
        }
        for si in 0..segs as u32 {
            let next = (si + 1) % segs as u32;
            water.indices.extend_from_slice(&[center_idx, center_idx + 1 + si, center_idx + 1 + next]);
        }
        for ri in 1..rings as u32 {
            let ring_a = center_idx + 1 + (ri - 1) * segs as u32;
            let ring_b = center_idx + 1 + ri * segs as u32;
            for si in 0..segs as u32 {
                let next = (si + 1) % segs as u32;
                water.indices.extend_from_slice(&[
                    ring_a + si, ring_b + si, ring_b + next,
                    ring_a + si, ring_b + next, ring_a + next,
                ]);
            }
        }
    }

    // 4. Grounded RockForge Basalt Boulders & Gorge Cliffs (seated deeply into terrain — ZERO floating boulders!)
    let basalt_variants: Vec<RockForgeMesh> = (0..3u64)
        .map(|k| {
            let mut cfg = RockForgeConfig::preset(RockArchetype::ColumnarBasalt, 1.0, 1.5, 0x5741_B45A ^ (k * 997));
            cfg.subdivisions = 10;
            RockForgeGenerator::build(&cfg).expect("valid basalt rock")
        })
        .collect();
    for (idx, rock) in cook.rocks.iter().enumerate() {
        let proto = &basalt_variants[idx % basalt_variants.len()];
        let rx = rock.position[0];
        let rz = rock.position[2];
        let center_y = ground.sample_height(rx, rz);
        let slope = 1.0 - ground.sample_normal(rx, rz).y.clamp(0.0, 1.0);
        // Sample 9 points (center + 4 cardinal + 4 diagonal) across rock footprint
        let mut min_y = center_y;
        let mut max_y = center_y;
        let r_chk = rock.radius_m.max(0.5);
        for &(dx, dz) in &[
            (r_chk, 0.0),
            (-r_chk, 0.0),
            (0.0, r_chk),
            (0.0, -r_chk),
            (r_chk * 0.78, r_chk * 0.78),
            (-r_chk * 0.78, r_chk * 0.78),
            (r_chk * 0.78, -r_chk * 0.78),
            (-r_chk * 0.78, -r_chk * 0.78),
        ] {
            let sx = (rx + dx).clamp(ground.bounds_min_xz[0], ground.bounds_max_xz[0]);
            let sz = (rz + dz).clamp(ground.bounds_min_xz[1], ground.bounds_max_xz[1]);
            let sy = ground.sample_height(sx, sz);
            min_y = min_y.min(sy);
            max_y = max_y.max(sy);
        }
        // Clamp steep cliffside placements so zero rock ever floats off a cliff edge!
        if slope > 0.48 && (max_y - min_y) > rock.radius_m * 0.85 {
            continue;
        }
        let seated_y = (center_y - rock.radius_m * 0.50).min(min_y - rock.radius_m * 0.50);
        let anchored_pos = Vec3::new(rx, seated_y, rz);
        append_rock_mesh_instance(
            &mut opaque,
            proto,
            anchored_pos,
            rock.rotation_yaw_deg,
            rock.radius_m,
            rock.height_m * 0.68,
            Vec3::new(0.08, 0.09, 0.11),
            Vec3::new(0.04, 0.15, 0.06),
            0.52,
        );
    }

    // 5. Real BotanicalTreeGenerator Canopy Trees with strict camera-sightline corridor clearance!
    let mut pine_cfg = BotanicalTreeConfig::for_species(TreeSpeciesPreset::AlpinePine);
    pine_cfg.season = TreeSeasonState::Summer;
    pine_cfg.radial_segments = [6, 5, 4, 3];
    let pine_mesh = BotanicalTreeGenerator::generate(&pine_cfg, 0x5741_72EE_01);

    let mut oak_cfg = BotanicalTreeConfig::for_species(TreeSpeciesPreset::UrbanStreetOak);
    oak_cfg.season = TreeSeasonState::Summer;
    oak_cfg.radial_segments = [6, 5, 4, 3];
    let oak_mesh = BotanicalTreeGenerator::generate(&oak_cfg, 0x5741_72EE_02);

    let cam_fwd = (target - eye).normalize();
    for tree in &cook.trees {
        let mut tp = Vec3::from_array(tree.position);
        tp.y = ground.sample_height(tp.x, tp.z) - 0.15;
        let to_tree = tp - eye;
        let along = to_tree.dot(cam_fwd);
        let perp_dist = (to_tree - cam_fwd * along).length();
        // Keep generous clear sightline funnel from camera to Bramble overlook & both waterfalls!
        if to_tree.length() < 34.0 || (along > 0.0 && along < 58.0 && perp_dist < 19.5) {
            continue;
        }
        let proto = match tree.species {
            TreeSpeciesPreset::AlpinePine => &pine_mesh,
            _ => &oak_mesh,
        };
        append_botanical_tree_instance(&mut opaque, proto, tp, tree.rotation_yaw_deg, tree.scale);
    }

    // 6. Sculpt a deeply seated organic RockForge basalt overlook beside the waterfall and place Bramble heroically on it!
    let bramble_x = 1.8_f32;
    let bramble_z = -31.5_f32;
    let overlook_ground_y = ground.sample_height(bramble_x, bramble_z);
    // Compute actual top surface of the primary basalt outcrop so Bramble's feet stand cleanly on natural rock
    let rock_max_local_y = basalt_variants[0]
        .vertices
        .iter()
        .map(|v| v.position.y)
        .fold(0.5_f32, f32::max);
    let overlook_center_y = overlook_ground_y + 1.2;
    let overlook_scale_y = 4.4_f32;
    let overlook_top_y = overlook_center_y + rock_max_local_y * overlook_scale_y * 0.94;
    // Cluster of deeply seated organic basalt outcrops forming a natural rocky cliff overlook
    append_rock_mesh_instance(
        &mut opaque,
        &basalt_variants[0],
        Vec3::new(bramble_x, overlook_center_y, bramble_z),
        18.0,
        4.8,
        overlook_scale_y,
        Vec3::new(0.08, 0.09, 0.11),
        Vec3::new(0.04, 0.15, 0.06),
        0.38,
    );
    append_rock_mesh_instance(
        &mut opaque,
        &basalt_variants[1],
        Vec3::new(bramble_x - 2.9, overlook_ground_y + 0.1, bramble_z - 1.6),
        -42.0,
        3.9,
        3.8,
        Vec3::new(0.07, 0.08, 0.10),
        Vec3::new(0.04, 0.14, 0.06),
        0.35,
    );
    append_rock_mesh_instance(
        &mut opaque,
        &basalt_variants[2],
        Vec3::new(bramble_x + 2.8, overlook_ground_y - 0.3, bramble_z + 1.2),
        64.0,
        3.5,
        3.6,
        Vec3::new(0.08, 0.09, 0.11),
        Vec3::new(0.05, 0.16, 0.07),
        0.42,
    );

    let mut batches = vec![opaque];
    // Heroic 3/4 front-left turn facing toward the waterfall & camera so Bramble's broad shoulders and face read clearly!
    if let Ok(bramble) = load_glb_render_model(
        sasquatch_path,
        2.78,
        true,
        true,
        GlbPoseConfig::SharedAnimIdle(SharedAnimIdleConfig {
            arm_drop_scale: 0.87,
            clavicle_share: 0.18,
            elbow_bend_rad: 0.28,
            head_yaw_rad: -0.26,
            head_pitch_rad: -0.02,
        }),
    ) {
        let h = (bramble.max.y - bramble.min.y).max(0.5);
        let scale = 3.8 / h;
        batches.extend(bramble.translated_scaled(Vec3::new(bramble_x, overlook_top_y, bramble_z), scale));
    }
    batches.push(water);

    // Live Neptune `WaterGameplayState` driving GPU Gerstner swell, choppiness & Cymatic damping!
    let mut water_state = WaterGameplayState::for_biome(WaterBiomeKind::WaldariaRiverRapids);
    let pool_y = cook.plunge_pools.last().map_or(1.4, |p| p.position.y);
    if let Some(lower_pool) = cook.plunge_pools.last() {
        // Gentle Harmonic Cymatic shimmer on the lower plunge basin (never on the vertical waterfall lip)
        water_state.emit_cymatic_calming_pulse(lower_pool.position, 0.55);
    }

    let mut u = make_camera_uniforms(eye, target, 46.0, WIDTH as f32 / HEIGHT as f32, 0.5, 320.0, 2.0);
    let key_dir = Vec3::new(-0.56, 0.58, 0.59).normalize();
    u.key_light_dir = Vec4::from((key_dir, 3.2)).to_array();
    u.key_light_color = [1.0, 0.88, 0.68, 0.90];
    u.light_view_proj = compute_directional_light_vp(Vec3::new(14.0, 10.0, -8.0), 58.0, key_dir).to_cols_array_2d();
    u.shadow_params = [0.0014, 0.08, 0.84, 1.0 / 2048.0];
    u.rim_light_dir = Vec4::from((Vec3::new(0.62, 0.45, -0.64).normalize(), 1.5)).to_array();
    u.rim_light_color = [0.16, 0.86, 0.98, 0.34];
    u.fill_light_dir = Vec4::from((Vec3::new(-0.35, 0.65, -0.66).normalize(), 0.85)).to_array();
    u.fill_light_color = [0.34, 0.54, 0.76, 0.46];
    u.sky_zenith = [0.018, 0.082, 0.25, 0.0];
    u.sky_horizon = [0.18, 0.34, 0.44, 0.0];
    u.sky_ground = [0.028, 0.065, 0.048, 0.44];
    u.fog_params = [0.16, 0.28, 0.38, 0.0020];
    u.fog_height_params = [4.0, 0.032, 0.80, 1.4];
    u.water_params = water_uniforms_from_state(&water_state, pool_y);

    if let Some(lower_pool) = cook.plunge_pools.last() {
        u.point_light_0_pos = [lower_pool.position.x, lower_pool.position.y + 3.0, lower_pool.position.z, 22.0];
        u.point_light_0_color = [0.16, 0.92, 1.0, 2.8];
        u.cymatic_ring = [lower_pool.position.x, lower_pool.position.y + 0.22, lower_pool.position.z, 5.2];
    }
    // Warm sunlight rim/fill highlighting Bramble on the mossy rocky overlook
    u.point_light_1_pos = [bramble_x - 2.2, overlook_top_y + 2.8, bramble_z - 3.2, 12.0];
    u.point_light_1_color = [1.0, 0.88, 0.68, 3.2];

    Ok(SceneData { batches, uniforms: u, pose: Some("bramble_overlook_neptune".into()) })
}

// ============================================================================
// Shot 06: Ahto Pacific Ocean Arcology (Multi-Tier Arcology + Glass Dome + Seamless Neptune Ocean)
// ============================================================================

#[cfg(not(feature = "interactive"))]
fn build_shot_06_ahto_pacific_arcology() -> Result<SceneData, String> {
    let cook = cook_ahto_pacific_arcology().map_err(|e| format!("cook_ahto_pacific_arcology: {e}"))?;
    let ground = &cook.ground;

    let mut opaque = MeshBatch::new_vertex_colored(false);
    let mut translucent = MeshBatch::new_vertex_colored(true);
    translucent.casts_shadow = false;

    // 1. Seamless abyssal seabed underneath the translucent turquoise water
    let ext = 380.0_f32;
    let bed_col = [0.006, 0.025, 0.072, 1.0];
    let bv = |x: f32, z: f32| GpuVertex::new([x, -26.0, z], [0.0, 1.0, 0.0], [0.0, 0.0], bed_col, 0.85, 0.0, 0.0, MAT_ID_TERRAIN_ROCK_MOSS);
    opaque.push_tri(bv(-ext, -ext), bv(ext, ext), bv(ext, -ext));
    opaque.push_tri(bv(-ext, -ext), bv(-ext, ext), bv(ext, ext));

    // 2. Real Multi-Tier Ocean Arcology at (0, 0, 20):
    //    Terraced circular marble/titanium decks, glass atrium dome with meridian ribs,
    //    4 radial starship piers, glowing underwater conduits, and palm bio-terraces!
    let c = Vec3::new(0.0, 0.0, 20.0);
    // Submerged structural foundation skirt & sea-level breakwater terrace
    append_prism_cylinder(&mut opaque, c + Vec3::new(0.0, -5.0, 0.0), 25.5, 22.8, 5.8, 40, [0.42, 0.48, 0.56, 1.0], 0.36, 0.32, 0.0, MAT_ID_STARSHIP_METAL);
    append_prism_cylinder(&mut opaque, c + Vec3::new(0.0, 0.8, 0.0), 20.4, 19.6, 1.0, 36, [0.74, 0.79, 0.84, 1.0], 0.24, 0.18, 0.0, MAT_ID_STARSHIP_METAL);
    append_prism_cylinder(&mut opaque, c + Vec3::new(0.0, 1.8, 0.0), 15.2, 14.5, 1.1, 32, [0.82, 0.86, 0.90, 1.0], 0.20, 0.24, 0.0, MAT_ID_STARSHIP_METAL);
    append_prism_cylinder(&mut opaque, c + Vec3::new(0.0, 2.9, 0.0), 11.4, 10.8, 1.0, 28, [0.86, 0.90, 0.94, 1.0], 0.18, 0.28, 0.0, MAT_ID_STARSHIP_METAL);
    // Glowing cyan architectural terrace accent bands
    append_torus_ring(&mut opaque, c + Vec3::new(0.0, 1.82, 0.0), 19.7, 0.20, 56, 10, [0.12, 0.92, 1.0, 1.0], 0.14, 0.20, 2.6, MAT_ID_EMISSIVE_FX);
    append_torus_ring(&mut opaque, c + Vec3::new(0.0, 2.92, 0.0), 14.6, 0.18, 48, 10, [1.0, 0.76, 0.28, 1.0], 0.16, 0.25, 2.2, MAT_ID_EMISSIVE_FX);

    // Translucent Glass Atrium Dome + 8 Curved Brushed-Titanium Meridian Ribs + Crown Spire!
    append_uv_sphere(&mut translucent, c + Vec3::new(0.0, 3.8, 0.0), Vec3::new(9.8, 8.2, 9.8), 18, 32, [0.24, 0.80, 0.98, 0.36], 0.05, 0.20, 0.35, MAT_ID_EMISSIVE_FX);
    // Inner glowing crystal acoustic core visible inside the glass dome!
    append_prism_cylinder(&mut opaque, c + Vec3::new(0.0, 3.9, 0.0), 2.4, 1.1, 8.2, 12, [0.18, 0.88, 1.0, 1.0], 0.14, 0.30, 1.8, MAT_ID_EMISSIVE_FX);
    // Slender architectural crown spire rising above the dome apex
    append_prism_cylinder(&mut opaque, c + Vec3::new(0.0, 11.4, 0.0), 1.4, 0.28, 9.5, 16, [0.76, 0.82, 0.88, 1.0], 0.16, 0.86, 0.0, MAT_ID_STARSHIP_METAL);
    append_uv_sphere(&mut opaque, c + Vec3::new(0.0, 21.0, 0.0), Vec3::splat(0.55), 10, 14, [0.20, 0.95, 1.0, 1.0], 0.10, 0.10, 4.2, MAT_ID_EMISSIVE_FX);
    // Eight sleek radial structural buttress columns around the atrium dome
    for i in 0..8 {
        let ang = TAU * (i as f32 / 8.0);
        let dir = Vec3::new(ang.cos(), 0.0, ang.sin());
        let p0 = c + dir * 10.6 + Vec3::Y * 3.6;
        let p1 = c + dir * 5.8 + Vec3::Y * 10.6;
        let p2 = c + dir * 1.1 + Vec3::Y * 12.2;
        append_beam_segment(&mut opaque, p0, p1, 0.34, 8, [0.78, 0.83, 0.89, 1.0], 0.0);
        append_beam_segment(&mut opaque, p1, p2, 0.28, 8, [0.78, 0.83, 0.89, 1.0], 0.0);
    }

    // 4 Radial Starship Docking Piers with glowing landing pad beacons & submerged support pylons
    for i in 0..4 {
        let yaw = i as f32 * (PI * 0.5) + PI * 0.25;
        let dir = Vec3::new(yaw.sin(), 0.0, yaw.cos());
        let pier_mid = c + dir * 28.0;
        append_box_mesh(&mut opaque, pier_mid + Vec3::Y * 0.65, Vec3::new(3.4, 0.55, 10.5), yaw, [0.64, 0.69, 0.76, 1.0], 0.30, 0.35, 0.0, MAT_ID_STARSHIP_METAL);
        // Circular starship landing berth at pier tip
        let berth = c + dir * 39.5;
        append_prism_cylinder(&mut opaque, berth - Vec3::Y * 3.5, 6.2, 6.0, 4.4, 24, [0.56, 0.62, 0.70, 1.0], 0.32, 0.42, 0.0, MAT_ID_STARSHIP_METAL);
        append_torus_ring(&mut opaque, berth + Vec3::Y * 0.96, 5.2, 0.16, 32, 8, [0.16, 0.92, 1.0, 1.0], 0.16, 0.20, 2.8, MAT_ID_EMISSIVE_FX);
        // Glowing submerged underwater power conduit running cleanly beneath the waves!
        append_beam_segment(&mut translucent, c + dir * 21.0 - Vec3::Y * 1.4, berth - Vec3::Y * 1.4, 0.35, 8, [0.10, 0.86, 1.0, 0.65], 2.4);
    }

    // Bio-terrace garden wings with real CoastalPalm trees
    for &wing_x in &[-28.0_f32, 28.0_f32] {
        append_prism_cylinder(&mut opaque, Vec3::new(wing_x, -3.0, 20.0), 10.8, 9.6, 3.6, 20, [0.66, 0.71, 0.77, 1.0], 0.30, 0.18, 0.0, MAT_ID_STARSHIP_METAL);
        append_prism_cylinder(&mut opaque, Vec3::new(wing_x, 0.6, 20.0), 8.2, 8.0, 0.18, 20, [0.06, 0.19, 0.06, 1.0], 0.84, 0.0, 0.0, MAT_ID_TERRAIN_ROCK_MOSS);
        // Connecting pedestrian skybridge to main plaza
        let bridge_x = wing_x * 0.68;
        append_box_mesh(&mut opaque, Vec3::new(bridge_x, 0.85, 20.0), Vec3::new(5.0, 0.35, 2.2), 0.0, [0.72, 0.77, 0.83, 1.0], 0.28, 0.30, 0.0, MAT_ID_STARSHIP_METAL);
    }
    let mut palm_cfg = BotanicalTreeConfig::for_species(TreeSpeciesPreset::CoastalPalm);
    palm_cfg.season = TreeSeasonState::Summer;
    palm_cfg.radial_segments = [6, 5, 4, 3];
    let palm_mesh = BotanicalTreeGenerator::generate(&palm_cfg, 0x4148_AA10);
    for tree in &cook.trees {
        let mut tp = Vec3::from_array(tree.position);
        tp.y = 0.72;
        append_botanical_tree_instance(&mut opaque, &palm_mesh, tp, tree.rotation_yaw_deg, tree.scale);
    }

    // 3. Seamless High-Density Neptune Animated Ocean Surface extending ±380 m to horizon fog!
    //    (ZERO floating wireframe rings, ZERO abrupt rectangular ocean slab!)
    let ocean_n = 112usize;
    let base_w = translucent.vertices.len() as u32;
    for gz in 0..=ocean_n {
        let v = gz as f32 / ocean_n as f32;
        // Nonlinear spacing: ultra-dense near arcology, stretching seamlessly out to ±380 m horizon
        let sv = (v - 0.5) * 2.0;
        let z = sv.signum() * (sv.abs().powf(1.55)) * ext;
        for gx in 0..=ocean_n {
            let u = gx as f32 / ocean_n as f32;
            let su = (u - 0.5) * 2.0;
            let x = su.signum() * (su.abs().powf(1.55)) * ext;

            let d_plaza = Vec2::new(x, z - 20.0).length();
            let d_w1 = Vec2::new(x + 28.0, z - 20.0).length();
            let d_w2 = Vec2::new(x - 28.0, z - 20.0).length();
            let min_struct = (d_plaza - 22.4)
                .min(d_w1 - 9.8)
                .min(d_w2 - 9.8);
            let bed_y = if x >= ground.bounds_min_xz[0]
                && x <= ground.bounds_max_xz[0]
                && z >= ground.bounds_min_xz[1]
                && z <= ground.bounds_max_xz[1]
            {
                ground.sample_height(x, z)
            } else {
                -26.0
            };
            let depth = if min_struct < 4.5 {
                min_struct.max(0.08) * 1.15
            } else {
                (-bed_y).max(3.5)
            };
            translucent.vertices.push(GpuVertex {
                position: [x, 0.0, z],
                normal: [0.0, 1.0, 0.0],
                uv: [x * 0.06, z * 0.06],
                color: [0.015, 0.28, 0.46, 0.88],
                mat_params: [0.05, 0.16, 0.0, 0.0],
                extra: [MAT_ID_NEPTUNE_WATER, 0.0, 1.0, depth],
            });
        }
    }
    let stride = (ocean_n + 1) as u32;
    for gz in 0..ocean_n as u32 {
        for gx in 0..ocean_n as u32 {
            let i00 = base_w + gz * stride + gx;
            translucent.indices.extend_from_slice(&[
                i00, i00 + stride, i00 + stride + 1,
                i00, i00 + stride + 1, i00 + 1,
            ]);
        }
    }

    let eye = Vec3::new(38.0, 21.5, -42.0);
    let target = Vec3::new(0.0, 4.5, 18.0);
    let mut u = make_camera_uniforms(eye, target, 44.0, WIDTH as f32 / HEIGHT as f32, 0.5, 480.0, 3.0);
    let key_dir = Vec3::new(0.46, 0.58, -0.67).normalize();
    u.key_light_dir = Vec4::from((key_dir, 3.2)).to_array();
    u.key_light_color = [1.0, 0.94, 0.84, 0.86];
    u.light_view_proj = compute_directional_light_vp(Vec3::new(0.0, 3.0, 20.0), 56.0, key_dir).to_cols_array_2d();
    u.shadow_params = [0.0014, 0.07, 0.82, 1.0 / 2048.0];
    u.rim_light_dir = Vec4::from((Vec3::new(-0.55, 0.35, 0.76).normalize(), 1.5)).to_array();
    u.rim_light_color = [0.20, 0.86, 1.0, 0.32];
    u.fill_light_dir = Vec4::from((Vec3::new(-0.20, 0.88, 0.42).normalize(), 0.75)).to_array();
    u.fill_light_color = [0.34, 0.64, 0.92, 0.44];
    u.sky_zenith = [0.014, 0.10, 0.40, 0.0];
    u.sky_horizon = [0.26, 0.56, 0.72, 0.0];
    u.sky_ground = [0.012, 0.08, 0.20, 0.60];
    u.fog_params = [0.24, 0.52, 0.68, 0.0024];
    u.fog_height_params = [0.0, 0.045, 0.92, 2.2];
    let ahto_water = WaterGameplayState::for_biome(WaterBiomeKind::AhtoDeepOcean);
    u.water_params = water_uniforms_from_state(&ahto_water, 0.0);
    u.cymatic_ring = [0.0, 0.0, 20.0, 26.5];
    u.point_light_0_pos = [0.0, 8.5, 20.0, 24.0];
    u.point_light_0_color = [0.16, 0.94, 1.0, 4.5];

    Ok(SceneData { batches: vec![opaque, translucent], uniforms: u, pose: Some("neptune_arcology_v2".into()) })
}

// ============================================================================
// Shot 07: Helios Dust Canyons (Extended Track, Recessed Oasis, Hovering Star-Skimmer, Twin Suns!)
// ============================================================================

fn build_shot_07_helios_dust_canyons() -> Result<SceneData, String> {
    let cook = cook_helios_dust_canyons().map_err(|e| format!("cook_helios_dust_canyons: {e}"))?;
    let ground = &cook.ground;
    let track = ground
        .corridors
        .first()
        .ok_or_else(|| "Helios Dust cook missing skimmer race corridor".to_string())?;

    let mut opaque = MeshBatch::new_vertex_colored(false);
    let mut translucent = MeshBatch::new_vertex_colored(true);
    translucent.casts_shadow = false;

    // 1. Desert heightfield with MAT_ID_DESERT_SAND wind-rippled dunes & MAT_ID_TERRAIN_ROCK_MOSS canyon slopes
    let gw = ground.grid_w;
    let gh = ground.grid_h;
    let base_v = opaque.vertices.len() as u32;
    for gz in 0..gh {
        let z = ground.bounds_min_xz[1] + gz as f32 * ground.cell_size_m;
        for gx in 0..gw {
            let x = ground.bounds_min_xz[0] + gx as f32 * ground.cell_size_m;
            let h = ground.heights[gz * gw + gx];
            let moist = ground.moisture[gz * gw + gx];
            let n = ground.sample_normal(x, z);
            let slope = 1.0 - n.y.clamp(0.0, 1.0);
            let d_track = track.distance_to_centerline_xz(x, z);

            let golden_dune = Vec3::new(0.45, 0.23, 0.082);
            let pale_crest = Vec3::new(0.65, 0.38, 0.14);
            let canyon_sandstone = Vec3::new(0.24, 0.088, 0.034);
            let track_floor_sand = Vec3::new(0.24, 0.125, 0.055);
            let oasis_sedge = Vec3::new(0.045, 0.155, 0.045);

            let dune_col = golden_dune.lerp(pale_crest, ((h - 1.2) * 0.09).clamp(0.0, 1.0));
            let mut col = dune_col.lerp(canyon_sandstone, (slope * 3.0).clamp(0.0, 0.90));
            let track_blend = (1.0 - ((d_track - (track.half_width_m - 2.0)) / 5.5).clamp(0.0, 1.0)).powf(1.5);
            col = col.lerp(track_floor_sand, track_blend * 0.72);
            let mut rough = 0.88_f32;
            if moist > 0.10 {
                let wet_t = ((moist - 0.10) / 0.65).clamp(0.0, 1.0);
                col = col.lerp(oasis_sedge, wet_t * 0.82);
                rough = (0.86 - wet_t * 0.45).clamp(0.32, 0.88);
            }
            let mat_id = if slope > 0.30 { MAT_ID_TERRAIN_ROCK_MOSS } else { MAT_ID_DESERT_SAND };
            opaque.vertices.push(GpuVertex::new(
                [x, h, z],
                n.to_array(),
                [gx as f32 / gw as f32, gz as f32 / gh as f32],
                [col.x, col.y, col.z, 1.0],
                rough,
                0.02,
                0.0,
                mat_id,
            ));
        }
    }
    for gz in 0..gh - 1 {
        for gx in 0..gw - 1 {
            let i00 = base_v + (gz * gw + gx) as u32;
            opaque.indices.extend_from_slice(&[i00, i00 + gw as u32, i00 + gw as u32 + 1, i00, i00 + gw as u32 + 1, i00 + 1]);
        }
    }

    // 1b. Rolling outer desert dune skirt extending ±420 m seamlessly into sunset horizon fog!
    let ext = 420.0_f32;
    let (mnx, mnz) = (ground.bounds_min_xz[0], ground.bounds_min_xz[1]);
    let (mxx, mxz) = (ground.bounds_max_xz[0], ground.bounds_max_xz[1]);
    let eval_outer_y = |x: f32, z: f32| -> f32 {
        let base = ground.sample_height(x.clamp(mnx, mxx), z.clamp(mnz, mxz));
        let d_out = (x - x.clamp(mnx, mxx)).hypot(z - z.clamp(mnz, mxz));
        let fade = (d_out / 45.0).clamp(0.0, 1.0);
        let far_dunes = 2.2 + 3.4 * (x * 0.025 + z * 0.018).sin() + 1.8 * (x * 0.055 - z * 0.04).cos();
        base * (1.0 - fade) + far_dunes * fade
    };
    let skirt_n = 48usize;
    let skirt_base = opaque.vertices.len() as u32;
    for gz in 0..=skirt_n {
        let z = -ext + (gz as f32 / skirt_n as f32) * (2.0 * ext);
        for gx in 0..=skirt_n {
            let x = -ext + (gx as f32 / skirt_n as f32) * (2.0 * ext);
            let inside = x > mnx + 2.0 && x < mxx - 2.0 && z > mnz + 2.0 && z < mxz - 2.0;
            let y = if inside { -6.0 } else { eval_outer_y(x, z) };
            opaque.vertices.push(GpuVertex::new(
                [x, y, z],
                [0.0, 1.0, 0.0],
                [x * 0.01, z * 0.01],
                [0.42, 0.21, 0.078, 1.0],
                0.88,
                0.0,
                0.0,
                MAT_ID_DESERT_SAND,
            ));
        }
    }
    let s_stride = (skirt_n + 1) as u32;
    for gz in 0..skirt_n as u32 {
        for gx in 0..skirt_n as u32 {
            let i00 = skirt_base + gz * s_stride + gx;
            opaque.indices.extend_from_slice(&[i00, i00 + s_stride, i00 + s_stride + 1, i00, i00 + s_stride + 1, i00 + 1]);
        }
    }

    // 1c. Extended S-Curved Skimmer Racing Track continuing seamlessly at BOTH ends into the far canyon horizon!
    let mut wps: Vec<Vec2> = track.waypoints_xz.iter().map(|&w| Vec2::from_array(w)).collect();
    if wps.len() >= 2 {
        let first = wps[0];
        let second = wps[1];
        let dir0 = (first - second).normalize_or(Vec2::Y);
        let pre1 = first + dir0 * 52.0 + Vec2::new(-16.0, 10.0);
        let pre2 = first + dir0 * 115.0 + Vec2::new(-42.0, 26.0);
        let pre3 = first + dir0 * 185.0 + Vec2::new(-74.0, 48.0);
        wps.insert(0, pre1);
        wps.insert(0, pre2);
        wps.insert(0, pre3);
        let n = wps.len();
        let last = wps[n - 1];
        let prev = wps[n - 2];
        let dir1 = (last - prev).normalize_or(Vec2::NEG_Y);
        wps.push(last + dir1 * 52.0 + Vec2::new(14.0, -8.0));
        wps.push(last + dir1 * 115.0 + Vec2::new(34.0, -22.0));
    }
    let catmull = |p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2, t: f32| -> Vec2 {
        let t2 = t * t;
        let t3 = t2 * t;
        0.5 * ((2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
    };
    let mut track_samples: Vec<(Vec2, Vec2, f32)> = Vec::new();
    let mut accum_dist = 0.0_f32;
    let mut prev_pt: Option<Vec2> = None;
    for seg_i in 0..wps.len().saturating_sub(1) {
        let p0 = wps[seg_i.saturating_sub(1)];
        let p1 = wps[seg_i];
        let p2 = wps[seg_i + 1];
        let p3 = wps[(seg_i + 2).min(wps.len() - 1)];
        let steps = 18usize;
        let start_s = if seg_i == 0 { 0 } else { 1 };
        for s in start_s..=steps {
            let t = s as f32 / steps as f32;
            let pt = catmull(p0, p1, p2, p3, t);
            let pt_next = catmull(p0, p1, p2, p3, (t + 0.02).min(1.0));
            let pt_prev = catmull(p0, p1, p2, p3, (t - 0.02).max(0.0));
            let tang = (pt_next - pt_prev).normalize_or(p2 - p1).normalize_or(Vec2::X);
            let right = Vec2::new(-tang.y, tang.x);
            if let Some(pp) = prev_pt {
                accum_dist += pt.distance(pp);
            }
            prev_pt = Some(pt);
            track_samples.push((pt, right, accum_dist));
        }
    }
    let ribbon_cross = 14usize;
    let ribbon_base = opaque.vertices.len() as u32;
    let ribbon_half_w = track.half_width_m;
    for &(center_xz, right, dist_m) in &track_samples {
        for cs in 0..=ribbon_cross {
            let u_frac = cs as f32 / ribbon_cross as f32;
            let lat = (u_frac - 0.5) * 2.0;
            let p_xz = center_xz + right * (lat * ribbon_half_w);
            let inside = p_xz.x >= mnx && p_xz.x <= mxx && p_xz.y >= mnz && p_xz.y <= mxz;
            let gy = if inside {
                ground.sample_height(p_xz.x, p_xz.y)
            } else {
                eval_outer_y(p_xz.x, p_xz.y)
            };
            let lift = 0.08 * (1.0 - lat.abs().powf(3.0)) - 0.02 * lat.abs().powf(4.0);
            let n = if inside { ground.sample_normal(p_xz.x, p_xz.y) } else { Vec3::Y };
            let hardpack = Vec3::new(0.20, 0.105, 0.058);
            let lane_groove = Vec3::new(0.32, 0.175, 0.095);
            let border_stripe = Vec3::new(0.70, 0.42, 0.16);
            let groove = ((-((lat.abs() - 0.35) / 0.16).powi(2)).exp()) * 0.55;
            let edge_band: f32 = if lat.abs() > 0.86 && lat.abs() < 0.96 { 0.85 } else { 0.0 };
            let dash: f32 = if lat.abs() < 0.04 && ((dist_m * 0.18).sin() > 0.25) { 0.65 } else { 0.0 };
            let col = hardpack
                .lerp(lane_groove, groove)
                .lerp(border_stripe, (edge_band + dash).clamp(0.0, 1.0));
            opaque.vertices.push(GpuVertex::new(
                [p_xz.x, gy + lift, p_xz.y],
                n.to_array(),
                [u_frac, dist_m * 0.08],
                [col.x, col.y, col.z, 1.0],
                0.86,
                0.02,
                dash * 0.14,
                MAT_ID_DESERT_SAND,
            ));
        }
    }
    let r_stride = (ribbon_cross + 1) as u32;
    for s in 0..track_samples.len().saturating_sub(1) {
        let r0 = ribbon_base + s as u32 * r_stride;
        let r1 = r0 + r_stride;
        for c in 0..ribbon_cross as u32 {
            opaque.indices.extend_from_slice(&[r0 + c, r1 + c, r1 + c + 1, r0 + c, r1 + c + 1, r0 + c + 1]);
        }
    }

    // 2. Skimmer Race Pylons along the canyon corridor
    for seg in track.waypoints_xz.windows(2) {
        let a = Vec2::from_array(seg[0]);
        let b = Vec2::from_array(seg[1]);
        let dir = (b - a).normalize_or(Vec2::X);
        let right = Vec2::new(-dir.y, dir.x);
        for &frac in &[0.22_f32, 0.72_f32] {
            let center_xz = a.lerp(b, frac);
            for &side in &[-1.0_f32, 1.0_f32] {
                let p_xz = center_xz + right * (side * (track.half_width_m + 1.2));
                if p_xz.x.abs() > 62.0 || p_xz.y.abs() > 62.0 {
                    continue;
                }
                let gy = ground.sample_height(p_xz.x, p_xz.y);
                let p = Vec3::new(p_xz.x, gy - 0.35, p_xz.y);
                append_prism_cylinder(&mut opaque, p, 0.50, 0.30, 3.2, 8, [0.15, 0.13, 0.12, 1.0], 0.44, 0.68, 0.0, MAT_ID_STARSHIP_METAL);
                let beacon_col = if side > 0.0 { [0.12, 0.90, 1.0, 1.0] } else { [1.0, 0.50, 0.10, 1.0] };
                append_torus_ring(&mut opaque, p + Vec3::Y * 3.05, 0.38, 0.095, 16, 8, beacon_col, 0.16, 0.20, 2.8, MAT_ID_EMISSIVE_FX);
            }
        }
    }

    // 3. Sleek Hovering Star-Skimmer carving along the canyon track with glowing plasma wake & dust trail!
    if let Some(&(skim_xz, skim_right, _)) = track_samples.get(track_samples.len() / 2) {
        let skim_fwd_2d = Vec2::new(skim_right.y, -skim_right.x).normalize_or(Vec2::Y);
        let skim_yaw = skim_fwd_2d.x.atan2(skim_fwd_2d.y);
        let gy = ground.sample_height(skim_xz.x, skim_xz.y);
        let sp = Vec3::new(skim_xz.x, gy + 1.35, skim_xz.y);
        // Sculpted crimson/chrome racing hull + twin forward turbine nacelles + canopy
        append_box_mesh(&mut opaque, sp, Vec3::new(1.05, 0.42, 3.2), skim_yaw, [0.84, 0.18, 0.14, 1.0], 0.24, 0.72, 0.0, MAT_ID_STARSHIP_METAL);
        append_box_mesh(&mut opaque, sp + Vec3::Y * 0.48, Vec3::new(0.72, 0.30, 1.35), skim_yaw, [0.12, 0.22, 0.34, 1.0], 0.08, 0.85, 0.20, MAT_ID_STARSHIP_METAL);
        let fwd3 = Vec3::new(skim_fwd_2d.x, 0.0, skim_fwd_2d.y);
        let rgt3 = Vec3::new(skim_right.x, 0.0, skim_right.y);
        for &sx in &[-1.35_f32, 1.35] {
            let nac = sp + rgt3 * sx + fwd3 * 0.75;
            append_box_mesh(&mut opaque, nac, Vec3::new(0.36, 0.32, 2.2), skim_yaw, [0.76, 0.80, 0.86, 1.0], 0.20, 0.88, 0.0, MAT_ID_STARSHIP_METAL);
            // Glowing cyan thruster tail plume
            let tail = nac - fwd3 * 2.25;
            append_beam_segment(&mut translucent, tail, tail - fwd3 * 4.5, 0.22, 10, [0.16, 0.94, 1.0, 0.72], 4.5);
        }
        // Sunlit warm dust plume kicking up behind the Star-Skimmer!
        for k in 1..=6 {
            let d = k as f32;
            let dp = sp - fwd3 * (2.6 + d * 2.4) - Vec3::Y * (0.85 - d * 0.08) + rgt3 * ((d * 1.7).sin() * 0.55);
            let rad = 0.75 + d * 0.42;
            append_uv_sphere(&mut translucent, dp, Vec3::new(rad * 1.2, rad * 0.55, rad * 1.2), 8, 12, [0.76, 0.46, 0.20, (0.34 - d * 0.045).max(0.06)], 0.95, 0.0, 0.08, MAT_ID_DESERT_SAND);
        }
    }

    // 4. Natural Recessed Desert Spring Oasis (ZERO exposed black pedestal!)
    let oasis_cx = -34.0_f32;
    let oasis_cz = -26.0_f32;
    let oasis_y = ground.sample_height(oasis_cx, oasis_cz);
    let mut rock_ring_cfg = RockForgeConfig::preset(RockArchetype::LayeredSandstone, 1.0, 0.85, 0x0A51_570E);
    rock_ring_cfg.subdivisions = 8;
    let oasis_stone = RockForgeGenerator::build(&rock_ring_cfg).expect("oasis stone");
    // Ring of grounded warm sandstone boulders hugging the terrain slope naturally around the spring!
    for i in 0..10 {
        let ang = TAU * (i as f32 / 10.0) + 0.2;
        let bx = oasis_cx + 4.4 * ang.cos();
        let bz = oasis_cz + 4.4 * ang.sin();
        let by = ground.sample_height(bx, bz) - 0.65;
        append_rock_mesh_instance(
            &mut opaque,
            &oasis_stone,
            Vec3::new(bx, by, bz),
            ang.to_degrees(),
            1.65,
            0.95,
            Vec3::new(0.32, 0.14, 0.06),
            Vec3::new(0.18, 0.20, 0.08),
            0.22,
        );
    }
    // Natural recessed Neptune spring water sheet flush with terrain slope
    let spring_base = translucent.vertices.len() as u32;
    translucent.vertices.push(GpuVertex {
        position: [oasis_cx, oasis_y + 0.08, oasis_cz],
        normal: [0.0, 1.0, 0.0],
        uv: [0.5, 0.5],
        color: [0.02, 0.38, 0.44, 0.90],
        mat_params: [0.05, 0.18, 0.0, 0.0],
        extra: [MAT_ID_NEPTUNE_WATER, 0.0, 0.35, 1.2],
    });
    let segs = 20usize;
    for i in 0..segs {
        let ang = TAU * (i as f32 / segs as f32);
        let px = oasis_cx + 4.1 * ang.cos();
        let pz = oasis_cz + 4.1 * ang.sin();
        let py = ground.sample_height(px, pz).min(oasis_y + 0.06);
        translucent.vertices.push(GpuVertex {
            position: [px, py, pz],
            normal: [0.0, 1.0, 0.0],
            uv: [0.5 + 0.5 * ang.cos(), 0.5 + 0.5 * ang.sin()],
            color: [0.03, 0.42, 0.46, 0.84],
            mat_params: [0.05, 0.18, 0.0, 0.0],
            extra: [MAT_ID_NEPTUNE_WATER, 0.0, 0.35, 0.25],
        });
    }
    for i in 0..segs as u32 {
        let next = (i + 1) % segs as u32;
        translucent.indices.extend_from_slice(&[spring_base, spring_base + 1 + i, spring_base + 1 + next]);
    }

    // 5. Real RockForge LayeredSandstone Mesas + Distant Horizon Buttes framing the extended track!
    let mesa_variants: Vec<RockForgeMesh> = (0..3u64)
        .map(|k| {
            let mut cfg = RockForgeConfig::preset(RockArchetype::LayeredSandstone, 1.0, 1.45, 0x4845_5A1D ^ (k * 811));
            cfg.subdivisions = 12;
            RockForgeGenerator::build(&cfg).expect("valid layered sandstone mesa")
        })
        .collect();
    for (idx, rock) in cook.rocks.iter().enumerate() {
        let proto = &mesa_variants[idx % mesa_variants.len()];
        let rx = rock.position[0];
        let rz = rock.position[2];
        let gy = ground.sample_height(rx, rz);
        append_rock_mesh_instance(
            &mut opaque,
            proto,
            Vec3::new(rx, gy - rock.height_m * 0.26, rz),
            rock.rotation_yaw_deg,
            rock.radius_m * 1.18,
            rock.height_m * 0.90,
            Vec3::new(0.28, 0.095, 0.038),
            Vec3::new(0.56, 0.28, 0.10),
            0.05,
        );
    }
    // Distant Monument-Valley horizon canyon mesas seamlessly framing where the track curves into sunset mist!
    let distant_mesas: [(f32, f32, f32, f32, f32); 5] = [
        (-85.0, 108.0, 26.0, 34.0, 22.0),
        (-12.0, 138.0, 32.0, 42.0, -35.0),
        (58.0, 112.0, 24.0, 30.0, 60.0),
        (-125.0, 64.0, 22.0, 28.0, 12.0),
        (96.0, 68.0, 22.0, 26.0, -18.0),
    ];
    for (idx, &(mx, mz, mr, mh, myaw)) in distant_mesas.iter().enumerate() {
        let proto = &mesa_variants[idx % mesa_variants.len()];
        let my = eval_outer_y(mx, mz) - mh * 0.22;
        append_rock_mesh_instance(
            &mut opaque,
            proto,
            Vec3::new(mx, my, mz),
            myaw,
            mr,
            mh,
            Vec3::new(0.28, 0.095, 0.038),
            Vec3::new(0.54, 0.26, 0.10),
            0.04,
        );
    }

    // 6. Desert Oasis CoastalPalms rooted flush into the sand around the recessed spring!
    let mut palm_cfg = BotanicalTreeConfig::for_species(TreeSpeciesPreset::CoastalPalm);
    palm_cfg.season = TreeSeasonState::Summer;
    palm_cfg.radial_segments = [6, 5, 4, 3];
    let palm_mesh = BotanicalTreeGenerator::generate(&palm_cfg, 0x4845_0A51);
    for tree in &cook.trees {
        let mut tp = Vec3::from_array(tree.position);
        tp.y = ground.sample_height(tp.x, tp.z) - 0.35;
        append_botanical_tree_instance(&mut opaque, &palm_mesh, tp, tree.rotation_yaw_deg, tree.scale * 1.15);
    }

    let eye = Vec3::new(45.0, 22.5, -55.0);
    let target = Vec3::new(-12.0, 6.2, 12.0);
    let mut u = make_camera_uniforms(eye, target, 46.0, WIDTH as f32 / HEIGHT as f32, 0.5, 480.0, 4.0);
    let key_dir = Vec3::new(-0.58, 0.20, 0.79).normalize();
    u.key_light_dir = Vec4::from((key_dir, 3.4)).to_array();
    u.key_light_color = [1.0, 0.78, 0.48, 0.94];
    u.light_view_proj = compute_directional_light_vp(Vec3::new(-6.0, 4.0, 0.0), 74.0, key_dir).to_cols_array_2d();
    u.shadow_params = [0.0014, 0.08, 0.85, 1.0 / 2048.0];
    u.fill_light_dir = Vec4::from((Vec3::new(0.66, 0.55, -0.51).normalize(), 1.05)).to_array();
    u.fill_light_color = [0.52, 0.68, 0.95, 0.42];
    u.rim_light_dir = Vec4::from((Vec3::new(-0.74, 0.36, 0.56).normalize(), 1.55)).to_array();
    u.rim_light_color = [1.0, 0.55, 0.22, 0.30];
    u.sky_zenith = [0.015, 0.065, 0.26, 0.0];
    u.sky_horizon = [0.46, 0.21, 0.08, 0.0];
    u.sky_ground = [0.24, 0.11, 0.045, 0.86];
    u.fog_params = [0.42, 0.21, 0.09, 0.0024];
    u.fog_height_params = [1.0, 0.032, 0.90, 1.8];
    u.point_light_0_pos = [oasis_cx, oasis_y + 2.4, oasis_cz, 14.0];
    u.point_light_0_color = [0.12, 0.84, 0.88, 1.8];

    Ok(SceneData { batches: vec![opaque, translucent], uniforms: u, pose: Some("twin_suns_star_skimmer".into()) })
}

// ============================================================================
// Shot 08: Real Textured PBR Hero Party (Mutan + Star Light + Bramble)
// ============================================================================

fn build_shot_08_starlight_genny_party(
    mutan_path: &Path,
    starlight_path: &Path,
    sasquatch_path: &Path,
) -> Result<SceneData, String> {
    let mut stage = MeshBatch::new_vertex_colored(false);

    // Wide brushed-titanium Platinum Dove stage deck plinth with glowing cyan/magenta concert rings
    append_prism_cylinder(&mut stage, Vec3::new(0.0, -0.18, 0.0), 3.1, 2.95, 0.18, 24, [0.12, 0.14, 0.19, 1.0], 0.30, 0.68, 0.0, MAT_ID_STARSHIP_METAL);
    append_prism_cylinder(&mut stage, Vec3::new(0.0, -0.34, 0.0), 3.55, 3.25, 0.16, 24, [0.07, 0.08, 0.12, 1.0], 0.42, 0.52, 0.0, MAT_ID_STARSHIP_METAL);
    append_torus_ring(&mut stage, Vec3::new(0.0, -0.01, 0.0), 2.98, 0.032, 64, 12, [0.16, 0.94, 1.0, 1.0], 0.14, 0.20, 3.2, MAT_ID_EMISSIVE_FX);
    append_torus_ring(&mut stage, Vec3::new(0.0, -0.17, 0.0), 3.28, 0.026, 64, 12, [0.96, 0.28, 0.78, 1.0], 0.16, 0.20, 2.8, MAT_ID_EMISSIVE_FX);

    let mut batches = vec![stage];

    // Left: REAL authored Mutan robot (`chime01_mutan.glb`, exact 0.8225 m tall, grounded at y=0, SharedAnimIdle!)
    let mutan = load_glb_render_model(
        mutan_path,
        0.22,
        true,
        true,
        GlbPoseConfig::SharedAnimIdle(SharedAnimIdleConfig {
            arm_drop_scale: 0.98,
            clavicle_share: 0.16,
            elbow_bend_rad: 0.24,
            head_yaw_rad: -0.06,
            head_pitch_rad: -0.04,
        }),
    )?;
    let mutan_h = (mutan.max.y - mutan.min.y).max(0.25);
    let mutan_pose = mutan.pose_label;
    batches.extend(mutan.translated_scaled(Vec3::new(-0.92, 0.0, 0.24), 0.8225 / mutan_h));

    // Center: REAL authored Star Light (`star_light_jem.glb`, exact 1.7000 m tall, grounded at y=0, SharedAnimIdle!)
    let star_light = load_glb_render_model(
        starlight_path,
        0.06,
        true,
        true,
        GlbPoseConfig::SharedAnimIdle(SharedAnimIdleConfig {
            arm_drop_scale: 1.08,
            clavicle_share: 0.16,
            elbow_bend_rad: 0.22,
            head_yaw_rad: -0.04,
            head_pitch_rad: -0.02,
        }),
    )?;
    let star_h = (star_light.max.y - star_light.min.y).max(0.5);
    let star_pose = star_light.pose_label;
    batches.extend(star_light.translated_scaled(Vec3::new(-0.08, 0.0, 0.14), 1.70 / star_h));

    // Right: REAL Bramble Sasquatch (`bramble_sasquatch.glb`, exact 2.02 m tall, grounded at y=0, SharedAnimIdle!)
    let bramble = load_glb_render_model(
        sasquatch_path,
        -0.20,
        true,
        true,
        GlbPoseConfig::SharedAnimIdle(SharedAnimIdleConfig {
            arm_drop_scale: 0.87,
            clavicle_share: 0.18,
            elbow_bend_rad: 0.28,
            head_yaw_rad: -0.08,
            head_pitch_rad: -0.02,
        }),
    )?;
    let bramble_h = (bramble.max.y - bramble.min.y).max(0.5);
    let bramble_pose = bramble.pose_label;
    batches.extend(bramble.translated_scaled(Vec3::new(0.88, 0.0, -0.10), 2.02 / bramble_h));

    // Full-body hero framing on the starfield stage platform showing Mutan (0.8225 m left),
    // Star Light (1.70 m center), and Bramble (2.02 m right) grounded with PCF shadows & rim lighting!
    let eye = Vec3::new(-0.04, 1.16, 4.18);
    let target = Vec3::new(-0.02, 0.96, 0.04);
    let mut u = make_camera_uniforms(eye, target, 34.0, WIDTH as f32 / HEIGHT as f32, 0.05, 60.0, 0.0);
    let key_dir = Vec3::new(0.36, 0.56, 0.75).normalize();
    u.key_light_dir = Vec4::from((key_dir, 2.75)).to_array();
    u.key_light_color = [1.0, 0.92, 0.84, 0.96];
    u.light_view_proj = compute_directional_light_vp(Vec3::new(0.0, 0.95, 0.0), 3.4, key_dir).to_cols_array_2d();
    u.shadow_params = [0.0012, 0.014, 0.82, 1.0 / 2048.0];
    u.rim_light_dir = Vec4::from((Vec3::new(-0.72, 0.40, -0.56).normalize(), 2.4)).to_array();
    u.rim_light_color = [0.96, 0.28, 0.84, 0.68];
    u.fill_light_dir = Vec4::from((Vec3::new(-0.36, 0.26, 0.90).normalize(), 1.05)).to_array();
    u.fill_light_color = [0.68, 0.84, 1.0, 0.54];
    u.sky_zenith = [0.006, 0.010, 0.036, 0.45];
    u.sky_horizon = [0.022, 0.026, 0.072, 0.82];
    u.sky_ground = [0.010, 0.010, 0.026, 0.0];
    u.point_light_0_pos = [-1.45, 1.05, 1.25, 4.2];
    u.point_light_0_color = [0.16, 0.94, 1.0, 1.65];
    u.point_light_1_pos = [1.55, 1.65, 1.25, 4.5];
    u.point_light_1_color = [1.0, 0.48, 0.82, 1.45];
    u.point_light_2_pos = [-0.15, 1.55, 1.85, 4.6];
    u.point_light_2_color = [1.0, 0.92, 0.84, 1.40];

    Ok(SceneData {
        batches,
        uniforms: u,
        pose: Some(format!(
            "real_glb_party_mutan({mutan_pose})_starlight({star_pose})_bramble({bramble_pose})"
        )),
    })
}

// ============================================================================
// Promoted Foreplay AAA Engine Renderers for Shots 05 (Rainline) & 06 (Fernbank Island)
// ============================================================================

#[cfg(feature = "interactive")]
struct PromotedShotCapture {
    title: String,
    engine: String,
    pose: Option<String>,
    image: ImageBuffer<Rgba<u8>, Vec<u8>>,
    vertex_count: usize,
    triangle_count: usize,
    cpu_prep_ms: f64,
    gpu_render_ms: f64,
}

#[cfg(feature = "interactive")]
fn srgb_f32_to_linear(s: f32) -> f32 {
    let s = s.clamp(0.0, 1.0);
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

#[cfg(feature = "interactive")]
fn srgb_u8_to_linear(v: u8) -> f32 {
    srgb_f32_to_linear(f32::from(v) / 255.0)
}

#[cfg(feature = "interactive")]
fn sample_rgba_linear(rgba: &[u8], width: u32, height: u32, uv: [f32; 2]) -> [f32; 3] {
    if width == 0 || height == 0 || rgba.len() < (width as usize * height as usize * 4) {
        return [0.75, 0.78, 0.82];
    }
    let u = uv[0].rem_euclid(1.0);
    let v = uv[1].rem_euclid(1.0);
    let fx = u * (width.saturating_sub(1)) as f32;
    let fy = v * (height.saturating_sub(1)) as f32;
    let x0 = (fx.floor() as u32).min(width - 1);
    let y0 = (fy.floor() as u32).min(height - 1);
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let tx = (fx - fx.floor()).clamp(0.0, 1.0);
    let ty = (fy - fy.floor()).clamp(0.0, 1.0);

    let px = |x: u32, y: u32| -> [f32; 3] {
        let idx = ((y * width + x) * 4) as usize;
        [
            srgb_u8_to_linear(rgba[idx]),
            srgb_u8_to_linear(rgba[idx + 1]),
            srgb_u8_to_linear(rgba[idx + 2]),
        ]
    };
    let c00 = px(x0, y0);
    let c10 = px(x1, y0);
    let c01 = px(x0, y1);
    let c11 = px(x1, y1);
    let mut out = [0.0_f32; 3];
    for ch in 0..3 {
        let top = c00[ch] * (1.0 - tx) + c10[ch] * tx;
        let bot = c01[ch] * (1.0 - tx) + c11[ch] * tx;
        out[ch] = top * (1.0 - ty) + bot * ty;
    }
    out
}

#[cfg(feature = "interactive")]
#[allow(dead_code)]
enum RainlineActorSource<'a> {
    Glb(&'a LoadedGlbModel),
    Cooked(&'a CookedMeshCache),
}

/// Converts a cooked/GLB hero or `persona_cast` synthesized character into a `foreplay_player::rainline::Mesh`.
///
/// Uses Rainline surface `74` (`m = Material(v.color, face, 0.79)` in `environment.wgsl`),
/// which shades exact linear vertex albedo under Rainline's 2048² directional shadow map,
/// forest bounce lighting, and contact AO without overwriting colors with rock/bark textures.
#[cfg(feature = "interactive")]
fn cooked_or_persona_to_rainline_mesh(
    source: RainlineActorSource<'_>,
    world_pos: Vec3,
    yaw_rad: f32,
    target_height_m: Option<f32>,
    surface: u32,
) -> foreplay_player::rainline::Mesh {
    let rot = Quat::from_rotation_y(yaw_rad);
    let mut out = foreplay_player::rainline::Mesh::default();

    match source {
        RainlineActorSource::Glb(model) => {
            let src_h = (model.max.y - model.min.y).max(0.25);
            let scale = target_height_m.map_or(1.0, |h| h / src_h);
            let base_y = model.min.y;
            for batch in &model.batches {
                let base_idx = out.vertices.len() as u32;
                let albedo = batch.textures.albedo.as_ref();
                for v in &batch.vertices {
                    let local = Vec3::new(
                        v.position[0] * scale,
                        (v.position[1] - base_y) * scale,
                        v.position[2] * scale,
                    );
                    let wp = world_pos + rot * local;
                    let wn = (rot * Vec3::from_array(v.normal)).normalize_or(Vec3::Y);
                    let tex_rgb = albedo.map_or([1.0, 1.0, 1.0], |img| {
                        sample_rgba_linear(&img.pixels, img.width, img.height, v.uv)
                    });
                    let rgb = [
                        (tex_rgb[0] * v.color[0]).clamp(0.0, 1.0),
                        (tex_rgb[1] * v.color[1]).clamp(0.0, 1.0),
                        (tex_rgb[2] * v.color[2]).clamp(0.0, 1.0),
                    ];
                    out.vertices
                        .push(foreplay_player::rainline::Vertex::new(wp, wn, rgb, surface));
                }
                for &idx in &batch.indices {
                    out.indices.push(base_idx + idx);
                }
            }
        }
        RainlineActorSource::Cooked(cooked) => {
            let mut min_p = Vec3::splat(f32::INFINITY);
            let mut max_p = Vec3::splat(f32::NEG_INFINITY);
            for &p in &cooked.positions {
                let v = Vec3::from_array(p);
                min_p = min_p.min(v);
                max_p = max_p.max(v);
            }
            let cx = 0.5 * (min_p.x + max_p.x);
            let cz = 0.5 * (min_p.z + max_p.z);
            let src_h = (max_p.y - min_p.y).max(0.25);
            let scale = target_height_m.map_or(1.0, |h| h / src_h);
            for i in 0..cooked.positions.len() {
                let p = cooked.positions[i];
                let local = Vec3::new(
                    (p[0] - cx) * scale,
                    (p[1] - min_p.y) * scale,
                    (p[2] - cz) * scale,
                );
                let wp = world_pos + rot * local;
                let n = cooked.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
                let wn = (rot * Vec3::from_array(n)).normalize_or(Vec3::Y);
                let uv = cooked.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
                let rgb = sample_rgba_linear(
                    &cooked.albedo_rgba,
                    cooked.albedo_width,
                    cooked.albedo_height,
                    uv,
                );
                out.vertices
                    .push(foreplay_player::rainline::Vertex::new(wp, wn, rgb, surface));
            }
            out.indices.extend_from_slice(&cooked.indices);
        }
    }

    out
}

/// Shot 05: Waldaria River Waterfall powered directly by promoted `foreplay_player::rainline`
/// (Hornbeam/beech botanical forest, 1K PBR mossy RockForge boulders, Causeway roads, AND
/// GPU Neptune waterfall streaks + plunge-pool boil + billowing spray + Jerlov creek optics),
/// with REAL authored GLB heroes: Bramble Sasquatch (2.02 m), Star Light Jem (1.70 m),
/// and Mutan Chime-01 (0.8225 m) grounded cleanly on the sunlit mossy creek bank.
#[cfg(feature = "interactive")]
fn render_shot_05_rainline_waldaria(
    mutan_path: &Path,
    starlight_path: &Path,
    sasquatch_path: &Path,
) -> Result<PromotedShotCapture, String> {
    use foreplay_player::rainline;

    // Rainline surface 74u = pure exact vertex-color matte shading with 2048² shadows & forest bounce.
    const RAINLINE_VERTEX_MATTE_SURFACE: u32 = 74;

    let prep_t0 = Instant::now();
    let world = rainline::World::build_default()?;

    // Load all 3 REAL authored character GLBs in relaxed lowered-arm SharedAnimIdle stance (ZERO T-pose!)
    let bramble_model = load_glb_render_model(
        sasquatch_path,
        0.0,
        true,
        true,
        GlbPoseConfig::SharedAnimIdle(SharedAnimIdleConfig {
            arm_drop_scale: 0.87,
            clavicle_share: 0.18,
            elbow_bend_rad: 0.28,
            head_yaw_rad: -0.14,
            head_pitch_rad: -0.02,
        }),
    )?;
    let star_light_model = load_glb_render_model(
        starlight_path,
        0.0,
        true,
        true,
        GlbPoseConfig::SharedAnimIdle(SharedAnimIdleConfig {
            arm_drop_scale: 1.08,
            clavicle_share: 0.16,
            elbow_bend_rad: 0.22,
            head_yaw_rad: -0.10,
            head_pitch_rad: -0.02,
        }),
    )?;
    let mutan_model = load_glb_render_model(
        mutan_path,
        0.0,
        true,
        true,
        GlbPoseConfig::SharedAnimIdle(SharedAnimIdleConfig {
            arm_drop_scale: 0.98,
            clavicle_share: 0.16,
            elbow_bend_rad: 0.24,
            head_yaw_rad: 0.08,
            head_pitch_rad: -0.03,
        }),
    )?;

    // Camera framed on Rainline's iconic ravine plunge-pool waterfall vista showcasing the roaring
    // Neptune waterfall, billowing mist, refractive creek, mossy boulders, lush Hornbeam/beech
    // canopy, AND the grounded real-GLB party on the sunlit right bank!
    let view = rainline::View {
        eye: Vec3::new(4.35, 3.22, -5.60),
        target: Vec3::new(-2.35, 3.05, -22.6),
        fov: 52.0,
    };

    // Ground all three heroes cleanly on Rainline's sunlit right (+X) mossy creek bank via
    // `rainline::World::sample_terrain_height(x, z)` with 100% unobstructed full-body silhouettes.
    let mutan_xz = (2.52_f32, -12.50_f32);
    let star_xz = (3.24_f32, -12.88_f32);
    let bramble_xz = (4.26_f32, -13.26_f32);

    let mutan_y = rainline::World::sample_terrain_height(mutan_xz.0, mutan_xz.1) - 0.02;
    let star_y = rainline::World::sample_terrain_height(star_xz.0, star_xz.1) - 0.02;
    let bramble_y = rainline::World::sample_terrain_height(bramble_xz.0, bramble_xz.1) - 0.03;

    println!(
        "  [Rainline 05] eye={:?} target={:?} fov={} | bank heights: Mutan=({:.2},{:.2},{:.2}) StarLight=({:.2},{:.2},{:.2}) Bramble=({:.2},{:.2},{:.2}) river_y={:.2}",
        view.eye,
        view.target,
        view.fov,
        mutan_xz.0,
        mutan_y,
        mutan_xz.1,
        star_xz.0,
        star_y,
        star_xz.1,
        bramble_xz.0,
        bramble_y,
        bramble_xz.1,
        rainline::World::sample_river_surface(star_xz.0, star_xz.1),
    );

    let mut party_mesh = rainline::Mesh::default();
    party_mesh.append(cooked_or_persona_to_rainline_mesh(
        RainlineActorSource::Glb(&bramble_model),
        Vec3::new(bramble_xz.0, bramble_y, bramble_xz.1),
        -0.42,
        Some(2.02),
        RAINLINE_VERTEX_MATTE_SURFACE,
    ));
    party_mesh.append(cooked_or_persona_to_rainline_mesh(
        RainlineActorSource::Glb(&star_light_model),
        Vec3::new(star_xz.0, star_y, star_xz.1),
        -0.36,
        Some(1.70),
        RAINLINE_VERTEX_MATTE_SURFACE,
    ));
    party_mesh.append(cooked_or_persona_to_rainline_mesh(
        RainlineActorSource::Glb(&mutan_model),
        Vec3::new(mutan_xz.0, mutan_y, mutan_xz.1),
        -0.25,
        Some(0.8225),
        RAINLINE_VERTEX_MATTE_SURFACE,
    ));
    party_mesh.validate()?;
    let party_verts = party_mesh.vertices.len();
    let party_tris = party_mesh.indices.len() / 3;
    let world_verts = world.solid_vertex_count() + world.water_vertex_count();
    let cpu_prep_ms = prep_t0.elapsed().as_secs_f64() * 1000.0;

    let gpu_t0 = Instant::now();
    let mut gfx = rainline::Graphics::offscreen(&world, WIDTH, HEIGHT)?;
    gfx.set_walk_body(&party_mesh);
    let image = gfx.capture(view, 3.2)?;
    let gpu_render_ms = gpu_t0.elapsed().as_secs_f64() * 1000.0;

    Ok(PromotedShotCapture {
        title: "Waldaria River Waterfall (foreplay_player::rainline + Neptune GPU Waterfall + Real GLB Mutan, Star Light & Bramble)".to_string(),
        engine: "foreplay_player::rainline + Neptune GPU Waterfall".to_string(),
        pose: Some(format!(
            "rainline_neptune_real_glb_party_eye({:.2},{:.2},{:.2})_party_tris{}",
            view.eye.x, view.eye.y, view.eye.z, party_tris
        )),
        image,
        vertex_count: world_verts + party_verts,
        triangle_count: (world_verts / 2) + party_tris,
        cpu_prep_ms,
        gpu_render_ms,
    })
}

/// Converts a `CookedMeshCache` (e.g. the 30k-tri `platinum_dove_exterior.glb`) into Fernbank Island
/// `IslandVertex` + triangle indices with true baked metallic linear albedo + glowing stern thruster cones.
#[cfg(feature = "interactive")]
fn cooked_dove_to_fernbank_prop(
    cooked: &CookedMeshCache,
    target_length_m: f32,
) -> (Vec<foreplay_player::fernbank_island::types::IslandVertex>, Vec<u32>) {
    use foreplay_player::fernbank_island::types::{
        IslandVertex, MAT_EMISSIVE_CYAN, MAT_VEHICLE_PAINT, rgba_u8,
    };

    let mut min_p = Vec3::splat(f32::INFINITY);
    let mut max_p = Vec3::splat(f32::NEG_INFINITY);
    for &p in &cooked.positions {
        let v = Vec3::from_array(p);
        min_p = min_p.min(v);
        max_p = max_p.max(v);
    }
    let center = 0.5 * (min_p + max_p);
    let span = (max_p - min_p).max_element().max(0.25);
    let scale = target_length_m / span;

    let mut verts = Vec::with_capacity(cooked.positions.len() + 64);
    let mut indices = Vec::with_capacity(cooked.indices.len() + 120);

    let stern_x_thresh = max_p.x - 0.14 * span;
    let (mut port_sum, mut port_n) = (Vec3::ZERO, 0usize);
    let (mut stbd_sum, mut stbd_n) = (Vec3::ZERO, 0usize);

    for i in 0..cooked.positions.len() {
        let raw_p = Vec3::from_array(cooked.positions[i]);
        let p = (raw_p - center) * scale;
        let n = cooked
            .normals
            .get(i)
            .copied()
            .map(Vec3::from_array)
            .unwrap_or(Vec3::Y)
            .normalize_or(Vec3::Y);
        let uv = cooked.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
        let lin = sample_rgba_linear(
            &cooked.albedo_rgba,
            cooked.albedo_width,
            cooked.albedo_height,
            uv,
        );
        // Slightly lift metallic reflectance so the gleaming platinum hull catches coastal sunlight
        let pack = rgba_u8(
            ((lin[0] * 1.15).clamp(0.0, 1.0) * 255.0).round() as u8,
            ((lin[1] * 1.15).clamp(0.0, 1.0) * 255.0).round() as u8,
            ((lin[2] * 1.18).clamp(0.0, 1.0) * 255.0).round() as u8,
            255,
        );
        verts.push(IslandVertex::new(
            p,
            n,
            MAT_VEHICLE_PAINT,
            Vec2::from_array(uv),
            0.0,
            1.0,
            pack,
        ));
        if raw_p.x >= stern_x_thresh {
            if raw_p.z < center.z {
                port_sum += p;
                port_n += 1;
            } else {
                stbd_sum += p;
                stbd_n += 1;
            }
        }
    }
    indices.extend_from_slice(&cooked.indices);

    // Add twin sleek emissive cyan ion thruster cones trailing cleanly from the stern nacelles (+X).
    let stern_x = (max_p.x - center.x) * scale;
    let port_nozzle = if port_n > 0 {
        port_sum / port_n as f32 + Vec3::new(0.18, 0.0, 0.0)
    } else {
        Vec3::new(stern_x, 0.0, -target_length_m * 0.14)
    };
    let stbd_nozzle = if stbd_n > 0 {
        stbd_sum / stbd_n as f32 + Vec3::new(0.18, 0.0, 0.0)
    } else {
        Vec3::new(stern_x, 0.0, target_length_m * 0.14)
    };

    for nozzle in [port_nozzle, stbd_nozzle] {
        let base_v = verts.len() as u32;
        let segs = 12usize;
        let rad = target_length_m * 0.026;
        let tail_len = target_length_m * 0.13;
        let tip = nozzle + Vec3::new(tail_len, 0.0, 0.0);
        verts.push(IslandVertex::new(
            tip,
            Vec3::X,
            MAT_EMISSIVE_CYAN,
            Vec2::ZERO,
            0.0,
            1.0,
            rgba_u8(255, 255, 255, 255),
        ));
        for s in 0..segs {
            let a = TAU * (s as f32 / segs as f32);
            let dir = Vec3::new(0.0, a.sin(), a.cos());
            verts.push(IslandVertex::new(
                nozzle + dir * rad,
                dir,
                MAT_EMISSIVE_CYAN,
                Vec2::ZERO,
                0.0,
                1.0,
                rgba_u8(255, 255, 255, 255),
            ));
        }
        for s in 0..segs as u32 {
            let next = (s + 1) % segs as u32;
            indices.extend_from_slice(&[base_v, base_v + 1 + s, base_v + 1 + next]);
        }
    }

    (verts, indices)
}

/// Shot 06: Ahto Pacific Coastal Vista powered directly by promoted `foreplay_player::fernbank_island`
/// (Rayleigh/Mie sky, animated ocean bay + barrel surf breakers, lush instanced coastal grass cliffs,
/// Great Basalt Triple Waterfalls, Harbor Village piers & boats) with our 30k-tri **Platinum Dove**
/// soaring dramatically across the sunlit bay!
#[cfg(feature = "interactive")]
fn render_shot_06_fernbank_ahto(dove_path: &Path) -> Result<PromotedShotCapture, String> {
    use foreplay_player::fernbank_island::{
        IslandState,
        gameplay::InputState,
        renderer::IslandRenderer,
        types::{CameraFrame, DynamicInstance, MAT_VEHICLE_PAINT, PlayMode},
    };

    let prep_t0 = Instant::now();
    let mut island = IslandState::new_default();
    // Advance Fernbank's live SupraSurfer barrel cove slightly so rolling surf breakers gleam in the bay!
    {
        let world_clone = island.world().clone();
        island
            .gameplay_mut()
            .switch_mode(PlayMode::Surfing, &world_clone);
    }
    let surf_input = InputState {
        forward: 1.0,
        right: 0.2,
        ..InputState::default()
    };
    for _ in 0..35 {
        island.step_mechanics(&surf_input, 1.0 / 60.0);
    }

    let temp_cache = env::temp_dir().join("starlight_kotor_c4w3_platinum_dove.fpcache");
    let cooked_dove = CookedMeshCache::cook_from_glb_path(dove_path, &temp_cache)?;
    let (dove_verts, dove_idx) = cooked_dove_to_fernbank_prop(&cooked_dove, 13.5);
    let dove_vert_count = dove_verts.len();
    let dove_tri_count = dove_idx.len() / 3;

    // Breathtaking wide AAA coastal vista over Fernbank Island's sunlit turquoise SW ocean bay &
    // Surf Cove barrel breakers, sweeping across lush coastal grass cliffs, Great Basalt Triple
    // Waterfalls, Walled Old Town silhouette, and Harbor coastline!
    let cam = CameraFrame {
        eye: Vec3::new(-164.0, 28.0, -248.0),
        target: Vec3::new(-22.0, 15.5, -34.0),
        up: Vec3::Y,
        fov_deg: 54.0,
        near: 0.4,
        far: 1600.0,
        underwater: false,
        inside_tunnel: false,
        inside_bunker: false,
    };

    // Place the Platinum Dove soaring cleanly against the bright coastal Rayleigh/Mie sky in the
    // upper-left over the sunlit ocean bay, banking heroically in a 3/4 flyby toward the waterfalls!
    let cam_fwd = (cam.target - cam.eye).normalize();
    let cam_right = cam_fwd.cross(Vec3::Y).normalize();
    let dove_pos = cam.eye + cam_fwd * 38.0 - cam_right * 10.5 + Vec3::Y * 7.4;
    // GLB nose is -X, stern thrusters are +X: 3/4 heroic banking flyby showing sculpted nose,
    // cockpit canopy, swept wings, gleaming metallic dorsal hull, AND twin glowing cyan thrusters!
    let dove_rot = Quat::from_rotation_y(1.48)
        * Quat::from_rotation_z(-0.08)
        * Quat::from_rotation_x(0.30);
    let dove_model = Mat4::from_rotation_translation(dove_rot, dove_pos);

    let dove_inst = DynamicInstance {
        model_col0: dove_model.x_axis.to_array(),
        model_col1: dove_model.y_axis.to_array(),
        model_col2: dove_model.z_axis.to_array(),
        model_col3: dove_model.w_axis.to_array(),
        color: [1.0, 1.0, 1.0, 1.0],
        material_id: MAT_VEHICLE_PAINT,
        _pad: [0; 3],
    }
    .with_custom_slot(0);
    let extra_instances = [dove_inst];

    println!(
        "  [Fernbank 06] eye={:?} target={:?} fov={} | PlatinumDove pos=({:.1},{:.1},{:.1}) tris={}",
        cam.eye,
        cam.target,
        cam.fov_deg,
        dove_pos.x,
        dove_pos.y,
        dove_pos.z,
        dove_tri_count,
    );
    let cpu_prep_ms = prep_t0.elapsed().as_secs_f64() * 1000.0;

    let gpu_t0 = Instant::now();
    let mut renderer = IslandRenderer::new_headless(WIDTH, HEIGHT)?;
    island.upload_to_renderer(&mut renderer);
    island.upload_custom_prop(&mut renderer, 0, &dove_verts, &dove_idx);
    let image = island.render_capture_rgba(&mut renderer, &cam, &extra_instances, 3.5)?;
    let gpu_render_ms = gpu_t0.elapsed().as_secs_f64() * 1000.0;

    // Parse Fernbank static vertex count from IslandState debug stats or report exact custom + island count
    let island_solid_verts = format!("{island:?}")
        .split("solid_vertices: ")
        .nth(1)
        .and_then(|s| s.split(',').next())
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(0);

    Ok(PromotedShotCapture {
        title: "Ahto Pacific Coastal Vista (foreplay_player::fernbank_island AAA Coastal World + Platinum Dove)".to_string(),
        engine: "foreplay_player::fernbank_island + Platinum Dove".to_string(),
        pose: Some(format!(
            "fernbank_coastal_dove_eye({:.1},{:.1},{:.1})_dove_tris{}",
            cam.eye.x, cam.eye.y, cam.eye.z, dove_tri_count
        )),
        image,
        vertex_count: island_solid_verts + dove_vert_count,
        triangle_count: (island_solid_verts / 2) + dove_tri_count,
        cpu_prep_ms,
        gpu_render_ms,
    })
}

// ============================================================================
// Image Quality Gate & Pure-Rust FIPS 180-4 SHA-256
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct ImageQualityMetrics {
    non_background_coverage_pct: f64,
    mean_luminance: f64,
    luminance_stddev: f64,
    clipped_white_pct: f64,
    crushed_black_pct: f64,
}

fn verify_and_measure_frame(
    shot_name: &str,
    img: &ImageBuffer<Rgba<u8>, Vec<u8>>,
) -> Result<ImageQualityMetrics, String> {
    let total = (img.width() as usize) * (img.height() as usize);
    if total == 0 {
        return Err(format!("{shot_name}: empty image"));
    }

    let mut bg_r = 0.0_f64;
    let mut bg_g = 0.0_f64;
    let mut bg_b = 0.0_f64;
    let mut bg_n = 0.0_f64;
    for y in 0..8.min(img.height()) {
        for x in (0..img.width()).step_by(4) {
            let p = img.get_pixel(x, y);
            bg_r += f64::from(p[0]);
            bg_g += f64::from(p[1]);
            bg_b += f64::from(p[2]);
            bg_n += 1.0;
        }
    }
    bg_r /= bg_n.max(1.0);
    bg_g /= bg_n.max(1.0);
    bg_b /= bg_n.max(1.0);

    let mut lum_sum = 0.0_f64;
    let mut lum_sq_sum = 0.0_f64;
    let mut non_bg_count = 0usize;
    let mut clipped_white = 0usize;
    let mut crushed_black = 0usize;

    for p in img.pixels() {
        let r = f64::from(p[0]) / 255.0;
        let g = f64::from(p[1]) / 255.0;
        let b = f64::from(p[2]) / 255.0;
        let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        lum_sum += lum;
        lum_sq_sum += lum * lum;

        let dr = f64::from(p[0]) - bg_r;
        let dg = f64::from(p[1]) - bg_g;
        let db = f64::from(p[2]) - bg_b;
        if (dr * dr + dg * dg + db * db).sqrt() > 16.0 {
            non_bg_count += 1;
        }
        if p[0] >= 253 && p[1] >= 253 && p[2] >= 253 {
            clipped_white += 1;
        }
        if p[0] <= 2 && p[1] <= 2 && p[2] <= 2 {
            crushed_black += 1;
        }
    }

    let n = total as f64;
    let mean_lum = lum_sum / n;
    let stddev = (lum_sq_sum / n - mean_lum * mean_lum).max(0.0).sqrt();
    let coverage_pct = (non_bg_count as f64 / n) * 100.0;

    if mean_lum < 0.015 {
        return Err(format!("{shot_name}: rendered frame appears black (mean_lum={mean_lum:.4})"));
    }
    if stddev < 0.02 {
        return Err(format!("{shot_name}: rendered frame lacks contrast (stddev={stddev:.4})"));
    }
    if coverage_pct < 6.0 {
        return Err(format!("{shot_name}: subject coverage too small ({coverage_pct:.2}%)"));
    }

    Ok(ImageQualityMetrics {
        non_background_coverage_pct: coverage_pct,
        mean_luminance: mean_lum,
        luminance_stddev: stddev,
        clipped_white_pct: (clipped_white as f64 / n) * 100.0,
        crushed_black_pct: (crushed_black as f64 / n) * 100.0,
    })
}

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[i * 4], chunk[i * 4 + 1], chunk[i * 4 + 2], chunk[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut hex = String::with_capacity(64);
    for word in h {
        hex.push_str(&format!("{word:08x}"));
    }
    hex
}

// ============================================================================
// CLI & Manifest Runner
// ============================================================================

#[derive(Debug)]
struct CliArgs {
    out_dir: PathBuf,
    dove_glb: PathBuf,
    dobrai_glb: PathBuf,
    sasquatch_glb: PathBuf,
    mutan_glb: PathBuf,
    starlight_glb: PathBuf,
    only_prefixes: Option<Vec<String>>,
}

fn resolve_default_asset(rel: &str) -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    if manifest.exists() {
        return manifest;
    }
    PathBuf::from(rel)
}

fn parse_cli() -> Result<CliArgs, String> {
    let mut args = env::args().skip(1);
    let mut out_dir: Option<PathBuf> = None;
    let mut dove_glb: Option<PathBuf> = None;
    let mut dobrai_glb: Option<PathBuf> = None;
    let mut sasquatch_glb: Option<PathBuf> = None;
    let mut mutan_glb: Option<PathBuf> = None;
    let mut starlight_glb: Option<PathBuf> = None;
    let mut only_prefixes: Option<Vec<String>> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" | "--output" => out_dir = args.next().map(PathBuf::from),
            "--dove" => dove_glb = args.next().map(PathBuf::from),
            "--dobrai" => dobrai_glb = args.next().map(PathBuf::from),
            "--sasquatch" => sasquatch_glb = args.next().map(PathBuf::from),
            "--mutan" => mutan_glb = args.next().map(PathBuf::from),
            "--starlight" => starlight_glb = args.next().map(PathBuf::from),
            "--only" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "missing comma-separated value after `--only`".to_string())?;
                let list: Vec<String> = raw
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                    .collect();
                if !list.is_empty() {
                    only_prefixes = Some(list);
                }
            }
            "-h" | "--help" => {
                return Err(
                    "Usage: render_showcase --output <dir> [--only 02,05,08] [--dove <glb>] [--dobrai <glb>] [--sasquatch <glb>] [--mutan <glb>] [--starlight <glb>]"
                        .into(),
                );
            }
            other => return Err(format!("unknown CLI flag: `{other}`")),
        }
    }

    Ok(CliArgs {
        out_dir: out_dir.ok_or_else(|| "missing `--out <dir>` or `--output <dir>`".to_string())?,
        dove_glb: dove_glb
            .unwrap_or_else(|| resolve_default_asset("assets/ships/platinum_dove_exterior.glb")),
        dobrai_glb: dobrai_glb
            .unwrap_or_else(|| resolve_default_asset("assets/characters/dobrai_boss_ue5.glb")),
        sasquatch_glb: sasquatch_glb
            .unwrap_or_else(|| resolve_default_asset("assets/characters/bramble_sasquatch.glb")),
        mutan_glb: mutan_glb
            .unwrap_or_else(|| resolve_default_asset("assets/characters/chime01_mutan.glb")),
        starlight_glb: starlight_glb
            .unwrap_or_else(|| resolve_default_asset("assets/characters/star_light_jem.glb")),
        only_prefixes,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ShotManifestEntry {
    filename: String,
    title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    engine: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pose: Option<String>,
    resolution: [u32; 2],
    vertex_count: usize,
    triangle_count: usize,
    cpu_prep_ms: f64,
    gpu_render_ms: f64,
    total_ms: f64,
    non_background_coverage_pct: f64,
    mean_luminance: f64,
    luminance_stddev: f64,
    clipped_white_pct: f64,
    crushed_black_pct: f64,
    png_bytes: usize,
    sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ExportedObjEntry {
    filename: String,
    vertex_count: usize,
    triangle_count: usize,
    is_manifold: bool,
    boundary_edge_count: usize,
    obj_bytes: usize,
    sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CaptureManifest {
    renderer: String,
    gpu_adapter: String,
    gpu_backend: String,
    gpu_device_type: String,
    resolution: [u32; 2],
    msaa_samples: u32,
    exported_obj: ExportedObjEntry,
    shots: Vec<ShotManifestEntry>,
}

fn run() -> Result<(), String> {
    let cli = parse_cli()?;
    fs::create_dir_all(&cli.out_dir)
        .map_err(|e| format!("failed to create `{}`: {e}", cli.out_dir.display()))?;

    let manifest_path = cli.out_dir.join("capture_manifest.json");
    let existing_manifest: Option<CaptureManifest> = if cli.only_prefixes.is_some()
        && manifest_path.is_file()
    {
        fs::read_to_string(&manifest_path)
            .ok()
            .and_then(|txt| serde_json::from_str::<CaptureManifest>(&txt).ok())
    } else {
        None
    };

    let exported_obj = if let Some(prev) = existing_manifest.as_ref() {
        prev.exported_obj.clone()
    } else {
        let dove_geo = build_platinum_dove_procedural_geometry();
        let obj_text = export_platinum_dove_mesh_obj();
        let obj_filename = "platinum_dove_interior.obj";
        let obj_path = cli.out_dir.join(obj_filename);
        fs::write(&obj_path, obj_text.as_bytes())
            .map_err(|e| format!("failed to write `{}`: {e}", obj_path.display()))?;
        let obj_sha256 = sha256_hex(obj_text.as_bytes());
        ExportedObjEntry {
            filename: obj_filename.to_string(),
            vertex_count: dove_geo.report.vertex_count,
            triangle_count: dove_geo.report.triangle_count,
            is_manifold: dove_geo.report.is_manifold,
            boundary_edge_count: dove_geo.report.boundary_edge_count,
            obj_bytes: obj_text.len(),
            sha256: obj_sha256,
        }
    };

    let renderer = PbrRenderer::new_headless(WIDTH, HEIGHT)?;
    println!(
        "[wgpu 30 AAA PBR+Shadow+Neptune] Adapter: {} ({} / {}) | {}x{} {}x MSAA",
        renderer.adapter_name,
        renderer.adapter_backend,
        renderer.adapter_device_type,
        WIDTH,
        HEIGHT,
        MSAA_SAMPLES
    );

    enum ShotJob {
        Pbr {
            filename: &'static str,
            title: &'static str,
            builder: Box<dyn FnOnce() -> Result<SceneData, String>>,
        },
        #[cfg(feature = "interactive")]
        Promoted {
            filename: &'static str,
            runner: Box<dyn FnOnce() -> Result<PromotedShotCapture, String>>,
        },
    }

    let dove_p = cli.dove_glb.clone();
    #[cfg(feature = "interactive")]
    let dove_p_06 = cli.dove_glb.clone();
    let sasq_p1 = cli.sasquatch_glb.clone();
    let sasq_p2 = cli.sasquatch_glb.clone();
    let sasq_p3 = cli.sasquatch_glb.clone();
    let sasq_p4 = cli.sasquatch_glb.clone();
    let mutan_p1 = cli.mutan_glb.clone();
    #[cfg(feature = "interactive")]
    let mutan_p2 = cli.mutan_glb.clone();
    let mutan_p3 = cli.mutan_glb.clone();
    let star_p1 = cli.starlight_glb.clone();
    #[cfg(feature = "interactive")]
    let star_p2 = cli.starlight_glb.clone();
    let star_p3 = cli.starlight_glb.clone();
    let dobrai_p = cli.dobrai_glb.clone();

    let all_jobs: Vec<ShotJob> = vec![
        ShotJob::Pbr {
            filename: "01_platinum_dove_exterior.png",
            title: "Platinum Dove Exterior (Meshy 4K PBR GLB + Thruster Plumes + Shadows)",
            builder: Box::new(move || build_shot_01_platinum_dove_exterior(&dove_p)),
        },
        ShotJob::Pbr {
            filename: "02_platinum_dove_interior_ebon_hawk.png",
            title: "Platinum Dove Enclosed Starship Cabin (Bulkheads + Ceiling Ribs + Holo-Table + Real GLB Mutan, Star Light & Bramble)",
            builder: Box::new(move || build_shot_02_platinum_dove_interior(&mutan_p1, &star_p1, &sasq_p1)),
        },
        ShotJob::Pbr {
            filename: "03_bramble_sasquatch_hero.png",
            title: "Bramble the Crimson Sasquatch Hero (SharedAnimRuntime Idle + Grounded PCF Shadow)",
            builder: Box::new(move || build_shot_03_bramble_sasquatch(&sasq_p2)),
        },
        ShotJob::Pbr {
            filename: "04_dobrai_boss_overlord.png",
            title: "Dobrai Boss Overlord Reveal (SharedAnimRuntime Idle + Grounded PCF Shadow)",
            builder: Box::new(move || build_shot_04_dobrai_boss(&dobrai_p)),
        },
        #[cfg(feature = "interactive")]
        ShotJob::Promoted {
            filename: "05_waldaria_river_waterfall.png",
            runner: Box::new(move || render_shot_05_rainline_waldaria(&mutan_p2, &star_p2, &sasq_p3)),
        },
        #[cfg(not(feature = "interactive"))]
        ShotJob::Pbr {
            filename: "05_waldaria_river_waterfall.png",
            title: "Waldaria River Waterfall Canyon (Grounded RockForge + Neptune Cascade + Bramble Overlook)",
            builder: Box::new(move || build_shot_05_waldaria_river_gorge(&sasq_p3)),
        },
        #[cfg(feature = "interactive")]
        ShotJob::Promoted {
            filename: "06_ahto_pacific_arcology.png",
            runner: Box::new(move || render_shot_06_fernbank_ahto(&dove_p_06)),
        },
        #[cfg(not(feature = "interactive"))]
        ShotJob::Pbr {
            filename: "06_ahto_pacific_arcology.png",
            title: "Ahto Pacific Ocean Arcology (Terraced Decks + Glass Atrium Dome + Seamless Neptune Ocean)",
            builder: Box::new(build_shot_06_ahto_pacific_arcology),
        },
        ShotJob::Pbr {
            filename: "07_helios_dust_canyons.png",
            title: "Helios Dust Canyons (Aeolian Sand + Extended Track + Star-Skimmer + Recessed Oasis + Twin Suns)",
            builder: Box::new(build_shot_07_helios_dust_canyons),
        },
        ShotJob::Pbr {
            filename: "08_starlight_genny_party_closeup.png",
            title: "Star Light Hero Party Closeup (Real PBR GLB Mutan, Star Light & Bramble + PCF Shadows)",
            builder: Box::new(move || build_shot_08_starlight_genny_party(&mutan_p3, &star_p3, &sasq_p4)),
        },
    ];

    let shot_matches = |filename: &str| -> bool {
        match &cli.only_prefixes {
            None => true,
            Some(prefixes) => prefixes.iter().any(|p| filename.starts_with(p.as_str())),
        }
    };

    let mut updated_by_name: BTreeMap<String, ShotManifestEntry> = BTreeMap::new();
    let mut rendered_order: Vec<String> = Vec::new();
    for job in all_jobs {
        let job_filename = match &job {
            ShotJob::Pbr { filename, .. } => *filename,
            #[cfg(feature = "interactive")]
            ShotJob::Promoted { filename, .. } => *filename,
        };
        if !shot_matches(job_filename) {
            continue;
        }
        let total_t0 = Instant::now();
        let (filename, title, engine, pose, img, vertex_count, triangle_count, cpu_prep_ms, gpu_render_ms) =
            match job {
                ShotJob::Pbr {
                    filename,
                    title,
                    builder,
                } => {
                    let prep_t0 = Instant::now();
                    let scene = builder()?;
                    let cpu_prep_ms = prep_t0.elapsed().as_secs_f64() * 1000.0;
                    let (vertex_count, triangle_count) = scene.counts();
                    let (img, gpu_render_ms) = renderer.render_offscreen_rgba(
                        &scene.uniforms,
                        &[],
                        &scene.batches,
                        None,
                    )?;
                    (
                        filename,
                        title.to_string(),
                        Some("starlight_kotor::renderer_pbr".to_string()),
                        scene.pose,
                        img,
                        vertex_count,
                        triangle_count,
                        cpu_prep_ms,
                        gpu_render_ms,
                    )
                }
                #[cfg(feature = "interactive")]
                ShotJob::Promoted { filename, runner } => {
                    let cap = runner()?;
                    (
                        filename,
                        cap.title,
                        Some(cap.engine),
                        cap.pose,
                        cap.image,
                        cap.vertex_count,
                        cap.triangle_count,
                        cap.cpu_prep_ms,
                        cap.gpu_render_ms,
                    )
                }
            };

        let quality = verify_and_measure_frame(filename, &img)?;

        let out_path = cli.out_dir.join(filename);
        img.save(&out_path)
            .map_err(|e| format!("failed to write `{}`: {e}", out_path.display()))?;
        let png_bytes_vec = fs::read(&out_path)
            .map_err(|e| format!("failed to read `{}`: {e}", out_path.display()))?;
        let sha256 = sha256_hex(&png_bytes_vec);
        let total_ms = total_t0.elapsed().as_secs_f64() * 1000.0;

        println!(
            "  [OK] {filename:40} | verts={vertex_count:7} tris={triangle_count:7} | prep={cpu_prep_ms:6.1}ms gpu={gpu_render_ms:5.2}ms | cov={:5.1}% lum={:.3} std={:.3} | sha256={}",
            quality.non_background_coverage_pct,
            quality.mean_luminance,
            quality.luminance_stddev,
            &sha256[..12]
        );

        rendered_order.push(filename.to_string());
        updated_by_name.insert(
            filename.to_string(),
            ShotManifestEntry {
                filename: filename.to_string(),
                title,
                engine,
                pose,
                resolution: [WIDTH, HEIGHT],
                vertex_count,
                triangle_count,
                cpu_prep_ms: (cpu_prep_ms * 100.0).round() / 100.0,
                gpu_render_ms: (gpu_render_ms * 100.0).round() / 100.0,
                total_ms: (total_ms * 100.0).round() / 100.0,
                non_background_coverage_pct: (quality.non_background_coverage_pct * 100.0).round() / 100.0,
                mean_luminance: (quality.mean_luminance * 10000.0).round() / 10000.0,
                luminance_stddev: (quality.luminance_stddev * 10000.0).round() / 10000.0,
                clipped_white_pct: (quality.clipped_white_pct * 100.0).round() / 100.0,
                crushed_black_pct: (quality.crushed_black_pct * 100.0).round() / 100.0,
                png_bytes: png_bytes_vec.len(),
                sha256,
            },
        );
    }

    let manifest_shots = if let Some(prev) = existing_manifest {
        let mut merged = Vec::with_capacity(prev.shots.len() + updated_by_name.len());
        let mut seen = std::collections::BTreeSet::new();
        for old_shot in prev.shots {
            if let Some(new_shot) = updated_by_name.remove(&old_shot.filename) {
                seen.insert(new_shot.filename.clone());
                merged.push(new_shot);
            } else {
                seen.insert(old_shot.filename.clone());
                merged.push(old_shot);
            }
        }
        for fname in rendered_order {
            if !seen.contains(&fname)
                && let Some(new_shot) = updated_by_name.remove(&fname)
            {
                merged.push(new_shot);
            }
        }
        merged
    } else {
        rendered_order
            .into_iter()
            .filter_map(|fname| updated_by_name.remove(&fname))
            .collect()
    };

    let manifest_renderer = if cfg!(feature = "interactive") {
        "starlight-kotor/examples/render_showcase (wgpu 30 AAA PBR + foreplay_player::rainline + foreplay_player::fernbank_island)".to_string()
    } else {
        "starlight-kotor/examples/render_showcase (wgpu 30 AAA PBR + 2048 PCF Shadow + Neptune Water)".to_string()
    };
    let manifest = CaptureManifest {
        renderer: manifest_renderer,
        gpu_adapter: renderer.adapter_name,
        gpu_backend: renderer.adapter_backend,
        gpu_device_type: renderer.adapter_device_type,
        resolution: [WIDTH, HEIGHT],
        msaa_samples: MSAA_SAMPLES,
        exported_obj,
        shots: manifest_shots,
    };

    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("failed to serialize capture_manifest.json: {e}"))?;
    fs::write(&manifest_path, manifest_json)
        .map_err(|e| format!("failed to write `{}`: {e}", manifest_path.display()))?;
    println!("  [OK] Wrote manifest: {}", manifest_path.display());
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("ERROR: {err}");
            ExitCode::FAILURE
        }
    }
}
