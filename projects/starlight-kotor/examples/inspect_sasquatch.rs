// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Headless GLB / glTF character rig & geometry inspector for Starlight KOTOR.
//!
//! Uses `foreplay_assets::load_glb_or_gltf_bytes` plus `foreplay_assets`'s
//! canonical rig dialect detector (`detect_rig_dialect`, `resolve_canonical_bone`)
//! and `MIXAMO_24_BONE_NAMES` to validate incoming rigged characters (such as
//! Bramble the Sasquatch) against reference roster assets.
//!
//! Usage:
//!   cargo run --release --example inspect_sasquatch -- <path/to/model.glb> [more.glb ...]

use bevy_math::{Mat4, Vec3};
use foreplay_assets::{
    CanonicalBone, GlbPrimitive, GlbPrimitiveMode, GlbTrackValues, LoadedGlbAsset,
    MIXAMO_24_BONE_NAMES, detect_rig_dialect, load_glb_or_gltf_bytes, resolve_canonical_bone,
    strip_bone_namespace,
};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

/// Core 5-tip + root set required by Genny / Instinct `BipedCore` packs.
const INSTINCT_BIPED_CORE_JOINTS: [&str; 6] = [
    "hips",
    "head",
    "lefthand",
    "righthand",
    "leftfoot",
    "rightfoot",
];

/// Canonical equivalents for the 6 Instinct `BipedCore` root/tips.
const INSTINCT_BIPED_CORE_CANONICAL: [CanonicalBone; 6] = [
    CanonicalBone::Pelvis,
    CanonicalBone::Head,
    CanonicalBone::LeftHand,
    CanonicalBone::RightHand,
    CanonicalBone::LeftFoot,
    CanonicalBone::RightFoot,
];

/// Canonical 22 core deforming body bones (Mixamo-24 minus the 2 non-deforming head leaf helpers).
const CORE_HUMANOID_22_CANONICAL: [CanonicalBone; 22] = [
    CanonicalBone::Pelvis,
    CanonicalBone::Spine01,
    CanonicalBone::Spine02,
    CanonicalBone::Spine03,
    CanonicalBone::Neck,
    CanonicalBone::Head,
    CanonicalBone::LeftClavicle,
    CanonicalBone::LeftUpperArm,
    CanonicalBone::LeftLowerArm,
    CanonicalBone::LeftHand,
    CanonicalBone::RightClavicle,
    CanonicalBone::RightUpperArm,
    CanonicalBone::RightLowerArm,
    CanonicalBone::RightHand,
    CanonicalBone::LeftThigh,
    CanonicalBone::LeftCalf,
    CanonicalBone::LeftFoot,
    CanonicalBone::LeftToe,
    CanonicalBone::RightThigh,
    CanonicalBone::RightCalf,
    CanonicalBone::RightFoot,
    CanonicalBone::RightToe,
];

#[derive(Debug, Default)]
struct ContainerMediaStats {
    container_kind: &'static str,
    texture_count: usize,
    image_count: usize,
    image_mimes: BTreeMap<String, usize>,
    generator: Option<String>,
}

#[derive(Debug, Clone, Copy)]
struct Aabb {
    min: Vec3,
    max: Vec3,
    count: usize,
}

impl Aabb {
    fn empty() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
            count: 0,
        }
    }

    fn include(&mut self, p: Vec3) {
        if p.is_finite() {
            self.min = self.min.min(p);
            self.max = self.max.max(p);
            self.count += 1;
        }
    }

    fn size(&self) -> Vec3 {
        if self.count == 0 {
            Vec3::ZERO
        } else {
            self.max - self.min
        }
    }
}

#[derive(Debug)]
struct FacingEstimate {
    toe_forward: Option<Vec3>,
    shoulder_forward: Option<Vec3>,
    best_forward: Option<Vec3>,
    cardinal_label: &'static str,
    yaw_from_plus_z_deg: Option<f32>,
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!(
            "Usage: cargo run --release --example inspect_sasquatch -- <model.glb> [more.glb ...]"
        );
        return ExitCode::from(2);
    }

    let mut had_error = false;
    for (idx, path_str) in args.iter().enumerate() {
        if idx > 0 {
            println!();
        }
        if let Err(err) = inspect_path(Path::new(path_str)) {
            eprintln!("ERROR inspecting `{path_str}`: {err}");
            had_error = true;
        }
    }

    if had_error {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn inspect_path(path: &Path) -> Result<(), String> {
    let bytes =
        fs::read(path).map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
    let media = parse_container_media_stats(&bytes)?;
    let asset = load_glb_or_gltf_bytes(&bytes)
        .map_err(|e| format!("foreplay_assets::load_glb_or_gltf_bytes failed: {e}"))?;

    let world_mats = asset.compute_node_world_matrices();

    let mut primitive_count: usize = 0;
    let mut total_vertices: usize = 0;
    let mut total_triangles: usize = 0;
    let mut skinned_vertices: usize = 0;
    let mut max_joint_index_used: u16 = 0;
    let mut local_aabb = Aabb::empty();

    for mesh in &asset.meshes {
        for prim in &mesh.primitives {
            primitive_count += 1;
            total_vertices += prim.positions.len();
            total_triangles += count_primitive_triangles(prim);
            if !prim.joints_0.is_empty() && prim.joints_0.len() == prim.weights_0.len() {
                skinned_vertices += prim.joints_0.len();
                for (j, w) in prim.joints_0.iter().zip(prim.weights_0.iter()) {
                    for lane in 0..4 {
                        if w[lane] > 0.0 && j[lane] > max_joint_index_used {
                            max_joint_index_used = j[lane];
                        }
                    }
                }
            }
            for &pos in &prim.positions {
                local_aabb.include(Vec3::from_array(pos));
            }
        }
    }

    let world_aabb = compute_world_mesh_aabb(&asset, &world_mats);
    let joint_aabb = compute_world_joint_aabb(&asset, &world_mats);

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("<unknown>");

    println!("========================================================================");
    println!("ASSET: {file_name}");
    println!("========================================================================");
    println!(
        "Container        : {} | {} bytes ({:.2} MiB)",
        media.container_kind,
        bytes.len(),
        bytes.len() as f64 / (1024.0 * 1024.0)
    );
    if let Some(generator) = &media.generator {
        println!("Generator        : {generator}");
    }
    println!(
        "Geometry         : {} mesh(es), {} primitive(s), {} vertices, {} triangles",
        asset.meshes.len(),
        primitive_count,
        total_vertices,
        total_triangles
    );
    println!(
        "Skinning Weights : {skinned_vertices}/{total_vertices} skinned vertices (max active joint index: {max_joint_index_used})"
    );
    println!(
        "Materials/Tex    : {} material(s), {} texture(s), {} embedded image(s) {:?}",
        asset.materials.len(),
        media.texture_count,
        media.image_count,
        media.image_mimes
    );

    for (mat_idx, mat) in asset.materials.iter().enumerate() {
        let name = mat.name.as_deref().unwrap_or("<unnamed>");
        println!(
            "  Material[{mat_idx:02}]  : `{name}` | metallic={:.2} roughness={:.2} alpha={:?} double_sided={} unlit={}",
            mat.metallic_factor, mat.roughness_factor, mat.alpha_mode, mat.double_sided, mat.unlit
        );
    }

    // Bounds & Scale
    let local_sz = local_aabb.size();
    let world_sz = world_aabb.size();
    println!("Bounds (Local)   : min=({:.4}, {:.4}, {:.4}) max=({:.4}, {:.4}, {:.4})",
        local_aabb.min.x, local_aabb.min.y, local_aabb.min.z,
        local_aabb.max.x, local_aabb.max.y, local_aabb.max.z
    );
    println!(
        "Size   (Local)   : width(X)={:.4} m | height(Y)={:.4} m | depth(Z)={:.4} m",
        local_sz.x, local_sz.y, local_sz.z
    );
    if world_aabb.count > 0 {
        println!("Bounds (World)   : min=({:.4}, {:.4}, {:.4}) max=({:.4}, {:.4}, {:.4})",
            world_aabb.min.x, world_aabb.min.y, world_aabb.min.z,
            world_aabb.max.x, world_aabb.max.y, world_aabb.max.z
        );
        println!(
            "Size   (World)   : width(X)={:.4} m | height(Y)={:.4} m | depth(Z)={:.4} m | ground_offset(min_y)={:+.4} m",
            world_sz.x, world_sz.y, world_sz.z, world_aabb.min.y
        );
    }
    if joint_aabb.count > 0 {
        let jsz = joint_aabb.size();
        println!(
            "Skeleton Bounds  : min=({:.4}, {:.4}, {:.4}) max=({:.4}, {:.4}, {:.4}) | span(Y)={:.4} m",
            joint_aabb.min.x,
            joint_aabb.min.y,
            joint_aabb.min.z,
            joint_aabb.max.x,
            joint_aabb.max.y,
            joint_aabb.max.z,
            jsz.y
        );
    }

    // Skins & Joints
    println!("Skins            : {}", asset.skins.len());
    for (skin_idx, skin) in asset.skins.iter().enumerate() {
        let skin_name = skin.name.as_deref().unwrap_or("<unnamed>");
        let root_label = skin
            .skeleton_root
            .and_then(|r| asset.nodes.get(r))
            .map(|n| n.name.as_deref().unwrap_or("<unnamed>"))
            .unwrap_or("<implicit>");
        println!(
            "  Skin[{skin_idx}]       : `{skin_name}` | joints={} | inv_bind_mats={} | skeleton_root={:?} (`{root_label}`)",
            skin.joints.len(),
            skin.inverse_bind_matrices.len(),
            skin.skeleton_root
        );

        let joint_names_owned: Vec<String> = skin
            .joints
            .iter()
            .map(|&node_idx| {
                asset
                    .nodes
                    .get(node_idx)
                    .and_then(|n| n.name.clone())
                    .unwrap_or_else(|| format!("Node_{node_idx}"))
            })
            .collect();
        let joint_name_refs: Vec<&str> = joint_names_owned.iter().map(String::as_str).collect();
        let dialect = detect_rig_dialect(&joint_name_refs);

        let mut canonical_mapped = 0usize;
        let mut canonical_set: BTreeSet<String> = BTreeSet::new();
        for &jname in &joint_name_refs {
            if let Some(bone) = resolve_canonical_bone(jname, dialect) {
                canonical_mapped += 1;
                canonical_set.insert(format!("{bone:?}"));
            }
        }
        println!(
            "  Rig Dialect    : {dialect:?} | foreplay-assets canonical mapped: {canonical_mapped}/{}",
            skin.joints.len()
        );

        let missing_core_22: Vec<CanonicalBone> = CORE_HUMANOID_22_CANONICAL
            .iter()
            .copied()
            .filter(|b| !canonical_set.contains(&format!("{b:?}")))
            .collect();
        let missing_instinct_canonical: Vec<CanonicalBone> = INSTINCT_BIPED_CORE_CANONICAL
            .iter()
            .copied()
            .filter(|b| !canonical_set.contains(&format!("{b:?}")))
            .collect();

        // Mixamo / Meshy / Genny 24-joint raw name compatibility
        let normalized_joint_set: BTreeSet<String> = joint_name_refs
            .iter()
            .map(|n| normalize_bone_token(n))
            .collect();

        let mut matched_mixamo_24 = Vec::new();
        let mut missing_mixamo_24 = Vec::new();
        for canonical_name in MIXAMO_24_BONE_NAMES {
            let norm = normalize_bone_token(canonical_name);
            if normalized_joint_set.contains(&norm) {
                matched_mixamo_24.push(canonical_name);
            } else {
                missing_mixamo_24.push(canonical_name);
            }
        }

        let mut matched_instinct_core = Vec::new();
        let mut missing_instinct_core = Vec::new();
        for core_token in INSTINCT_BIPED_CORE_JOINTS {
            if normalized_joint_set.contains(core_token) {
                matched_instinct_core.push(core_token);
            } else {
                missing_instinct_core.push(core_token);
            }
        }

        println!(
            "  Mixamo-24 Raw  : {}/{} matched by string | missing: {:?}",
            matched_mixamo_24.len(),
            MIXAMO_24_BONE_NAMES.len(),
            missing_mixamo_24
        );
        println!(
            "  Canonical-22   : {}/{} core body joints via OwnSkinRetargeter ({dialect:?}) | missing: {:?}",
            CORE_HUMANOID_22_CANONICAL.len() - missing_core_22.len(),
            CORE_HUMANOID_22_CANONICAL.len(),
            missing_core_22
        );
        println!(
            "  Instinct Core  : raw={}/{} | canonical-bridged={}/{} (missing canonical: {:?})",
            matched_instinct_core.len(),
            INSTINCT_BIPED_CORE_JOINTS.len(),
            INSTINCT_BIPED_CORE_CANONICAL.len() - missing_instinct_canonical.len(),
            INSTINCT_BIPED_CORE_CANONICAL.len(),
            missing_instinct_canonical
        );

        let facing = estimate_facing(&asset, skin.joints.as_slice(), &world_mats);
        println!("  Facing Est.    : {}", format_facing(&facing));

        println!("  Joint List ({}):", skin.joints.len());
        for (j_pos, &node_idx) in skin.joints.iter().enumerate() {
            let node = asset.nodes.get(node_idx);
            let name = joint_names_owned[j_pos].as_str();
            let parent_name = node
                .and_then(|n| n.parent)
                .and_then(|p| asset.nodes.get(p))
                .and_then(|p| p.name.as_deref())
                .unwrap_or("<root>");
            let canonical = resolve_canonical_bone(name, dialect);
            let world_pos = world_mats
                .get(node_idx)
                .copied()
                .unwrap_or(Mat4::IDENTITY)
                .transform_point3(Vec3::ZERO);
            println!(
                "    [{j_pos:02}] node={node_idx:03} `{name}` (parent: `{parent_name}`) -> canonical={canonical:?} | world=({:.3}, {:.3}, {:.3})",
                world_pos.x, world_pos.y, world_pos.z
            );
        }
    }

    // Animations
    println!("Animations       : {} clip(s)", asset.animations.len());
    for (clip_idx, clip) in asset.animations.iter().enumerate() {
        let mut min_keys = usize::MAX;
        let mut max_keys = 0usize;
        let mut total_keys = 0usize;
        for track in &clip.tracks {
            let k = track.timestamps.len();
            min_keys = min_keys.min(k);
            max_keys = max_keys.max(k);
            total_keys += k;
            let val_len = match &track.values {
                GlbTrackValues::Translations(v) => v.len(),
                GlbTrackValues::Rotations(v) => v.len(),
                GlbTrackValues::Scales(v) => v.len(),
                GlbTrackValues::MorphWeights(v) => v.len(),
            };
            if val_len == 0 && k > 0 {
                return Err(format!(
                    "clip `{}` track targeting node {} has {} timestamps but 0 values",
                    clip.name, track.target_node, k
                ));
            }
        }
        if clip.tracks.is_empty() {
            min_keys = 0;
        }
        println!(
            "  Clip[{clip_idx:02}]      : `{}` | duration={:.3}s | tracks={} | keys/track={}..{} (total={})",
            clip.name,
            clip.duration,
            clip.tracks.len(),
            min_keys,
            max_keys,
            total_keys
        );
    }

    Ok(())
}

fn count_primitive_triangles(prim: &GlbPrimitive) -> usize {
    let elem_count = prim
        .indices
        .as_ref()
        .map_or(prim.positions.len(), Vec::len);
    match prim.mode {
        GlbPrimitiveMode::Triangles => elem_count / 3,
        GlbPrimitiveMode::TriangleStrip | GlbPrimitiveMode::TriangleFan => {
            elem_count.saturating_sub(2)
        }
        GlbPrimitiveMode::Points
        | GlbPrimitiveMode::Lines
        | GlbPrimitiveMode::LineLoop
        | GlbPrimitiveMode::LineStrip => 0,
    }
}

fn compute_world_mesh_aabb(asset: &LoadedGlbAsset, world_mats: &[Mat4]) -> Aabb {
    let mut aabb = Aabb::empty();
    let mut any_mesh_node = false;
    for node in &asset.nodes {
        if let Some(mesh_idx) = node.mesh_index
            && let Some(mesh) = asset.meshes.get(mesh_idx)
        {
            any_mesh_node = true;
            let mat = world_mats
                .get(node.index)
                .copied()
                .unwrap_or(Mat4::IDENTITY);
            for prim in &mesh.primitives {
                for &pos in &prim.positions {
                    aabb.include(mat.transform_point3(Vec3::from_array(pos)));
                }
            }
        }
    }
    if !any_mesh_node {
        for mesh in &asset.meshes {
            for prim in &mesh.primitives {
                for &pos in &prim.positions {
                    aabb.include(Vec3::from_array(pos));
                }
            }
        }
    }
    aabb
}

fn compute_world_joint_aabb(asset: &LoadedGlbAsset, world_mats: &[Mat4]) -> Aabb {
    let mut aabb = Aabb::empty();
    for skin in &asset.skins {
        for &node_idx in &skin.joints {
            if let Some(&mat) = world_mats.get(node_idx) {
                aabb.include(mat.transform_point3(Vec3::ZERO));
            }
        }
    }
    aabb
}

fn normalize_bone_token(raw: &str) -> String {
    let stripped = strip_bone_namespace(raw);
    stripped
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn find_joint_world_pos(
    asset: &LoadedGlbAsset,
    joints: &[usize],
    world_mats: &[Mat4],
    candidates: &[&str],
) -> Option<Vec3> {
    for &cand in candidates {
        for &node_idx in joints {
            if let Some(node) = asset.nodes.get(node_idx)
                && let Some(name) = node.name.as_deref()
                && normalize_bone_token(name) == cand
            {
                return world_mats
                    .get(node_idx)
                    .map(|m| m.transform_point3(Vec3::ZERO));
            }
        }
    }
    None
}

fn estimate_facing(
    asset: &LoadedGlbAsset,
    joints: &[usize],
    world_mats: &[Mat4],
) -> FacingEstimate {
    // Cue 1: foot -> toe vector in XZ plane (biomechanical forward).
    let l_foot = find_joint_world_pos(asset, joints, world_mats, &["leftfoot", "footl"]);
    let l_toe = find_joint_world_pos(
        asset,
        joints,
        world_mats,
        &["lefttoebase", "lefttoeend", "toebasel", "balll"],
    );
    let r_foot = find_joint_world_pos(asset, joints, world_mats, &["rightfoot", "footr"]);
    let r_toe = find_joint_world_pos(
        asset,
        joints,
        world_mats,
        &["righttoebase", "righttoeend", "toebaser", "ballr"],
    );

    let mut toe_sum = Vec3::ZERO;
    let mut toe_count = 0usize;
    if let (Some(f), Some(t)) = (l_foot, l_toe) {
        let mut d = t - f;
        d.y = 0.0;
        if d.length_squared() > 1e-6 {
            toe_sum += d.normalize();
            toe_count += 1;
        }
    }
    if let (Some(f), Some(t)) = (r_foot, r_toe) {
        let mut d = t - f;
        d.y = 0.0;
        if d.length_squared() > 1e-6 {
            toe_sum += d.normalize();
            toe_count += 1;
        }
    }
    let toe_forward = if toe_count > 0 && toe_sum.length_squared() > 1e-6 {
        Some(toe_sum.normalize())
    } else {
        None
    };

    // Cue 2: (RightArm -> LeftArm) x Up(+Y) -> forward in right-handed Y-up space:
    // If character faces +Z, LeftArm is at +X and RightArm is at -X.
    // Then (Left - Right) = +X, and (+Y) x (+X) = -Z? Check:
    // Y=(0,1,0), X=(1,0,0) => X.cross(Y) = (0,0,1) = +Z!
    let l_arm = find_joint_world_pos(
        asset,
        joints,
        world_mats,
        &["leftarm", "leftshoulder", "upperarml"],
    );
    let r_arm = find_joint_world_pos(
        asset,
        joints,
        world_mats,
        &["rightarm", "rightshoulder", "upperarmr"],
    );
    let shoulder_forward = if let (Some(l), Some(r)) = (l_arm, r_arm) {
        let mut left_vec = l - r;
        left_vec.y = 0.0;
        if left_vec.length_squared() > 1e-6 {
            let fwd = left_vec.normalize().cross(Vec3::Y);
            if fwd.length_squared() > 1e-6 {
                Some(fwd.normalize())
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let best_forward = toe_forward.or(shoulder_forward);
    let (cardinal_label, yaw_from_plus_z_deg) = if let Some(f) = best_forward {
        let yaw = f.x.atan2(f.z).to_degrees();
        let label = if f.z.abs() >= f.x.abs() {
            if f.z >= 0.0 {
                "+Z (glTF/Mixamo standard forward)"
            } else {
                "-Z (reversed forward; needs 180° yaw)"
            }
        } else if f.x >= 0.0 {
            "+X (Hyper-aligned forward)"
        } else {
            "-X (needs -90°/+90° yaw)"
        };
        (label, Some(yaw))
    } else {
        ("undetermined (no humanoid toe/shoulder joints found)", None)
    };

    FacingEstimate {
        toe_forward,
        shoulder_forward,
        best_forward,
        cardinal_label,
        yaw_from_plus_z_deg,
    }
}

fn format_facing(est: &FacingEstimate) -> String {
    let mut parts = Vec::new();
    parts.push(est.cardinal_label.to_owned());
    if let Some(yaw) = est.yaw_from_plus_z_deg {
        parts.push(format!("yaw_from_+Z={yaw:+.1}°"));
    }
    if let Some(t) = est.toe_forward {
        parts.push(format!("toe_dir=({:.3},{:.3},{:.3})", t.x, t.y, t.z));
    }
    if let Some(s) = est.shoulder_forward {
        parts.push(format!("shoulder_cross_Y=({:.3},{:.3},{:.3})", s.x, s.y, s.z));
    }
    if let (Some(t), Some(s)) = (est.toe_forward, est.shoulder_forward) {
        let dot = t.dot(s).clamp(-1.0, 1.0);
        let diff_deg = dot.acos().to_degrees();
        parts.push(format!("toe_vs_shoulder_delta={diff_deg:.1}°"));
    }
    if est.best_forward.is_none() {
        parts.push("no_best_dir".to_owned());
    }
    parts.join(" | ")
}

fn parse_container_media_stats(bytes: &[u8]) -> Result<ContainerMediaStats, String> {
    let (kind, json_slice) = if bytes.len() >= 20 && &bytes[0..4] == b"glTF" {
        let chunk0_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let chunk0_type = &bytes[16..20];
        if chunk0_type != b"JSON" {
            return Err("GLB first chunk is not JSON".to_owned());
        }
        let end = 20usize
            .checked_add(chunk0_len)
            .ok_or_else(|| "GLB JSON chunk length overflow".to_owned())?;
        if end > bytes.len() {
            return Err(format!(
                "GLB JSON chunk truncated: need {end} bytes, file is {} bytes",
                bytes.len()
            ));
        }
        ("GLB 2.0", &bytes[20..end])
    } else {
        ("glTF JSON", bytes)
    };

    let root: Value = serde_json::from_slice(json_slice)
        .map_err(|e| format!("failed to parse glTF JSON chunk: {e}"))?;

    let texture_count = root
        .get("textures")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);

    let mut image_count = 0usize;
    let mut image_mimes: BTreeMap<String, usize> = BTreeMap::new();
    if let Some(images) = root.get("images").and_then(Value::as_array) {
        image_count = images.len();
        for img in images {
            let mime = img
                .get("mimeType")
                .and_then(Value::as_str)
                .unwrap_or("uri/unknown")
                .to_owned();
            *image_mimes.entry(mime).or_insert(0) += 1;
        }
    }

    let generator = root
        .get("asset")
        .and_then(|a| a.get("generator"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);

    Ok(ContainerMediaStats {
        container_kind: kind,
        texture_count,
        image_count,
        image_mimes,
        generator,
    })
}
