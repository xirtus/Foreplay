// SPDX-License-Identifier: MPL-2.0
//! Fernbank F-03 Player Rig Cooker & Asset Independence Audit (`MPL-2.0`).
//!
//! Cooks Foreplay's own built-in `MPL-2.0` Standard Hero Mannequin proportions,
//! procedural articulated humanoid geometry, procedural wardrobe shells
//! ([`crate::mannequins`]), and 25-joint Hyper-aligned `root` + Mixamo-24 skeleton
//! into a verified `FPSKIN01` `.fpa` binary, dedicated Fernbank material definition
//! (`900101` / `900102`), and `actor.json` descriptor with **zero** dependency on
//! Hyper's source archive (`port_mounts/port-archives/`).
//!
//! Also provides [`FernbankAssetIndependenceAudit`] to audit override manifests and
//! asset replacement registers for 100% Track F independence.

use crate::bvh::MIXAMO_24_BONE_NAMES;
use crate::fernbank_cook::{
    FPSKIN01_MAGIC, FPSKIN01_VERTEX_STRIDE, FernbankMaterialEntry, FernbankOverrideManifest,
    Fpskin01Summary, decode_and_verify_fpskin01, decode_joint_trs, encode_joint_trs,
    encode_normal_ue, encode_position_ue_cm, mixamo_to_hyper_yaw, pack_skin_weights_65535,
    sha256_hex,
};
use crate::mannequins::{
    BindStance, BodyRegion, BottomStyle, RigDialect, SleeveStyle, StandardCharacterId,
    StandardMannequinSpec, StandardSocket, StandardSocketSpec, WardrobeLook,
    body_region_from_bone_name, classify_skinned_vertex_regions, extract_garment_shell_mesh,
    rgba_from_hex_u32,
};
use bevy_math::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f32::consts::{FRAC_PI_4, PI, TAU};

/// Total joint count for the F-03 Fernbank player skeleton (`root` + 24 Mixamo joints).
pub const FERNBANK_PLAYER_JOINT_COUNT: usize = 25;

/// Minimum material ID reserved for Fernbank-owned Track F assets (disjoint from Hyper IDs).
pub const FERNBANK_MATERIAL_ID_MIN: u32 = 900_000;

/// Dedicated Fernbank material ID for [`FernbankHeroPreset::WayfarerMale`].
pub const FERNBANK_PLAYER_MALE_MATERIAL_ID: u32 = 900_101;

/// Dedicated Fernbank material ID for [`FernbankHeroPreset::WayfarerFemale`].
pub const FERNBANK_PLAYER_FEMALE_MATERIAL_ID: u32 = 900_102;

/// Hyper source tokens that must never appear in a fully independent Fernbank manifest/register.
pub const FERNBANK_FORBIDDEN_HYPER_TOKENS: [&str; 7] = [
    "SKM_Manny",
    "SKM_Quinn",
    "MI_Manny",
    "MI_Quinn",
    "SK_Mannequin",
    "port-archives",
    "hyper-gamedev-suite",
];

/// Built-in Fernbank Track F player hero presets cooked purely from Foreplay-owned procedural
/// mannequin geometry and wardrobe shells.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FernbankHeroPreset {
    /// Male wayfarer hero (`1.75 m`, dedicated material ID `900101`).
    WayfarerMale,
    /// Female wayfarer heroine (`1.68 m`, dedicated material ID `900102`).
    WayfarerFemale,
}

impl FernbankHeroPreset {
    /// All built-in Fernbank player hero presets.
    pub const ALL: [Self; 2] = [Self::WayfarerMale, Self::WayfarerFemale];

    /// Dedicated Fernbank material ID (`900101` for male, `900102` for female).
    #[must_use]
    pub const fn material_id(self) -> u32 {
        match self {
            Self::WayfarerMale => FERNBANK_PLAYER_MALE_MATERIAL_ID,
            Self::WayfarerFemale => FERNBANK_PLAYER_FEMALE_MATERIAL_ID,
        }
    }

    /// Target upright height in meters (`1.75 m` male, `1.68 m` female).
    #[must_use]
    pub const fn target_height_meters(self) -> f32 {
        match self {
            Self::WayfarerMale => 1.75,
            Self::WayfarerFemale => 1.68,
        }
    }

    /// Canonical Fernbank asset identifier.
    #[must_use]
    pub const fn asset_id(self) -> &'static str {
        match self {
            Self::WayfarerMale => "fernbank_player_wayfarer_male",
            Self::WayfarerFemale => "fernbank_player_wayfarer_female",
        }
    }

    /// Output `.fpa` filename inside `motion/`.
    #[must_use]
    pub const fn fpa_filename(self) -> &'static str {
        match self {
            Self::WayfarerMale => "fernbank_wayfarer_male.fpa",
            Self::WayfarerFemale => "fernbank_wayfarer_female.fpa",
        }
    }

    /// Underlying Foreplay `MPL-2.0` standard mannequin reference for anatomical ratios.
    #[must_use]
    pub const fn mannequin_base_id(self) -> StandardCharacterId {
        match self {
            Self::WayfarerMale => StandardCharacterId::AndreasXirtus,
            Self::WayfarerFemale => StandardCharacterId::BlondeHipsterFemale,
        }
    }

    /// Returns the anatomical [`StandardMannequinSpec`] scaled to this preset's height.
    #[must_use]
    pub fn mannequin_spec(self) -> StandardMannequinSpec {
        let mut spec = self.mannequin_base_id().spec();
        spec.height_meters = self.target_height_meters();
        spec.default_wardrobe = self.wardrobe_look();
        spec.sockets = StandardSocket::ALL
            .into_iter()
            .map(|s| s.default_spec(self.target_height_meters()))
            .collect();
        spec
    }

    /// Fernbank-original wardrobe look for this hero preset.
    #[must_use]
    pub const fn wardrobe_look(self) -> WardrobeLook {
        match self {
            Self::WayfarerMale => WardrobeLook {
                skin_tint: Some(rgba_from_hex_u32(0xdcb08a)),
                hair_tint: Some(rgba_from_hex_u32(0x2b231d)),
                top_color: Some(rgba_from_hex_u32(0x2d4a3e)),
                jacket_accent_color: Some(rgba_from_hex_u32(0xc47d3b)),
                sleeve_style: SleeveStyle::Long,
                bottom_style: BottomStyle::Trousers,
                bottom_color: Some(rgba_from_hex_u32(0x2b313a)),
                trim_color: Some(rgba_from_hex_u32(0xc47d3b)),
            },
            Self::WayfarerFemale => WardrobeLook {
                skin_tint: Some(rgba_from_hex_u32(0xe6bca0)),
                hair_tint: Some(rgba_from_hex_u32(0x5a3825)),
                top_color: Some(rgba_from_hex_u32(0x2a5464)),
                jacket_accent_color: Some(rgba_from_hex_u32(0xd9944a)),
                sleeve_style: SleeveStyle::Long,
                bottom_style: BottomStyle::Trousers,
                bottom_color: Some(rgba_from_hex_u32(0x262d36)),
                trim_color: Some(rgba_from_hex_u32(0xd9944a)),
            },
        }
    }

    /// Dedicated Fernbank PBR material entry (`materials/materials.json`).
    #[must_use]
    pub fn material_entry(self) -> FernbankMaterialEntry {
        let look = self.wardrobe_look();
        let top = look.top_color.unwrap_or([0.28, 0.42, 0.36, 1.0]);
        FernbankMaterialEntry {
            masked: false,
            metallic: 0.05,
            roughness: 0.62,
            tint: [top[0], top[1], top[2]],
            albedo_png: None,
        }
    }
}

/// Summary of one procedural wardrobe shell baked into the cooked player rig.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CookedWardrobeShellSummary {
    pub name: String,
    pub vertex_count: u32,
    pub triangle_count: u32,
}

/// `actor.json` descriptor emitted for a cooked Fernbank F-03 player rig.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FernbankPlayerActorDescriptor {
    pub asset_id: String,
    pub preset: FernbankHeroPreset,
    pub rig_dialect: String,
    pub bind_stance: BindStance,
    pub provenance: String,
    pub fpa_filename: String,
    pub fpa_sha256: String,
    pub material_id: u32,
    pub materials: Vec<u32>,
    pub joints: usize,
    pub joint_names: Vec<String>,
    pub vertices: u32,
    pub triangles: u32,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub height_meters: f32,
    pub wardrobe_shells: Vec<CookedWardrobeShellSummary>,
    pub sockets: Vec<StandardSocketSpec>,
}

/// Complete verified output of [`cook_fernbank_player_fpa`].
#[derive(Clone, Debug, PartialEq)]
pub struct CookedPlayerRig {
    pub preset: FernbankHeroPreset,
    pub fpa_bytes: Vec<u8>,
    pub fpa_sha256: String,
    pub material_id: u32,
    pub material: FernbankMaterialEntry,
    pub actor_descriptor: FernbankPlayerActorDescriptor,
    pub actor_json: String,
    pub summary: Fpskin01Summary,
}

/// Internal joint record for the 25-joint (`root` + 24 Mixamo) Fernbank player hierarchy.
#[derive(Clone, Debug)]
struct PlayerJoint {
    name: String,
    parent: i32,
    local_trans_mixamo: Vec3,
    local_rot_mixamo: Quat,
    world_pos_mixamo: Vec3,
}

/// Internal procedural skinned vertex in Mixamo `+Z`-forward space before Hyper yaw alignment.
#[derive(Clone, Copy, Debug)]
struct SkinnedVertex {
    pos: Vec3,
    normal: Vec3,
    uv: [f32; 2],
    joints: [u16; 4],
    weights: [f32; 4],
}

/// Builds the exact 25-joint (`root` + 24 Mixamo) hierarchy in Mixamo `+Z`-forward space.
///
/// Joint `0` is `"root"` at ground origin `(0, 0, 0)` with `parent = -1`.
/// Joints `1..=24` match [`MIXAMO_24_BONE_NAMES`] in strict parent-before-child order.
fn build_player_skeleton_mixamo(spec: &StandardMannequinSpec) -> Vec<PlayerJoint> {
    let h = spec.height_meters;
    let shoulder_half = 0.5 * spec.shoulder_width_ratio * h;
    let clav_start_x = 0.025 * h;
    let clav_len = (shoulder_half - clav_start_x).max(0.04 * h);
    let upper_arm_len = 0.165 * h;
    let lower_arm_len = 0.145 * h;
    let hip_half = 0.5 * spec.hip_width_ratio * h;
    // Natural 45-degree A-pose arm drop so sleeves and torso stay cleanly separated.
    let arm_drop = FRAC_PI_4;

    // Indices:
    //  0: root (-1)
    //  1: Hips (0)
    //  2: Spine (1)
    //  3: Spine1 (2)
    //  4: Spine2 (3)
    //  5: Neck (4)
    //  6: Head (5)
    //  7: HeadTop_End (6)
    //  8: LeftShoulder (4)
    //  9: LeftArm (8)
    // 10: LeftForeArm (9)
    // 11: LeftHand (10)
    // 12: RightShoulder (4)
    // 13: RightArm (12)
    // 14: RightForeArm (13)
    // 15: RightHand (14)
    // 16: LeftUpLeg (1)
    // 17: LeftLeg (16)
    // 18: LeftFoot (17)
    // 19: LeftToeBase (18)
    // 20: RightUpLeg (1)
    // 21: RightLeg (20)
    // 22: RightFoot (21)
    // 23: RightToeBase (22)
    // 24: HeadFront (6)
    let defs: [(i32, Vec3, Quat); FERNBANK_PLAYER_JOINT_COUNT] = [
        (-1, Vec3::ZERO, Quat::IDENTITY),
        (0, Vec3::new(0.0, 0.535 * h, 0.0), Quat::IDENTITY),
        (1, Vec3::new(0.0, 0.060 * h, 0.0), Quat::IDENTITY),
        (2, Vec3::new(0.0, 0.095 * h, 0.0), Quat::IDENTITY),
        (3, Vec3::new(0.0, 0.100 * h, 0.0), Quat::IDENTITY),
        (4, Vec3::new(0.0, 0.055 * h, 0.0), Quat::IDENTITY),
        (5, Vec3::new(0.0, 0.055 * h, 0.0), Quat::IDENTITY),
        (6, Vec3::new(0.0, 0.100 * h, 0.0), Quat::IDENTITY),
        (4, Vec3::new(clav_start_x, 0.010 * h, 0.0), Quat::IDENTITY),
        (8, Vec3::new(clav_len, 0.0, 0.0), Quat::from_rotation_z(-arm_drop)),
        (9, Vec3::new(upper_arm_len, 0.0, 0.0), Quat::IDENTITY),
        (10, Vec3::new(lower_arm_len, 0.0, 0.0), Quat::IDENTITY),
        (4, Vec3::new(-clav_start_x, 0.010 * h, 0.0), Quat::IDENTITY),
        (12, Vec3::new(-clav_len, 0.0, 0.0), Quat::from_rotation_z(arm_drop)),
        (13, Vec3::new(-upper_arm_len, 0.0, 0.0), Quat::IDENTITY),
        (14, Vec3::new(-lower_arm_len, 0.0, 0.0), Quat::IDENTITY),
        (1, Vec3::new(hip_half, -0.010 * h, 0.0), Quat::IDENTITY),
        (16, Vec3::new(0.0, -0.240 * h, 0.0), Quat::IDENTITY),
        (17, Vec3::new(0.0, -0.241 * h, 0.0), Quat::IDENTITY),
        (18, Vec3::new(0.0, -0.029 * h, 0.105 * h), Quat::IDENTITY),
        (1, Vec3::new(-hip_half, -0.010 * h, 0.0), Quat::IDENTITY),
        (20, Vec3::new(0.0, -0.240 * h, 0.0), Quat::IDENTITY),
        (21, Vec3::new(0.0, -0.241 * h, 0.0), Quat::IDENTITY),
        (22, Vec3::new(0.0, -0.029 * h, 0.105 * h), Quat::IDENTITY),
        (6, Vec3::new(0.0, 0.040 * h, 0.080 * h), Quat::IDENTITY),
    ];

    let mut joints = Vec::with_capacity(FERNBANK_PLAYER_JOINT_COUNT);
    let mut world_pos = [Vec3::ZERO; FERNBANK_PLAYER_JOINT_COUNT];
    let mut world_rot = [Quat::IDENTITY; FERNBANK_PLAYER_JOINT_COUNT];

    for (i, &(parent, local_t, local_r)) in defs.iter().enumerate() {
        let name = if i == 0 {
            "root".to_owned()
        } else {
            MIXAMO_24_BONE_NAMES[i - 1].to_owned()
        };
        if parent < 0 {
            world_pos[i] = local_t;
            world_rot[i] = local_r;
        } else {
            let p = parent as usize;
            world_pos[i] = world_pos[p] + world_rot[p] * local_t;
            world_rot[i] = (world_rot[p] * local_r).normalize();
        }
        joints.push(PlayerJoint {
            name,
            parent,
            local_trans_mixamo: local_t,
            local_rot_mixamo: local_r,
            world_pos_mixamo: world_pos[i],
        });
    }

    joints
}

/// Appends a closed tapered elliptical tube between `start` and `end`, smoothly blended between
/// `joint_start` and `joint_end`.
#[allow(clippy::too_many_arguments)]
fn append_tapered_limb(
    verts: &mut Vec<SkinnedVertex>,
    indices: &mut Vec<u32>,
    start: Vec3,
    end: Vec3,
    rx_start: f32,
    rz_start: f32,
    rx_end: f32,
    rz_end: f32,
    joint_start: u16,
    joint_end: u16,
    radial_segments: usize,
    length_rings: usize,
    uv_u_range: [f32; 2],
    uv_v_range: [f32; 2],
) {
    let axis = end - start;
    let len = axis.length();
    if len < 1e-5 || radial_segments < 3 || length_rings < 1 {
        return;
    }
    let dir = axis / len;
    let ref_up = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::Z };
    let tangent_u = ref_up.cross(dir).normalize();
    let tangent_v = dir.cross(tangent_u).normalize();

    let base_idx = verts.len() as u32;
    let stride = radial_segments as u32;

    for ring in 0..=length_rings {
        let t = ring as f32 / length_rings as f32;
        let center = start.lerp(end, t);
        let rx = rx_start + (rx_end - rx_start) * t;
        let rz = rz_start + (rz_end - rz_start) * t;
        let w_end = t;
        let w_start = 1.0 - t;
        let (joints, weights) = if joint_start == joint_end {
            ([joint_start, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
        } else {
            ([joint_start, joint_end, 0, 0], [w_start, w_end, 0.0, 0.0])
        };
        let v_coord = uv_v_range[0] + (uv_v_range[1] - uv_v_range[0]) * t;

        for seg in 0..radial_segments {
            let frac = seg as f32 / radial_segments as f32;
            let theta = TAU * frac;
            let (st, ct) = theta.sin_cos();
            let offset = tangent_u * (ct * rx) + tangent_v * (st * rz);
            let normal = (tangent_u * (ct / rx.max(1e-4)) + tangent_v * (st / rz.max(1e-4)))
                .try_normalize()
                .unwrap_or(tangent_u);
            let u_coord = uv_u_range[0] + (uv_u_range[1] - uv_u_range[0]) * frac;
            verts.push(SkinnedVertex {
                pos: center + offset,
                normal,
                uv: [u_coord, v_coord],
                joints,
                weights,
            });
        }
    }

    for ring in 0..length_rings as u32 {
        let r0 = base_idx + ring * stride;
        let r1 = base_idx + (ring + 1) * stride;
        for seg in 0..stride {
            let next = (seg + 1) % stride;
            indices.extend_from_slice(&[r0 + seg, r1 + seg, r1 + next]);
            indices.extend_from_slice(&[r0 + seg, r1 + next, r0 + next]);
        }
    }

    // Bottom cap
    let bot_center_idx = verts.len() as u32;
    verts.push(SkinnedVertex {
        pos: start,
        normal: -dir,
        uv: [
            0.5 * (uv_u_range[0] + uv_u_range[1]),
            uv_v_range[0],
        ],
        joints: [joint_start, 0, 0, 0],
        weights: [1.0, 0.0, 0.0, 0.0],
    });
    for seg in 0..stride {
        let next = (seg + 1) % stride;
        indices.extend_from_slice(&[bot_center_idx, base_idx + next, base_idx + seg]);
    }

    // Top cap
    let top_ring = base_idx + (length_rings as u32) * stride;
    let top_center_idx = verts.len() as u32;
    verts.push(SkinnedVertex {
        pos: end,
        normal: dir,
        uv: [
            0.5 * (uv_u_range[0] + uv_u_range[1]),
            uv_v_range[1],
        ],
        joints: [joint_end, 0, 0, 0],
        weights: [1.0, 0.0, 0.0, 0.0],
    });
    for seg in 0..stride {
        let next = (seg + 1) % stride;
        indices.extend_from_slice(&[top_center_idx, top_ring + seg, top_ring + next]);
    }
}

/// Appends a UV ellipsoid centered at `center` with semi-axes `radii`, skinned to `joint`.
#[allow(clippy::too_many_arguments)]
fn append_ellipsoid(
    verts: &mut Vec<SkinnedVertex>,
    indices: &mut Vec<u32>,
    center: Vec3,
    radii: Vec3,
    joint: u16,
    lon_segments: usize,
    lat_rings: usize,
    uv_u_range: [f32; 2],
    uv_v_range: [f32; 2],
) {
    if lon_segments < 4 || lat_rings < 3 {
        return;
    }
    let base_idx = verts.len() as u32;
    let stride = lon_segments as u32;

    for lat in 0..=lat_rings {
        let v_frac = lat as f32 / lat_rings as f32;
        let phi = PI * v_frac; // 0 = +Y pole, PI = -Y pole
        let sp = phi.sin();
        let cp = phi.cos();
        let v_coord = uv_v_range[0] + (uv_v_range[1] - uv_v_range[0]) * v_frac;

        for lon in 0..lon_segments {
            let u_frac = lon as f32 / lon_segments as f32;
            let theta = TAU * u_frac;
            let (st, ct) = theta.sin_cos();
            let unit = Vec3::new(sp * ct, cp, sp * st);
            let pos = center + unit * radii;
            let normal = Vec3::new(
                unit.x / radii.x.max(1e-4),
                unit.y / radii.y.max(1e-4),
                unit.z / radii.z.max(1e-4),
            )
            .try_normalize()
            .unwrap_or(Vec3::Y);
            let u_coord = uv_u_range[0] + (uv_u_range[1] - uv_u_range[0]) * u_frac;
            verts.push(SkinnedVertex {
                pos,
                normal,
                uv: [u_coord, v_coord],
                joints: [joint, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
    }

    for lat in 0..lat_rings as u32 {
        let r0 = base_idx + lat * stride;
        let r1 = base_idx + (lat + 1) * stride;
        for lon in 0..stride {
            let next = (lon + 1) % stride;
            indices.extend_from_slice(&[r0 + lon, r1 + lon, r1 + next]);
            indices.extend_from_slice(&[r0 + lon, r1 + next, r0 + next]);
        }
    }
}

/// Appends a grounded boot / foot block with flat sole at `y = 0.0` extending toward `+Z` forward.
fn append_grounded_foot(
    verts: &mut Vec<SkinnedVertex>,
    indices: &mut Vec<u32>,
    ankle_pos: Vec3,
    toe_pos: Vec3,
    foot_joint: u16,
    toe_joint: u16,
    scale: f32,
) {
    let half_w = 0.044 * scale;
    let heel_z = ankle_pos.z - 0.045 * scale;
    let toe_z = toe_pos.z + 0.045 * scale;
    let top_y = ankle_pos.y.max(0.055 * scale);
    let toe_top_y = (0.036 * scale).min(top_y);
    let cx = ankle_pos.x;

    // 8-corner wedge box: flat sole at y = 0.0, tapered toe cap toward +Z.
    let corners = [
        (Vec3::new(cx - half_w, 0.0, heel_z), foot_joint, 0.0f32),
        (Vec3::new(cx + half_w, 0.0, heel_z), foot_joint, 0.0f32),
        (Vec3::new(cx + half_w * 0.92, 0.0, toe_z), toe_joint, 1.0f32),
        (Vec3::new(cx - half_w * 0.92, 0.0, toe_z), toe_joint, 1.0f32),
        (Vec3::new(cx - half_w * 0.90, top_y, heel_z), foot_joint, 0.0f32),
        (Vec3::new(cx + half_w * 0.90, top_y, heel_z), foot_joint, 0.0f32),
        (Vec3::new(cx + half_w * 0.80, toe_top_y, toe_z), toe_joint, 1.0f32),
        (Vec3::new(cx - half_w * 0.80, toe_top_y, toe_z), toe_joint, 1.0f32),
    ];

    let faces: [([usize; 4], Vec3); 6] = [
        ([0, 3, 2, 1], Vec3::NEG_Y), // sole
        ([4, 5, 6, 7], Vec3::Y),     // vamp/top
        ([3, 7, 6, 2], Vec3::Z),     // toe front (+Z forward)
        ([0, 1, 5, 4], Vec3::NEG_Z), // heel back
        ([1, 2, 6, 5], Vec3::X),     // +X side
        ([0, 4, 7, 3], Vec3::NEG_X), // -X side
    ];

    for (quad, face_normal) in faces {
        let base = verts.len() as u32;
        for (k, &ci) in quad.iter().enumerate() {
            let (pos, primary_j, t_toe) = corners[ci];
            let (joints, weights) = if primary_j == foot_joint {
                ([foot_joint, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
            } else {
                ([foot_joint, toe_joint, 0, 0], [1.0 - t_toe, t_toe, 0.0, 0.0])
            };
            let uv = match k {
                0 => [0.75, 0.0],
                1 => [1.0, 0.0],
                2 => [1.0, 0.25],
                _ => [0.75, 0.25],
            };
            verts.push(SkinnedVertex {
                pos,
                normal: face_normal,
                uv,
                joints,
                weights,
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

/// Extracts a procedural garment shell over `target_regions` using
/// [`extract_garment_shell_mesh`] from [`crate::mannequins`], preserving unit normals, UV0s,
/// and bone skinning weights while clamping feet/boots above the ground plane `y >= 0.0`.
fn build_wardrobe_shell(
    base_verts: &[SkinnedVertex],
    base_indices: &[u32],
    regions: &[BodyRegion],
    target_regions: &[BodyRegion],
    shell_offset: f32,
    uv_u_shift: f32,
) -> (Vec<SkinnedVertex>, Vec<u32>) {
    let raw_positions: Vec<[f32; 3]> = base_verts.iter().map(|v| v.pos.to_array()).collect();
    let raw_normals: Vec<[f32; 3]> = base_verts.iter().map(|v| v.normal.to_array()).collect();

    let (lifted_positions, shell_indices) = extract_garment_shell_mesh(
        &raw_positions,
        &raw_normals,
        base_indices,
        regions,
        target_regions,
        shell_offset,
    );
    if lifted_positions.is_empty() || shell_indices.is_empty() {
        return (Vec::new(), Vec::new());
    }

    // Reconstruct the exact deterministic first-seen source-vertex mapping used by
    // `extract_garment_shell_mesh` so each lifted vertex inherits its exact normal, UV, and weights.
    let v_count = base_verts.len().min(regions.len());
    let mut remap: Vec<Option<u32>> = vec![None; v_count];
    let mut shell_verts: Vec<SkinnedVertex> = Vec::with_capacity(lifted_positions.len());

    for tri in base_indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a >= v_count || b >= v_count || c >= v_count {
            continue;
        }
        if !target_regions.contains(&regions[a])
            || !target_regions.contains(&regions[b])
            || !target_regions.contains(&regions[c])
        {
            continue;
        }
        for orig in [a, b, c] {
            if remap[orig].is_none() {
                let idx = shell_verts.len();
                remap[orig] = Some(idx as u32);
                let src = base_verts[orig];
                let mut pos = Vec3::from_array(lifted_positions[idx]);
                // Keep ground contact flush at y = 0.0 for lower-leg/boot shells.
                if pos.y < 0.0 {
                    pos.y = 0.0;
                }
                shell_verts.push(SkinnedVertex {
                    pos,
                    normal: src.normal,
                    uv: [(src.uv[0] + uv_u_shift).rem_euclid(1.0), src.uv[1]],
                    joints: src.joints,
                    weights: src.weights,
                });
            }
        }
    }

    (shell_verts, shell_indices)
}

/// Generates the complete procedural humanoid body + wardrobe shells in Mixamo `+Z`-forward space.
fn build_procedural_hero_mesh(
    preset: FernbankHeroPreset,
    spec: &StandardMannequinSpec,
    joints: &[PlayerJoint],
) -> (Vec<SkinnedVertex>, Vec<u32>, Vec<CookedWardrobeShellSummary>) {
    let h = spec.height_meters;
    let s = h / 1.75;
    let is_male = preset == FernbankHeroPreset::WayfarerMale;

    let mut verts: Vec<SkinnedVertex> = Vec::with_capacity(1200);
    let mut indices: Vec<u32> = Vec::with_capacity(3600);

    let wp = |idx: usize| joints[idx].world_pos_mixamo;

    // 1. Torso & Pelvis (Hips=1 -> Spine=2 -> Spine1=3 -> Spine2=4)
    let hip_rx = if is_male { 0.145 * s } else { 0.155 * s };
    let waist_rx = if is_male { 0.132 * s } else { 0.114 * s };
    let chest_rx = if is_male { 0.178 * s } else { 0.152 * s };
    let depth_z = if is_male { 0.105 * s } else { 0.095 * s };

    append_tapered_limb(
        &mut verts,
        &mut indices,
        wp(1) - Vec3::new(0.0, 0.045 * h, 0.0),
        wp(2),
        hip_rx,
        depth_z,
        waist_rx,
        depth_z * 0.92,
        1,
        2,
        12,
        3,
        [0.0, 0.5],
        [0.25, 0.45],
    );
    append_tapered_limb(
        &mut verts,
        &mut indices,
        wp(2),
        wp(3),
        waist_rx,
        depth_z * 0.92,
        chest_rx * 0.94,
        depth_z * 1.02,
        2,
        3,
        12,
        3,
        [0.0, 0.5],
        [0.45, 0.65],
    );
    append_tapered_limb(
        &mut verts,
        &mut indices,
        wp(3),
        wp(4) + Vec3::new(0.0, 0.025 * h, 0.0),
        chest_rx * 0.94,
        depth_z * 1.02,
        chest_rx,
        depth_z * 0.96,
        3,
        4,
        12,
        3,
        [0.0, 0.5],
        [0.65, 0.85],
    );

    // 2. Neck (5) & Head (6) — crown hits exact `h` (`1.75 m` / `1.68 m`)
    append_tapered_limb(
        &mut verts,
        &mut indices,
        wp(4),
        wp(6),
        0.055 * s,
        0.055 * s,
        0.048 * s,
        0.048 * s,
        5,
        6,
        10,
        2,
        [0.5, 0.75],
        [0.70, 0.82],
    );
    let head_base_y = wp(6).y;
    let head_ry = ((h - head_base_y) * 0.5).max(0.05 * s);
    let head_center = Vec3::new(0.0, h - head_ry, 0.008 * s);
    append_ellipsoid(
        &mut verts,
        &mut indices,
        head_center,
        Vec3::new(0.076 * s, head_ry, 0.088 * s),
        6,
        12,
        8,
        [0.5, 0.75],
        [0.82, 1.0],
    );
    // Subtle nose / visor brow feature protruding toward `+Z` (Mixamo forward -> Hyper `+X`)
    append_ellipsoid(
        &mut verts,
        &mut indices,
        Vec3::new(0.0, head_center.y + 0.004 * s, head_center.z + 0.084 * s),
        Vec3::new(0.018 * s, 0.022 * s, 0.022 * s),
        24, // mixamorig:HeadFront
        8,
        4,
        [0.6, 0.7],
        [0.85, 0.92],
    );

    // 3. Left & Right Arms (Shoulder, Arm, ForeArm, Hand)
    let arm_r = if is_male { 0.046 * s } else { 0.038 * s };
    for (sh, ua, fa, ha) in [(8usize, 9usize, 10usize, 11usize), (12, 13, 14, 15)] {
        append_tapered_limb(
            &mut verts,
            &mut indices,
            wp(sh),
            wp(ua),
            arm_r * 1.15,
            arm_r * 1.15,
            arm_r * 1.05,
            arm_r * 1.05,
            sh as u16,
            ua as u16,
            8,
            2,
            [0.0, 0.25],
            [0.65, 0.80],
        );
        append_tapered_limb(
            &mut verts,
            &mut indices,
            wp(ua),
            wp(fa),
            arm_r * 1.05,
            arm_r * 1.05,
            arm_r * 0.84,
            arm_r * 0.84,
            ua as u16,
            fa as u16,
            8,
            3,
            [0.0, 0.25],
            [0.45, 0.65],
        );
        append_tapered_limb(
            &mut verts,
            &mut indices,
            wp(fa),
            wp(ha),
            arm_r * 0.84,
            arm_r * 0.84,
            arm_r * 0.65,
            arm_r * 0.65,
            fa as u16,
            ha as u16,
            8,
            3,
            [0.0, 0.25],
            [0.25, 0.45],
        );
        append_ellipsoid(
            &mut verts,
            &mut indices,
            wp(ha),
            Vec3::new(0.036 * s, 0.026 * s, 0.042 * s),
            ha as u16,
            8,
            4,
            [0.5, 0.65],
            [0.25, 0.35],
        );
    }

    // 4. Left & Right Legs + Grounded Feet (UpLeg, Leg, Foot, ToeBase)
    let thigh_r = if is_male { 0.072 * s } else { 0.068 * s };
    for (ul, lg, ft, tb) in [(16usize, 17usize, 18usize, 19usize), (20, 21, 22, 23)] {
        append_tapered_limb(
            &mut verts,
            &mut indices,
            wp(ul),
            wp(lg),
            thigh_r,
            thigh_r * 1.04,
            thigh_r * 0.74,
            thigh_r * 0.76,
            ul as u16,
            lg as u16,
            10,
            4,
            [0.25, 0.50],
            [0.20, 0.50],
        );
        append_tapered_limb(
            &mut verts,
            &mut indices,
            wp(lg),
            wp(ft),
            thigh_r * 0.74,
            thigh_r * 0.76,
            thigh_r * 0.52,
            thigh_r * 0.54,
            lg as u16,
            ft as u16,
            10,
            4,
            [0.25, 0.50],
            [0.0, 0.20],
        );
        append_grounded_foot(
            &mut verts,
            &mut indices,
            wp(ft),
            wp(tb),
            ft as u16,
            tb as u16,
            s,
        );
    }

    // 5. Procedural Wardrobe Shells via `mannequins::classify_skinned_vertex_regions`
    //    and `mannequins::extract_garment_shell_mesh` (jacket, trousers, boots).
    let joint_regions: Vec<BodyRegion> = joints
        .iter()
        .map(|j| body_region_from_bone_name(&j.name, Some(RigDialect::Mixamo)))
        .collect();
    let j4: Vec<[u16; 4]> = verts.iter().map(|v| v.joints).collect();
    let w4: Vec<[f32; 4]> = verts.iter().map(|v| v.weights).collect();
    let vertex_regions = classify_skinned_vertex_regions(&j4, &w4, &joint_regions);

    let wardrobe = preset.wardrobe_look();
    let top_regions = wardrobe.top_target_regions();
    let bottom_regions = wardrobe.bottom_target_regions();
    let boot_regions = vec![BodyRegion::Foot];

    let shell_specs = [
        ("wayfarer_jacket", top_regions.as_slice(), 0.012 * s, 0.15f32),
        ("wayfarer_trousers", bottom_regions.as_slice(), 0.008 * s, 0.30f32),
        ("wayfarer_boots", boot_regions.as_slice(), 0.009 * s, 0.45f32),
    ];

    let base_snapshot_verts = verts.clone();
    let base_snapshot_indices = indices.clone();
    let mut shell_summaries = Vec::with_capacity(shell_specs.len());

    for (shell_name, target_regs, offset, uv_shift) in shell_specs {
        let (s_verts, s_indices) = build_wardrobe_shell(
            &base_snapshot_verts,
            &base_snapshot_indices,
            &vertex_regions,
            target_regs,
            offset,
            uv_shift,
        );
        if !s_verts.is_empty() && !s_indices.is_empty() {
            let base = verts.len() as u32;
            shell_summaries.push(CookedWardrobeShellSummary {
                name: shell_name.to_owned(),
                vertex_count: s_verts.len() as u32,
                triangle_count: (s_indices.len() / 3) as u32,
            });
            verts.extend(s_verts);
            indices.extend(s_indices.into_iter().map(|ix| base + ix));
        }
    }

    // Clamp top vertex to exact `h` and bottom vertex to exact `0.0` so garment shell lift
    // never distorts the preset's canonical upright AABB height.
    for v in &mut verts {
        v.pos.y = v.pos.y.clamp(0.0, h);
    }

    (verts, indices, shell_summaries)
}

/// Cooks a Fernbank Track F player hero preset (`WayfarerMale` or `WayfarerFemale`) purely from
/// Foreplay's built-in `MPL-2.0` mannequin proportions, procedural geometry, and wardrobe shells
/// into a verified `FPSKIN01` `.fpa` binary, dedicated material entry (`900101` / `900102`), and
/// `actor.json` descriptor with zero dependency on Hyper's source archive.
pub fn cook_fernbank_player_fpa(preset: FernbankHeroPreset) -> Result<CookedPlayerRig, String> {
    let spec = preset.mannequin_spec();
    let joints = build_player_skeleton_mixamo(&spec);
    if joints.len() != FERNBANK_PLAYER_JOINT_COUNT {
        return Err(format!(
            "expected {FERNBANK_PLAYER_JOINT_COUNT} player joints, got {}",
            joints.len()
        ));
    }

    let (verts, indices, wardrobe_shells) = build_procedural_hero_mesh(preset, &spec, &joints);
    if verts.is_empty() || indices.len() < 3 || indices.len() % 3 != 0 {
        return Err("procedural player mesh produced empty or invalid triangle geometry".into());
    }

    let yaw_align = mixamo_to_hyper_yaw();
    let material_id = preset.material_id();
    let nv = verts.len();
    let ni = indices.len();

    let mut fpa_bytes = Vec::with_capacity(
        24 + joints.len() * 64 + 8 + nv * FPSKIN01_VERTEX_STRIDE + ni * 4,
    );

    // 1. Header: magic + (joints, nv, ni, np = 1)
    fpa_bytes.extend_from_slice(FPSKIN01_MAGIC);
    fpa_bytes.extend_from_slice(&(joints.len() as u32).to_le_bytes());
    fpa_bytes.extend_from_slice(&(nv as u32).to_le_bytes());
    fpa_bytes.extend_from_slice(&(ni as u32).to_le_bytes());
    fpa_bytes.extend_from_slice(&1u32.to_le_bytes());

    // 2. Joint table (25 joints: index 0 = ground-origin `root`, 1..=24 = Mixamo-24)
    for (ji, j) in joints.iter().enumerate() {
        let (rot, trans_m) = match ji {
            0 => (Quat::IDENTITY, Vec3::ZERO),
            1 => (
                (yaw_align * j.local_rot_mixamo).normalize(),
                yaw_align * j.local_trans_mixamo,
            ),
            _ => (j.local_rot_mixamo.normalize(), j.local_trans_mixamo),
        };
        let local_trs_ue = encode_joint_trs(Vec3::ONE, rot, trans_m);
        decode_joint_trs(local_trs_ue)
            .map_err(|e| format!("joint {ji} ({}) failed TRS validation: {e}", j.name))?;

        fpa_bytes.extend_from_slice(&(j.parent as u32).to_le_bytes());
        for f in local_trs_ue {
            fpa_bytes.extend_from_slice(&f.to_le_bytes());
        }
        let name_bytes = j.name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| format!("joint name too long: {}", j.name))?;
        fpa_bytes.extend_from_slice(&name_len.to_le_bytes());
        fpa_bytes.extend_from_slice(name_bytes);
    }

    // 3. Submesh part table (np = 1, dedicated Fernbank material ID)
    fpa_bytes.extend_from_slice(&material_id.to_le_bytes());
    fpa_bytes.extend_from_slice(&(ni as u32).to_le_bytes());

    // 4. Vertex buffer (64-byte stride, yaw-aligned into Hyper `+X`-forward space)
    for v in &verts {
        let pos_hyper = yaw_align * v.pos;
        let norm_hyper = (yaw_align * v.normal).try_normalize().unwrap_or(Vec3::Y);
        let enc_p = encode_position_ue_cm(pos_hyper);
        let enc_n = encode_normal_ue(norm_hyper);
        let packed_w = pack_skin_weights_65535(v.joints, v.weights, joints.len());

        for f in enc_p {
            fpa_bytes.extend_from_slice(&f.to_le_bytes());
        }
        for f in enc_n {
            fpa_bytes.extend_from_slice(&f.to_le_bytes());
        }
        for f in v.uv {
            fpa_bytes.extend_from_slice(&f.to_le_bytes());
        }
        for w in packed_w {
            fpa_bytes.extend_from_slice(&w.to_le_bytes());
        }
    }

    // 5. Index buffer
    for &idx in &indices {
        fpa_bytes.extend_from_slice(&idx.to_le_bytes());
    }

    // Verify strictly against the exact `hyper_actor.rs` binary parser invariants.
    let summary = decode_and_verify_fpskin01(&fpa_bytes)
        .map_err(|e| format!("cooked player FPSKIN01 failed verification: {e}"))?;
    let fpa_sha256 = sha256_hex(&fpa_bytes);
    let material = preset.material_entry();

    let actor_descriptor = FernbankPlayerActorDescriptor {
        asset_id: preset.asset_id().to_owned(),
        preset,
        rig_dialect: "mixamo_24_plus_root".to_owned(),
        bind_stance: BindStance::APose45,
        provenance: "Foreplay MPL-2.0 procedural standard mannequin + wardrobe shells (zero Hyper source dependency)".to_owned(),
        fpa_filename: preset.fpa_filename().to_owned(),
        fpa_sha256: fpa_sha256.clone(),
        material_id,
        materials: summary.material_ids.clone(),
        joints: summary.joint_count,
        joint_names: summary.joint_names.clone(),
        vertices: summary.vertex_count,
        triangles: summary.triangle_count,
        aabb_min: summary.aabb_min,
        aabb_max: summary.aabb_max,
        height_meters: summary.height_meters,
        wardrobe_shells,
        sockets: spec.sockets,
    };
    let actor_json = serde_json::to_string_pretty(&actor_descriptor)
        .map_err(|e| format!("failed to serialize actor.json: {e}"))?;

    Ok(CookedPlayerRig {
        preset,
        fpa_bytes,
        fpa_sha256,
        material_id,
        material,
        actor_descriptor,
        actor_json,
        summary,
    })
}

/// Replacement lifecycle status for one Fernbank Track F asset group (matches `docs/ports/fernbank/assets.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AssetGroupStatus {
    Planned,
    Specified,
    Converted,
    Integrated,
    Verified,
}

impl AssetGroupStatus {
    /// Returns `true` when the asset group has been replaced in Track F (`Integrated` or `Verified`).
    #[must_use]
    pub const fn is_replaced(self) -> bool {
        matches!(self, Self::Integrated | Self::Verified)
    }
}

/// One asset group entry in a Fernbank asset replacement register.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssetGroupRecord {
    pub id: String,
    pub name: String,
    pub status: AssetGroupStatus,
    #[serde(default)]
    pub replacement_refs: Vec<String>,
}

/// A flagged Hyper source fallback reference detected during [`FernbankAssetIndependenceAudit`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HyperFallbackFinding {
    pub location: String,
    pub matched_token: String,
    pub value: String,
}

/// Structured independence audit report emitted by [`FernbankAssetIndependenceAudit::evaluate`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FernbankIndependenceReport {
    pub total_groups: usize,
    pub replaced_groups: usize,
    pub replacement_percent: f32,
    pub unreplaced_group_ids: Vec<String>,
    pub hyper_fallback_findings: Vec<HyperFallbackFinding>,
    pub material_ids_audited: Vec<u32>,
    pub non_fernbank_material_ids: Vec<u32>,
}

impl FernbankIndependenceReport {
    /// Returns `true` iff at least one asset group is registered, 100% of groups are replaced,
    /// zero Hyper source fallback tokens were found, and every audited material ID belongs to
    /// the Fernbank-owned range (`>= 900_000`).
    #[must_use]
    pub fn is_fully_independent(&self) -> bool {
        self.total_groups > 0
            && self.replaced_groups == self.total_groups
            && self.hyper_fallback_findings.is_empty()
            && self.non_fernbank_material_ids.is_empty()
    }
}

/// Automated Track F independence auditor scanning an override manifest, asset register,
/// material IDs, and arbitrary asset path references for Hyper source fallbacks.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FernbankAssetIndependenceAudit {
    pub groups: Vec<AssetGroupRecord>,
    pub manifest: Option<FernbankOverrideManifest>,
    pub material_ids: Vec<u32>,
    pub extra_references: BTreeMap<String, String>,
}

impl FernbankAssetIndependenceAudit {
    /// Creates an empty independence audit builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Attaches a [`FernbankOverrideManifest`] to be scanned for Hyper fallback references.
    #[must_use]
    pub fn with_manifest(mut self, manifest: FernbankOverrideManifest) -> Self {
        self.manifest = Some(manifest);
        self
    }

    /// Adds a single [`AssetGroupRecord`] to the audited register.
    #[must_use]
    pub fn with_group(mut self, group: AssetGroupRecord) -> Self {
        self.groups.push(group);
        self
    }

    /// Adds multiple [`AssetGroupRecord`] entries to the audited register.
    #[must_use]
    pub fn with_groups(mut self, groups: impl IntoIterator<Item = AssetGroupRecord>) -> Self {
        self.groups.extend(groups);
        self
    }

    /// Adds material IDs to verify they are disjoint from legacy Hyper material IDs (`>= 900_000`).
    #[must_use]
    pub fn with_material_ids(mut self, ids: impl IntoIterator<Item = u32>) -> Self {
        self.material_ids.extend(ids);
        self
    }

    /// Adds an arbitrary named reference (e.g. from `actor.json` or material tables) to scan.
    #[must_use]
    pub fn with_reference(
        mut self,
        location: impl Into<String>,
        value: impl Into<String>,
    ) -> Self {
        self.extra_references.insert(location.into(), value.into());
        self
    }

    /// Scans all registered asset groups, override manifest fields, material IDs, and extra
    /// references, returning a [`FernbankIndependenceReport`].
    #[must_use]
    pub fn evaluate(&self) -> FernbankIndependenceReport {
        let total_groups = self.groups.len();
        let mut replaced_groups = 0usize;
        let mut unreplaced_group_ids = Vec::new();
        let mut findings = Vec::new();

        for group in &self.groups {
            if group.status.is_replaced() {
                replaced_groups += 1;
            } else {
                unreplaced_group_ids.push(group.id.clone());
            }
            for (idx, r) in group.replacement_refs.iter().enumerate() {
                scan_string_for_hyper_tokens(
                    &format!("group[{}].replacement_refs[{idx}]", group.id),
                    r,
                    &mut findings,
                );
            }
        }

        if let Some(manifest) = &self.manifest {
            for (body_id, entry) in &manifest.bodies {
                scan_string_for_hyper_tokens(
                    &format!("manifest.bodies[{body_id}].fpa"),
                    &entry.fpa,
                    &mut findings,
                );
                scan_string_for_hyper_tokens(
                    &format!("manifest.bodies[{body_id}].json"),
                    &entry.json,
                    &mut findings,
                );
                if let Some(mr) = &entry.motion_root {
                    scan_string_for_hyper_tokens(
                        &format!("manifest.bodies[{body_id}].motion_root"),
                        mr,
                        &mut findings,
                    );
                }
                if let Some(nr) = &entry.native_root {
                    scan_string_for_hyper_tokens(
                        &format!("manifest.bodies[{body_id}].native_root"),
                        nr,
                        &mut findings,
                    );
                }
                if let Some(md) = &entry.materials_dir {
                    scan_string_for_hyper_tokens(
                        &format!("manifest.bodies[{body_id}].materials_dir"),
                        md,
                        &mut findings,
                    );
                }
            }
            for (clip_id, clip_path) in &manifest.clips {
                scan_string_for_hyper_tokens(
                    &format!("manifest.clips[{clip_id}]"),
                    clip_path,
                    &mut findings,
                );
            }
        }

        for (location, value) in &self.extra_references {
            scan_string_for_hyper_tokens(location, value, &mut findings);
        }

        let non_fernbank_material_ids: Vec<u32> = self
            .material_ids
            .iter()
            .copied()
            .filter(|&id| id < FERNBANK_MATERIAL_ID_MIN)
            .collect();

        let replacement_percent = if total_groups == 0 {
            0.0
        } else {
            (replaced_groups as f32 / total_groups as f32) * 100.0
        };

        FernbankIndependenceReport {
            total_groups,
            replaced_groups,
            replacement_percent,
            unreplaced_group_ids,
            hyper_fallback_findings: findings,
            material_ids_audited: self.material_ids.clone(),
            non_fernbank_material_ids,
        }
    }

    /// Convenience gate returning `true` iff this audit passes 100% Track F independence.
    #[must_use]
    pub fn is_fully_independent(&self) -> bool {
        self.evaluate().is_fully_independent()
    }
}

fn scan_string_for_hyper_tokens(
    location: &str,
    value: &str,
    out: &mut Vec<HyperFallbackFinding>,
) {
    let lower = value.to_ascii_lowercase();
    for &token in &FERNBANK_FORBIDDEN_HYPER_TOKENS {
        if lower.contains(&token.to_ascii_lowercase()) {
            out.push(HyperFallbackFinding {
                location: location.to_owned(),
                matched_token: token.to_owned(),
                value: value.to_owned(),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fernbank_cook::FernbankBodyOverride;

    #[test]
    fn male_and_female_presets_cook_and_pass_fpskin01_verification() {
        for preset in FernbankHeroPreset::ALL {
            let cooked = cook_fernbank_player_fpa(preset)
                .unwrap_or_else(|e| panic!("{preset:?} failed to cook: {e}"));

            let verified = decode_and_verify_fpskin01(&cooked.fpa_bytes)
                .unwrap_or_else(|e| panic!("{preset:?} failed FPSKIN01 verification: {e}"));
            assert_eq!(verified, cooked.summary);
            assert_eq!(cooked.fpa_sha256.len(), 64);
            assert_eq!(cooked.fpa_sha256, sha256_hex(&cooked.fpa_bytes));
            assert!(verified.vertex_count >= 400);
            assert!(verified.triangle_count >= 500);
            assert!(verified.min_bind_det_abs >= 0.999);
            assert_eq!(cooked.actor_descriptor.wardrobe_shells.len(), 3);
            assert!(cooked.actor_json.contains(preset.asset_id()));
        }
    }

    #[test]
    fn upright_aabb_plus_x_forward_and_ground_origin_root_hierarchy() {
        for (preset, expected_h) in [
            (FernbankHeroPreset::WayfarerMale, 1.75_f32),
            (FernbankHeroPreset::WayfarerFemale, 1.68_f32),
        ] {
            let cooked = cook_fernbank_player_fpa(preset).expect("cook succeeds");
            let s = &cooked.summary;

            // Exact 25-joint hierarchy with ground-origin `root` at index 0 + 24 Mixamo joints.
            assert_eq!(s.joint_count, FERNBANK_PLAYER_JOINT_COUNT);
            assert_eq!(s.joint_names[0], "root");
            assert_eq!(s.joint_names[1], "mixamorig:Hips");
            for (i, &expected_name) in MIXAMO_24_BONE_NAMES.iter().enumerate() {
                assert_eq!(s.joint_names[i + 1], expected_name);
            }

            // Upright AABB grounded at y == 0.0 and matching target height.
            assert!(
                s.aabb_min[1].abs() < 1e-4,
                "{preset:?} aabb_min.y={} should be flush at 0.0",
                s.aabb_min[1]
            );
            assert!(
                (s.height_meters - expected_h).abs() < 1e-3,
                "{preset:?} height {} != expected {expected_h}",
                s.height_meters
            );

            // Hyper `+X` forward orientation: shoulder/arm span along `±Z` exceeds front-to-back
            // depth along `±X`, and toes/face extend further in `+X` than `-X`.
            let depth_x = s.aabb_max[0] - s.aabb_min[0];
            let span_z = s.aabb_max[2] - s.aabb_min[2];
            assert!(
                span_z > depth_x,
                "{preset:?} expected lateral ±Z span ({span_z:.3}) > front-back ±X depth ({depth_x:.3})"
            );
            assert!(
                s.aabb_max[0] > -s.aabb_min[0],
                "{preset:?} expected +X forward nose/toes ({:.3}) > -X back ({:.3})",
                s.aabb_max[0],
                -s.aabb_min[0]
            );
        }
    }

    #[test]
    fn every_vertex_skin_weight_sums_to_65535_and_uses_valid_joint_indices() {
        let cooked = cook_fernbank_player_fpa(FernbankHeroPreset::WayfarerMale).expect("cook");
        // Re-verify raw vertex weight table directly in addition to `decode_and_verify_fpskin01`.
        let summary = decode_and_verify_fpskin01(&cooked.fpa_bytes).expect("valid fpskin01");
        assert_eq!(summary.joint_count, 25);

        let nv = summary.vertex_count as usize;
        let ni = summary.index_count as usize;
        let v_end = cooked.fpa_bytes.len() - ni * 4;
        let v_start = v_end - nv * FPSKIN01_VERTEX_STRIDE;
        let v_buf = &cooked.fpa_bytes[v_start..v_end];

        for (vi, row) in v_buf.chunks_exact(FPSKIN01_VERTEX_STRIDE).enumerate() {
            let mut sum = 0u32;
            for w_bytes in row[32..].chunks_exact(4) {
                let packed = u32::from_le_bytes([w_bytes[0], w_bytes[1], w_bytes[2], w_bytes[3]]);
                let joint = packed >> 16;
                let weight = packed & 0xFFFF;
                assert!(
                    joint < summary.joint_count as u32,
                    "vertex {vi} joint {joint} out of bounds"
                );
                sum += weight;
            }
            assert_eq!(sum, 65535, "vertex {vi} weight sum != 65535");
        }
    }

    #[test]
    fn dedicated_fernbank_material_ids_and_zero_hyper_references_in_actor_json() {
        let male = cook_fernbank_player_fpa(FernbankHeroPreset::WayfarerMale).expect("male");
        let female = cook_fernbank_player_fpa(FernbankHeroPreset::WayfarerFemale).expect("female");

        assert_eq!(male.material_id, 900_101);
        assert_eq!(female.material_id, 900_102);
        assert_eq!(male.summary.material_ids, vec![900_101]);
        assert_eq!(female.summary.material_ids, vec![900_102]);
        assert!(male.material_id >= FERNBANK_MATERIAL_ID_MIN);
        assert!(female.material_id >= FERNBANK_MATERIAL_ID_MIN);

        for (label, rig) in [("male", &male), ("female", &female)] {
            let audit = FernbankAssetIndependenceAudit::new()
                .with_group(AssetGroupRecord {
                    id: "F-03".to_owned(),
                    name: "Player Character".to_owned(),
                    status: AssetGroupStatus::Verified,
                    replacement_refs: vec![rig.actor_descriptor.fpa_filename.clone()],
                })
                .with_material_ids(rig.summary.material_ids.iter().copied())
                .with_reference("actor.json", rig.actor_json.clone());
            let report = audit.evaluate();
            assert!(
                report.is_fully_independent(),
                "{label} actor.json should be 100% independent, got: {report:?}"
            );
        }
    }

    #[test]
    fn independence_audit_detects_partial_progress_and_hyper_fallback_tokens() {
        let mut partial_manifest = FernbankOverrideManifest::default();
        partial_manifest.bodies.insert(
            "2855".to_owned(),
            FernbankBodyOverride {
                fpa: "motion/fernbank_mannequin.fpa".to_owned(),
                json: "motion/2855.json".to_owned(),
                motion_root: Some("motion".to_owned()),
                native_root: Some("motion/native".to_owned()),
                materials_dir: Some("materials".to_owned()),
                sha256: None,
            },
        );
        partial_manifest.bodies.insert(
            "actor".to_owned(),
            FernbankBodyOverride {
                fpa: "port-archives/hyper-gamedev-suite/SKM_Manny.fpa".to_owned(),
                json: "motion/actor.json".to_owned(),
                motion_root: None,
                native_root: None,
                materials_dir: Some("MI_Manny_01".to_owned()),
                sha256: None,
            },
        );
        partial_manifest.clips.insert(
            "idle".to_owned(),
            "SKM_Quinn_Idle.fpclip".to_owned(),
        );

        let audit = FernbankAssetIndependenceAudit::new()
            .with_manifest(partial_manifest)
            .with_groups([
                AssetGroupRecord {
                    id: "F-01".to_owned(),
                    name: "NPC Mannequin".to_owned(),
                    status: AssetGroupStatus::Integrated,
                    replacement_refs: vec!["motion/fernbank_mannequin.fpa".to_owned()],
                },
                AssetGroupRecord {
                    id: "F-02".to_owned(),
                    name: "NPC Animations".to_owned(),
                    status: AssetGroupStatus::Integrated,
                    replacement_refs: vec!["motion/fernbank_walk.fpclip".to_owned()],
                },
                AssetGroupRecord {
                    id: "F-03".to_owned(),
                    name: "Player Character".to_owned(),
                    status: AssetGroupStatus::Planned,
                    replacement_refs: vec![],
                },
                AssetGroupRecord {
                    id: "F-04".to_owned(),
                    name: "Materials".to_owned(),
                    status: AssetGroupStatus::Planned,
                    replacement_refs: vec![],
                },
            ])
            .with_material_ids([900_001, 2855]);

        let report = audit.evaluate();
        assert!(!audit.is_fully_independent());
        assert!(!report.is_fully_independent());
        assert_eq!(report.total_groups, 4);
        assert_eq!(report.replaced_groups, 2);
        assert!((report.replacement_percent - 50.0).abs() < 1e-4);
        assert_eq!(report.unreplaced_group_ids, vec!["F-03", "F-04"]);
        assert_eq!(report.non_fernbank_material_ids, vec![2855]);

        let matched: Vec<&str> = report
            .hyper_fallback_findings
            .iter()
            .map(|f| f.matched_token.as_str())
            .collect();
        assert!(matched.contains(&"SKM_Manny"));
        assert!(matched.contains(&"SKM_Quinn"));
        assert!(matched.contains(&"MI_Manny"));
        assert!(matched.contains(&"port-archives"));
    }

    #[test]
    fn independence_audit_passes_for_fully_independent_fernbank_manifest() {
        let male = cook_fernbank_player_fpa(FernbankHeroPreset::WayfarerMale).expect("male");
        let female = cook_fernbank_player_fpa(FernbankHeroPreset::WayfarerFemale).expect("female");

        let mut full_manifest = FernbankOverrideManifest::default();
        full_manifest.bodies.insert(
            "2855".to_owned(),
            FernbankBodyOverride {
                fpa: "motion/fernbank_mannequin.fpa".to_owned(),
                json: "motion/2855.json".to_owned(),
                motion_root: Some("motion".to_owned()),
                native_root: Some("motion/native".to_owned()),
                materials_dir: Some("materials".to_owned()),
                sha256: None,
            },
        );
        full_manifest.bodies.insert(
            "actor_male".to_owned(),
            FernbankBodyOverride {
                fpa: format!("motion/{}", male.actor_descriptor.fpa_filename),
                json: "motion/actor.json".to_owned(),
                motion_root: Some("motion".to_owned()),
                native_root: Some("motion/native".to_owned()),
                materials_dir: Some("materials".to_owned()),
                sha256: Some(male.fpa_sha256.clone()),
            },
        );
        full_manifest.bodies.insert(
            "actor_female".to_owned(),
            FernbankBodyOverride {
                fpa: format!("motion/{}", female.actor_descriptor.fpa_filename),
                json: "motion/actor_female.json".to_owned(),
                motion_root: Some("motion".to_owned()),
                native_root: Some("motion/native".to_owned()),
                materials_dir: Some("materials".to_owned()),
                sha256: Some(female.fpa_sha256.clone()),
            },
        );

        let audit = FernbankAssetIndependenceAudit::new()
            .with_manifest(full_manifest)
            .with_groups([
                AssetGroupRecord {
                    id: "F-01".to_owned(),
                    name: "NPC Mannequin".to_owned(),
                    status: AssetGroupStatus::Verified,
                    replacement_refs: vec!["motion/fernbank_mannequin.fpa".to_owned()],
                },
                AssetGroupRecord {
                    id: "F-02".to_owned(),
                    name: "NPC Animations".to_owned(),
                    status: AssetGroupStatus::Verified,
                    replacement_refs: vec!["motion/fernbank_walk.fpclip".to_owned()],
                },
                AssetGroupRecord {
                    id: "F-03".to_owned(),
                    name: "Player Character".to_owned(),
                    status: AssetGroupStatus::Verified,
                    replacement_refs: vec![
                        male.actor_descriptor.fpa_filename.clone(),
                        female.actor_descriptor.fpa_filename.clone(),
                    ],
                },
            ])
            .with_material_ids([900_001, male.material_id, female.material_id]);

        let report = audit.evaluate();
        assert!(audit.is_fully_independent());
        assert!(report.is_fully_independent());
        assert!((report.replacement_percent - 100.0).abs() < 1e-4);
        assert!(report.unreplaced_group_ids.is_empty());
        assert!(report.hyper_fallback_findings.is_empty());
        assert!(report.non_fernbank_material_ids.is_empty());
    }
}
