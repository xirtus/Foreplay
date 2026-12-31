// SPDX-License-Identifier: MPL-2.0
//! Standalone 1:1 Voyager FPS Rust Rewrite (`voyager_fps`)
//!
//! Directly playable `wgpu 30` Metal HDR game binary powered by `foreplay_fps::voyager_port`,
//! real extracted Voyager `.umap` levels (`world.json`), `.fpm` static meshes (`FPUE5MSH`),
//! `.fpa` weapon & character skeletal meshes (`FPSKIN01` 64B + `FPSKIN02` 80B), and real
//! `.fpclip` skeletal keyframe poses via `foreplay_core::mounted_motion::MountedMotion`.
//!
//! Run interactively:
//!   `cargo run --release -p foreplay-player --bin voyager_fps`
//! Headless verification / smoke:
//!   `cargo run --release -p foreplay-player --bin voyager_fps -- --verify`
//!   `cargo run --release -p foreplay-player --bin voyager_fps -- --smoke`

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use bevy_math::{Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use egui::{Align2, Color32, FontId, Pos2, Rect, Stroke, StrokeKind, pos2, vec2};
use foreplay_core::locomotion_crafter::JointTrs;
#[path = "../voyager_audio.rs"]
mod voyager_audio;
#[path = "../voyager_env.rs"]
mod voyager_env;
#[path = "../voyager_motion.rs"]
mod voyager_motion;
#[path = "../voyager_vfx.rs"]
mod voyager_vfx;

use foreplay_fps::voyager_port::{
    EnergyAbilityEvent, EnergyAbilityKind, EnergyAbilityState, EnergyCastContext, VOYAGER_DT,
    VOYAGER_MAIN_CHAR_MAX_HEALTH, VoyagerBallisticSolver, VoyagerBarrelKind, VoyagerBurnState,
    VoyagerCombatCondition, VoyagerCombatConditionInput, VoyagerCrosshairKind, VoyagerDamageKind,
    VoyagerFireMode, VoyagerGadgetEvent, VoyagerGadgetInput, VoyagerGadgetKind,
    VoyagerGadgetLoadout, VoyagerMeleeController, VoyagerMeleeKind, VoyagerMountedGun,
    VoyagerMountedGunEvent, VoyagerMountedGunInput, VoyagerOpticSpec, VoyagerRadialBlastSpec,
    VoyagerReloadState, VoyagerShotOrigin, VoyagerStanceInput, VoyagerTacticalStance,
    VoyagerVitalActor, VoyagerWeaponArchetype, VoyagerWeaponController, VoyagerWeaponEvent,
    VoyagerWeaponInput, resolve_radial_blast,
};
use foreplay_fps::{
    BallisticObstacle, BallisticTarget, HeatStatus, HitZone, LocomotionMode, Projectile,
    SurfaceMaterial, TacticalLocomotionConfig, TraversalProbe,
};
use foreplay_player::fernbank_brand::{FernbankBrandTokens, sanitize_fernbank_label};
use serde::Deserialize;
use voyager_audio::{VoyagerAudioCue, VoyagerAudioEngine};
use voyager_env::{ScopeOverlayTextures, VoyagerEnvCatalog};
use voyager_motion::{
    AnimClipSlot, FpaSkeleton, MAX_BONES, MontagePlayback, SKEL_HERO_ID, SKEL_MANNEQUIN_MAIN_ID,
    SKEL_MANNY_ID, SKEL_MINIBOT_ID, SKEL_MURDOCK_ID, SKEL_QUINN_ID, SKEL_SHADOW_OPS_ID,
    SKEL_SPIDER_ID, SKEL_TROOPER_ID, VoyagerMotionBank, viewmodel_reload_transform,
};
use voyager_vfx::{VoyagerVfxGpu, VoyagerVfxSim};
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowAttributes, WindowId};

const WINDOW_TITLE: &str = "Foreplay — Voyager FPS 1:1 Port";
const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SHADOW_MAP_SIZE: u32 = 2048;
const SHADOW_HALF_EXTENT: f32 = 42.0;

const FPM_MAX_VERTS: usize = 1_000_000;
const FPM_MAX_INDICES: usize = 6_000_000;
const FPM_MAX_SECTIONS: usize = 256;
const FPM_STRIDE: usize = 32;

const FPSKIN_MAX_VERTS: usize = 1_000_000;
const FPSKIN_MAX_INDICES: usize = 6_000_000;
const FPSKIN01_STRIDE: usize = 64;
const FPSKIN02_STRIDE: usize = 80;
const MAX_COOKED_TRIS: usize = 120_000;
const MAX_COL_TRIS_PER_MESH: usize = 16_000;
const MAX_LOCAL_LIGHTS: usize = 64;
const MAX_WORLD_TEX_DIM: u32 = 512;
const MAX_HERO_TEX_DIM: u32 = 1024;

const PLAYER_ID: u64 = 1;
const ENEMY_TEAM_OWNER_BASE: u64 = 10_000;
const PLAYER_EYE_STANDING_M: f32 = 1.65;
const PLAYER_RADIUS_M: f32 = 0.42;
const PLAYER_HEIGHT_M: f32 = 1.78;
const STEP_UP_HEIGHT_M: f32 = 0.58;
const VM_NEAR_M: f32 = 0.02;
const VM_FAR_M: f32 = 8.0;

/// Exact Voyager UE `DefaultGravityZ = -1800.0 cm/s²` (`-18.0 m/s²`).
const GRAVITY_MPS2: f32 = 18.0;
/// Exact Voyager 3P `SpringArm = 600 cm` (`6.0 m`).
const SPRING_ARM_3P_M: f32 = 6.0;
/// Exact `BP_ActionFirstPersonPerspective` pitch clamp `[-70°, +65°]`.
const PITCH_MIN_RAD: f32 = -70.0 * PI / 180.0;
const PITCH_MAX_RAD: f32 = 65.0 * PI / 180.0;
/// Exact `BP_MainCharParent` hip FOV (`89.42416°`).
const HIP_FOV_DEG: f32 = 89.42416;
/// Exact `BP_WeaponParent::ActivateScope` zoomed FOV (`20.0°`).
const ACTIVATE_SCOPE_FOV_DEG: f32 = 20.0;

const SHOWCASE_MAPS: [&str; 5] = [
    "LevelWeapons",
    "LevelScifiHallway",
    "LevelCity",
    "LevelAdvancedAI",
    "LevelDestructibles",
];

const SKEL_ASSAULT_RIFLE_ID: u32 = 6836;
const SKEL_GRIM_ELECTRIC_ID: u32 = 6864;
const SKEL_GRIM_FLAME_ID: u32 = 6867;
const SKEL_HEAVY_MG_ID: u32 = 6897;
const SKEL_LAUNCHER_ID: u32 = 6900;
const SKEL_MURDOCK_SHOTGUN_ID: u32 = 6961;
const SKEL_TWINBLAST_PISTOL_ID: u32 = 6964;
const SKEL_PLASMA_RIFLE_ID: u32 = 6970;
const SKEL_SNIPER_RIFLE_ID: u32 = 6974;

const SKEL_BLADE_BLACK_KNIGHT_ID: u32 = 6909;
const SKEL_BLADE_GLIMMER_ID: u32 = 6927;
const SKEL_BLADE_HERO_SWORD_ID: u32 = 6931;
const SKEL_BLADE_ICE_AXE_ID: u32 = 6933;

const MESH_BARREL_ID: u32 = 6840;
const MESH_GRENADE_ID: u32 = 2366;
const MESH_ROCKET_ID: u32 = 3381;
const MESH_VASE1_ID: u32 = 273;
const MESH_VASE2_ID: u32 = 274;
const MESH_BOX_ID: u32 = 279;
const MESH_VREDITOR_CUBE_02_ID: u32 = 6466;
const MESH_VREDITOR_CUBE_03_ID: u32 = 6467;

const SYNTH_ENGINE_CUBE_ID: u32 = 1_000_001;
const SYNTH_ENGINE_PLANE_ID: u32 = 1_000_002;
const SYNTH_ENGINE_CYLINDER_ID: u32 = 1_000_004;
const SYNTH_TEMPLATE_FLOOR_ID: u32 = 1_000_010;

const MAT_GENERIC_PBR: f32 = 0.0;
const MAT_BRUSHED_STEEL: f32 = 4.0;
const MAT_EMISSIVE_TECH: f32 = 6.0;

/// Canonical 10 playable Voyager firearms bound to keys `1..0` / `Tab`.
pub const PLAYABLE_FIREARMS: [VoyagerWeaponArchetype; 10] = [
    VoyagerWeaponArchetype::Carbine,
    VoyagerWeaponArchetype::BlastPistol,
    VoyagerWeaponArchetype::ElectricGun,
    VoyagerWeaponArchetype::FlameThrower,
    VoyagerWeaponArchetype::HeavyMachineGun,
    VoyagerWeaponArchetype::Launcher,
    VoyagerWeaponArchetype::Shotgun,
    VoyagerWeaponArchetype::PlasmaRifle,
    VoyagerWeaponArchetype::SniperRifle,
    VoyagerWeaponArchetype::Sidearm,
];

/// Canonical 5 optics cycled with `O`.
pub const PLAYABLE_OPTICS: [VoyagerOpticSpec; 5] = [
    VoyagerOpticSpec::IronSights,
    VoyagerOpticSpec::RedDot1x,
    VoyagerOpticSpec::Holo1_5x,
    VoyagerOpticSpec::Acog4x,
    VoyagerOpticSpec::Sniper8x,
];

#[must_use]
const fn optic_display_name(optic: VoyagerOpticSpec) -> &'static str {
    match optic {
        VoyagerOpticSpec::IronSights => "Iron Sights",
        VoyagerOpticSpec::RedDot1x => "Red Dot 1x",
        VoyagerOpticSpec::Holo1_5x => "Holo 1.5x",
        VoyagerOpticSpec::Acog4x => "ACOG 4x BDC",
        VoyagerOpticSpec::Variable6x => "Variable 6x",
        VoyagerOpticSpec::Sniper8x => "Sniper 8x Mil-Dot",
    }
}

#[must_use]
const fn optic_reticle_kind(optic: VoyagerOpticSpec) -> u8 {
    match optic {
        VoyagerOpticSpec::IronSights => 0,
        VoyagerOpticSpec::RedDot1x => 1,
        VoyagerOpticSpec::Holo1_5x => 2,
        VoyagerOpticSpec::Acog4x => 3,
        VoyagerOpticSpec::Variable6x | VoyagerOpticSpec::Sniper8x => 4,
    }
}

#[must_use]
const fn fire_mode_label(mode: VoyagerFireMode) -> &'static str {
    match mode {
        VoyagerFireMode::Safe => "SAFE",
        VoyagerFireMode::Semi => "SEMI",
        VoyagerFireMode::Burst => "BURST-3",
        VoyagerFireMode::Auto => "AUTO",
    }
}

#[must_use]
const fn melee_display_name(kind: VoyagerMeleeKind) -> &'static str {
    match kind {
        VoyagerMeleeKind::HeroSword => "Hero Sword",
        VoyagerMeleeKind::CyberBladeGreen => "Cyber Blade (Emerald)",
        VoyagerMeleeKind::CyberBladeRed => "Cyber Blade (Crimson)",
        VoyagerMeleeKind::Glimmer => "Glimmer Edge",
        VoyagerMeleeKind::GruntlingWeapon => "Breaker Claw",
        VoyagerMeleeKind::IceAxe => "Tactical Ice Axe",
        VoyagerMeleeKind::Machette => "Combat Machete",
    }
}

#[must_use]
const fn weapon_skeletal_id(arch: VoyagerWeaponArchetype) -> Option<u32> {
    match arch {
        VoyagerWeaponArchetype::Carbine => Some(SKEL_ASSAULT_RIFLE_ID),
        VoyagerWeaponArchetype::BlastPistol | VoyagerWeaponArchetype::Sidearm => {
            Some(SKEL_TWINBLAST_PISTOL_ID)
        }
        VoyagerWeaponArchetype::ElectricGun => Some(SKEL_GRIM_ELECTRIC_ID),
        VoyagerWeaponArchetype::FlameThrower => Some(SKEL_GRIM_FLAME_ID),
        VoyagerWeaponArchetype::HeavyMachineGun => Some(SKEL_HEAVY_MG_ID),
        VoyagerWeaponArchetype::Launcher => Some(SKEL_LAUNCHER_ID),
        VoyagerWeaponArchetype::Shotgun => Some(SKEL_MURDOCK_SHOTGUN_ID),
        VoyagerWeaponArchetype::PlasmaRifle | VoyagerWeaponArchetype::PlasmaVehicleWeapon => {
            Some(SKEL_PLASMA_RIFLE_ID)
        }
        VoyagerWeaponArchetype::SniperRifle | VoyagerWeaponArchetype::MarksmanRifle => {
            Some(SKEL_SNIPER_RIFLE_ID)
        }
        VoyagerWeaponArchetype::Smg => Some(SKEL_ASSAULT_RIFLE_ID),
        VoyagerWeaponArchetype::MountedGun => None,
    }
}

#[must_use]
const fn melee_skeletal_id(kind: VoyagerMeleeKind) -> u32 {
    match kind {
        VoyagerMeleeKind::HeroSword => SKEL_BLADE_HERO_SWORD_ID,
        VoyagerMeleeKind::CyberBladeGreen | VoyagerMeleeKind::CyberBladeRed => {
            SKEL_BLADE_BLACK_KNIGHT_ID
        }
        VoyagerMeleeKind::Glimmer => SKEL_BLADE_GLIMMER_ID,
        VoyagerMeleeKind::IceAxe => SKEL_BLADE_ICE_AXE_ID,
        VoyagerMeleeKind::GruntlingWeapon | VoyagerMeleeKind::Machette => 6906,
    }
}

// ============================================================================
// 1. Archive Discovery & `.fpm` / `.fpa` (`FPSKIN01` + `FPSKIN02`) / `.fpclip` Parsers
// ============================================================================

fn find_voyager_archive_dir() -> Option<PathBuf> {
    let candidates = [
        PathBuf::from("port_mounts/port-archives/voyager-fps"),
        PathBuf::from("../port_mounts/port-archives/voyager-fps"),
        PathBuf::from("../../port_mounts/port-archives/voyager-fps"),
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../port_mounts/port-archives/voyager-fps"),
    ];
    candidates
        .into_iter()
        .find(|p| p.join("scene/world.json").is_file())
}

fn find_voyager_ue_root() -> Option<PathBuf> {
    if let Some(env_p) = std::env::var_os("VOYAGER_UE_ROOT") {
        let p = PathBuf::from(env_p);
        if p.join("Content/Voyager").is_dir() {
            return Some(p);
        }
    }
    let home = std::env::var_os("HOME").map(PathBuf::from)?;
    let p = home.join("Documents/Unreal Projects/VoyagerThirdPersonShooter");
    p.join("Content/Voyager").is_dir().then_some(p)
}

#[inline]
fn take_bytes<'a>(c: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
    let (head, tail) = c.split_at_checked(n)?;
    *c = tail;
    Some(head)
}

#[inline]
fn read_u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn read_i32_le(b: &[u8]) -> i32 {
    i32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn read_f32_le(b: &[u8]) -> f32 {
    f32::from_bits(read_u32_le(b))
}

#[derive(Debug, Clone)]
struct MeshSectionRange {
    slot: u32,
    material_id: u32,
    index_range: std::ops::Range<usize>,
}

#[derive(Debug, Clone)]
struct ParsedFpmMesh {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    sections: Vec<MeshSectionRange>,
    col_tris: Vec<[Vec3; 3]>,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

#[derive(Debug, Clone)]
struct ParsedFpaMesh {
    is_fpskin02: bool,
    skeleton: FpaSkeleton,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    joints: Vec<[u32; 12]>,
    indices: Vec<u32>,
    sections: Vec<MeshSectionRange>,
    aabb_min: Vec3,
    aabb_max: Vec3,
}

fn decimate_indexed_mesh(
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    joints: Option<Vec<[u32; 12]>>,
    raw_indices: Vec<u32>,
    raw_sections: Vec<MeshSectionRange>,
    max_tris: usize,
) -> (
    Vec<[f32; 3]>,
    Vec<[f32; 3]>,
    Vec<[f32; 2]>,
    Option<Vec<[u32; 12]>>,
    Vec<u32>,
    Vec<MeshSectionRange>,
    Vec3,
    Vec3,
) {
    let nv = positions.len();
    let tri_count = raw_indices.len() / 3;
    if tri_count <= max_tris {
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        for p in &positions {
            let v = Vec3::from_array(*p);
            mn = mn.min(v);
            mx = mx.max(v);
        }
        return (
            positions,
            normals,
            uvs,
            joints,
            raw_indices,
            raw_sections,
            mn,
            mx,
        );
    }

    let stride = tri_count.div_ceil(max_tris);
    let mut kept_ix = Vec::with_capacity(max_tris * 3 + raw_sections.len() * 3);
    let mut kept_sections = Vec::with_capacity(raw_sections.len());
    let mut tri_global = 0usize;
    for sec in raw_sections {
        let start = kept_ix.len();
        let part_tris = sec.index_range.len() / 3;
        let mut kept_any = false;
        for (local_ti, tri) in raw_indices[sec.index_range].chunks_exact(3).enumerate() {
            if tri_global.is_multiple_of(stride) || (!kept_any && local_ti + 1 == part_tris) {
                kept_ix.extend_from_slice(tri);
                kept_any = true;
            }
            tri_global += 1;
        }
        kept_sections.push(MeshSectionRange {
            slot: sec.slot,
            material_id: sec.material_id,
            index_range: start..kept_ix.len(),
        });
    }

    let mut remap = vec![u32::MAX; nv];
    let mut c_pos = Vec::new();
    let mut c_norm = Vec::new();
    let mut c_uv = Vec::new();
    let mut c_joints = joints.as_ref().map(|_| Vec::new());
    let mut c_mn = Vec3::splat(f32::INFINITY);
    let mut c_mx = Vec3::splat(f32::NEG_INFINITY);

    for idx in &mut kept_ix {
        let old = *idx as usize;
        let mapped = if remap[old] == u32::MAX {
            let next = c_pos.len() as u32;
            remap[old] = next;
            let p = Vec3::from_array(positions[old]);
            c_mn = c_mn.min(p);
            c_mx = c_mx.max(p);
            c_pos.push(positions[old]);
            c_norm.push(normals[old]);
            c_uv.push(uvs[old]);
            if let (Some(src), Some(dst)) = (joints.as_ref(), c_joints.as_mut()) {
                dst.push(src[old]);
            }
            next
        } else {
            remap[old]
        };
        *idx = mapped;
    }

    (
        c_pos,
        c_norm,
        c_uv,
        c_joints,
        kept_ix,
        kept_sections,
        c_mn,
        c_mx,
    )
}

#[must_use]
fn parse_fpm_mesh(bytes: &[u8]) -> Option<ParsedFpmMesh> {
    let mut cur = bytes;
    if take_bytes(&mut cur, 8)? != b"FPUE5MSH" {
        return None;
    }
    let nv = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    let ni = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    let np = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    if !(1..=FPM_MAX_VERTS).contains(&nv)
        || !(3..=FPM_MAX_INDICES).contains(&ni)
        || !ni.is_multiple_of(3)
        || !(1..=FPM_MAX_SECTIONS).contains(&np)
    {
        return None;
    }

    let sec_bytes = take_bytes(&mut cur, np.checked_mul(12)?)?;
    let v_bytes = take_bytes(&mut cur, nv.checked_mul(FPM_STRIDE)?)?;
    let ix_bytes = take_bytes(&mut cur, ni.checked_mul(4)?)?;
    if !cur.is_empty() {
        return None;
    }

    let mut raw_sections = Vec::with_capacity(np);
    let mut ix_sum = 0usize;
    for chunk in sec_bytes.chunks_exact(12) {
        let slot = read_u32_le(&chunk[0..4]);
        let mat_id = read_u32_le(&chunk[4..8]);
        let count = read_u32_le(&chunk[8..12]) as usize;
        if count == 0 || !count.is_multiple_of(3) || ix_sum.checked_add(count)? > ni {
            return None;
        }
        raw_sections.push(MeshSectionRange {
            slot,
            material_id: mat_id,
            index_range: ix_sum..ix_sum + count,
        });
        ix_sum += count;
    }
    if ix_sum != ni {
        return None;
    }

    let mut positions = Vec::with_capacity(nv);
    let mut normals = Vec::with_capacity(nv);
    let mut uvs = Vec::with_capacity(nv);
    for row in v_bytes.chunks_exact(FPM_STRIDE) {
        let p = Vec3::new(
            read_f32_le(&row[4..8]),
            read_f32_le(&row[8..12]),
            -read_f32_le(&row[0..4]),
        ) * 0.01;
        let raw_n = Vec3::new(
            read_f32_le(&row[16..20]),
            read_f32_le(&row[20..24]),
            -read_f32_le(&row[12..16]),
        );
        if !p.is_finite() || !raw_n.is_finite() {
            return None;
        }
        let n = raw_n.try_normalize().unwrap_or(Vec3::Y);
        let (u, v) = (read_f32_le(&row[24..28]), read_f32_le(&row[28..32]));
        positions.push(p.to_array());
        normals.push(n.to_array());
        uvs.push([
            if u.is_finite() { u } else { 0.0 },
            if v.is_finite() { v } else { 0.0 },
        ]);
    }

    let mut raw_indices = Vec::with_capacity(ni);
    for chunk in ix_bytes.chunks_exact(4) {
        let idx = read_u32_le(chunk);
        if (idx as usize) >= nv {
            return None;
        }
        raw_indices.push(idx);
    }

    // Build decimated collision triangles directly from raw mesh before GPU decimation
    let raw_tris = ni / 3;
    let col_stride = raw_tris.div_ceil(MAX_COL_TRIS_PER_MESH).max(1);
    let mut col_tris = Vec::with_capacity((raw_tris / col_stride).max(1));
    for (ti, tri) in raw_indices.chunks_exact(3).enumerate() {
        if ti.is_multiple_of(col_stride) {
            col_tris.push([
                Vec3::from_array(positions[tri[0] as usize]),
                Vec3::from_array(positions[tri[1] as usize]),
                Vec3::from_array(positions[tri[2] as usize]),
            ]);
        }
    }

    let (positions, normals, uvs, _, indices, sections, aabb_min, aabb_max) = decimate_indexed_mesh(
        positions,
        normals,
        uvs,
        None,
        raw_indices,
        raw_sections,
        MAX_COOKED_TRIS,
    );

    Some(ParsedFpmMesh {
        positions,
        normals,
        uvs,
        indices,
        sections,
        col_tris,
        aabb_min,
        aabb_max,
    })
}

/// Safe, zero-`unsafe` parser supporting BOTH `FPSKIN01` (64-byte stride, 8 influences)
/// and `FPSKIN02` (80-byte stride, 12 influences).
#[must_use]
fn parse_fpa_mesh(bytes: &[u8]) -> Option<ParsedFpaMesh> {
    let mut cur = bytes;
    let magic = take_bytes(&mut cur, 8)?;
    let (stride, influences, is_fpskin02) = match magic {
        b"FPSKIN01" => (FPSKIN01_STRIDE, 8usize, false),
        b"FPSKIN02" => (FPSKIN02_STRIDE, 12usize, true),
        _ => return None,
    };

    let joints_count = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    let nv = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    let ni = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    let np = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
    if !(1..=MAX_BONES).contains(&joints_count)
        || !(1..=FPSKIN_MAX_VERTS).contains(&nv)
        || !(3..=FPSKIN_MAX_INDICES).contains(&ni)
        || !ni.is_multiple_of(3)
        || !(1..=256).contains(&np)
    {
        return None;
    }

    let mut joint_names = Vec::with_capacity(joints_count);
    let mut parents = Vec::with_capacity(joints_count);
    let mut local_binds = Vec::with_capacity(joints_count);
    let mut world_binds = Vec::with_capacity(joints_count);
    let mut inv_binds = Vec::with_capacity(joints_count);

    for i in 0..joints_count {
        let hdr = take_bytes(&mut cur, 44)?;
        let parent = read_i32_le(&hdr[0..4]);
        if parent >= i as i32 || parent < if i == 0 { -1 } else { 0 } {
            return None;
        }
        let mut t = [0.0f32; 10];
        for (k, slot) in t.iter_mut().enumerate() {
            *slot = read_f32_le(&hdr[4 + k * 4..8 + k * 4]);
        }
        let nb = take_bytes(&mut cur, 2)?;
        let nlen = u16::from_le_bytes([nb[0], nb[1]]) as usize;
        let name_bytes = take_bytes(&mut cur, nlen)?;
        let name = std::str::from_utf8(name_bytes).ok()?.to_owned();

        let raw_rot = Quat::from_xyzw(-t[1], -t[2], t[0], t[3]);
        let rot = if raw_rot.is_finite() && raw_rot.length_squared() > 1e-8 {
            raw_rot.normalize()
        } else {
            Quat::IDENTITY
        };
        let translation = Vec3::new(t[5], t[6], -t[4]) * 0.01;
        let scale = Vec3::new(t[8], t[9], t[7]);
        let safe_scale = Vec3::new(
            if scale.x.abs() < 1e-4 { 1.0 } else { scale.x },
            if scale.y.abs() < 1e-4 { 1.0 } else { scale.y },
            if scale.z.abs() < 1e-4 { 1.0 } else { scale.z },
        );
        let j_trs = JointTrs {
            translation,
            rotation: rot,
            scale: safe_scale,
        };
        let local =
            Mat4::from_scale_rotation_translation(j_trs.scale, j_trs.rotation, j_trs.translation);
        let world = if parent < 0 {
            local
        } else {
            world_binds[parent as usize] * local
        };
        joint_names.push(name);
        parents.push(parent);
        local_binds.push(j_trs);
        inv_binds.push(world.inverse());
        world_binds.push(world);
    }

    let mut raw_sections = Vec::with_capacity(np);
    let mut ix_sum = 0usize;
    for sec_idx in 0..np {
        let mat_id = read_u32_le(take_bytes(&mut cur, 4)?);
        let count = read_u32_le(take_bytes(&mut cur, 4)?) as usize;
        if !count.is_multiple_of(3) || ix_sum.checked_add(count)? > ni {
            return None;
        }
        raw_sections.push(MeshSectionRange {
            slot: sec_idx as u32,
            material_id: mat_id,
            index_range: ix_sum..ix_sum + count,
        });
        ix_sum += count;
    }
    if ix_sum != ni {
        return None;
    }

    let v_bytes = take_bytes(&mut cur, nv.checked_mul(stride)?)?;
    let ix_bytes = take_bytes(&mut cur, ni.checked_mul(4)?)?;
    if !cur.is_empty() {
        return None;
    }

    let mut positions = Vec::with_capacity(nv);
    let mut normals = Vec::with_capacity(nv);
    let mut uvs = Vec::with_capacity(nv);
    let mut joints = Vec::with_capacity(nv);

    for row in v_bytes.chunks_exact(stride) {
        let p = Vec3::new(
            read_f32_le(&row[4..8]),
            read_f32_le(&row[8..12]),
            -read_f32_le(&row[0..4]),
        ) * 0.01;
        if !p.is_finite() {
            return None;
        }
        let n = Vec3::new(
            read_f32_le(&row[16..20]),
            read_f32_le(&row[20..24]),
            -read_f32_le(&row[12..16]),
        )
        .try_normalize()
        .unwrap_or(Vec3::Y);
        let (u, v) = (read_f32_le(&row[24..28]), read_f32_le(&row[28..32]));
        let mut inf = [0u32; 12];
        for (k, slot) in inf.iter_mut().take(influences).enumerate() {
            let packed = read_u32_le(&row[32 + k * 4..36 + k * 4]);
            let bidx = (packed >> 16) as usize;
            if bidx >= joints_count {
                return None;
            }
            *slot = packed;
        }
        positions.push(p.to_array());
        normals.push(n.to_array());
        uvs.push([
            if u.is_finite() { u } else { 0.0 },
            if v.is_finite() { v } else { 0.0 },
        ]);
        joints.push(inf);
    }

    let mut raw_indices = Vec::with_capacity(ni);
    for chunk in ix_bytes.chunks_exact(4) {
        let idx = read_u32_le(chunk);
        if (idx as usize) >= nv {
            return None;
        }
        raw_indices.push(idx);
    }

    let (positions, normals, uvs, joints_opt, indices, sections, aabb_min, aabb_max) =
        decimate_indexed_mesh(
            positions,
            normals,
            uvs,
            Some(joints),
            raw_indices,
            raw_sections,
            MAX_COOKED_TRIS,
        );

    Some(ParsedFpaMesh {
        is_fpskin02,
        skeleton: FpaSkeleton {
            names: joint_names,
            parents,
            local_binds,
            inv_binds,
        },
        positions,
        normals,
        uvs,
        joints: joints_opt.unwrap_or_default(),
        indices,
        sections,
        aabb_min,
        aabb_max,
    })
}

// ============================================================================
// 2. Extracted `.umap` Scene Loader (`world.json`) & Exact Triangle `WorldCollider`
// ============================================================================

#[derive(Debug, Clone, Deserialize)]
struct WorldTransformJson {
    matrix_fp: [f32; 16],
    position_m: [f32; 3],
    #[serde(default)]
    rotation_quat_fp: [f32; 4],
}

#[derive(Debug, Clone, Deserialize)]
struct WorldInstanceJson {
    matrix_fp: [f32; 16],
}

#[derive(Debug, Clone, Deserialize)]
struct WorldPartJson {
    #[serde(default)]
    collision: bool,
    #[serde(default)]
    hidden: bool,
    #[serde(default)]
    mesh_id: Option<u32>,
    #[serde(default)]
    mesh_file: Option<String>,
    #[serde(default)]
    mesh_source: Option<String>,
    #[serde(default)]
    materials: Option<Vec<u32>>,
    #[serde(default)]
    instances: Option<Vec<WorldInstanceJson>>,
    transform: WorldTransformJson,
}

#[derive(Debug, Clone, Deserialize)]
struct WorldSkeletalPartJson {
    #[serde(default)]
    hidden: bool,
    #[serde(default)]
    skeletal_id: Option<u32>,
    #[serde(default)]
    skeletal_name: Option<String>,
    #[serde(default)]
    materials: Option<Vec<u32>>,
    transform: WorldTransformJson,
}

#[derive(Debug, Clone, Deserialize)]
struct WorldSpawnerJson {
    #[serde(default)]
    kind: String,
    #[serde(default)]
    spawn_class: Option<String>,
    #[serde(default)]
    loot_class: Option<String>,
    #[serde(default)]
    weapon_class: Option<String>,
    #[serde(default)]
    mesh_ids: Vec<u32>,
    #[serde(default)]
    skeletal_ids: Vec<u32>,
}

#[derive(Debug, Clone, Deserialize)]
struct WorldDestructibleJson {
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    damage_threshold: Option<f32>,
    #[serde(default)]
    intact_mesh_id: Option<u32>,
    #[serde(default)]
    transform: Option<WorldTransformJson>,
}

#[derive(Debug, Clone, Deserialize)]
struct WorldLightJson {
    #[serde(default, rename = "type")]
    light_type: String,
    #[serde(default)]
    attenuation_radius_m: Option<f32>,
    #[serde(default)]
    intensity: Option<f32>,
    #[serde(default)]
    color_rgba: Option<[u8; 4]>,
    #[serde(default)]
    direction_fp: Option<[f32; 3]>,
    #[serde(default)]
    inner_cone_deg: Option<f32>,
    #[serde(default)]
    outer_cone_deg: Option<f32>,
    transform: WorldTransformJson,
}

#[derive(Debug, Clone, Deserialize)]
struct WorldActorJson {
    category: String,
    class: String,
    label: String,
    #[serde(default)]
    hidden: bool,
    transform: WorldTransformJson,
    #[serde(default)]
    parts: Option<Vec<WorldPartJson>>,
    #[serde(default)]
    skeletal_parts: Option<Vec<WorldSkeletalPartJson>>,
    #[serde(default)]
    spawner: Option<WorldSpawnerJson>,
    #[serde(default)]
    destructible: Option<WorldDestructibleJson>,
    #[serde(default)]
    lights: Option<Vec<WorldLightJson>>,
}

#[derive(Debug, Clone, Deserialize)]
struct WorldMapJson {
    name: String,
    actors: Vec<WorldActorJson>,
}

#[derive(Debug, Clone, Deserialize)]
struct WorldJsonRoot {
    maps: Vec<WorldMapJson>,
}

#[derive(Debug, Clone, Deserialize)]
struct MeshIndexEntry {}

#[derive(Debug, Clone, Deserialize)]
struct SkeletalIndexEntry {
    name: String,
}

#[derive(Debug, Clone, Deserialize)]
struct TextureMetaJson {
    #[serde(default)]
    role: String,
}

#[derive(Debug, Clone, Deserialize)]
struct MeshSlotMaterialJson {
    #[serde(default)]
    slot: u32,
    #[serde(default)]
    material_id: u32,
}

#[derive(Debug, Clone, Deserialize)]
struct MaterialDefJson {
    #[serde(default)]
    name: String,
    #[serde(default)]
    albedo_tex: Option<String>,
    #[serde(default)]
    normal_tex: Option<String>,
    #[serde(default)]
    orm_tex: Option<String>,
    #[serde(default)]
    emissive_tex: Option<String>,
    #[serde(default)]
    base_color: [f32; 4],
    #[serde(default)]
    emissive_color: [f32; 4],
    #[serde(default)]
    emissive_intensity: Option<f32>,
    #[serde(default)]
    roughness: f32,
    #[serde(default)]
    metallic: f32,
    #[serde(default)]
    masked: bool,
    #[serde(default)]
    unlit: bool,
    #[serde(default)]
    blend_mode: Option<String>,
    #[serde(default)]
    extra_textures: HashMap<String, String>,
    #[serde(default)]
    textures: HashMap<String, String>,
    #[serde(default)]
    scalars: HashMap<String, f32>,
    #[serde(default)]
    vectors: HashMap<String, [f32; 4]>,
}

#[derive(Debug, Clone, Deserialize)]
struct MaterialsJsonRoot {
    #[serde(default)]
    materials_by_id: HashMap<String, MaterialDefJson>,
    #[serde(default)]
    meshes: HashMap<String, Vec<MeshSlotMaterialJson>>,
    #[serde(default)]
    textures: HashMap<String, TextureMetaJson>,
}

#[derive(Debug, Default)]
struct MaterialCatalog {
    materials_by_id: HashMap<u32, MaterialDefJson>,
    mesh_slots: HashMap<(u32, u32), u32>,
    texture_roles: HashMap<String, String>,
}

impl MaterialCatalog {
    fn load(scene_dir: &Path) -> Self {
        let path = scene_dir.join("materials.json");
        let Ok(bytes) = std::fs::read(&path) else {
            return Self::default();
        };
        let root: MaterialsJsonRoot = match serde_json::from_slice(&bytes) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[VOYAGER MATERIALS WARN] materials.json parse failed: {e}");
                return Self::default();
            }
        };
        let materials_by_id = root
            .materials_by_id
            .into_iter()
            .filter_map(|(k, v)| k.parse::<u32>().ok().map(|id| (id, v)))
            .collect();
        let mut mesh_slots = HashMap::new();
        for (mid_str, slots) in root.meshes {
            if let Ok(mid) = mid_str.parse::<u32>() {
                for s in slots {
                    if s.material_id != 0 {
                        mesh_slots.insert((mid, s.slot), s.material_id);
                    }
                }
            }
        }
        let texture_roles = root
            .textures
            .into_iter()
            .map(|(k, v)| (k, v.role))
            .collect();
        Self {
            materials_by_id,
            mesh_slots,
            texture_roles,
        }
    }

    fn resolve_slot_material_id(
        &self,
        mesh_id: u32,
        slot: u32,
        section_mat_id: u32,
        overrides: Option<&[u32]>,
    ) -> u32 {
        if let Some(ov) = overrides
            && let Some(&ov_id) = ov.get(slot as usize)
            && ov_id != 0
        {
            return ov_id;
        }
        if section_mat_id != 0 {
            return section_mat_id;
        }
        if let Some(&slot_id) = self.mesh_slots.get(&(mesh_id, slot)) {
            return slot_id;
        }
        if mesh_id == SKEL_SNIPER_RIFLE_ID && self.materials_by_id.contains_key(&6972) {
            return 6972;
        }
        0
    }
}

#[derive(Debug)]
struct VoyagerSceneArchive {
    archive_dir: PathBuf,
    maps: Vec<WorldMapJson>,
    mesh_index: HashMap<u32, MeshIndexEntry>,
    skeletal_index: HashMap<u32, SkeletalIndexEntry>,
    materials: MaterialCatalog,
    env_catalog: VoyagerEnvCatalog,
    fpm_cache: HashMap<u32, Arc<ParsedFpmMesh>>,
    fpa_cache: HashMap<u32, Arc<ParsedFpaMesh>>,
    motion_bank: VoyagerMotionBank,
}

impl VoyagerSceneArchive {
    fn load() -> Option<Self> {
        let archive_dir = find_voyager_archive_dir()?;
        let scene_dir = archive_dir.join("scene");
        let world_bytes = std::fs::read(scene_dir.join("world.json")).ok()?;
        let world: WorldJsonRoot = match serde_json::from_slice(&world_bytes) {
            Ok(w) => w,
            Err(e) => {
                eprintln!("[VOYAGER ARCHIVE ERROR] world.json parse failed: {e}");
                return None;
            }
        };

        let mesh_index_bytes = std::fs::read(scene_dir.join("meshes/mesh-index.json")).ok()?;
        let raw_mesh_idx: HashMap<String, MeshIndexEntry> =
            match serde_json::from_slice(&mesh_index_bytes) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("[VOYAGER ARCHIVE ERROR] mesh-index.json parse failed: {e}");
                    return None;
                }
            };
        let mesh_index = raw_mesh_idx
            .into_iter()
            .filter_map(|(k, v)| k.parse::<u32>().ok().map(|id| (id, v)))
            .collect();

        let skel_index_bytes =
            std::fs::read(scene_dir.join("skeletal/skeletal-index.json")).ok()?;
        let raw_skel_idx: HashMap<String, SkeletalIndexEntry> =
            match serde_json::from_slice(&skel_index_bytes) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("[VOYAGER ARCHIVE ERROR] skeletal-index.json parse failed: {e}");
                    return None;
                }
            };
        let skeletal_index = raw_skel_idx
            .into_iter()
            .filter_map(|(k, v)| k.parse::<u32>().ok().map(|id| (id, v)))
            .collect();

        let ue_root = find_voyager_ue_root();
        let motion_bank = VoyagerMotionBank::load(&archive_dir, ue_root.as_deref());
        let materials = MaterialCatalog::load(&scene_dir);
        let env_catalog = VoyagerEnvCatalog::load_from_path(scene_dir.join("environment.json"))
            .unwrap_or_default();

        let mut archive = Self {
            archive_dir,
            maps: world.maps,
            mesh_index,
            skeletal_index,
            materials,
            env_catalog,
            fpm_cache: HashMap::new(),
            fpa_cache: HashMap::new(),
            motion_bank,
        };
        archive.build_synthetic_engine_meshes();
        Some(archive)
    }

    fn build_synthetic_engine_meshes(&mut self) {
        // `/engine/basicshapes/cube` -> 1m centered cube
        self.fpm_cache
            .insert(SYNTH_ENGINE_CUBE_ID, Arc::new(build_unit_cube_fpm(0.5)));
        // `/engine/basicshapes/plane` -> 1m x 1m thin floor slab so plane is solid from both sides
        self.fpm_cache
            .insert(SYNTH_ENGINE_PLANE_ID, Arc::new(build_unit_plane_fpm()));
        // `/engine/basicshapes/cylinder` -> 1m tall, r=0.5m cylinder
        self.fpm_cache.insert(
            SYNTH_ENGINE_CYLINDER_ID,
            Arc::new(build_unit_cylinder_fpm()),
        );
        // `/engine/maptemplates/sm_template_map_floor` -> 10m x 10m x 0.2m floor
        self.fpm_cache.insert(
            SYNTH_TEMPLATE_FLOOR_ID,
            Arc::new(build_template_floor_fpm()),
        );
    }

    fn get_or_load_fpm(&mut self, mesh_id: u32) -> Option<Arc<ParsedFpmMesh>> {
        if let Some(cached) = self.fpm_cache.get(&mesh_id) {
            return Some(Arc::clone(cached));
        }
        let path = self.archive_dir.join(format!("scene/meshes/{mesh_id}.fpm"));
        let bytes = std::fs::read(path).ok()?;
        let parsed = Arc::new(parse_fpm_mesh(&bytes)?);
        self.fpm_cache.insert(mesh_id, Arc::clone(&parsed));
        Some(parsed)
    }

    fn get_or_load_fpa(&mut self, skel_id: u32) -> Option<Arc<ParsedFpaMesh>> {
        if let Some(cached) = self.fpa_cache.get(&skel_id) {
            return Some(Arc::clone(cached));
        }
        let path = self
            .archive_dir
            .join(format!("scene/skeletal/{skel_id}.fpa"));
        let bytes = std::fs::read(path).ok()?;
        let parsed = Arc::new(parse_fpa_mesh(&bytes)?);
        self.fpa_cache.insert(skel_id, Arc::clone(&parsed));
        Some(parsed)
    }

    fn map_names(&self) -> Vec<&str> {
        self.maps.iter().map(|m| m.name.as_str()).collect()
    }
}

fn build_unit_cube_fpm(half: f32) -> ParsedFpmMesh {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();
    let mut col_tris = Vec::new();
    let faces = [
        (
            [
                Vec3::new(-half, -half, half),
                Vec3::new(half, -half, half),
                Vec3::new(half, half, half),
                Vec3::new(-half, half, half),
            ],
            Vec3::Z,
        ),
        (
            [
                Vec3::new(half, -half, -half),
                Vec3::new(-half, -half, -half),
                Vec3::new(-half, half, -half),
                Vec3::new(half, half, -half),
            ],
            Vec3::NEG_Z,
        ),
        (
            [
                Vec3::new(half, -half, half),
                Vec3::new(half, -half, -half),
                Vec3::new(half, half, -half),
                Vec3::new(half, half, half),
            ],
            Vec3::X,
        ),
        (
            [
                Vec3::new(-half, -half, -half),
                Vec3::new(-half, -half, half),
                Vec3::new(-half, half, half),
                Vec3::new(-half, half, -half),
            ],
            Vec3::NEG_X,
        ),
        (
            [
                Vec3::new(-half, half, half),
                Vec3::new(half, half, half),
                Vec3::new(half, half, -half),
                Vec3::new(-half, half, -half),
            ],
            Vec3::Y,
        ),
        (
            [
                Vec3::new(-half, -half, -half),
                Vec3::new(half, -half, -half),
                Vec3::new(half, -half, half),
                Vec3::new(-half, -half, half),
            ],
            Vec3::NEG_Y,
        ),
    ];
    let uv_c = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    for (pts, n) in faces {
        let base = positions.len() as u32;
        for (i, p) in pts.iter().enumerate() {
            positions.push(p.to_array());
            normals.push(n.to_array());
            uvs.push(uv_c[i]);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        col_tris.push([pts[0], pts[1], pts[2]]);
        col_tris.push([pts[0], pts[2], pts[3]]);
    }
    ParsedFpmMesh {
        positions,
        normals,
        uvs,
        sections: vec![MeshSectionRange {
            slot: 0,
            material_id: 0,
            index_range: 0..indices.len(),
        }],
        indices,
        col_tris,
        aabb_min: Vec3::splat(-half),
        aabb_max: Vec3::splat(half),
    }
}

fn build_unit_plane_fpm() -> ParsedFpmMesh {
    let mut m = build_unit_cube_fpm(0.5);
    for p in &mut m.positions {
        p[1] *= 0.02;
    }
    for tri in &mut m.col_tris {
        for v in tri {
            v.y *= 0.02;
        }
    }
    m.aabb_min.y = -0.01;
    m.aabb_max.y = 0.01;
    m
}

fn build_template_floor_fpm() -> ParsedFpmMesh {
    let mut m = build_unit_cube_fpm(0.5);
    for p in &mut m.positions {
        p[0] *= 10.0;
        p[1] = (p[1] - 0.5) * 0.2;
        p[2] *= 10.0;
    }
    for tri in &mut m.col_tris {
        for v in tri {
            v.x *= 10.0;
            v.y = (v.y - 0.5) * 0.2;
            v.z *= 10.0;
        }
    }
    m.aabb_min = Vec3::new(-5.0, -0.2, -5.0);
    m.aabb_max = Vec3::new(5.0, 0.0, 5.0);
    m
}

fn build_unit_cylinder_fpm() -> ParsedFpmMesh {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();
    let mut col_tris = Vec::new();
    let segs = 12u32;
    let r = 0.5_f32;
    let hl = 0.5_f32;
    for i in 0..segs {
        let a0 = (i as f32 / segs as f32) * TAU;
        let a1 = ((i + 1) as f32 / segs as f32) * TAU;
        let n0 = Vec3::new(a0.cos(), 0.0, -a0.sin());
        let n1 = Vec3::new(a1.cos(), 0.0, -a1.sin());
        let b0 = n0 * r + Vec3::new(0.0, -hl, 0.0);
        let b1 = n1 * r + Vec3::new(0.0, -hl, 0.0);
        let t0 = n0 * r + Vec3::new(0.0, hl, 0.0);
        let t1 = n1 * r + Vec3::new(0.0, hl, 0.0);
        let base = positions.len() as u32;
        positions.extend_from_slice(&[b0.to_array(), b1.to_array(), t1.to_array(), t0.to_array()]);
        normals.extend_from_slice(&[n0.to_array(), n1.to_array(), n1.to_array(), n0.to_array()]);
        uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        col_tris.push([b0, b1, t1]);
        col_tris.push([b0, t1, t0]);

        let tc_i = positions.len() as u32;
        positions.extend_from_slice(&[[0.0, hl, 0.0], t0.to_array(), t1.to_array()]);
        normals.extend_from_slice(&[[0.0, 1.0, 0.0]; 3]);
        uvs.extend_from_slice(&[[0.5, 0.5]; 3]);
        indices.extend_from_slice(&[tc_i, tc_i + 1, tc_i + 2]);
        col_tris.push([Vec3::new(0.0, hl, 0.0), t0, t1]);
    }
    ParsedFpmMesh {
        positions,
        normals,
        uvs,
        sections: vec![MeshSectionRange {
            slot: 0,
            material_id: 0,
            index_range: 0..indices.len(),
        }],
        indices,
        col_tris,
        aabb_min: Vec3::new(-r, -hl, -r),
        aabb_max: Vec3::new(r, hl, r),
    }
}

#[derive(Debug, Clone)]
struct ColTri {
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    normal: Vec3,
    min_y: f32,
    max_y: f32,
}

/// Exact triangle + AABB spatial-hash world collider built directly from `.umap` `.fpm` geometry.
#[derive(Debug, Default)]
struct WorldCollider {
    cell_size: f32,
    cells: HashMap<(i32, i32), Vec<u32>>,
    tris: Vec<ColTri>,
    world_min: Vec3,
    world_max: Vec3,
}

impl WorldCollider {
    fn new() -> Self {
        Self {
            cell_size: 2.0,
            cells: HashMap::new(),
            tris: Vec::new(),
            world_min: Vec3::splat(f32::INFINITY),
            world_max: Vec3::splat(f32::NEG_INFINITY),
        }
    }

    fn push_mesh_instance(&mut self, mesh: &ParsedFpmMesh, model: Mat4) {
        let det_neg = model.determinant() < 0.0;
        for tri in &mesh.col_tris {
            let a = model.transform_point3(tri[0]);
            let mut b = model.transform_point3(tri[1]);
            let mut c = model.transform_point3(tri[2]);
            if det_neg {
                std::mem::swap(&mut b, &mut c);
            }
            let raw_n = (b - a).cross(c - a);
            let area2 = raw_n.length_squared();
            if area2 < 1e-8 || !a.is_finite() || !b.is_finite() || !c.is_finite() {
                continue;
            }
            let normal = raw_n / area2.sqrt();
            let mn = a.min(b).min(c);
            let mx = a.max(b).max(c);
            self.world_min = self.world_min.min(mn);
            self.world_max = self.world_max.max(mx);

            let tidx = self.tris.len() as u32;
            self.tris.push(ColTri {
                v0: a,
                v1: b,
                v2: c,
                normal,
                min_y: mn.y,
                max_y: mx.y,
            });
            let gx0 = (mn.x / self.cell_size).floor() as i32;
            let gx1 = (mx.x / self.cell_size).floor() as i32;
            let gz0 = (mn.z / self.cell_size).floor() as i32;
            let gz1 = (mx.z / self.cell_size).floor() as i32;
            // Guard against huge 500m decorative sky planes exploding cell counts
            if (gx1 - gx0).abs() > 160 || (gz1 - gz0).abs() > 160 {
                continue;
            }
            for gz in gz0..=gz1 {
                for gx in gx0..=gx1 {
                    self.cells.entry((gx, gz)).or_default().push(tidx);
                }
            }
        }
    }

    fn push_floor_slab(&mut self, center: Vec3, half_xz: f32) {
        let a = Vec3::new(center.x - half_xz, center.y, center.z - half_xz);
        let b = Vec3::new(center.x + half_xz, center.y, center.z - half_xz);
        let c = Vec3::new(center.x + half_xz, center.y, center.z + half_xz);
        let d = Vec3::new(center.x - half_xz, center.y, center.z + half_xz);
        for (v0, v1, v2) in [(a, c, b), (a, d, c)] {
            let tidx = self.tris.len() as u32;
            self.tris.push(ColTri {
                v0,
                v1,
                v2,
                normal: Vec3::Y,
                min_y: center.y,
                max_y: center.y,
            });
            let gx0 = ((center.x - half_xz) / self.cell_size).floor() as i32;
            let gx1 = ((center.x + half_xz) / self.cell_size).floor() as i32;
            let gz0 = ((center.z - half_xz) / self.cell_size).floor() as i32;
            let gz1 = ((center.z + half_xz) / self.cell_size).floor() as i32;
            for gz in gz0..=gz1 {
                for gx in gx0..=gx1 {
                    self.cells.entry((gx, gz)).or_default().push(tidx);
                }
            }
        }
        self.world_min = self.world_min.min(a);
        self.world_max = self.world_max.max(c);
    }

    /// Exact walkable ground height under `(x, z)` within `[min_y, max_y]`.
    fn ground_height_at(&self, x: f32, z: f32, max_y: f32, min_y: f32) -> Option<(f32, Vec3)> {
        let mut best: Option<(f32, Vec3)> = None;
        let offsets = [
            (0.0, 0.0),
            (0.22, 0.0),
            (-0.22, 0.0),
            (0.0, 0.22),
            (0.0, -0.22),
        ];
        for (ox, oz) in offsets {
            let px = x + ox;
            let pz = z + oz;
            let gx = (px / self.cell_size).floor() as i32;
            let gz = (pz / self.cell_size).floor() as i32;
            let Some(list) = self.cells.get(&(gx, gz)) else {
                continue;
            };
            for &tidx in list {
                let tri = &self.tris[tidx as usize];
                if tri.normal.y < 0.42 || tri.min_y > max_y || tri.max_y < min_y {
                    continue;
                }
                if let Some(y) = tri_vertical_hit_y(px, pz, tri.v0, tri.v1, tri.v2) {
                    if y <= max_y && y >= min_y && best.is_none_or(|(by, _)| y > by) {
                        best = Some((y, tri.normal));
                    }
                }
            }
        }
        best
    }

    /// Resolves player capsule against vertical/sloped wall triangles while permitting stair step-up.
    fn resolve_capsule_walls(&self, mut pos: Vec3, radius: f32, height: f32, step_up: f32) -> Vec3 {
        let gx0 = ((pos.x - radius - 0.15) / self.cell_size).floor() as i32;
        let gx1 = ((pos.x + radius + 0.15) / self.cell_size).floor() as i32;
        let gz0 = ((pos.z - radius - 0.15) / self.cell_size).floor() as i32;
        let gz1 = ((pos.z + radius + 0.15) / self.cell_size).floor() as i32;

        let mut cand: Vec<u32> = Vec::new();
        for gz in gz0..=gz1 {
            for gx in gx0..=gx1 {
                if let Some(list) = self.cells.get(&(gx, gz)) {
                    cand.extend_from_slice(list);
                }
            }
        }
        cand.sort_unstable();
        cand.dedup();

        let cap_min_y = pos.y + step_up;
        let cap_max_y = pos.y + height - 0.15;
        let r2 = radius * radius;

        for _ in 0..3 {
            let seg_a = Vec3::new(pos.x, pos.y + step_up + 0.25, pos.z);
            let seg_b = Vec3::new(pos.x, pos.y + height - 0.28, pos.z);
            for &tidx in &cand {
                let tri = &self.tris[tidx as usize];
                if tri.normal.y > 0.52
                    || tri.normal.y < -0.65
                    || tri.max_y < cap_min_y
                    || tri.min_y > cap_max_y
                {
                    continue;
                }
                let mid_y = ((seg_a.y + seg_b.y) * 0.5).clamp(tri.min_y, tri.max_y);
                let probe = Vec3::new(pos.x, mid_y, pos.z);
                let cp = closest_point_on_triangle(probe, tri.v0, tri.v1, tri.v2);
                if cp.y < cap_min_y || cp.y > cap_max_y {
                    continue;
                }
                let diff_xz = Vec2::new(pos.x - cp.x, pos.z - cp.z);
                let d2 = diff_xz.length_squared();
                if d2 < r2 {
                    let dist = d2.sqrt();
                    let push_dir = if dist > 1e-4 {
                        diff_xz / dist
                    } else {
                        Vec2::new(tri.normal.x, tri.normal.z)
                            .try_normalize()
                            .unwrap_or(Vec2::X)
                    };
                    let pen = radius - dist;
                    pos.x += push_dir.x * pen;
                    pos.z += push_dir.y * pen;
                }
            }
        }
        pos
    }

    fn raycast(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<(f32, Vec3)> {
        let dir_n = dir.try_normalize()?;
        let end = origin + dir_n * max_dist;
        let steps = ((max_dist / self.cell_size).ceil() as usize).clamp(1, 96);
        let mut visited: HashSet<(i32, i32)> = HashSet::new();
        let mut best_t = max_dist;
        let mut best_n = Vec3::Y;
        let mut hit = false;

        for s in 0..=steps {
            let p = origin.lerp(end, s as f32 / steps as f32);
            let gx = (p.x / self.cell_size).floor() as i32;
            let gz = (p.z / self.cell_size).floor() as i32;
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let cell = (gx + dx, gz + dz);
                    if !visited.insert(cell) {
                        continue;
                    }
                    let Some(list) = self.cells.get(&cell) else {
                        continue;
                    };
                    for &tidx in list {
                        let tri = &self.tris[tidx as usize];
                        if let Some(t) =
                            ray_triangle_intersect(origin, dir_n, tri.v0, tri.v1, tri.v2)
                        {
                            if t > 0.02 && t < best_t {
                                best_t = t;
                                best_n = tri.normal;
                                hit = true;
                            }
                        }
                    }
                }
            }
        }
        hit.then_some((best_t, best_n))
    }
}

#[inline]
fn tri_vertical_hit_y(px: f32, pz: f32, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
    let min_x = a.x.min(b.x).min(c.x) - 1e-4;
    let max_x = a.x.max(b.x).max(c.x) + 1e-4;
    let min_z = a.z.min(b.z).min(c.z) - 1e-4;
    let max_z = a.z.max(b.z).max(c.z) + 1e-4;
    if px < min_x || px > max_x || pz < min_z || pz > max_z {
        return None;
    }
    let v0 = Vec2::new(c.x - a.x, c.z - a.z);
    let v1 = Vec2::new(b.x - a.x, b.z - a.z);
    let v2 = Vec2::new(px - a.x, pz - a.z);
    let dot00 = v0.dot(v0);
    let dot01 = v0.dot(v1);
    let dot02 = v0.dot(v2);
    let dot11 = v1.dot(v1);
    let dot12 = v1.dot(v2);
    let denom = dot00 * dot11 - dot01 * dot01;
    if denom.abs() < 1e-9 {
        return None;
    }
    let inv = 1.0 / denom;
    let u = (dot11 * dot02 - dot01 * dot12) * inv;
    let v = (dot00 * dot12 - dot01 * dot02) * inv;
    if u >= -0.002 && v >= -0.002 && u + v <= 1.004 {
        Some(a.y + u * (c.y - a.y) + v * (b.y - a.y))
    } else {
        None
    }
}

#[inline]
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc).max(1e-8);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

#[inline]
fn ray_triangle_intersect(origin: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> Option<f32> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let pvec = dir.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() < 1e-7 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = origin - v0;
    let u = tvec.dot(pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = dir.dot(qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(qvec) * inv_det;
    (t > 0.0).then_some(t)
}

// ============================================================================
// 3. World Entities, Map Loader, Ballistics, Camera & Physics
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArenaTargetKind {
    SteelPopup,
    ArmoredHeavy,
    NighthawkDrone,
    SpiderEnemy,
    SpiderBoss,
    TrooperEnemy,
    DestructibleCrate,
    ExplosiveBarrel,
    PlasmaBarrel,
}

#[derive(Debug, Clone)]
struct ArenaTarget {
    id: u64,
    kind: ArenaTargetKind,
    label: String,
    anchor: Vec3,
    feet_y: f32,
    pos: Vec3,
    vel: Vec3,
    yaw_rad: f32,
    body_radius: f32,
    head_offset: Vec3,
    head_radius: f32,
    hp: f32,
    max_hp: f32,
    alive: bool,
    respawn_s: f32,
    knockdown_rad: f32,
    hit_flash_s: f32,
    orbit_radius: f32,
    orbit_speed: f32,
    orbit_phase: f32,
    bob_amp: f32,
    fire_cooldown_s: f32,
    skeletal_id: Option<u32>,
    mesh_id: Option<u32>,
}

impl ArenaTarget {
    fn head_pos(&self) -> Vec3 {
        self.pos + self.head_offset
    }

    fn respawn_delay(&self) -> f32 {
        match self.kind {
            ArenaTargetKind::SteelPopup => 4.0,
            ArenaTargetKind::ArmoredHeavy => 6.0,
            ArenaTargetKind::NighthawkDrone => 5.5,
            ArenaTargetKind::TrooperEnemy | ArenaTargetKind::SpiderEnemy => 6.5,
            ArenaTargetKind::SpiderBoss => 10.0,
            ArenaTargetKind::DestructibleCrate => 12.0,
            ArenaTargetKind::ExplosiveBarrel | ArenaTargetKind::PlasmaBarrel => 8.0,
        }
    }
}

#[derive(Debug, Clone)]
struct PlacedWorldMesh {
    mesh_id: u32,
    model: Mat4,
    cast_shadow: bool,
    tint_override: Option<[f32; 4]>,
    material_overrides: Option<Arc<[u32]>>,
}

#[derive(Debug, Clone)]
struct PlacedSkeletalProp {
    skeletal_id: u32,
    model: Mat4,
    speed_mps: f32,
    material_overrides: Option<Arc<[u32]>>,
}

#[derive(Debug, Clone)]
struct PlacedLootPickup {
    pos: Vec3,
    yaw_rad: f32,
    label: String,
    weapon_slot: Option<usize>,
    melee_slot: Option<usize>,
    skeletal_id: Option<u32>,
    is_ammo: bool,
}

#[derive(Debug, Clone)]
struct MapLocalLight {
    pos: Vec3,
    radius: f32,
    color: [f32; 3],
    intensity: f32,
    dir: Vec3,
    is_spot: bool,
    cos_inner: f32,
    cos_outer: f32,
    is_physical: bool,
}

#[derive(Debug, Clone)]
struct ActiveTracerVfx {
    start: Vec3,
    end: Vec3,
    color: [f32; 3],
    radius: f32,
    remaining_s: f32,
    duration_s: f32,
}

#[derive(Debug, Clone)]
struct ActiveBurstVfx {
    pos: Vec3,
    color: [f32; 3],
    max_radius: f32,
    remaining_s: f32,
    duration_s: f32,
    is_shockwave: bool,
}

#[derive(Debug, Clone)]
struct HitmarkerState {
    remaining_s: f32,
    is_crit: bool,
    is_kill: bool,
}

#[derive(Debug, Clone, Default)]
struct LiveInputState {
    forward: bool,
    backward: bool,
    left: bool,
    right: bool,
    sprint: bool,
    crouch: bool,
    jump_pressed: bool,
    lean_left: bool,
    lean_right: bool,
    fire_held: bool,
    ads_held: bool,
    reload_pressed: bool,
    cycle_fire_mode_pressed: bool,
    cycle_optic_pressed: bool,
    cycle_weapon_pressed: bool,
    select_weapon_slot: Option<usize>,
    toggle_perspective_pressed: bool,
    dash_pressed: bool,
    barrier_pressed: bool,
    probe_pressed: bool,
    slam_pressed: bool,
    turret_pressed: bool,
    grenade_held: bool,
    melee_pressed: bool,
    cycle_melee_pressed: bool,
    toggle_mount_pressed: bool,
    resupply_pressed: bool,
    select_map_name: Option<&'static str>,
    cycle_next_map_pressed: bool,
    mouse_dx: f32,
    mouse_dy: f32,
}

impl LiveInputState {
    fn clear_edges(&mut self) {
        self.jump_pressed = false;
        self.reload_pressed = false;
        self.cycle_fire_mode_pressed = false;
        self.cycle_optic_pressed = false;
        self.cycle_weapon_pressed = false;
        self.select_weapon_slot = None;
        self.toggle_perspective_pressed = false;
        self.dash_pressed = false;
        self.barrier_pressed = false;
        self.probe_pressed = false;
        self.slam_pressed = false;
        self.turret_pressed = false;
        self.melee_pressed = false;
        self.cycle_melee_pressed = false;
        self.toggle_mount_pressed = false;
        self.resupply_pressed = false;
        self.select_map_name = None;
        self.cycle_next_map_pressed = false;
        self.mouse_dx = 0.0;
        self.mouse_dy = 0.0;
    }
}

#[derive(Debug)]
struct VoyagerSandbox {
    archive: Option<VoyagerSceneArchive>,
    active_map_name: String,
    map_epoch: u64,
    placed_meshes: Vec<PlacedWorldMesh>,
    placed_skeletal_props: Vec<PlacedSkeletalProp>,
    loot_pickups: Vec<PlacedLootPickup>,
    map_lights: Vec<MapLocalLight>,
    sun_dir: Vec3,
    sun_color: [f32; 3],
    sky_color: [f32; 3],
    fog_density: f32,
    exposure_bias: f32,
    bloom_intensity: f32,
    flashlight_on: bool,
    collider: WorldCollider,
    audio: VoyagerAudioEngine,
    player_montage: MontagePlayback,
    footstep_accum_m: f32,

    tick: u64,
    time_s: f32,
    player_pos: Vec3,
    player_vel: Vec3,
    yaw_rad: f32,
    pitch_rad: f32,
    grounded: bool,
    first_person: bool,
    perspective_blend: f32, // 1.0 = 1P, 0.0 = 3P
    hp: f32,
    max_hp: f32,
    walk_phase: f32,
    move_speed_blend: f32,
    sprint_blend: f32,
    recoil_kick_vis: f32,
    muzzle_flash_s: f32,

    weapons: [VoyagerWeaponController; 10],
    active_weapon_idx: usize,
    optic_idx: usize,
    mounted_gun: VoyagerMountedGun,
    mounted: bool,
    has_mounted_gun: bool,
    melee_controllers: [VoyagerMeleeController; 7],
    active_melee_idx: usize,
    melee_swing_s: f32,

    stance: VoyagerTacticalStance,
    condition: VoyagerCombatCondition,
    abilities: EnergyAbilityState,
    gadgets: VoyagerGadgetLoadout,
    grenade_regen_s: f32,

    solver: VoyagerBallisticSolver,
    projectiles: Vec<Projectile>,
    burns: Vec<VoyagerBurnState>,
    obstacles: Vec<BallisticObstacle>,
    targets: Vec<ArenaTarget>,

    tracers: Vec<ActiveTracerVfx>,
    bursts: Vec<ActiveBurstVfx>,
    vfx_sim: VoyagerVfxSim,
    hitmarker: Option<HitmarkerState>,
    banner_msg: String,
    banner_timer_s: f32,

    score: u32,
    hits: u32,
    headshots: u32,
    takedowns: u32,
    killstreak: u32,
    streak_timer_s: f32,
}

impl VoyagerSandbox {
    fn new() -> Self {
        Self::with_map("LevelWeapons")
    }

    fn with_map(initial_map: &str) -> Self {
        let weapons = [
            VoyagerWeaponController::new(VoyagerWeaponArchetype::Carbine, 180),
            VoyagerWeaponController::new(VoyagerWeaponArchetype::BlastPistol, 72),
            VoyagerWeaponController::new(VoyagerWeaponArchetype::ElectricGun, 300),
            VoyagerWeaponController::new(VoyagerWeaponArchetype::FlameThrower, 210),
            VoyagerWeaponController::new(VoyagerWeaponArchetype::HeavyMachineGun, 200),
            VoyagerWeaponController::new(VoyagerWeaponArchetype::Launcher, 25),
            VoyagerWeaponController::new(VoyagerWeaponArchetype::Shotgun, 48),
            VoyagerWeaponController::new(VoyagerWeaponArchetype::PlasmaRifle, 90),
            VoyagerWeaponController::new(VoyagerWeaponArchetype::SniperRifle, 30),
            VoyagerWeaponController::new(VoyagerWeaponArchetype::Sidearm, 90),
        ];

        let melee_controllers = VoyagerMeleeKind::ALL.map(VoyagerMeleeController::new);

        let mut gadgets = VoyagerGadgetLoadout::default();
        gadgets.active_slot = VoyagerGadgetKind::StickyGrenade;

        let mut stance = VoyagerTacticalStance::new(TacticalLocomotionConfig {
            lean_max_roll_deg: 11.5,
            lean_max_lateral_offset: 0.34,
            ..TacticalLocomotionConfig::default()
        });
        stance.standing_eye_height_m = PLAYER_EYE_STANDING_M;
        stance.eye_height_m = PLAYER_EYE_STANDING_M;

        let mut mounted_gun = VoyagerMountedGun::new(Vec3::new(-20.01, 4.02, 16.21), Vec3::NEG_Z);
        mounted_gun.min_yaw_deg = VoyagerMountedGun::DEFAULT_MIN_YAW_DEG;
        mounted_gun.max_yaw_deg = VoyagerMountedGun::DEFAULT_MAX_YAW_DEG;

        let archive = VoyagerSceneArchive::load();
        let headless_audio = cfg!(test)
            || std::env::args().any(|a| matches!(a.as_str(), "--smoke" | "--verify" | "--capture"));
        let audio = VoyagerAudioEngine::new(
            archive.as_ref().map(|a| a.archive_dir.as_path()),
            headless_audio,
        );

        let mut sb = Self {
            archive,
            active_map_name: initial_map.to_owned(),
            map_epoch: 0,
            placed_meshes: Vec::new(),
            placed_skeletal_props: Vec::new(),
            loot_pickups: Vec::new(),
            map_lights: Vec::new(),
            sun_dir: Vec3::new(0.42, 0.72, 0.55).normalize(),
            sun_color: [2.55, 2.38, 2.15],
            sky_color: [0.36, 0.56, 0.88],
            fog_density: 0.0020,
            exposure_bias: 0.0,
            bloom_intensity: 0.14,
            flashlight_on: false,
            collider: WorldCollider::new(),
            audio,
            player_montage: MontagePlayback::new_inactive(),
            footstep_accum_m: 0.0,
            tick: 0,
            time_s: 0.0,
            player_pos: Vec3::new(10.20, 0.0, 15.69),
            player_vel: Vec3::ZERO,
            yaw_rad: 0.0,
            pitch_rad: -0.02,
            grounded: true,
            first_person: true,
            perspective_blend: 1.0,
            hp: VOYAGER_MAIN_CHAR_MAX_HEALTH,
            max_hp: VOYAGER_MAIN_CHAR_MAX_HEALTH,
            walk_phase: 0.0,
            move_speed_blend: 0.0,
            sprint_blend: 0.0,
            recoil_kick_vis: 0.0,
            muzzle_flash_s: 0.0,
            weapons,
            active_weapon_idx: 0,
            optic_idx: 2,
            mounted_gun,
            mounted: false,
            has_mounted_gun: false,
            melee_controllers,
            active_melee_idx: 0,
            melee_swing_s: 0.0,
            stance,
            condition: VoyagerCombatCondition::default(),
            abilities: EnergyAbilityState::new(),
            gadgets,
            grenade_regen_s: 0.0,
            solver: VoyagerBallisticSolver::default(),
            projectiles: Vec::with_capacity(128),
            burns: Vec::with_capacity(16),
            obstacles: Vec::new(),
            targets: Vec::new(),
            tracers: Vec::with_capacity(64),
            bursts: Vec::with_capacity(32),
            vfx_sim: VoyagerVfxSim::new(),
            hitmarker: None,
            banner_msg: String::new(),
            banner_timer_s: 3.5,
            score: 0,
            hits: 0,
            headshots: 0,
            takedowns: 0,
            killstreak: 0,
            streak_timer_s: 0.0,
        };
        sb.sync_optic_idx_to_weapon();
        sb.load_map(initial_map);
        sb
    }

    fn load_map(&mut self, requested_name: &str) {
        self.placed_meshes.clear();
        self.placed_skeletal_props.clear();
        self.loot_pickups.clear();
        self.map_lights.clear();
        self.sun_dir = Vec3::new(0.42, 0.72, 0.55).normalize();
        self.sun_color = [2.55, 2.38, 2.15];
        self.sky_color = [0.36, 0.56, 0.88];
        self.obstacles.clear();
        self.targets.clear();
        self.projectiles.clear();
        self.burns.clear();
        self.tracers.clear();
        self.bursts.clear();
        self.vfx_sim.clear();
        self.mounted = false;
        self.has_mounted_gun = false;
        self.collider = WorldCollider::new();

        let Some(map_idx) = self.archive.as_ref().and_then(|a| {
            a.maps
                .iter()
                .position(|m| m.name.eq_ignore_ascii_case(requested_name))
        }) else {
            // Fallback only if archive missing on disk
            self.active_map_name = "LevelWeapons (Offline)".to_owned();
            self.collider.push_floor_slab(Vec3::ZERO, 40.0);
            self.player_pos = Vec3::new(0.0, 0.0, 6.0);
            self.targets.push(Self::make_armored_target(
                105,
                "Armored Target",
                Vec3::new(0.0, 0.0, -8.0),
                0.0,
                Some(SKEL_MANNEQUIN_MAIN_ID),
            ));
            self.map_epoch = self.map_epoch.saturating_add(1);
            return;
        };

        let map_data = self.archive.as_ref().unwrap().maps[map_idx].clone();
        self.active_map_name = map_data.name.clone();
        let mut is_indoor_map = matches!(
            self.active_map_name.as_str(),
            "LevelScifiHallway" | "LevelUndergroundBase"
        );
        if let Some(arch) = self.archive.as_ref() {
            let env = arch.env_catalog.for_map(&self.active_map_name);
            self.fog_density = env.fog_density.clamp(0.0002, 0.025);
            self.exposure_bias = env.exposure_bias.clamp(-2.5, 2.5);
            self.bloom_intensity = env.bloom_intensity.clamp(0.04, 0.60);
            if !env.has_atmosphere && is_indoor_map {
                is_indoor_map = true;
            }
        }
        self.flashlight_on = is_indoor_map;
        if is_indoor_map {
            // Suppress outdoor sky/sun leak so local corridor lights & Tartarus-style flashlight drive contrast
            self.sun_color = [0.03, 0.04, 0.055];
            self.sky_color = [0.015, 0.020, 0.032];
        }

        let mut player_start_pos = Vec3::new(0.0, 1.0, 0.0);
        let mut player_start_yaw = 0.0_f32;
        let mut found_player_start = false;
        let mut mounted_gun_pos: Option<(Vec3, Vec3)> = None;
        let mut next_target_id = 100u64;
        let mut armored_assigned = false;

        // First pass: static world geometry, collider triangles, lights, PlayerStart
        for actor in &map_data.actors {
            if actor.hidden {
                continue;
            }
            if actor.category == "player_start" && !found_player_start {
                player_start_pos = Vec3::from_array(actor.transform.position_m);
                let q = quat_from_json(&actor.transform.rotation_quat_fp);
                let fwd = (q * Vec3::NEG_Z).with_y(0.0).normalize_or(Vec3::NEG_Z);
                player_start_yaw = (-fwd.x).atan2(-fwd.z);
                found_player_start = true;
            }

            if let Some(lights) = &actor.lights {
                for l in lights {
                    let ltype = l.light_type.as_str();
                    let rgba = l.color_rgba.unwrap_or([255, 255, 255, 255]);
                    let col = [
                        (f32::from(rgba[0]) / 255.0).powf(2.2),
                        (f32::from(rgba[1]) / 255.0).powf(2.2),
                        (f32::from(rgba[2]) / 255.0).powf(2.2),
                    ];
                    if ltype == "DirectionalLight" && !is_indoor_map {
                        if let Some(d) = l.direction_fp {
                            let dir = (-Vec3::from_array(d)).try_normalize();
                            if let Some(v) = dir
                                && v.y > 0.15
                            {
                                self.sun_dir = v;
                            }
                        }
                        let sun_scale = (l.intensity.unwrap_or(1.5) * 1.45).clamp(0.70, 3.20);
                        self.sun_color =
                            [col[0] * sun_scale, col[1] * sun_scale, col[2] * sun_scale];
                        continue;
                    }
                    if ltype == "SkyLight" && !is_indoor_map {
                        let sky_scale = (l.intensity.unwrap_or(1.5) * 0.25).clamp(0.28, 0.85);
                        self.sky_color = [
                            (col[0] * sky_scale).max(0.14),
                            (col[1] * sky_scale).max(0.18),
                            (col[2] * sky_scale).max(0.24),
                        ];
                        continue;
                    }
                    let raw_int = l.intensity.unwrap_or(20.0);
                    if raw_int <= 0.01 {
                        continue;
                    }
                    let rad = l.attenuation_radius_m.unwrap_or(18.0).clamp(2.5, 90.0);
                    let is_physical = raw_int > 300.0;
                    let hdr_int = if is_physical {
                        (raw_int / 1200.0).clamp(1.2, 95.0)
                    } else {
                        (raw_int * 0.16).clamp(0.45, 4.5)
                    };
                    let is_spot = ltype == "SpotLight";
                    let dir = l
                        .direction_fp
                        .and_then(|d| Vec3::from_array(d).try_normalize())
                        .unwrap_or(Vec3::NEG_Y);
                    let outer_deg = l.outer_cone_deg.unwrap_or(44.0).clamp(5.0, 88.0);
                    let inner_deg = l
                        .inner_cone_deg
                        .unwrap_or(outer_deg * 0.55)
                        .clamp(1.0, outer_deg - 1.0);
                    self.map_lights.push(MapLocalLight {
                        pos: Vec3::from_array(l.transform.position_m),
                        radius: rad,
                        color: col,
                        intensity: hdr_int,
                        dir,
                        is_spot,
                        cos_inner: inner_deg.to_radians().cos(),
                        cos_outer: outer_deg.to_radians().cos(),
                        is_physical,
                    });
                }
            }

            if let Some(parts) = &actor.parts {
                for p in parts {
                    if p.hidden {
                        continue;
                    }
                    let src_lower = p.mesh_source.as_deref().unwrap_or("").to_ascii_lowercase();
                    if src_lower.contains("simplelightbeam")
                        || src_lower.contains("colorcalibrator")
                    {
                        continue;
                    }
                    let Some(resolved_id) = resolve_world_part_mesh_id(p) else {
                        continue;
                    };

                    let fpm = self
                        .archive
                        .as_mut()
                        .and_then(|a| a.get_or_load_fpm(resolved_id));
                    let Some(fpm_mesh) = fpm else {
                        continue;
                    };

                    let span = (fpm_mesh.aabb_max - fpm_mesh.aabb_min).max(Vec3::splat(0.01));
                    let mats: Vec<Mat4> = if let Some(insts) = &p.instances
                        && !insts.is_empty()
                    {
                        insts
                            .iter()
                            .map(|i| Mat4::from_cols_array(&i.matrix_fp))
                            .collect()
                    } else {
                        vec![Mat4::from_cols_array(&p.transform.matrix_fp)]
                    };

                    let part_mats: Option<Arc<[u32]>> = p
                        .materials
                        .as_ref()
                        .filter(|m| m.iter().any(|&v| v != 0))
                        .map(|m| Arc::from(m.as_slice()));

                    for model in mats {
                        let scale_est = Vec3::new(
                            model.x_axis.truncate().length(),
                            model.y_axis.truncate().length(),
                            model.z_axis.truncate().length(),
                        );
                        let world_span = span * scale_est;
                        // Skip directional shadow casting on enclosing shell rooms/ceilings so interiors stay well-lit
                        let is_enclosing_shell =
                            (world_span.x > 18.0 && world_span.z > 18.0 && world_span.y > 4.0)
                                || src_lower.contains("ceiling")
                                || src_lower.contains("sm_room_01");

                        self.placed_meshes.push(PlacedWorldMesh {
                            mesh_id: resolved_id,
                            model,
                            cast_shadow: !is_enclosing_shell,
                            tint_override: None,
                            material_overrides: part_mats.clone(),
                        });

                        if p.collision {
                            self.collider.push_mesh_instance(&fpm_mesh, model);
                            if !is_enclosing_shell
                                && world_span.y >= 0.45
                                && world_span.x <= 12.0
                                && world_span.z <= 12.0
                            {
                                let c = model.transform_point3(
                                    (fpm_mesh.aabb_min + fpm_mesh.aabb_max) * 0.5,
                                );
                                self.obstacles.push(BallisticObstacle {
                                    center: c,
                                    normal: Vec3::Z,
                                    face_radius: (world_span.x.min(world_span.z) * 0.5).max(0.25),
                                    thickness: world_span.x.min(world_span.z).max(0.25),
                                    material: if src_lower.contains("wood") {
                                        SurfaceMaterial::Wood
                                    } else if src_lower.contains("metal")
                                        || src_lower.contains("turret")
                                    {
                                        SurfaceMaterial::Metal
                                    } else {
                                        SurfaceMaterial::Concrete
                                    },
                                });
                            }
                        }
                    }
                }
            }
        }

        // Ensure every map has walkable ground beneath PlayerStart even if Blueprint ISMs omitted a floor mesh
        let start_ground = self
            .collider
            .ground_height_at(
                player_start_pos.x,
                player_start_pos.z,
                player_start_pos.y + 0.5,
                player_start_pos.y - 6.0,
            )
            .map(|(y, _)| y);
        let fallback_floor_y = if let Some(gy) = start_ground {
            gy
        } else {
            let fy = (player_start_pos.y - 0.95).max(-2.0);
            self.collider
                .push_floor_slab(Vec3::new(player_start_pos.x, fy, player_start_pos.z), 80.0);
            fy
        };

        self.player_pos = Vec3::new(player_start_pos.x, fallback_floor_y, player_start_pos.z);
        self.player_vel = Vec3::ZERO;
        self.yaw_rad = player_start_yaw;
        self.pitch_rad = -0.02;
        self.grounded = true;
        self.stance.locomotion.position = self.player_pos;
        self.stance.locomotion.velocity = Vec3::ZERO;

        // Second pass: spawners, destructibles, mounted guns, skeletal characters & loot
        for actor in &map_data.actors {
            if actor.hidden {
                continue;
            }
            let pos = Vec3::from_array(actor.transform.position_m);
            let q = quat_from_json(&actor.transform.rotation_quat_fp);
            let fwd = (q * Vec3::NEG_Z).with_y(0.0).normalize_or(Vec3::NEG_Z);
            let yaw = (-fwd.x).atan2(-fwd.z);

            if actor.category == "turret" || actor.class.contains("MountedGun") {
                let ground_y = self
                    .collider
                    .ground_height_at(pos.x, pos.z, pos.y + 0.4, pos.y - 4.0)
                    .map_or(pos.y - 0.70, |(y, _)| y);
                let mg_pos = Vec3::new(pos.x, ground_y, pos.z);
                if mounted_gun_pos.is_none() {
                    mounted_gun_pos = Some((mg_pos, fwd));
                }
            }

            if actor.category == "loot" {
                let loot_cls = actor.class.as_str();
                let weapon_slot = match_weapon_slot_from_class("", loot_cls);
                let melee_slot = match_melee_slot_from_class(loot_cls);
                let is_ammo = loot_cls.contains("Ammo")
                    || loot_cls.contains("Cell")
                    || loot_cls.contains("Tube")
                    || loot_cls.contains("Medkit");
                let skel_id = weapon_slot
                    .and_then(|s| weapon_skeletal_id(PLAYABLE_FIREARMS[s]))
                    .or_else(|| melee_slot.map(|m| melee_skeletal_id(VoyagerMeleeKind::ALL[m])));
                if weapon_slot.is_some() || melee_slot.is_some() || is_ammo {
                    self.loot_pickups.push(PlacedLootPickup {
                        pos: Vec3::new(pos.x, pos.y + 0.50, pos.z),
                        yaw_rad: yaw,
                        label: loot_cls
                            .trim_start_matches("BP_Loot")
                            .trim_end_matches("_C")
                            .to_owned(),
                        weapon_slot,
                        melee_slot,
                        skeletal_id: skel_id,
                        is_ammo,
                    });
                }
            }

            if let Some(sp) = &actor.spawner {
                match sp.kind.as_str() {
                    "loot_spawner" => {
                        let loot_cls = sp.loot_class.as_deref().unwrap_or("");
                        let weapon_cls = sp.weapon_class.as_deref().unwrap_or("");
                        let weapon_slot = match_weapon_slot_from_class(weapon_cls, loot_cls);
                        let melee_slot = match_melee_slot_from_class(loot_cls);
                        let is_ammo = loot_cls.contains("Ammo")
                            || loot_cls.contains("Cell")
                            || loot_cls.contains("Tube")
                            || loot_cls.contains("Medkit");

                        let pedestal_id = sp.mesh_ids.first().copied();
                        let skel_id = sp
                            .skeletal_ids
                            .first()
                            .copied()
                            .or_else(|| {
                                weapon_slot.and_then(|s| weapon_skeletal_id(PLAYABLE_FIREARMS[s]))
                            })
                            .or_else(|| {
                                melee_slot.map(|m| melee_skeletal_id(VoyagerMeleeKind::ALL[m]))
                            });

                        if let Some(mid) = pedestal_id {
                            if let Some(archive) = self.archive.as_mut() {
                                let _ = archive.get_or_load_fpm(mid);
                            }
                            let pedestal_y = if is_ammo { pos.y + 0.50 } else { pos.y + 0.50 };
                            let m = Mat4::from_rotation_translation(
                                q,
                                Vec3::new(pos.x, pedestal_y, pos.z),
                            );
                            self.placed_meshes.push(PlacedWorldMesh {
                                mesh_id: mid,
                                model: m,
                                cast_shadow: true,
                                tint_override: None,
                                material_overrides: None,
                            });
                        }

                        self.loot_pickups.push(PlacedLootPickup {
                            pos: Vec3::new(pos.x, pos.y + 0.76, pos.z),
                            yaw_rad: yaw,
                            label: loot_cls
                                .trim_start_matches("BP_Loot")
                                .trim_end_matches("_C")
                                .to_owned(),
                            weapon_slot,
                            melee_slot,
                            skeletal_id: skel_id,
                            is_ammo,
                        });
                    }
                    "demo_enemy_spawner" | "actor_spawner" => {
                        let sc = sp
                            .spawn_class
                            .as_deref()
                            .unwrap_or(&actor.class)
                            .to_ascii_lowercase();
                        if sc.contains("medkit") || sc.contains("loot") {
                            continue;
                        }
                        let ground_y = self
                            .collider
                            .ground_height_at(pos.x, pos.z, pos.y + 0.6, pos.y - 6.0)
                            .map_or(fallback_floor_y, |(y, _)| y);
                        let tid = next_target_id;
                        next_target_id += 1;

                        let skel_id = sp.skeletal_ids.first().copied().or_else(|| {
                            if sc.contains("spider") {
                                Some(SKEL_SPIDER_ID)
                            } else if sc.contains("minibot") {
                                Some(SKEL_MINIBOT_ID)
                            } else if sc.contains("soldier") || sc.contains("trooper") {
                                Some(SKEL_TROOPER_ID)
                            } else {
                                Some(SKEL_MANNEQUIN_MAIN_ID)
                            }
                        });

                        let target = if sc.contains("spiderboss") {
                            Self::make_spider_target(
                                tid,
                                &actor.label,
                                Vec3::new(pos.x, ground_y, pos.z),
                                yaw,
                                true,
                            )
                        } else if sc.contains("spider") {
                            Self::make_spider_target(
                                tid,
                                &actor.label,
                                Vec3::new(pos.x, ground_y, pos.z),
                                yaw,
                                false,
                            )
                        } else if !armored_assigned
                            || sc.contains("heavy")
                            || sc.contains("boss")
                            || sc.contains("guardian")
                        {
                            armored_assigned = true;
                            Self::make_armored_target(
                                tid,
                                &format!("Armored ({})", actor.label),
                                Vec3::new(pos.x, ground_y, pos.z),
                                yaw,
                                skel_id,
                            )
                        } else {
                            Self::make_trooper_target(
                                tid,
                                &actor.label,
                                Vec3::new(pos.x, ground_y, pos.z),
                                yaw,
                                skel_id,
                            )
                        };
                        self.targets.push(target);
                    }
                    _ => {}
                }
            }

            if let Some(dest) = &actor.destructible {
                let dkind = dest.kind.as_deref().unwrap_or("");
                if !dkind.contains("barrel") {
                    let tid = next_target_id;
                    next_target_id += 1;
                    let mid = dest.intact_mesh_id.unwrap_or(MESH_BOX_ID);
                    let dpos = dest
                        .transform
                        .as_ref()
                        .map_or(pos, |t| Vec3::from_array(t.position_m));
                    let is_vase = mid == MESH_VASE1_ID
                        || mid == MESH_VASE2_ID
                        || actor.class.contains("Vase");
                    let hp = if is_vase {
                        60.0
                    } else {
                        dest.damage_threshold.unwrap_or(80.0).max(80.0)
                    };
                    self.targets.push(ArenaTarget {
                        id: tid,
                        kind: ArenaTargetKind::DestructibleCrate,
                        label: actor.label.clone(),
                        anchor: dpos,
                        feet_y: dpos.y,
                        pos: dpos + Vec3::new(0.0, 0.45, 0.0),
                        vel: Vec3::ZERO,
                        yaw_rad: yaw,
                        body_radius: 0.52,
                        head_offset: Vec3::new(0.0, 0.25, 0.0),
                        head_radius: 0.28,
                        hp,
                        max_hp: hp,
                        alive: true,
                        respawn_s: 0.0,
                        knockdown_rad: 0.0,
                        hit_flash_s: 0.0,
                        orbit_radius: 0.0,
                        orbit_speed: 0.0,
                        orbit_phase: 0.0,
                        bob_amp: 0.0,
                        fire_cooldown_s: 99.0,
                        skeletal_id: None,
                        mesh_id: Some(mid),
                    });
                }
            }

            let cls_low = actor.class.to_ascii_lowercase();
            if cls_low.contains("barrelexplosive") || cls_low.contains("barrelplasma") {
                let tid = next_target_id;
                next_target_id += 1;
                let is_plasma = cls_low.contains("plasma");
                let ground_y = self
                    .collider
                    .ground_height_at(pos.x, pos.z, pos.y + 0.4, pos.y - 2.0)
                    .map_or(pos.y, |(y, _)| y);
                self.targets.push(Self::make_barrel(
                    tid,
                    if is_plasma {
                        ArenaTargetKind::PlasmaBarrel
                    } else {
                        ArenaTargetKind::ExplosiveBarrel
                    },
                    &actor.label,
                    Vec3::new(pos.x, ground_y + 0.58, pos.z),
                    ground_y,
                    Some(MESH_BARREL_ID),
                ));
            }

            if let Some(sparts) = &actor.skeletal_parts {
                for sp in sparts {
                    if sp.hidden {
                        continue;
                    }
                    let Some(sid) = sp.skeletal_id else {
                        continue;
                    };
                    if let Some(archive) = self.archive.as_mut() {
                        if archive.get_or_load_fpa(sid).is_none() {
                            continue;
                        }
                    }
                    let spos = Vec3::from_array(sp.transform.position_m);
                    let sq = quat_from_json(&sp.transform.rotation_quat_fp);
                    let sfwd = (sq * Vec3::NEG_Z).with_y(0.0).normalize_or(Vec3::NEG_Z);
                    let syaw = (-sfwd.x).atan2(-sfwd.z);

                    if sid == SKEL_MINIBOT_ID {
                        let tid = next_target_id;
                        next_target_id += 1;
                        self.targets.push(Self::make_drone(
                            tid,
                            sp.skeletal_name.as_deref().unwrap_or("SK_Minibot"),
                            spos,
                            3.5,
                            0.72,
                            (tid as f32) * 1.3,
                            0.35,
                            Some(SKEL_MINIBOT_ID),
                        ));
                    } else if sid == SKEL_SPIDER_ID {
                        let tid = next_target_id;
                        next_target_id += 1;
                        self.targets.push(Self::make_spider_target(
                            tid,
                            sp.skeletal_name.as_deref().unwrap_or("SK_Greater_Spider"),
                            spos,
                            syaw,
                            false,
                        ));
                    } else if matches!(
                        sid,
                        SKEL_MANNY_ID
                            | 756
                            | 757
                            | SKEL_QUINN_ID
                            | 759
                            | SKEL_HERO_ID
                            | SKEL_TROOPER_ID
                            | SKEL_MANNEQUIN_MAIN_ID
                            | SKEL_MURDOCK_ID
                            | SKEL_SHADOW_OPS_ID
                    ) {
                        let ground_y = self
                            .collider
                            .ground_height_at(spos.x, spos.z, spos.y + 0.5, spos.y - 3.0)
                            .map_or(spos.y, |(y, _)| y);
                        // In LevelWeapons, BP_Merchant uses SKM_Manny_Simple (`757`); render Quinn FPSKIN02 or Manny cleanly
                        let render_sid = if sid == 757 { SKEL_QUINN_ID } else { sid };
                        if let Some(archive) = self.archive.as_mut() {
                            let _ = archive.get_or_load_fpa(render_sid);
                        }
                        let skel_mats: Option<Arc<[u32]>> = sp
                            .materials
                            .as_ref()
                            .filter(|m| m.iter().any(|&v| v != 0))
                            .map(|m| Arc::from(m.as_slice()));
                        self.placed_skeletal_props.push(PlacedSkeletalProp {
                            skeletal_id: render_sid,
                            model: Mat4::from_rotation_translation(
                                Quat::from_rotation_y(syaw + FRAC_PI_2),
                                Vec3::new(spos.x, ground_y, spos.z),
                            ),
                            speed_mps: 0.0,
                            material_overrides: skel_mats,
                        });
                    } else {
                        let skel_mats: Option<Arc<[u32]>> = sp
                            .materials
                            .as_ref()
                            .filter(|m| m.iter().any(|&v| v != 0))
                            .map(|m| Arc::from(m.as_slice()));
                        self.placed_skeletal_props.push(PlacedSkeletalProp {
                            skeletal_id: sid,
                            model: Mat4::from_cols_array(&sp.transform.matrix_fp),
                            speed_mps: 0.0,
                            material_overrides: skel_mats,
                        });
                    }
                }
            }
        }

        // Ensure `ArmoredHeavy` in `LevelWeapons` sits on an open forward lane visible from `PlayerStart`
        if self.active_map_name == "LevelWeapons" {
            if let Some(best) = self.targets.iter_mut().min_by(|a, b| {
                let da = (a.pos - self.player_pos).length_squared();
                let db = (b.pos - self.player_pos).length_squared();
                da.total_cmp(&db)
            }) {
                best.kind = ArenaTargetKind::ArmoredHeavy;
                best.hp = 650.0;
                best.max_hp = 650.0;
                best.body_radius = 0.58;
                best.head_radius = 0.34;
                best.label = "Armored Target (20x HMG)".to_owned();
            }
            // Add 1 hovering `SK_Minibot` patrol target + 1 `BP_BarrelPlasma` downrange if none in LevelWeapons
            if !self
                .targets
                .iter()
                .any(|t| t.kind == ArenaTargetKind::NighthawkDrone)
            {
                let tid = next_target_id;
                next_target_id += 1;
                self.targets.push(Self::make_drone(
                    tid,
                    "Minibot Drone",
                    Vec3::new(-4.0, fallback_floor_y + 4.4, -8.0),
                    4.5,
                    0.68,
                    0.0,
                    0.4,
                    Some(SKEL_MINIBOT_ID),
                ));
            }
            let _ = next_target_id;
        } else if !self
            .targets
            .iter()
            .any(|t| t.kind == ArenaTargetKind::ArmoredHeavy)
            && let Some(first) = self.targets.first_mut()
        {
            first.kind = ArenaTargetKind::ArmoredHeavy;
            first.hp = 650.0;
            first.max_hp = 650.0;
        }

        if let Some((mg_pos, mg_fwd)) = mounted_gun_pos {
            self.mounted_gun = VoyagerMountedGun::new(mg_pos, mg_fwd);
            self.mounted_gun.min_yaw_deg = VoyagerMountedGun::DEFAULT_MIN_YAW_DEG;
            self.mounted_gun.max_yaw_deg = VoyagerMountedGun::DEFAULT_MAX_YAW_DEG;
            self.has_mounted_gun = true;
        } else {
            self.mounted_gun =
                VoyagerMountedGun::new(self.player_pos + Vec3::new(3.0, 0.0, -2.0), Vec3::NEG_Z);
            self.has_mounted_gun = false;
        }

        // Preload player 3P + weapon `.fpa`s into archive cache so renderer uploads them smoothly
        if let Some(archive) = self.archive.as_mut() {
            let _ = archive.get_or_load_fpa(SKEL_MANNY_ID);
            let _ = archive.get_or_load_fpa(SKEL_HERO_ID);
            let _ = archive.get_or_load_fpa(SKEL_QUINN_ID);
            for arch in PLAYABLE_FIREARMS {
                if let Some(sid) = weapon_skeletal_id(arch) {
                    let _ = archive.get_or_load_fpa(sid);
                }
            }
            for t in &self.targets {
                if let Some(sid) = t.skeletal_id {
                    let _ = archive.get_or_load_fpa(sid);
                }
                if let Some(mid) = t.mesh_id {
                    let _ = archive.get_or_load_fpm(mid);
                }
            }
            for lp in &self.loot_pickups {
                if let Some(sid) = lp.skeletal_id {
                    let _ = archive.get_or_load_fpa(sid);
                }
            }
        }

        self.set_banner(format!(
            "LOADED .UMAP: {} ({} MESHES · {} TARGETS)",
            self.active_map_name.to_ascii_uppercase(),
            self.placed_meshes.len(),
            self.targets.len()
        ));
        self.map_epoch = self.map_epoch.saturating_add(1);
    }

    fn make_trooper_target(
        id: u64,
        label: &str,
        feet_pos: Vec3,
        yaw_rad: f32,
        skeletal_id: Option<u32>,
    ) -> ArenaTarget {
        ArenaTarget {
            id,
            kind: ArenaTargetKind::TrooperEnemy,
            label: label.to_owned(),
            anchor: feet_pos + Vec3::new(0.0, 0.95, 0.0),
            feet_y: feet_pos.y,
            pos: feet_pos + Vec3::new(0.0, 0.95, 0.0),
            vel: Vec3::ZERO,
            yaw_rad,
            body_radius: 0.44,
            head_offset: Vec3::new(0.0, 0.68, 0.0),
            head_radius: 0.22,
            hp: 150.0,
            max_hp: 150.0,
            alive: true,
            respawn_s: 0.0,
            knockdown_rad: 0.0,
            hit_flash_s: 0.0,
            orbit_radius: 0.0,
            orbit_speed: 0.0,
            orbit_phase: 0.0,
            bob_amp: 0.0,
            fire_cooldown_s: 99.0,
            skeletal_id,
            mesh_id: None,
        }
    }

    fn make_armored_target(
        id: u64,
        label: &str,
        feet_pos: Vec3,
        yaw_rad: f32,
        skeletal_id: Option<u32>,
    ) -> ArenaTarget {
        ArenaTarget {
            id,
            kind: ArenaTargetKind::ArmoredHeavy,
            label: label.to_owned(),
            anchor: feet_pos + Vec3::new(0.0, 0.98, 0.0),
            feet_y: feet_pos.y,
            pos: feet_pos + Vec3::new(0.0, 0.98, 0.0),
            vel: Vec3::ZERO,
            yaw_rad,
            body_radius: 0.56,
            head_offset: Vec3::new(0.0, 0.68, 0.0),
            head_radius: 0.34,
            hp: 650.0,
            max_hp: 650.0,
            alive: true,
            respawn_s: 0.0,
            knockdown_rad: 0.0,
            hit_flash_s: 0.0,
            orbit_radius: 0.0,
            orbit_speed: 0.0,
            orbit_phase: 0.0,
            bob_amp: 0.0,
            fire_cooldown_s: 99.0,
            skeletal_id,
            mesh_id: None,
        }
    }

    fn make_spider_target(
        id: u64,
        label: &str,
        feet_pos: Vec3,
        yaw_rad: f32,
        is_boss: bool,
    ) -> ArenaTarget {
        let hp = if is_boss { 2400.0 } else { 420.0 };
        ArenaTarget {
            id,
            kind: if is_boss {
                ArenaTargetKind::SpiderBoss
            } else {
                ArenaTargetKind::SpiderEnemy
            },
            label: label.to_owned(),
            anchor: feet_pos + Vec3::new(0.0, 0.95, 0.0),
            feet_y: feet_pos.y,
            pos: feet_pos + Vec3::new(0.0, 0.95, 0.0),
            vel: Vec3::ZERO,
            yaw_rad,
            body_radius: if is_boss { 1.35 } else { 0.95 },
            head_offset: Vec3::new(0.0, 0.45, 0.0),
            head_radius: 0.42,
            hp,
            max_hp: hp,
            alive: true,
            respawn_s: 0.0,
            knockdown_rad: 0.0,
            hit_flash_s: 0.0,
            orbit_radius: 0.0,
            orbit_speed: 0.0,
            orbit_phase: 0.0,
            bob_amp: 0.0,
            fire_cooldown_s: 99.0,
            skeletal_id: Some(SKEL_SPIDER_ID),
            mesh_id: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_drone(
        id: u64,
        label: &str,
        anchor: Vec3,
        orbit_radius: f32,
        orbit_speed: f32,
        orbit_phase: f32,
        bob_amp: f32,
        skeletal_id: Option<u32>,
    ) -> ArenaTarget {
        let pos = Vec3::new(
            anchor.x + orbit_radius * orbit_phase.cos(),
            anchor.y + (orbit_phase * 2.0).sin() * bob_amp,
            anchor.z + orbit_radius * orbit_phase.sin(),
        );
        ArenaTarget {
            id,
            kind: ArenaTargetKind::NighthawkDrone,
            label: label.to_owned(),
            anchor,
            feet_y: anchor.y,
            pos,
            vel: Vec3::ZERO,
            yaw_rad: 0.0,
            body_radius: 0.65,
            head_offset: Vec3::new(0.0, -0.15, 0.0),
            head_radius: 0.30,
            hp: 260.0,
            max_hp: 260.0,
            alive: true,
            respawn_s: 0.0,
            knockdown_rad: 0.0,
            hit_flash_s: 0.0,
            orbit_radius,
            orbit_speed,
            orbit_phase,
            bob_amp,
            fire_cooldown_s: 2.2 + (id as f32 * 0.7) % 2.0,
            skeletal_id,
            mesh_id: None,
        }
    }

    fn make_barrel(
        id: u64,
        kind: ArenaTargetKind,
        label: &str,
        pos: Vec3,
        feet_y: f32,
        mesh_id: Option<u32>,
    ) -> ArenaTarget {
        ArenaTarget {
            id,
            kind,
            label: label.to_owned(),
            anchor: pos,
            feet_y,
            pos,
            vel: Vec3::ZERO,
            yaw_rad: 0.0,
            body_radius: 0.48,
            head_offset: Vec3::new(0.0, 0.35, 0.0),
            head_radius: 0.25,
            hp: 80.0,
            max_hp: 80.0,
            alive: true,
            respawn_s: 0.0,
            knockdown_rad: 0.0,
            hit_flash_s: 0.0,
            orbit_radius: 0.0,
            orbit_speed: 0.0,
            orbit_phase: 0.0,
            bob_amp: 0.0,
            fire_cooldown_s: 99.0,
            skeletal_id: None,
            mesh_id,
        }
    }

    #[inline]
    fn active_weapon(&self) -> &VoyagerWeaponController {
        &self.weapons[self.active_weapon_idx]
    }

    #[inline]
    fn active_weapon_mut(&mut self) -> &mut VoyagerWeaponController {
        &mut self.weapons[self.active_weapon_idx]
    }

    #[inline]
    fn active_optic(&self) -> VoyagerOpticSpec {
        PLAYABLE_OPTICS[self.optic_idx % PLAYABLE_OPTICS.len()]
    }

    fn sync_optic_idx_to_weapon(&mut self) {
        let cur = self.active_weapon().optic;
        if let Some(idx) = PLAYABLE_OPTICS.iter().position(|o| *o == cur) {
            self.optic_idx = idx;
        } else {
            self.optic_idx = 4;
            let optic = PLAYABLE_OPTICS[self.optic_idx];
            self.active_weapon_mut().set_optic(optic);
        }
    }

    fn select_weapon(&mut self, slot: usize) {
        if slot < self.weapons.len() && slot != self.active_weapon_idx {
            self.active_weapon_idx = slot;
            self.sync_optic_idx_to_weapon();
            let arch = self.active_weapon().spec.archetype;
            let name = arch.display_name();
            self.audio.play(VoyagerAudioCue::Equip, 0.72);
            let equip_slot = VoyagerMotionBank::equip_slot_for(arch);
            self.player_montage
                .trigger_default(equip_slot, equip_slot.default_duration_s());
            self.set_banner(format!("EQUIPPED: {name}"));
        }
    }

    fn cycle_optic(&mut self) -> VoyagerOpticSpec {
        self.optic_idx = (self.optic_idx + 1) % PLAYABLE_OPTICS.len();
        let optic = PLAYABLE_OPTICS[self.optic_idx];
        self.active_weapon_mut().set_optic(optic);
        self.set_banner(format!("OPTIC: {}", optic_display_name(optic)));
        optic
    }

    fn set_banner(&mut self, msg: impl Into<String>) {
        self.banner_msg = sanitize_fernbank_label(&msg.into());
        self.banner_timer_s = 2.6;
    }

    #[must_use]
    fn forward_dir(&self) -> Vec3 {
        let (sy, cy) = self.yaw_rad.sin_cos();
        let (sp, cp) = self.pitch_rad.sin_cos();
        Vec3::new(-sy * cp, sp, -cy * cp).normalize_or(Vec3::NEG_Z)
    }

    #[must_use]
    fn flat_forward_right(&self) -> (Vec3, Vec3) {
        let (sy, cy) = self.yaw_rad.sin_cos();
        let fwd = Vec3::new(-sy, 0.0, -cy).normalize_or(Vec3::NEG_Z);
        let right = Vec3::new(cy, 0.0, -sy).normalize_or(Vec3::X);
        (fwd, right)
    }

    /// Exact Voyager camera rig:
    /// - 1P eye + peek lean
    /// - 3P `SpringArm = 6.0 m` (`600 cm`) with `WorldCollider::raycast` collision pullback
    /// - Smooth `1P <-> 3P` (`V`) interpolation via `perspective_blend`
    /// - `ActivateScope` `20.0°` FOV on ADS (`Sniper8x` / `Acog4x`)
    #[must_use]
    fn camera_pose(&self) -> (Vec3, Quat, f32, f32) {
        let modifiers = self.stance.modifiers();
        let (flat_fwd, right) = self.flat_forward_right();
        let lean_roll_rad = -modifiers.camera_roll_deg.to_radians();
        let lean_lat = modifiers.lateral_offset_m;

        let sway = self.condition.sway_offset_deg(
            self.active_optic(),
            self.active_weapon().ads_alpha,
            &modifiers,
        );
        let recoil = self.active_weapon().recoil_angles_deg + self.condition.flinch_angles_deg;
        let eff_yaw = self.yaw_rad - (recoil.x + sway.x).to_radians() * 0.45;
        let eff_pitch = (self.pitch_rad + (recoil.y + sway.y).to_radians() * 0.55)
            .clamp(PITCH_MIN_RAD, PITCH_MAX_RAD);

        let rot = Quat::from_rotation_y(eff_yaw)
            * Quat::from_rotation_x(eff_pitch)
            * Quat::from_rotation_z(lean_roll_rad);

        let head = self.player_pos + Vec3::new(0.0, modifiers.eye_height_m, 0.0) + right * lean_lat;

        if self.mounted {
            let muzzle = self.mounted_gun.muzzle_position();
            let eye = self.mounted_gun.position + Vec3::new(0.0, 1.55, 0.0)
                - self.mounted_gun.aim_direction() * 0.75;
            let aim_q = look_quat_from_forward(
                (muzzle + self.mounted_gun.aim_direction() * 8.0 - eye).normalize_or(flat_fwd),
            );
            let fov = if self.active_weapon().ads_alpha > 0.1 {
                58.0
            } else {
                74.0
            };
            return (eye, aim_q, fov, 0.0);
        }

        // Compute 3P SpringArm (6.0m) with world collision pullback
        let cam_dir = (rot * Vec3::NEG_Z).normalize_or(flat_fwd);
        let arm_pivot = head + right * 0.55 + Vec3::new(0.0, 0.25, 0.0);
        let target_arm_len = SPRING_ARM_3P_M * (1.0 - 0.45 * self.active_weapon().ads_alpha);
        let ray_dir = (-cam_dir).normalize_or(-flat_fwd);
        let pulled_arm = if let Some((hit_t, _)) =
            self.collider
                .raycast(arm_pivot, ray_dir, target_arm_len + 0.25)
        {
            (hit_t - 0.22).clamp(0.45, target_arm_len)
        } else {
            target_arm_len
        };
        let third_person_pos = arm_pivot + ray_dir * pulled_arm;

        let blend = self.perspective_blend.clamp(0.0, 1.0);
        let eye_pos = third_person_pos.lerp(head, blend);

        let ads = self.active_weapon().ads_alpha.clamp(0.0, 1.0);
        let optic = self.active_optic();
        let fov = if matches!(
            optic,
            VoyagerOpticSpec::Sniper8x | VoyagerOpticSpec::Acog4x | VoyagerOpticSpec::Variable6x
        ) {
            let target_scope = match optic {
                VoyagerOpticSpec::Acog4x => ACTIVATE_SCOPE_FOV_DEG + 4.0,
                _ => ACTIVATE_SCOPE_FOV_DEG,
            };
            HIP_FOV_DEG + (target_scope - HIP_FOV_DEG) * ads
        } else {
            let target_1p = self.active_weapon().current_fov_deg();
            let base_fov = HIP_FOV_DEG + (target_1p - HIP_FOV_DEG) * ads;
            base_fov.clamp(20.0, 95.0)
        };

        (eye_pos, rot, fov, lean_roll_rad)
    }

    fn step_120hz(&mut self, input: &mut LiveInputState) {
        self.tick = self.tick.saturating_add(1);
        let dt = VOYAGER_DT;
        self.time_s += dt;
        self.recoil_kick_vis = (self.recoil_kick_vis - dt * 5.2).max(0.0);
        self.muzzle_flash_s = (self.muzzle_flash_s - dt).max(0.0);
        self.melee_swing_s = (self.melee_swing_s - dt).max(0.0);
        self.banner_timer_s = (self.banner_timer_s - dt).max(0.0);
        if self.streak_timer_s > 0.0 {
            self.streak_timer_s = (self.streak_timer_s - dt).max(0.0);
            if self.streak_timer_s <= 0.0 {
                self.killstreak = 0;
            }
        }
        if let Some(hm) = &mut self.hitmarker {
            hm.remaining_s = (hm.remaining_s - dt).max(0.0);
            if hm.remaining_s <= 0.0 {
                self.hitmarker = None;
            }
        }

        // Map switching (`F5`..`F9` + `F10` next map)
        if let Some(mname) = input.select_map_name {
            self.load_map(mname);
        } else if input.cycle_next_map_pressed {
            if let Some(archive) = &self.archive {
                let names = archive.map_names();
                if let Some(cur_i) = names
                    .iter()
                    .position(|n| n.eq_ignore_ascii_case(&self.active_map_name))
                {
                    let next_name = names[(cur_i + 1) % names.len()].to_owned();
                    self.load_map(&next_name);
                } else if let Some(first) = names.first() {
                    let next_name = (*first).to_owned();
                    self.load_map(&next_name);
                }
            }
        }

        if self.gadgets.charges_of(VoyagerGadgetKind::StickyGrenade) < 2 {
            self.grenade_regen_s += dt;
            if self.grenade_regen_s >= 10.0 {
                self.grenade_regen_s = 0.0;
                self.gadgets.charges[VoyagerGadgetKind::StickyGrenade.slot_index()] = 2;
            }
        }

        if input.resupply_pressed {
            for w in &mut self.weapons {
                w.reserve_ammo = w.spec.magazine_capacity as u32 * 5 + 30;
            }
            self.gadgets.charges[VoyagerGadgetKind::StickyGrenade.slot_index()] = 2;
            self.hp = self.max_hp;
            self.abilities.energy = self.abilities.max_energy;
            self.set_banner("RESUPPLIED ALL 10 FIREARMS + GRENADES + ENERGY");
        }

        // 1. Perspective (`V`) with smooth `1P <-> 3P` interpolation
        if input.toggle_perspective_pressed {
            self.first_person = !self.first_person;
            self.set_banner(if self.first_person {
                "PERSPECTIVE: 1P VIEWMODEL"
            } else {
                "PERSPECTIVE: 3P SPRINGARM (6.0m)"
            });
        }
        let target_persp = if self.first_person { 1.0 } else { 0.0 };
        self.perspective_blend +=
            (target_persp - self.perspective_blend) * (1.0 - (-12.0 * dt).exp());
        if (target_persp - self.perspective_blend).abs() < 1e-3 {
            self.perspective_blend = target_persp;
        }

        if let Some(slot) = input.select_weapon_slot {
            self.select_weapon(slot);
        } else if input.cycle_weapon_pressed {
            let next = (self.active_weapon_idx + 1) % self.weapons.len();
            self.select_weapon(next);
        }
        if input.cycle_optic_pressed {
            self.cycle_optic();
        }
        if input.cycle_melee_pressed {
            self.active_melee_idx = (self.active_melee_idx + 1) % self.melee_controllers.len();
            let kind = self.melee_controllers[self.active_melee_idx].spec.kind;
            self.set_banner(format!("MELEE: {}", melee_display_name(kind)));
        }

        if input.toggle_mount_pressed {
            if self.mounted {
                self.mounted = false;
                self.set_banner("DISMOUNTED TURRET");
            } else if self.player_pos.distance(self.mounted_gun.position) < 3.6 {
                self.mounted = true;
                self.set_banner("MOUNTED TURRET (±80° TRAVERSE, HEAT-DRIVEN)");
            } else {
                self.set_banner("MOVE CLOSER TO MOUNTED GUN TO MOUNT [X]");
            }
        }

        // 2. Mouse look clamped strictly to Voyager `-70° .. +65°`
        let sens_mult = self
            .active_optic()
            .sensitivity_multiplier(self.active_weapon().ads_alpha);
        let look_sens = 0.0022 * sens_mult;
        self.yaw_rad -= input.mouse_dx * look_sens;
        self.pitch_rad =
            (self.pitch_rad - input.mouse_dy * look_sens).clamp(PITCH_MIN_RAD, PITCH_MAX_RAD);

        // 3. Locomotion, Z/C peek lean, vault probe, `DefaultGravityZ = -18.0 m/s²`, exact mesh floor/wall collision
        let (flat_fwd, right) = self.flat_forward_right();
        let mut move_dir = Vec3::ZERO;
        if input.forward {
            move_dir += flat_fwd;
        }
        if input.backward {
            move_dir -= flat_fwd;
        }
        if input.right {
            move_dir += right;
        }
        if input.left {
            move_dir -= right;
        }
        if move_dir.length_squared() > 1e-6 {
            move_dir = move_dir.normalize();
        }

        let lean_axis = match (input.lean_left, input.lean_right) {
            (true, false) => -1.0,
            (false, true) => 1.0,
            _ => 0.0,
        };

        let vault_probe = if input.jump_pressed && self.grounded {
            self.find_vault_probe(flat_fwd)
        } else {
            None
        };

        let stance_mods = if !self.mounted {
            let dash_dir = if move_dir.length_squared() > 1e-4 {
                move_dir
            } else {
                flat_fwd
            };
            self.stance.locomotion.position = self.player_pos;
            let mods = self.stance.tick(
                dt,
                VoyagerStanceInput {
                    move_dir,
                    sprint_held: input.sprint && !input.ads_held,
                    crouch_pressed: input.crouch,
                    jump_pressed: input.jump_pressed,
                    dash_pressed: false,
                    lean_axis,
                    lean_clearance_left: self.lean_clearance(-right),
                    lean_clearance_right: self.lean_clearance(right),
                    ground_normal: Vec3::Y,
                    vault_probe,
                },
            );

            let mut next_pos = self.stance.locomotion.position;
            if matches!(
                self.stance.locomotion.mode,
                LocomotionMode::Traversing { .. }
            ) {
                self.player_pos = next_pos;
                self.player_vel.y = 0.0;
                self.grounded = true;
            } else {
                if input.jump_pressed && self.grounded && vault_probe.is_none() {
                    self.player_vel.y = 6.8;
                    self.grounded = false;
                }
                self.player_vel.y -= GRAVITY_MPS2 * dt;
                next_pos.y = self.player_pos.y + self.player_vel.y * dt;

                // Resolve walls first with step clearance, then snap/land onto real `.umap` floors & stairs
                let resolved_xz = self.resolve_arena_collisions(next_pos, dash_dir);
                let step_allow = if self.grounded {
                    STEP_UP_HEIGHT_M
                } else {
                    0.16
                };
                if let Some((ground_y, _)) = self.collider.ground_height_at(
                    resolved_xz.x,
                    resolved_xz.z,
                    self.player_pos.y + step_allow,
                    self.player_pos.y - 8.0,
                ) {
                    if resolved_xz.y <= ground_y + 0.04 && self.player_vel.y <= 0.1 {
                        next_pos = Vec3::new(resolved_xz.x, ground_y, resolved_xz.z);
                        self.player_vel.y = 0.0;
                        self.grounded = true;
                    } else {
                        next_pos = resolved_xz;
                        self.grounded = false;
                    }
                } else if resolved_xz.y <= -40.0 {
                    // Safety respawn if stepping out past map void edge
                    next_pos = Vec3::new(resolved_xz.x, 0.0, resolved_xz.z);
                    self.player_vel.y = 0.0;
                    self.grounded = true;
                } else {
                    next_pos = resolved_xz;
                    self.grounded = false;
                }

                self.player_pos = next_pos;
                self.stance.locomotion.position = next_pos;
            }

            let horiz_speed = Vec2::new(
                self.stance.locomotion.velocity.x,
                self.stance.locomotion.velocity.z,
            )
            .length();
            if self.grounded && horiz_speed > 0.25 {
                self.walk_phase += horiz_speed * dt * 2.1;
            }
            let target_move = if self.grounded {
                (horiz_speed / 5.5).clamp(0.0, 1.4)
            } else {
                0.0
            };
            self.move_speed_blend +=
                (target_move - self.move_speed_blend) * (1.0 - (-10.0 * dt).exp());
            let sprinting_now = matches!(
                self.stance.locomotion.mode,
                LocomotionMode::Grounded {
                    sprinting: true,
                    ..
                }
            ) && horiz_speed > 1.5;
            let target_sprint = if sprinting_now { 1.0 } else { 0.0 };
            self.sprint_blend += (target_sprint - self.sprint_blend) * (1.0 - (-11.0 * dt).exp());
            mods
        } else {
            self.move_speed_blend *= (1.0 - 10.0 * dt).max(0.0);
            self.sprint_blend *= (1.0 - 10.0 * dt).max(0.0);
            self.stance.modifiers()
        };

        // Pickup walk-over proximity check on `LevelWeapons` loot pedestals
        self.check_loot_proximity();

        // 4. CombatCondition
        let is_sprinting = matches!(
            self.stance.locomotion.mode,
            LocomotionMode::Grounded {
                sprinting: true,
                ..
            }
        );
        self.condition.tick(
            dt,
            VoyagerCombatConditionInput {
                breath_hold_held: input.sprint && input.ads_held,
                is_sprinting,
                optic: self.active_optic(),
                ads_alpha: self.active_weapon().ads_alpha,
                stim_active: self.gadgets.stim_buff_remaining_s > 0.0,
            },
        );

        // 5. EnergyComp 5 Abilities
        self.step_abilities(dt, input, flat_fwd, move_dir);

        // 6. StickyGrenade
        self.step_gadgets(dt, input);

        // 7. Melee
        if input.melee_pressed && !self.mounted {
            let aim = self.forward_dir();
            let eye = self.camera_pose().0;
            if let Some(swing) = self.melee_controllers[self.active_melee_idx].tick(dt, true) {
                self.melee_swing_s = 0.28;
                self.apply_melee_swing(
                    eye,
                    aim,
                    swing.damage,
                    swing.impulse_multiplier,
                    self.melee_controllers[self.active_melee_idx].spec.reach_m,
                    swing.step_name,
                );
            }
        } else {
            self.melee_controllers[self.active_melee_idx].tick(dt, false);
        }

        // 8. Firearm or MountedGun firing & reload
        if self.mounted {
            let rel_yaw_deg = (-self.yaw_rad).to_degrees().clamp(-85.0, 85.0);
            let pitch_deg = self.pitch_rad.to_degrees().clamp(-35.0, 45.0);
            let m_events = self.mounted_gun.tick(
                self.tick,
                dt,
                VoyagerMountedGunInput {
                    operator_id: Some(PLAYER_ID),
                    desired_yaw_deg: rel_yaw_deg,
                    desired_pitch_deg: pitch_deg,
                    trigger_held: input.fire_held,
                    ads_held: input.ads_held,
                },
            );
            for ev in m_events {
                if let VoyagerMountedGunEvent::Fired {
                    shot_origin,
                    shot_sequence,
                    spread_deg,
                    ..
                } = ev
                {
                    self.muzzle_flash_s = 0.06;
                    let spec = self.mounted_gun.spec.clone();
                    let spawned = self.solver.spawn_shot_projectiles(
                        &spec,
                        shot_origin,
                        shot_sequence,
                        spread_deg,
                    );
                    self.projectiles.extend(spawned);
                }
            }
        } else {
            let _ = self.mounted_gun.tick(
                self.tick,
                dt,
                VoyagerMountedGunInput {
                    operator_id: None,
                    desired_yaw_deg: self.mounted_gun.yaw_deg,
                    desired_pitch_deg: self.mounted_gun.pitch_deg,
                    trigger_held: false,
                    ads_held: false,
                },
            );
            let pre_shot_pose = self.camera_pose();
            let w_input = VoyagerWeaponInput {
                trigger_held: input.fire_held,
                ads_held: input.ads_held,
                reload_pressed: input.reload_pressed,
                cycle_fire_mode_pressed: input.cycle_fire_mode_pressed,
                stance_modifiers: stance_mods,
            };
            let w_events = self.active_weapon_mut().tick(dt, w_input);
            let arch = self.active_weapon().spec.archetype;
            let ads_now = self.active_weapon().ads_alpha > 0.25;
            for ev in w_events {
                match ev {
                    VoyagerWeaponEvent::Fired {
                        shot_sequence,
                        spread_deg,
                        ..
                    } => {
                        self.audio.play(VoyagerAudioCue::Fire(arch), 0.78);
                        let fire_slot = VoyagerMotionBank::fire_slot_for(arch, ads_now);
                        self.player_montage
                            .trigger_default(fire_slot, fire_slot.default_duration_s());
                        self.handle_weapon_fired(dt, shot_sequence, spread_deg, pre_shot_pose);
                    }
                    VoyagerWeaponEvent::ReloadStarted { tactical, .. } => {
                        self.audio.play(VoyagerAudioCue::ReloadStart(arch), 0.75);
                        let dur = match self.active_weapon().reload_state {
                            VoyagerReloadState::Reloading { duration_s, .. } => duration_s,
                            VoyagerReloadState::Idle => 1.85,
                        };
                        self.player_montage.trigger(
                            VoyagerMotionBank::reload_slot_for(arch),
                            dur,
                            0.12,
                            0.16,
                        );
                        self.set_banner(if tactical {
                            "TACTICAL (+1) RELOAD..."
                        } else {
                            "EMPTY RELOAD..."
                        });
                    }
                    VoyagerWeaponEvent::ReloadCompleted {
                        tactical,
                        mag_rounds,
                        chambered,
                        ..
                    } => {
                        self.audio.play(VoyagerAudioCue::ReloadFinish(arch), 0.72);
                        let total = mag_rounds + u16::from(chambered);
                        self.set_banner(if tactical && chambered {
                            format!("RELOADED ({mag_rounds}+1 = {total})")
                        } else {
                            format!("RELOADED ({total})")
                        });
                    }
                    VoyagerWeaponEvent::FireModeChanged { mode } => {
                        self.audio.play(VoyagerAudioCue::UiClick, 0.50);
                        self.set_banner(format!("FIRE MODE: {}", fire_mode_label(mode)));
                    }
                    VoyagerWeaponEvent::Overheated => {
                        self.set_banner("WEAPON OVERHEATED — COOLING");
                    }
                    VoyagerWeaponEvent::DryFire => {
                        self.audio.play(VoyagerAudioCue::DryFire(arch), 0.65);
                        self.set_banner("EMPTY MAGAZINE — PRESS [R] TO RELOAD");
                    }
                }
            }
        }

        // 9. Advance animations, footsteps, targets, ballistics, burn DoTs, VFX
        self.player_montage.step(dt);
        if self.grounded && !self.mounted {
            let horiz_speed = Vec2::new(
                self.stance.locomotion.velocity.x,
                self.stance.locomotion.velocity.z,
            )
            .length();
            if horiz_speed > 0.6 {
                self.footstep_accum_m += horiz_speed * dt;
                let step_stride = if self.sprint_blend > 0.45 { 1.95 } else { 1.55 };
                if self.footstep_accum_m >= step_stride {
                    self.footstep_accum_m -= step_stride;
                    self.audio.play(
                        VoyagerAudioCue::Footstep {
                            sprinting: self.sprint_blend > 0.45,
                        },
                        0.42,
                    );
                }
            } else {
                self.footstep_accum_m = 0.0;
            }
        }
        self.step_targets(dt);
        self.step_ballistics(dt);
        self.step_vfx(dt);

        input.clear_edges();
    }

    fn check_loot_proximity(&mut self) {
        if self.tick % 12 != 0 {
            return;
        }
        enum PickupAction {
            EquipWeapon(usize),
            EquipMelee(usize),
            RefillAmmo(String),
        }
        let mut action: Option<PickupAction> = None;
        let cur_reserve = self.active_weapon().reserve_ammo;
        let cur_cap = self.active_weapon().spec.magazine_capacity as u32;
        for lp in &self.loot_pickups {
            let d2 = Vec2::new(self.player_pos.x - lp.pos.x, self.player_pos.z - lp.pos.z)
                .length_squared();
            if d2 < 1.15 * 1.15 && (self.player_pos.y - lp.pos.y).abs() < 1.8 {
                if let Some(slot) = lp.weapon_slot
                    && slot != self.active_weapon_idx
                {
                    action = Some(PickupAction::EquipWeapon(slot));
                    break;
                } else if let Some(mslot) = lp.melee_slot
                    && mslot != self.active_melee_idx
                {
                    action = Some(PickupAction::EquipMelee(mslot));
                    break;
                } else if lp.is_ammo && cur_reserve < cur_cap * 4 {
                    action = Some(PickupAction::RefillAmmo(lp.label.clone()));
                    break;
                }
            }
        }
        match action {
            Some(PickupAction::EquipWeapon(slot)) => {
                self.active_weapon_idx = slot;
                self.sync_optic_idx_to_weapon();
                let name = self.active_weapon().spec.archetype.display_name();
                self.set_banner(format!("PICKED UP: {name}"));
            }
            Some(PickupAction::EquipMelee(mslot)) => {
                self.active_melee_idx = mslot;
                let mname = melee_display_name(self.melee_controllers[mslot].spec.kind);
                self.set_banner(format!("PICKED UP MELEE: {mname}"));
            }
            Some(PickupAction::RefillAmmo(label)) => {
                let w = self.active_weapon_mut();
                w.reserve_ammo = w.spec.magazine_capacity as u32 * 6;
                self.set_banner(format!("AMMO RESUPPLIED ({label})"));
            }
            None => {}
        }
    }

    fn handle_weapon_fired(
        &mut self,
        dt: f32,
        shot_sequence: u32,
        spread_deg: f32,
        pre_shot_pose: (Vec3, Quat, f32, f32),
    ) {
        self.recoil_kick_vis = 1.0;
        self.muzzle_flash_s = 0.065;
        let (eye, cam_rot, _, _) = pre_shot_pose;
        let aim_dir = (cam_rot * Vec3::NEG_Z).normalize_or(self.forward_dir());
        let muzzle = if self.first_person {
            eye + aim_dir * 0.45
        } else {
            let right = (cam_rot * Vec3::X).normalize_or(Vec3::X);
            self.player_pos + Vec3::new(0.0, 1.32, 0.0) + right * 0.24 + aim_dir * 0.75
        };

        let origin = VoyagerShotOrigin {
            shooter_id: PLAYER_ID,
            muzzle_position: muzzle,
            aim_direction: aim_dir,
            tick: self.tick,
        };
        let spec = self.active_weapon().spec.clone();
        if !matches!(
            spec.spawn_kind,
            foreplay_fps::voyager_port::VoyagerProjectileSpawnKind::Flamethrower
        ) {
            let flash_col = match spec.archetype {
                VoyagerWeaponArchetype::ElectricGun | VoyagerWeaponArchetype::PlasmaRifle => {
                    [0.30, 0.95, 1.0]
                }
                _ => [1.0, 0.78, 0.34],
            };
            self.vfx_sim
                .spawn_muzzle_flash(muzzle, aim_dir, flash_col, 0.32);
        }

        match spec.spawn_kind {
            foreplay_fps::voyager_port::VoyagerProjectileSpawnKind::ElectricBeam => {
                let mut b_targets = self.collect_single_ballistic_targets();
                let beam_rep = self.solver.fire_electric_beam_and_chain_zap(
                    self.tick,
                    origin,
                    &spec,
                    dt.max(0.055),
                    &self.obstacles,
                    &mut b_targets,
                    &self.abilities.active_barriers,
                );
                self.vfx_sim
                    .spawn_electric_arc(beam_rep.beam_start, beam_rep.beam_end, 1.0);
                if let Some(hit) = beam_rep.primary_hit {
                    self.apply_external_hit_to_target(
                        hit.target_id,
                        hit.damage,
                        hit.world_point,
                        hit.hit_zone == HitZone::Head || hit.hit_zone == HitZone::Vulnerable,
                        Vec3::ZERO,
                        "ELECTRIC BEAM",
                    );
                }
                for arc in &beam_rep.chain_arcs {
                    self.vfx_sim
                        .spawn_electric_arc(arc.from_pos, arc.to_pos, 0.75);
                    self.apply_external_hit_to_target(
                        arc.target_id,
                        arc.damage,
                        arc.to_pos,
                        false,
                        Vec3::ZERO,
                        "CHAIN ZAP",
                    );
                }
                if !beam_rep.chain_arcs.is_empty() {
                    self.set_banner(format!(
                        "ELECTRIC CHAIN ZAP ×{}",
                        beam_rep.chain_arcs.len() + 1
                    ));
                }
            }
            foreplay_fps::voyager_port::VoyagerProjectileSpawnKind::Flamethrower => {
                self.vfx_sim
                    .spawn_flamethrower_burst(muzzle, aim_dir, dt.max(0.04));
                let mut b_targets = self.collect_single_ballistic_targets();
                let cone = self.solver.step_flame_cone(
                    self.tick,
                    origin,
                    &spec,
                    dt.max(0.04),
                    &self.obstacles,
                    &mut b_targets,
                    &self.abilities.active_barriers,
                    &mut self.burns,
                );
                for hit in &cone.direct_hits {
                    self.apply_external_hit_to_target(
                        hit.target_id,
                        hit.damage,
                        hit.world_point,
                        false,
                        Vec3::ZERO,
                        "FLAME CONE",
                    );
                }
                let spawned =
                    self.solver
                        .spawn_shot_projectiles(&spec, origin, shot_sequence, spread_deg);
                self.projectiles.extend(spawned);
            }
            _ => {
                let spawned =
                    self.solver
                        .spawn_shot_projectiles(&spec, origin, shot_sequence, spread_deg);
                self.projectiles.extend(spawned);
            }
        }
    }

    fn step_abilities(&mut self, dt: f32, input: &LiveInputState, flat_fwd: Vec3, move_dir: Vec3) {
        let dash_dir = if move_dir.length_squared() > 1e-4 {
            move_dir
        } else {
            flat_fwd
        };
        let ctx = EnergyCastContext {
            caster_id: PLAYER_ID,
            team_id: 0,
            position: self.player_pos,
            forward: flat_fwd,
            dash_direction: dash_dir,
        };

        let casts = [
            (input.dash_pressed, EnergyAbilityKind::Dash),
            (input.barrier_pressed, EnergyAbilityKind::EnergyBarrier),
            (input.probe_pressed, EnergyAbilityKind::HealingProbe),
            (input.slam_pressed, EnergyAbilityKind::Slam),
            (input.turret_pressed, EnergyAbilityKind::TurretCompanion),
        ];

        for (pressed, kind) in casts {
            if !pressed {
                continue;
            }
            let mut b_targets = self.collect_single_ballistic_targets();
            match self.abilities.try_activate(kind, &ctx, &mut b_targets) {
                Ok(events) => {
                    for ev in events {
                        match ev {
                            EnergyAbilityEvent::DashTriggered {
                                direction,
                                impulse_mps,
                                ..
                            } => {
                                self.player_pos = self.resolve_arena_collisions(
                                    self.player_pos + direction * (impulse_mps * 0.16),
                                    direction,
                                );
                                self.stance.locomotion.position = self.player_pos;
                                self.vfx_sim.spawn_shockwave_ring(
                                    self.player_pos + Vec3::new(0.0, 0.9, 0.0),
                                    1.4,
                                    [0.25, 0.88, 1.0],
                                );
                                self.set_banner("ABILITY: DASH");
                            }
                            EnergyAbilityEvent::BarrierDeployed { center, .. } => {
                                self.vfx_sim
                                    .spawn_shockwave_ring(center, 1.6, [0.22, 0.86, 1.0]);
                                self.set_banner("ABILITY: ENERGY BARRIER DEPLOYED (1500 HP)");
                            }
                            EnergyAbilityEvent::HealingProbeDeployed { .. } => {
                                self.set_banner("ABILITY: HEALING PROBE DEPLOYED (+40 HP/s)");
                            }
                            EnergyAbilityEvent::SlamShockwave {
                                origin,
                                radius_m,
                                hits,
                            } => {
                                self.vfx_sim.spawn_shockwave_ring(
                                    origin + Vec3::new(0.0, 0.15, 0.0),
                                    radius_m,
                                    [0.35, 0.95, 0.72],
                                );
                                for hit in &hits {
                                    self.apply_external_hit_to_target(
                                        hit.target_id,
                                        hit.damage,
                                        origin,
                                        false,
                                        hit.impulse,
                                        "SLAM SHOCKWAVE",
                                    );
                                }
                                self.set_banner(format!(
                                    "ABILITY: SLAM SHOCKWAVE ({} HITS)",
                                    hits.len()
                                ));
                            }
                            EnergyAbilityEvent::TurretDeployed { .. } => {
                                self.set_banner("ABILITY: TURRET COMPANION DEPLOYED (15s)");
                            }
                            _ => {}
                        }
                    }
                }
                Err(err) => {
                    self.set_banner(format!("ABILITY UNAVAILABLE: {err:?}"));
                }
            }
        }

        let b_targets = self.collect_single_ballistic_targets();
        let mut allies = [VoyagerVitalActor {
            entity_id: PLAYER_ID,
            team_id: 0,
            position: self.player_pos,
            health: self.hp,
            max_health: self.max_hp,
        }];
        let step_events = self.abilities.step(
            dt,
            &mut self.projectiles,
            &b_targets,
            &mut allies,
            &mut self.solver,
        );
        self.hp = allies[0].health;
        for ev in step_events {
            match ev {
                EnergyAbilityEvent::BarrierAbsorbed(abs) => {
                    self.vfx_sim
                        .spawn_bullet_impact(abs.point, [0.22, 0.92, 1.0], false);
                }
                EnergyAbilityEvent::TurretBurstShot {
                    muzzle_position,
                    aim_direction,
                    ..
                } => {
                    self.vfx_sim.spawn_ribbon_trail(
                        muzzle_position,
                        muzzle_position + aim_direction * 4.5,
                        [0.28, 1.0, 0.62],
                        0.055,
                        0.08,
                    );
                }
                _ => {}
            }
        }
    }

    fn step_gadgets(&mut self, dt: f32, input: &LiveInputState) {
        let (eye, cam_rot, _, _) = self.camera_pose();
        let throw_dir = (cam_rot * Vec3::NEG_Z).normalize_or(self.forward_dir());
        let throw_origin = eye + throw_dir * 0.55;
        let mut b_targets = self.collect_single_ballistic_targets();
        let (g_events, blasts) = self.gadgets.tick_with_world(
            dt,
            VoyagerGadgetInput {
                select_gadget: Some(VoyagerGadgetKind::StickyGrenade),
                cycle_gadget_pressed: false,
                use_or_cook_held: input.grenade_held,
                throw_origin,
                throw_dir,
                owner_id: PLAYER_ID,
            },
            &self.obstacles,
            &mut b_targets,
        );
        for ev in g_events {
            match ev {
                VoyagerGadgetEvent::CookingStarted { fuse_s, .. } => {
                    self.set_banner(format!("COOKING STICKY GRENADE ({fuse_s:.1}s FUSE)"));
                }
                VoyagerGadgetEvent::Thrown {
                    remaining_fuse_s, ..
                } => {
                    self.set_banner(format!("STICKY GRENADE THROWN ({remaining_fuse_s:.1}s)"));
                }
                VoyagerGadgetEvent::Stuck {
                    attached_target_id, ..
                } => {
                    if attached_target_id.is_some() {
                        self.set_banner("STICKY GRENADE ATTACHED TO TARGET!");
                    } else {
                        self.set_banner("STICKY GRENADE LOCKED (0 BOUNCE)");
                    }
                }
                VoyagerGadgetEvent::Detonated {
                    position, radius_m, ..
                } => {
                    self.audio.play(VoyagerAudioCue::Explosion, 0.90);
                    self.vfx_sim.spawn_explosion(position, radius_m, false);
                }
                _ => {}
            }
        }
        for blast in blasts {
            for hit in &blast.hits {
                self.apply_external_hit_to_target(
                    hit.target_id,
                    hit.damage,
                    blast.origin,
                    true,
                    hit.impulse,
                    "STICKY GRENADE",
                );
            }
        }
    }

    fn apply_melee_swing(
        &mut self,
        origin: Vec3,
        aim_dir: Vec3,
        damage: f32,
        impulse_mult: f32,
        reach_m: f32,
        step_name: &str,
    ) {
        let mut hit_any = false;
        let reach = reach_m.max(2.2) + 0.6;
        let mut hit_indices = Vec::new();
        for (idx, t) in self.targets.iter().enumerate() {
            if !t.alive {
                continue;
            }
            let delta = t.pos - origin;
            let dist = delta.length();
            if dist <= reach + t.body_radius && delta.normalize_or(aim_dir).dot(aim_dir) > 0.35 {
                hit_indices.push((idx, t.pos));
            }
        }
        for (idx, pos) in hit_indices {
            hit_any = true;
            let tid = self.targets[idx].id;
            let impulse = aim_dir * (12_000.0 * impulse_mult);
            self.apply_external_hit_to_target(tid, damage, pos, false, impulse, step_name);
        }
        self.tracers.push(ActiveTracerVfx {
            start: origin + aim_dir * 0.5,
            end: origin + aim_dir * reach,
            color: [0.35, 1.0, 0.78],
            radius: 0.05,
            remaining_s: 0.14,
            duration_s: 0.14,
        });
        if hit_any {
            self.set_banner(format!("MELEE {step_name}: {damage:.0} DMG"));
        }
    }

    fn step_targets(&mut self, dt: f32) {
        let player_aim = self.player_pos + Vec3::new(0.0, 1.2, 0.0);
        let mut drone_shots = Vec::new();
        for t in &mut self.targets {
            t.hit_flash_s = (t.hit_flash_s - dt).max(0.0);
            if t.kind == ArenaTargetKind::NighthawkDrone && t.alive {
                t.orbit_phase = (t.orbit_phase + t.orbit_speed * dt) % TAU;
                let bob = (t.orbit_phase * 2.0).sin() * t.bob_amp;
                let orbit_pos = Vec3::new(
                    t.anchor.x + t.orbit_radius * t.orbit_phase.cos(),
                    t.anchor.y + bob,
                    t.anchor.z + t.orbit_radius * t.orbit_phase.sin(),
                );
                t.pos += t.vel * dt;
                t.vel *= (1.0 - 4.5 * dt).clamp(0.0, 1.0);
                t.pos = t.pos.lerp(orbit_pos, (3.2 * dt).min(1.0));
                t.yaw_rad = -t.orbit_phase;

                t.fire_cooldown_s -= dt;
                if t.fire_cooldown_s <= 0.0 {
                    t.fire_cooldown_s = 3.2;
                    let dir = (player_aim - t.pos).normalize_or(Vec3::Z);
                    drone_shots.push((t.id, t.pos + dir * 0.9, dir));
                }
            } else if t.alive {
                t.pos += t.vel * dt;
                t.vel *= (1.0 - 6.0 * dt).clamp(0.0, 1.0);
                t.pos = t.pos.lerp(t.anchor, (2.2 * dt).min(1.0));
            }

            if !t.alive {
                if t.kind == ArenaTargetKind::SteelPopup {
                    t.knockdown_rad = (t.knockdown_rad + 9.0 * dt).min(FRAC_PI_2);
                }
                t.respawn_s = (t.respawn_s - dt).max(0.0);
                if t.respawn_s <= 0.0 {
                    t.alive = true;
                    t.hp = t.max_hp;
                    t.pos = t.anchor;
                    t.vel = Vec3::ZERO;
                    t.knockdown_rad = 0.0;
                }
            } else if t.kind == ArenaTargetKind::SteelPopup && t.knockdown_rad > 0.0 {
                t.knockdown_rad = (t.knockdown_rad - 7.0 * dt).max(0.0);
            }
        }

        for (drone_id, origin, dir) in drone_shots {
            let pid = self.solver.next_projectile_id;
            self.solver.next_projectile_id = pid.wrapping_add(1).max(1);
            let mut p = Projectile::new(
                pid,
                ENEMY_TEAM_OWNER_BASE + drone_id,
                origin,
                dir,
                36.0,
                22.0,
                60.0,
            );
            p.gravity_scale = 0.0;
            p.drag_k = 0.0;
            p.max_lifetime = 2.6;
            self.projectiles.push(p);
        }
    }

    fn step_ballistics(&mut self, dt: f32) {
        let mut sub_targets = self.collect_sub_ballistic_targets();
        let mut radial_queue: Vec<(Vec3, f32, u64, f32, f32, f32)> = Vec::new();
        let mut hit_player = false;
        let player_center = self.player_pos + Vec3::new(0.0, 1.0, 0.0);

        let mut projs = std::mem::take(&mut self.projectiles);
        for proj in &mut projs {
            if !proj.alive {
                continue;
            }
            let prev = proj.position;
            let outcome = self.solver.step_voyager_projectile(
                self.tick,
                proj,
                dt,
                &self.obstacles,
                &mut sub_targets,
                &mut self.abilities.active_barriers,
                Some(&mut self.burns),
            );

            // Check triangle world wall hit if projectile didn't already detonate on a target
            let meta = VoyagerBallisticSolver::projectile_meta_of(proj);
            let seg = proj.position - prev;
            let seg_len = seg.length();
            if proj.alive && seg_len > 1e-4 {
                if let Some((hit_d, _)) = self.collider.raycast(prev, seg / seg_len, seg_len) {
                    let hit_pt = prev + (seg / seg_len) * hit_d;
                    proj.position = hit_pt;
                    proj.alive = false;
                    if let Some(m) = meta
                        && m.splash_radius_m > 0.0
                    {
                        radial_queue.push((
                            hit_pt,
                            m.splash_radius_m,
                            proj.owner_id,
                            proj.base_damage,
                            m.radial_force_radius_m,
                            m.radial_impulse,
                        ));
                    } else {
                        self.vfx_sim
                            .spawn_bullet_impact(hit_pt, [0.95, 0.78, 0.35], true);
                    }
                }
            }

            if proj.owner_id >= ENEMY_TEAM_OWNER_BASE && proj.alive {
                if (proj.position - player_center).length() < 0.75 {
                    proj.alive = false;
                    self.hp = (self.hp - proj.current_base_damage()).max(0.0);
                    self.condition
                        .apply_hit_flinch(proj.current_base_damage(), Vec2::new(0.3, 1.0));
                    self.condition.apply_suppression(0.35);
                    hit_player = true;
                    if self.hp <= 0.0 {
                        self.hp = self.max_hp;
                        self.set_banner("SHIELD REBOOTED (FULL VITALS RESTORED)");
                    }
                } else if (proj.position - player_center).length() < 3.0 {
                    self.condition.apply_suppression(0.12 * dt * 10.0);
                }
            }

            let is_flame = meta.is_some_and(|m| m.damage_kind == VoyagerDamageKind::Flame);
            let is_plasma = meta.is_some_and(|m| m.damage_kind == VoyagerDamageKind::Plasma);
            let is_rocket = meta.is_some_and(|m| m.splash_radius_m > 0.0);
            if !is_flame && (proj.position - prev).length_squared() > 1e-5 {
                let color = if proj.owner_id >= ENEMY_TEAM_OWNER_BASE {
                    [1.0, 0.25, 0.22]
                } else if is_plasma {
                    [0.32, 0.94, 1.0]
                } else if is_rocket {
                    [1.0, 0.75, 0.22]
                } else {
                    [1.0, 0.88, 0.42]
                };
                let width = if is_rocket { 0.12 } else { 0.048 };
                self.vfx_sim
                    .spawn_ribbon_trail(prev, proj.position, color, width, 0.075);
            }

            for abs in &outcome.barrier_absorptions {
                self.vfx_sim
                    .spawn_bullet_impact(abs.point, [0.22, 0.92, 1.0], false);
            }

            if outcome.radial_blasts.is_empty() {
                for hit in &outcome.hit_confirmations {
                    let is_crit = hit.hit_zone.is_critical();
                    let target_id = hit.target_id / 2;
                    let tag = if hit.hit_zone == HitZone::Vulnerable
                        && meta
                            .is_some_and(|m| m.archetype == VoyagerWeaponArchetype::HeavyMachineGun)
                    {
                        "HMG 20x ARMOR CRIT"
                    } else if is_crit {
                        "CRITICAL"
                    } else {
                        "HIT"
                    };
                    self.apply_external_hit_to_target(
                        target_id,
                        hit.damage,
                        hit.world_point,
                        is_crit,
                        Vec3::ZERO,
                        tag,
                    );
                }
            }

            for blast in &outcome.radial_blasts {
                radial_queue.push((
                    blast.origin,
                    blast.damage_radius_m,
                    proj.owner_id,
                    meta.map_or(333.0, |_| proj.base_damage),
                    blast.force_radius_m,
                    meta.map_or(70_000.0, |m| m.radial_impulse),
                ));
            }
        }
        projs.retain(|p| p.alive && p.position.y > -30.0);
        self.projectiles = projs;

        if hit_player {
            self.vfx_sim
                .spawn_bullet_impact(player_center, [1.0, 0.25, 0.20], false);
        }

        for (origin, dmg_r, owner, base_dmg, force_r, impulse_str) in radial_queue {
            self.audio.play(VoyagerAudioCue::Explosion, 0.90);
            self.vfx_sim.spawn_explosion(origin, dmg_r, false);
            let mut single_targets = self.collect_single_ballistic_targets();
            let report = resolve_radial_blast(
                VoyagerRadialBlastSpec {
                    damage_kind: VoyagerDamageKind::Radial,
                    base_damage: base_dmg,
                    inner_radius_m: 1.5,
                    damage_radius_m: dmg_r,
                    force_radius_m: force_r,
                    impulse_strength: impulse_str,
                    upward_impulse: 4_500.0,
                },
                origin,
                Some(owner),
                &mut single_targets,
            );
            for h in &report.hits {
                self.apply_external_hit_to_target(
                    h.target_id,
                    h.damage,
                    origin,
                    true,
                    h.impulse,
                    "LAUNCHER SPLASH",
                );
            }
        }

        let mut single_targets = self.collect_single_ballistic_targets();
        let burn_ticks =
            VoyagerBallisticSolver::step_burn_dots(dt, &mut self.burns, &mut single_targets);
        for bt in burn_ticks {
            if let Some(t) = self
                .targets
                .iter_mut()
                .find(|x| x.id == bt.target_id && x.alive)
            {
                t.hp = (t.hp - bt.damage).max(0.0);
                t.hit_flash_s = t.hit_flash_s.max(0.08);
                if t.hp <= 0.0 {
                    let pos = t.pos;
                    let kind = t.kind;
                    t.alive = false;
                    t.respawn_s = t.respawn_delay();
                    self.record_takedown(kind, pos, false, "BURN DOT");
                }
            }
        }
    }

    fn apply_external_hit_to_target(
        &mut self,
        target_id: u64,
        damage: f32,
        impact_pos: Vec3,
        is_crit: bool,
        impulse: Vec3,
        source_tag: &str,
    ) {
        let mut barrel_blast: Option<(VoyagerBarrelKind, Vec3)> = None;
        let mut killed_kind: Option<(ArenaTargetKind, Vec3)> = None;
        let mut target_label = String::new();

        if let Some(t) = self
            .targets
            .iter_mut()
            .find(|x| x.id == target_id && x.alive)
        {
            target_label = t.label.clone();
            t.hp = (t.hp - damage).max(0.0);
            t.hit_flash_s = 0.22;
            if impulse.length_squared() > 1.0 {
                t.vel += (impulse * 0.00028).clamp_length_max(22.0);
            }
            if damage > 0.0 {
                self.hits = self.hits.saturating_add(1);
                if is_crit {
                    self.headshots = self.headshots.saturating_add(1);
                }
            }
            if t.hp <= 0.0 {
                t.alive = false;
                t.respawn_s = t.respawn_delay();
                killed_kind = Some((t.kind, t.pos));
                if t.kind == ArenaTargetKind::ExplosiveBarrel {
                    barrel_blast = Some((VoyagerBarrelKind::Explosive, t.pos));
                } else if t.kind == ArenaTargetKind::PlasmaBarrel {
                    barrel_blast = Some((VoyagerBarrelKind::Plasma, t.pos));
                }
            }
        }

        if damage > 0.0 {
            if let Some((bkind, bpos)) = barrel_blast {
                self.audio.play(VoyagerAudioCue::Explosion, 0.85);
                self.vfx_sim
                    .spawn_explosion(bpos, 5.5, matches!(bkind, VoyagerBarrelKind::Plasma));
            } else if source_tag.contains("METAL") || source_tag.contains("ROBOT") {
                self.audio.play(VoyagerAudioCue::ImpactMetal, 0.58);
            } else {
                self.audio.play(VoyagerAudioCue::ImpactFlesh, 0.55);
            }
            if let Some((ArenaTargetKind::DestructibleCrate, kpos)) = killed_kind {
                self.vfx_sim.spawn_destructible_smoke(kpos);
            }
            self.hitmarker = Some(HitmarkerState {
                remaining_s: 0.20,
                is_crit,
                is_kill: killed_kind.is_some(),
            });
            let imp_col = if is_crit {
                [1.0, 0.34, 0.16]
            } else {
                [1.0, 0.85, 0.35]
            };
            self.vfx_sim.spawn_bullet_impact(
                impact_pos,
                imp_col,
                source_tag.contains("METAL") || source_tag.contains("ROBOT"),
            );
            if is_crit && damage >= 180.0 {
                self.set_banner(format!("{source_tag} · {target_label}: {damage:.0} DMG!"));
            }
        }

        if let Some((kind, pos)) = killed_kind {
            self.record_takedown(kind, pos, is_crit, source_tag);
        }

        if let Some((b_kind, b_pos)) = barrel_blast {
            let spec = b_kind.blast_spec();
            let mut single_targets = self.collect_single_ballistic_targets();
            let rep = resolve_radial_blast(spec, b_pos, None, &mut single_targets);
            for h in &rep.hits {
                self.apply_external_hit_to_target(
                    h.target_id,
                    h.damage,
                    b_pos,
                    true,
                    h.impulse,
                    "BARREL BLAST",
                );
            }
        }
    }

    fn record_takedown(
        &mut self,
        kind: ArenaTargetKind,
        pos: Vec3,
        is_crit: bool,
        source_tag: &str,
    ) {
        self.takedowns = self.takedowns.saturating_add(1);
        self.killstreak = self.killstreak.saturating_add(1);
        self.streak_timer_s = 8.0;
        self.score = self.score.saturating_add(if is_crit { 150 } else { 100 });
        if kind == ArenaTargetKind::NighthawkDrone {
            self.audio.play(VoyagerAudioCue::Explosion, 0.80);
            self.vfx_sim.spawn_explosion(pos, 2.3, false);
        }
        if self.killstreak >= 3 {
            self.set_banner(format!("KILLSTREAK ×{} ({source_tag})", self.killstreak));
        }
    }

    fn step_vfx(&mut self, dt: f32) {
        for tr in &mut self.tracers {
            tr.remaining_s = (tr.remaining_s - dt).max(0.0);
        }
        self.tracers.retain(|t| t.remaining_s > 0.0);

        for b in &mut self.bursts {
            b.remaining_s = (b.remaining_s - dt).max(0.0);
        }
        self.bursts.retain(|b| b.remaining_s > 0.0);

        for burn in &self.burns {
            if let Some(t) = self
                .targets
                .iter()
                .find(|x| x.id == burn.target_id && x.alive)
            {
                self.vfx_sim.spawn_char_burn(t.pos, dt);
            }
        }
        let collider = &self.collider;
        self.vfx_sim
            .step(dt, |o, d, dist| collider.raycast(o, d, dist));
    }

    fn collect_sub_ballistic_targets(&self) -> Vec<BallisticTarget> {
        let mut out = Vec::with_capacity(self.targets.len() * 2);
        for t in &self.targets {
            if !t.alive {
                continue;
            }
            let (head_zone, body_zone, surface) = match t.kind {
                ArenaTargetKind::SteelPopup => {
                    (HitZone::Head, HitZone::Torso, SurfaceMaterial::Metal)
                }
                ArenaTargetKind::ArmoredHeavy => (
                    HitZone::Vulnerable,
                    HitZone::Vulnerable,
                    SurfaceMaterial::Metal,
                ),
                ArenaTargetKind::NighthawkDrone => {
                    (HitZone::Vulnerable, HitZone::Torso, SurfaceMaterial::Metal)
                }
                ArenaTargetKind::SpiderEnemy | ArenaTargetKind::SpiderBoss => {
                    (HitZone::Vulnerable, HitZone::Torso, SurfaceMaterial::Flesh)
                }
                ArenaTargetKind::TrooperEnemy => {
                    (HitZone::Head, HitZone::Torso, SurfaceMaterial::Flesh)
                }
                ArenaTargetKind::DestructibleCrate => {
                    (HitZone::Torso, HitZone::Torso, SurfaceMaterial::Wood)
                }
                ArenaTargetKind::ExplosiveBarrel | ArenaTargetKind::PlasmaBarrel => {
                    (HitZone::Vulnerable, HitZone::Torso, SurfaceMaterial::Metal)
                }
            };
            out.push(BallisticTarget {
                entity_id: t.id * 2,
                center: t.head_pos(),
                radius: t.head_radius,
                hit_zone: head_zone,
                surface,
                health: t.hp,
            });
            out.push(BallisticTarget {
                entity_id: t.id * 2 + 1,
                center: t.pos,
                radius: t.body_radius,
                hit_zone: body_zone,
                surface,
                health: t.hp,
            });
        }
        out
    }

    fn collect_single_ballistic_targets(&self) -> Vec<BallisticTarget> {
        self.targets
            .iter()
            .filter(|t| t.alive)
            .map(|t| BallisticTarget {
                entity_id: t.id,
                center: t.pos,
                radius: t.body_radius,
                hit_zone: if matches!(
                    t.kind,
                    ArenaTargetKind::ArmoredHeavy | ArenaTargetKind::NighthawkDrone
                ) {
                    HitZone::Vulnerable
                } else {
                    HitZone::Torso
                },
                surface: SurfaceMaterial::Metal,
                health: t.hp,
            })
            .collect()
    }

    fn lean_clearance(&self, dir: Vec3) -> f32 {
        let eye = self.player_pos + Vec3::new(0.0, 1.35, 0.0);
        if self.collider.raycast(eye, dir, 0.65).is_some() {
            0.25
        } else {
            1.0
        }
    }

    fn find_vault_probe(&self, fwd: Vec3) -> Option<TraversalProbe> {
        let waist = self.player_pos + Vec3::new(0.0, 0.55, 0.0);
        let head = self.player_pos + Vec3::new(0.0, 1.55, 0.0);
        if let Some((hit_d, _)) = self.collider.raycast(waist, fwd, 1.25)
            && self.collider.raycast(head, fwd, 1.35).is_none()
        {
            let ahead = self.player_pos + fwd * (hit_d + 0.65);
            if let Some((top_y, _)) = self.collider.ground_height_at(
                ahead.x,
                ahead.z,
                self.player_pos.y + 1.8,
                self.player_pos.y + 0.4,
            ) {
                let h = top_y - self.player_pos.y;
                if (0.40..=1.75).contains(&h) {
                    return Some(TraversalProbe {
                        obstacle_height: h,
                        obstacle_depth: 0.75,
                        target_ledge_pos: Vec3::new(ahead.x, top_y, ahead.z),
                        has_top_clearance: true,
                    });
                }
            }
        }
        None
    }

    fn resolve_arena_collisions(&self, pos: Vec3, _move_dir: Vec3) -> Vec3 {
        let step_up = if self.grounded {
            STEP_UP_HEIGHT_M
        } else {
            0.16
        };
        self.collider
            .resolve_capsule_walls(pos, PLAYER_RADIUS_M, PLAYER_HEIGHT_M, step_up)
    }
}

fn quat_from_json(q: &[f32; 4]) -> Quat {
    let raw = Quat::from_xyzw(q[0], q[1], q[2], q[3]);
    if raw.is_finite() && raw.length_squared() > 1e-8 {
        raw.normalize()
    } else {
        Quat::IDENTITY
    }
}

fn resolve_world_part_mesh_id(p: &WorldPartJson) -> Option<u32> {
    if let Some(mid) = p.mesh_id
        && mid != 0
        && p.mesh_file.is_some()
    {
        return Some(mid);
    }
    let src = p.mesh_source.as_deref().unwrap_or("").to_ascii_lowercase();
    if src.contains("sm_cube_02") {
        Some(MESH_VREDITOR_CUBE_02_ID)
    } else if src.contains("sm_cube_03") {
        Some(MESH_VREDITOR_CUBE_03_ID)
    } else if src.contains("/basicshapes/cube") {
        Some(SYNTH_ENGINE_CUBE_ID)
    } else if src.contains("/basicshapes/plane") {
        Some(SYNTH_ENGINE_PLANE_ID)
    } else if src.contains("/basicshapes/cylinder") {
        Some(SYNTH_ENGINE_CYLINDER_ID)
    } else if src.contains("sm_template_map_floor") {
        Some(SYNTH_TEMPLATE_FLOOR_ID)
    } else {
        None
    }
}

fn match_weapon_slot_from_class(weapon_cls: &str, loot_cls: &str) -> Option<usize> {
    let key = if !weapon_cls.is_empty() {
        weapon_cls
    } else {
        loot_cls
    }
    .to_ascii_lowercase();
    if key.contains("assaultrifle") {
        Some(0)
    } else if key.contains("blastpistol") {
        Some(1)
    } else if key.contains("electricgun") {
        Some(2)
    } else if key.contains("flamethrower") {
        Some(3)
    } else if key.contains("heavymachinegun") {
        Some(4)
    } else if key.contains("launcher") {
        Some(5)
    } else if key.contains("shotgun") {
        Some(6)
    } else if key.contains("plasmarifle") {
        Some(7)
    } else if key.contains("sniperrifle") {
        Some(8)
    } else {
        None
    }
}

fn match_melee_slot_from_class(loot_cls: &str) -> Option<usize> {
    let key = loot_cls.to_ascii_lowercase();
    if key.contains("herosword") {
        Some(0)
    } else if key.contains("cyberbladegreen") {
        Some(1)
    } else if key.contains("cyberbladered") {
        Some(2)
    } else if key.contains("glimmer") {
        Some(3)
    } else if key.contains("iceaxe") {
        Some(5)
    } else if key.contains("machette") {
        Some(6)
    } else {
        None
    }
}

// ============================================================================
// 4. `wgpu 30` HDR Metal + Sky + Shadow + `.fpm`/`.fpa` GPU Skinning + AgX Renderer
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PropVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    color_rough: [f32; 4],
    metal_emissive: [f32; 4],
    tangent: [f32; 4],
}

impl PropVertex {
    const ATTRIBS: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x2,
        3 => Float32x4,
        4 => Float32x4,
        5 => Float32x4,
    ];

    const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &Self::ATTRIBS,
    };

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn new(
        pos: Vec3,
        normal: Vec3,
        uv: [f32; 2],
        color: [f32; 3],
        roughness: f32,
        metallic: f32,
        emissive: f32,
        mat_kind: f32,
        alpha: f32,
    ) -> Self {
        Self::with_tangent(
            pos,
            normal,
            uv,
            color,
            roughness,
            metallic,
            emissive,
            mat_kind,
            alpha,
            [1.0, 0.0, 0.0, 1.0],
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn with_tangent(
        pos: Vec3,
        normal: Vec3,
        uv: [f32; 2],
        color: [f32; 3],
        roughness: f32,
        metallic: f32,
        emissive: f32,
        mat_kind: f32,
        alpha: f32,
        tangent: [f32; 4],
    ) -> Self {
        let n = normal.try_normalize().unwrap_or(Vec3::Y);
        Self {
            pos: pos.to_array(),
            normal: n.to_array(),
            uv,
            color_rough: [
                color[0].max(0.0),
                color[1].max(0.0),
                color[2].max(0.0),
                roughness.clamp(0.04, 1.0),
            ],
            metal_emissive: [
                metallic.clamp(0.0, 1.0),
                emissive.max(0.0),
                mat_kind,
                alpha.clamp(0.0, 1.0),
            ],
            tangent,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SkinnedPropVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    color_rough: [f32; 4],
    metal_emissive: [f32; 4],
    joints0: [u32; 4],
    joints1: [u32; 4],
    joints2: [u32; 4],
    tangent: [f32; 4],
}

impl SkinnedPropVertex {
    const ATTRIBS: [wgpu::VertexAttribute; 9] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x2,
        3 => Float32x4,
        4 => Float32x4,
        5 => Uint32x4,
        6 => Uint32x4,
        7 => Uint32x4,
        8 => Float32x4,
    ];

    const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &Self::ATTRIBS,
    };
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct LocalLightGpu {
    pos_rad: [f32; 4],
    col_int: [f32; 4],
    dir_spot: [f32; 4],
    cone_falloff: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct MaterialUniforms {
    base_color: [f32; 4],
    emissive: [f32; 4],
    params: [f32; 4], // [normal_scale, alpha_cutoff, flags_f32, opacity_mult]
}

const MAT_FLAG_WORLD_GRID: u32 = 1;
const MAT_FLAG_UNLIT: u32 = 2;
const MAT_FLAG_MASKED: u32 = 4;
const MAT_FLAG_TRANSLUCENT: u32 = 8;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct FrameUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    eye_time: [f32; 4],
    sun_dir_shadow: [f32; 4],
    sun_rgb_fog: [f32; 4],
    sky_fog_meta: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CookedInstUniform {
    model: [[f32; 4]; 4],
    tint_meta: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BonePaletteUniform {
    mats: [[[f32; 4]; 4]; MAX_BONES],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct GradeUniforms {
    params0: [f32; 4],
    params1: [f32; 4],
}

const VOYAGER_WORLD_WGSL: &str = r#"
const PI: f32 = 3.14159265359;

struct LocalLight {
    pos_rad: vec4f,
    col_int: vec4f,
    dir_spot: vec4f,
    cone_falloff: vec4f,
}

struct FrameUniforms {
    view_proj: mat4x4f,
    inv_view_proj: mat4x4f,
    light_view_proj: mat4x4f,
    eye_time: vec4f,
    sun_dir_shadow: vec4f,
    sun_rgb_fog: vec4f,
    sky_fog_meta: vec4f,
}

struct CookedInstUniform {
    model: mat4x4f,
    tint_meta: vec4f,
}

struct BonePalette {
    mats: array<mat4x4f, 256>,
}

struct MaterialUniforms {
    base_color: vec4f,
    emissive: vec4f,
    params: vec4f,
}

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var shadow_tex: texture_depth_2d;
@group(0) @binding(2) var shadow_samp: sampler_comparison;
@group(0) @binding(3) var<storage, read> local_lights: array<LocalLight>;

@group(1) @binding(0) var<uniform> inst: CookedInstUniform;
@group(2) @binding(0) var albedo_tex: texture_2d<f32>;
@group(2) @binding(1) var normal_tex: texture_2d<f32>;
@group(2) @binding(2) var orm_tex: texture_2d<f32>;
@group(2) @binding(3) var emissive_tex: texture_2d<f32>;
@group(2) @binding(4) var mat_samp: sampler;
@group(2) @binding(5) var<uniform> mat_u: MaterialUniforms;
@group(3) @binding(0) var<uniform> bone_palette: BonePalette;

struct VertexIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) color_rough: vec4f,
    @location(4) metal_emissive: vec4f,
    @location(5) tangent: vec4f,
}

struct SkinnedVertexIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) color_rough: vec4f,
    @location(4) metal_emissive: vec4f,
    @location(5) joints0: vec4u,
    @location(6) joints1: vec4u,
    @location(7) joints2: vec4u,
    @location(8) tangent: vec4f,
}

struct VertexOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) world_pos: vec3f,
    @location(1) world_normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) color_rough: vec4f,
    @location(4) metal_emissive: vec4f,
    @location(5) shadow_pos: vec4f,
    @location(6) world_tangent: vec4f,
}

struct SkyOut {
    @builtin(position) clip_pos: vec4f,
    @location(0) ndc: vec2f,
}

fn safe_norm(v: vec3f, fb: vec3f) -> vec3f {
    let l2 = dot(v, v);
    if (l2 > 1e-8) { return v * inverseSqrt(l2); }
    return fb;
}

fn hash21(p: vec2f) -> f32 {
    var p3 = fract(vec3f(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn vnoise2(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let w = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2f(1.0, 0.0)), w.x),
        mix(hash21(i + vec2f(0.0, 1.0)), hash21(i + vec2f(1.0, 1.0)), w.x),
        w.y
    );
}

fn accumulate_skin(j0: vec4u, j1: vec4u, j2: vec4u) -> mat4x4f {
    var m = mat4x4f(vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0));
    var wsum = 0.0;
    let inv65535 = 1.0 / 65535.0;
    for (var g = 0u; g < 3u; g = g + 1u) {
        var pack = j0;
        if (g == 1u) { pack = j1; }
        else if (g == 2u) { pack = j2; }
        for (var k = 0u; k < 4u; k = k + 1u) {
            var p = pack.x;
            if (k == 1u) { p = pack.y; }
            else if (k == 2u) { p = pack.z; }
            else if (k == 3u) { p = pack.w; }
            let w = f32(p & 0xffffu) * inv65535;
            if (w > 0.0001) {
                let idx = min(p >> 16u, 255u);
                m += bone_palette.mats[idx] * w;
                wsum += w;
            }
        }
    }
    if (wsum < 0.001) {
        return mat4x4f(
            vec4f(1.0, 0.0, 0.0, 0.0),
            vec4f(0.0, 1.0, 0.0, 0.0),
            vec4f(0.0, 0.0, 1.0, 0.0),
            vec4f(0.0, 0.0, 0.0, 1.0)
        );
    }
    return m;
}

@vertex
fn vs_sky(@builtin(vertex_index) idx: u32) -> SkyOut {
    let uv = vec2f(f32((idx << 1u) & 2u), f32(idx & 2u));
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return SkyOut(vec4f(ndc, 0.99999, 1.0), ndc);
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4f {
    let far_clip = u.inv_view_proj * vec4f(in.ndc, 1.0, 1.0);
    let far_world = far_clip.xyz / max(abs(far_clip.w), 1e-5) * sign(far_clip.w);
    let dir = normalize(far_world - u.eye_time.xyz);
    let sun_dir = safe_norm(u.sun_dir_shadow.xyz, vec3f(0.4, 0.7, 0.5));
    let elev = clamp(dir.y, -0.2, 1.0);
    let zenith = u.sky_fog_meta.rgb * vec3f(0.24, 0.30, 0.38);
    let horizon = u.sky_fog_meta.rgb * vec3f(0.82, 0.80, 0.72);
    var sky = mix(horizon, zenith, smoothstep(0.0, 0.65, max(elev, 0.0)));
    let sun_dot = max(dot(dir, sun_dir), 0.0);
    sky += u.sun_rgb_fog.rgb * (pow(sun_dot, 8.0) * 0.14 + pow(sun_dot, 360.0) * 1.5);
    if (elev < 0.0) {
        sky = mix(sky, vec3f(0.05, 0.07, 0.10), clamp(-elev * 4.5, 0.0, 1.0));
    }
    return vec4f(max(sky, vec3f(0.0)), 1.0);
}

@vertex
fn vs_shadow(in: VertexIn) -> @builtin(position) vec4f {
    return u.light_view_proj * vec4f(in.pos, 1.0);
}

@vertex
fn vs_shadow_cooked(in: VertexIn) -> @builtin(position) vec4f {
    let wp = (inst.model * vec4f(in.pos, 1.0)).xyz;
    return u.light_view_proj * vec4f(wp, 1.0);
}

@vertex
fn vs_shadow_skinned(in: SkinnedVertexIn) -> @builtin(position) vec4f {
    let sm = accumulate_skin(in.joints0, in.joints1, in.joints2);
    let lp = (sm * vec4f(in.pos, 1.0)).xyz;
    let wp = (inst.model * vec4f(lp, 1.0)).xyz;
    return u.light_view_proj * vec4f(wp, 1.0);
}

@vertex
fn vs_opaque(in: VertexIn) -> VertexOut {
    let n = safe_norm(in.normal, vec3f(0.0, 1.0, 0.0));
    let t = safe_norm(in.tangent.xyz, vec3f(1.0, 0.0, 0.0));
    return VertexOut(
        u.view_proj * vec4f(in.pos, 1.0),
        in.pos,
        n,
        in.uv,
        in.color_rough,
        in.metal_emissive,
        u.light_view_proj * vec4f(in.pos, 1.0),
        vec4f(t, in.tangent.w),
    );
}

@vertex
fn vs_cooked(in: VertexIn) -> VertexOut {
    let wp = (inst.model * vec4f(in.pos, 1.0)).xyz;
    let m3 = mat3x3f(inst.model[0].xyz, inst.model[1].xyz, inst.model[2].xyz);
    let det_sign = select(1.0, -1.0, determinant(m3) < 0.0);
    let n = safe_norm((inst.model * vec4f(in.normal, 0.0)).xyz, vec3f(0.0, 1.0, 0.0));
    let t = safe_norm((inst.model * vec4f(in.tangent.xyz, 0.0)).xyz, vec3f(1.0, 0.0, 0.0));
    let tint = select(in.color_rough.rgb * inst.tint_meta.rgb, in.color_rough.rgb, inst.tint_meta.x < 0.0);
    let mkind = select(in.metal_emissive.z, inst.tint_meta.w, inst.tint_meta.w >= 0.0);
    return VertexOut(
        u.view_proj * vec4f(wp, 1.0),
        wp,
        n,
        in.uv,
        vec4f(tint, in.color_rough.w),
        vec4f(in.metal_emissive.xy, mkind, in.metal_emissive.w),
        u.light_view_proj * vec4f(wp, 1.0),
        vec4f(t, in.tangent.w * det_sign),
    );
}

@vertex
fn vs_skinned(in: SkinnedVertexIn) -> VertexOut {
    let sm = accumulate_skin(in.joints0, in.joints1, in.joints2);
    let lp = (sm * vec4f(in.pos, 1.0)).xyz;
    let ln = (sm * vec4f(in.normal, 0.0)).xyz;
    let lt = (sm * vec4f(in.tangent.xyz, 0.0)).xyz;
    let wp = (inst.model * vec4f(lp, 1.0)).xyz;
    let m3 = mat3x3f(inst.model[0].xyz, inst.model[1].xyz, inst.model[2].xyz);
    let det_sign = select(1.0, -1.0, determinant(m3) < 0.0);
    let n = safe_norm((inst.model * vec4f(ln, 0.0)).xyz, vec3f(0.0, 1.0, 0.0));
    let t = safe_norm((inst.model * vec4f(lt, 0.0)).xyz, vec3f(1.0, 0.0, 0.0));
    let tint = select(in.color_rough.rgb * inst.tint_meta.rgb, in.color_rough.rgb, inst.tint_meta.x < 0.0);
    let mkind = select(in.metal_emissive.z, inst.tint_meta.w, inst.tint_meta.w >= 0.0);
    return VertexOut(
        u.view_proj * vec4f(wp, 1.0),
        wp,
        n,
        in.uv,
        vec4f(tint, in.color_rough.w),
        vec4f(in.metal_emissive.xy, mkind, in.metal_emissive.w),
        u.light_view_proj * vec4f(wp, 1.0),
        vec4f(t, in.tangent.w * det_sign),
    );
}

fn sample_shadow(shadow_pos: vec4f, ndotl: f32) -> f32 {
    let proj = shadow_pos.xyz / max(shadow_pos.w, 1e-5);
    let uv = vec2f(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    let depth = proj.z;
    if (abs(proj.x) > 0.99 || abs(proj.y) > 0.99 || depth <= 0.0 || depth >= 1.0) {
        return 1.0;
    }
    let bias = mix(0.0018, 0.0005, clamp(ndotl, 0.0, 1.0));
    let texel = u.sun_dir_shadow.w;
    var acc = 0.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            acc += textureSampleCompareLevel(shadow_tex, shadow_samp, uv + vec2f(f32(dx), f32(dy)) * texel, depth - bias);
        }
    }
    return mix(0.32, 1.0, acc / 9.0);
}

fn d_ggx(ndoth: f32, rough: f32) -> f32 {
    let a = rough * rough;
    let a2 = a * a;
    let d = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-5);
}

fn v_smith(ndotv: f32, ndotl: f32, rough: f32) -> f32 {
    let a = rough * rough;
    let a2 = a * a;
    let gv = ndotl * sqrt(ndotv * ndotv * (1.0 - a2) + a2);
    let gl = ndotv * sqrt(ndotl * ndotl * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-5);
}

fn f_schlick(vdh: f32, f0: vec3f) -> vec3f {
    return f0 + (vec3f(1.0) - f0) * pow(clamp(1.0 - vdh, 0.0, 1.0), 5.0);
}

fn eval_pbr_lighting(
    P: vec3f,
    N: vec3f,
    shadow_pos: vec4f,
    albedo: vec3f,
    rough: f32,
    metal: f32,
    ao: f32,
    emissive_rgb: vec3f,
    alpha: f32,
    is_viewmodel: bool,
) -> vec4f {
    let V = safe_norm(u.eye_time.xyz - P, vec3f(0.0, 0.0, 1.0));
    let L = safe_norm(u.sun_dir_shadow.xyz, vec3f(0.4, 0.8, 0.4));
    let H = safe_norm(L + V, N);
    let ndotv = max(dot(N, V), 1e-4);
    let ndotl = max(dot(N, L), 0.0);
    let ndoth = max(dot(N, H), 0.0);
    let vdoth = max(dot(V, H), 0.0);

    let f0 = mix(vec3f(0.04), max(albedo, vec3f(0.03)), metal);
    let D = d_ggx(ndoth, rough);
    let Vis = v_smith(ndotv, max(ndotl, 1e-4), rough);
    let F = f_schlick(vdoth, f0);
    let spec = (D * Vis) * F;
    let kd = (vec3f(1.0) - F) * (1.0 - metal);
    var shadow = sample_shadow(shadow_pos, ndotl);
    if (is_viewmodel) {
        shadow = mix(0.62, 1.0, shadow);
    }

    var color = (kd * albedo * (1.0 / PI) + spec) * u.sun_rgb_fog.rgb * ndotl * shadow;

    // Evaluate nearest contributing `.umap` point & spot lights (up to 32 per fragment)
    let nlights = u32(clamp(u.sky_fog_meta.w, 0.0, 64.0));
    var lit_count: u32 = 0u;
    for (var li: u32 = 0u; li < nlights; li = li + 1u) {
        let light = local_lights[li];
        let rad = max(light.pos_rad.w, 0.5);
        let lvec = light.pos_rad.xyz - P;
        let d2 = dot(lvec, lvec);
        if (d2 >= rad * rad) {
            continue;
        }
        let d = sqrt(max(d2, 1e-6));
        let ld = lvec / d;
        var atten = 1.0;
        if (light.cone_falloff.z > 0.5) {
            let r_frac2 = d2 / (rad * rad);
            let win = clamp(1.0 - r_frac2 * r_frac2, 0.0, 1.0);
            atten = (win * win) / (d2 + 1.0);
        } else {
            atten = pow(clamp(1.0 - d / rad, 0.0, 1.0), 1.6) / (1.0 + 0.04 * d);
        }
        var spot_tint = vec3f(1.0);
        if (light.dir_spot.w > 0.5) {
            let cos_theta = dot(-ld, normalize(light.dir_spot.xyz));
            if (light.cone_falloff.w > 0.5) {
                // Tartarus horror-lights / optics.js BEAM reflector profile
                let r = sqrt(clamp((1.0 - cos_theta) / max(1.0 - light.cone_falloff.y, 1e-4), 0.0, 1.0));
                let core = exp(-(r / 0.20) * (r / 0.20)) * 0.35;
                let disc = 1.0 - smoothstep(0.48, 0.64, r);
                let rim_d = (r - 0.52) / 0.07;
                let rim = exp(-(rim_d * rim_d)) * 0.12;
                let rings = 1.0 + sin(r * 31.0) * 0.05 * disc;
                let beam_shape = ((1.0 + core) * disc + rim + 0.07 * (1.0 - disc)) * rings;
                let cone_cut = smoothstep(light.cone_falloff.y, light.cone_falloff.y + 0.05, cos_theta);
                atten *= beam_shape * cone_cut;
                spot_tint = mix(vec3f(1.0), vec3f(1.0, 0.86, 0.68), smoothstep(0.336, 0.72, r));
            } else {
                atten *= smoothstep(light.cone_falloff.y, light.cone_falloff.x, cos_theta);
            }
        }
        if (atten <= 0.0005) {
            continue;
        }
        lit_count += 1u;
        if (lit_count > 32u) {
            break;
        }
        let l_ndotl = max(dot(N, ld), 0.0);
        if (l_ndotl > 0.0) {
            let l_h = safe_norm(ld + V, N);
            let l_ndoth = max(dot(N, l_h), 0.0);
            let l_vdoth = max(dot(V, l_h), 0.0);
            let l_spec = (d_ggx(l_ndoth, rough) * v_smith(ndotv, max(l_ndotl, 1e-4), rough)) * f_schlick(l_vdoth, f0);
            color += (kd * albedo * (1.0 / PI) + l_spec) * (light.col_int.rgb * spot_tint) * (light.col_int.w * atten * l_ndotl);
        }
    }

    // Hemisphere sky bounce + metal reflection fill + rim
    let sky_fill = u.sky_fog_meta.rgb;
    let ground_bounce = sky_fill * vec3f(0.32, 0.34, 0.38);
    let hemi = mix(ground_bounce, sky_fill * 1.15, 0.5 + 0.5 * N.y);
    color += albedo * (1.0 - metal * 0.72) * hemi * 0.78 * ao;
    // Subtle metallic reflection approximation so bare steel/gunmetal catches sky & ground highlights
    let R = reflect(-V, N);
    let refl_hemi = mix(ground_bounce * 0.9, sky_fill * 1.65, clamp(0.5 + 0.5 * R.y, 0.0, 1.0));
    color += f_schlick(ndotv, f0) * refl_hemi * (1.0 - rough * 0.75) * (0.28 + 0.72 * metal) * ao;

    let rim = pow(clamp(1.0 - ndotv, 0.0, 1.0), 4.0);
    let rim_boost = select(0.24, 0.42, is_viewmodel);
    color += sky_fill * rim_boost * rim * (1.0 - rough * 0.55) * ao;
    color += emissive_rgb;

    if (!is_viewmodel) {
        let dist = length(P - u.eye_time.xyz);
        let fog_t = clamp(1.0 - exp(-dist * u.sun_rgb_fog.w), 0.0, 0.65);
        color = mix(color, sky_fill * 0.55, fog_t * 0.50);
    }

    return vec4f(max(color, vec3f(0.0)), alpha);
}

fn shade_textured_surface(in: VertexOut, is_viewmodel: bool) -> vec4f {
    let flags = u32(mat_u.params.z + 0.5);
    let is_world_grid = (flags & 1u) != 0u;
    let is_unlit = (flags & 2u) != 0u;
    let is_masked = (flags & 4u) != 0u;
    let is_translucent = (flags & 8u) != 0u;

    let alb_sample = textureSample(albedo_tex, mat_samp, in.uv);
    let norm_sample = textureSample(normal_tex, mat_samp, in.uv);
    let orm_sample = textureSample(orm_tex, mat_samp, in.uv);
    let em_sample = textureSample(emissive_tex, mat_samp, in.uv);

    if (is_masked && alb_sample.a < mat_u.params.y) {
        discard;
    }

    var albedo = max(alb_sample.rgb * mat_u.base_color.rgb * in.color_rough.rgb, vec3f(0.0));
    var rough = clamp(orm_sample.g, 0.06, 1.0);
    var metal = clamp(orm_sample.b, 0.0, 1.0);
    let ao = clamp(orm_sample.r, 0.15, 1.0);
    let emissive_rgb = (em_sample.rgb * em_sample.a) * mat_u.emissive.rgb;

    let N_geom = safe_norm(in.world_normal, vec3f(0.0, 1.0, 0.0));
    let nx = (norm_sample.r * 2.0 - 1.0) * mat_u.params.x;
    let ny = (norm_sample.g * 2.0 - 1.0) * mat_u.params.x;
    let nz = sqrt(max(1.0 - nx * nx - ny * ny, 0.0));
    let T_raw = in.world_tangent.xyz - N_geom * dot(N_geom, in.world_tangent.xyz);
    var N = N_geom;
    if (dot(T_raw, T_raw) > 1e-6) {
        let T = normalize(T_raw);
        let B = safe_norm(cross(N_geom, T) * in.world_tangent.w, vec3f(0.0, 0.0, 1.0));
        N = safe_norm(T * nx + B * ny + N_geom * nz, N_geom);
    }

    if (is_world_grid) {
        let P = in.world_pos;
        let fw = max(fwidth(P), vec3f(0.01));
        let gx = abs(fract(P.x * 0.5) - 0.5) * 2.0;
        let gz = abs(fract(P.z * 0.5) - 0.5) * 2.0;
        let gy = abs(fract(P.y * 0.5) - 0.5) * 2.0;
        let is_up = abs(N_geom.y) > 0.65;
        let g_min = select(min(min(gx, gz), gy), min(gx, gz), is_up);
        let fw_min = select(max(fw.x, max(fw.y, fw.z)), max(fw.x, fw.z), is_up);
        let grid_line = 1.0 - smoothstep(0.010, 0.022 + fw_min * 1.4, g_min);
        let grain = vnoise2(P.xz * 2.5 + P.xy * 1.8) * 0.05;
        albedo = albedo * (0.95 + grain) * (1.0 - 0.28 * grid_line) + vec3f(0.04, 0.06, 0.08) * grid_line;
        rough = clamp(rough - 0.12 * grid_line, 0.30, 0.85);
    }

    var alpha = 1.0;
    if (is_translucent) {
        let luma = dot(albedo, vec3f(0.299, 0.587, 0.114));
        alpha = clamp(max(alb_sample.a * mat_u.base_color.a, luma) * mat_u.params.w, 0.04, 0.95);
    }

    if (is_unlit) {
        let lit = albedo + emissive_rgb;
        return vec4f(max(lit, vec3f(0.0)), alpha);
    }

    return eval_pbr_lighting(
        in.world_pos,
        N,
        in.shadow_pos,
        albedo,
        rough,
        metal,
        ao,
        emissive_rgb,
        alpha,
        is_viewmodel,
    );
}

@fragment
fn fs_opaque(in: VertexOut) -> @location(0) vec4f {
    let N = safe_norm(in.world_normal, vec3f(0.0, 1.0, 0.0));
    var albedo = max(in.color_rough.rgb, vec3f(0.0));
    let rough = clamp(in.color_rough.w, 0.06, 1.0);
    let metal = clamp(in.metal_emissive.x, 0.0, 1.0);
    var emissive = max(in.metal_emissive.y, 0.0);
    let kind = in.metal_emissive.z;
    if (kind > 5.5 && kind < 6.5) {
        emissive *= 0.90 + 0.10 * sin(u.eye_time.w * 5.2 + in.world_pos.x * 0.6 + in.world_pos.z * 0.6);
    }
    return eval_pbr_lighting(
        in.world_pos,
        N,
        in.shadow_pos,
        albedo,
        rough,
        metal,
        1.0,
        albedo * emissive,
        1.0,
        false,
    );
}

@fragment
fn fs_world(in: VertexOut) -> @location(0) vec4f {
    return shade_textured_surface(in, false);
}

@fragment
fn fs_skinned(in: VertexOut) -> @location(0) vec4f {
    return shade_textured_surface(in, false);
}

@fragment
fn fs_viewmodel(in: VertexOut) -> @location(0) vec4f {
    return shade_textured_surface(in, true);
}

@fragment
fn fs_translucent(in: VertexOut) -> @location(0) vec4f {
    let alpha = clamp(in.metal_emissive.w, 0.0, 1.0);
    if (alpha <= 0.005) { discard; }
    let V = safe_norm(u.eye_time.xyz - in.world_pos, vec3f(0.0, 0.0, 1.0));
    let N = safe_norm(in.world_normal, vec3f(0.0, 1.0, 0.0));
    let fres = pow(1.0 - abs(dot(N, V)), 2.2);
    let scan = 0.80 + 0.20 * sin(in.uv.y * 42.0 - u.eye_time.w * 6.0);
    let glow = max(in.color_rough.rgb, vec3f(0.0)) * max(in.metal_emissive.y, 1.0) * (0.75 + 0.55 * fres) * scan;
    return vec4f(glow, clamp(alpha * (0.65 + 0.35 * fres), 0.0, 0.96));
}
"#;

const VOYAGER_AGX_GRADE_WGSL: &str = r#"
struct GradeUniforms {
    params0: vec4f,
    params1: vec4f,
}

@group(0) @binding(0) var<uniform> u: GradeUniforms;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var hdr_samp: sampler;

struct VertexOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_grade(@builtin(vertex_index) idx: u32) -> VertexOut {
    let uv = vec2f(f32((idx << 1u) & 2u), f32(idx & 2u));
    let pos = vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    return VertexOut(pos, uv);
}

fn remap_lens(uv: vec2f, k1: f32) -> vec2f {
    let k = max(k1, 0.0);
    if (k <= 0.0001) { return uv; }
    let p = uv * 2.0 - 1.0;
    let r2 = dot(p, p);
    let distorted = p * ((1.0 + k * r2) / (1.0 + 2.0 * k));
    return clamp(distorted * 0.5 + 0.5, vec2f(0.0), vec2f(1.0));
}

fn apply_cas(c: vec3f, n: vec3f, s: vec3f, e: vec3f, w: vec3f, sharp: f32) -> vec3f {
    let mn = min(c, min(min(n, s), min(e, w)));
    let mx = max(c, max(max(n, s), max(e, w)));
    let amp = sqrt(clamp(min(mn, vec3f(2.0) - mx) / max(mx, vec3f(1e-4)), vec3f(0.0), vec3f(1.0)));
    let wt = amp * (-1.0 / mix(8.0, 5.0, clamp(sharp, 0.0, 1.0)));
    return max((c + (n + s + e + w) * wt) / (vec3f(1.0) + 4.0 * wt), vec3f(0.0));
}

fn agx_filmic(hdr: vec3f, exposure: f32) -> vec3f {
    let exposed = max(hdr * exposure, vec3f(0.0));
    let inset = mat3x3f(
        vec3f(0.84247906, 0.04232824, 0.04237565),
        vec3f(0.07843360, 0.87846864, 0.07843360),
        vec3f(0.07922375, 0.07916613, 0.87914297),
    );
    let outset = mat3x3f(
        vec3f(1.19687900, -0.05289685, -0.05297163),
        vec3f(-0.09802088, 1.15190313, -0.09804345),
        vec3f(-0.09902974, -0.09896118, 1.15107367),
    );
    var c = inset * exposed;
    c = clamp((c * (2.51 * c + 0.025)) / (c * (2.48 * c + 0.62) + 0.15), vec3f(0.0), vec3f(1.0));
    c = clamp(outset * c, vec3f(0.0), vec3f(1.0));
    let luma = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    return clamp(mix(vec3f(luma), c, 1.14), vec3f(0.0), vec3f(1.0));
}

@fragment
fn fs_grade(in: VertexOut) -> @location(0) vec4f {
    let uv = remap_lens(in.uv, u.params0.x);
    let centered = in.uv * 2.0 - 1.0;
    let r2 = dot(centered, centered);
    let px = 1.0 / max(vec2f(textureDimensions(hdr_tex, 0)), vec2f(1.0));

    let c0 = max(textureSampleLevel(hdr_tex, hdr_samp, uv, 0.0).rgb, vec3f(0.0));
    let cn = max(textureSampleLevel(hdr_tex, hdr_samp, clamp(uv + vec2f(0.0, -px.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let cs = max(textureSampleLevel(hdr_tex, hdr_samp, clamp(uv + vec2f(0.0,  px.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let ce = max(textureSampleLevel(hdr_tex, hdr_samp, clamp(uv + vec2f( px.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let cw = max(textureSampleLevel(hdr_tex, hdr_samp, clamp(uv + vec2f(-px.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    var hdr = apply_cas(c0, cn, cs, ce, cw, u.params1.y);

    let b_in = px * 3.0;
    let b_out = px * 8.0;
    let b0 = max(textureSampleLevel(hdr_tex, hdr_samp, clamp(uv + vec2f( b_in.x,  b_in.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let b1 = max(textureSampleLevel(hdr_tex, hdr_samp, clamp(uv + vec2f(-b_in.x,  b_in.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let b2 = max(textureSampleLevel(hdr_tex, hdr_samp, clamp(uv + vec2f( b_in.x, -b_in.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let b3 = max(textureSampleLevel(hdr_tex, hdr_samp, clamp(uv + vec2f(-b_in.x, -b_in.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let b4 = max(textureSampleLevel(hdr_tex, hdr_samp, clamp(uv + vec2f( b_out.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let b5 = max(textureSampleLevel(hdr_tex, hdr_samp, clamp(uv + vec2f(-b_out.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let b6 = max(textureSampleLevel(hdr_tex, hdr_samp, clamp(uv + vec2f(0.0,  b_out.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let b7 = max(textureSampleLevel(hdr_tex, hdr_samp, clamp(uv + vec2f(0.0, -b_out.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
    let bloom = max((b0 + b1 + b2 + b3) * 0.16 + (b4 + b5 + b6 + b7) * 0.09 - vec3f(1.02), vec3f(0.0));
    hdr += bloom * u.params1.x;

    var graded = agx_filmic(hdr, u.params0.y);
    graded *= 1.0 - u.params0.z * smoothstep(0.36, 1.85, r2);
    let out_rgb = select(pow(graded, vec3f(1.0 / 2.2)), graded, u.params0.w > 0.5);
    return vec4f(clamp(out_rgb, vec3f(0.0), vec3f(1.0)), 1.0);
}
"#;

#[derive(Debug)]
struct GpuSubmesh {
    slot: u32,
    default_material_id: u32,
    index_start: u32,
    index_count: u32,
}

#[derive(Debug)]
struct StaticMeshGpu {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    submeshes: Vec<GpuSubmesh>,
}

#[derive(Debug)]
struct SkinnedMeshGpu {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    submeshes: Vec<GpuSubmesh>,
    skeleton: FpaSkeleton,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatBlendKind {
    Opaque,
    AlphaBlend,
    Additive,
}

#[derive(Debug)]
struct GpuMaterial {
    bg: Arc<wgpu::BindGroup>,
    blend_kind: MatBlendKind,
    cast_shadow: bool,
}

#[derive(Debug)]
struct CachedGpuTex {
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
    has_alpha_cutout: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct OrmPackKey {
    orm: Option<String>,
    ao: Option<String>,
    rough: Option<String>,
    metal: Option<String>,
    msr: Option<String>,
    fallback_rough: u8,
    fallback_metal: u8,
}

#[derive(Debug, Clone)]
enum DrawKind {
    StaticWorldFpm(u32),
    StaticWeaponFpa(u32),
    SkinnedFpa(u32, usize), // (skeletal_id, palette_slot)
}

#[derive(Debug, Clone)]
struct InstanceDrawCmd {
    kind: DrawKind,
    uniform: CookedInstUniform,
    material_overrides: Option<Arc<[u32]>>,
    is_viewmodel: bool,
    cast_shadow: bool,
    mirrored: bool,
}

struct VoyagerRenderer {
    surface_format: wgpu::TextureFormat,
    width: u32,
    height: u32,

    sky_pipe: wgpu::RenderPipeline,
    shadow_pipe: wgpu::RenderPipeline,
    shadow_cooked_pipe: wgpu::RenderPipeline,
    shadow_cooked_cw_pipe: wgpu::RenderPipeline,
    shadow_skinned_pipe: wgpu::RenderPipeline,
    opaque_pipe: wgpu::RenderPipeline,
    cooked_pipe: wgpu::RenderPipeline,
    cooked_cw_pipe: wgpu::RenderPipeline,
    cooked_alpha_pipe: wgpu::RenderPipeline,
    cooked_add_pipe: wgpu::RenderPipeline,
    skinned_pipe: wgpu::RenderPipeline,
    viewmodel_pipe: wgpu::RenderPipeline,
    viewmodel_add_pipe: wgpu::RenderPipeline,
    translucent_pipe: wgpu::RenderPipeline,
    grade_pipe: wgpu::RenderPipeline,

    frame_buf: wgpu::Buffer,
    vm_frame_buf: wgpu::Buffer,
    local_lights_buf: wgpu::Buffer,
    shadow_frame_bg: wgpu::BindGroup,
    frame_bg: wgpu::BindGroup,
    vm_frame_bg: wgpu::BindGroup,

    inst_bgl: wgpu::BindGroupLayout,
    inst_buf: wgpu::Buffer,
    inst_bg: wgpu::BindGroup,
    inst_stride: usize,
    inst_cap: usize,
    inst_staging: Vec<u8>,

    bone_bgl: wgpu::BindGroupLayout,
    bone_buf: wgpu::Buffer,
    bone_bg: wgpu::BindGroup,
    bone_stride: usize,
    bone_cap: usize,
    bone_staging: Vec<u8>,
    bone_palettes_count: usize,

    mat_bgl: wgpu::BindGroupLayout,
    mat_sampler: wgpu::Sampler,
    white_tex: Arc<CachedGpuTex>,
    flat_normal_tex: Arc<CachedGpuTex>,
    black_tex: Arc<CachedGpuTex>,
    fallback_mat: Arc<GpuMaterial>,
    tex_cache: HashMap<String, Arc<CachedGpuTex>>,
    orm_cache: HashMap<OrmPackKey, Arc<CachedGpuTex>>,
    mat_cache: HashMap<u32, Arc<GpuMaterial>>,

    fpm_gpu: HashMap<u32, StaticMeshGpu>,
    weapon_fpa_gpu: HashMap<u32, StaticMeshGpu>,
    skinned_fpa_gpu: HashMap<u32, SkinnedMeshGpu>,

    grade_bgl: wgpu::BindGroupLayout,
    grade_buf: wgpu::Buffer,
    grade_samp: wgpu::Sampler,
    grade_bg: wgpu::BindGroup,

    _shadow_tex: wgpu::Texture,
    shadow_view: wgpu::TextureView,
    _hdr_tex: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,

    dyn_vb: wgpu::Buffer,
    dyn_vb_cap: usize,
    dyn_verts: Vec<PropVertex>,

    vm_vb: wgpu::Buffer,
    vm_vb_cap: usize,
    vm_verts: Vec<PropVertex>,

    trans_vb: wgpu::Buffer,
    trans_vb_cap: usize,
    trans_verts: Vec<PropVertex>,

    draws: Vec<InstanceDrawCmd>,
    synced_map_epoch: u64,

    egui_ctx: egui::Context,
    egui_renderer: egui_wgpu::Renderer,
    scope_overlays: ScopeOverlayTextures,
    vfx_gpu: VoyagerVfxGpu,
}

impl std::fmt::Debug for VoyagerRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoyagerRenderer")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("fpm_gpu", &self.fpm_gpu.len())
            .field("weapon_fpa_gpu", &self.weapon_fpa_gpu.len())
            .field("skinned_fpa_gpu", &self.skinned_fpa_gpu.len())
            .finish_non_exhaustive()
    }
}

impl VoyagerRenderer {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        let width = width.max(1);
        let height = height.max(1);
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);

        let world_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Voyager World WGSL"),
            source: wgpu::ShaderSource::Wgsl(VOYAGER_WORLD_WGSL.into()),
        });
        let grade_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Voyager AgX Grade WGSL"),
            source: wgpu::ShaderSource::Wgsl(VOYAGER_AGX_GRADE_WGSL.into()),
        });

        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Voyager Shadow Map"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let shadow_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Voyager Shadow Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let shadow_frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Voyager Shadow Frame BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<FrameUniforms>() as u64),
                },
                count: None,
            }],
        });
        let frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Voyager Frame BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<FrameUniforms>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<LocalLightGpu>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });

        let frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Voyager Frame Uniforms"),
            size: std::mem::size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vm_frame_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Voyager Viewmodel Frame Uniforms"),
            size: std::mem::size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let local_lights_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Voyager Local Lights Storage"),
            size: (MAX_LOCAL_LIGHTS * std::mem::size_of::<LocalLightGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let make_frame_bg = |buf: &wgpu::Buffer, label: &str| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &frame_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&shadow_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&shadow_samp),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: local_lights_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let shadow_frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Voyager Shadow Frame BG"),
            layout: &shadow_frame_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buf.as_entire_binding(),
            }],
        });
        let frame_bg = make_frame_bg(&frame_buf, "Voyager Frame BG");
        let vm_frame_bg = make_frame_bg(&vm_frame_buf, "Voyager VM Frame BG");

        let inst_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Voyager Cooked Inst BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(
                        std::mem::size_of::<CookedInstUniform>() as u64
                    ),
                },
                count: None,
            }],
        });
        let align = (device.limits().min_uniform_buffer_offset_alignment as usize).max(256);
        let inst_stride = std::mem::size_of::<CookedInstUniform>().div_ceil(align) * align;
        let inst_cap = 256usize;
        let (inst_buf, inst_bg) = create_dyn_uniform_buf(
            device,
            &inst_bgl,
            inst_cap,
            inst_stride,
            std::mem::size_of::<CookedInstUniform>(),
            "Voyager Cooked Inst",
        );

        let bone_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Voyager Bone Palette BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(
                        std::mem::size_of::<BonePaletteUniform>() as u64
                    ),
                },
                count: None,
            }],
        });
        let bone_stride = std::mem::size_of::<BonePaletteUniform>().div_ceil(align) * align;
        let bone_cap = 32usize;
        let (bone_buf, bone_bg) = create_dyn_uniform_buf(
            device,
            &bone_bgl,
            bone_cap,
            bone_stride,
            std::mem::size_of::<BonePaletteUniform>(),
            "Voyager Bone Palette",
        );

        let mat_tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let mat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Voyager PBR Material BGL"),
            entries: &[
                mat_tex_entry(0), // albedo
                mat_tex_entry(1), // normal
                mat_tex_entry(2), // orm
                mat_tex_entry(3), // emissive
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<MaterialUniforms>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });
        let mat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Voyager PBR Material Sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let white_tex = Arc::new(upload_1x1_rgba(
            device,
            queue,
            "Voyager 1x1 White",
            [255, 255, 255, 255],
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ));
        let flat_normal_tex = Arc::new(upload_1x1_rgba(
            device,
            queue,
            "Voyager 1x1 Flat Normal",
            [128, 128, 255, 255],
            wgpu::TextureFormat::Rgba8Unorm,
        ));
        let black_tex = Arc::new(upload_1x1_rgba(
            device,
            queue,
            "Voyager 1x1 Black",
            [0, 0, 0, 255],
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ));
        let default_orm_tex = Arc::new(upload_1x1_rgba(
            device,
            queue,
            "Voyager 1x1 Default ORM",
            [255, 148, 38, 255],
            wgpu::TextureFormat::Rgba8Unorm,
        ));
        let fallback_mat = Arc::new(create_gpu_material(
            device,
            &mat_bgl,
            &mat_sampler,
            "WorldGridMaterial",
            &white_tex.view,
            &flat_normal_tex.view,
            &default_orm_tex.view,
            &black_tex.view,
            MaterialUniforms {
                base_color: [0.22, 0.23, 0.26, 1.0],
                emissive: [0.0, 0.0, 0.0, 0.0],
                params: [1.0, 0.35, MAT_FLAG_WORLD_GRID as f32, 1.0],
            },
            MatBlendKind::Opaque,
            true,
        ));

        let shadow_only_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Voyager Shadow Only PL"),
            bind_group_layouts: &[Some(&shadow_frame_bgl)],
            immediate_size: 0,
        });
        let shadow_cooked_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Voyager Shadow Cooked PL"),
            bind_group_layouts: &[Some(&shadow_frame_bgl), Some(&inst_bgl)],
            immediate_size: 0,
        });
        let shadow_skinned_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Voyager Shadow Skinned PL"),
            bind_group_layouts: &[
                Some(&shadow_frame_bgl),
                Some(&inst_bgl),
                Some(&mat_bgl),
                Some(&bone_bgl),
            ],
            immediate_size: 0,
        });
        let frame_only_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Voyager Frame Only PL"),
            bind_group_layouts: &[Some(&frame_bgl)],
            immediate_size: 0,
        });
        let cooked_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Voyager Cooked PL"),
            bind_group_layouts: &[Some(&frame_bgl), Some(&inst_bgl), Some(&mat_bgl)],
            immediate_size: 0,
        });
        let skinned_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Voyager Skinned PL"),
            bind_group_layouts: &[
                Some(&frame_bgl),
                Some(&inst_bgl),
                Some(&mat_bgl),
                Some(&bone_bgl),
            ],
            immediate_size: 0,
        });

        let sky_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Voyager Sky Pipe"),
            layout: Some(&frame_only_pl),
            vertex: wgpu::VertexState {
                module: &world_mod,
                entry_point: Some("vs_sky"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &world_mod,
                entry_point: Some("fs_sky"),
                targets: &[Some(HDR_FORMAT.into())],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let shadow_pipe = build_shadow_pipeline(
            device,
            "Voyager Shadow Pipe",
            &shadow_only_pl,
            &world_mod,
            "vs_shadow",
            PropVertex::LAYOUT,
            wgpu::FrontFace::Ccw,
        );
        let shadow_cooked_pipe = build_shadow_pipeline(
            device,
            "Voyager Shadow Cooked CCW Pipe",
            &shadow_cooked_pl,
            &world_mod,
            "vs_shadow_cooked",
            PropVertex::LAYOUT,
            wgpu::FrontFace::Ccw,
        );
        let shadow_cooked_cw_pipe = build_shadow_pipeline(
            device,
            "Voyager Shadow Cooked CW Pipe",
            &shadow_cooked_pl,
            &world_mod,
            "vs_shadow_cooked",
            PropVertex::LAYOUT,
            wgpu::FrontFace::Cw,
        );
        let shadow_skinned_pipe = build_shadow_pipeline(
            device,
            "Voyager Shadow Skinned Pipe",
            &shadow_skinned_pl,
            &world_mod,
            "vs_shadow_skinned",
            SkinnedPropVertex::LAYOUT,
            wgpu::FrontFace::Ccw,
        );

        let opaque_pipe = build_hdr_pipeline(
            device,
            "Voyager Opaque PBR Pipe",
            &frame_only_pl,
            &world_mod,
            "vs_opaque",
            "fs_opaque",
            PropVertex::LAYOUT,
            wgpu::FrontFace::Ccw,
        );
        let cooked_pipe = build_hdr_pipeline(
            device,
            "Voyager Cooked CCW Pipe",
            &cooked_pl,
            &world_mod,
            "vs_cooked",
            "fs_world",
            PropVertex::LAYOUT,
            wgpu::FrontFace::Ccw,
        );
        let cooked_cw_pipe = build_hdr_pipeline(
            device,
            "Voyager Cooked CW Pipe",
            &cooked_pl,
            &world_mod,
            "vs_cooked",
            "fs_world",
            PropVertex::LAYOUT,
            wgpu::FrontFace::Cw,
        );
        let cooked_alpha_pipe = build_hdr_blended_pipeline(
            device,
            "Voyager Cooked Alpha Pipe",
            &cooked_pl,
            &world_mod,
            "vs_cooked",
            "fs_world",
            PropVertex::LAYOUT,
            wgpu::BlendState::ALPHA_BLENDING,
        );
        let cooked_add_pipe = build_hdr_blended_pipeline(
            device,
            "Voyager Cooked Additive Pipe",
            &cooked_pl,
            &world_mod,
            "vs_cooked",
            "fs_world",
            PropVertex::LAYOUT,
            wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            },
        );
        let skinned_pipe = build_hdr_pipeline(
            device,
            "Voyager Skinned FPA Pipe",
            &skinned_pl,
            &world_mod,
            "vs_skinned",
            "fs_skinned",
            SkinnedPropVertex::LAYOUT,
            wgpu::FrontFace::Ccw,
        );
        let viewmodel_pipe = build_hdr_pipeline(
            device,
            "Voyager 1P Viewmodel Pipe",
            &cooked_pl,
            &world_mod,
            "vs_cooked",
            "fs_viewmodel",
            PropVertex::LAYOUT,
            wgpu::FrontFace::Ccw,
        );
        let viewmodel_add_pipe = build_hdr_blended_pipeline(
            device,
            "Voyager 1P Viewmodel Additive Pipe",
            &cooked_pl,
            &world_mod,
            "vs_cooked",
            "fs_viewmodel",
            PropVertex::LAYOUT,
            wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            },
        );

        let translucent_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Voyager Translucent VFX Pipe"),
            layout: Some(&frame_only_pl),
            vertex: wgpu::VertexState {
                module: &world_mod,
                entry_point: Some("vs_opaque"),
                buffers: &[Some(PropVertex::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &world_mod,
                entry_point: Some("fs_translucent"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let grade_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Voyager Grade BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<GradeUniforms>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let grade_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Voyager Grade PL"),
            bind_group_layouts: &[Some(&grade_bgl)],
            immediate_size: 0,
        });
        let grade_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Voyager AgX Grade Pipe"),
            layout: Some(&grade_pl),
            vertex: wgpu::VertexState {
                module: &grade_mod,
                entry_point: Some("vs_grade"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &grade_mod,
                entry_point: Some("fs_grade"),
                targets: &[Some(surface_format.into())],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let grade_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Voyager Grade Uniforms"),
            size: std::mem::size_of::<GradeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let grade_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Voyager Grade Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let (hdr_tex, hdr_view, depth_tex, depth_view) = create_hdr_targets(device, width, height);
        let grade_bg = create_grade_bg(device, &grade_bgl, &grade_buf, &hdr_view, &grade_samp);

        if let Some(err) = pollster::block_on(guard.pop()) {
            return Err(err.to_string());
        }

        let dyn_vb_cap = 8192;
        let vm_vb_cap = 4096;
        let trans_vb_cap = 4096;
        let egui_renderer = egui_wgpu::Renderer::new(device, surface_format, Default::default());

        let mut mat_cache = HashMap::new();
        mat_cache.insert(0, Arc::clone(&fallback_mat));

        Ok(Self {
            surface_format,
            width,
            height,
            sky_pipe,
            shadow_pipe,
            shadow_cooked_pipe,
            shadow_cooked_cw_pipe,
            shadow_skinned_pipe,
            opaque_pipe,
            cooked_pipe,
            cooked_cw_pipe,
            cooked_alpha_pipe,
            cooked_add_pipe,
            skinned_pipe,
            viewmodel_pipe,
            viewmodel_add_pipe,
            translucent_pipe,
            grade_pipe,
            frame_buf,
            vm_frame_buf,
            local_lights_buf,
            shadow_frame_bg,
            frame_bg,
            vm_frame_bg,
            inst_bgl,
            inst_buf,
            inst_bg,
            inst_stride,
            inst_cap,
            inst_staging: Vec::new(),
            bone_bgl,
            bone_buf,
            bone_bg,
            bone_stride,
            bone_cap,
            bone_staging: Vec::new(),
            bone_palettes_count: 0,
            mat_bgl,
            mat_sampler,
            white_tex,
            flat_normal_tex,
            black_tex,
            fallback_mat,
            tex_cache: HashMap::new(),
            orm_cache: HashMap::new(),
            mat_cache,
            fpm_gpu: HashMap::new(),
            weapon_fpa_gpu: HashMap::new(),
            skinned_fpa_gpu: HashMap::new(),
            grade_bgl,
            grade_buf,
            grade_samp,
            grade_bg,
            _shadow_tex: shadow_tex,
            shadow_view,
            _hdr_tex: hdr_tex,
            hdr_view,
            _depth_tex: depth_tex,
            depth_view,
            dyn_vb: create_vertex_buf(device, "Dynamic Arena VB", dyn_vb_cap),
            dyn_vb_cap,
            dyn_verts: Vec::with_capacity(dyn_vb_cap),
            vm_vb: create_vertex_buf(device, "1P Viewmodel VB", vm_vb_cap),
            vm_vb_cap,
            vm_verts: Vec::with_capacity(vm_vb_cap),
            trans_vb: create_vertex_buf(device, "Translucent VFX VB", trans_vb_cap),
            trans_vb_cap,
            trans_verts: Vec::with_capacity(trans_vb_cap),
            draws: Vec::with_capacity(512),
            synced_map_epoch: 0,
            egui_ctx: egui::Context::default(),
            egui_renderer,
            scope_overlays: ScopeOverlayTextures::discover(),
            vfx_gpu: {
                let mut v = VoyagerVfxGpu::new(
                    device,
                    queue,
                    find_voyager_archive_dir().as_deref(),
                    HDR_FORMAT,
                    DEPTH_FORMAT,
                );
                v.ensure_depth_target(device, width, height);
                v
            },
        })
    }

    fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.width == w && self.height == h {
            return;
        }
        self.width = w;
        self.height = h;
        let (hdr_tex, hdr_view, depth_tex, depth_view) = create_hdr_targets(device, w, h);
        self.grade_bg = create_grade_bg(
            device,
            &self.grade_bgl,
            &self.grade_buf,
            &hdr_view,
            &self.grade_samp,
        );
        self._hdr_tex = hdr_tex;
        self.hdr_view = hdr_view;
        self._depth_tex = depth_tex;
        self.depth_view = depth_view;
        self.vfx_gpu.ensure_depth_target(device, w, h);
    }

    fn sync_gpu_assets_for_map(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sandbox: &mut VoyagerSandbox,
    ) {
        if self.synced_map_epoch == sandbox.map_epoch && !self.weapon_fpa_gpu.is_empty() {
            return;
        }
        self.synced_map_epoch = sandbox.map_epoch;

        let Some(archive) = sandbox.archive.as_mut() else {
            return;
        };

        // 1. Upload `.fpm` static meshes referenced in the current map
        let mut needed_fpm: HashSet<u32> = HashSet::new();
        for pm in &sandbox.placed_meshes {
            needed_fpm.insert(pm.mesh_id);
        }
        for t in &sandbox.targets {
            if let Some(mid) = t.mesh_id {
                needed_fpm.insert(mid);
            }
        }
        for mid in &needed_fpm {
            if self.fpm_gpu.contains_key(mid) {
                continue;
            }
            let Some(parsed) = archive.get_or_load_fpm(*mid) else {
                continue;
            };
            self.fpm_gpu.insert(
                *mid,
                upload_fpm_to_gpu(device, &parsed, *mid, &archive.materials),
            );
        }
        for mid in [MESH_GRENADE_ID, MESH_ROCKET_ID] {
            if !self.fpm_gpu.contains_key(&mid)
                && let Some(parsed) = archive.get_or_load_fpm(mid)
            {
                self.fpm_gpu.insert(
                    mid,
                    upload_fpm_to_gpu(device, &parsed, mid, &archive.materials),
                );
            }
        }

        // 2. Upload all 9 real Voyager weapon `.fpa` viewmodels & melee `.fpa` pickups
        let mut needed_weapon_fpa: Vec<u32> = PLAYABLE_FIREARMS
            .iter()
            .filter_map(|a| weapon_skeletal_id(*a))
            .collect();
        for lp in &sandbox.loot_pickups {
            if let Some(sid) = lp.skeletal_id {
                needed_weapon_fpa.push(sid);
            }
        }
        for sid in &needed_weapon_fpa {
            if self.weapon_fpa_gpu.contains_key(sid) {
                continue;
            }
            let Some(parsed) = archive.get_or_load_fpa(*sid) else {
                continue;
            };
            let name_hint = archive
                .skeletal_index
                .get(sid)
                .map_or("", |s| s.name.as_str());
            if name_hint.contains("Rifle")
                || name_hint.contains("Pistol")
                || name_hint.contains("Launcher")
                || name_hint.contains("Shotgun")
                || name_hint.contains("MachineGun")
                || name_hint.contains("ElectricGun")
                || name_hint.contains("FlameThrower")
                || name_hint.contains("Blade")
                || matches!(
                    *sid,
                    SKEL_ASSAULT_RIFLE_ID
                        | SKEL_TWINBLAST_PISTOL_ID
                        | SKEL_GRIM_ELECTRIC_ID
                        | SKEL_GRIM_FLAME_ID
                        | SKEL_HEAVY_MG_ID
                        | SKEL_LAUNCHER_ID
                        | SKEL_MURDOCK_SHOTGUN_ID
                        | SKEL_PLASMA_RIFLE_ID
                        | SKEL_SNIPER_RIFLE_ID
                        | SKEL_BLADE_BLACK_KNIGHT_ID
                        | SKEL_BLADE_GLIMMER_ID
                        | SKEL_BLADE_HERO_SWORD_ID
                        | SKEL_BLADE_ICE_AXE_ID
                )
            {
                self.weapon_fpa_gpu.insert(
                    *sid,
                    upload_normalized_weapon_fpa(device, &parsed, *sid, &archive.materials),
                );
            }
        }

        // 3. Upload skinned character / enemy `.fpa`s (`FPSKIN01` + `FPSKIN02`)
        let mut needed_skinned: Vec<u32> = vec![
            SKEL_MANNY_ID,
            SKEL_HERO_ID,
            SKEL_QUINN_ID,
            SKEL_MANNEQUIN_MAIN_ID,
            SKEL_TROOPER_ID,
            SKEL_SPIDER_ID,
            SKEL_MINIBOT_ID,
        ];
        for t in &sandbox.targets {
            if let Some(sid) = t.skeletal_id {
                needed_skinned.push(sid);
            }
        }
        for sp in &sandbox.placed_skeletal_props {
            needed_skinned.push(sp.skeletal_id);
        }
        for sid in &needed_skinned {
            if self.skinned_fpa_gpu.contains_key(sid) || self.weapon_fpa_gpu.contains_key(sid) {
                continue;
            }
            let Some(parsed) = archive.get_or_load_fpa(*sid) else {
                continue;
            };
            self.skinned_fpa_gpu.insert(
                *sid,
                upload_skinned_fpa_to_gpu(device, &parsed, *sid, &archive.materials),
            );
        }

        // 4. Collect all material IDs used in this map + weapons/characters and upload real Texture2D PBR sets
        let mut needed_mats: HashMap<u32, u32> = HashMap::new();
        for mid in &needed_fpm {
            if let Some(mesh) = self.fpm_gpu.get(mid) {
                for sub in &mesh.submeshes {
                    needed_mats
                        .entry(sub.default_material_id)
                        .or_insert(MAX_WORLD_TEX_DIM);
                }
            }
        }
        for pm in &sandbox.placed_meshes {
            if let Some(ov) = &pm.material_overrides {
                for &m in ov.iter() {
                    if m != 0 {
                        needed_mats.entry(m).or_insert(MAX_WORLD_TEX_DIM);
                    }
                }
            }
        }
        // Explosive & plasma barrel overrides
        needed_mats.entry(6838).or_insert(MAX_WORLD_TEX_DIM);
        needed_mats.entry(6839).or_insert(MAX_WORLD_TEX_DIM);

        for sid in &needed_weapon_fpa {
            if let Some(mesh) = self.weapon_fpa_gpu.get(sid) {
                for sub in &mesh.submeshes {
                    needed_mats.insert(sub.default_material_id, MAX_HERO_TEX_DIM);
                }
            }
        }
        for sid in &needed_skinned {
            if let Some(mesh) = self.skinned_fpa_gpu.get(sid) {
                for sub in &mesh.submeshes {
                    needed_mats.insert(sub.default_material_id, MAX_HERO_TEX_DIM);
                }
            }
        }
        for sp in &sandbox.placed_skeletal_props {
            if let Some(ov) = &sp.material_overrides {
                for &m in ov.iter() {
                    if m != 0 {
                        needed_mats.insert(m, MAX_HERO_TEX_DIM);
                    }
                }
            }
        }

        if let Some(archive_ref) = sandbox.archive.as_ref() {
            let pending_mats: Vec<(u32, u32)> = needed_mats
                .into_iter()
                .filter(|(mat_id, _)| *mat_id != 0 && !self.mat_cache.contains_key(mat_id))
                .collect();

            // Pre-decode all uncached PNG textures in parallel across CPU cores
            let mut decode_jobs: Vec<(String, u32, bool, bool)> = Vec::new();
            let mut seen_jobs: HashSet<(String, u32, bool, bool)> = HashSet::new();
            for (mat_id, max_dim) in &pending_mats {
                if let Some(mat) = archive_ref.materials.materials_by_id.get(mat_id) {
                    if let Some(p) = &mat.albedo_tex {
                        let k = tex_cache_key(p, *max_dim, true, false);
                        if !self.tex_cache.contains_key(&k)
                            && seen_jobs.insert((p.clone(), *max_dim, true, false))
                        {
                            decode_jobs.push((p.clone(), *max_dim, true, false));
                        }
                    }
                    if let Some(p) = &mat.normal_tex {
                        let low = p.to_ascii_lowercase();
                        let is_gl = low.contains("opengl") || low.contains("normalgl");
                        let k = tex_cache_key(p, *max_dim, false, is_gl);
                        if !self.tex_cache.contains_key(&k)
                            && seen_jobs.insert((p.clone(), *max_dim, false, is_gl))
                        {
                            decode_jobs.push((p.clone(), *max_dim, false, is_gl));
                        }
                    }
                    if let Some(p) = &mat.emissive_tex
                        && is_genuine_emissive_tex(p, &archive_ref.materials)
                    {
                        let k = tex_cache_key(p, *max_dim, true, false);
                        if !self.tex_cache.contains_key(&k)
                            && seen_jobs.insert((p.clone(), *max_dim, true, false))
                        {
                            decode_jobs.push((p.clone(), *max_dim, true, false));
                        }
                    }
                    for p in [
                        mat.orm_tex.as_ref(),
                        mat.extra_textures.get("ao_tex"),
                        mat.extra_textures.get("roughness_tex"),
                        mat.extra_textures.get("metallic_tex"),
                        mat.textures.get("MSR_tex"),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        if !matches!(classify_orm_layout(p), OrmChannelLayout::Ignore)
                            && seen_jobs.insert((p.clone(), *max_dim, false, false))
                        {
                            decode_jobs.push((p.clone(), *max_dim, false, false));
                        }
                    }
                }
            }

            let decoded_map = parallel_decode_png_batch(&archive_ref.archive_dir, &decode_jobs);
            for (mat_id, max_dim) in pending_mats {
                let mat = build_gpu_material_from_catalog(
                    device,
                    queue,
                    &self.mat_bgl,
                    &self.mat_sampler,
                    &archive_ref.archive_dir,
                    &archive_ref.materials,
                    mat_id,
                    max_dim,
                    &decoded_map,
                    &mut self.tex_cache,
                    &mut self.orm_cache,
                    &self.white_tex,
                    &self.flat_normal_tex,
                    &self.black_tex,
                );
                self.mat_cache.insert(mat_id, mat);
            }
        }
    }

    fn resolve_submesh_material(
        &self,
        sub: &GpuSubmesh,
        overrides: Option<&[u32]>,
    ) -> &Arc<GpuMaterial> {
        let mut mat_id = sub.default_material_id;
        if let Some(ov) = overrides
            && let Some(&ov_id) = ov.get(sub.slot as usize)
            && ov_id != 0
        {
            mat_id = ov_id;
        }
        self.mat_cache.get(&mat_id).unwrap_or(&self.fallback_mat)
    }

    fn render_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_view: &wgpu::TextureView,
        sandbox: &mut VoyagerSandbox,
        pixels_per_point: f32,
        cursor_grabbed: bool,
    ) {
        self.sync_gpu_assets_for_map(device, queue, sandbox);

        self.dyn_verts.clear();
        self.vm_verts.clear();
        self.trans_verts.clear();
        self.draws.clear();
        self.bone_staging.clear();
        self.bone_palettes_count = 0;

        let (cam_eye, cam_rot, fov_deg, _) = sandbox.camera_pose();
        let cam_fwd = (cam_rot * Vec3::NEG_Z).normalize_or(Vec3::NEG_Z);
        let cam_up = (cam_rot * Vec3::Y).normalize_or(Vec3::Y);
        let aspect = self.width as f32 / self.height.max(1) as f32;

        let view = mat4_look_at_rh(cam_eye, cam_eye + cam_fwd, cam_up);
        let proj = mat4_perspective_rh(fov_deg.to_radians(), aspect, 0.06, 320.0);
        let view_proj = proj * view;

        // Dedicated 1P Viewmodel Projection (`near = 0.02`, `far = 8.0`, fixed 66° FOV)
        let vm_proj = mat4_perspective_rh(66.0_f32.to_radians(), aspect, VM_NEAR_M, VM_FAR_M);
        let vm_view_proj = vm_proj * view;

        // Center directional shadow frustum on player position so shadows work across all 22 maps
        let sun_dir = sandbox.sun_dir;
        let light_center = sandbox.player_pos + sandbox.flat_forward_right().0 * 12.0;
        let light_view = mat4_look_at_rh(light_center + sun_dir * 65.0, light_center, Vec3::Y);
        let light_proj = mat4_orthographic_rh(
            -SHADOW_HALF_EXTENT,
            SHADOW_HALF_EXTENT,
            -SHADOW_HALF_EXTENT,
            SHADOW_HALF_EXTENT,
            5.0,
            160.0,
        );
        let light_vp = light_proj * light_view;

        // Upload up to 64 active `.umap` point/spot lights prioritized around camera focus
        let focus_pt = cam_eye + cam_fwd * 10.0;
        let mut sorted_lights: Vec<(f32, &MapLocalLight)> = sandbox
            .map_lights
            .iter()
            .map(|l| {
                let d = (l.pos - focus_pt).length();
                let score = (l.intensity.min(60.0) * (l.radius / (d + 3.0)))
                    + if d < l.radius { 100.0 } else { 0.0 };
                (score, l)
            })
            .collect();
        sorted_lights.sort_by(|a, b| b.0.total_cmp(&a.0));

        let vfx_lights = sandbox.vfx_sim.dynamic_lights();
        let has_flashlight = usize::from(sandbox.flashlight_on);
        let n_vfx = vfx_lights
            .len()
            .min((MAX_LOCAL_LIGHTS / 2).saturating_sub(has_flashlight));
        let n_map = sorted_lights
            .len()
            .min(MAX_LOCAL_LIGHTS - n_vfx - has_flashlight);
        let n_lights = has_flashlight + n_map + n_vfx;
        let mut light_gpu = [LocalLightGpu {
            pos_rad: [0.0; 4],
            col_int: [0.0; 4],
            dir_spot: [0.0; 4],
            cone_falloff: [0.0; 4],
        }; MAX_LOCAL_LIGHTS];
        if sandbox.flashlight_on {
            let fl_pos = cam_eye + cam_fwd * 0.28 - Vec3::new(0.0, 0.12, 0.0);
            light_gpu[0] = LocalLightGpu {
                pos_rad: [fl_pos.x, fl_pos.y, fl_pos.z, 28.0],
                col_int: [1.0, 0.96, 0.90, 42.0],
                dir_spot: [cam_fwd.x, cam_fwd.y, cam_fwd.z, 1.0],
                cone_falloff: [0.95, 0.78, 1.0, 1.0],
            };
        }
        for (dst, (_, l)) in light_gpu[has_flashlight..]
            .iter_mut()
            .zip(sorted_lights.iter().take(n_map))
        {
            *dst = LocalLightGpu {
                pos_rad: [l.pos.x, l.pos.y, l.pos.z, l.radius],
                col_int: [l.color[0], l.color[1], l.color[2], l.intensity],
                dir_spot: [l.dir.x, l.dir.y, l.dir.z, f32::from(l.is_spot)],
                cone_falloff: [l.cos_inner, l.cos_outer, f32::from(l.is_physical), 0.0],
            };
        }
        for (dst, vl) in light_gpu[has_flashlight + n_map..n_lights]
            .iter_mut()
            .zip(vfx_lights.iter().take(n_vfx))
        {
            *dst = LocalLightGpu {
                pos_rad: [vl.pos.x, vl.pos.y, vl.pos.z, vl.radius],
                col_int: [vl.color[0], vl.color[1], vl.color[2], vl.intensity],
                dir_spot: [0.0, -1.0, 0.0, 0.0],
                cone_falloff: [1.0, 0.0, 0.0, 0.0],
            };
        }
        queue.write_buffer(&self.local_lights_buf, 0, bytemuck::cast_slice(&light_gpu));

        let frame_u = FrameUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            light_view_proj: light_vp.to_cols_array_2d(),
            eye_time: [cam_eye.x, cam_eye.y, cam_eye.z, sandbox.time_s],
            sun_dir_shadow: [
                sun_dir.x,
                sun_dir.y,
                sun_dir.z,
                1.0 / SHADOW_MAP_SIZE as f32,
            ],
            sun_rgb_fog: [
                sandbox.sun_color[0],
                sandbox.sun_color[1],
                sandbox.sun_color[2],
                sandbox.fog_density,
            ],
            sky_fog_meta: [
                sandbox.sky_color[0],
                sandbox.sky_color[1],
                sandbox.sky_color[2],
                n_lights as f32,
            ],
        };
        let vm_frame_u = FrameUniforms {
            view_proj: vm_view_proj.to_cols_array_2d(),
            inv_view_proj: vm_view_proj.inverse().to_cols_array_2d(),
            ..frame_u
        };
        queue.write_buffer(&self.frame_buf, 0, bytemuck::bytes_of(&frame_u));
        queue.write_buffer(&self.vm_frame_buf, 0, bytemuck::bytes_of(&vm_frame_u));

        let grade_u = GradeUniforms {
            params0: [
                if sandbox.first_person && sandbox.active_weapon().ads_alpha < 0.5 {
                    0.020
                } else {
                    0.0
                },
                1.10,
                0.14,
                f32::from(self.surface_format.is_srgb()),
            ],
            params1: [0.16, 0.65, f32::from(sandbox.first_person), sandbox.time_s],
        };
        queue.write_buffer(&self.grade_buf, 0, bytemuck::bytes_of(&grade_u));

        self.stage_world_entities(sandbox, cam_eye, cam_rot, view_proj);
        self.ensure_gpu_buffers(device);

        if !self.dyn_verts.is_empty() {
            queue.write_buffer(&self.dyn_vb, 0, bytemuck::cast_slice(&self.dyn_verts));
        }
        if !self.vm_verts.is_empty() {
            queue.write_buffer(&self.vm_vb, 0, bytemuck::cast_slice(&self.vm_verts));
        }
        if !self.trans_verts.is_empty() {
            queue.write_buffer(&self.trans_vb, 0, bytemuck::cast_slice(&self.trans_verts));
        }

        if !self.draws.is_empty() {
            let total = self.draws.len() * self.inst_stride;
            self.inst_staging.resize(total, 0);
            for (i, d) in self.draws.iter().enumerate() {
                let off = i * self.inst_stride;
                let bytes = bytemuck::bytes_of(&d.uniform);
                self.inst_staging[off..off + bytes.len()].copy_from_slice(bytes);
            }
            queue.write_buffer(&self.inst_buf, 0, &self.inst_staging[..total]);
        }

        if self.bone_palettes_count > 0 {
            let total_b = self.bone_palettes_count * self.bone_stride;
            queue.write_buffer(&self.bone_buf, 0, &self.bone_staging[..total_b]);
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Voyager Frame Encoder"),
        });

        // Pass 1: Directional Shadow Map
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Voyager Shadow Pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            if !self.dyn_verts.is_empty() {
                pass.set_pipeline(&self.shadow_pipe);
                pass.set_bind_group(0, &self.shadow_frame_bg, &[]);
                pass.set_vertex_buffer(0, self.dyn_vb.slice(..));
                pass.draw(0..self.dyn_verts.len() as u32, 0..1);
            }
            for (i, d) in self.draws.iter().enumerate() {
                if d.is_viewmodel || !d.cast_shadow {
                    continue;
                }
                let dyn_off = (i * self.inst_stride) as u32;
                match d.kind {
                    DrawKind::StaticWorldFpm(mid) => {
                        if let Some(mesh) = self.fpm_gpu.get(&mid) {
                            pass.set_pipeline(if d.mirrored {
                                &self.shadow_cooked_cw_pipe
                            } else {
                                &self.shadow_cooked_pipe
                            });
                            pass.set_bind_group(0, &self.shadow_frame_bg, &[]);
                            pass.set_bind_group(1, &self.inst_bg, &[dyn_off]);
                            pass.set_vertex_buffer(0, mesh.vb.slice(..));
                            pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                            for sub in &mesh.submeshes {
                                let mat = self
                                    .resolve_submesh_material(sub, d.material_overrides.as_deref());
                                if mat.cast_shadow {
                                    pass.draw_indexed(
                                        sub.index_start..sub.index_start + sub.index_count,
                                        0,
                                        0..1,
                                    );
                                }
                            }
                        }
                    }
                    DrawKind::StaticWeaponFpa(sid) => {
                        if let Some(mesh) = self.weapon_fpa_gpu.get(&sid) {
                            pass.set_pipeline(&self.shadow_cooked_pipe);
                            pass.set_bind_group(0, &self.shadow_frame_bg, &[]);
                            pass.set_bind_group(1, &self.inst_bg, &[dyn_off]);
                            pass.set_vertex_buffer(0, mesh.vb.slice(..));
                            pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                            for sub in &mesh.submeshes {
                                let mat = self
                                    .resolve_submesh_material(sub, d.material_overrides.as_deref());
                                if mat.cast_shadow {
                                    pass.draw_indexed(
                                        sub.index_start..sub.index_start + sub.index_count,
                                        0,
                                        0..1,
                                    );
                                }
                            }
                        }
                    }
                    DrawKind::SkinnedFpa(sid, pal_slot) => {
                        if let Some(mesh) = self.skinned_fpa_gpu.get(&sid) {
                            let bone_off = (pal_slot * self.bone_stride) as u32;
                            pass.set_pipeline(&self.shadow_skinned_pipe);
                            pass.set_bind_group(0, &self.shadow_frame_bg, &[]);
                            pass.set_bind_group(1, &self.inst_bg, &[dyn_off]);
                            pass.set_bind_group(2, self.fallback_mat.bg.as_ref(), &[]);
                            pass.set_bind_group(3, &self.bone_bg, &[bone_off]);
                            pass.set_vertex_buffer(0, mesh.vb.slice(..));
                            pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                            for sub in &mesh.submeshes {
                                let mat = self
                                    .resolve_submesh_material(sub, d.material_overrides.as_deref());
                                if mat.cast_shadow {
                                    pass.draw_indexed(
                                        sub.index_start..sub.index_start + sub.index_count,
                                        0,
                                        0..1,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // Pass 2: HDR Sky + Real `.fpm`/`.fpa` World + Skinned Characters + Translucent VFX
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Voyager HDR Scene Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            pass.set_pipeline(&self.sky_pipe);
            pass.set_bind_group(0, &self.frame_bg, &[]);
            pass.draw(0..3, 0..1);

            if !self.dyn_verts.is_empty() {
                pass.set_pipeline(&self.opaque_pipe);
                pass.set_bind_group(0, &self.frame_bg, &[]);
                pass.set_vertex_buffer(0, self.dyn_vb.slice(..));
                pass.draw(0..self.dyn_verts.len() as u32, 0..1);
            }

            let mut has_blended_world_subs = false;
            for (i, d) in self.draws.iter().enumerate() {
                if d.is_viewmodel {
                    continue;
                }
                let dyn_off = (i * self.inst_stride) as u32;
                match d.kind {
                    DrawKind::StaticWorldFpm(mid) => {
                        if let Some(mesh) = self.fpm_gpu.get(&mid) {
                            pass.set_pipeline(if d.mirrored {
                                &self.cooked_cw_pipe
                            } else {
                                &self.cooked_pipe
                            });
                            pass.set_bind_group(0, &self.frame_bg, &[]);
                            pass.set_bind_group(1, &self.inst_bg, &[dyn_off]);
                            pass.set_vertex_buffer(0, mesh.vb.slice(..));
                            pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                            for sub in &mesh.submeshes {
                                let mat = self
                                    .resolve_submesh_material(sub, d.material_overrides.as_deref());
                                if mat.blend_kind != MatBlendKind::Opaque {
                                    has_blended_world_subs = true;
                                    continue;
                                }
                                pass.set_bind_group(2, mat.bg.as_ref(), &[]);
                                pass.draw_indexed(
                                    sub.index_start..sub.index_start + sub.index_count,
                                    0,
                                    0..1,
                                );
                            }
                        }
                    }
                    DrawKind::StaticWeaponFpa(sid) => {
                        if let Some(mesh) = self.weapon_fpa_gpu.get(&sid) {
                            pass.set_pipeline(&self.cooked_pipe);
                            pass.set_bind_group(0, &self.frame_bg, &[]);
                            pass.set_bind_group(1, &self.inst_bg, &[dyn_off]);
                            pass.set_vertex_buffer(0, mesh.vb.slice(..));
                            pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                            for sub in &mesh.submeshes {
                                let mat = self
                                    .resolve_submesh_material(sub, d.material_overrides.as_deref());
                                if mat.blend_kind != MatBlendKind::Opaque {
                                    has_blended_world_subs = true;
                                    continue;
                                }
                                pass.set_bind_group(2, mat.bg.as_ref(), &[]);
                                pass.draw_indexed(
                                    sub.index_start..sub.index_start + sub.index_count,
                                    0,
                                    0..1,
                                );
                            }
                        }
                    }
                    DrawKind::SkinnedFpa(sid, pal_slot) => {
                        if let Some(mesh) = self.skinned_fpa_gpu.get(&sid) {
                            let bone_off = (pal_slot * self.bone_stride) as u32;
                            pass.set_pipeline(&self.skinned_pipe);
                            pass.set_bind_group(0, &self.frame_bg, &[]);
                            pass.set_bind_group(1, &self.inst_bg, &[dyn_off]);
                            pass.set_bind_group(3, &self.bone_bg, &[bone_off]);
                            pass.set_vertex_buffer(0, mesh.vb.slice(..));
                            pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                            for sub in &mesh.submeshes {
                                let mat = self
                                    .resolve_submesh_material(sub, d.material_overrides.as_deref());
                                if mat.blend_kind != MatBlendKind::Opaque {
                                    has_blended_world_subs = true;
                                    continue;
                                }
                                pass.set_bind_group(2, mat.bg.as_ref(), &[]);
                                pass.draw_indexed(
                                    sub.index_start..sub.index_start + sub.index_count,
                                    0,
                                    0..1,
                                );
                            }
                        }
                    }
                }
            }

            if has_blended_world_subs {
                for (i, d) in self.draws.iter().enumerate() {
                    if d.is_viewmodel {
                        continue;
                    }
                    let dyn_off = (i * self.inst_stride) as u32;
                    let mesh_opt = match d.kind {
                        DrawKind::StaticWorldFpm(mid) => self.fpm_gpu.get(&mid),
                        DrawKind::StaticWeaponFpa(sid) => self.weapon_fpa_gpu.get(&sid),
                        DrawKind::SkinnedFpa(_, _) => None,
                    };
                    let Some(mesh) = mesh_opt else { continue };
                    for sub in &mesh.submeshes {
                        let mat =
                            self.resolve_submesh_material(sub, d.material_overrides.as_deref());
                        if mat.blend_kind == MatBlendKind::Opaque {
                            continue;
                        }
                        pass.set_pipeline(match mat.blend_kind {
                            MatBlendKind::Additive => &self.cooked_add_pipe,
                            MatBlendKind::AlphaBlend | MatBlendKind::Opaque => {
                                &self.cooked_alpha_pipe
                            }
                        });
                        pass.set_bind_group(0, &self.frame_bg, &[]);
                        pass.set_bind_group(1, &self.inst_bg, &[dyn_off]);
                        pass.set_bind_group(2, mat.bg.as_ref(), &[]);
                        pass.set_vertex_buffer(0, mesh.vb.slice(..));
                        pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(
                            sub.index_start..sub.index_start + sub.index_count,
                            0,
                            0..1,
                        );
                    }
                }
            }

            if !self.trans_verts.is_empty() {
                pass.set_pipeline(&self.translucent_pipe);
                pass.set_bind_group(0, &self.frame_bg, &[]);
                pass.set_vertex_buffer(0, self.trans_vb.slice(..));
                pass.draw(0..self.trans_verts.len() as u32, 0..1);
            }
        }

        // Pass 2v: Soft-Depth Particle & Ribbon HDR VFX Pass
        if sandbox.vfx_sim.particle_count() > 0 {
            self.vfx_gpu
                .copy_scene_depth(&mut encoder, &self._depth_tex);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Voyager Soft VFX Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            self.vfx_gpu.upload_and_draw(
                device,
                queue,
                &mut pass,
                view_proj,
                cam_eye,
                &sandbox.vfx_sim,
            );
        }

        // Pass 2b: Dedicated Anti-Clip 1P Viewmodel Pass (`near = 0.02`, `far = 8.0`, cleared `Depth32Float`)
        let has_vm_draws = self.draws.iter().any(|d| d.is_viewmodel);
        if !self.vm_verts.is_empty() || has_vm_draws {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Voyager 1P Viewmodel Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            if !self.vm_verts.is_empty() {
                pass.set_pipeline(&self.opaque_pipe);
                pass.set_bind_group(0, &self.vm_frame_bg, &[]);
                pass.set_vertex_buffer(0, self.vm_vb.slice(..));
                pass.draw(0..self.vm_verts.len() as u32, 0..1);
            }

            if has_vm_draws {
                pass.set_pipeline(&self.viewmodel_pipe);
                pass.set_bind_group(0, &self.vm_frame_bg, &[]);
                let mut has_vm_blended = false;
                for (i, d) in self.draws.iter().enumerate() {
                    if !d.is_viewmodel {
                        continue;
                    }
                    if let DrawKind::StaticWeaponFpa(sid) = d.kind
                        && let Some(mesh) = self.weapon_fpa_gpu.get(&sid)
                    {
                        let dyn_off = (i * self.inst_stride) as u32;
                        pass.set_bind_group(1, &self.inst_bg, &[dyn_off]);
                        pass.set_vertex_buffer(0, mesh.vb.slice(..));
                        pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                        for sub in &mesh.submeshes {
                            let mat =
                                self.resolve_submesh_material(sub, d.material_overrides.as_deref());
                            if mat.blend_kind != MatBlendKind::Opaque {
                                has_vm_blended = true;
                                continue;
                            }
                            pass.set_bind_group(2, mat.bg.as_ref(), &[]);
                            pass.draw_indexed(
                                sub.index_start..sub.index_start + sub.index_count,
                                0,
                                0..1,
                            );
                        }
                    }
                }
                if has_vm_blended {
                    pass.set_pipeline(&self.viewmodel_add_pipe);
                    pass.set_bind_group(0, &self.vm_frame_bg, &[]);
                    for (i, d) in self.draws.iter().enumerate() {
                        if !d.is_viewmodel {
                            continue;
                        }
                        if let DrawKind::StaticWeaponFpa(sid) = d.kind
                            && let Some(mesh) = self.weapon_fpa_gpu.get(&sid)
                        {
                            let dyn_off = (i * self.inst_stride) as u32;
                            pass.set_bind_group(1, &self.inst_bg, &[dyn_off]);
                            pass.set_vertex_buffer(0, mesh.vb.slice(..));
                            pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                            for sub in &mesh.submeshes {
                                let mat = self
                                    .resolve_submesh_material(sub, d.material_overrides.as_deref());
                                if mat.blend_kind == MatBlendKind::Opaque {
                                    continue;
                                }
                                pass.set_bind_group(2, mat.bg.as_ref(), &[]);
                                pass.draw_indexed(
                                    sub.index_start..sub.index_start + sub.index_count,
                                    0,
                                    0..1,
                                );
                            }
                        }
                    }
                }
            }
        }

        // Pass 3: AgX HDR Filmic Post-Process Grade -> Target
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Voyager AgX Grade Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&self.grade_pipe);
            pass.set_bind_group(0, &self.grade_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Pass 4: Obsidian Voyager HUD (`egui`)
        let scale = pixels_per_point.clamp(0.5, 4.0);
        let logical_size = egui::vec2(self.width as f32 / scale, self.height as f32 / scale);
        let mut raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, logical_size)),
            ..Default::default()
        };
        if let Some(vp) = raw.viewports.get_mut(&egui::ViewportId::ROOT) {
            vp.native_pixels_per_point = Some(scale);
        }
        let scope_optic = sandbox.active_optic();
        let scope_ads = sandbox.active_weapon().ads_alpha;
        let scope_idx = match scope_optic {
            VoyagerOpticSpec::Sniper8x => Some(1u8),
            VoyagerOpticSpec::Variable6x => Some(2u8),
            _ => None,
        };
        let mut full_out = self.egui_ctx.run_ui(raw, |ui| {
            if let Some(sidx) = scope_idx {
                self.scope_overlays
                    .draw(ui.ctx(), ui.max_rect(), sidx, scope_ads);
            }
            paint_voyager_hud(ui, sandbox, cursor_grabbed);
        });
        for (id, changes) in &full_out.textures_delta.set {
            for change in changes {
                self.egui_renderer
                    .update_texture(device, queue, *id, change);
            }
        }
        let desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.width, self.height],
            pixels_per_point: full_out.pixels_per_point,
        };
        let jobs = self
            .egui_ctx
            .tessellate(full_out.shapes, full_out.pixels_per_point);
        let extra = self
            .egui_renderer
            .update_buffers(device, queue, &mut encoder, &jobs, &desc);
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Voyager Obsidian HUD Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            self.egui_renderer
                .render(&mut pass.forget_lifetime(), &jobs, &desc);
        }
        queue.submit(extra.into_iter().chain([encoder.finish()]));
        for id in &full_out.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
        full_out.textures_delta.clear();
    }

    fn alloc_bone_palette(
        &mut self,
        archive: Option<&mut VoyagerSceneArchive>,
        skel_id: u32,
        speed_mps: f32,
        aiming: bool,
        time_s: f64,
        montage: Option<&MontagePlayback>,
    ) -> Option<usize> {
        let mesh_gpu = self.skinned_fpa_gpu.get(&skel_id)?;
        let mut mats = [Mat4::IDENTITY; MAX_BONES];
        if let Some(archive) = archive {
            archive.motion_bank.evaluate_bone_palette_with_montage(
                skel_id,
                &mesh_gpu.skeleton,
                speed_mps,
                aiming,
                time_s,
                montage,
                &mut mats,
            );
        }
        let slot = self.bone_palettes_count;
        self.bone_palettes_count += 1;
        let needed_len = self.bone_palettes_count * self.bone_stride;
        if self.bone_staging.len() < needed_len {
            self.bone_staging.resize(needed_len, 0);
        }
        let mut pal = BonePaletteUniform {
            mats: [[[0.0; 4]; 4]; MAX_BONES],
        };
        for (dst, m) in pal.mats.iter_mut().zip(mats.iter()) {
            *dst = m.to_cols_array_2d();
        }
        let bytes = bytemuck::bytes_of(&pal);
        let off = slot * self.bone_stride;
        self.bone_staging[off..off + bytes.len()].copy_from_slice(bytes);
        Some(slot)
    }

    fn stage_world_entities(
        &mut self,
        sandbox: &mut VoyagerSandbox,
        cam_eye: Vec3,
        cam_rot: Quat,
        view_proj: Mat4,
    ) {
        // Extract 6 view-frustum planes for fast world-mesh culling
        let vp_t = view_proj.transpose();
        let raw_planes = [
            vp_t.w_axis + vp_t.x_axis,
            vp_t.w_axis - vp_t.x_axis,
            vp_t.w_axis + vp_t.y_axis,
            vp_t.w_axis - vp_t.y_axis,
            vp_t.w_axis + vp_t.z_axis,
            vp_t.w_axis - vp_t.z_axis,
        ];
        let planes = raw_planes.map(|p| {
            let len = p.truncate().length().max(1e-6);
            p / len
        });

        // 1. All placed `.umap` static meshes & ISMs (real `.fpm` geometry)
        for pm in &sandbox.placed_meshes {
            let pos = pm.model.w_axis.truncate();
            let d2 = (pos - sandbox.player_pos).length_squared();
            if d2 > 260.0 * 260.0 {
                continue;
            }
            if !self.fpm_gpu.contains_key(&pm.mesh_id) {
                continue;
            }
            // Conservative bounding radius for frustum + shadow culling
            let sx = pm.model.x_axis.truncate().length();
            let sy = pm.model.y_axis.truncate().length();
            let sz = pm.model.z_axis.truncate().length();
            let bound_r = 22.0 * sx.max(sy).max(sz).max(1.0);
            let in_frustum = planes
                .iter()
                .all(|pl| pl.truncate().dot(pos) + pl.w >= -bound_r);
            let in_shadow = pm.cast_shadow && d2 <= (SHADOW_HALF_EXTENT + bound_r).powi(2);
            if !in_frustum && !in_shadow {
                continue;
            }
            self.draws.push(InstanceDrawCmd {
                kind: DrawKind::StaticWorldFpm(pm.mesh_id),
                uniform: CookedInstUniform {
                    model: pm.model.to_cols_array_2d(),
                    tint_meta: pm.tint_override.unwrap_or([-1.0, -1.0, -1.0, -1.0]),
                },
                material_overrides: pm.material_overrides.clone(),
                is_viewmodel: false,
                cast_shadow: pm.cast_shadow,
                mirrored: pm.model.determinant() < 0.0,
            });
        }

        // 2. Loot Spawner Weapon & Melee Displays (`.fpa` floating above `SM_Server` pedestals)
        for (idx, lp) in sandbox.loot_pickups.iter().enumerate() {
            if let Some(sid) = lp.skeletal_id
                && self.weapon_fpa_gpu.contains_key(&sid)
            {
                let bob = (sandbox.time_s * 2.2 + idx as f32 * 0.6).sin() * 0.04;
                let spin = sandbox.time_s * 0.75 + lp.yaw_rad;
                let m = Mat4::from_scale_rotation_translation(
                    Vec3::splat(0.95),
                    Quat::from_rotation_y(spin),
                    lp.pos + Vec3::new(0.0, 0.25 + bob, 0.0),
                );
                self.draws.push(InstanceDrawCmd {
                    kind: DrawKind::StaticWeaponFpa(sid),
                    uniform: CookedInstUniform {
                        model: m.to_cols_array_2d(),
                        tint_meta: [-1.0, -1.0, -1.0, -1.0],
                    },
                    material_overrides: None,
                    is_viewmodel: false,
                    cast_shadow: true,
                    mirrored: false,
                });
            }
        }

        // 3. Placed `.umap` Skeletal Characters & Props (`BP_Merchant`, `SK_Trooper`, `SKM_Quinn` FPSKIN02)
        for (i, sp) in sandbox.placed_skeletal_props.iter().enumerate() {
            if let Some(slot) = self.alloc_bone_palette(
                sandbox.archive.as_mut(),
                sp.skeletal_id,
                sp.speed_mps,
                false,
                f64::from(sandbox.time_s) + i as f64 * 0.35,
                None,
            ) {
                self.draws.push(InstanceDrawCmd {
                    kind: DrawKind::SkinnedFpa(sp.skeletal_id, slot),
                    uniform: CookedInstUniform {
                        model: sp.model.to_cols_array_2d(),
                        tint_meta: [-1.0, -1.0, -1.0, -1.0],
                    },
                    material_overrides: sp.material_overrides.clone(),
                    is_viewmodel: false,
                    cast_shadow: true,
                    mirrored: false,
                });
            }
        }

        // 4. Live Combat Targets (`SK_MannequinMain`, `SK_Trooper`, `SK_Greater_Spider`, `SK_Minibot`, Destructibles, Barrels)
        for (ti, t) in sandbox.targets.iter().enumerate() {
            if !t.alive {
                continue;
            }
            let flash = if t.hit_flash_s > 0.0 { 1.5 } else { 0.0 };
            let hit_tint = if t.hit_flash_s > 0.0 {
                [1.45, 0.65, 0.35, -1.0]
            } else {
                [-1.0, -1.0, -1.0, -1.0]
            };

            if let Some(sid) = t.skeletal_id
                && self.skinned_fpa_gpu.contains_key(&sid)
            {
                let spd = if t.kind == ArenaTargetKind::NighthawkDrone {
                    2.5
                } else {
                    t.vel.with_y(0.0).length()
                };
                let hit_montage = (t.hit_flash_s > 0.0).then(|| MontagePlayback {
                    slot: AnimClipSlot::HitReact,
                    elapsed_s: (0.22 - t.hit_flash_s).max(0.0),
                    duration_s: 0.45,
                    blend_in_s: 0.05,
                    blend_out_s: 0.12,
                });
                if let Some(pal) = self.alloc_bone_palette(
                    sandbox.archive.as_mut(),
                    sid,
                    spd,
                    t.kind == ArenaTargetKind::ArmoredHeavy,
                    f64::from(sandbox.time_s) + ti as f64 * 0.41,
                    hit_montage.as_ref(),
                ) {
                    let feet_pos = if t.kind == ArenaTargetKind::NighthawkDrone {
                        t.pos
                    } else {
                        Vec3::new(t.pos.x, t.feet_y + (t.pos.y - t.anchor.y), t.pos.z)
                    };
                    let scale = if t.kind == ArenaTargetKind::SpiderBoss {
                        1.45
                    } else if t.kind == ArenaTargetKind::ArmoredHeavy {
                        1.14
                    } else {
                        1.0
                    };
                    let rot = Quat::from_rotation_y(t.yaw_rad + FRAC_PI_2);
                    let model =
                        Mat4::from_scale_rotation_translation(Vec3::splat(scale), rot, feet_pos);
                    let armor_tint =
                        if t.kind == ArenaTargetKind::ArmoredHeavy && t.hit_flash_s <= 0.0 {
                            [0.42, 0.56, 0.72, -1.0]
                        } else {
                            hit_tint
                        };
                    self.draws.push(InstanceDrawCmd {
                        kind: DrawKind::SkinnedFpa(sid, pal),
                        uniform: CookedInstUniform {
                            model: model.to_cols_array_2d(),
                            tint_meta: armor_tint,
                        },
                        material_overrides: None,
                        is_viewmodel: false,
                        cast_shadow: true,
                        mirrored: false,
                    });
                }
                if t.kind == ArenaTargetKind::ArmoredHeavy {
                    // Glowing amber weakpoint core indicator above chest for 20x HMG armor crit
                    push_box_to(
                        &mut self.dyn_verts,
                        t.head_pos(),
                        Vec3::new(0.16, 0.14, 0.16),
                        Quat::IDENTITY,
                        [1.0, 0.65, 0.18],
                        0.15,
                        0.2,
                        1.9 + flash,
                        MAT_EMISSIVE_TECH,
                    );
                }
                continue;
            }

            if let Some(mid) = t.mesh_id
                && self.fpm_gpu.contains_key(&mid)
            {
                let barrel_mat_ov: Option<Arc<[u32]>> = match t.kind {
                    ArenaTargetKind::ExplosiveBarrel => Some(Arc::from([6838u32])),
                    ArenaTargetKind::PlasmaBarrel => Some(Arc::from([6839u32])),
                    _ => None,
                };
                let draw_pos = if matches!(
                    t.kind,
                    ArenaTargetKind::ExplosiveBarrel | ArenaTargetKind::PlasmaBarrel
                ) {
                    Vec3::new(t.pos.x, t.feet_y, t.pos.z)
                } else {
                    t.anchor
                };
                self.draws.push(InstanceDrawCmd {
                    kind: DrawKind::StaticWorldFpm(mid),
                    uniform: CookedInstUniform {
                        model: Mat4::from_rotation_translation(
                            Quat::from_rotation_y(t.yaw_rad),
                            draw_pos,
                        )
                        .to_cols_array_2d(),
                        tint_meta: hit_tint,
                    },
                    material_overrides: barrel_mat_ov,
                    is_viewmodel: false,
                    cast_shadow: true,
                    mirrored: false,
                });
                continue;
            }

            // Minimal fallback only if mesh unavailable
            push_box_to(
                &mut self.dyn_verts,
                t.pos,
                Vec3::new(0.35, 0.55, 0.25),
                Quat::IDENTITY,
                [0.45, 0.50, 0.56],
                0.4,
                0.7,
                flash,
                MAT_BRUSHED_STEEL,
            );
        }

        // 5. MountedGun Barrel Heat Indicator (if active/mounted)
        if sandbox.has_mounted_gun || sandbox.mounted {
            let mg_dir = sandbox.mounted_gun.aim_direction();
            let mg_rot = look_quat_from_forward(mg_dir);
            let mg_pivot = sandbox.mounted_gun.position
                + Vec3::new(0.0, sandbox.mounted_gun.muzzle_height_offset_m, 0.0);
            if sandbox.mounted_gun.heat > 0.02 {
                push_cylinder_to(
                    &mut self.dyn_verts,
                    mg_pivot + mg_dir * 0.62,
                    0.04,
                    0.35,
                    mg_rot * Quat::from_rotation_x(FRAC_PI_2),
                    8,
                    if sandbox.mounted_gun.heat_status == HeatStatus::Overheated {
                        [1.0, 0.28, 0.10]
                    } else {
                        [1.0, 0.62, 0.18]
                    },
                    0.2,
                    0.2,
                    sandbox.mounted_gun.heat * 2.5,
                    MAT_EMISSIVE_TECH,
                );
            }
        }

        // 6. Deployables: EnergyBarrier, HealingProbe, TurretCompanion, StickyGrenade
        for bar in &sandbox.abilities.active_barriers {
            let b_rot = look_quat_from_forward(bar.forward);
            push_box_to(
                &mut self.trans_verts,
                bar.center,
                Vec3::new(bar.half_width_m, bar.half_height_m, 0.04),
                b_rot,
                [0.20, 0.88, 1.0],
                0.10,
                0.10,
                1.8,
                MAT_EMISSIVE_TECH,
            );
        }
        for probe in &sandbox.abilities.active_probes {
            let bob = (sandbox.time_s * 3.2).sin() * 0.12;
            let p = probe.position + Vec3::new(0.0, 1.35 + bob, 0.0);
            push_cylinder_to(
                &mut self.dyn_verts,
                p,
                0.22,
                0.14,
                Quat::from_rotation_y(sandbox.time_s * 2.4),
                12,
                [0.22, 0.94, 0.56],
                0.18,
                0.35,
                1.9,
                MAT_EMISSIVE_TECH,
            );
            push_cylinder_to(
                &mut self.trans_verts,
                Vec3::new(probe.position.x, probe.position.y + 0.04, probe.position.z),
                probe.heal_radius_m,
                0.02,
                Quat::IDENTITY,
                24,
                [0.22, 0.94, 0.56],
                0.1,
                0.1,
                1.1,
                MAT_EMISSIVE_TECH,
            );
        }
        for tur in &sandbox.abilities.active_turrets {
            let trot = look_quat_from_forward(tur.aim_direction);
            push_cylinder_to(
                &mut self.dyn_verts,
                tur.position - Vec3::new(0.0, 0.42, 0.0),
                0.20,
                0.42,
                Quat::IDENTITY,
                10,
                [0.22, 0.25, 0.29],
                0.36,
                0.85,
                0.0,
                MAT_BRUSHED_STEEL,
            );
            push_box_to(
                &mut self.dyn_verts,
                tur.position,
                Vec3::new(0.18, 0.14, 0.28),
                trot,
                [0.26, 0.92, 0.62],
                0.25,
                0.70,
                0.75,
                MAT_EMISSIVE_TECH,
            );
        }
        for g in &sandbox.gadgets.active_gadgets {
            if g.detonated {
                continue;
            }
            if self.fpm_gpu.contains_key(&MESH_GRENADE_ID) {
                let model = Mat4::from_scale_rotation_translation(
                    Vec3::splat(2.4),
                    Quat::from_rotation_y(sandbox.time_s * 3.0),
                    g.position + Vec3::new(0.0, 0.08, 0.0),
                );
                self.draws.push(InstanceDrawCmd {
                    kind: DrawKind::StaticWorldFpm(MESH_GRENADE_ID),
                    uniform: CookedInstUniform {
                        model: model.to_cols_array_2d(),
                        tint_meta: [-1.0, -1.0, -1.0, -1.0],
                    },
                    material_overrides: None,
                    is_viewmodel: false,
                    cast_shadow: true,
                    mirrored: false,
                });
            } else {
                push_cylinder_to(
                    &mut self.dyn_verts,
                    g.position + Vec3::new(0.0, 0.08, 0.0),
                    0.12,
                    0.08,
                    Quat::IDENTITY,
                    10,
                    [1.0, 0.36, 0.16],
                    0.25,
                    0.4,
                    2.2,
                    MAT_EMISSIVE_TECH,
                );
            }
        }
        if sandbox.gadgets.cooking_elapsed_s.is_some() {
            let throw_dir = (cam_rot * Vec3::NEG_Z).normalize_or(Vec3::NEG_Z);
            let pts = sandbox.gadgets.predict_throw_arc(
                VoyagerGadgetKind::StickyGrenade,
                cam_eye + throw_dir * 0.55,
                throw_dir,
                22,
                0.08,
            );
            for w in pts.windows(2) {
                push_beam_segment(
                    &mut self.trans_verts,
                    w[0],
                    w[1],
                    0.024,
                    [1.0, 0.58, 0.18],
                    1.6,
                );
            }
        }

        // 7. Real Skinned 3P Voyager Operator (`SKM_Manny` / `SK_Hero`) driven by `.fpclip` poses
        if sandbox.perspective_blend < 0.85 || sandbox.mounted {
            self.stage_3p_operator(sandbox);
        }

        // 8. Dedicated 1P Viewmodel Weapon (real Voyager `.fpa` weapon models, zero clipping!)
        if sandbox.perspective_blend >= 0.35 && !sandbox.mounted {
            self.stage_1p_viewmodel(sandbox, cam_eye, cam_rot);
        }

        // 9. Active Ballistic Tracers & Shockwaves
        for tr in &sandbox.tracers {
            let frac = (tr.remaining_s / tr.duration_s.max(1e-4)).clamp(0.0, 1.0);
            push_beam_segment(
                &mut self.trans_verts,
                tr.start,
                tr.end,
                tr.radius * (0.6 + 0.4 * frac),
                tr.color,
                2.6 * frac,
            );
        }
        for b in &sandbox.bursts {
            let t = 1.0 - (b.remaining_s / b.duration_s.max(1e-4)).clamp(0.0, 1.0);
            let r = b.max_radius * (0.25 + 0.75 * t);
            let alpha = (1.0 - t) * if b.is_shockwave { 0.55 } else { 0.80 };
            push_cylinder_to(
                &mut self.trans_verts,
                b.pos,
                r,
                if b.is_shockwave { 0.18 } else { r * 0.45 },
                Quat::IDENTITY,
                16,
                b.color,
                0.15,
                0.0,
                2.5 * alpha,
                MAT_EMISSIVE_TECH,
            );
        }
    }

    fn stage_3p_operator(&mut self, sandbox: &mut VoyagerSandbox) {
        let base = if sandbox.mounted {
            sandbox.mounted_gun.position - sandbox.mounted_gun.aim_direction() * 0.72
        } else {
            sandbox.player_pos
        };
        let mods = sandbox.stance.modifiers();
        let yaw_q = Quat::from_rotation_y(sandbox.yaw_rad);
        let lean_q = Quat::from_rotation_z(-mods.camera_roll_deg.to_radians() * 0.65);
        let right = yaw_q * Vec3::X;
        let crouch_drop = (PLAYER_EYE_STANDING_M - mods.eye_height_m).max(0.0);
        let feet_pos =
            base + right * mods.lateral_offset_m - Vec3::new(0.0, crouch_drop * 0.35, 0.0);
        let speed = Vec2::new(
            sandbox.stance.locomotion.velocity.x,
            sandbox.stance.locomotion.velocity.z,
        )
        .length();
        let aiming = sandbox.active_weapon().ads_alpha > 0.25;

        let char_sid = if self.skinned_fpa_gpu.contains_key(&SKEL_MANNY_ID) {
            SKEL_MANNY_ID
        } else {
            SKEL_HERO_ID
        };

        let mut drew_skinned = false;
        let player_montage = sandbox.player_montage.clone();
        if let Some(pal_slot) = self.alloc_bone_palette(
            sandbox.archive.as_mut(),
            char_sid,
            speed,
            aiming,
            f64::from(sandbox.time_s),
            Some(&player_montage),
        ) {
            let rot = Quat::from_rotation_y(sandbox.yaw_rad + FRAC_PI_2) * lean_q;
            let model = Mat4::from_rotation_translation(rot, feet_pos);
            self.draws.push(InstanceDrawCmd {
                kind: DrawKind::SkinnedFpa(char_sid, pal_slot),
                uniform: CookedInstUniform {
                    model: model.to_cols_array_2d(),
                    tint_meta: [-1.0, -1.0, -1.0, -1.0],
                },
                material_overrides: None,
                is_viewmodel: false,
                cast_shadow: true,
                mirrored: false,
            });
            drew_skinned = true;
        }

        if !drew_skinned {
            let torso_pos = feet_pos + Vec3::new(0.0, 1.15, 0.0);
            push_box_to(
                &mut self.dyn_verts,
                torso_pos,
                Vec3::new(0.22, 0.30, 0.14),
                yaw_q * lean_q,
                [0.18, 0.22, 0.25],
                0.48,
                0.55,
                0.0,
                MAT_BRUSHED_STEEL,
            );
        }

        // Equipped real Voyager `.fpa` weapon in 3P hands
        if !sandbox.mounted {
            let torso_pos = feet_pos + Vec3::new(0.0, 1.18 - crouch_drop * 0.2, 0.0);
            let w_pos = torso_pos + (yaw_q * lean_q) * Vec3::new(0.24, 0.08, -0.34);
            let w_rot = (yaw_q * lean_q) * Quat::from_rotation_x(sandbox.pitch_rad * 0.7);
            if let Some(sid) = weapon_skeletal_id(sandbox.active_weapon().spec.archetype)
                && self.weapon_fpa_gpu.contains_key(&sid)
            {
                self.draws.push(InstanceDrawCmd {
                    kind: DrawKind::StaticWeaponFpa(sid),
                    uniform: CookedInstUniform {
                        model: Mat4::from_rotation_translation(w_rot, w_pos).to_cols_array_2d(),
                        tint_meta: [-1.0, -1.0, -1.0, -1.0],
                    },
                    material_overrides: None,
                    is_viewmodel: false,
                    cast_shadow: true,
                    mirrored: false,
                });
            }
        }
    }

    /// Rock-solid, zero-clipping 1P weapon rig rendering the real Voyager `.fpa` weapons.
    fn stage_1p_viewmodel(&mut self, sandbox: &VoyagerSandbox, cam_eye: Vec3, cam_rot: Quat) {
        let weapon = sandbox.active_weapon();
        let optic = sandbox.active_optic();
        let ads = weapon.ads_alpha.clamp(0.0, 1.0);
        // Only fade out when full Sniper 8x black scope aperture completely covers viewport
        if matches!(
            optic,
            VoyagerOpticSpec::Sniper8x | VoyagerOpticSpec::Variable6x
        ) && ads >= 0.94
        {
            return;
        }

        let arch = weapon.spec.archetype;
        let ads_smooth = ads * ads * (3.0 - 2.0 * ads);
        let sway_scale = 1.0 - 0.78 * ads_smooth;
        let t = sandbox.time_s;
        let walk_amp = (0.25 + 0.75 * sandbox.move_speed_blend.clamp(0.0, 1.3)) * sway_scale;
        let walk_bob_x = sandbox.walk_phase.sin() * 0.011 * walk_amp;
        let walk_bob_y = (sandbox.walk_phase * 2.0).cos().abs() * -0.009 * walk_amp;
        let idle_x = (t * 1.45).sin() * 0.0028 * sway_scale;
        let idle_y = (t * 2.60).cos() * 0.0022 * sway_scale;
        let sprint_t = sandbox.sprint_blend * (1.0 - ads_smooth);

        let melee_tilt = (sandbox.melee_swing_s / 0.28).clamp(0.0, 1.0);
        let (reload_pos, reload_rot) = match weapon.reload_state {
            VoyagerReloadState::Reloading {
                elapsed_s,
                duration_s,
                ..
            } => {
                viewmodel_reload_transform(arch, (elapsed_s / duration_s.max(0.1)).clamp(0.0, 1.0))
            }
            VoyagerReloadState::Idle => (Vec3::ZERO, Quat::IDENTITY),
        };

        // Exact crisp 1P anchors: `[+0.20, -0.18, -0.45]` hipfire -> `[0.0, -0.088, -0.32]` ADS (optic centered)
        let hip = Vec3::new(0.20, -0.18, -0.45);
        let ads_pos = Vec3::new(0.0, -0.088, -0.32);
        let sprint_offset = Vec3::new(-0.04, -0.045, 0.03) * sprint_t;
        let local_pos = hip.lerp(ads_pos, ads_smooth)
            + sprint_offset
            + reload_pos
            + Vec3::new(
                walk_bob_x + idle_x,
                walk_bob_y + idle_y,
                sandbox.recoil_kick_vis * 0.055,
            );

        let world_pos = cam_eye + cam_rot * local_pos;
        let sprint_rot = Quat::from_euler(
            bevy_math::EulerRot::YXZ,
            0.44 * sprint_t,
            -0.20 * sprint_t,
            0.18 * sprint_t,
        );
        let world_rot = cam_rot
            * sprint_rot
            * reload_rot
            * Quat::from_rotation_x(sandbox.recoil_kick_vis * 0.11)
            * Quat::from_rotation_y(-melee_tilt * 0.85);

        let mut drew_fpa = false;
        if let Some(sid) = weapon_skeletal_id(arch)
            && self.weapon_fpa_gpu.contains_key(&sid)
        {
            let tint = match arch {
                VoyagerWeaponArchetype::Sidearm => [0.85, 0.72, 0.58, -1.0],
                _ => [-1.0, -1.0, -1.0, -1.0],
            };
            self.draws.push(InstanceDrawCmd {
                kind: DrawKind::StaticWeaponFpa(sid),
                uniform: CookedInstUniform {
                    model: Mat4::from_rotation_translation(world_rot, world_pos).to_cols_array_2d(),
                    tint_meta: tint,
                },
                material_overrides: None,
                is_viewmodel: true,
                cast_shadow: false,
                mirrored: false,
            });
            drew_fpa = true;
        }

        if !drew_fpa {
            push_box_to(
                &mut self.vm_verts,
                world_pos,
                Vec3::new(0.025, 0.036, 0.22),
                world_rot,
                [0.20, 0.22, 0.26],
                0.35,
                0.85,
                0.0,
                MAT_BRUSHED_STEEL,
            );
        }
    }

    fn ensure_gpu_buffers(&mut self, device: &wgpu::Device) {
        if self.dyn_verts.len() > self.dyn_vb_cap {
            self.dyn_vb_cap = self.dyn_verts.len().next_power_of_two();
            self.dyn_vb = create_vertex_buf(device, "Dynamic Arena VB", self.dyn_vb_cap);
        }
        if self.vm_verts.len() > self.vm_vb_cap {
            self.vm_vb_cap = self.vm_verts.len().next_power_of_two();
            self.vm_vb = create_vertex_buf(device, "1P Viewmodel VB", self.vm_vb_cap);
        }
        if self.trans_verts.len() > self.trans_vb_cap {
            self.trans_vb_cap = self.trans_verts.len().next_power_of_two();
            self.trans_vb = create_vertex_buf(device, "Translucent VFX VB", self.trans_vb_cap);
        }
        if self.draws.len() > self.inst_cap {
            self.inst_cap = self.draws.len().next_power_of_two();
            let (buf, bg) = create_dyn_uniform_buf(
                device,
                &self.inst_bgl,
                self.inst_cap,
                self.inst_stride,
                std::mem::size_of::<CookedInstUniform>(),
                "Voyager Cooked Inst",
            );
            self.inst_buf = buf;
            self.inst_bg = bg;
        }
        if self.bone_palettes_count > self.bone_cap {
            self.bone_cap = self.bone_palettes_count.next_power_of_two();
            let (buf, bg) = create_dyn_uniform_buf(
                device,
                &self.bone_bgl,
                self.bone_cap,
                self.bone_stride,
                std::mem::size_of::<BonePaletteUniform>(),
                "Voyager Bone Palette",
            );
            self.bone_buf = buf;
            self.bone_bg = bg;
        }
    }
}

fn build_shadow_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    vs_entry: &str,
    vb_layout: wgpu::VertexBufferLayout<'static>,
    front_face: wgpu::FrontFace,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(vs_entry),
            buffers: &[Some(vb_layout)],
            compilation_options: Default::default(),
        },
        fragment: None,
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 2.0,
                clamp: 0.0,
            },
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_hdr_pipeline_ex(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    vs_entry: &str,
    fs_entry: &str,
    vb_layout: wgpu::VertexBufferLayout<'static>,
    front_face: wgpu::FrontFace,
    cull_mode: Option<wgpu::Face>,
    blend: Option<wgpu::BlendState>,
    depth_write_enabled: bool,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(vs_entry),
            buffers: &[Some(vb_layout)],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs_entry),
            targets: &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face,
            cull_mode,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(depth_write_enabled),
            depth_compare: Some(if depth_write_enabled {
                wgpu::CompareFunction::Less
            } else {
                wgpu::CompareFunction::LessEqual
            }),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_hdr_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    vs_entry: &str,
    fs_entry: &str,
    vb_layout: wgpu::VertexBufferLayout<'static>,
    front_face: wgpu::FrontFace,
) -> wgpu::RenderPipeline {
    build_hdr_pipeline_ex(
        device,
        label,
        layout,
        module,
        vs_entry,
        fs_entry,
        vb_layout,
        front_face,
        Some(wgpu::Face::Back),
        None,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_hdr_blended_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    vs_entry: &str,
    fs_entry: &str,
    vb_layout: wgpu::VertexBufferLayout<'static>,
    blend: wgpu::BlendState,
) -> wgpu::RenderPipeline {
    build_hdr_pipeline_ex(
        device,
        label,
        layout,
        module,
        vs_entry,
        fs_entry,
        vb_layout,
        wgpu::FrontFace::Ccw,
        None,
        Some(blend),
        false,
    )
}

fn fallback_tangent_for_normal(n: Vec3) -> Vec3 {
    let ref_v = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    ref_v.cross(n).try_normalize().unwrap_or(Vec3::X)
}

/// Computes orthogonalized MikkTSpace-style vertex tangents (`xyz`) and bitangent sign (`w`).
fn compute_vertex_tangents(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
) -> Vec<[f32; 4]> {
    let nv = positions.len();
    let mut tan1 = vec![Vec3::ZERO; nv];
    let mut tan2 = vec![Vec3::ZERO; nv];

    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= nv || i1 >= nv || i2 >= nv {
            continue;
        }
        let p0 = Vec3::from_array(positions[i0]);
        let p1 = Vec3::from_array(positions[i1]);
        let p2 = Vec3::from_array(positions[i2]);
        let uv0 = uvs[i0];
        let uv1 = uvs[i1];
        let uv2 = uvs[i2];

        let dp1 = p1 - p0;
        let dp2 = p2 - p0;
        let du1 = uv1[0] - uv0[0];
        let dv1 = uv1[1] - uv0[1];
        let du2 = uv2[0] - uv0[0];
        let dv2 = uv2[1] - uv0[1];
        let denom = du1 * dv2 - du2 * dv1;
        if denom.abs() < 1e-8 {
            continue;
        }
        let r = 1.0 / denom;
        let sdir = (dp1 * dv2 - dp2 * dv1) * r;
        let tdir = (dp2 * du1 - dp1 * du2) * r;
        if sdir.is_finite() && tdir.is_finite() {
            tan1[i0] += sdir;
            tan1[i1] += sdir;
            tan1[i2] += sdir;
            tan2[i0] += tdir;
            tan2[i1] += tdir;
            tan2[i2] += tdir;
        }
    }

    (0..nv)
        .map(|i| {
            let n = Vec3::from_array(normals[i])
                .try_normalize()
                .unwrap_or(Vec3::Y);
            let t_raw = tan1[i] - n * n.dot(tan1[i]);
            if let Some(t) = t_raw.try_normalize() {
                let w = if n.cross(t).dot(tan2[i]) < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                [t.x, t.y, t.z, w]
            } else {
                let t = fallback_tangent_for_normal(n);
                [t.x, t.y, t.z, 1.0]
            }
        })
        .collect()
}

fn upload_fpm_to_gpu(
    device: &wgpu::Device,
    mesh: &ParsedFpmMesh,
    mesh_id: u32,
    materials: &MaterialCatalog,
) -> StaticMeshGpu {
    let nv = mesh.positions.len();
    let tangents =
        compute_vertex_tangents(&mesh.positions, &mesh.normals, &mesh.uvs, &mesh.indices);
    let verts: Vec<PropVertex> = (0..nv)
        .map(|vi| {
            PropVertex::with_tangent(
                Vec3::from_array(mesh.positions[vi]),
                Vec3::from_array(mesh.normals[vi]),
                mesh.uvs[vi],
                [1.0, 1.0, 1.0],
                0.5,
                0.0,
                0.0,
                MAT_GENERIC_PBR,
                1.0,
                tangents[vi],
            )
        })
        .collect();

    let label = format!("FPM {mesh_id}");
    let vb = device.create_buffer_init(&BufferInitDescriptor {
        label: Some(&label),
        contents: bytemuck::cast_slice(&verts),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let ib = device.create_buffer_init(&BufferInitDescriptor {
        label: Some(&label),
        contents: bytemuck::cast_slice(&mesh.indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    let submeshes = mesh
        .sections
        .iter()
        .filter(|s| !s.index_range.is_empty())
        .map(|s| GpuSubmesh {
            slot: s.slot,
            default_material_id: materials.resolve_slot_material_id(
                mesh_id,
                s.slot,
                s.material_id,
                None,
            ),
            index_start: s.index_range.start as u32,
            index_count: s.index_range.len() as u32,
        })
        .collect();

    StaticMeshGpu { vb, ib, submeshes }
}

/// Normalizes real Voyager weapon `.fpa` meshes to real-world meters (`~0.65m` rifles, `~0.74m` sniper,
/// `~0.36m` pistol) with `+X` barrel rotated cleanly to `-Z` forward, and rear X-origin preserved so
/// stocks never clip `near = 0.02`.
fn weapon_normalization_matrix(skel_id: u32, aabb_min: Vec3, aabb_max: Vec3) -> Mat4 {
    let span = (aabb_max - aabb_min).max(Vec3::splat(1e-3));
    let target_len = match skel_id {
        SKEL_TWINBLAST_PISTOL_ID => 0.36,
        SKEL_SNIPER_RIFLE_ID => 0.74,
        SKEL_LAUNCHER_ID | SKEL_GRIM_ELECTRIC_ID | SKEL_GRIM_FLAME_ID => 0.68,
        _ => 0.65,
    };
    let scale = target_len / span.x;
    let center_yz = Vec3::new(
        0.0,
        (aabb_min.y + aabb_max.y) * 0.5,
        (aabb_min.z + aabb_max.z) * 0.5,
    );
    // Keep rear stock <= 0.22m behind weapon pivot so ADS z=-0.32 never clips near=0.02
    let rear_scaled = (-aabb_min.x) * scale;
    let x_shift = if rear_scaled > 0.20 {
        (rear_scaled - 0.20) / scale
    } else {
        0.0
    };
    let shift = Vec3::new(x_shift, -center_yz.y, -center_yz.z);
    // +X barrel -> -Z forward, +Y up -> +Y up, +Z right -> +X right
    Mat4::from_scale_rotation_translation(
        Vec3::splat(scale),
        Quat::from_rotation_y(FRAC_PI_2),
        Vec3::ZERO,
    ) * Mat4::from_translation(shift)
}

fn upload_normalized_weapon_fpa(
    device: &wgpu::Device,
    mesh: &ParsedFpaMesh,
    skel_id: u32,
    materials: &MaterialCatalog,
) -> StaticMeshGpu {
    let nv = mesh.positions.len();
    let norm_mat = weapon_normalization_matrix(skel_id, mesh.aabb_min, mesh.aabb_max);
    let nmat = Mat3::from_mat4(norm_mat);
    let mut norm_pos = Vec::with_capacity(nv);
    let mut norm_nrm = Vec::with_capacity(nv);
    for vi in 0..nv {
        let p = norm_mat.transform_point3(Vec3::from_array(mesh.positions[vi]));
        let n = (nmat * Vec3::from_array(mesh.normals[vi]))
            .try_normalize()
            .unwrap_or(Vec3::Y);
        norm_pos.push(p.to_array());
        norm_nrm.push(n.to_array());
    }
    let tangents = compute_vertex_tangents(&norm_pos, &norm_nrm, &mesh.uvs, &mesh.indices);
    let verts: Vec<PropVertex> = (0..nv)
        .map(|vi| {
            PropVertex::with_tangent(
                Vec3::from_array(norm_pos[vi]),
                Vec3::from_array(norm_nrm[vi]),
                mesh.uvs[vi],
                [1.0, 1.0, 1.0],
                0.35,
                0.0,
                0.0,
                MAT_GENERIC_PBR,
                1.0,
                tangents[vi],
            )
        })
        .collect();

    let label = format!("Weapon FPA {skel_id}");
    let vb = device.create_buffer_init(&BufferInitDescriptor {
        label: Some(&label),
        contents: bytemuck::cast_slice(&verts),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let ib = device.create_buffer_init(&BufferInitDescriptor {
        label: Some(&label),
        contents: bytemuck::cast_slice(&mesh.indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    let submeshes = mesh
        .sections
        .iter()
        .filter(|s| !s.index_range.is_empty())
        .map(|s| GpuSubmesh {
            slot: s.slot,
            default_material_id: materials.resolve_slot_material_id(
                skel_id,
                s.slot,
                s.material_id,
                None,
            ),
            index_start: s.index_range.start as u32,
            index_count: s.index_range.len() as u32,
        })
        .collect();

    StaticMeshGpu { vb, ib, submeshes }
}

fn upload_skinned_fpa_to_gpu(
    device: &wgpu::Device,
    mesh: &ParsedFpaMesh,
    skel_id: u32,
    materials: &MaterialCatalog,
) -> SkinnedMeshGpu {
    let nv = mesh.positions.len();
    let tangents =
        compute_vertex_tangents(&mesh.positions, &mesh.normals, &mesh.uvs, &mesh.indices);
    let verts: Vec<SkinnedPropVertex> = (0..nv)
        .map(|vi| {
            let j = mesh.joints[vi];
            SkinnedPropVertex {
                pos: mesh.positions[vi],
                normal: mesh.normals[vi],
                uv: mesh.uvs[vi],
                color_rough: [1.0, 1.0, 1.0, 0.5],
                metal_emissive: [0.0, 0.0, MAT_GENERIC_PBR, 1.0],
                joints0: [j[0], j[1], j[2], j[3]],
                joints1: [j[4], j[5], j[6], j[7]],
                joints2: [j[8], j[9], j[10], j[11]],
                tangent: tangents[vi],
            }
        })
        .collect();

    let label = format!("Skinned FPA {skel_id}");
    let vb = device.create_buffer_init(&BufferInitDescriptor {
        label: Some(&label),
        contents: bytemuck::cast_slice(&verts),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let ib = device.create_buffer_init(&BufferInitDescriptor {
        label: Some(&label),
        contents: bytemuck::cast_slice(&mesh.indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    let submeshes = mesh
        .sections
        .iter()
        .filter(|s| !s.index_range.is_empty())
        .map(|s| GpuSubmesh {
            slot: s.slot,
            default_material_id: materials.resolve_slot_material_id(
                skel_id,
                s.slot,
                s.material_id,
                None,
            ),
            index_start: s.index_range.start as u32,
            index_count: s.index_range.len() as u32,
        })
        .collect();

    SkinnedMeshGpu {
        vb,
        ib,
        submeshes,
        skeleton: mesh.skeleton.clone(),
    }
}

fn upload_1x1_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    rgba: [u8; 4],
    format: wgpu::TextureFormat,
) -> CachedGpuTex {
    upload_rgba8_mipmapped(device, queue, label, 1, 1, &rgba, format, false, false)
}

fn downsample_rgba8_2x(w: u32, h: u32, src: &[u8], is_srgb: bool) -> (u32, u32, Vec<u8>) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![0u8; (nw * nh * 4) as usize];
    for y in 0..nh {
        let sy0 = (y * 2).min(h - 1);
        let sy1 = (y * 2 + 1).min(h - 1);
        for x in 0..nw {
            let sx0 = (x * 2).min(w - 1);
            let sx1 = (x * 2 + 1).min(w - 1);
            let idx = [
                ((sy0 * w + sx0) * 4) as usize,
                ((sy0 * w + sx1) * 4) as usize,
                ((sy1 * w + sx0) * 4) as usize,
                ((sy1 * w + sx1) * 4) as usize,
            ];
            let di = ((y * nw + x) * 4) as usize;
            if is_srgb {
                for c in 0..3 {
                    let sum: u32 = idx
                        .iter()
                        .map(|&i| {
                            let v = u32::from(src[i + c]);
                            v * v
                        })
                        .sum();
                    dst[di + c] = (((sum / 4) as f32).sqrt().round() as u32).min(255) as u8;
                }
                let a_sum: u32 = idx.iter().map(|&i| u32::from(src[i + 3])).sum();
                dst[di + 3] = (a_sum / 4) as u8;
            } else {
                for c in 0..4 {
                    let sum: u32 = idx.iter().map(|&i| u32::from(src[i + c])).sum();
                    dst[di + c] = (sum / 4) as u8;
                }
            }
        }
    }
    (nw, nh, dst)
}

#[allow(clippy::too_many_arguments)]
fn upload_rgba8_mipmapped(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    rgba: &[u8],
    format: wgpu::TextureFormat,
    generate_mips: bool,
    has_alpha_cutout: bool,
) -> CachedGpuTex {
    let is_srgb = format.is_srgb();
    let mip_level_count = if generate_mips {
        width.max(height).ilog2() + 1
    } else {
        1
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    let mut cur_w = width;
    let mut cur_h = height;
    let mut cur_buf: Vec<u8> = Vec::new();
    for mip in 0..mip_level_count {
        let data = if mip == 0 { rgba } else { &cur_buf };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: mip,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(cur_w * 4),
                rows_per_image: Some(cur_h),
            },
            wgpu::Extent3d {
                width: cur_w,
                height: cur_h,
                depth_or_array_layers: 1,
            },
        );
        if mip + 1 < mip_level_count {
            let (nw, nh, next) = downsample_rgba8_2x(cur_w, cur_h, data, is_srgb);
            cur_w = nw;
            cur_h = nh;
            cur_buf = next;
        }
    }
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    CachedGpuTex {
        _tex: tex,
        view,
        has_alpha_cutout,
    }
}

fn decode_png_rgba8(
    path: &Path,
    max_dim: u32,
    is_srgb: bool,
    flip_green_gl_to_dx: bool,
) -> Option<(u32, u32, Vec<u8>, bool)> {
    let img = image::open(path).ok()?.to_rgba8();
    let mut w = img.width().max(1);
    let mut h = img.height().max(1);
    let mut data = img.into_raw();

    // Detect binary/foliage alpha cutouts (both near-0 and near-255 alpha pixels)
    let mut low_a = 0u32;
    let mut high_a = 0u32;
    for px in data.chunks_exact(4).step_by(4) {
        if px[3] < 32 {
            low_a += 1;
        } else if px[3] > 220 {
            high_a += 1;
        }
    }
    let has_cutout = low_a >= 16 && high_a >= 16;

    if flip_green_gl_to_dx {
        for px in data.chunks_exact_mut(4) {
            px[1] = 255 - px[1];
        }
    }
    while w.max(h) > max_dim && w > 1 && h > 1 {
        let (nw, nh, next) = downsample_rgba8_2x(w, h, &data, is_srgb);
        w = nw;
        h = nh;
        data = next;
    }
    Some((w, h, data, has_cutout))
}

type DecodedPngMap = HashMap<(String, u32, bool, bool), (u32, u32, Vec<u8>, bool)>;

fn tex_cache_key(rel_path: &str, max_dim: u32, is_srgb: bool, flip_green_gl_to_dx: bool) -> String {
    format!(
        "{}:{}:{}:{}",
        if is_srgb { "s" } else { "l" },
        if flip_green_gl_to_dx { "fg" } else { "dx" },
        max_dim,
        rel_path
    )
}

fn parallel_decode_png_batch(
    archive_dir: &Path,
    jobs: &[(String, u32, bool, bool)],
) -> DecodedPngMap {
    if jobs.is_empty() {
        return HashMap::new();
    }
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get().clamp(1, 8))
        .min(jobs.len());
    let chunk_size = jobs.len().div_ceil(threads);
    let scene_dir = archive_dir.join("scene");
    let mut results: Vec<Vec<((String, u32, bool, bool), (u32, u32, Vec<u8>, bool))>> =
        vec![Vec::new(); threads];

    std::thread::scope(|s| {
        for (chunk, out_slot) in jobs.chunks(chunk_size).zip(results.iter_mut()) {
            let sd = &scene_dir;
            s.spawn(move || {
                for (rel_path, max_dim, is_srgb, flip_green) in chunk {
                    let full = sd.join(rel_path);
                    if let Some(decoded) = decode_png_rgba8(&full, *max_dim, *is_srgb, *flip_green)
                    {
                        out_slot
                            .push(((rel_path.clone(), *max_dim, *is_srgb, *flip_green), decoded));
                    }
                }
            });
        }
    });

    let mut map = HashMap::with_capacity(jobs.len());
    for batch in results {
        for (k, v) in batch {
            map.insert(k, v);
        }
    }
    map
}

#[allow(clippy::too_many_arguments)]
fn load_or_get_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    archive_dir: &Path,
    rel_path: &str,
    max_dim: u32,
    format: wgpu::TextureFormat,
    flip_green_gl_to_dx: bool,
    decoded_map: &DecodedPngMap,
    tex_cache: &mut HashMap<String, Arc<CachedGpuTex>>,
) -> Option<Arc<CachedGpuTex>> {
    let key = tex_cache_key(rel_path, max_dim, format.is_srgb(), flip_green_gl_to_dx);
    if let Some(cached) = tex_cache.get(&key) {
        return Some(Arc::clone(cached));
    }
    let decoded_owned;
    let (w, h, data, has_cutout) = if let Some(d) = decoded_map.get(&(
        rel_path.to_owned(),
        max_dim,
        format.is_srgb(),
        flip_green_gl_to_dx,
    )) {
        (d.0, d.1, d.2.as_slice(), d.3)
    } else {
        let full_path = archive_dir.join("scene").join(rel_path);
        decoded_owned =
            decode_png_rgba8(&full_path, max_dim, format.is_srgb(), flip_green_gl_to_dx)?;
        (
            decoded_owned.0,
            decoded_owned.1,
            decoded_owned.2.as_slice(),
            decoded_owned.3,
        )
    };
    let uploaded = Arc::new(upload_rgba8_mipmapped(
        device, queue, rel_path, w, h, data, format, true, has_cutout,
    ));
    tex_cache.insert(key, Arc::clone(&uploaded));
    Some(uploaded)
}

#[derive(Debug, Clone, Copy)]
enum OrmChannelLayout {
    Mrs,       // R=Metallic, G=Roughness, B=Specular
    MsrMsk,    // R=Metallic, G=Specular, B=Roughness
    Rsm,       // R=Roughness, G=Specular, B=Metallic
    Orm,       // R=AO, G=Roughness, B=Metallic
    Rm,        // G=Roughness, B=Metallic
    Mr,        // R=Metallic, G=Roughness
    Sr,        // R=Roughness
    AoOnly,    // R=AO
    MetalOnly, // R=Metallic
    RoughOnly, // R=Roughness
    AsAoMask,  // G=AO
    Ignore,
}

fn classify_orm_layout(rel_path: &str) -> OrmChannelLayout {
    let low = rel_path.to_ascii_lowercase();
    if low.contains("asaopmask") || low.contains("asaomask") {
        OrmChannelLayout::AsAoMask
    } else if low.contains("_msr_msk") {
        OrmChannelLayout::MsrMsk
    } else if low.contains("_mrs") || low.contains("_msr.") {
        OrmChannelLayout::Mrs
    } else if low.contains("_rsm") {
        OrmChannelLayout::Rsm
    } else if low.contains("occlusionroughnessmetallic")
        || low.contains("occlusion-roughness-metallic")
        || low.contains("_aorm")
        || low.contains("_orm")
        || low.contains("_arm.")
    {
        OrmChannelLayout::Orm
    } else if low.contains("metallicroughness") || low.contains("_rm.") || low.contains("_rm_v") {
        OrmChannelLayout::Rm
    } else if low.contains("_mr.") {
        OrmChannelLayout::Mr
    } else if low.contains("_sr.") {
        OrmChannelLayout::Sr
    } else if low.contains("occlusion") || low.contains("mixed_ao") || low.contains("_ao.") {
        OrmChannelLayout::AoOnly
    } else if low.contains("metallic") || low.contains("_metal.") {
        OrmChannelLayout::MetalOnly
    } else if low.contains("roughness")
        || low.contains("_r.")
        || low.contains("rubber")
        || low.contains("greycomposite")
    {
        OrmChannelLayout::RoughOnly
    } else {
        OrmChannelLayout::Ignore
    }
}

#[allow(clippy::too_many_arguments)]
fn build_packed_orm_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    archive_dir: &Path,
    mat: &MaterialDefJson,
    max_dim: u32,
    fallback_rough: f32,
    fallback_metal: f32,
    decoded_map: &DecodedPngMap,
    orm_cache: &mut HashMap<OrmPackKey, Arc<CachedGpuTex>>,
) -> Arc<CachedGpuTex> {
    let orm_p = mat.orm_tex.clone();
    let ao_p = mat.extra_textures.get("ao_tex").cloned();
    let rough_p = mat.extra_textures.get("roughness_tex").cloned();
    let metal_p = mat.extra_textures.get("metallic_tex").cloned();
    let msr_p = mat.textures.get("MSR_tex").cloned();

    let fb_r_u8 = (fallback_rough.clamp(0.06, 1.0) * 255.0).round() as u8;
    let fb_m_u8 = (fallback_metal.clamp(0.0, 1.0) * 255.0).round() as u8;
    let key = OrmPackKey {
        orm: orm_p.clone(),
        ao: ao_p.clone(),
        rough: rough_p.clone(),
        metal: metal_p.clone(),
        msr: msr_p.clone(),
        fallback_rough: fb_r_u8,
        fallback_metal: fb_m_u8,
    };
    if let Some(cached) = orm_cache.get(&key) {
        return Arc::clone(cached);
    }

    let mut sources: Vec<(OrmChannelLayout, u32, u32, Vec<u8>)> = Vec::new();
    let mut seen_paths: HashSet<String> = HashSet::new();
    for p in [orm_p, ao_p, rough_p, metal_p, msr_p].into_iter().flatten() {
        if !seen_paths.insert(p.clone()) {
            continue;
        }
        let layout = classify_orm_layout(&p);
        if matches!(layout, OrmChannelLayout::Ignore) {
            continue;
        }
        if let Some((w, h, data, _)) = decoded_map.get(&(p.clone(), max_dim, false, false)) {
            sources.push((layout, *w, *h, data.clone()));
        } else {
            let full = archive_dir.join("scene").join(&p);
            if let Some((w, h, data, _)) = decode_png_rgba8(&full, max_dim, false, false) {
                sources.push((layout, w, h, data));
            }
        }
    }

    if sources.is_empty() {
        let tex = Arc::new(upload_1x1_rgba(
            device,
            queue,
            "ORM 1x1",
            [255, fb_r_u8, fb_m_u8, 255],
            wgpu::TextureFormat::Rgba8Unorm,
        ));
        orm_cache.insert(key, Arc::clone(&tex));
        return tex;
    }

    let out_w = sources.iter().map(|s| s.1).max().unwrap_or(1);
    let out_h = sources.iter().map(|s| s.2).max().unwrap_or(1);
    let mut packed = vec![0u8; (out_w * out_h * 4) as usize];

    for y in 0..out_h {
        for x in 0..out_w {
            let mut ao_opt: Option<u8> = None;
            let mut rough_opt: Option<u8> = None;
            let mut metal_opt: Option<u8> = None;

            for (layout, sw, sh, data) in &sources {
                let sx = (x * sw) / out_w;
                let sy = (y * sh) / out_h;
                let idx = ((sy * sw + sx) * 4) as usize;
                let (r, g, b) = (data[idx], data[idx + 1], data[idx + 2]);
                match layout {
                    OrmChannelLayout::Mrs => {
                        metal_opt.get_or_insert(r);
                        rough_opt.get_or_insert(g);
                    }
                    OrmChannelLayout::MsrMsk => {
                        metal_opt.get_or_insert(r);
                        rough_opt.get_or_insert(b);
                    }
                    OrmChannelLayout::Rsm => {
                        rough_opt.get_or_insert(r);
                        metal_opt.get_or_insert(b);
                    }
                    OrmChannelLayout::Orm => {
                        ao_opt.get_or_insert(r);
                        rough_opt.get_or_insert(g);
                        metal_opt.get_or_insert(b);
                    }
                    OrmChannelLayout::Rm => {
                        rough_opt.get_or_insert(g);
                        metal_opt.get_or_insert(b);
                    }
                    OrmChannelLayout::Mr => {
                        metal_opt.get_or_insert(r);
                        rough_opt.get_or_insert(g);
                    }
                    OrmChannelLayout::Sr | OrmChannelLayout::RoughOnly => {
                        rough_opt.get_or_insert(r);
                    }
                    OrmChannelLayout::AoOnly => {
                        ao_opt.get_or_insert(r);
                    }
                    OrmChannelLayout::MetalOnly => {
                        metal_opt.get_or_insert(r);
                    }
                    OrmChannelLayout::AsAoMask => {
                        ao_opt.get_or_insert(g);
                    }
                    OrmChannelLayout::Ignore => {}
                }
            }

            let di = ((y * out_w + x) * 4) as usize;
            packed[di] = ao_opt.unwrap_or(255);
            packed[di + 1] = rough_opt.unwrap_or(fb_r_u8).max(16);
            packed[di + 2] = metal_opt.unwrap_or(fb_m_u8);
            packed[di + 3] = 255;
        }
    }

    let tex = Arc::new(upload_rgba8_mipmapped(
        device,
        queue,
        &mat.name,
        out_w,
        out_h,
        &packed,
        wgpu::TextureFormat::Rgba8Unorm,
        true,
        false,
    ));
    orm_cache.insert(key, Arc::clone(&tex));
    tex
}

#[allow(clippy::too_many_arguments)]
fn create_gpu_material(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    label: &str,
    albedo: &wgpu::TextureView,
    normal: &wgpu::TextureView,
    orm: &wgpu::TextureView,
    emissive: &wgpu::TextureView,
    uniform: MaterialUniforms,
    blend_kind: MatBlendKind,
    cast_shadow: bool,
) -> GpuMaterial {
    let ubuf = device.create_buffer_init(&BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::bytes_of(&uniform),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bg = Arc::new(device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(albedo),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(normal),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(orm),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(emissive),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: ubuf.as_entire_binding(),
            },
        ],
    }));
    GpuMaterial {
        bg,
        blend_kind,
        cast_shadow,
    }
}

fn is_non_emissive_vfx_mask(rel_path: &str) -> bool {
    let low = rel_path.to_ascii_lowercase();
    low.contains("t_noise")
        || low.contains("smoothnoise")
        || low.contains("tilingnoise")
        || low.contains("dissolve")
        || low.contains("lootpanner")
        || low.contains("msr_msk")
        || low.contains("plankmask")
        || low.contains("glass_2_mask")
}

fn is_genuine_emissive_tex(rel_path: &str, catalog: &MaterialCatalog) -> bool {
    if is_non_emissive_vfx_mask(rel_path) {
        return false;
    }
    if catalog
        .texture_roles
        .get(rel_path)
        .is_some_and(|r| r == "emissive")
    {
        return true;
    }
    let low = rel_path.to_ascii_lowercase();
    low.ends_with("_e.png")
        || low.ends_with("_em.png")
        || low.contains("emissive")
        || low.contains("window_glow")
        || low.contains("monitor")
        || low.contains("arcade")
        || low.contains("streetlight01_m")
        || low.contains("backgroundbuildings_m")
        || low.contains("sightlens")
}

#[allow(clippy::too_many_arguments)]
fn build_gpu_material_from_catalog(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    archive_dir: &Path,
    catalog: &MaterialCatalog,
    mat_id: u32,
    max_dim: u32,
    decoded_map: &DecodedPngMap,
    tex_cache: &mut HashMap<String, Arc<CachedGpuTex>>,
    orm_cache: &mut HashMap<OrmPackKey, Arc<CachedGpuTex>>,
    white_tex: &Arc<CachedGpuTex>,
    flat_normal_tex: &Arc<CachedGpuTex>,
    black_tex: &Arc<CachedGpuTex>,
) -> Arc<GpuMaterial> {
    let Some(mat) = catalog.materials_by_id.get(&mat_id) else {
        return Arc::new(create_gpu_material(
            device,
            layout,
            sampler,
            "MissingMat",
            &white_tex.view,
            &flat_normal_tex.view,
            &white_tex.view,
            &black_tex.view,
            MaterialUniforms {
                base_color: [0.22, 0.23, 0.26, 1.0],
                emissive: [0.0, 0.0, 0.0, 0.0],
                params: [1.0, 0.35, MAT_FLAG_WORLD_GRID as f32, 1.0],
            },
            MatBlendKind::Opaque,
            true,
        ));
    };

    let albedo_gpu = mat.albedo_tex.as_deref().and_then(|p| {
        load_or_get_texture(
            device,
            queue,
            archive_dir,
            p,
            max_dim,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            false,
            decoded_map,
            tex_cache,
        )
    });
    let normal_gpu = mat.normal_tex.as_deref().and_then(|p| {
        let low = p.to_ascii_lowercase();
        let is_gl = low.contains("opengl") || low.contains("normalgl");
        load_or_get_texture(
            device,
            queue,
            archive_dir,
            p,
            max_dim,
            wgpu::TextureFormat::Rgba8Unorm,
            is_gl,
            decoded_map,
            tex_cache,
        )
    });

    // Determine fallback roughness & metallic cleanly
    let is_gunmetal_inst = mat.name.contains("MagGun")
        || mat.name.contains("Carr")
        || mat.name.contains("CAR_")
        || mat.name.contains("CARR");
    let mut fb_rough = mat.roughness.clamp(0.08, 1.0);
    if mat.roughness <= 0.01 && mat.orm_tex.is_some() {
        fb_rough = 0.48;
    }
    if mat.vectors.contains_key("AsphaltColor") {
        fb_rough = 0.86;
    }
    let is_scifi_layer_blend = mat
        .orm_tex
        .as_deref()
        .is_some_and(|p| p.to_ascii_lowercase().ends_with("_sr.png"))
        && (mat.scalars.contains_key("R Metal Int") || mat.scalars.contains_key("R1 Metal Int"));
    let fb_metal = if is_scifi_layer_blend {
        (mat.metallic * 0.45).clamp(0.0, 0.48)
    } else if is_gunmetal_inst && mat.metallic <= 0.05 {
        0.72
    } else {
        mat.metallic.clamp(0.0, 1.0)
    };
    let orm_gpu = build_packed_orm_texture(
        device,
        queue,
        archive_dir,
        mat,
        max_dim,
        fb_rough,
        fb_metal,
        decoded_map,
        orm_cache,
    );

    // Resolve emissive texture & intensity
    let mut em_gpu: Option<Arc<CachedGpuTex>> = None;
    let mut em_rgb = [
        mat.emissive_color[0].max(0.0),
        mat.emissive_color[1].max(0.0),
        mat.emissive_color[2].max(0.0),
    ];
    let em_int = mat.emissive_intensity.unwrap_or(1.0).max(0.0);
    em_rgb = [em_rgb[0] * em_int, em_rgb[1] * em_int, em_rgb[2] * em_int];

    let mut has_real_em_tex = false;
    if let Some(ep) = mat.emissive_tex.as_deref() {
        if is_genuine_emissive_tex(ep, catalog) {
            em_gpu = load_or_get_texture(
                device,
                queue,
                archive_dir,
                ep,
                max_dim,
                wgpu::TextureFormat::Rgba8UnormSrgb,
                false,
                decoded_map,
                tex_cache,
            );
            has_real_em_tex = em_gpu.is_some();
        } else {
            // Non-emissive mask (dissolve/noise/lootpanner/MSR_MSK) -> suppress fake dissolve color
            em_rgb = [0.0, 0.0, 0.0];
        }
    }
    if has_real_em_tex && em_rgb[0].max(em_rgb[1]).max(em_rgb[2]) < 0.02 {
        // Real emissive texture with zeroed parameter (e.g. T_MagGun_Disp_EM, T_PlasmaRifleV2_Emissive, T_BarrelEmissive)
        em_rgb = [1.8, 1.8, 1.8];
    }
    let em_peak = em_rgb[0].max(em_rgb[1]).max(em_rgb[2]);
    if em_peak > 3.5 {
        let target = 3.5 + (em_peak - 3.5).ln_1p() * 0.55;
        let s = target / em_peak;
        em_rgb = [em_rgb[0] * s, em_rgb[1] * s, em_rgb[2] * s];
    }
    let em_view = if let Some(eg) = em_gpu.as_ref() {
        &eg.view
    } else if em_rgb[0].max(em_rgb[1]).max(em_rgb[2]) > 0.01 {
        // Solid emissive color without texture (e.g. M_Emissive fluorescent lights)
        &white_tex.view
    } else {
        &black_tex.view
    };

    // Resolve linear albedo tint safely (avoiding UE dissolve/stripe/grime non-albedo parameter leaks)
    let bc = mat.base_color;
    let albedo_tint = if mat.name == "WorldGridMaterial" {
        [0.22, 0.23, 0.26, 1.0]
    } else if mat.name.contains("Viewcone") {
        [0.35, 0.72, 0.92, 1.0]
    } else if let Some(asphalt) = mat.vectors.get("AsphaltColor") {
        [
            asphalt[0].clamp(0.15, 0.95),
            asphalt[1].clamp(0.15, 0.95),
            asphalt[2].clamp(0.15, 0.95),
            1.0,
        ]
    } else if albedo_gpu.is_some() {
        let mx = bc[0].max(bc[1]).max(bc[2]);
        if mx > 1.2 {
            [1.0, 1.0, 1.0, 1.0]
        } else if is_gunmetal_inst {
            [0.30, 0.32, 0.36, 1.0]
        } else if mx < 0.08 && mat.vectors.contains_key("LightColor") {
            [0.72, 0.72, 0.72, 1.0]
        } else if mx < 0.03 {
            [1.0, 1.0, 1.0, 1.0]
        } else {
            [bc[0].max(0.0), bc[1].max(0.0), bc[2].max(0.0), 1.0]
        }
    } else {
        [
            bc[0].clamp(0.0, 1.0),
            bc[1].clamp(0.0, 1.0),
            bc[2].clamp(0.0, 1.0),
            bc[3].clamp(0.05, 1.0),
        ]
    };

    let blend_mode = mat.blend_mode.as_deref().unwrap_or("BLEND_Opaque");
    let blend_kind = match blend_mode {
        "BLEND_Additive" => MatBlendKind::Additive,
        "BLEND_Translucent" => MatBlendKind::AlphaBlend,
        _ => MatBlendKind::Opaque,
    };

    let mat_low = mat.name.to_ascii_lowercase();
    let is_cutout_surface = mat_low.contains("plant")
        || mat_low.contains("leaf")
        || mat_low.contains("fireescape")
        || mat_low.contains("foliage")
        || mat_low.contains("opacity")
        || mat_low.contains("shopsign")
        || mat_low.contains("typewriter");

    let mut flags = 0u32;
    if mat.name == "WorldGridMaterial" {
        flags |= MAT_FLAG_WORLD_GRID;
    }
    if mat.unlit || blend_kind == MatBlendKind::Additive {
        flags |= MAT_FLAG_UNLIT;
    }
    if mat.masked && is_cutout_surface && albedo_gpu.as_ref().is_some_and(|t| t.has_alpha_cutout) {
        flags |= MAT_FLAG_MASKED;
    }
    if blend_kind != MatBlendKind::Opaque {
        flags |= MAT_FLAG_TRANSLUCENT;
    }

    let normal_scale = mat
        .scalars
        .get("NormalIntensity")
        .or_else(|| mat.scalars.get("Normal Power"))
        .copied()
        .unwrap_or(1.0)
        .clamp(0.35, 1.4);
    let opacity_mult = match blend_kind {
        MatBlendKind::Additive => {
            if mat.name.contains("Viewcone") {
                0.025
            } else {
                0.95
            }
        }
        MatBlendKind::AlphaBlend => {
            if mat.name.contains("Glass") {
                0.28
            } else {
                0.55
            }
        }
        MatBlendKind::Opaque => 1.0,
    };

    let alb_view = albedo_gpu.as_ref().map_or(&white_tex.view, |t| &t.view);
    let nrm_view = normal_gpu
        .as_ref()
        .map_or(&flat_normal_tex.view, |t| &t.view);

    Arc::new(create_gpu_material(
        device,
        layout,
        sampler,
        &mat.name,
        alb_view,
        nrm_view,
        &orm_gpu.view,
        em_view,
        MaterialUniforms {
            base_color: albedo_tint,
            emissive: [em_rgb[0], em_rgb[1], em_rgb[2], 1.0],
            params: [normal_scale, 0.35, flags as f32, opacity_mult],
        },
        blend_kind,
        blend_kind == MatBlendKind::Opaque,
    ))
}

fn create_hdr_targets(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::Texture,
    wgpu::TextureView,
) {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Voyager HDR Color"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Voyager Depth32Float"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
    (hdr_tex, hdr_view, depth_tex, depth_view)
}

fn create_grade_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buf: &wgpu::Buffer,
    hdr_view: &wgpu::TextureView,
    samp: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Voyager Grade BG"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(hdr_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(samp),
            },
        ],
    })
}

fn create_vertex_buf(device: &wgpu::Device, label: &str, cap: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (cap.max(1) * std::mem::size_of::<PropVertex>()) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_dyn_uniform_buf(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    cap: usize,
    stride: usize,
    elem_size: usize,
    label: &str,
) -> (wgpu::Buffer, wgpu::BindGroup) {
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (cap.max(1) * stride) as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &buf,
                offset: 0,
                size: NonZeroU64::new(elem_size as u64),
            }),
        }],
    });
    (buf, bg)
}

#[allow(clippy::too_many_arguments)]
fn push_box_to(
    verts: &mut Vec<PropVertex>,
    center: Vec3,
    half: Vec3,
    rot: Quat,
    color: [f32; 3],
    roughness: f32,
    metallic: f32,
    emissive: f32,
    mat_kind: f32,
) {
    let hx = half.x.abs().max(1e-4);
    let hy = half.y.abs().max(1e-4);
    let hz = half.z.abs().max(1e-4);
    let q = rot.normalize();
    let p = |x: f32, y: f32, z: f32| center + q * Vec3::new(x, y, z);
    let faces = [
        (
            [
                p(-hx, -hy, hz),
                p(hx, -hy, hz),
                p(hx, hy, hz),
                p(-hx, hy, hz),
            ],
            q * Vec3::Z,
        ),
        (
            [
                p(hx, -hy, -hz),
                p(-hx, -hy, -hz),
                p(-hx, hy, -hz),
                p(hx, hy, -hz),
            ],
            q * Vec3::NEG_Z,
        ),
        (
            [
                p(hx, -hy, hz),
                p(hx, -hy, -hz),
                p(hx, hy, -hz),
                p(hx, hy, hz),
            ],
            q * Vec3::X,
        ),
        (
            [
                p(-hx, -hy, -hz),
                p(-hx, -hy, hz),
                p(-hx, hy, hz),
                p(-hx, hy, -hz),
            ],
            q * Vec3::NEG_X,
        ),
        (
            [
                p(-hx, hy, hz),
                p(hx, hy, hz),
                p(hx, hy, -hz),
                p(-hx, hy, -hz),
            ],
            q * Vec3::Y,
        ),
        (
            [
                p(-hx, -hy, -hz),
                p(hx, -hy, -hz),
                p(hx, -hy, hz),
                p(-hx, -hy, hz),
            ],
            q * Vec3::NEG_Y,
        ),
    ];
    const UVS: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    for (c, n) in faces {
        let v0 = PropVertex::new(
            c[0], n, UVS[0], color, roughness, metallic, emissive, mat_kind, 1.0,
        );
        let v1 = PropVertex::new(
            c[1], n, UVS[1], color, roughness, metallic, emissive, mat_kind, 1.0,
        );
        let v2 = PropVertex::new(
            c[2], n, UVS[2], color, roughness, metallic, emissive, mat_kind, 1.0,
        );
        let v3 = PropVertex::new(
            c[3], n, UVS[3], color, roughness, metallic, emissive, mat_kind, 1.0,
        );
        verts.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
    }
}

#[allow(clippy::too_many_arguments)]
fn push_cylinder_to(
    verts: &mut Vec<PropVertex>,
    center: Vec3,
    radius: f32,
    half_len: f32,
    rot: Quat,
    segs: u32,
    color: [f32; 3],
    roughness: f32,
    metallic: f32,
    emissive: f32,
    mat_kind: f32,
) {
    let r = radius.abs().max(1e-4);
    let hl = half_len.abs().max(1e-4);
    let q = rot.normalize();
    let n_segs = segs.max(6);
    let top_n = q * Vec3::Y;
    let bot_n = q * Vec3::NEG_Y;
    let top_c = center + q * Vec3::new(0.0, hl, 0.0);
    let bot_c = center + q * Vec3::new(0.0, -hl, 0.0);
    for i in 0..n_segs {
        let u0 = i as f32 / n_segs as f32;
        let u1 = (i + 1) as f32 / n_segs as f32;
        let a0 = u0 * TAU;
        let a1 = u1 * TAU;
        let r0 = Vec3::new(a0.cos(), 0.0, -a0.sin());
        let r1 = Vec3::new(a1.cos(), 0.0, -a1.sin());
        let n0 = q * r0;
        let n1 = q * r1;
        let b0 = center + q * (r0 * r + Vec3::new(0.0, -hl, 0.0));
        let b1 = center + q * (r1 * r + Vec3::new(0.0, -hl, 0.0));
        let t0 = center + q * (r0 * r + Vec3::new(0.0, hl, 0.0));
        let t1 = center + q * (r1 * r + Vec3::new(0.0, hl, 0.0));
        let vb0 = PropVertex::new(
            b0,
            n0,
            [u0, 0.0],
            color,
            roughness,
            metallic,
            emissive,
            mat_kind,
            1.0,
        );
        let vb1 = PropVertex::new(
            b1,
            n1,
            [u1, 0.0],
            color,
            roughness,
            metallic,
            emissive,
            mat_kind,
            1.0,
        );
        let vt1 = PropVertex::new(
            t1,
            n1,
            [u1, 1.0],
            color,
            roughness,
            metallic,
            emissive,
            mat_kind,
            1.0,
        );
        let vt0 = PropVertex::new(
            t0,
            n0,
            [u0, 1.0],
            color,
            roughness,
            metallic,
            emissive,
            mat_kind,
            1.0,
        );
        verts.extend_from_slice(&[vb0, vb1, vt1, vb0, vt1, vt0]);
        let tc = PropVertex::new(
            top_c,
            top_n,
            [0.5, 0.5],
            color,
            roughness,
            metallic,
            emissive,
            mat_kind,
            1.0,
        );
        let tp0 = PropVertex::new(
            t0,
            top_n,
            [u0, 1.0],
            color,
            roughness,
            metallic,
            emissive,
            mat_kind,
            1.0,
        );
        let tp1 = PropVertex::new(
            t1,
            top_n,
            [u1, 1.0],
            color,
            roughness,
            metallic,
            emissive,
            mat_kind,
            1.0,
        );
        verts.extend_from_slice(&[tc, tp0, tp1]);
        let bc = PropVertex::new(
            bot_c,
            bot_n,
            [0.5, 0.5],
            color,
            roughness,
            metallic,
            emissive,
            mat_kind,
            1.0,
        );
        let bp1 = PropVertex::new(
            b1,
            bot_n,
            [u1, 0.0],
            color,
            roughness,
            metallic,
            emissive,
            mat_kind,
            1.0,
        );
        let bp0 = PropVertex::new(
            b0,
            bot_n,
            [u0, 0.0],
            color,
            roughness,
            metallic,
            emissive,
            mat_kind,
            1.0,
        );
        verts.extend_from_slice(&[bc, bp1, bp0]);
    }
}

fn push_beam_segment(
    verts: &mut Vec<PropVertex>,
    start: Vec3,
    end: Vec3,
    radius: f32,
    color: [f32; 3],
    emissive: f32,
) {
    let delta = end - start;
    let len = delta.length();
    if len < 1e-4 {
        return;
    }
    let dir = delta / len;
    let q = Quat::from_rotation_arc(Vec3::Y, dir);
    push_cylinder_to(
        verts,
        (start + end) * 0.5,
        radius,
        len * 0.5,
        q,
        6,
        color,
        0.1,
        0.0,
        emissive,
        MAT_EMISSIVE_TECH,
    );
}

#[inline]
fn look_quat_from_forward(fwd: Vec3) -> Quat {
    let f = fwd.normalize_or(Vec3::NEG_Z);
    let up_ref = if f.y.abs() > 0.96 { Vec3::X } else { Vec3::Y };
    let r = f.cross(up_ref).normalize_or(Vec3::X);
    let u = r.cross(f);
    Quat::from_mat3(&Mat3::from_cols(r, u, -f))
}

#[inline]
fn mat4_look_at_rh(eye: Vec3, target: Vec3, up: Vec3) -> Mat4 {
    let f = (target - eye).normalize_or(Vec3::NEG_Z);
    let s = f.cross(up).normalize_or(Vec3::X);
    let u = s.cross(f);
    Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    )
}

#[inline]
fn mat4_perspective_rh(fov_y_rad: f32, aspect: f32, z_near: f32, z_far: f32) -> Mat4 {
    let f = 1.0 / (0.5 * fov_y_rad.clamp(0.08, 2.2)).tan();
    let r = z_far / (z_near - z_far);
    Mat4::from_cols(
        Vec4::new(f / aspect.max(1e-4), 0.0, 0.0, 0.0),
        Vec4::new(0.0, f, 0.0, 0.0),
        Vec4::new(0.0, 0.0, r, -1.0),
        Vec4::new(0.0, 0.0, r * z_near, 0.0),
    )
}

#[inline]
fn mat4_orthographic_rh(l: f32, r: f32, b: f32, t: f32, n: f32, f: f32) -> Mat4 {
    let rw = 1.0 / (r - l);
    let rh = 1.0 / (t - b);
    let rd = 1.0 / (n - f);
    Mat4::from_cols(
        Vec4::new(2.0 * rw, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 * rh, 0.0, 0.0),
        Vec4::new(0.0, 0.0, rd, 0.0),
        Vec4::new(-(r + l) * rw, -(t + b) * rh, rd * n, 1.0),
    )
}

// ============================================================================
// 5. Obsidian Voyager HUD & Live Scope Reticles (`egui`)
// ============================================================================

#[inline]
fn with_alpha(c: Color32, a: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a)
}

fn paint_voyager_hud(ui: &egui::Ui, sandbox: &VoyagerSandbox, cursor_grabbed: bool) {
    let rect = ui.max_rect();
    if !rect.is_finite() || rect.width() < 64.0 || rect.height() < 64.0 {
        return;
    }
    let tokens = FernbankBrandTokens::DEFAULT;
    let p = ui.painter();
    let w = sandbox.active_weapon();
    let ads = w.ads_alpha;

    if ads > 0.02 {
        paint_optic_reticle(
            p,
            rect,
            optic_reticle_kind(sandbox.active_optic()),
            ads,
            sandbox.condition.breath_hold_active,
            &tokens,
        );
    }
    if ads < 0.45 {
        let spread_px = (w.current_spread_deg(&sandbox.stance.modifiers()) * 7.5).clamp(6.0, 44.0);
        paint_hip_crosshair(
            p,
            rect.center(),
            if sandbox.mounted {
                VoyagerCrosshairKind::MountedGun
            } else {
                w.spec.crosshair
            },
            spread_px,
            1.0 - ads * 2.2,
            &tokens,
        );
    }

    if let Some(hm) = &sandbox.hitmarker {
        let a = ((hm.remaining_s / 0.20) * 255.0).round() as u8;
        let col = if hm.is_kill {
            Color32::from_rgba_unmultiplied(245, 72, 64, a)
        } else if hm.is_crit {
            with_alpha(tokens.accent_amber, a)
        } else {
            with_alpha(tokens.text_primary, a)
        };
        let c = rect.center();
        let (in_d, out_d) = if hm.is_kill { (6.0, 16.0) } else { (5.0, 12.0) };
        for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            p.line_segment(
                [
                    pos2(c.x + sx * in_d, c.y + sy * in_d),
                    pos2(c.x + sx * out_d, c.y + sy * out_d),
                ],
                Stroke::new(2.2, col),
            );
        }
    }

    // Top-Left Vitals + Energy + Stance + Active Map
    let tl = Rect::from_min_size(
        pos2(rect.left() + 16.0, rect.top() + 14.0),
        vec2(276.0, 128.0),
    );
    p.rect_filled(tl, 8.0, tokens.surface_glass);
    p.rect_stroke(
        tl,
        8.0,
        Stroke::new(1.2, with_alpha(tokens.accent_fern, 110)),
        StrokeKind::Inside,
    );

    let mods = sandbox.stance.modifiers();
    let lean_tag = if mods.camera_roll_deg < -1.5 {
        format!("LEAN L {:.1}°", mods.camera_roll_deg)
    } else if mods.camera_roll_deg > 1.5 {
        format!("LEAN R +{:.1}°", mods.camera_roll_deg)
    } else {
        "CENTER".to_owned()
    };
    let persp_tag = if sandbox.mounted {
        "TURRET"
    } else if sandbox.first_person {
        "1P"
    } else {
        "3P"
    };
    p.text(
        pos2(tl.left() + 12.0, tl.top() + 10.0),
        Align2::LEFT_TOP,
        format!("VOYAGER · {persp_tag} · {lean_tag}"),
        FontId::monospace(11.5),
        tokens.accent_fern,
    );

    paint_hud_bar(
        p,
        Rect::from_min_size(pos2(tl.left() + 12.0, tl.top() + 30.0), vec2(252.0, 15.0)),
        sandbox.hp / sandbox.max_hp.max(1.0),
        format!("HP  {:.0} / {:.0}", sandbox.hp, sandbox.max_hp),
        tokens.accent_fern,
        &tokens,
    );
    paint_hud_bar(
        p,
        Rect::from_min_size(pos2(tl.left() + 12.0, tl.top() + 50.0), vec2(252.0, 15.0)),
        sandbox.abilities.energy_percent(),
        format!(
            "ENERGY  {:.0} / {:.0}",
            sandbox.abilities.energy, sandbox.abilities.max_energy
        ),
        Color32::from_rgb(66, 206, 245),
        &tokens,
    );
    paint_hud_bar(
        p,
        Rect::from_min_size(pos2(tl.left() + 12.0, tl.top() + 70.0), vec2(252.0, 12.0)),
        sandbox.condition.stamina,
        if sandbox.condition.breath_hold_active {
            "BREATH STEADY".to_owned()
        } else {
            format!("STAMINA {:.0}%", sandbox.condition.stamina * 100.0)
        },
        tokens.accent_amber,
        &tokens,
    );
    p.text(
        pos2(tl.left() + 12.0, tl.top() + 88.0),
        Align2::LEFT_TOP,
        format!(
            "MELEE [K]: {}",
            melee_display_name(
                sandbox.melee_controllers[sandbox.active_melee_idx]
                    .spec
                    .kind
            )
        ),
        FontId::monospace(10.0),
        tokens.text_muted,
    );
    p.text(
        pos2(tl.left() + 12.0, tl.top() + 104.0),
        Align2::LEFT_TOP,
        format!("MAP: {} [M / ] Next | F5..F10]", sandbox.active_map_name),
        FontId::monospace(10.5),
        tokens.accent_amber,
    );

    // Top-Center Score / Banner
    let tc = Rect::from_center_size(pos2(rect.center().x, rect.top() + 30.0), vec2(390.0, 32.0));
    p.rect_filled(tc, 8.0, tokens.surface_glass);
    p.rect_stroke(
        tc,
        8.0,
        Stroke::new(1.0, with_alpha(tokens.text_muted, 80)),
        StrokeKind::Inside,
    );
    p.text(
        tc.center(),
        Align2::CENTER_CENTER,
        format!(
            "SCORE {}   ·   KILLS {}   ·   CRITS {}   ·   STREAK ×{}",
            sandbox.score, sandbox.takedowns, sandbox.headshots, sandbox.killstreak
        ),
        FontId::monospace(11.5),
        tokens.text_primary,
    );
    if sandbox.banner_timer_s > 0.0 && !sandbox.banner_msg.is_empty() {
        let ba = ((sandbox.banner_timer_s / 0.4).min(1.0) * 240.0) as u8;
        p.text(
            pos2(rect.center().x, tc.bottom() + 14.0),
            Align2::CENTER_TOP,
            &sandbox.banner_msg,
            FontId::monospace(12.5),
            with_alpha(tokens.accent_amber, ba),
        );
    }

    // Top-Right 10-Weapon Quick Strip
    let tr = Rect::from_min_size(
        pos2(rect.right() - 236.0, rect.top() + 14.0),
        vec2(220.0, 174.0),
    );
    p.rect_filled(tr, 8.0, tokens.surface_glass);
    p.rect_stroke(
        tr,
        8.0,
        Stroke::new(1.0, with_alpha(tokens.text_muted, 80)),
        StrokeKind::Inside,
    );
    for (idx, arch) in PLAYABLE_FIREARMS.iter().enumerate() {
        let active = idx == sandbox.active_weapon_idx;
        let key_num = (idx + 1) % 10;
        let y = tr.top() + 8.0 + idx as f32 * 16.0;
        let col = if active {
            tokens.accent_fern
        } else {
            tokens.text_muted
        };
        p.text(
            pos2(tr.left() + 10.0, y),
            Align2::LEFT_TOP,
            format!(
                "{} [{key_num}] {}",
                if active { "▸" } else { " " },
                arch.display_name()
            ),
            FontId::monospace(10.5),
            col,
        );
    }

    // Bottom-Right Active Weapon, Fire Mode, Ammo (+1), Optic
    let br = Rect::from_min_size(
        pos2(rect.right() - 310.0, rect.bottom() - 122.0),
        vec2(294.0, 106.0),
    );
    p.rect_filled(br, 8.0, tokens.surface_glass);
    p.rect_stroke(
        br,
        8.0,
        Stroke::new(1.2, with_alpha(tokens.accent_amber, 120)),
        StrokeKind::Inside,
    );

    if sandbox.mounted {
        p.text(
            pos2(br.left() + 14.0, br.top() + 12.0),
            Align2::LEFT_TOP,
            "MOUNTED TURRET GUN [X Dismount]",
            FontId::monospace(12.5),
            tokens.accent_amber,
        );
        paint_hud_bar(
            p,
            Rect::from_min_size(pos2(br.left() + 14.0, br.top() + 44.0), vec2(266.0, 18.0)),
            sandbox.mounted_gun.heat,
            format!(
                "BARREL HEAT  {:.0}% ({:?})",
                sandbox.mounted_gun.heat * 100.0,
                sandbox.mounted_gun.heat_status
            ),
            if sandbox.mounted_gun.heat_status == HeatStatus::Overheated {
                Color32::from_rgb(245, 72, 64)
            } else {
                tokens.accent_amber
            },
            &tokens,
        );
    } else {
        p.text(
            pos2(br.left() + 14.0, br.top() + 10.0),
            Align2::LEFT_TOP,
            w.spec.archetype.display_name().to_ascii_uppercase(),
            FontId::monospace(12.5),
            tokens.text_primary,
        );
        let ammo_str = if w.spec.supports_chamber_round {
            let ch = u16::from(w.chambered);
            format!("{}+{ch}  |  {}", w.mag_rounds, w.reserve_ammo)
        } else {
            format!("{}  |  {}", w.mag_rounds, w.reserve_ammo)
        };
        p.text(
            pos2(br.left() + 14.0, br.top() + 34.0),
            Align2::LEFT_TOP,
            ammo_str,
            FontId::monospace(24.0),
            if w.total_loaded_rounds() == 0 {
                Color32::from_rgb(245, 82, 72)
            } else {
                tokens.accent_fern
            },
        );
        p.text(
            pos2(br.right() - 14.0, br.top() + 40.0),
            Align2::RIGHT_TOP,
            format!("[B] {}", fire_mode_label(w.fire_mode)),
            FontId::monospace(12.0),
            tokens.accent_amber,
        );
        p.text(
            pos2(br.left() + 14.0, br.bottom() - 26.0),
            Align2::LEFT_TOP,
            format!("[O] OPTIC: {}", optic_display_name(sandbox.active_optic())),
            FontId::monospace(11.0),
            tokens.text_muted,
        );
        if let VoyagerReloadState::Reloading {
            elapsed_s,
            duration_s,
            tactical,
        } = w.reload_state
        {
            let frac = (elapsed_s / duration_s.max(0.05)).clamp(0.0, 1.0);
            paint_hud_bar(
                p,
                Rect::from_min_size(pos2(br.left() + 14.0, br.bottom() - 12.0), vec2(266.0, 6.0)),
                frac,
                if tactical { "TAC RELOAD" } else { "RELOAD" }.to_owned(),
                tokens.accent_amber,
                &tokens,
            );
        }
    }

    // Bottom-Left Abilities + StickyGrenade
    let bl = Rect::from_min_size(
        pos2(rect.left() + 16.0, rect.bottom() - 116.0),
        vec2(438.0, 100.0),
    );
    p.rect_filled(bl, 8.0, tokens.surface_glass);
    p.rect_stroke(
        bl,
        8.0,
        Stroke::new(1.0, with_alpha(tokens.text_muted, 85)),
        StrokeKind::Inside,
    );

    let abilities = [
        ("Q", "DASH", EnergyAbilityKind::Dash),
        ("E", "BARRIER", EnergyAbilityKind::EnergyBarrier),
        ("H", "PROBE", EnergyAbilityKind::HealingProbe),
        ("F", "SLAM", EnergyAbilityKind::Slam),
        ("T", "TURRET", EnergyAbilityKind::TurretCompanion),
    ];
    for (i, (key, label, kind)) in abilities.iter().enumerate() {
        let card = Rect::from_min_size(
            pos2(bl.left() + 10.0 + i as f32 * 70.0, bl.top() + 10.0),
            vec2(64.0, 80.0),
        );
        let cd = sandbox.abilities.cooldown_remaining(*kind);
        let ready = sandbox.abilities.can_activate(*kind);
        let cost = kind.spec().energy_cost;
        let border = if ready {
            tokens.accent_fern
        } else {
            tokens.text_muted
        };
        p.rect_filled(card, 6.0, with_alpha(tokens.bg_obsidian, 210));
        p.rect_stroke(
            card,
            6.0,
            Stroke::new(1.1, with_alpha(border, 150)),
            StrokeKind::Inside,
        );
        p.text(
            pos2(card.center().x, card.top() + 8.0),
            Align2::CENTER_TOP,
            format!("[{key}]"),
            FontId::monospace(12.0),
            border,
        );
        p.text(
            pos2(card.center().x, card.top() + 26.0),
            Align2::CENTER_TOP,
            *label,
            FontId::monospace(9.5),
            tokens.text_primary,
        );
        let status = if cd > 0.0 {
            format!("{cd:.1}s")
        } else {
            format!("{cost:.0}E")
        };
        p.text(
            pos2(card.center().x, card.bottom() - 10.0),
            Align2::CENTER_BOTTOM,
            status,
            FontId::monospace(10.5),
            if ready {
                Color32::from_rgb(66, 206, 245)
            } else {
                tokens.accent_amber
            },
        );
    }

    let g_card = Rect::from_min_size(pos2(bl.left() + 362.0, bl.top() + 10.0), vec2(66.0, 80.0));
    let g_charges = sandbox.gadgets.charges_of(VoyagerGadgetKind::StickyGrenade);
    p.rect_filled(g_card, 6.0, with_alpha(tokens.bg_obsidian, 210));
    p.rect_stroke(
        g_card,
        6.0,
        Stroke::new(
            1.2,
            with_alpha(
                if g_charges > 0 {
                    tokens.accent_amber
                } else {
                    tokens.text_muted
                },
                165,
            ),
        ),
        StrokeKind::Inside,
    );
    p.text(
        pos2(g_card.center().x, g_card.top() + 8.0),
        Align2::CENTER_TOP,
        "[G]",
        FontId::monospace(12.0),
        tokens.accent_amber,
    );
    p.text(
        pos2(g_card.center().x, g_card.top() + 26.0),
        Align2::CENTER_TOP,
        "STICKY",
        FontId::monospace(9.5),
        tokens.text_primary,
    );
    p.text(
        pos2(g_card.center().x, g_card.bottom() - 10.0),
        Align2::CENTER_BOTTOM,
        if let Some(cook) = sandbox.gadgets.cooking_elapsed_s {
            format!("{:.1}s", (3.0 - cook).max(0.0))
        } else {
            format!("×{g_charges}")
        },
        FontId::monospace(11.5),
        tokens.accent_amber,
    );

    let hint = if cursor_grabbed {
        "[WASD] Move  [M / ]] Next Map  [L] Flashlight  [V] 1P/3P  [1-0/Tab] Weapons  [O] Optic  [R] +1 Reload  [G] Sticky  [Esc] Release"
    } else {
        "CLICK VIEWPORT TO CAPTURE MOUSE LOOK  ·  [M / ]] Next Map  ·  [L] Flashlight  ·  [V] 1P/3P  ·  [1-0/Tab] Weapons  ·  [Esc] Exit"
    };
    let h_rect = Rect::from_center_size(
        pos2(rect.center().x, rect.bottom() - 16.0),
        vec2((rect.width() - 680.0).max(320.0), 22.0),
    );
    if rect.width() >= 920.0 {
        p.rect_filled(h_rect, 6.0, with_alpha(tokens.bg_obsidian, 195));
        p.text(
            h_rect.center(),
            Align2::CENTER_CENTER,
            hint,
            FontId::monospace(10.0),
            tokens.text_muted,
        );
    } else if !cursor_grabbed {
        p.text(
            pos2(rect.center().x, rect.bottom() - 16.0),
            Align2::CENTER_CENTER,
            "CLICK VIEWPORT TO CAPTURE MOUSE",
            FontId::monospace(10.5),
            tokens.accent_amber,
        );
    }
}

fn paint_hud_bar(
    p: &egui::Painter,
    rect: Rect,
    frac: f32,
    label: String,
    fill: Color32,
    tokens: &FernbankBrandTokens,
) {
    let f = frac.clamp(0.0, 1.0);
    p.rect_filled(rect, 3.0, with_alpha(tokens.bg_obsidian, 220));
    if f > 0.005 {
        p.rect_filled(
            Rect::from_min_size(rect.min, vec2(rect.width() * f, rect.height())),
            3.0,
            with_alpha(fill, 215),
        );
    }
    p.text(
        pos2(rect.left() + 6.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        FontId::monospace(10.0),
        tokens.text_primary,
    );
}

fn paint_hip_crosshair(
    p: &egui::Painter,
    c: Pos2,
    kind: VoyagerCrosshairKind,
    spread_px: f32,
    alpha_f: f32,
    tokens: &FernbankBrandTokens,
) {
    let a = (alpha_f.clamp(0.0, 1.0) * 215.0).round() as u8;
    if a < 10 {
        return;
    }
    let col = with_alpha(tokens.text_primary, a);
    let accent = with_alpha(tokens.accent_fern, a);
    let st = Stroke::new(1.6, col);
    match kind {
        VoyagerCrosshairKind::Circle | VoyagerCrosshairKind::Shotgun => {
            p.circle_stroke(c, spread_px.max(12.0), Stroke::new(1.4, col));
            p.circle_filled(c, 2.0, accent);
        }
        VoyagerCrosshairKind::SquareCross => {
            let r = spread_px.max(10.0);
            p.rect_stroke(
                Rect::from_center_size(c, vec2(r * 1.6, r * 1.6)),
                1.0,
                st,
                StrokeKind::Middle,
            );
            p.circle_filled(c, 2.0, with_alpha(tokens.accent_amber, a));
        }
        _ => {
            let g = spread_px;
            let len = 7.0;
            p.line_segment([pos2(c.x - g - len, c.y), pos2(c.x - g, c.y)], st);
            p.line_segment([pos2(c.x + g, c.y), pos2(c.x + g + len, c.y)], st);
            p.line_segment([pos2(c.x, c.y - g - len), pos2(c.x, c.y - g)], st);
            p.line_segment([pos2(c.x, c.y + g), pos2(c.x, c.y + g + len)], st);
            p.circle_filled(c, 1.8, accent);
        }
    }
}

fn paint_optic_reticle(
    p: &egui::Painter,
    rect: Rect,
    optic_kind: u8,
    ads_blend: f32,
    breath_hold: bool,
    tokens: &FernbankBrandTokens,
) {
    let blend = ads_blend.clamp(0.0, 1.0);
    let alpha = (blend * 240.0).round() as u8;
    let center = rect.center();
    let halo = Stroke::new(2.4, with_alpha(tokens.bg_obsidian, (blend * 180.0) as u8));
    let crimson = Color32::from_rgba_unmultiplied(245, 78, 72, alpha);
    let amber = with_alpha(tokens.accent_amber, alpha);
    let fern = with_alpha(tokens.accent_fern, alpha);
    let ivory = with_alpha(tokens.text_primary, alpha);

    match optic_kind {
        0 => {
            p.circle_stroke(
                center,
                11.0,
                Stroke::new(1.2, with_alpha(tokens.text_muted, alpha / 2)),
            );
            p.circle_filled(center, 2.8, with_alpha(tokens.bg_obsidian, alpha));
            p.circle_filled(center, 1.8, fern);
        }
        1 => {
            let r = 24.0;
            p.circle_stroke(
                center,
                r,
                Stroke::new(2.6, with_alpha(tokens.bg_obsidian, (blend * 195.0) as u8)),
            );
            p.circle_stroke(
                center,
                r,
                Stroke::new(1.2, with_alpha(tokens.text_muted, alpha)),
            );
            for (dx, dy) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
                p.line_segment(
                    [
                        pos2(center.x + dx * (r - 5.0), center.y + dy * (r - 5.0)),
                        pos2(center.x + dx * (r - 1.0), center.y + dy * (r - 1.0)),
                    ],
                    Stroke::new(1.4, ivory),
                );
            }
            p.circle_filled(center, 2.2, crimson);
        }
        2 => {
            let r = 30.0;
            p.circle_stroke(center, r, Stroke::new(1.6, crimson));
            for (dx, dy) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
                p.line_segment(
                    [
                        pos2(center.x + dx * (r - 6.0), center.y + dy * (r - 6.0)),
                        pos2(center.x + dx * (r + 4.0), center.y + dy * (r + 4.0)),
                    ],
                    Stroke::new(1.6, crimson),
                );
            }
            p.circle_filled(center, 1.6, crimson);
        }
        3 => {
            let scope_r = (rect.height() * 0.25).clamp(90.0, 170.0);
            p.circle_stroke(
                center,
                scope_r,
                Stroke::new(6.0, with_alpha(tokens.bg_obsidian, (blend * 210.0) as u8)),
            );
            p.circle_stroke(
                center,
                scope_r,
                Stroke::new(1.3, with_alpha(tokens.accent_fern, alpha / 2)),
            );
            let apex = center;
            let lw = pos2(center.x - 8.5, center.y + 9.5);
            let rw = pos2(center.x + 8.5, center.y + 9.5);
            p.line_segment([lw, apex], halo);
            p.line_segment([apex, rw], halo);
            p.line_segment([lw, apex], Stroke::new(2.0, amber));
            p.line_segment([apex, rw], Stroke::new(2.0, amber));
            p.line_segment(
                [
                    pos2(center.x, center.y + 12.0),
                    pos2(center.x, center.y + scope_r * 0.72),
                ],
                Stroke::new(1.3, ivory),
            );
            for (i, hw) in [10.0_f32, 7.5, 5.5].iter().enumerate() {
                let y = center.y + 24.0 + i as f32 * 18.0;
                p.line_segment(
                    [pos2(center.x - hw, y), pos2(center.x + hw, y)],
                    Stroke::new(1.3, ivory),
                );
            }
            p.text(
                pos2(center.x + scope_r - 18.0, center.y - scope_r + 18.0),
                Align2::RIGHT_TOP,
                "4X BDC (24°)",
                FontId::monospace(10.5),
                amber,
            );
        }
        _ => {
            let scope_r = (rect.height() * 0.34).clamp(115.0, 235.0);
            let vig = with_alpha(tokens.bg_obsidian, (blend * 222.0).round() as u8);
            let lw = (center.x - scope_r).max(0.0);
            let rw = (rect.right() - (center.x + scope_r)).max(0.0);
            let th = (center.y - scope_r).max(0.0);
            let bh = (rect.bottom() - (center.y + scope_r)).max(0.0);
            if lw > 0.0 {
                p.rect_filled(
                    Rect::from_min_size(rect.min, vec2(lw, rect.height())),
                    0.0,
                    vig,
                );
            }
            if rw > 0.0 {
                p.rect_filled(
                    Rect::from_min_size(
                        pos2(center.x + scope_r, rect.top()),
                        vec2(rw, rect.height()),
                    ),
                    0.0,
                    vig,
                );
            }
            if th > 0.0 {
                p.rect_filled(
                    Rect::from_min_size(
                        pos2(center.x - scope_r, rect.top()),
                        vec2(scope_r * 2.0, th),
                    ),
                    0.0,
                    vig,
                );
            }
            if bh > 0.0 {
                p.rect_filled(
                    Rect::from_min_size(
                        pos2(center.x - scope_r, center.y + scope_r),
                        vec2(scope_r * 2.0, bh),
                    ),
                    0.0,
                    vig,
                );
            }
            p.circle_stroke(center, scope_r + 18.0, Stroke::new(38.0, vig));
            p.circle_stroke(
                center,
                scope_r,
                Stroke::new(2.0, with_alpha(tokens.text_muted, alpha)),
            );
            let fine = Stroke::new(1.1, ivory);
            p.line_segment(
                [
                    pos2(center.x - scope_r, center.y),
                    pos2(center.x + scope_r, center.y),
                ],
                fine,
            );
            p.line_segment(
                [
                    pos2(center.x, center.y - scope_r),
                    pos2(center.x, center.y + scope_r),
                ],
                fine,
            );
            for step in 1..=4 {
                let d = step as f32 * (scope_r * 0.18);
                p.circle_filled(pos2(center.x + d, center.y), 2.0, ivory);
                p.circle_filled(pos2(center.x - d, center.y), 2.0, ivory);
                p.circle_filled(pos2(center.x, center.y + d), 2.0, ivory);
                p.circle_filled(pos2(center.x, center.y - d), 2.0, ivory);
            }
            p.circle_filled(center, 2.2, fern);
            let label = if breath_hold {
                "8X MIL-DOT 20° [STEADY]"
            } else {
                "8X MIL-DOT 20° [SHIFT HOLD]"
            };
            p.text(
                pos2(center.x, center.y + scope_r - 18.0),
                Align2::CENTER_BOTTOM,
                label,
                FontId::monospace(10.5),
                fern,
            );
        }
    }
}

// ============================================================================
// 6. Windowed Application Loop (`winit` 0.30 + `wgpu 30` Metal)
// ============================================================================

struct VoyagerApp {
    sandbox: VoyagerSandbox,
    input: LiveInputState,
    smoke_frames: Option<u32>,
    presented_frames: u32,
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    config: Option<wgpu::SurfaceConfiguration>,
    renderer: Option<VoyagerRenderer>,
    cursor_grabbed: bool,
    last_frame: Instant,
    accum_dt: f32,
}

impl VoyagerApp {
    fn new(smoke_frames: Option<u32>, map_name: &str) -> Self {
        let sandbox = if map_name == "LevelWeapons" {
            VoyagerSandbox::new()
        } else {
            VoyagerSandbox::with_map(map_name)
        };
        Self {
            sandbox,
            input: LiveInputState::default(),
            smoke_frames,
            presented_frames: 0,
            window: None,
            surface: None,
            device: None,
            queue: None,
            config: None,
            renderer: None,
            cursor_grabbed: false,
            last_frame: Instant::now(),
            accum_dt: 0.0,
        }
    }
}

impl ApplicationHandler for VoyagerApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title(WINDOW_TITLE)
            .with_inner_size(winit::dpi::LogicalSize::new(1440.0, 900.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance
            .create_surface(Arc::clone(&window))
            .expect("create surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal GPU adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Voyager FPS Device"),
            ..Default::default()
        }))
        .expect("GPU device");

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else if caps.present_modes.contains(&wgpu::PresentMode::Immediate) {
            wgpu::PresentMode::Immediate
        } else {
            wgpu::PresentMode::Fifo
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
            color_space: wgpu::SurfaceColorSpace::Auto,
        };
        surface.configure(&device, &config);

        let renderer = VoyagerRenderer::new(&device, &queue, format, width, height)
            .expect("VoyagerRenderer initialization");

        window.request_redraw();
        self.window = Some(window);
        self.surface = Some(surface);
        self.device = Some(device);
        self.queue = Some(queue);
        self.config = Some(config);
        self.renderer = Some(renderer);
        self.last_frame = Instant::now();
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event
            && self.cursor_grabbed
        {
            self.input.mouse_dx += dx as f32;
            self.input.mouse_dy += dy as f32;
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if let (Some(surface), Some(device), Some(config), Some(renderer)) = (
                    &self.surface,
                    &self.device,
                    &mut self.config,
                    &mut self.renderer,
                ) {
                    config.width = new_size.width.max(1);
                    config.height = new_size.height.max(1);
                    surface.configure(device, config);
                    renderer.resize(device, config.width, config.height);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let down = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => {
                        if down && !self.cursor_grabbed {
                            if let Some(win) = &self.window {
                                let _ = win
                                    .set_cursor_grab(CursorGrabMode::Locked)
                                    .or_else(|_| win.set_cursor_grab(CursorGrabMode::Confined));
                                win.set_cursor_visible(false);
                                self.cursor_grabbed = true;
                            }
                        } else {
                            self.input.fire_held = down;
                        }
                    }
                    MouseButton::Right => self.input.ads_held = down,
                    _ => {}
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state,
                        repeat: false,
                        ..
                    },
                ..
            } => {
                let down = state == ElementState::Pressed;
                match code {
                    KeyCode::KeyW | KeyCode::ArrowUp => self.input.forward = down,
                    KeyCode::KeyS | KeyCode::ArrowDown => self.input.backward = down,
                    KeyCode::KeyA | KeyCode::ArrowLeft => self.input.left = down,
                    KeyCode::KeyD | KeyCode::ArrowRight => self.input.right = down,
                    KeyCode::ShiftLeft | KeyCode::ShiftRight => self.input.sprint = down,
                    KeyCode::ControlLeft | KeyCode::ControlRight => self.input.crouch = down,
                    KeyCode::Space if down => self.input.jump_pressed = true,
                    KeyCode::KeyZ => self.input.lean_left = down,
                    KeyCode::KeyC => self.input.lean_right = down,
                    KeyCode::KeyV if down => self.input.toggle_perspective_pressed = true,
                    KeyCode::KeyL if down => {
                        self.sandbox.flashlight_on = !self.sandbox.flashlight_on;
                    }
                    KeyCode::KeyR if down => self.input.reload_pressed = true,
                    KeyCode::KeyB if down => self.input.cycle_fire_mode_pressed = true,
                    KeyCode::KeyO if down => self.input.cycle_optic_pressed = true,
                    KeyCode::Tab if down => self.input.cycle_weapon_pressed = true,
                    KeyCode::Digit1 if down => self.input.select_weapon_slot = Some(0),
                    KeyCode::Digit2 if down => self.input.select_weapon_slot = Some(1),
                    KeyCode::Digit3 if down => self.input.select_weapon_slot = Some(2),
                    KeyCode::Digit4 if down => self.input.select_weapon_slot = Some(3),
                    KeyCode::Digit5 if down => self.input.select_weapon_slot = Some(4),
                    KeyCode::Digit6 if down => self.input.select_weapon_slot = Some(5),
                    KeyCode::Digit7 if down => self.input.select_weapon_slot = Some(6),
                    KeyCode::Digit8 if down => self.input.select_weapon_slot = Some(7),
                    KeyCode::Digit9 if down => self.input.select_weapon_slot = Some(8),
                    KeyCode::Digit0 if down => self.input.select_weapon_slot = Some(9),
                    KeyCode::KeyQ if down => self.input.dash_pressed = true,
                    KeyCode::KeyE if down => self.input.barrier_pressed = true,
                    KeyCode::KeyH if down => self.input.probe_pressed = true,
                    KeyCode::KeyF if down => self.input.slam_pressed = true,
                    KeyCode::KeyT if down => self.input.turret_pressed = true,
                    KeyCode::KeyG => self.input.grenade_held = down,
                    KeyCode::KeyK if down => self.input.melee_pressed = true,
                    KeyCode::KeyJ if down => self.input.cycle_melee_pressed = true,
                    KeyCode::KeyX if down => self.input.toggle_mount_pressed = true,
                    KeyCode::KeyN if down => self.input.resupply_pressed = true,
                    KeyCode::F5 if down => self.input.select_map_name = Some(SHOWCASE_MAPS[0]),
                    KeyCode::F6 if down => self.input.select_map_name = Some(SHOWCASE_MAPS[1]),
                    KeyCode::F7 if down => self.input.select_map_name = Some(SHOWCASE_MAPS[2]),
                    KeyCode::F8 if down => self.input.select_map_name = Some(SHOWCASE_MAPS[3]),
                    KeyCode::F9 if down => self.input.select_map_name = Some(SHOWCASE_MAPS[4]),
                    KeyCode::F10 | KeyCode::KeyM | KeyCode::BracketRight if down => {
                        self.input.cycle_next_map_pressed = true;
                    }
                    KeyCode::Escape if down => {
                        if self.cursor_grabbed {
                            if let Some(win) = &self.window {
                                let _ = win.set_cursor_grab(CursorGrabMode::None);
                                win.set_cursor_visible(true);
                            }
                            self.cursor_grabbed = false;
                            self.input.fire_held = false;
                            self.input.ads_held = false;
                        } else {
                            event_loop.exit();
                        }
                    }
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32().clamp(0.0005, 0.05);
                self.last_frame = now;
                self.accum_dt = (self.accum_dt + dt).min(0.05);
                while self.accum_dt >= VOYAGER_DT {
                    self.sandbox.step_120hz(&mut self.input);
                    self.accum_dt -= VOYAGER_DT;
                }

                let scale = self
                    .window
                    .as_ref()
                    .map_or(1.0, |w| w.scale_factor() as f32);
                if let (Some(surface), Some(device), Some(queue), Some(renderer)) =
                    (&self.surface, &self.device, &self.queue, &mut self.renderer)
                {
                    match surface.get_current_texture() {
                        wgpu::CurrentSurfaceTexture::Success(frame)
                        | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                            let view = frame
                                .texture
                                .create_view(&wgpu::TextureViewDescriptor::default());
                            renderer.render_frame(
                                device,
                                queue,
                                &view,
                                &mut self.sandbox,
                                scale,
                                self.cursor_grabbed,
                            );
                            queue.present(frame);
                            self.presented_frames += 1;
                        }
                        wgpu::CurrentSurfaceTexture::Lost
                        | wgpu::CurrentSurfaceTexture::Outdated => {
                            if let Some(cfg) = &self.config {
                                surface.configure(device, cfg);
                            }
                        }
                        _ => {}
                    }
                }

                if let Some(limit) = self.smoke_frames
                    && self.presented_frames >= limit
                {
                    println!(
                        "[VOYAGER FPS SMOKE] Presented {} frames cleanly (map={}, fpm_gpu={}, weapon_fpa={}, skinned_fpa={}, tex_gpu={}, mat_gpu={}, lights={})",
                        self.presented_frames,
                        self.sandbox.active_map_name,
                        self.renderer.as_ref().map_or(0, |r| r.fpm_gpu.len()),
                        self.renderer.as_ref().map_or(0, |r| r.weapon_fpa_gpu.len()),
                        self.renderer
                            .as_ref()
                            .map_or(0, |r| r.skinned_fpa_gpu.len()),
                        self.renderer.as_ref().map_or(0, |r| r.tex_cache.len()),
                        self.renderer.as_ref().map_or(0, |r| r.mat_cache.len()),
                        self.sandbox.map_lights.len(),
                    );
                    event_loop.exit();
                    return;
                }
                if let Some(win) = &self.window {
                    win.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn save_offscreen_bgra_png(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    w: u32,
    h: u32,
    out_path: &Path,
) -> Result<(), String> {
    let unpadded = w * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded = unpadded.div_ceil(align) * align;
    let rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("PNG Readback"),
        size: u64::from(padded) * u64::from(h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &rb,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);
    let slice = rb.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("poll failed: {e}"))?;
    rx.recv()
        .map_err(|e| format!("recv failed: {e}"))?
        .map_err(|e| format!("map failed: {e}"))?;
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| format!("range: {e}"))?;
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h as usize {
        let src_row = &mapped[y * padded as usize..y * padded as usize + (w * 4) as usize];
        let dst_row = &mut rgba[y * (w * 4) as usize..(y + 1) * (w * 4) as usize];
        for (src_px, dst_px) in src_row.chunks_exact(4).zip(dst_row.chunks_exact_mut(4)) {
            dst_px[0] = src_px[2];
            dst_px[1] = src_px[1];
            dst_px[2] = src_px[0];
            dst_px[3] = 255;
        }
    }
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
    }
    image::save_buffer(out_path, &rgba, w, h, image::ColorType::Rgba8)
        .map_err(|e| format!("png save failed: {e}"))?;
    Ok(())
}

fn run_headless_verify(map_name: &str, capture_dir: Option<&Path>) -> Result<(), String> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|e| format!("No Metal/wgpu GPU adapter found: {e}"))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("Voyager Headless Verify"),
        ..Default::default()
    }))
    .map_err(|e| format!("GPU device init failed: {e}"))?;

    let format = wgpu::TextureFormat::Bgra8UnormSrgb;
    let (w, h) = if capture_dir.is_some() {
        (1280, 720)
    } else {
        (640, 360)
    };
    let mut renderer = VoyagerRenderer::new(&device, &queue, format, w, h)?;
    let mut sandbox = VoyagerSandbox::with_map(map_name);

    let offscreen = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Voyager Offscreen Target"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = offscreen.create_view(&wgpu::TextureViewDescriptor::default());

    if let Some(dir) = capture_dir {
        let shots = [
            (
                "LevelWeapons",
                0usize,
                1usize,
                false,
                0.0_f32,
                -0.05_f32,
                "level_weapons_hip.png",
            ),
            (
                "LevelWeapons",
                0usize,
                2usize,
                true,
                0.35_f32,
                -0.04_f32,
                "level_weapons_ads.png",
            ),
            (
                "LevelWeapons",
                8usize,
                2usize,
                false,
                -0.25_f32,
                -0.04_f32,
                "level_weapons_sniper.png",
            ),
            (
                "LevelScifiHallway",
                0usize,
                2usize,
                false,
                0.0_f32,
                -0.04_f32,
                "level_scifi_hallway.png",
            ),
            (
                "LevelCity",
                7usize,
                2usize,
                false,
                0.2_f32,
                -0.02_f32,
                "level_city.png",
            ),
        ];
        for (mname, wslot, oidx, ads, dyaw, dpitch, fname) in shots {
            sandbox.load_map(mname);
            sandbox.select_weapon(wslot);
            sandbox.optic_idx = oidx;
            let opt = PLAYABLE_OPTICS[oidx];
            sandbox.active_weapon_mut().set_optic(opt);
            sandbox.yaw_rad += dyaw;
            sandbox.pitch_rad = dpitch;
            let mut input = LiveInputState {
                ads_held: ads,
                ..Default::default()
            };
            for _ in 0..36 {
                sandbox.step_120hz(&mut input);
            }
            let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
            renderer.render_frame(&device, &queue, &view, &mut sandbox, 1.0, true);
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(5)),
            });
            if let Some(err) = pollster::block_on(guard.pop()) {
                return Err(format!("GPU validation error on {mname}: {err}"));
            }
            let out_path = dir.join(fname);
            save_offscreen_bgra_png(&device, &queue, &offscreen, w, h, &out_path)?;
            println!(
                "[CAPTURE] {} -> {} (tex={}, orm={}, mat={}, lights={})",
                mname,
                out_path.display(),
                renderer.tex_cache.len(),
                renderer.orm_cache.len(),
                renderer.mat_cache.len(),
                sandbox.map_lights.len(),
            );
        }

        // Additional 3P + Flashlight + FlameThrower + Alien combat shot inside LevelScifiHallway
        sandbox.load_map("LevelScifiHallway");
        sandbox.first_person = false;
        sandbox.perspective_blend = 0.0;
        sandbox.flashlight_on = true;
        sandbox.select_weapon(3); // FlameThrower
        // Advance down the main corridor from PlayerStart while staying inside the hallway walls
        let fwd = sandbox.forward_dir().with_y(0.0).normalize_or(Vec3::NEG_Z);
        sandbox.player_pos += fwd * 10.0;
        sandbox.yaw_rad -= 0.32;
        sandbox.pitch_rad = -0.05;
        let mut combat_input = LiveInputState {
            fire_held: true,
            ..Default::default()
        };
        for _ in 0..32 {
            sandbox.step_120hz(&mut combat_input);
        }
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        renderer.render_frame(&device, &queue, &view, &mut sandbox, 1.0, true);
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(5)),
        });
        if let Some(err) = pollster::block_on(guard.pop()) {
            return Err(format!(
                "GPU validation error on LevelScifiHallway combat: {err}"
            ));
        }
        let combat_path = dir.join("level_scifi_combat.png");
        save_offscreen_bgra_png(&device, &queue, &offscreen, w, h, &combat_path)?;
        println!(
            "[CAPTURE] LevelScifiHallway (3P Flame+Alien) -> {}",
            combat_path.display()
        );
        return Ok(());
    }

    let mut input = LiveInputState::default();
    input.ads_held = true;
    for _ in 0..24 {
        sandbox.step_120hz(&mut input);
    }

    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    renderer.render_frame(&device, &queue, &view, &mut sandbox, 1.0, false);
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: Some(std::time::Duration::from_secs(5)),
    });
    if let Some(err) = pollster::block_on(guard.pop()) {
        return Err(format!("GPU validation error: {err}"));
    }
    let archive_stats = sandbox.archive.as_ref().map_or((0, 0, 0, 0, 0, 0), |a| {
        let fpa_s1 = a.fpa_cache.values().filter(|m| !m.is_fpskin02).count();
        let fpa_s2 = a.fpa_cache.values().filter(|m| m.is_fpskin02).count();
        (
            a.maps.len(),
            a.mesh_index.len(),
            a.skeletal_index.len(),
            a.motion_bank.loaded_count(),
            fpa_s1,
            fpa_s2,
        )
    });
    println!(
        "[VOYAGER FPS VERIFY] map={} maps={} mesh_idx={} skel_idx={} fpclips={} fpskin01={} fpskin02={} fpm_gpu={} weapon_fpa={} skinned_fpa={} tex_gpu={} orm_gpu={} mat_gpu={} lights={}",
        sandbox.active_map_name,
        archive_stats.0,
        archive_stats.1,
        archive_stats.2,
        archive_stats.3,
        archive_stats.4,
        archive_stats.5,
        renderer.fpm_gpu.len(),
        renderer.weapon_fpa_gpu.len(),
        renderer.skinned_fpa_gpu.len(),
        renderer.tex_cache.len(),
        renderer.orm_cache.len(),
        renderer.mat_cache.len(),
        sandbox.map_lights.len(),
    );
    Ok(())
}

fn main() -> Result<(), String> {
    let mut smoke = false;
    let mut verify = false;
    let mut capture_dir: Option<PathBuf> = None;
    let mut map_name = String::from("LevelWeapons");
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--smoke" => smoke = true,
            "--verify" => verify = true,
            "--capture" => {
                let p = args
                    .next()
                    .ok_or_else(|| "Expected output dir after --capture".to_owned())?;
                capture_dir = Some(PathBuf::from(p));
                verify = true;
            }
            "--map" => {
                map_name = args
                    .next()
                    .ok_or_else(|| "Expected map name after --map".to_owned())?;
            }
            "-h" | "--help" => {
                println!(
                    "{WINDOW_TITLE}\n\
                     Usage: voyager_fps [--verify | --smoke] [--capture <dir>] [--map <LevelName>]\n\
                     Controls:\n\
                       LMB: Grab/Fire | RMB: ADS | WASD: Move | Space: Jump/Vault | Shift: Sprint/Breath\n\
                       Z/C: Peek Lean (±11.5°) | V: 1P/3P Toggle (6.0m SpringArm) | 1..0 / Tab: 10 Firearms\n\
                       O: 5 Optics (20° Scope) | B: Fire Mode | R: +1 Tactical Reload | Q/E/H/F/T: Abilities\n\
                       G: StickyGrenade (700 dmg) | K/M: Melee & Cycle | X: MountedGun | N: Resupply\n\
                       F5..F9: Demo Levels (Weapons/ScifiHallway/City/AdvancedAI/Destructibles) | F10: Next Map"
                );
                return Ok(());
            }
            other => return Err(format!("Unknown argument: {other}")),
        }
    }

    if verify {
        return run_headless_verify(&map_name, capture_dir.as_deref());
    }

    let event_loop = EventLoop::new().map_err(|e| format!("EventLoop error: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = VoyagerApp::new(if smoke { Some(5) } else { None }, &map_name);
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("Window loop error: {e}"))
}

// ============================================================================
// 7. Comprehensive Headless Metal, `.umap`/`.fpm`/`.fpa`/`.fpclip` & Combat Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_player::fernbank_brand::audit_fernbank_surface_strings;

    #[test]
    fn headless_metal_hdr_agx_and_egui_pipeline_renders_non_blank_frame() {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("Metal adapter must be available");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Voyager Test Device"),
            ..Default::default()
        }))
        .expect("wgpu device");

        let target_fmt = wgpu::TextureFormat::Bgra8UnormSrgb;
        let (w, h) = (320u32, 180u32);
        let mut renderer = VoyagerRenderer::new(&device, &queue, target_fmt, w, h)
            .expect("VoyagerRenderer should compile on Metal");

        let mut sandbox = VoyagerSandbox::new();
        let out_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Test Target"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: target_fmt,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Exercise LevelWeapons, LevelScifiHallway, LevelCity + 1P/3P + ADS + all 5 optics with 0 Metal validation errors
        let maps_and_optics = [
            ("LevelWeapons", 0, true),
            ("LevelWeapons", 2, true),
            ("LevelWeapons", 4, false),
            ("LevelScifiHallway", 1, true),
            ("LevelCity", 3, true),
        ];
        for (mname, optic_i, fp) in maps_and_optics {
            sandbox.load_map(mname);
            sandbox.optic_idx = optic_i;
            let opt = PLAYABLE_OPTICS[optic_i];
            sandbox.active_weapon_mut().set_optic(opt);
            sandbox.first_person = fp;
            sandbox.perspective_blend = if fp { 1.0 } else { 0.0 };
            let mut inp = LiveInputState {
                ads_held: true,
                lean_left: optic_i % 2 == 0,
                ..Default::default()
            };
            for _ in 0..24 {
                sandbox.step_120hz(&mut inp);
            }
            let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
            renderer.render_frame(&device, &queue, &view, &mut sandbox, 1.0, true);
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(5)),
            });
            assert!(
                pollster::block_on(guard.pop()).is_none(),
                "zero Metal validation errors expected on {mname} optic {optic_i}"
            );
            if sandbox.archive.is_some() {
                assert!(
                    sandbox.map_lights.len() >= 25,
                    "expected >= 25 .umap lights on {mname} (got {})",
                    sandbox.map_lights.len()
                );
            }
        }
        if sandbox.archive.is_some() {
            assert!(
                renderer.tex_cache.len() >= 200,
                "expected >= 200 cached GPU textures across LevelWeapons+LevelScifiHallway+LevelCity (got {})",
                renderer.tex_cache.len()
            );
            assert!(
                renderer.orm_cache.len() >= 100,
                "expected >= 100 cached ORM/metallic/roughness GPU maps (got {})",
                renderer.orm_cache.len()
            );
            assert!(
                renderer.mat_cache.len() >= 150,
                "expected >= 150 bound PBR @group(2) materials (got {})",
                renderer.mat_cache.len()
            );
        }

        // Read back pixels to verify non-blank render
        let unpadded = w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = unpadded.div_ceil(align) * align;
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Readback"),
            size: u64::from(padded) * u64::from(h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            out_tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &rb,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([enc.finish()]);
        let slice = rb.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        rx.recv().expect("recv").expect("map");
        let mapped = slice.get_mapped_range().expect("mapped");
        let non_zero_pixels = mapped
            .chunks_exact(4)
            .filter(|px| px[0] > 8 || px[1] > 8 || px[2] > 8)
            .count();
        assert!(
            non_zero_pixels > 500,
            "rendered frame should not be blank (got {non_zero_pixels} lit pixels)"
        );
    }

    #[test]
    fn real_voyager_umap_fpm_fpa_fpskin01_fpskin02_and_fpclip_load_cleanly() {
        let has_archive = find_voyager_archive_dir().is_some();
        let archive_opt = VoyagerSceneArchive::load();
        if has_archive {
            assert!(
                archive_opt.is_some(),
                "VoyagerSceneArchive::load() must succeed when port_mounts/port-archives/voyager-fps/scene exists"
            );
        }
        let Some(mut archive) = archive_opt else {
            return;
        };
        assert_eq!(
            archive.maps.len(),
            22,
            "expected all 22 extracted .umap maps"
        );
        assert!(
            archive.mesh_index.len() >= 436,
            "expected >= 436 static meshes in mesh-index.json (got {})",
            archive.mesh_index.len()
        );
        assert!(
            archive.skeletal_index.len() >= 99,
            "expected >= 99 skeletal meshes in skeletal-index.json (got {})",
            archive.skeletal_index.len()
        );

        // Parse all 9 Voyager weapon .fpa + characters (FPSKIN01 + FPSKIN02) + Spider + Minibot
        let required_skels = [
            (SKEL_ASSAULT_RIFLE_ID, false),
            (SKEL_TWINBLAST_PISTOL_ID, false),
            (SKEL_GRIM_ELECTRIC_ID, false),
            (SKEL_GRIM_FLAME_ID, false),
            (SKEL_HEAVY_MG_ID, false),
            (SKEL_LAUNCHER_ID, false),
            (SKEL_MURDOCK_SHOTGUN_ID, false),
            (SKEL_PLASMA_RIFLE_ID, false),
            (SKEL_SNIPER_RIFLE_ID, false),
            (SKEL_MANNY_ID, false),
            (SKEL_HERO_ID, false),
            (SKEL_QUINN_ID, true), // FPSKIN02 (80-byte stride, 12 influences)
            (SKEL_MANNEQUIN_MAIN_ID, false),
            (SKEL_SPIDER_ID, false),
            (SKEL_MINIBOT_ID, false),
        ];
        for (sid, expect_skin02) in required_skels {
            let parsed = archive
                .get_or_load_fpa(sid)
                .unwrap_or_else(|| panic!("skeletal/{sid}.fpa must parse cleanly"));
            assert_eq!(
                parsed.is_fpskin02, expect_skin02,
                "FPSKIN format check for {sid}"
            );
            assert!(!parsed.positions.is_empty());
            assert!(!parsed.indices.is_empty());
            assert!(!parsed.skeleton.names.is_empty());

            // Verify weapon normalization places rear stock safely in front of near=0.02 at ADS z=-0.32
            if matches!(
                sid,
                SKEL_ASSAULT_RIFLE_ID
                    | SKEL_TWINBLAST_PISTOL_ID
                    | SKEL_GRIM_ELECTRIC_ID
                    | SKEL_GRIM_FLAME_ID
                    | SKEL_HEAVY_MG_ID
                    | SKEL_LAUNCHER_ID
                    | SKEL_MURDOCK_SHOTGUN_ID
                    | SKEL_PLASMA_RIFLE_ID
                    | SKEL_SNIPER_RIFLE_ID
            ) {
                let m = weapon_normalization_matrix(sid, parsed.aabb_min, parsed.aabb_max);
                let mut max_z = f32::NEG_INFINITY;
                let mut min_z = f32::INFINITY;
                for p in &parsed.positions {
                    let tp = m.transform_point3(Vec3::from_array(*p));
                    max_z = max_z.max(tp.z);
                    min_z = min_z.min(tp.z);
                }
                assert!(
                    max_z < 0.28 && min_z < -0.25,
                    "weapon {sid} normalized Z=[{min_z:.3}..{max_z:.3}] must extend forward (-Z) and stay clear of camera at ADS -0.32"
                );
            }
        }

        // Verify .fpclip skeletal animation sampling for Manny, Soldier, Spider when UE source present
        println!(
            "[ARCHIVE VERIFY] maps={} meshes={} skeletals={} loaded_fpclips={}",
            archive.maps.len(),
            archive.mesh_index.len(),
            archive.skeletal_index.len(),
            archive.motion_bank.loaded_count()
        );
        if find_voyager_ue_root().is_some() {
            assert!(
                archive.motion_bank.loaded_count() >= 8,
                "expected real .fpclip animations loaded when UE source exists (got {})",
                archive.motion_bank.loaded_count()
            );
            let manny = archive.get_or_load_fpa(SKEL_MANNY_ID).unwrap();
            let mut out = [Mat4::IDENTITY; MAX_BONES];
            archive.motion_bank.evaluate_bone_palette(
                SKEL_MANNY_ID,
                &manny.skeleton,
                3.0,
                false,
                0.5,
                &mut out,
            );
            assert!(out.iter().all(|m| m.is_finite()));
        }

        // Verify LevelWeapons, LevelScifiHallway, LevelCity, LevelAdvancedAI, LevelDestructibles loading
        let mut sb = VoyagerSandbox::new();
        for mname in SHOWCASE_MAPS {
            sb.load_map(mname);
            assert_eq!(sb.active_map_name, mname);
            assert!(
                !sb.placed_meshes.is_empty(),
                "{mname} must load placed .fpm meshes"
            );
            assert!(
                sb.collider
                    .ground_height_at(
                        sb.player_pos.x,
                        sb.player_pos.z,
                        sb.player_pos.y + 0.5,
                        sb.player_pos.y - 2.0
                    )
                    .is_some(),
                "{mname} must have solid floor collision under PlayerStart"
            );
            println!(
                "[MAP VERIFY] {mname}: placed_meshes={} loot={} targets={} lights={} col_tris={}",
                sb.placed_meshes.len(),
                sb.loot_pickups.len(),
                sb.targets.len(),
                sb.map_lights.len(),
                sb.collider.tris.len()
            );
        }
    }

    #[test]
    fn exact_voyager_gravity_pitch_clamp_springarm_and_scope_fov() {
        let mut sb = VoyagerSandbox::new();
        assert!((GRAVITY_MPS2 - 18.0).abs() < 1e-4);

        // Pitch clamp [-70°, +65°]
        let mut up_in = LiveInputState {
            mouse_dy: -100_000.0,
            ..Default::default()
        };
        sb.step_120hz(&mut up_in);
        assert!(
            (sb.pitch_rad - PITCH_MAX_RAD).abs() < 1e-3,
            "expected +65° pitch clamp, got {}°",
            sb.pitch_rad.to_degrees()
        );

        let mut dn_in = LiveInputState {
            mouse_dy: 100_000.0,
            ..Default::default()
        };
        sb.step_120hz(&mut dn_in);
        assert!(
            (sb.pitch_rad - PITCH_MIN_RAD).abs() < 1e-3,
            "expected -70° pitch clamp, got {}°",
            sb.pitch_rad.to_degrees()
        );

        // Scope FOV -> 20.0° on Sniper8x full ADS
        sb.pitch_rad = 0.0;
        sb.optic_idx = 4; // Sniper8x
        sb.active_weapon_mut().set_optic(VoyagerOpticSpec::Sniper8x);
        for _ in 0..80 {
            sb.step_120hz(&mut LiveInputState {
                ads_held: true,
                ..Default::default()
            });
        }
        let (_, _, ads_fov, _) = sb.camera_pose();
        assert!(
            (ads_fov - 20.0).abs() < 0.5,
            "expected ActivateScope 20.0° FOV on Sniper8x ADS, got {ads_fov}"
        );

        // 3P SpringArm 6.0m + smooth interpolation
        sb.step_120hz(&mut LiveInputState {
            toggle_perspective_pressed: true,
            ..Default::default()
        });
        assert!(!sb.first_person);
        assert!(
            sb.perspective_blend > 0.5 && sb.perspective_blend < 1.0,
            "1P->3P toggle must interpolate smoothly"
        );
        for _ in 0..120 {
            sb.step_120hz(&mut LiveInputState::default());
        }
        let (cam_3p, _, _, _) = sb.camera_pose();
        let head = sb.player_pos + Vec3::new(0.0, sb.stance.modifiers().eye_height_m, 0.0);
        let dist = (cam_3p - head).length();
        assert!(
            dist >= 0.45 && dist <= 6.4,
            "3P SpringArm must pull back up to 6.0m with collision clamp (got {dist:.2}m)"
        );
    }

    #[test]
    fn all_10_firearms_plus1_reload_optics_peek_lean_and_1p_3p_work_in_sandbox() {
        let mut sb = VoyagerSandbox::new();
        assert_eq!(PLAYABLE_FIREARMS.len(), 10);
        assert!(sb.first_person);

        let mut inp = LiveInputState {
            toggle_perspective_pressed: true,
            ..Default::default()
        };
        sb.step_120hz(&mut inp);
        assert!(!sb.first_person);
        inp.toggle_perspective_pressed = true;
        sb.step_120hz(&mut inp);
        assert!(sb.first_person);

        let mut lean_r = LiveInputState {
            lean_right: true,
            ..Default::default()
        };
        for _ in 0..80 {
            sb.step_120hz(&mut lean_r);
        }
        assert!(
            (sb.stance.modifiers().camera_roll_deg - 11.5).abs() < 0.25,
            "expected +11.5° lean, got {}",
            sb.stance.modifiers().camera_roll_deg
        );

        let mut lean_l = LiveInputState {
            lean_left: true,
            ..Default::default()
        };
        for _ in 0..100 {
            sb.step_120hz(&mut lean_l);
        }
        assert!(
            (sb.stance.modifiers().camera_roll_deg + 11.5).abs() < 0.25,
            "expected -11.5° lean, got {}",
            sb.stance.modifiers().camera_roll_deg
        );

        let mut seen_optics = Vec::new();
        for _ in 0..5 {
            inp.cycle_optic_pressed = true;
            sb.step_120hz(&mut inp);
            seen_optics.push(sb.active_optic());
        }
        for expected in PLAYABLE_OPTICS {
            assert!(
                seen_optics.contains(&expected),
                "missing optic {expected:?}"
            );
        }

        sb.select_weapon(0);
        assert_eq!(sb.active_weapon().total_loaded_rounds(), 30);
        inp.fire_held = true;
        sb.step_120hz(&mut inp);
        inp.fire_held = false;
        assert_eq!(sb.active_weapon().total_loaded_rounds(), 29);
        assert!(sb.active_weapon().chambered);
        inp.reload_pressed = true;
        sb.step_120hz(&mut inp);
        for _ in 0..260 {
            sb.step_120hz(&mut inp);
        }
        assert_eq!(sb.active_weapon().mag_rounds, 30);
        assert!(sb.active_weapon().chambered);
        assert_eq!(sb.active_weapon().total_loaded_rounds(), 31);

        for slot in 0..10 {
            sb.select_weapon(slot);
            let before = sb.active_weapon().shot_sequence;
            for tick in 0..30 {
                let mut f_in = LiveInputState {
                    fire_held: tick == 0 || sb.active_weapon().fire_mode == VoyagerFireMode::Auto,
                    ..Default::default()
                };
                sb.step_120hz(&mut f_in);
            }
            assert!(
                sb.active_weapon().shot_sequence > before,
                "firearm slot {slot} ({:?}) did not fire",
                PLAYABLE_FIREARMS[slot]
            );
        }
    }

    #[test]
    fn hmg_20x_armor_vuln_launcher_splash_energy_abilities_and_sticky_grenade() {
        let mut sb = VoyagerSandbox::new();

        let heavy_idx = sb
            .targets
            .iter()
            .position(|t| t.kind == ArenaTargetKind::ArmoredHeavy)
            .expect("ArmoredHeavy target");
        let heavy_pos = sb.targets[heavy_idx].head_pos();
        let eye = sb.camera_pose().0;
        let to_heavy = (heavy_pos - eye).normalize();
        sb.yaw_rad = (-to_heavy.x).atan2(-to_heavy.z);
        sb.pitch_rad = to_heavy.y.asin().clamp(PITCH_MIN_RAD, PITCH_MAX_RAD);
        sb.select_weapon(4);
        for _ in 0..30 {
            sb.step_120hz(&mut LiveInputState {
                ads_held: true,
                ..Default::default()
            });
        }
        let eye_ads = sb.camera_pose().0;
        let to_heavy_ads = (heavy_pos - eye_ads).normalize();
        sb.yaw_rad = (-to_heavy_ads.x).atan2(-to_heavy_ads.z);
        sb.pitch_rad = to_heavy_ads.y.asin().clamp(PITCH_MIN_RAD, PITCH_MAX_RAD);
        let hp_before = sb.targets[heavy_idx].hp;
        for tick in 0..45 {
            let mut inp = LiveInputState {
                ads_held: true,
                fire_held: tick < 2,
                ..Default::default()
            };
            sb.step_120hz(&mut inp);
        }
        assert!(
            sb.targets[heavy_idx].hp <= hp_before - 500.0,
            "HMG should deal ~600 20x armor vuln dmg (before={hp_before}, after={})",
            sb.targets[heavy_idx].hp
        );

        sb.select_weapon(5);
        sb.targets[heavy_idx].hp = 650.0;
        sb.targets[heavy_idx].alive = true;
        let heavy_aim = sb.targets[heavy_idx].pos;
        let eye2 = sb.camera_pose().0;
        let to_h2 = (heavy_aim - eye2).normalize();
        sb.yaw_rad = (-to_h2.x).atan2(-to_h2.z);
        sb.pitch_rad = to_h2.y.asin().clamp(PITCH_MIN_RAD, PITCH_MAX_RAD);
        let mut max_knockback_vel = 0.0_f32;
        for tick in 0..150 {
            let mut inp = LiveInputState {
                fire_held: tick == 0,
                ..Default::default()
            };
            sb.step_120hz(&mut inp);
            max_knockback_vel = max_knockback_vel.max(sb.targets[heavy_idx].vel.length());
        }
        assert!(
            (sb.targets[heavy_idx].hp - (650.0 - 333.0)).abs() < 2.0,
            "Launcher rocket should deal ~333 splash damage without double counting (hp={})",
            sb.targets[heavy_idx].hp
        );
        assert!(
            max_knockback_vel > 10.0,
            "Launcher 70k radial impulse must impart knockback velocity (peak={max_knockback_vel})"
        );

        sb.abilities.energy = 100.0;
        let start_pos = sb.player_pos;
        let mut dash_in = LiveInputState {
            dash_pressed: true,
            ..Default::default()
        };
        sb.step_120hz(&mut dash_in);
        assert!(
            (sb.player_pos - start_pos).length() > 1.5,
            "Q Dash must displace player"
        );

        sb.abilities.energy = 100.0;
        let mut bar_in = LiveInputState {
            barrier_pressed: true,
            ..Default::default()
        };
        sb.step_120hz(&mut bar_in);
        assert_eq!(sb.abilities.active_barriers.len(), 1);

        sb.abilities.energy = 100.0;
        sb.hp = 400.0;
        let mut probe_in = LiveInputState {
            probe_pressed: true,
            ..Default::default()
        };
        sb.step_120hz(&mut probe_in);
        assert_eq!(sb.abilities.active_probes.len(), 1);
        for _ in 0..80 {
            sb.step_120hz(&mut LiveInputState::default());
        }
        assert!(sb.hp > 400.0, "H HealingProbe must heal player");

        sb.abilities.energy = 100.0;
        let mut turret_in = LiveInputState {
            turret_pressed: true,
            ..Default::default()
        };
        sb.step_120hz(&mut turret_in);
        assert_eq!(sb.abilities.active_turrets.len(), 1);

        sb.abilities.energy = 100.0;
        let mut slam_in = LiveInputState {
            slam_pressed: true,
            ..Default::default()
        };
        sb.step_120hz(&mut slam_in);
        assert!(sb.abilities.cooldown_remaining(EnergyAbilityKind::Slam) > 4.0);

        sb.targets[heavy_idx].hp = 900.0;
        sb.targets[heavy_idx].alive = true;
        sb.targets[heavy_idx].pos = sb.targets[heavy_idx].anchor;
        let to_g = (sb.targets[heavy_idx].pos - sb.camera_pose().0).normalize();
        sb.yaw_rad = (-to_g.x).atan2(-to_g.z);
        sb.pitch_rad = to_g.y.asin().clamp(PITCH_MIN_RAD, PITCH_MAX_RAD);
        sb.gadgets.charges[VoyagerGadgetKind::StickyGrenade.slot_index()] = 2;
        let mut g_hold = LiveInputState {
            grenade_held: true,
            ..Default::default()
        };
        for _ in 0..10 {
            sb.step_120hz(&mut g_hold);
        }
        let mut g_rel = LiveInputState::default();
        sb.step_120hz(&mut g_rel);
        assert_eq!(sb.gadgets.active_gadgets.len(), 1);
        let mut saw_stuck_zero_bounce = false;
        for _ in 0..400 {
            sb.step_120hz(&mut g_rel);
            if let Some(g) = sb.gadgets.active_gadgets.first()
                && g.stuck
            {
                assert_eq!(g.bounces, 0, "StickyGrenade must have 0 bounces");
                saw_stuck_zero_bounce = true;
            }
        }
        assert!(
            saw_stuck_zero_bounce,
            "StickyGrenade must stick on contact with 0 bounces"
        );

        sb.player_pos = sb.mounted_gun.position + Vec3::new(0.0, 0.0, 1.0);
        let mut mount_in = LiveInputState {
            toggle_mount_pressed: true,
            ..Default::default()
        };
        sb.step_120hz(&mut mount_in);
        assert!(sb.mounted);
        let mut m_fire = LiveInputState {
            fire_held: true,
            ..Default::default()
        };
        for _ in 0..15 {
            sb.step_120hz(&mut m_fire);
        }
        assert!(sb.mounted_gun.shot_sequence > 0);
        sb.step_120hz(&mut LiveInputState {
            toggle_mount_pressed: true,
            ..Default::default()
        });
        assert!(!sb.mounted);

        for _ in 0..7 {
            sb.step_120hz(&mut LiveInputState {
                melee_pressed: true,
                cycle_melee_pressed: true,
                ..Default::default()
            });
        }
    }

    #[test]
    fn hud_surface_strings_pass_brand_audit() {
        let strings = [
            WINDOW_TITLE,
            "VOYAGER",
            "ACOG 4x BDC",
            "Sniper 8x Mil-Dot",
            "ENERGY BARRIER",
            "HEALING PROBE",
            "TURRET COMPANION",
            "STICKY GRENADE",
            "LevelWeapons",
            "LevelScifiHallway",
            "LevelCity",
        ];
        assert_eq!(audit_fernbank_surface_strings(&strings), Ok(()));
    }

    #[test]
    fn rocket_wall_impact_keeps_splash_damage_after_meta_ring_eviction() {
        let mut sb = VoyagerSandbox::new();
        sb.collider = WorldCollider::new();
        sb.collider.push_floor_slab(Vec3::ZERO, 10.0);
        sb.obstacles.clear();
        sb.targets.clear();
        sb.targets.push(VoyagerSandbox::make_armored_target(
            42,
            "Splash Target",
            Vec3::new(1.5, 0.0, 0.0),
            0.0,
            None,
        ));
        let hp_before = sb.targets[0].hp;

        let launcher = VoyagerWeaponArchetype::Launcher.spec();
        let mut rocket = sb
            .solver
            .spawn_shot_projectiles(
                &launcher,
                VoyagerShotOrigin {
                    shooter_id: 1,
                    muzzle_position: Vec3::new(0.0, 0.15, 0.0),
                    aim_direction: Vec3::NEG_Y,
                    tick: 0,
                },
                0,
                0.0,
            )
            .pop()
            .expect("launcher rocket");
        let rocket_id = rocket.id;

        // Spawn 2,048+ additional rounds to guarantee the rocket is evicted from recent_meta.
        let carbine = VoyagerWeaponArchetype::Carbine.spec();
        for i in 1..=2_100u32 {
            let _ = sb.solver.spawn_shot_projectiles(
                &carbine,
                VoyagerShotOrigin {
                    shooter_id: 1,
                    muzzle_position: Vec3::new(0.0, 5.0, 0.0),
                    aim_direction: Vec3::Z,
                    tick: u64::from(i),
                },
                i,
                0.0,
            );
        }
        assert_eq!(sb.solver.projectile_meta(rocket_id), None);
        assert!(rocket.voyager_meta.is_some_and(|m| m.splash_radius_m > 0.0));

        // Ensure rocket hits the floor slab cleanly on the next 120 Hz step.
        rocket.position = Vec3::new(0.0, 0.1, 0.0);
        rocket.velocity = Vec3::new(0.0, -50.0, 0.0);
        sb.projectiles = vec![rocket];
        sb.step_ballistics(VOYAGER_DT);

        assert!(
            sb.targets[0].hp < hp_before || !sb.targets[0].alive,
            "evicted rocket hitting world geometry must still queue splash damage (hp {hp_before} -> {})",
            sb.targets[0].hp
        );
    }
}
