// SPDX-License-Identifier: GPL-3.0-only
#![forbid(unsafe_code)]
#![allow(dead_code)]
//! Voyager FPS real `.fpclip` keyframe animation bank, montage playback,
//! additive/upper-body/full-body pose blending, and 1P viewmodel reload motion.
//!
//! Powered by `foreplay_core::mounted_motion::MountedMotion` and
//! `foreplay_core::locomotion_crafter` (`JointTrs`, `BoneFeatherMask`,
//! `blend_layered_per_bone`, and mesh-space additive layering).

use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::Path;

use bevy_math::{EulerRot, Mat4, Quat, Vec3};
use foreplay_core::locomotion_crafter::{
    BoneFeatherMask, HumanoidPoseTrs, JointTrs, apply_mesh_space_additive_pose,
    blend_layered_per_bone, extract_mesh_space_additive_delta,
};
use foreplay_core::mounted_motion::MountedMotion;
use foreplay_fps::voyager_port::VoyagerWeaponArchetype;
use serde::Deserialize;

/// Maximum number of skeletal skinning matrices per character palette.
pub const MAX_BONES: usize = 256;

/// Real Voyager skeletal mesh IDs from `scene/skeletal/skeletal-index.json`.
pub const SKEL_MANNY_ID: u32 = 5268;
pub const SKEL_HERO_ID: u32 = 5263;
pub const SKEL_QUINN_ID: u32 = 758;
pub const SKEL_MANNEQUIN_MAIN_ID: u32 = 7044;
pub const SKEL_TROOPER_ID: u32 = 5284;
pub const SKEL_SPIDER_ID: u32 = 5276;
pub const SKEL_MINIBOT_ID: u32 = 6038;
pub const SKEL_MURDOCK_ID: u32 = 5271;
pub const SKEL_SHADOW_OPS_ID: u32 = 5275;

/// Character skeleton hierarchy and bind transforms parsed from an `.fpa` mesh.
#[derive(Debug, Clone)]
pub struct FpaSkeleton {
    pub names: Vec<String>,
    pub parents: Vec<i32>,
    pub local_binds: Vec<JointTrs>,
    pub inv_binds: Vec<Mat4>,
}

/// Voyager character animation rig families sharing compatible skeletons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AnimRigKind {
    Manny,
    Soldier,
    Spider,
}

impl AnimRigKind {
    /// Canonical `catalog.json` `skeleton_id` for this rig family.
    #[must_use]
    pub const fn catalog_skeleton_id(self) -> u32 {
        match self {
            Self::Manny => 5269,
            Self::Soldier => 7045,
            Self::Spider => 5279,
        }
    }
}

/// Logical animation clip slots covering Voyager locomotion and combat montages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AnimClipSlot {
    Idle,
    Walk,
    Run,
    Aim,
    ReloadPistol,
    ReloadRifle,
    ReloadShotgun,
    FireRifleHip,
    FireRifleAds,
    FireShotgun,
    EquipPistol,
    EquipRifle,
    HitReact,
    Death,
    MeleeAttack,
}

impl AnimClipSlot {
    /// All 15 clip slots in canonical order.
    pub const ALL: [Self; 15] = [
        Self::Idle,
        Self::Walk,
        Self::Run,
        Self::Aim,
        Self::ReloadPistol,
        Self::ReloadRifle,
        Self::ReloadShotgun,
        Self::FireRifleHip,
        Self::FireRifleAds,
        Self::FireShotgun,
        Self::EquipPistol,
        Self::EquipRifle,
        Self::HitReact,
        Self::Death,
        Self::MeleeAttack,
    ];

    /// True if this slot is a continuous looping locomotion cycle.
    #[must_use]
    pub const fn is_looping(self) -> bool {
        matches!(self, Self::Idle | Self::Walk | Self::Run | Self::Aim)
    }

    /// True if the source UE sequence is `AAT_RotationOffsetMeshSpace` additive recoil.
    #[must_use]
    pub const fn is_additive(self) -> bool {
        matches!(
            self,
            Self::FireRifleHip | Self::FireRifleAds | Self::FireShotgun
        )
    }

    /// True if this montage layers over the upper body (`spine_01+`) while legs keep walking.
    #[must_use]
    pub const fn is_upper_body_layered(self) -> bool {
        matches!(
            self,
            Self::ReloadPistol
                | Self::ReloadRifle
                | Self::ReloadShotgun
                | Self::EquipPistol
                | Self::EquipRifle
        )
    }

    /// True if this montage holds its final pose when playback completes (`Death`).
    #[must_use]
    pub const fn holds_final_frame(self) -> bool {
        matches!(self, Self::Death)
    }

    /// Verified fallback duration in seconds from Voyager's `catalog.json`.
    #[must_use]
    pub const fn default_duration_s(self) -> f32 {
        match self {
            Self::Idle | Self::Aim => 6.3,
            Self::Walk => 1.0,
            Self::Run => 0.6,
            Self::ReloadPistol => 1.666_667,
            Self::ReloadRifle => 2.166_667,
            Self::ReloadShotgun => 4.3,
            Self::FireRifleHip | Self::FireRifleAds => 0.233_333,
            Self::FireShotgun => 1.3,
            Self::EquipPistol | Self::EquipRifle => 1.733_333,
            Self::HitReact => 0.5,
            Self::Death => 2.066_667,
            Self::MeleeAttack => 2.466_667,
        }
    }

    /// Recommended `(blend_in_s, blend_out_s)` window for triggering this slot.
    #[must_use]
    pub const fn default_blend_times(self) -> (f32, f32) {
        match self {
            Self::FireRifleHip | Self::FireRifleAds => (0.02, 0.08),
            Self::FireShotgun => (0.03, 0.16),
            Self::HitReact => (0.04, 0.14),
            Self::Death => (0.10, 0.0),
            Self::MeleeAttack => (0.08, 0.18),
            Self::ReloadPistol | Self::ReloadRifle | Self::ReloadShotgun => (0.12, 0.18),
            Self::EquipPistol | Self::EquipRifle => (0.10, 0.16),
            Self::Idle | Self::Walk | Self::Run | Self::Aim => (0.15, 0.15),
        }
    }
}

/// Verified Voyager clip IDs from `port_mounts/port-archives/voyager-fps/motion/catalog.json`
/// matching `Manny` (`5269`), `Soldier` (`7045`), and `Spider` (`5279`).
pub const VOYAGER_VERIFIED_CLIPS: [(AnimRigKind, AnimClipSlot, u32); 28] = [
    // Manny (skeleton_id 5269)
    (AnimRigKind::Manny, AnimClipSlot::Idle, 4296),
    (AnimRigKind::Manny, AnimClipSlot::Walk, 4277),
    (AnimRigKind::Manny, AnimClipSlot::Run, 4276),
    (AnimRigKind::Manny, AnimClipSlot::Aim, 4297),
    (AnimRigKind::Manny, AnimClipSlot::ReloadPistol, 4376),
    (AnimRigKind::Manny, AnimClipSlot::ReloadRifle, 4378),
    (AnimRigKind::Manny, AnimClipSlot::ReloadShotgun, 4380),
    (AnimRigKind::Manny, AnimClipSlot::FireRifleHip, 4366),
    (AnimRigKind::Manny, AnimClipSlot::FireRifleAds, 4368),
    (AnimRigKind::Manny, AnimClipSlot::FireShotgun, 4370),
    (AnimRigKind::Manny, AnimClipSlot::EquipPistol, 4362),
    (AnimRigKind::Manny, AnimClipSlot::EquipRifle, 4364),
    (AnimRigKind::Manny, AnimClipSlot::HitReact, 4352),
    // Soldier (skeleton_id 7045)
    (AnimRigKind::Soldier, AnimClipSlot::Idle, 4522),
    (AnimRigKind::Soldier, AnimClipSlot::Walk, 4589),
    (AnimRigKind::Soldier, AnimClipSlot::Run, 4588),
    (AnimRigKind::Soldier, AnimClipSlot::Aim, 4207),
    (AnimRigKind::Soldier, AnimClipSlot::ReloadPistol, 4223),
    (AnimRigKind::Soldier, AnimClipSlot::ReloadRifle, 4225),
    (AnimRigKind::Soldier, AnimClipSlot::ReloadShotgun, 4226),
    (AnimRigKind::Soldier, AnimClipSlot::EquipPistol, 4197),
    (AnimRigKind::Soldier, AnimClipSlot::EquipRifle, 4198),
    (AnimRigKind::Soldier, AnimClipSlot::HitReact, 4199),
    (AnimRigKind::Soldier, AnimClipSlot::Death, 4192),
    (AnimRigKind::Soldier, AnimClipSlot::MeleeAttack, 4536),
    // Spider (skeleton_id 5279)
    (AnimRigKind::Spider, AnimClipSlot::Idle, 4603),
    (AnimRigKind::Spider, AnimClipSlot::Walk, 4610),
    (AnimRigKind::Spider, AnimClipSlot::MeleeAttack, 4597),
];

/// Returns the verified `catalog.json` `file_id` for `(rig, slot)`, if defined.
#[must_use]
pub const fn verified_clip_id(rig: AnimRigKind, slot: AnimClipSlot) -> Option<u32> {
    match (rig, slot) {
        (AnimRigKind::Manny, AnimClipSlot::Idle) => Some(4296),
        (AnimRigKind::Manny, AnimClipSlot::Walk) => Some(4277),
        (AnimRigKind::Manny, AnimClipSlot::Run) => Some(4276),
        (AnimRigKind::Manny, AnimClipSlot::Aim) => Some(4297),
        (AnimRigKind::Manny, AnimClipSlot::ReloadPistol) => Some(4376),
        (AnimRigKind::Manny, AnimClipSlot::ReloadRifle) => Some(4378),
        (AnimRigKind::Manny, AnimClipSlot::ReloadShotgun) => Some(4380),
        (AnimRigKind::Manny, AnimClipSlot::FireRifleHip) => Some(4366),
        (AnimRigKind::Manny, AnimClipSlot::FireRifleAds) => Some(4368),
        (AnimRigKind::Manny, AnimClipSlot::FireShotgun) => Some(4370),
        (AnimRigKind::Manny, AnimClipSlot::EquipPistol) => Some(4362),
        (AnimRigKind::Manny, AnimClipSlot::EquipRifle) => Some(4364),
        (AnimRigKind::Manny, AnimClipSlot::HitReact) => Some(4352),
        (AnimRigKind::Soldier, AnimClipSlot::Idle) => Some(4522),
        (AnimRigKind::Soldier, AnimClipSlot::Walk) => Some(4589),
        (AnimRigKind::Soldier, AnimClipSlot::Run) => Some(4588),
        (AnimRigKind::Soldier, AnimClipSlot::Aim) => Some(4207),
        (AnimRigKind::Soldier, AnimClipSlot::ReloadPistol) => Some(4223),
        (AnimRigKind::Soldier, AnimClipSlot::ReloadRifle) => Some(4225),
        (AnimRigKind::Soldier, AnimClipSlot::ReloadShotgun) => Some(4226),
        (AnimRigKind::Soldier, AnimClipSlot::EquipPistol) => Some(4197),
        (AnimRigKind::Soldier, AnimClipSlot::EquipRifle) => Some(4198),
        (AnimRigKind::Soldier, AnimClipSlot::HitReact) => Some(4199),
        (AnimRigKind::Soldier, AnimClipSlot::Death) => Some(4192),
        (AnimRigKind::Soldier, AnimClipSlot::MeleeAttack) => Some(4536),
        (AnimRigKind::Spider, AnimClipSlot::Idle) => Some(4603),
        (AnimRigKind::Spider, AnimClipSlot::Walk) => Some(4610),
        (AnimRigKind::Spider, AnimClipSlot::MeleeAttack) => Some(4597),
        _ => None,
    }
}

/// Deterministic one-shot montage playback timer with smooth C1 blend-in / blend-out envelopes.
///
/// An inactive montage has `duration_s <= 0.0` (or `elapsed_s >= duration_s` for non-holding slots),
/// producing `weight() == 0.0`. `AnimClipSlot::Death` with `blend_out_s <= 0.0` holds its final
/// frame at `weight() == 1.0` after `elapsed_s` reaches `duration_s`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MontagePlayback {
    pub slot: AnimClipSlot,
    pub elapsed_s: f32,
    pub duration_s: f32,
    pub blend_in_s: f32,
    pub blend_out_s: f32,
}

impl Default for MontagePlayback {
    fn default() -> Self {
        Self::new_inactive()
    }
}

impl MontagePlayback {
    /// Creates an inactive montage playback (`duration_s = 0.0`, `weight() == 0.0`).
    #[must_use]
    pub const fn new_inactive() -> Self {
        Self {
            slot: AnimClipSlot::Idle,
            elapsed_s: 0.0,
            duration_s: 0.0,
            blend_in_s: 0.12,
            blend_out_s: 0.18,
        }
    }

    /// Creates a newly triggered montage ready for stepping.
    #[must_use]
    pub fn triggered(
        slot: AnimClipSlot,
        duration_s: f32,
        blend_in_s: f32,
        blend_out_s: f32,
    ) -> Self {
        let mut playback = Self::new_inactive();
        playback.trigger(slot, duration_s, blend_in_s, blend_out_s);
        playback
    }

    /// Triggers (or retriggers) a montage clip from `elapsed_s = 0.0`.
    pub fn trigger(
        &mut self,
        slot: AnimClipSlot,
        duration_s: f32,
        blend_in_s: f32,
        blend_out_s: f32,
    ) {
        self.slot = slot;
        self.elapsed_s = 0.0;
        self.duration_s = sanitize_non_negative(duration_s);
        self.blend_in_s = sanitize_non_negative(blend_in_s);
        self.blend_out_s = sanitize_non_negative(blend_out_s);
    }

    /// Triggers a montage using `slot.default_blend_times()`.
    pub fn trigger_default(&mut self, slot: AnimClipSlot, duration_s: f32) {
        let (blend_in_s, blend_out_s) = slot.default_blend_times();
        self.trigger(slot, duration_s, blend_in_s, blend_out_s);
    }

    /// Resets playback back to inactive (`weight() == 0.0`).
    pub fn clear(&mut self) {
        self.elapsed_s = 0.0;
        self.duration_s = 0.0;
    }

    /// Advances playback by `dt` seconds. Ignores non-finite or non-positive steps.
    pub fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 || !self.duration_s.is_finite() || self.duration_s <= 0.0
        {
            return;
        }
        if !self.elapsed_s.is_finite() || self.elapsed_s < 0.0 {
            self.elapsed_s = 0.0;
        }
        self.elapsed_s = (self.elapsed_s + dt).min(self.duration_s);
    }

    /// True if this montage should still be evaluated into the character pose.
    #[must_use]
    pub fn is_active(&self) -> bool {
        if !self.duration_s.is_finite()
            || self.duration_s <= 0.0
            || !self.elapsed_s.is_finite()
            || self.elapsed_s < 0.0
        {
            return false;
        }
        self.holds_pose_at_end() || self.elapsed_s < self.duration_s
    }

    /// True once playback has reached or passed `duration_s` (or has zero duration).
    #[must_use]
    pub fn is_finished(&self) -> bool {
        !self.duration_s.is_finite()
            || self.duration_s <= 0.0
            || !self.elapsed_s.is_finite()
            || self.elapsed_s >= self.duration_s
    }

    /// Normalized playback progress in `[0.0, 1.0]`.
    #[must_use]
    pub fn progress(&self) -> f32 {
        if !self.duration_s.is_finite() || self.duration_s <= 0.0 || !self.elapsed_s.is_finite() {
            return 0.0;
        }
        (self.elapsed_s / self.duration_s).clamp(0.0, 1.0)
    }

    /// Smooth blend weight in `[0.0, 1.0]` computed from `elapsed_s`, `duration_s`,
    /// `blend_in_s`, and `blend_out_s`.
    #[must_use]
    pub fn weight(&self) -> f32 {
        if !self.duration_s.is_finite()
            || self.duration_s <= 0.0
            || !self.elapsed_s.is_finite()
            || self.elapsed_s < 0.0
        {
            return 0.0;
        }
        let hold_final = self.holds_pose_at_end();
        if !hold_final && self.elapsed_s >= self.duration_s {
            return 0.0;
        }

        let in_w = if self.blend_in_s.is_finite() && self.blend_in_s > 1e-5 {
            smoothstep01((self.elapsed_s / self.blend_in_s).clamp(0.0, 1.0))
        } else {
            1.0
        };

        let out_w = if hold_final || !self.blend_out_s.is_finite() || self.blend_out_s <= 1e-5 {
            1.0
        } else {
            let remaining = (self.duration_s - self.elapsed_s).max(0.0);
            smoothstep01((remaining / self.blend_out_s).clamp(0.0, 1.0))
        };

        in_w.min(out_w).clamp(0.0, 1.0)
    }

    #[inline]
    fn holds_pose_at_end(&self) -> bool {
        self.slot.holds_final_frame()
            && (!self.blend_out_s.is_finite() || self.blend_out_s <= 1e-5)
    }
}

#[derive(Debug, Deserialize)]
struct MotionCatalogFile {
    clips: Vec<MotionCatalogEntry>,
}

#[derive(Debug, Deserialize)]
struct MotionCatalogEntry {
    file_id: u32,
    index: String,
    path: String,
    skeleton_id: u32,
    #[serde(default)]
    additive: Option<String>,
}

#[derive(Debug)]
struct LoadedMotionClip {
    motion: MountedMotion,
    is_additive: bool,
    ref_pose_joints: Option<Vec<JointTrs>>,
    bone_map_to_clip: HashMap<u32, Vec<Option<usize>>>,
}

/// Real Voyager `.fpclip` keyframe animation bank powered by [`MountedMotion`].
#[derive(Debug)]
pub struct VoyagerMotionBank {
    clips: HashMap<(AnimRigKind, AnimClipSlot), LoadedMotionClip>,
    loaded_count: usize,
    upper_body_masks: HashMap<u32, BoneFeatherMask>,
}

impl Default for VoyagerMotionBank {
    fn default() -> Self {
        Self::empty()
    }
}

impl VoyagerMotionBank {
    /// Creates an empty motion bank (uses procedural fallbacks for locomotion and montages).
    #[must_use]
    pub fn empty() -> Self {
        Self {
            clips: HashMap::new(),
            loaded_count: 0,
            upper_body_masks: HashMap::new(),
        }
    }

    /// Loads verified Voyager `.fpclip` keyframes paired with their source `.uasset` files.
    ///
    /// Returns an empty bank if `ue_root` is `None` or the catalog cannot be read.
    #[must_use]
    pub fn load(archive_dir: &Path, ue_root: Option<&Path>) -> Self {
        let mut bank = Self::empty();
        let motion_dir = archive_dir.join("motion");
        let Some(ue_dir) = ue_root else {
            return bank;
        };
        let Ok(cat_bytes) = std::fs::read(motion_dir.join("catalog.json")) else {
            return bank;
        };
        let Ok(catalog) = serde_json::from_slice::<MotionCatalogFile>(&cat_bytes) else {
            return bank;
        };
        let by_id: HashMap<u32, &MotionCatalogEntry> =
            catalog.clips.iter().map(|c| (c.file_id, c)).collect();

        for &(rig, slot, fid) in &VOYAGER_VERIFIED_CLIPS {
            let Some(entry) = by_id.get(&fid) else {
                continue;
            };
            let _ = entry.skeleton_id;
            let clip_path = motion_dir.join(&entry.index);
            let uasset_path = ue_dir.join(&entry.path);
            let (Ok(idx_bytes), Ok(src_bytes)) =
                (std::fs::read(&clip_path), std::fs::read(&uasset_path))
            else {
                continue;
            };
            if let Ok(mut motion) = MountedMotion::load(&idx_bytes, &src_bytes, slot.is_looping()) {
                let is_additive = slot.is_additive()
                    || entry
                        .additive
                        .as_deref()
                        .is_some_and(|kind| !kind.is_empty() && kind != "AAT_None");
                let ref_pose_joints = if is_additive {
                    motion
                        .sample_local(0.0, true)
                        .ok()
                        .map(|pose| pose.joints.clone())
                } else {
                    None
                };
                if bank
                    .clips
                    .insert(
                        (rig, slot),
                        LoadedMotionClip {
                            motion,
                            is_additive,
                            ref_pose_joints,
                            bone_map_to_clip: HashMap::new(),
                        },
                    )
                    .is_none()
                {
                    bank.loaded_count += 1;
                }
            }
        }

        bank
    }

    /// Number of successfully mounted `.fpclip` sequences in this bank.
    #[must_use]
    pub const fn loaded_count(&self) -> usize {
        self.loaded_count
    }

    /// True if `(rig, slot)` has a real mounted `.fpclip` loaded.
    #[must_use]
    pub fn has_clip(&self, rig: AnimRigKind, slot: AnimClipSlot) -> bool {
        self.clips.contains_key(&(rig, slot))
    }

    /// Returns the real `.fpclip` duration in seconds for `(rig, slot)` if loaded.
    #[must_use]
    pub fn clip_duration_s(&self, rig: AnimRigKind, slot: AnimClipSlot) -> Option<f32> {
        self.clips
            .get(&(rig, slot))
            .map(|clip| clip.motion.duration as f32)
    }

    /// Resolves which [`AnimRigKind`] drives a given Voyager `.fpa` skeletal mesh ID.
    #[must_use]
    pub const fn rig_for_skeletal_id(skel_id: u32) -> Option<AnimRigKind> {
        match skel_id {
            SKEL_MANNY_ID | 756 | SKEL_QUINN_ID => Some(AnimRigKind::Manny),
            SKEL_HERO_ID
            | SKEL_MANNEQUIN_MAIN_ID
            | SKEL_TROOPER_ID
            | SKEL_MURDOCK_ID
            | SKEL_SHADOW_OPS_ID
            | 712
            | 5273
            | 5274
            | 5280..=5282
            | 5286
            | 6902
            | 6936..=6938
            | 6945..=6959 => Some(AnimRigKind::Soldier),
            SKEL_SPIDER_ID => Some(AnimRigKind::Spider),
            _ => None,
        }
    }

    /// Canonical reload clip slot for a Voyager firearm archetype.
    #[must_use]
    pub const fn reload_slot_for(arch: VoyagerWeaponArchetype) -> AnimClipSlot {
        match arch {
            VoyagerWeaponArchetype::BlastPistol | VoyagerWeaponArchetype::Sidearm => {
                AnimClipSlot::ReloadPistol
            }
            VoyagerWeaponArchetype::Shotgun | VoyagerWeaponArchetype::Launcher => {
                AnimClipSlot::ReloadShotgun
            }
            VoyagerWeaponArchetype::Carbine
            | VoyagerWeaponArchetype::MarksmanRifle
            | VoyagerWeaponArchetype::Smg
            | VoyagerWeaponArchetype::ElectricGun
            | VoyagerWeaponArchetype::FlameThrower
            | VoyagerWeaponArchetype::HeavyMachineGun
            | VoyagerWeaponArchetype::PlasmaRifle
            | VoyagerWeaponArchetype::PlasmaVehicleWeapon
            | VoyagerWeaponArchetype::SniperRifle
            | VoyagerWeaponArchetype::MountedGun => AnimClipSlot::ReloadRifle,
        }
    }

    /// Canonical fire recoil clip slot for a Voyager firearm archetype and ADS state.
    #[must_use]
    pub const fn fire_slot_for(arch: VoyagerWeaponArchetype, ads: bool) -> AnimClipSlot {
        match arch {
            VoyagerWeaponArchetype::Shotgun | VoyagerWeaponArchetype::Launcher => {
                AnimClipSlot::FireShotgun
            }
            VoyagerWeaponArchetype::Carbine
            | VoyagerWeaponArchetype::Sidearm
            | VoyagerWeaponArchetype::MarksmanRifle
            | VoyagerWeaponArchetype::Smg
            | VoyagerWeaponArchetype::BlastPistol
            | VoyagerWeaponArchetype::ElectricGun
            | VoyagerWeaponArchetype::FlameThrower
            | VoyagerWeaponArchetype::HeavyMachineGun
            | VoyagerWeaponArchetype::PlasmaRifle
            | VoyagerWeaponArchetype::PlasmaVehicleWeapon
            | VoyagerWeaponArchetype::SniperRifle
            | VoyagerWeaponArchetype::MountedGun => {
                if ads {
                    AnimClipSlot::FireRifleAds
                } else {
                    AnimClipSlot::FireRifleHip
                }
            }
        }
    }

    /// Canonical equip clip slot for a Voyager firearm archetype.
    #[must_use]
    pub const fn equip_slot_for(arch: VoyagerWeaponArchetype) -> AnimClipSlot {
        match arch {
            VoyagerWeaponArchetype::BlastPistol | VoyagerWeaponArchetype::Sidearm => {
                AnimClipSlot::EquipPistol
            }
            VoyagerWeaponArchetype::Carbine
            | VoyagerWeaponArchetype::MarksmanRifle
            | VoyagerWeaponArchetype::Shotgun
            | VoyagerWeaponArchetype::Smg
            | VoyagerWeaponArchetype::ElectricGun
            | VoyagerWeaponArchetype::FlameThrower
            | VoyagerWeaponArchetype::HeavyMachineGun
            | VoyagerWeaponArchetype::Launcher
            | VoyagerWeaponArchetype::PlasmaRifle
            | VoyagerWeaponArchetype::PlasmaVehicleWeapon
            | VoyagerWeaponArchetype::SniperRifle
            | VoyagerWeaponArchetype::MountedGun => AnimClipSlot::EquipRifle,
        }
    }

    /// Evaluates local joint transforms blending locomotion (`Idle`/`Walk`/`Run`/`Aim`)
    /// with an optional active [`MontagePlayback`] (additive recoil, upper-body reload/equip,
    /// or full-body hit-react/death/melee).
    #[must_use]
    pub fn evaluate_pose_with_montage(
        &mut self,
        skel_id: u32,
        skeleton: &FpaSkeleton,
        speed_mps: f32,
        aiming: bool,
        time_s: f64,
        montage: Option<&MontagePlayback>,
    ) -> Vec<JointTrs> {
        let mut pose = self.evaluate_locomotion_pose(skel_id, skeleton, speed_mps, aiming, time_s);
        let jcount = pose.len();
        if jcount == 0 {
            return pose;
        }

        let Some(playback) = montage else {
            return pose;
        };
        let weight = playback.weight();
        if weight <= 1e-4 {
            return pose;
        }

        let rig = Self::rig_for_skeletal_id(skel_id);
        let sample_t = f64::from(sanitize_non_negative(playback.elapsed_s));
        let binds = &skeleton.local_binds[..jcount];
        let names = &skeleton.names[..jcount];
        let parents = &skeleton.parents[..jcount];

        if let Some(rk) = rig
            && let Some(clip) = self.clips.get_mut(&(rk, playback.slot))
        {
            let map = clip
                .bone_map_to_clip
                .entry(skel_id)
                .or_insert_with(|| build_joint_remap(names, &clip.motion.joint_names))
                .clone();
            if let Ok(sampled) = clip.motion.sample_local(sample_t, true) {
                let montage_joints = remap_pose(binds, &sampled.joints, &map);
                let montage_hp = HumanoidPoseTrs::new(montage_joints);
                let base_hp = HumanoidPoseTrs::new(pose);

                if clip.is_additive {
                    let ref_joints = clip
                        .ref_pose_joints
                        .as_deref()
                        .map(|rj| remap_pose(binds, rj, &map))
                        .unwrap_or_else(|| binds.to_vec());
                    let parents_opt = parent_indices_opt(parents);
                    let delta = extract_mesh_space_additive_delta(
                        &parents_opt,
                        &HumanoidPoseTrs::new(ref_joints),
                        &montage_hp,
                    );
                    return apply_mesh_space_additive_pose(
                        &parents_opt,
                        &base_hp,
                        &delta,
                        weight,
                        None,
                    )
                    .joints;
                }

                if playback.slot.is_upper_body_layered() {
                    let mask = self
                        .upper_body_masks
                        .entry(skel_id)
                        .or_insert_with(|| build_upper_body_mask(names, parents));
                    return blend_layered_per_bone(&base_hp, &montage_hp, mask, weight).joints;
                }

                return base_hp.slerp(&montage_hp, weight).joints;
            }
        }

        // Procedural fallback when the UE `.uasset` clip is absent or unmounted for this rig.
        apply_procedural_montage_fallback(
            names,
            playback.slot,
            playback.progress(),
            weight,
            &mut pose,
        );
        pose
    }

    /// Evaluates locomotion + optional active [`MontagePlayback`] directly into a GPU skinning palette.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_bone_palette_with_montage(
        &mut self,
        skel_id: u32,
        skeleton: &FpaSkeleton,
        speed_mps: f32,
        aiming: bool,
        time_s: f64,
        montage: Option<&MontagePlayback>,
        out_mats: &mut [Mat4; MAX_BONES],
    ) {
        let local_pose =
            self.evaluate_pose_with_montage(skel_id, skeleton, speed_mps, aiming, time_s, montage);
        pose_to_skin_palette(skeleton, &local_pose, out_mats);
    }

    /// Evaluates pure locomotion into a GPU skinning palette (drop-in replacement without montage).
    pub fn evaluate_bone_palette(
        &mut self,
        skel_id: u32,
        skeleton: &FpaSkeleton,
        speed_mps: f32,
        aiming: bool,
        time_s: f64,
        out_mats: &mut [Mat4; MAX_BONES],
    ) {
        self.evaluate_bone_palette_with_montage(
            skel_id, skeleton, speed_mps, aiming, time_s, None, out_mats,
        );
    }

    fn evaluate_locomotion_pose(
        &mut self,
        skel_id: u32,
        skeleton: &FpaSkeleton,
        speed_mps: f32,
        aiming: bool,
        time_s: f64,
    ) -> Vec<JointTrs> {
        let jcount = skeleton
            .names
            .len()
            .min(skeleton.parents.len())
            .min(skeleton.local_binds.len());
        if jcount == 0 {
            return Vec::new();
        }
        let names = &skeleton.names[..jcount];
        let binds = &skeleton.local_binds[..jcount];

        let rig = Self::rig_for_skeletal_id(skel_id);
        let speed = sanitize_non_negative(speed_mps);
        let safe_time_s = if time_s.is_finite() { time_s } else { 0.0 };

        let (slot_a, slot_b, blend_t) = select_locomotion_slots(rig, speed, aiming);

        let mut pose_a: Option<Vec<JointTrs>> = None;
        let mut pose_b: Option<Vec<JointTrs>> = None;

        if let Some(rk) = rig {
            if let Some(ca) = self.clips.get_mut(&(rk, slot_a)) {
                let map = ca
                    .bone_map_to_clip
                    .entry(skel_id)
                    .or_insert_with(|| build_joint_remap(names, &ca.motion.joint_names))
                    .clone();
                if let Ok(sampled) = ca.motion.sample_local(safe_time_s, true) {
                    pose_a = Some(remap_pose(binds, &sampled.joints, &map));
                }
            }
            if blend_t > 0.02
                && slot_b != slot_a
                && let Some(cb) = self.clips.get_mut(&(rk, slot_b))
            {
                let map = cb
                    .bone_map_to_clip
                    .entry(skel_id)
                    .or_insert_with(|| build_joint_remap(names, &cb.motion.joint_names))
                    .clone();
                if let Ok(sampled) = cb.motion.sample_local(safe_time_s, true) {
                    pose_b = Some(remap_pose(binds, &sampled.joints, &map));
                }
            }
        }

        let mut out = Vec::with_capacity(jcount);
        for i in 0..jcount {
            let local_trs = match (&pose_a, &pose_b) {
                (Some(pa), Some(pb)) => pa[i].slerp(pb[i], blend_t),
                (Some(pa), None) => pa[i],
                (None, Some(pb)) => pb[i],
                (None, None) => {
                    procedural_locomotion_joint(skel_id, names, binds, i, speed, safe_time_s)
                }
            };
            out.push(local_trs);
        }
        out
    }
}

/// Builds a case-insensitive joint index remap from `.fpa` skeleton names to `.fpclip` names.
#[must_use]
pub fn build_joint_remap(fpa_names: &[String], clip_names: &[String]) -> Vec<Option<usize>> {
    fpa_names
        .iter()
        .map(|name| {
            clip_names
                .iter()
                .position(|cn| cn.eq_ignore_ascii_case(name))
        })
        .collect()
}

/// Remaps a sampled clip pose onto the target skeleton's joint layout, preserving bind pose on
/// `root` (`i == 0`) and any unmatched joints.
#[must_use]
pub fn remap_pose(
    binds: &[JointTrs],
    clip_joints: &[JointTrs],
    map: &[Option<usize>],
) -> Vec<JointTrs> {
    binds
        .iter()
        .enumerate()
        .map(|(i, rest)| {
            if i == 0 {
                *rest
            } else {
                map.get(i)
                    .copied()
                    .flatten()
                    .and_then(|ci| clip_joints.get(ci).copied())
                    .unwrap_or(*rest)
            }
        })
        .collect()
}

/// Converts a local-space joint pose into a GPU bone skinning matrix palette (`world * inv_bind`).
pub fn pose_to_skin_palette(
    skeleton: &FpaSkeleton,
    local_pose: &[JointTrs],
    out_mats: &mut [Mat4; MAX_BONES],
) {
    let jcount = skeleton
        .names
        .len()
        .min(skeleton.parents.len())
        .min(skeleton.inv_binds.len())
        .min(local_pose.len())
        .min(MAX_BONES);

    let mut world_mats = [Mat4::IDENTITY; MAX_BONES];
    for i in 0..jcount {
        let local_mat = local_pose[i].normalized().to_mat4();
        let p = skeleton.parents[i];
        world_mats[i] = if p >= 0 && (p as usize) < i {
            world_mats[p as usize] * local_mat
        } else {
            local_mat
        };
        out_mats[i] = world_mats[i] * skeleton.inv_binds[i];
    }
    for mat in &mut out_mats[jcount..] {
        *mat = Mat4::IDENTITY;
    }
}

/// Crisp multi-stage 1P viewmodel reload transform `(local_offset_m, local_rotation)`
/// synchronized to normalized clip `progress` in `[0.0, 1.0]`.
///
/// Choreography across stages:
/// - `0.00..=0.14`: Cant & bring weapon into reload workspace
/// - `0.14..=0.40`: **Mag-out** drop/eject tilt (`-Y` dip, magwell cant)
/// - `0.40..=0.68`: **Mag-insert** seating impulse (`+Y` firm upward seat)
/// - `0.68..=0.88`: **Bolt-rack** / slide-charge pullback (`+Z` pull, ejection-port roll)
/// - `0.88..=1.00`: Return cleanly to neutral `(Vec3::ZERO, Quat::IDENTITY)`
#[must_use]
pub fn viewmodel_reload_transform(arch: VoyagerWeaponArchetype, progress: f32) -> (Vec3, Quat) {
    if !progress.is_finite() || progress <= 0.0 || progress >= 1.0 {
        return (Vec3::ZERO, Quat::IDENTITY);
    }

    let p = progress.clamp(0.0, 1.0);
    let profile = reload_motion_profile(arch);

    let env_in = smoothstep01(p / 0.14);
    let env_out = 1.0 - smoothstep01((p - 0.86) / 0.14);
    let base_env = (env_in * env_out).clamp(0.0, 1.0);

    let mag_out = stage_bell(0.14, 0.27, 0.40, p);
    let mag_in = stage_bell(0.40, 0.56, 0.68, p);
    let bolt_rack = stage_bell(0.68, 0.78, 0.88, p);

    let shell_pulse = if matches!(arch, VoyagerWeaponArchetype::Shotgun) && (0.14..=0.68).contains(&p)
    {
        let u = (p - 0.14) / 0.54;
        (u * 2.0 * PI).sin().abs() * 0.018
    } else {
        0.0
    };

    let pos = profile.hold_offset * base_env
        + profile.mag_out_offset * mag_out
        + profile.mag_in_offset * mag_in
        + profile.bolt_rack_offset * bolt_rack
        + Vec3::new(0.0, shell_pulse, -shell_pulse * 0.5);

    let euler = profile.hold_euler_yxz * base_env
        + profile.mag_out_euler * mag_out
        + profile.mag_in_euler * mag_in
        + profile.bolt_rack_euler * bolt_rack;

    let rot = Quat::from_euler(EulerRot::YXZ, euler.x, euler.y, euler.z).normalize();
    (pos, rot)
}

#[derive(Debug, Clone, Copy)]
struct ReloadMotionProfile {
    hold_offset: Vec3,
    hold_euler_yxz: Vec3,
    mag_out_offset: Vec3,
    mag_out_euler: Vec3,
    mag_in_offset: Vec3,
    mag_in_euler: Vec3,
    bolt_rack_offset: Vec3,
    bolt_rack_euler: Vec3,
}

#[must_use]
const fn reload_motion_profile(arch: VoyagerWeaponArchetype) -> ReloadMotionProfile {
    match arch {
        VoyagerWeaponArchetype::Sidearm | VoyagerWeaponArchetype::BlastPistol => {
            ReloadMotionProfile {
                hold_offset: Vec3::new(-0.042, -0.056, 0.024),
                hold_euler_yxz: Vec3::new(0.38, 0.22, -0.34),
                mag_out_offset: Vec3::new(-0.010, -0.036, 0.008),
                mag_out_euler: Vec3::new(0.08, -0.14, -0.12),
                mag_in_offset: Vec3::new(0.008, 0.032, -0.006),
                mag_in_euler: Vec3::new(-0.06, 0.16, 0.10),
                bolt_rack_offset: Vec3::new(-0.012, 0.012, 0.034),
                bolt_rack_euler: Vec3::new(-0.18, -0.10, 0.44),
            }
        }
        VoyagerWeaponArchetype::Shotgun => ReloadMotionProfile {
            hold_offset: Vec3::new(-0.055, -0.095, 0.038),
            hold_euler_yxz: Vec3::new(0.32, 0.28, -0.48),
            mag_out_offset: Vec3::new(-0.014, -0.028, 0.010),
            mag_out_euler: Vec3::new(0.06, -0.08, -0.16),
            mag_in_offset: Vec3::new(0.010, 0.038, -0.010),
            mag_in_euler: Vec3::new(-0.05, 0.14, 0.12),
            bolt_rack_offset: Vec3::new(0.004, -0.010, 0.048),
            bolt_rack_euler: Vec3::new(-0.12, 0.18, 0.56),
        },
        VoyagerWeaponArchetype::HeavyMachineGun | VoyagerWeaponArchetype::Launcher => {
            ReloadMotionProfile {
                hold_offset: Vec3::new(-0.062, -0.112, 0.042),
                hold_euler_yxz: Vec3::new(0.28, -0.14, -0.44),
                mag_out_offset: Vec3::new(-0.016, -0.046, 0.014),
                mag_out_euler: Vec3::new(0.10, -0.18, -0.14),
                mag_in_offset: Vec3::new(0.014, 0.044, -0.012),
                mag_in_euler: Vec3::new(-0.08, 0.20, 0.16),
                bolt_rack_offset: Vec3::new(-0.008, 0.008, 0.052),
                bolt_rack_euler: Vec3::new(-0.16, 0.12, 0.52),
            }
        }
        VoyagerWeaponArchetype::ElectricGun
        | VoyagerWeaponArchetype::FlameThrower
        | VoyagerWeaponArchetype::PlasmaRifle
        | VoyagerWeaponArchetype::PlasmaVehicleWeapon => ReloadMotionProfile {
            hold_offset: Vec3::new(-0.048, -0.082, 0.034),
            hold_euler_yxz: Vec3::new(0.32, 0.12, -0.36),
            mag_out_offset: Vec3::new(-0.012, -0.034, 0.010),
            mag_out_euler: Vec3::new(0.06, -0.14, -0.14),
            mag_in_offset: Vec3::new(0.012, 0.036, -0.014),
            mag_in_euler: Vec3::new(-0.08, 0.16, 0.18),
            bolt_rack_offset: Vec3::new(0.0, 0.010, 0.032),
            bolt_rack_euler: Vec3::new(-0.14, 0.08, 0.42),
        },
        VoyagerWeaponArchetype::MountedGun => ReloadMotionProfile {
            hold_offset: Vec3::new(0.0, -0.030, 0.012),
            hold_euler_yxz: Vec3::new(0.06, -0.08, -0.12),
            mag_out_offset: Vec3::new(0.0, -0.016, 0.006),
            mag_out_euler: Vec3::new(0.02, -0.06, -0.06),
            mag_in_offset: Vec3::new(0.0, 0.018, -0.006),
            mag_in_euler: Vec3::new(-0.02, 0.08, 0.06),
            bolt_rack_offset: Vec3::new(0.0, 0.004, 0.018),
            bolt_rack_euler: Vec3::new(-0.04, 0.04, 0.14),
        },
        VoyagerWeaponArchetype::Carbine
        | VoyagerWeaponArchetype::Smg
        | VoyagerWeaponArchetype::MarksmanRifle
        | VoyagerWeaponArchetype::SniperRifle => ReloadMotionProfile {
            hold_offset: Vec3::new(-0.048, -0.078, 0.032),
            hold_euler_yxz: Vec3::new(0.34, 0.16, -0.40),
            mag_out_offset: Vec3::new(-0.012, -0.040, 0.010),
            mag_out_euler: Vec3::new(0.06, -0.16, -0.14),
            mag_in_offset: Vec3::new(0.010, 0.040, -0.010),
            mag_in_euler: Vec3::new(-0.08, 0.18, 0.14),
            bolt_rack_offset: Vec3::new(-0.006, 0.010, 0.040),
            bolt_rack_euler: Vec3::new(-0.18, 0.10, 0.54),
        },
    }
}

#[must_use]
fn select_locomotion_slots(
    rig: Option<AnimRigKind>,
    speed_mps: f32,
    aiming: bool,
) -> (AnimClipSlot, AnimClipSlot, f32) {
    if matches!(rig, Some(AnimRigKind::Spider)) {
        if speed_mps > 0.25 {
            (
                AnimClipSlot::Idle,
                AnimClipSlot::Walk,
                (speed_mps / 2.2).clamp(0.0, 1.0),
            )
        } else {
            (AnimClipSlot::Idle, AnimClipSlot::Idle, 0.0)
        }
    } else if aiming && speed_mps < 0.4 {
        (AnimClipSlot::Idle, AnimClipSlot::Aim, 1.0)
    } else if speed_mps > 4.2 {
        (
            AnimClipSlot::Walk,
            AnimClipSlot::Run,
            ((speed_mps - 4.2) / 2.2).clamp(0.0, 1.0),
        )
    } else if speed_mps > 0.25 {
        (
            if aiming {
                AnimClipSlot::Aim
            } else {
                AnimClipSlot::Idle
            },
            AnimClipSlot::Walk,
            (speed_mps / 3.4).clamp(0.0, 1.0),
        )
    } else if aiming {
        (AnimClipSlot::Aim, AnimClipSlot::Aim, 0.0)
    } else {
        (AnimClipSlot::Idle, AnimClipSlot::Idle, 0.0)
    }
}

#[must_use]
fn procedural_locomotion_joint(
    skel_id: u32,
    names: &[String],
    binds: &[JointTrs],
    joint_idx: usize,
    speed_mps: f32,
    time_s: f64,
) -> JointTrs {
    let mut trs = binds[joint_idx];
    if joint_idx == 0 && skel_id == SKEL_MINIBOT_ID {
        trs.translation.y += (time_s as f32 * 2.8).sin() * 0.08;
    } else if speed_mps > 0.3 {
        let swing = (time_s as f32 * 7.5).sin() * 0.24;
        if names[joint_idx].eq_ignore_ascii_case("thigh_l") {
            trs.rotation = safe_normalize_quat(trs.rotation * Quat::from_rotation_z(swing));
        } else if names[joint_idx].eq_ignore_ascii_case("thigh_r") {
            trs.rotation = safe_normalize_quat(trs.rotation * Quat::from_rotation_z(-swing));
        }
    }
    trs
}

fn apply_procedural_montage_fallback(
    names: &[String],
    slot: AnimClipSlot,
    progress: f32,
    weight: f32,
    pose: &mut [JointTrs],
) {
    let pulse = (progress.clamp(0.0, 1.0) * PI).sin();
    let count = names.len().min(pose.len());
    for i in 0..count {
        let name = names[i].as_str();
        match slot {
            AnimClipSlot::FireRifleHip | AnimClipSlot::FireRifleAds | AnimClipSlot::FireShotgun => {
                let kick = if matches!(slot, AnimClipSlot::FireShotgun) {
                    0.22
                } else {
                    0.11
                } * pulse
                    * weight;
                if matches_any_ci(name, &["spine_02", "spine_03", "upperarm_r", "hand_r"]) {
                    pose[i].rotation =
                        safe_normalize_quat(pose[i].rotation * Quat::from_rotation_x(kick));
                }
            }
            AnimClipSlot::ReloadPistol
            | AnimClipSlot::ReloadRifle
            | AnimClipSlot::ReloadShotgun
            | AnimClipSlot::EquipPistol
            | AnimClipSlot::EquipRifle => {
                let dip = 0.26 * pulse * weight;
                if matches_any_ci(name, &["upperarm_l", "upperarm_r", "lowerarm_l", "hand_r"]) {
                    pose[i].rotation =
                        safe_normalize_quat(pose[i].rotation * Quat::from_rotation_z(dip));
                }
            }
            AnimClipSlot::HitReact => {
                let flinch = 0.34 * pulse * weight;
                if matches_any_ci(name, &["pelvis", "spine_01", "spine_02", "spine_03", "head"]) {
                    pose[i].rotation =
                        safe_normalize_quat(pose[i].rotation * Quat::from_rotation_x(-flinch));
                }
            }
            AnimClipSlot::Death => {
                let slump = smoothstep01(progress) * weight;
                if i == 1 || name.eq_ignore_ascii_case("pelvis") {
                    pose[i].translation.y -= 0.72 * slump;
                    pose[i].rotation = safe_normalize_quat(
                        pose[i].rotation * Quat::from_rotation_x(1.35 * slump),
                    );
                } else if matches_any_ci(name, &["spine_01", "spine_02", "head"]) {
                    pose[i].rotation = safe_normalize_quat(
                        pose[i].rotation * Quat::from_rotation_x(0.28 * slump),
                    );
                }
            }
            AnimClipSlot::MeleeAttack => {
                let swing = (progress * PI * 1.25).sin() * 0.55 * weight;
                if matches_any_ci(
                    name,
                    &[
                        "spine_02",
                        "spine_03",
                        "upperarm_r",
                        "lowerarm_r",
                        "Right_Pincer_Arm_1",
                        "Left_Pincer_Arm_1",
                    ],
                ) {
                    pose[i].rotation =
                        safe_normalize_quat(pose[i].rotation * Quat::from_rotation_y(swing));
                }
            }
            AnimClipSlot::Idle | AnimClipSlot::Walk | AnimClipSlot::Run | AnimClipSlot::Aim => {}
        }
    }
}

#[must_use]
fn build_upper_body_mask(names: &[String], parents: &[i32]) -> BoneFeatherMask {
    const OVERRIDES: [(&str, f32); 13] = [
        ("pelvis", 0.0),
        ("spine_01", 0.35),
        ("spine", 0.35),
        ("spine1", 0.35),
        ("spine_02", 0.70),
        ("spine2", 0.70),
        ("spine_03", 1.0),
        ("spine3", 1.0),
        ("ik_hand_root", 1.0),
        ("ik_hand_gun", 1.0),
        ("ik_hand_r", 1.0),
        ("ik_hand_l", 1.0),
        ("weapon", 1.0),
    ];
    let parents_opt = parent_indices_opt(parents);
    let mask = BoneFeatherMask::from_hierarchical_overrides(&parents_opt, names, &OVERRIDES);
    if mask.weights.iter().all(|&w| w <= 0.0) && names.len() > 1 {
        // Minimal/non-standard skeletons without `spine_*` bones blend all non-root joints.
        BoneFeatherMask::new(names.len(), 1.0).with_weight(0, 0.0)
    } else {
        mask
    }
}

#[inline]
fn parent_indices_opt(parents: &[i32]) -> Vec<Option<usize>> {
    parents
        .iter()
        .enumerate()
        .map(|(i, &p)| (p >= 0 && (p as usize) < i).then_some(p as usize))
        .collect()
}

#[inline]
fn safe_normalize_quat(q: Quat) -> Quat {
    if q.is_finite() && q.length_squared() > 1e-8 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

#[inline]
fn sanitize_non_negative(v: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}

#[inline]
fn smoothstep01(t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

#[inline]
fn stage_bell(start: f32, peak: f32, end: f32, x: f32) -> f32 {
    if x <= start || x >= end {
        0.0
    } else if x <= peak {
        smoothstep01((x - start) / (peak - start).max(1e-5))
    } else {
        smoothstep01(1.0 - (x - peak) / (end - peak).max(1e-5))
    }
}

#[inline]
fn matches_any_ci(name: &str, candidates: &[&str]) -> bool {
    candidates
        .iter()
        .any(|cand| name.eq_ignore_ascii_case(cand))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn find_archive_dir() -> Option<PathBuf> {
        let candidates = [
            PathBuf::from("port_mounts/port-archives/voyager-fps"),
            PathBuf::from("../port_mounts/port-archives/voyager-fps"),
            PathBuf::from("../../port_mounts/port-archives/voyager-fps"),
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../port_mounts/port-archives/voyager-fps"),
        ];
        candidates
            .into_iter()
            .find(|p| p.join("motion/catalog.json").is_file())
    }

    fn find_ue_root() -> Option<PathBuf> {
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

    fn skeleton_from_motion(motion: &MountedMotion) -> FpaSkeleton {
        let mut world = Vec::with_capacity(motion.joint_names.len());
        let mut inv_binds = Vec::with_capacity(motion.joint_names.len());
        for (i, trs) in motion.rest.joints.iter().enumerate() {
            let local = trs.to_mat4();
            let p = motion.parents[i];
            let w = if p >= 0 && (p as usize) < i {
                world[p as usize] * local
            } else {
                local
            };
            inv_binds.push(w.inverse());
            world.push(w);
        }
        FpaSkeleton {
            names: motion.joint_names.clone(),
            parents: motion.parents.clone(),
            local_binds: motion.rest.joints.clone(),
            inv_binds,
        }
    }

    fn dummy_humanoid_skeleton() -> FpaSkeleton {
        let names = vec![
            "root".into(),
            "pelvis".into(),
            "spine_01".into(),
            "spine_02".into(),
            "spine_03".into(),
            "upperarm_r".into(),
            "hand_r".into(),
            "thigh_l".into(),
            "thigh_r".into(),
        ];
        let parents = vec![-1, 0, 1, 2, 3, 4, 5, 1, 1];
        let local_binds = vec![
            JointTrs::IDENTITY,
            JointTrs::from_translation(Vec3::new(0.0, 0.95, 0.0)),
            JointTrs::from_translation(Vec3::new(0.0, 0.14, 0.0)),
            JointTrs::from_translation(Vec3::new(0.0, 0.16, 0.0)),
            JointTrs::from_translation(Vec3::new(0.0, 0.18, 0.0)),
            JointTrs::from_translation(Vec3::new(0.18, 0.12, 0.0)),
            JointTrs::from_translation(Vec3::new(0.28, -0.22, -0.10)),
            JointTrs::from_translation(Vec3::new(-0.10, -0.06, 0.0)),
            JointTrs::from_translation(Vec3::new(0.10, -0.06, 0.0)),
        ];
        let mut world = Vec::with_capacity(names.len());
        let mut inv_binds = Vec::with_capacity(names.len());
        for (i, trs) in local_binds.iter().enumerate() {
            let local = trs.to_mat4();
            let w = if parents[i] < 0 {
                local
            } else {
                world[parents[i] as usize] * local
            };
            inv_binds.push(w.inverse());
            world.push(w);
        }
        FpaSkeleton {
            names,
            parents,
            local_binds,
            inv_binds,
        }
    }

    #[test]
    fn verified_clip_table_and_slot_routing_are_consistent() {
        assert_eq!(VOYAGER_VERIFIED_CLIPS.len(), 28);
        assert_eq!(
            verified_clip_id(AnimRigKind::Manny, AnimClipSlot::Idle),
            Some(4296)
        );
        assert_eq!(
            verified_clip_id(AnimRigKind::Manny, AnimClipSlot::FireRifleHip),
            Some(4366)
        );
        assert_eq!(
            verified_clip_id(AnimRigKind::Soldier, AnimClipSlot::Death),
            Some(4192)
        );
        assert_eq!(
            verified_clip_id(AnimRigKind::Spider, AnimClipSlot::MeleeAttack),
            Some(4597)
        );

        for arch in VoyagerWeaponArchetype::ALL {
            let reload = VoyagerMotionBank::reload_slot_for(arch);
            let fire_hip = VoyagerMotionBank::fire_slot_for(arch, false);
            let fire_ads = VoyagerMotionBank::fire_slot_for(arch, true);
            let equip = VoyagerMotionBank::equip_slot_for(arch);
            assert!(reload.is_upper_body_layered());
            assert!(equip.is_upper_body_layered());
            assert!(fire_hip.is_additive());
            assert!(fire_ads.is_additive());
            assert!(!reload.is_looping());
        }
        assert_eq!(
            VoyagerMotionBank::reload_slot_for(VoyagerWeaponArchetype::BlastPistol),
            AnimClipSlot::ReloadPistol
        );
        assert_eq!(
            VoyagerMotionBank::reload_slot_for(VoyagerWeaponArchetype::Shotgun),
            AnimClipSlot::ReloadShotgun
        );
        assert_eq!(
            VoyagerMotionBank::fire_slot_for(VoyagerWeaponArchetype::Carbine, true),
            AnimClipSlot::FireRifleAds
        );
        assert_eq!(
            VoyagerMotionBank::equip_slot_for(VoyagerWeaponArchetype::Sidearm),
            AnimClipSlot::EquipPistol
        );
    }

    #[test]
    fn montage_playback_is_deterministic_and_smooth() {
        let mut m = MontagePlayback::default();
        assert_eq!(m.weight(), 0.0);
        assert!(!m.is_active());

        m.trigger(AnimClipSlot::ReloadRifle, 2.0, 0.2, 0.4);
        assert!(m.is_active());
        assert_eq!(m.weight(), 0.0);

        m.step(0.1);
        let w_mid_in = m.weight();
        assert!(
            (w_mid_in - 0.5).abs() < 1e-5,
            "expected 0.5 at mid blend-in, got {w_mid_in}"
        );

        m.step(0.4);
        assert!((m.weight() - 1.0).abs() < 1e-5);

        m.step(1.3); // elapsed = 1.8 -> 0.2s remaining of 0.4s blend-out
        let w_mid_out = m.weight();
        assert!(
            (w_mid_out - 0.5).abs() < 1e-5,
            "expected 0.5 at mid blend-out, got {w_mid_out}"
        );

        m.step(0.5);
        assert_eq!(m.elapsed_s, 2.0);
        assert_eq!(m.weight(), 0.0);
        assert!(!m.is_active());
        assert!(m.is_finished());

        // Overlapping blend_in/blend_out stays bounded in [0, 1] and handles invalid dt safely.
        m.trigger(AnimClipSlot::FireRifleHip, 0.20, 0.15, 0.15);
        m.step(f32::NAN);
        m.step(-1.0);
        assert_eq!(m.elapsed_s, 0.0);
        m.step(0.10);
        let peak = m.weight();
        assert!(peak > 0.70 && peak <= 1.0, "expected smooth peak, got {peak}");

        // Death with blend_out_s == 0 holds final frame at weight 1.0 indefinitely.
        m.trigger(AnimClipSlot::Death, 2.0, 0.1, 0.0);
        m.step(5.0);
        assert_eq!(m.elapsed_s, 2.0);
        assert_eq!(m.weight(), 1.0);
        assert!(m.is_active());
    }

    #[test]
    fn viewmodel_reload_transform_is_deterministic_bounded_and_multistage() {
        for arch in VoyagerWeaponArchetype::ALL {
            assert_eq!(
                viewmodel_reload_transform(arch, 0.0),
                (Vec3::ZERO, Quat::IDENTITY)
            );
            assert_eq!(
                viewmodel_reload_transform(arch, 1.0),
                (Vec3::ZERO, Quat::IDENTITY)
            );
            assert_eq!(
                viewmodel_reload_transform(arch, f32::NAN),
                (Vec3::ZERO, Quat::IDENTITY)
            );
            assert_eq!(
                viewmodel_reload_transform(arch, -0.25),
                (Vec3::ZERO, Quat::IDENTITY)
            );

            let (p_out, r_out) = viewmodel_reload_transform(arch, 0.27);
            let (p_in, r_in) = viewmodel_reload_transform(arch, 0.56);
            let (p_rack, r_rack) = viewmodel_reload_transform(arch, 0.78);

            assert_eq!(viewmodel_reload_transform(arch, 0.27), (p_out, r_out));
            assert_eq!(viewmodel_reload_transform(arch, 0.56), (p_in, r_in));
            assert_eq!(viewmodel_reload_transform(arch, 0.78), (p_rack, r_rack));

            assert!(
                p_out.y < p_in.y,
                "{arch:?}: mag-out ({}) should dip lower than mag-insert ({})",
                p_out.y,
                p_in.y
            );
            assert!(
                p_rack.z > p_out.z,
                "{arch:?}: bolt-rack ({}) should pull back more than mag-out ({})",
                p_rack.z,
                p_out.z
            );

            for i in 1..40 {
                let t = i as f32 / 40.0;
                let (pos, rot) = viewmodel_reload_transform(arch, t);
                assert!(pos.is_finite() && pos.length() < 0.35);
                assert!(rot.is_finite() && rot.is_normalized());
            }
        }
    }

    #[test]
    fn voyager_motion_bank_loads_real_clips_and_evaluates_montages() {
        let skel = dummy_humanoid_skeleton();

        // Fallback path with no UE root still yields clean finite poses and montage offsets.
        let mut offline_bank = VoyagerMotionBank::load(Path::new("nonexistent"), None);
        assert_eq!(offline_bank.loaded_count(), 0);
        assert_eq!(
            offline_bank.clip_duration_s(AnimRigKind::Manny, AnimClipSlot::ReloadRifle),
            None
        );

        let base_offline =
            offline_bank.evaluate_pose_with_montage(SKEL_MANNY_ID, &skel, 0.0, false, 0.5, None);
        let mut death_stepped = MontagePlayback::triggered(AnimClipSlot::Death, 2.0, 0.05, 0.0);
        death_stepped.step(1.5);
        let dead_offline = offline_bank.evaluate_pose_with_montage(
            SKEL_MANNY_ID,
            &skel,
            0.0,
            false,
            0.5,
            Some(&death_stepped),
        );
        assert_ne!(base_offline[1].translation, dead_offline[1].translation);

        let (Some(archive_dir), Some(ue_root)) = (find_archive_dir(), find_ue_root()) else {
            return;
        };

        let mut bank = VoyagerMotionBank::load(&archive_dir, Some(&ue_root));
        assert!(
            bank.loaded_count() > 10,
            "expected >10 loaded clips when archive+UE exist (got {})",
            bank.loaded_count()
        );
        assert_eq!(
            bank.loaded_count(),
            VOYAGER_VERIFIED_CLIPS.len(),
            "expected all {} verified clips to load cleanly",
            VOYAGER_VERIFIED_CLIPS.len()
        );

        // Verify all 3 rigs' real full skeletons and montage blending.
        let manny_skel = skeleton_from_motion(
            &bank
                .clips
                .get(&(AnimRigKind::Manny, AnimClipSlot::Idle))
                .unwrap()
                .motion,
        );
        let soldier_skel = skeleton_from_motion(
            &bank
                .clips
                .get(&(AnimRigKind::Soldier, AnimClipSlot::Idle))
                .unwrap()
                .motion,
        );
        let spider_skel = skeleton_from_motion(
            &bank
                .clips
                .get(&(AnimRigKind::Spider, AnimClipSlot::Idle))
                .unwrap()
                .motion,
        );

        let rifle_reload_dur = bank
            .clip_duration_s(AnimRigKind::Manny, AnimClipSlot::ReloadRifle)
            .expect("Manny ReloadRifle duration");
        assert!((rifle_reload_dur - 2.166_667).abs() < 0.02);

        // Upper-body reload over walking preserves lower-body thigh rotation while changing arms.
        let loco_pose =
            bank.evaluate_pose_with_montage(SKEL_MANNY_ID, &manny_skel, 2.8, false, 0.4, None);
        let mut reload_m = MontagePlayback::default();
        reload_m.trigger_default(AnimClipSlot::ReloadRifle, rifle_reload_dur);
        reload_m.step(0.9);
        let reload_pose = bank.evaluate_pose_with_montage(
            SKEL_MANNY_ID,
            &manny_skel,
            2.8,
            false,
            0.4,
            Some(&reload_m),
        );
        let thigh_l_idx = manny_skel
            .names
            .iter()
            .position(|n| n.eq_ignore_ascii_case("thigh_l"))
            .unwrap();
        let hand_r_idx = manny_skel
            .names
            .iter()
            .position(|n| n.eq_ignore_ascii_case("hand_r"))
            .unwrap();
        assert_eq!(loco_pose[thigh_l_idx], reload_pose[thigh_l_idx]);
        assert_ne!(loco_pose[hand_r_idx].rotation, reload_pose[hand_r_idx].rotation);

        // Additive FireRifleHip layers cleanly onto locomotion and produces zero delta at t=0.
        let fire_dur = bank
            .clip_duration_s(AnimRigKind::Manny, AnimClipSlot::FireRifleHip)
            .unwrap();
        let fire_zero = MontagePlayback::triggered(AnimClipSlot::FireRifleHip, fire_dur, 0.0, 0.0);
        let pose_fire_zero = bank.evaluate_pose_with_montage(
            SKEL_MANNY_ID,
            &manny_skel,
            2.8,
            false,
            0.4,
            Some(&fire_zero),
        );
        for (a, b) in loco_pose.iter().zip(pose_fire_zero.iter()) {
            assert!(a.translation.abs_diff_eq(b.translation, 1e-4));
            assert!(
                a.rotation.angle_between(b.rotation) < 1e-3,
                "additive t=0 should be identity delta"
            );
        }

        let mut fire_mid = fire_zero;
        fire_mid.step(0.05);
        let pose_fire_mid = bank.evaluate_pose_with_montage(
            SKEL_MANNY_ID,
            &manny_skel,
            2.8,
            false,
            0.4,
            Some(&fire_mid),
        );
        assert!(
            loco_pose[hand_r_idx]
                .rotation
                .angle_between(pose_fire_mid[hand_r_idx].rotation)
                > 1e-3,
            "additive fire recoil should displace hand_r"
        );

        let mut palette = [Mat4::IDENTITY; MAX_BONES];
        bank.evaluate_bone_palette_with_montage(
            SKEL_MANNY_ID,
            &manny_skel,
            2.8,
            false,
            0.4,
            Some(&fire_mid),
            &mut palette,
        );
        assert!(palette.iter().all(|m| m.is_finite()));

        // Soldier Death holds final pose cleanly after clip end.
        let soldier_death_dur = bank
            .clip_duration_s(AnimRigKind::Soldier, AnimClipSlot::Death)
            .expect("Soldier Death duration");
        assert!((soldier_death_dur - 2.066_667).abs() < 0.02);
        let soldier_idle = bank.evaluate_pose_with_montage(
            SKEL_HERO_ID,
            &soldier_skel,
            0.0,
            false,
            0.2,
            None,
        );
        let mut soldier_death = MontagePlayback::default();
        soldier_death.trigger_default(AnimClipSlot::Death, soldier_death_dur);
        soldier_death.step(soldier_death_dur + 1.0);
        let soldier_dead = bank.evaluate_pose_with_montage(
            SKEL_HERO_ID,
            &soldier_skel,
            0.0,
            false,
            0.2,
            Some(&soldier_death),
        );
        assert_ne!(soldier_idle[1].rotation, soldier_dead[1].rotation);

        // Spider MeleeAttack produces a distinct finite pose from Spider Idle.
        let spider_melee_dur = bank
            .clip_duration_s(AnimRigKind::Spider, AnimClipSlot::MeleeAttack)
            .expect("Spider MeleeAttack duration");
        assert!((spider_melee_dur - 2.466_667).abs() < 0.02);
        let spider_idle = bank.evaluate_pose_with_montage(
            SKEL_SPIDER_ID,
            &spider_skel,
            0.0,
            false,
            0.1,
            None,
        );
        let mut spider_melee = MontagePlayback::default();
        spider_melee.trigger_default(AnimClipSlot::MeleeAttack, spider_melee_dur);
        spider_melee.step(0.6);
        let spider_attack = bank.evaluate_pose_with_montage(
            SKEL_SPIDER_ID,
            &spider_skel,
            0.0,
            false,
            0.1,
            Some(&spider_melee),
        );
        assert_ne!(spider_idle, spider_attack);
        bank.evaluate_bone_palette_with_montage(
            SKEL_SPIDER_ID,
            &spider_skel,
            0.0,
            false,
            0.1,
            Some(&spider_melee),
            &mut palette,
        );
        assert!(palette.iter().all(|m| m.is_finite()));
    }
}
