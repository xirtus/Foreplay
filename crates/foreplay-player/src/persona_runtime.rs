// SPDX-License-Identifier: MPL-2.0
//! Clean-room Foreplay Persona runtime manager for `foreplay-player` (`MPL-2.0`).
//!
//! Wires `foreplay-persona`, `foreplay-assets::persona_pack`,
//! `foreplay-physics::persona_cloth`, and `foreplay-render::persona_gpu` into a
//! unified runtime table for Fernbank resident replacements (`"2855"`–`"2858"`)
//! and hero presets (`"actor_male"`, `"actor_female"`):
//! - Automatic distance-based LOD selection (`HeroLod0` < 6 m, `NearLod1` < 18 m,
//!   `CrowdLod2` < 45 m, `ImpostorLod3` >= 45 m)
//! - Audio phoneme-to-viseme speech coarticulation (`PersonaSpeechAudioBridge`)
//! - Dirty-only 263->808 PSD RigLogic evaluation (`PersonaDirtyFlags`)
//! - Fixed-step XPBD garment cloth updates (`PersonaClothRig::step_fixed`)
//! - Packed 2-byte/vertex GPU frame dispatch emission (`PersonaGpuFrameDispatch`)

use bevy_math::{Quat, Vec2, Vec3};
use foreplay_assets::persona_pack::{PersonaCookedPack, cook_persona_pack_from_dna};
use foreplay_core::metahuman_contextual::FacsControl;
use foreplay_persona::{
    BodyMeasurements, DnaBehaviorData, DnaBlendshapeDrive, DnaBlendshapeVertexDelta,
    DnaDefinitionData, DnaGeometryData, DnaJointDrive, DnaPsdEntry, DnaWrinkleCurveMapping,
    DnaWriter, ExtremityProfile, GarmentBakeCache, GarmentDrapeSolver, HairCardAtlas,
    HairCardQuad, HairLockCluster, HairStrand, PatternPanel2D, PersonaBodyParams,
    PersonaDirtyFlags, PersonaExpressionState, PersonaLodTier, PersonaRigOutput,
    PersonaSpeechAudioBridge, RAW_EXPRESSION_COUNT, SeamEdge, SkinComplexionParams,
    SkinOpticsVertex, StrandToCardBaker, pack_skin_optics_vertices,
};
use foreplay_physics::persona_cloth::{PersonaBodyCapsule, PersonaClothRig};
use foreplay_render::persona_gpu::{PersonaGpuFrameDispatch, PersonaLodBudget};
use std::collections::BTreeMap;
use std::path::Path;

/// Canonical Fernbank resident and player hero IDs registered by [`PersonaPlayerManager::from_fernbank_or_synthetic`].
pub const FERNBANK_PERSONA_RESIDENT_IDS: [&str; 6] = [
    "2855",
    "2856",
    "2857",
    "2858",
    "actor_male",
    "actor_female",
];

/// Camera distance threshold (meters) below which `HeroLod0` is selected.
pub const PERSONA_LOD0_MAX_DIST_M: f32 = 6.0;

/// Camera distance threshold (meters) below which `NearLod1` is selected.
pub const PERSONA_LOD1_MAX_DIST_M: f32 = 18.0;

/// Camera distance threshold (meters) below which `CrowdLod2` is selected.
pub const PERSONA_LOD2_MAX_DIST_M: f32 = 45.0;

/// Fixed XPBD garment simulation step (60 Hz) used per cloth substep slice.
pub const PERSONA_CLOTH_FIXED_DT: f32 = 1.0 / 60.0;

/// XPBD substeps used at `HeroLod0`.
pub const PERSONA_CLOTH_SUBSTEPS_HERO: u32 = 4;

/// XPBD substeps used at `NearLod1`.
pub const PERSONA_CLOTH_SUBSTEPS_NEAR: u32 = 2;

/// XPBD substeps used at `CrowdLod2`.
pub const PERSONA_CLOTH_SUBSTEPS_CROWD: u32 = 1;

/// Gravity acceleration applied during Persona garment cloth simulation (m/s^2).
pub const PERSONA_CLOTH_GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);

/// Selects the active [`PersonaLodTier`] for a character at `camera_dist_m` meters.
#[must_use]
pub const fn select_lod_tier(camera_dist_m: f32) -> PersonaLodTier {
    if camera_dist_m < PERSONA_LOD0_MAX_DIST_M {
        PersonaLodTier::HeroLod0
    } else if camera_dist_m < PERSONA_LOD1_MAX_DIST_M {
        PersonaLodTier::NearLod1
    } else if camera_dist_m < PERSONA_LOD2_MAX_DIST_M {
        PersonaLodTier::CrowdLod2
    } else {
        PersonaLodTier::ImpostorLod3
    }
}

/// Live runtime state for a single Fernbank or player Persona character.
#[derive(Debug, Clone)]
pub struct PersonaResidentSlot {
    /// Character / resident body identifier (`"2855"`–`"2858"`, `"actor_male"`, `"actor_female"`).
    pub body_id: String,
    /// Clean-room cooked `FPPERS01` bundle (`MPL-2.0` RigLogic + `Apache-2.0` MHR).
    pub pack: PersonaCookedPack,
    /// Current 263-channel raw expressions and phoneme-viseme coarticulator.
    pub expr_state: PersonaExpressionState,
    /// Subsystem dirty flags enabling dirty-only rig evaluation.
    pub dirty: PersonaDirtyFlags,
    /// Preallocated 808-PSD rig evaluation output buffers.
    pub rig_output: PersonaRigOutput,
    /// Real-time phoneme audio bridge driving mouth/jaw FACS controls.
    pub speech: PersonaSpeechAudioBridge,
    /// Fixed-timestep XPBD garment cloth simulation rig.
    pub cloth: PersonaClothRig,
    /// Currently selected LOD tier.
    pub lod: PersonaLodTier,
}

impl PersonaResidentSlot {
    /// Instantiates a [`PersonaResidentSlot`] from a verified clean-room [`PersonaCookedPack`].
    #[must_use]
    pub fn from_pack(body_id: impl Into<String>, pack: PersonaCookedPack) -> Self {
        let body_id = body_id.into();
        let expr_state = PersonaExpressionState::default();
        let mut rig_output = PersonaRigOutput::preallocated_for(&pack.rig_solver);
        pack.rig_solver
            .evaluate_into(&expr_state.raw_expressions, &mut rig_output);
        let cloth = build_default_cloth_rig(&pack.body_params);
        Self {
            body_id,
            pack,
            expr_state,
            dirty: PersonaDirtyFlags::clean(),
            rig_output,
            speech: PersonaSpeechAudioBridge::default(),
            cloth,
            lod: PersonaLodTier::HeroLod0,
        }
    }
}

/// Runtime manager owning Fernbank resident (`"2855"`–`"2858"`) and hero
/// (`"actor_male"`, `"actor_female"`) [`PersonaResidentSlot`] instances.
#[derive(Debug, Clone)]
pub struct PersonaPlayerManager {
    /// Registered character slots keyed by body ID.
    pub residents: BTreeMap<String, PersonaResidentSlot>,
}

impl Default for PersonaPlayerManager {
    fn default() -> Self {
        Self::from_fernbank_or_synthetic()
    }
}

impl PersonaPlayerManager {
    /// Registers `"2855"`, `"2856"`, `"2857"`, `"2858"`, `"actor_male"`, and `"actor_female"`
    /// from local Fernbank `FPPERS01` bundles when present on disk, falling back cleanly
    /// to deterministic clean-room cooked synthetic [`PersonaCookedPack`]s with zero
    /// UE-EULA or Hyper archive dependencies.
    #[must_use]
    pub fn from_fernbank_or_synthetic() -> Self {
        let mut residents = BTreeMap::new();
        for &id in &FERNBANK_PERSONA_RESIDENT_IDS {
            let pack = try_load_fernbank_persona_pack(id)
                .unwrap_or_else(|| build_synthetic_resident_pack(id));
            residents.insert(id.to_owned(), PersonaResidentSlot::from_pack(id, pack));
        }
        Self { residents }
    }

    /// Returns an immutable reference to the slot registered under `id`.
    #[must_use]
    pub fn resident(&self, id: &str) -> Option<&PersonaResidentSlot> {
        self.residents.get(id)
    }

    /// Returns a mutable reference to the slot registered under `id`.
    #[must_use]
    pub fn resident_mut(&mut self, id: &str) -> Option<&mut PersonaResidentSlot> {
        self.residents.get_mut(id)
    }

    /// Advances a registered resident by `dt` seconds at `camera_dist_m`:
    /// 1. Selects [`PersonaLodTier`] from `camera_dist_m`.
    /// 2. Applies optional `phoneme_id` + `amplitude` speech coarticulation, marking `expression_dirty`.
    /// 3. Runs dirty-only 263->808 PSD RigLogic evaluation (skipped when clean or `ImpostorLod3`).
    /// 4. Steps XPBD garment cloth at fixed-step slices capped by LOD fidelity.
    /// 5. Emits a [`PersonaGpuFrameDispatch`] packet for `foreplay-render`.
    pub fn update_resident(
        &mut self,
        id: &str,
        camera_dist_m: f32,
        phoneme_id: Option<u8>,
        amplitude: f32,
        dt: f32,
    ) -> Option<PersonaGpuFrameDispatch> {
        let slot = self.residents.get_mut(id)?;

        // 1. Automatic distance-based LOD selection.
        slot.lod = select_lod_tier(camera_dist_m);

        // 2. Speech coarticulation (only dirties expressions when a phoneme is driven).
        if let Some(pid) = phoneme_id {
            slot.speech
                .apply_phoneme(pid, amplitude, dt, &mut slot.expr_state, &mut slot.dirty);
        }

        // 3. Dirty-only RigLogic evaluation (skip clean slots and distant billboard impostors).
        if slot.dirty.expression_dirty && slot.lod != PersonaLodTier::ImpostorLod3 {
            slot.pack
                .rig_solver
                .evaluate_into(&slot.expr_state.raw_expressions, &mut slot.rig_output);
            slot.dirty.expression_dirty = false;
        }

        // 4. Fixed-step XPBD cloth simulation scaled by LOD tier.
        let cloth_substeps = match slot.lod {
            PersonaLodTier::HeroLod0 => PERSONA_CLOTH_SUBSTEPS_HERO,
            PersonaLodTier::NearLod1 => PERSONA_CLOTH_SUBSTEPS_NEAR,
            PersonaLodTier::CrowdLod2 => PERSONA_CLOTH_SUBSTEPS_CROWD,
            PersonaLodTier::ImpostorLod3 => 0,
        };
        if cloth_substeps > 0 && dt.is_finite() && dt > 0.0 {
            let mut remaining = dt.min(0.1);
            while remaining > 1e-6 {
                let step_dt = remaining.min(PERSONA_CLOTH_FIXED_DT);
                slot.cloth
                    .step_fixed(step_dt, cloth_substeps, PERSONA_CLOTH_GRAVITY);
                remaining -= step_dt;
            }
        }

        // 5. Emit GPU frame dispatch and clear surface/groom dirty flags if serviced.
        let dispatch = build_frame_dispatch(slot);
        slot.dirty.skin_dirty = false;
        if slot.lod != PersonaLodTier::ImpostorLod3 {
            slot.dirty.hair_dirty = false;
            slot.dirty.body_dirty = false;
        }

        Some(dispatch)
    }
}

fn build_frame_dispatch(slot: &PersonaResidentSlot) -> PersonaGpuFrameDispatch {
    let budget = PersonaLodBudget::from_tier(slot.lod);
    let base_vert_count = slot
        .pack
        .provenance
        .mesh_vertex_counts
        .iter()
        .copied()
        .sum::<u32>() as usize;
    let fallback_verts = if base_vert_count == 0 {
        64
    } else {
        base_vert_count
    };

    let active_vert_count = match slot.lod {
        PersonaLodTier::HeroLod0 => fallback_verts.min(budget.max_triangles as usize),
        PersonaLodTier::NearLod1 => (fallback_verts / 2)
            .max(16)
            .min(budget.max_triangles as usize),
        PersonaLodTier::CrowdLod2 => (fallback_verts / 4)
            .max(8)
            .min(budget.max_triangles as usize),
        PersonaLodTier::ImpostorLod3 => 0,
    };

    let skin_verts = if active_vert_count == 0 {
        Vec::new()
    } else {
        build_skin_optics_samples(
            &slot.pack.skin_complexion,
            slot.pack.identity_hash,
            active_vert_count,
        )
    };

    let hair_quads: &[HairCardQuad] = if budget.use_hair_cards {
        let limit = match slot.lod {
            PersonaLodTier::NearLod1 => slot
                .pack
                .hair_atlas
                .quads
                .len()
                .min(budget.max_hair_strands as usize),
            PersonaLodTier::CrowdLod2 => slot
                .pack
                .hair_atlas
                .quads
                .len()
                .div_ceil(2)
                .min(budget.max_hair_strands as usize),
            _ => 0,
        };
        &slot.pack.hair_atlas.quads[..limit]
    } else {
        &[]
    };

    PersonaGpuFrameDispatch::from_persona(
        &slot.pack.skin_complexion,
        slot.lod,
        &skin_verts,
        hair_quads,
    )
}

fn build_skin_optics_samples(
    complexion: &SkinComplexionParams,
    identity_hash: u64,
    vertex_count: usize,
) -> Vec<SkinOpticsVertex> {
    let base_scatter = (complexion.scatter_radius_mm / 3.0).clamp(0.15, 0.95);
    let seed_bias = ((identity_hash & 0xFF) as f32) / 255.0 * 0.08;
    let mut radii = Vec::with_capacity(vertex_count);
    let mut thicknesses = Vec::with_capacity(vertex_count);
    for i in 0..vertex_count {
        let phase = (i as f32 / vertex_count.max(1) as f32) * std::f32::consts::TAU;
        let r = (base_scatter + 0.12 * phase.sin() + seed_bias).clamp(0.05, 1.0);
        let t = (0.55 + 0.30 * phase.cos() - 0.5 * seed_bias).clamp(0.05, 1.0);
        radii.push(r);
        thicknesses.push(t);
    }
    pack_skin_optics_vertices(&radii, &thicknesses)
}

fn try_load_fernbank_persona_pack(id: &str) -> Option<PersonaCookedPack> {
    let candidates = [
        format!("port_mounts/fernbank/persona/{id}.fppers"),
        format!("port_mounts/fernbank/motion/{id}.fppers"),
    ];
    for rel in candidates {
        let path = Path::new(&rel);
        if path.is_file()
            && let Ok(bytes) = std::fs::read(path)
            && let Ok(pack) = PersonaCookedPack::from_bytes(&bytes)
            && pack.verify_zero_ue_eula_provenance().is_ok()
        {
            return Some(pack);
        }
    }
    None
}

#[derive(Clone, Copy)]
struct ResidentSynthSpec {
    archetype_name: &'static str,
    measurements: BodyMeasurements,
    extremities: ExtremityProfile,
    complexion: SkinComplexionParams,
    hair_tint: Vec3,
}

fn synth_spec_for_id(id: &str) -> ResidentSynthSpec {
    let base_sss = SkinComplexionParams::default().separable_sss_weights;
    match id {
        "2855" => ResidentSynthSpec {
            archetype_name: "fernbank_resident_2855",
            measurements: BodyMeasurements {
                height_cm: 176.0,
                chest_cm: 98.0,
                waist_cm: 82.0,
                hips_cm: 96.0,
                inseam_cm: 82.0,
                shoulder_width_cm: 45.0,
                arm_length_cm: 62.0,
            },
            extremities: ExtremityProfile::default(),
            complexion: SkinComplexionParams {
                melanin: 0.28,
                hemoglobin_flush: 0.32,
                scatter_radius_mm: 1.9,
                pore_scale: 1.05,
                oil_sheen: 0.24,
                sweat_amount: 0.02,
                freckle_density: 0.08,
                ior: 1.4,
                separable_sss_weights: base_sss,
            },
            hair_tint: Vec3::new(0.16, 0.10, 0.06),
        },
        "2856" => ResidentSynthSpec {
            archetype_name: "fernbank_resident_2856",
            measurements: BodyMeasurements {
                height_cm: 172.0,
                chest_cm: 94.0,
                waist_cm: 78.0,
                hips_cm: 94.0,
                inseam_cm: 79.0,
                shoulder_width_cm: 43.0,
                arm_length_cm: 60.0,
            },
            extremities: ExtremityProfile::default(),
            complexion: SkinComplexionParams {
                melanin: 0.48,
                hemoglobin_flush: 0.28,
                scatter_radius_mm: 1.65,
                pore_scale: 1.0,
                oil_sheen: 0.26,
                sweat_amount: 0.04,
                freckle_density: 0.04,
                ior: 1.4,
                separable_sss_weights: base_sss,
            },
            hair_tint: Vec3::new(0.08, 0.06, 0.05),
        },
        "2857" => ResidentSynthSpec {
            archetype_name: "fernbank_resident_2857",
            measurements: BodyMeasurements {
                height_cm: 167.0,
                chest_cm: 88.0,
                waist_cm: 68.0,
                hips_cm: 94.0,
                inseam_cm: 78.0,
                shoulder_width_cm: 39.0,
                arm_length_cm: 57.0,
            },
            extremities: ExtremityProfile {
                hand_scale: 0.94,
                finger_taper: 0.25,
                nail_length: 0.35,
                foot_arch: 0.55,
                toe_spread: -0.05,
            },
            complexion: SkinComplexionParams {
                melanin: 0.20,
                hemoglobin_flush: 0.36,
                scatter_radius_mm: 2.05,
                pore_scale: 0.92,
                oil_sheen: 0.20,
                sweat_amount: 0.0,
                freckle_density: 0.14,
                ior: 1.4,
                separable_sss_weights: base_sss,
            },
            hair_tint: Vec3::new(0.32, 0.20, 0.11),
        },
        "2858" => ResidentSynthSpec {
            archetype_name: "fernbank_resident_2858",
            measurements: BodyMeasurements {
                height_cm: 164.0,
                chest_cm: 86.0,
                waist_cm: 66.0,
                hips_cm: 92.0,
                inseam_cm: 76.0,
                shoulder_width_cm: 38.0,
                arm_length_cm: 56.0,
            },
            extremities: ExtremityProfile {
                hand_scale: 0.92,
                finger_taper: 0.30,
                nail_length: 0.30,
                foot_arch: 0.50,
                toe_spread: 0.0,
            },
            complexion: SkinComplexionParams {
                melanin: 0.62,
                hemoglobin_flush: 0.26,
                scatter_radius_mm: 1.5,
                pore_scale: 0.95,
                oil_sheen: 0.28,
                sweat_amount: 0.03,
                freckle_density: 0.02,
                ior: 1.4,
                separable_sss_weights: base_sss,
            },
            hair_tint: Vec3::new(0.06, 0.05, 0.04),
        },
        "actor_male" => ResidentSynthSpec {
            archetype_name: "fernbank_wayfarer_male",
            measurements: BodyMeasurements {
                height_cm: 175.0,
                chest_cm: 98.0,
                waist_cm: 80.0,
                hips_cm: 96.0,
                inseam_cm: 81.0,
                shoulder_width_cm: 44.5,
                arm_length_cm: 61.5,
            },
            extremities: ExtremityProfile::default(),
            complexion: SkinComplexionParams {
                melanin: 0.30,
                hemoglobin_flush: 0.34,
                scatter_radius_mm: 1.85,
                pore_scale: 1.0,
                oil_sheen: 0.22,
                sweat_amount: 0.02,
                freckle_density: 0.06,
                ior: 1.4,
                separable_sss_weights: base_sss,
            },
            hair_tint: Vec3::new(0.14, 0.09, 0.06),
        },
        "actor_female" => ResidentSynthSpec {
            archetype_name: "fernbank_wayfarer_female",
            measurements: BodyMeasurements {
                height_cm: 168.0,
                chest_cm: 88.0,
                waist_cm: 67.0,
                hips_cm: 95.0,
                inseam_cm: 79.0,
                shoulder_width_cm: 39.5,
                arm_length_cm: 57.5,
            },
            extremities: ExtremityProfile {
                hand_scale: 0.94,
                finger_taper: 0.25,
                nail_length: 0.35,
                foot_arch: 0.55,
                toe_spread: -0.05,
            },
            complexion: SkinComplexionParams {
                melanin: 0.24,
                hemoglobin_flush: 0.38,
                scatter_radius_mm: 2.0,
                pore_scale: 0.90,
                oil_sheen: 0.20,
                sweat_amount: 0.01,
                freckle_density: 0.10,
                ior: 1.4,
                separable_sss_weights: base_sss,
            },
            hair_tint: Vec3::new(0.28, 0.17, 0.09),
        },
        _ => ResidentSynthSpec {
            archetype_name: "fernbank_persona_custom",
            measurements: BodyMeasurements::default(),
            extremities: ExtremityProfile::default(),
            complexion: SkinComplexionParams::default(),
            hair_tint: Vec3::new(0.18, 0.11, 0.07),
        },
    }
}

fn build_synthetic_resident_pack(id: &str) -> PersonaCookedPack {
    let spec = synth_spec_for_id(id);
    let height_m = spec.measurements.height_cm * 0.01;
    let scale_h = height_m / 1.75;

    let def = DnaDefinitionData {
        joint_names: vec![
            "root".into(),
            "pelvis".into(),
            "spine_03".into(),
            "neck_01".into(),
            "head".into(),
            "jaw".into(),
            "lip_upper".into(),
            "lip_lower".into(),
            "brow_l".into(),
            "brow_r".into(),
            "eyelid_l".into(),
            "eyelid_r".into(),
        ],
        mesh_names: vec![format!("{}_head_body_lod0", spec.archetype_name)],
        parent_indices: vec![-1, 0, 1, 2, 3, 4, 4, 5, 4, 4, 4, 4],
        rest_positions_m: vec![
            Vec3::ZERO,
            Vec3::new(0.0, 0.96 * scale_h, 0.0),
            Vec3::new(0.0, 0.44 * scale_h, 0.0),
            Vec3::new(0.0, 0.18 * scale_h, 0.0),
            Vec3::new(0.0, 0.11 * scale_h, 0.01),
            Vec3::new(0.0, -0.055, 0.035),
            Vec3::new(0.0, -0.025, 0.085),
            Vec3::new(0.0, -0.018, 0.052),
            Vec3::new(-0.028, 0.042, 0.078),
            Vec3::new(0.028, 0.042, 0.078),
            Vec3::new(-0.030, 0.022, 0.075),
            Vec3::new(0.030, 0.022, 0.075),
        ],
        rest_rotations: vec![Quat::IDENTITY; 12],
    };

    let psd_base = RAW_EXPRESSION_COUNT as u16;
    let behv = DnaBehaviorData {
        psd_entries: vec![
            DnaPsdEntry {
                psd_row: 0,
                raw_col: FacsControl::JawOpen.index() as u16,
                weight: 1.0,
            },
            DnaPsdEntry {
                psd_row: 0,
                raw_col: FacsControl::MouthFunnel.index() as u16,
                weight: 1.25,
            },
            DnaPsdEntry {
                psd_row: 1,
                raw_col: FacsControl::JawOpen.index() as u16,
                weight: 1.0,
            },
            DnaPsdEntry {
                psd_row: 1,
                raw_col: FacsControl::MouthLowerDownLeft.index() as u16,
                weight: 1.2,
            },
            DnaPsdEntry {
                psd_row: 2,
                raw_col: FacsControl::MouthPucker.index() as u16,
                weight: 1.0,
            },
            DnaPsdEntry {
                psd_row: 2,
                raw_col: FacsControl::MouthFunnel.index() as u16,
                weight: 1.15,
            },
            DnaPsdEntry {
                psd_row: 3,
                raw_col: FacsControl::MouthSmileLeft.index() as u16,
                weight: 1.0,
            },
            DnaPsdEntry {
                psd_row: 3,
                raw_col: FacsControl::MouthSmileRight.index() as u16,
                weight: 1.0,
            },
        ],
        joint_drives: vec![
            // Jaw (joint 5)
            DnaJointDrive {
                joint_index: 5,
                control_channel: FacsControl::JawOpen.index() as u16,
                translation_m: [0.0, -0.016, -0.004],
                rotation_deg: [24.0, 0.0, 0.0],
                scale: [0.0; 3],
            },
            DnaJointDrive {
                joint_index: 5,
                control_channel: FacsControl::JawForward.index() as u16,
                translation_m: [0.0, 0.0, 0.010],
                rotation_deg: [0.0; 3],
                scale: [0.0; 3],
            },
            DnaJointDrive {
                joint_index: 5,
                control_channel: FacsControl::MouthClose.index() as u16,
                translation_m: [0.0, 0.005, 0.0],
                rotation_deg: [-6.0, 0.0, 0.0],
                scale: [0.0; 3],
            },
            DnaJointDrive {
                joint_index: 5,
                control_channel: psd_base,
                translation_m: [0.0, -0.004, 0.006],
                rotation_deg: [4.0, 0.0, 0.0],
                scale: [0.0; 3],
            },
            // Upper lip (joint 6)
            DnaJointDrive {
                joint_index: 6,
                control_channel: FacsControl::MouthUpperUpLeft.index() as u16,
                translation_m: [0.0, 0.005, 0.002],
                rotation_deg: [-4.0, 0.0, 0.0],
                scale: [0.0; 3],
            },
            DnaJointDrive {
                joint_index: 6,
                control_channel: FacsControl::MouthUpperUpRight.index() as u16,
                translation_m: [0.0, 0.005, 0.002],
                rotation_deg: [-4.0, 0.0, 0.0],
                scale: [0.0; 3],
            },
            DnaJointDrive {
                joint_index: 6,
                control_channel: FacsControl::MouthSmileLeft.index() as u16,
                translation_m: [0.0, 0.004, -0.003],
                rotation_deg: [0.0, 0.0, 3.0],
                scale: [0.0; 3],
            },
            DnaJointDrive {
                joint_index: 6,
                control_channel: FacsControl::MouthSmileRight.index() as u16,
                translation_m: [0.0, 0.004, -0.003],
                rotation_deg: [0.0, 0.0, -3.0],
                scale: [0.0; 3],
            },
            DnaJointDrive {
                joint_index: 6,
                control_channel: FacsControl::MouthStretchLeft.index() as u16,
                translation_m: [0.0, 0.001, -0.004],
                rotation_deg: [0.0; 3],
                scale: [0.04, 0.0, 0.0],
            },
            DnaJointDrive {
                joint_index: 6,
                control_channel: FacsControl::MouthStretchRight.index() as u16,
                translation_m: [0.0, 0.001, -0.004],
                rotation_deg: [0.0; 3],
                scale: [0.04, 0.0, 0.0],
            },
            DnaJointDrive {
                joint_index: 6,
                control_channel: FacsControl::MouthShrugUpper.index() as u16,
                translation_m: [0.0, 0.003, 0.004],
                rotation_deg: [-3.0, 0.0, 0.0],
                scale: [0.0; 3],
            },
            DnaJointDrive {
                joint_index: 6,
                control_channel: psd_base + 3,
                translation_m: [0.0, 0.003, -0.002],
                rotation_deg: [0.0; 3],
                scale: [0.0; 3],
            },
            // Lower lip (joint 7)
            DnaJointDrive {
                joint_index: 7,
                control_channel: FacsControl::MouthFunnel.index() as u16,
                translation_m: [0.0, 0.0, 0.012],
                rotation_deg: [5.0, 0.0, 0.0],
                scale: [0.0; 3],
            },
            DnaJointDrive {
                joint_index: 7,
                control_channel: FacsControl::MouthPucker.index() as u16,
                translation_m: [0.0, 0.002, 0.015],
                rotation_deg: [-4.0, 0.0, 0.0],
                scale: [-0.08, 0.0, 0.0],
            },
            DnaJointDrive {
                joint_index: 7,
                control_channel: FacsControl::MouthLowerDownLeft.index() as u16,
                translation_m: [0.0, -0.006, 0.002],
                rotation_deg: [6.0, 0.0, 0.0],
                scale: [0.0; 3],
            },
            DnaJointDrive {
                joint_index: 7,
                control_channel: FacsControl::MouthLowerDownRight.index() as u16,
                translation_m: [0.0, -0.006, 0.002],
                rotation_deg: [6.0, 0.0, 0.0],
                scale: [0.0; 3],
            },
            DnaJointDrive {
                joint_index: 7,
                control_channel: FacsControl::MouthRollLower.index() as u16,
                translation_m: [0.0, 0.002, -0.005],
                rotation_deg: [-8.0, 0.0, 0.0],
                scale: [0.0; 3],
            },
            DnaJointDrive {
                joint_index: 7,
                control_channel: FacsControl::TongueOut.index() as u16,
                translation_m: [0.0, -0.002, 0.014],
                rotation_deg: [4.0, 0.0, 0.0],
                scale: [0.0; 3],
            },
            DnaJointDrive {
                joint_index: 7,
                control_channel: psd_base + 1,
                translation_m: [0.0, -0.004, 0.002],
                rotation_deg: [3.0, 0.0, 0.0],
                scale: [0.0; 3],
            },
            DnaJointDrive {
                joint_index: 7,
                control_channel: psd_base + 2,
                translation_m: [0.0, 0.0, 0.008],
                rotation_deg: [0.0; 3],
                scale: [0.0; 3],
            },
            // Brows & eyelids (joints 8..11)
            DnaJointDrive {
                joint_index: 8,
                control_channel: FacsControl::BrowInnerUp.index() as u16,
                translation_m: [0.0, 0.006, 0.0],
                rotation_deg: [-5.0, 0.0, 0.0],
                scale: [0.0; 3],
            },
            DnaJointDrive {
                joint_index: 9,
                control_channel: FacsControl::BrowInnerUp.index() as u16,
                translation_m: [0.0, 0.006, 0.0],
                rotation_deg: [-5.0, 0.0, 0.0],
                scale: [0.0; 3],
            },
            DnaJointDrive {
                joint_index: 10,
                control_channel: FacsControl::EyeBlinkLeft.index() as u16,
                translation_m: [0.0, -0.008, 0.0],
                rotation_deg: [18.0, 0.0, 0.0],
                scale: [0.0; 3],
            },
            DnaJointDrive {
                joint_index: 11,
                control_channel: FacsControl::EyeBlinkRight.index() as u16,
                translation_m: [0.0, -0.008, 0.0],
                rotation_deg: [18.0, 0.0, 0.0],
                scale: [0.0; 3],
            },
        ],
        blendshape_count: 4,
        blendshape_drives: vec![
            DnaBlendshapeDrive {
                blendshape_index: 0,
                control_channel: FacsControl::JawOpen.index() as u16,
                weight: 1.0,
            },
            DnaBlendshapeDrive {
                blendshape_index: 1,
                control_channel: FacsControl::MouthPucker.index() as u16,
                weight: 0.75,
            },
            DnaBlendshapeDrive {
                blendshape_index: 1,
                control_channel: FacsControl::MouthFunnel.index() as u16,
                weight: 0.65,
            },
            DnaBlendshapeDrive {
                blendshape_index: 2,
                control_channel: FacsControl::MouthSmileLeft.index() as u16,
                weight: 0.6,
            },
            DnaBlendshapeDrive {
                blendshape_index: 2,
                control_channel: FacsControl::MouthSmileRight.index() as u16,
                weight: 0.6,
            },
            DnaBlendshapeDrive {
                blendshape_index: 3,
                control_channel: psd_base,
                weight: 0.9,
            },
        ],
        wrinkle_mappings: vec![
            DnaWrinkleCurveMapping {
                curve_name: "forehead_inner_brow".into(),
                wrinkle_map_index: 0,
                control_channel: FacsControl::BrowInnerUp.index() as u16,
                from_value: 0.0,
                to_value: 1.0,
                slope: 1.0,
                cut: 0.0,
            },
            DnaWrinkleCurveMapping {
                curve_name: "nasolabial_smile".into(),
                wrinkle_map_index: 1,
                control_channel: psd_base + 3,
                from_value: 0.0,
                to_value: 1.0,
                slope: 1.0,
                cut: 0.0,
            },
        ],
    };

    let geom = DnaGeometryData {
        mesh_vertex_counts: vec![256],
        blendshape_deltas: vec![
            DnaBlendshapeVertexDelta {
                mesh_index: 0,
                blendshape_index: 0,
                vertex_index: 16,
                delta_m: Vec3::new(0.0, -0.015, -0.004),
            },
            DnaBlendshapeVertexDelta {
                mesh_index: 0,
                blendshape_index: 1,
                vertex_index: 32,
                delta_m: Vec3::new(0.0, 0.002, 0.014),
            },
            DnaBlendshapeVertexDelta {
                mesh_index: 0,
                blendshape_index: 2,
                vertex_index: 48,
                delta_m: Vec3::new(0.009, 0.006, -0.003),
            },
            DnaBlendshapeVertexDelta {
                mesh_index: 0,
                blendshape_index: 3,
                vertex_index: 64,
                delta_m: Vec3::new(0.0, -0.008, 0.010),
            },
        ],
    };

    let dna_bytes = DnaWriter::write_synthetic_full_dna(&def, &behv, &geom);
    let mut pack = cook_persona_pack_from_dna(spec.archetype_name, &dna_bytes)
        .expect("synthetic clean-room DNA cooking must succeed");

    pack.body_params = PersonaBodyParams {
        measurements: spec.measurements,
        extremities: spec.extremities,
        shape_weights: vec![0.25, -0.1],
        shoulder_balance: 0.0,
        crease_intensity: 0.5,
    };
    pack.skin_complexion = spec.complexion;
    pack.hair_atlas = build_default_hair_atlas(height_m, spec.hair_tint);
    let cloth_rig = build_default_cloth_rig(&pack.body_params);
    pack.garment_cache = cloth_rig
        .bake_cache
        .unwrap_or_else(|| GarmentBakeCache::new(Vec::new(), 60.0));

    pack.verify_zero_ue_eula_provenance()
        .expect("synthetic Fernbank Persona pack must verify clean-room provenance");
    pack
}

fn build_default_hair_atlas(height_m: f32, tint: Vec3) -> HairCardAtlas {
    let crown_y = height_m - 0.04;
    let strands = vec![
        HairStrand {
            root_pos: Vec3::new(0.0, crown_y, 0.02),
            root_normal: Vec3::Y,
            control_points: vec![
                Vec3::new(0.0, crown_y + 0.01, -0.04),
                Vec3::new(0.0, crown_y - 0.10, -0.10),
            ],
            widths: vec![0.024, 0.020, 0.014],
            tint,
        },
        HairStrand {
            root_pos: Vec3::new(-0.06, crown_y - 0.03, 0.01),
            root_normal: Vec3::new(-0.8, 0.6, 0.0).normalize(),
            control_points: vec![
                Vec3::new(-0.09, crown_y - 0.08, -0.02),
                Vec3::new(-0.09, crown_y - 0.18, -0.04),
            ],
            widths: vec![0.022, 0.018, 0.012],
            tint,
        },
        HairStrand {
            root_pos: Vec3::new(0.06, crown_y - 0.03, 0.01),
            root_normal: Vec3::new(0.8, 0.6, 0.0).normalize(),
            control_points: vec![
                Vec3::new(0.09, crown_y - 0.08, -0.02),
                Vec3::new(0.09, crown_y - 0.18, -0.04),
            ],
            widths: vec![0.022, 0.018, 0.012],
            tint,
        },
        HairStrand {
            root_pos: Vec3::new(0.0, crown_y - 0.05, -0.07),
            root_normal: Vec3::NEG_Z,
            control_points: vec![
                Vec3::new(0.0, crown_y - 0.13, -0.11),
                Vec3::new(0.0, crown_y - 0.22, -0.11),
            ],
            widths: vec![0.026, 0.022, 0.015],
            tint,
        },
    ];
    let clusters = vec![
        HairLockCluster {
            id: 1,
            guide_index: 0,
            strand_indices: vec![0],
            clump_factor: 0.7,
            curl_amplitude: 0.01,
        },
        HairLockCluster {
            id: 2,
            guide_index: 1,
            strand_indices: vec![1],
            clump_factor: 0.65,
            curl_amplitude: 0.015,
        },
        HairLockCluster {
            id: 3,
            guide_index: 2,
            strand_indices: vec![2],
            clump_factor: 0.65,
            curl_amplitude: 0.015,
        },
        HairLockCluster {
            id: 4,
            guide_index: 3,
            strand_indices: vec![3],
            clump_factor: 0.75,
            curl_amplitude: 0.01,
        },
    ];
    StrandToCardBaker::bake_cards(&strands, &clusters, 4, 2)
}

fn build_default_cloth_rig(body_params: &PersonaBodyParams) -> PersonaClothRig {
    let height_scale = (body_params.measurements.height_cm / 175.0).clamp(0.6, 1.5);
    let top_y = 1.38 * height_scale;
    let hem_y = 0.88 * height_scale;

    let front_panel = PatternPanel2D {
        name: "front_tunic".to_string(),
        vertices_2d: vec![
            Vec2::new(-0.18, top_y),
            Vec2::new(0.18, top_y),
            Vec2::new(0.20, hem_y),
            Vec2::new(-0.20, hem_y),
        ],
        triangles: vec![[0, 3, 2], [0, 2, 1]],
        stretch_stiffness: 0.94,
        bend_stiffness: 0.45,
    };
    let back_panel = PatternPanel2D {
        name: "back_tunic".to_string(),
        vertices_2d: vec![
            Vec2::new(-0.18, top_y),
            Vec2::new(0.18, top_y),
            Vec2::new(0.20, hem_y),
            Vec2::new(-0.20, hem_y),
        ],
        triangles: vec![[0, 3, 2], [0, 2, 1]],
        stretch_stiffness: 0.94,
        bend_stiffness: 0.45,
    };
    let seams = [
        SeamEdge {
            panel_a: 0,
            edge_a: [0, 3],
            panel_b: 1,
            edge_b: [0, 3],
        },
        SeamEdge {
            panel_a: 0,
            edge_a: [1, 2],
            panel_b: 1,
            edge_b: [1, 2],
        },
    ];

    let mut solver = GarmentDrapeSolver::from_patterns(&[front_panel, back_panel], &seams);
    // Pin left/right collar shoulders on both front (0, 1) and back (4, 5) panels.
    solver.pin_particle(0);
    solver.pin_particle(1);
    solver.pin_particle(4);
    solver.pin_particle(5);

    let capsules = vec![PersonaBodyCapsule::new(
        Vec3::new(0.0, 0.86 * height_scale, 0.0),
        Vec3::new(0.0, top_y, 0.0),
        0.14,
    )];

    let mut bake_cache = GarmentBakeCache::new(solver.particles.clone(), 60.0);
    bake_cache.encode_frame(&solver.particles);

    PersonaClothRig::new(solver, capsules, Some(bake_cache))
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_render::persona_gpu::PersonaGpuFrameDispatch;

    #[test]
    fn registers_all_fernbank_residents_and_actors_with_clean_room_packs() {
        let mgr = PersonaPlayerManager::from_fernbank_or_synthetic();
        assert_eq!(mgr.residents.len(), 6);

        for &id in &FERNBANK_PERSONA_RESIDENT_IDS {
            let slot = mgr
                .resident(id)
                .unwrap_or_else(|| panic!("expected resident '{id}' to be registered"));
            assert_eq!(slot.body_id, id);
            assert!(
                slot.pack.verify_zero_ue_eula_provenance().is_ok(),
                "pack for '{id}' must satisfy clean-room zero-UE-EULA provenance"
            );
            assert!(slot.pack.provenance.clean_room_verified);
            assert!(slot.pack.provenance.zero_ue_eula);
            assert_eq!(slot.pack.provenance.mhr_basis_license, "Apache-2.0");
            assert!(!slot.pack.hair_atlas.quads.is_empty());
            assert_eq!(
                slot.rig_output.joint_deltas.len(),
                slot.pack.rig_solver.joint_count()
            );
            assert_eq!(
                slot.rig_output.blendshape_weights.len(),
                slot.pack.rig_solver.blendshape_count
            );

            // Round-trip FPPERS01 serialization check.
            let bytes = slot.pack.to_bytes();
            let decoded = PersonaCookedPack::from_bytes(&bytes)
                .expect("FPPERS01 round-trip must succeed for every registered slot");
            assert_eq!(decoded.identity_hash, slot.pack.identity_hash);
        }

        // Wayfarer hero heights match Track F spec (175 cm male, 168 cm female).
        assert!(
            (mgr.residents["actor_male"]
                .pack
                .body_params
                .measurements
                .height_cm
                - 175.0)
                .abs()
                < 1e-4
        );
        assert!(
            (mgr.residents["actor_female"]
                .pack
                .body_params
                .measurements
                .height_cm
                - 168.0)
                .abs()
                < 1e-4
        );
    }

    #[test]
    fn lod_tier_transitions_match_distance_thresholds_and_gpu_budgets() {
        let mut mgr = PersonaPlayerManager::from_fernbank_or_synthetic();

        // < 6.0 m -> HeroLod0
        let d_hero = mgr
            .update_resident("2855", 5.99, None, 0.0, 1.0 / 60.0)
            .expect("2855 must exist");
        assert_eq!(mgr.residents["2855"].lod, PersonaLodTier::HeroLod0);
        assert_eq!(d_hero.lod_budget.tier, PersonaLodTier::HeroLod0);
        assert_eq!(d_hero.lod_budget.sss_taps, 6);
        assert!(!d_hero.lod_budget.use_hair_cards);

        // [6.0, 18.0) -> NearLod1
        let d_near = mgr
            .update_resident("2855", 6.0, None, 0.0, 1.0 / 60.0)
            .expect("2855 must exist");
        assert_eq!(mgr.residents["2855"].lod, PersonaLodTier::NearLod1);
        assert_eq!(d_near.lod_budget.tier, PersonaLodTier::NearLod1);
        assert_eq!(d_near.lod_budget.sss_taps, 4);
        assert!(d_near.lod_budget.use_hair_cards);
        assert!(d_near.hair_card_count > 0);

        // [18.0, 45.0) -> CrowdLod2
        let d_crowd = mgr
            .update_resident("2855", 18.0, None, 0.0, 1.0 / 60.0)
            .expect("2855 must exist");
        assert_eq!(mgr.residents["2855"].lod, PersonaLodTier::CrowdLod2);
        assert_eq!(d_crowd.lod_budget.tier, PersonaLodTier::CrowdLod2);
        assert_eq!(d_crowd.lod_budget.sss_taps, 2);
        assert!(d_crowd.lod_budget.use_hair_cards);
        assert!(d_crowd.hair_card_count > 0);
        assert!(d_crowd.hair_card_count <= d_near.hair_card_count);

        // >= 45.0 m -> ImpostorLod3
        let d_imp = mgr
            .update_resident("2855", 45.0, None, 0.0, 1.0 / 60.0)
            .expect("2855 must exist");
        assert_eq!(mgr.residents["2855"].lod, PersonaLodTier::ImpostorLod3);
        assert_eq!(d_imp.lod_budget.tier, PersonaLodTier::ImpostorLod3);
        assert_eq!(d_imp.lod_budget.sss_taps, 0);
        assert_eq!(d_imp.vertex_count, 0);
        assert_eq!(d_imp.hair_card_count, 0);

        // Moving back close restores HeroLod0.
        let d_back = mgr
            .update_resident("2855", 2.5, None, 0.0, 1.0 / 60.0)
            .expect("2855 must exist");
        assert_eq!(mgr.residents["2855"].lod, PersonaLodTier::HeroLod0);
        assert_eq!(d_back.lod_budget.tier, PersonaLodTier::HeroLod0);

        // Unknown resident returns None.
        assert!(
            mgr.update_resident("unknown_id", 2.0, None, 0.0, 1.0 / 60.0)
                .is_none()
        );
    }

    #[test]
    fn speech_drives_expression_coarticulation_and_dirty_only_rig_eval() {
        let mut mgr = PersonaPlayerManager::from_fernbank_or_synthetic();

        // Neutral initial state should be clean.
        assert!(!mgr.residents["actor_male"].dirty.expression_dirty);
        let initial_rig = mgr.residents["actor_male"].rig_output.clone();

        // Mutating raw_expressions WITHOUT setting expression_dirty must skip rig evaluation.
        mgr.resident_mut("actor_male")
            .unwrap()
            .expr_state
            .raw_expressions[FacsControl::JawOpen.index()] = 0.7;
        mgr.update_resident("actor_male", 3.0, None, 0.0, 1.0 / 60.0)
            .unwrap();
        assert_eq!(
            mgr.residents["actor_male"].rig_output, initial_rig,
            "clean slot must skip rig_solver evaluation even when raw_expressions changed"
        );

        // Setting expression_dirty = true triggers evaluation and clears the flag.
        mgr.resident_mut("actor_male")
            .unwrap()
            .dirty
            .expression_dirty = true;
        mgr.update_resident("actor_male", 3.0, None, 0.0, 1.0 / 60.0)
            .unwrap();
        assert!(!mgr.residents["actor_male"].dirty.expression_dirty);
        assert_ne!(mgr.residents["actor_male"].rig_output, initial_rig);

        // Speech-driven open vowel phoneme (`AA` = 10) on `actor_female` coarticulates JawOpen,
        // triggers rig evaluation, updates PSD/joint deltas/blendshapes, and clears dirty flag.
        mgr.update_resident("actor_female", 2.5, Some(10), 0.9, 1.0 / 60.0)
            .unwrap();
        let female = &mgr.residents["actor_female"];
        assert!(!female.dirty.expression_dirty);
        assert!(
            female.expr_state.raw_expressions[FacsControl::JawOpen.index()] > 0.3,
            "AA phoneme should drive JawOpen raw expression"
        );
        assert!(
            female.rig_output.joint_deltas[5].rx > 5.0,
            "Jaw joint should rotate open under AA speech phoneme"
        );
        assert!(
            female.rig_output.blendshape_weights[0] > 0.3,
            "jaw_open blendshape weight should reflect AA speech"
        );

        // Rounded vowel phoneme (`OU` = 14) drives MouthPucker + MouthFunnel + PSD corrective channel.
        mgr.update_resident("actor_female", 2.5, Some(14), 0.95, 1.0 / 60.0)
            .unwrap();
        let female_ou = &mgr.residents["actor_female"];
        assert!(
            female_ou.expr_state.raw_expressions[FacsControl::MouthPucker.index()] > 0.4,
            "OU phoneme should drive MouthPucker"
        );
        assert!(
            female_ou.expr_state.raw_expressions[FacsControl::MouthFunnel.index()] > 0.2,
            "OU phoneme should drive MouthFunnel"
        );
        assert!(
            female_ou.rig_output.psd_values[2] > 0.05,
            "OU pucker+funnel PSD channel should activate"
        );
    }

    #[test]
    fn emits_valid_gpu_frame_dispatch_and_steps_cloth_fixed_dt() {
        let mut mgr = PersonaPlayerManager::from_fernbank_or_synthetic();
        let initial_particles = mgr.residents["2857"].cloth.solver.particles.clone();

        // Step 10 frames at HeroLod0 (2.0 m) with 60 Hz dt.
        let mut last_dispatch = None;
        for _ in 0..10 {
            last_dispatch = mgr.update_resident("2857", 2.0, Some(13), 0.8, 1.0 / 60.0);
        }
        let dispatch_hero = last_dispatch.expect("dispatch must be emitted");
        let expected_quad_count = {
            let slot = &mgr.residents["2857"];

            // Uniforms and packed 2B/vertex skin optics must match pack complexion and round-trip.
            assert_eq!(
                dispatch_hero.uniforms,
                slot.pack.skin_complexion.pack_wgsl_uniforms()
            );
            assert_eq!(dispatch_hero.vertex_count, 256);
            assert_eq!(dispatch_hero.packed_skin_optics.len(), 128);
            let unpacked = PersonaGpuFrameDispatch::unpack_skin_optics_u32(
                &dispatch_hero.packed_skin_optics,
                dispatch_hero.vertex_count as usize,
            );
            assert_eq!(unpacked.len(), 256);

            // Cloth pinned collar particles remain anchored while dynamic hem particles settle smoothly.
            assert_eq!(slot.cloth.solver.particles[0], initial_particles[0]);
            assert_eq!(slot.cloth.solver.particles[1], initial_particles[1]);
            assert_ne!(
                slot.cloth.solver.particles[2], initial_particles[2],
                "free cloth hem particles must advance during fixed-step update"
            );
            for &p in &slot.cloth.solver.particles {
                assert!(p.is_finite(), "cloth particle must stay finite: {p:?}");
            }
            slot.pack.hair_atlas.quads.len()
        };

        // NearLod1 dispatch shrinks skin optics count and switches to baked hair card quads.
        let dispatch_near = mgr
            .update_resident("2857", 10.0, None, 0.0, 1.0 / 60.0)
            .expect("NearLod1 dispatch must be emitted");
        assert!(dispatch_near.vertex_count < dispatch_hero.vertex_count);
        assert!(dispatch_near.hair_card_count > 0);
        assert_eq!(dispatch_near.hair_card_count as usize, expected_quad_count);
    }

    #[test]
    fn impostor_culls_rig_and_cloth_and_handles_edge_distances_and_dt() {
        assert_eq!(select_lod_tier(-1.0), PersonaLodTier::HeroLod0);
        assert_eq!(select_lod_tier(5.999), PersonaLodTier::HeroLod0);
        assert_eq!(select_lod_tier(6.0), PersonaLodTier::NearLod1);
        assert_eq!(select_lod_tier(17.999), PersonaLodTier::NearLod1);
        assert_eq!(select_lod_tier(18.0), PersonaLodTier::CrowdLod2);
        assert_eq!(select_lod_tier(44.999), PersonaLodTier::CrowdLod2);
        assert_eq!(select_lod_tier(45.0), PersonaLodTier::ImpostorLod3);
        assert_eq!(select_lod_tier(f32::INFINITY), PersonaLodTier::ImpostorLod3);
        assert_eq!(select_lod_tier(f32::NAN), PersonaLodTier::ImpostorLod3);

        let mut mgr = PersonaPlayerManager::from_fernbank_or_synthetic();
        let initial_rig = mgr.residents["2858"].rig_output.clone();
        let initial_cloth = mgr.residents["2858"].cloth.solver.particles.clone();

        // At ImpostorLod3 (>= 45 m), speech still updates coarticulator & flags expression_dirty,
        // while skipping expensive rig eval and XPBD cloth simulation.
        let imp = mgr
            .update_resident("2858", 60.0, Some(10), 0.9, 1.0 / 60.0)
            .expect("2858 must exist");
        assert_eq!(imp.lod_budget.tier, PersonaLodTier::ImpostorLod3);
        assert!(mgr.residents["2858"].dirty.expression_dirty);
        assert_eq!(mgr.residents["2858"].rig_output, initial_rig);
        assert_eq!(mgr.residents["2858"].cloth.solver.particles, initial_cloth);

        // Moving back inside CrowdLod2 evaluates the pending dirty expression and advances cloth.
        let crowd = mgr
            .update_resident("2858", 30.0, None, 0.0, 0.05)
            .expect("2858 must exist");
        assert_eq!(crowd.lod_budget.tier, PersonaLodTier::CrowdLod2);
        assert!(!mgr.residents["2858"].dirty.expression_dirty);
        assert_ne!(mgr.residents["2858"].rig_output, initial_rig);
        assert_ne!(mgr.residents["2858"].cloth.solver.particles, initial_cloth);
    }
}
