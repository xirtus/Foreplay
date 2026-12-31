// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Native `MPL-2.0` living-engine runtime bridge for `foreplay-player` (`G10 + G14`).
//!
//! Couples the full clean-room physiological, facial, spectral-skin, and
//! multi-species instinct stack with zero GPL dependencies and zero `unsafe`:
//! - `foreplay_sim::SimLivingSnapshot` (exertion, fatigue, heart rate, breath, `SpO2`)
//! - `foreplay_skin::Vitals` (Gagge thermal model, dermal flush, sweat, veins)
//! - `foreplay_motion::{InstinctBus, InstinctPack, RigClass, RigError, CrowdInstinctBank, CrowdVitalsSoA}`
//!   (`FPACK02` mounting, strict `RigClass` + cached `u64` schema-hash routing,
//!   zero-alloc `route_and_predict_into`, and heterogeneous multi-species crowds)
//! - `foreplay_persona::{LivingPersonaFace, LivingVitalsInput, LivingFaceTickOutput,
//!   PhysiologicalSkinState, SpectralSkinEvaluation}` (live FACS muscles, unified
//!   blink/gaze, and 8-band Kubelka-Munk / Burley subsurface spectral skin optics)

#![forbid(unsafe_code)]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use bevy_math::{Quat, Vec3};
use foreplay_motion::instinct::Instinct;
use foreplay_motion::{
    CrowdInstinctBank, CrowdLod, CrowdStepStats, CrowdVitalsSoA, FaceContext, FaceInstinct,
    InstinctBus, InstinctPack, PackMetadata, RigChannel, RigClass, RigError, RigInstinct,
    RigSchema,
};
use foreplay_persona::{
    LivingFaceTickOutput, LivingPersonaFace, LivingVitalsInput, SpectralSkinEvaluation,
    SpectralSkinInput, evaluate_spectral_skin,
};
use foreplay_sim::SimLivingSnapshot;
use foreplay_skin::{Drive, Physique, Surroundings, Vitals};

const CROWD_PENDING_STARTER_SOURCE: &str = "player-living-crowd-pending-starter";

static CROWD_STARTER_FACE_INSTINCT: OnceLock<FaceInstinct> = OnceLock::new();
static CROWD_STARTER_FACE_SPAWNED: AtomicBool = AtomicBool::new(false);

struct CrowdStarterSpawnGuard {
    completed: bool,
}

impl Drop for CrowdStarterSpawnGuard {
    fn drop(&mut self) {
        if !self.completed {
            CROWD_STARTER_FACE_SPAWNED.store(false, Ordering::Release);
        }
    }
}

/// Ensures at most one process-wide background thread trains the default
/// starter [`FaceInstinct`] for [`PlayerLivingRuntime`]. Returns immediately
/// (`< 1 ms`) without ever stalling the main thread.
fn ensure_crowd_starter_face_loading() {
    if CROWD_STARTER_FACE_INSTINCT.get().is_some() {
        return;
    }
    if CROWD_STARTER_FACE_SPAWNED
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let spawn_res = std::thread::Builder::new()
        .name("player-crowd-face-starter".into())
        .spawn(|| {
            let mut guard = CrowdStarterSpawnGuard { completed: false };
            let trained = FaceInstinct::train_default_starter();
            let _ = CROWD_STARTER_FACE_INSTINCT.set(trained);
            guard.completed = true;
        });
    if spawn_res.is_err() {
        CROWD_STARTER_FACE_SPAWNED.store(false, Ordering::Release);
    }
}

/// Canonical OSC namespace for isolated biped anatomy secondary rigs.
pub const BIPED_ANATOMY_NAMESPACE: &str = "/rig/biped/anatomy";

/// Canonical species classes hosted by [`PlayerLivingRuntime::new_crowd`].
pub const CROWD_SPECIES_CLASSES: [RigClass; 4] = [
    RigClass::BipedCore,
    RigClass::Quadruped,
    RigClass::Avian,
    RigClass::Arachnid,
];

const CROWD_SPECIES_NAMESPACES: [&str; 4] = [
    "/rig/biped/core",
    "/rig/quadruped",
    "/rig/avian",
    "/rig/arachnid",
];

/// Per-tick output returned by [`LivingPlayerActor::step`].
#[derive(Clone, Debug, PartialEq)]
pub struct LivingPlayerFrame {
    /// Updated lightweight simulation physiological snapshot.
    pub sim: SimLivingSnapshot,
    /// Live facial muscle activations, dermal physiology, and 8-band spectral skin evaluation.
    pub face: LivingFaceTickOutput,
    /// Number of unmuted `FPINST02` buses evaluated this tick.
    pub active_bus_count: usize,
    /// Number of scalar outputs written into the actor's pre-allocated bus buffer.
    pub bus_output_scalars: usize,
}

/// Full `MPL-2.0` living character actor for `foreplay-player`.
///
/// Once an `FPACK02` pack is mounted via [`Self::mount_fpack02_bytes`],
/// [`Self::step`] routes unmuted buses with cached `u64` schema hashes into a
/// pre-allocated prediction buffer with zero per-step bus allocations.
#[derive(Clone, Debug)]
pub struct LivingPlayerActor {
    /// Epidermal melanin fraction in `[0.0, 1.0]` used for 8-band spectral skin optics.
    pub melanin: f32,
    /// Simulation-side physiological snapshot.
    pub sim_snapshot: SimLivingSnapshot,
    /// Multi-region Gagge thermal/dermal body-state model.
    pub skin_vitals: Vitals,
    /// Ambient air temperature, humidity, wind, rain, and clothing insulation.
    pub surroundings: Surroundings,
    /// Neural facial controller + unified resting blink/gaze/pulse owner.
    pub face: LivingPersonaFace,

    metadata: Option<PackMetadata>,
    core: Option<Instinct>,
    bus: InstinctBus,
    bus_output_buf: Vec<f32>,
    bus_output_ranges: Vec<(usize, usize)>,
    bus_active_flags: Vec<bool>,
    last_bus_scalars: usize,
    pose_root: (Vec3, Quat),
    pose_tips: Vec<Vec3>,
    sp_o2_override: Option<f32>,
    last_override_spectral: Option<(SpectralSkinInput, SpectralSkinEvaluation)>,
}

impl Default for LivingPlayerActor {
    fn default() -> Self {
        let face = LivingPersonaFace::default();
        let melanin = face.cast.skin_tone;
        Self::from_face(melanin, face)
    }
}

impl LivingPlayerActor {
    /// Creates a rested living player actor with epidermal `melanin` in `[0.0, 1.0]`.
    #[must_use]
    pub fn new(melanin: f32) -> Self {
        let face = LivingPersonaFace::default();
        Self::from_face(melanin, face)
    }

    fn from_face(melanin: f32, face: LivingPersonaFace) -> Self {
        let clean_melanin = if melanin.is_finite() {
            melanin.clamp(0.0, 1.0)
        } else {
            face.cast.skin_tone
        };
        Self {
            melanin: clean_melanin,
            sim_snapshot: SimLivingSnapshot::default(),
            skin_vitals: Vitals::new(Physique::default()),
            surroundings: Surroundings::mild(),
            face,
            metadata: None,
            core: None,
            bus: InstinctBus::default(),
            bus_output_buf: Vec::new(),
            bus_output_ranges: Vec::new(),
            bus_active_flags: Vec::new(),
            last_bus_scalars: 0,
            pose_root: (Vec3::ZERO, Quat::IDENTITY),
            pose_tips: Vec::new(),
            sp_o2_override: None,
            last_override_spectral: None,
        }
    }

    /// Replaces the actor's physical build (`mass_kg`, `height_m`, `fitness`, etc.).
    #[must_use]
    pub fn with_physique(mut self, physique: Physique) -> Self {
        self.skin_vitals = Vitals::new(physique);
        self
    }

    /// Replaces the actor's ambient environment for thermal/sweat dynamics.
    #[must_use]
    pub fn with_surroundings(mut self, surroundings: Surroundings) -> Self {
        self.surroundings = surroundings;
        self
    }

    /// Optionally holds arterial `SpO2` (e.g. underwater/choke/high-altitude hypoxia),
    /// clamped to `[0.5, 1.0]`. Pass `None` to resume dynamic `sim_snapshot.sp_o2`.
    pub fn set_hypoxia_spo2(&mut self, sp_o2: Option<f32>) {
        self.sp_o2_override = sp_o2.map(|v| {
            if v.is_finite() {
                v.clamp(0.5, 1.0)
            } else {
                0.98
            }
        });
    }

    /// Updates the pose query passed to active `FPINST02` buses during [`Self::step`].
    pub fn set_bus_pose_query(&mut self, root: (Vec3, Quat), tips: &[Vec3]) {
        self.pose_root = root;
        self.pose_tips.clear();
        self.pose_tips.extend_from_slice(tips);
    }

    /// Decodes and mounts an `FPACK02` container, retaining `core` (`FPINST01`),
    /// `face` (`FPFACE01`), and all isolated `FPINST02` buses with their exact
    /// computed `u64` schema hashes.
    ///
    /// `/rig/biped/anatomy` (and any [`RigClass::BipedAnatomy`] bus) is muted by
    /// default until explicitly enabled via [`Self::set_bus_muted`].
    ///
    /// Returns the number of mounted `FPINST02` buses.
    pub fn mount_fpack02_bytes(&mut self, bytes: &[u8]) -> Result<usize, String> {
        if !bytes.starts_with(b"FPACK02") {
            return Err("expected FPACK02 container magic".into());
        }
        let pack = InstinctPack::from_bytes(bytes).map_err(|e| e.to_string())?;
        let (metadata, core, buses, face) = pack.into_all_parts();

        // Reject tampered metadata declarations carrying non-zero conflicting schema hashes.
        for declared in &metadata.buses {
            if declared.schema_hash == 0 {
                continue;
            }
            let matched = buses.iter().any(|b| {
                b.namespace() == declared.namespace && b.schema_hash() == declared.schema_hash
            });
            if !matched {
                return Err(format!(
                    "FPACK02 metadata schema_hash mismatch for bus '{}': {:016x}",
                    declared.namespace, declared.schema_hash
                ));
            }
        }

        let mut router = InstinctBus::new(buses);
        let to_mute: Vec<String> = router
            .buses()
            .iter()
            .filter(|b| {
                matches!(b.rig_class(), RigClass::BipedAnatomy)
                    || b.namespace() == BIPED_ANATOMY_NAMESPACE
            })
            .map(|b| b.namespace().to_owned())
            .collect();
        for ns in to_mute {
            router.set_muted(&ns, true);
        }

        let mut total_scalars = 0usize;
        let mut ranges = Vec::with_capacity(router.buses().len());
        for b in router.buses() {
            let dim = b.schema.output_dim();
            ranges.push((total_scalars, dim));
            total_scalars = total_scalars.saturating_add(dim);
        }
        let bus_count = router.buses().len();

        self.metadata = Some(metadata);
        self.core = core;
        if let Some(face_instinct) = face {
            self.face.instinct = face_instinct;
        }
        self.bus = router;
        self.bus_output_buf.clear();
        self.bus_output_buf.resize(total_scalars, 0.0);
        self.bus_output_ranges = ranges;
        self.bus_active_flags.clear();
        self.bus_active_flags.resize(bus_count, false);
        self.last_bus_scalars = 0;

        Ok(bus_count)
    }

    /// Mutes or unmutes a mounted `FPINST02` bus by OSC namespace.
    pub fn set_bus_muted(&mut self, namespace: &str, muted: bool) {
        self.bus.set_muted(namespace, muted);
        if muted {
            for (idx, b) in self.bus.buses().iter().enumerate() {
                if b.namespace() == namespace {
                    self.bus_active_flags[idx] = false;
                    let (start, len) = self.bus_output_ranges[idx];
                    self.bus_output_buf[start..start + len].fill(0.0);
                }
            }
        }
    }

    /// Returns `true` if `namespace` is currently muted.
    #[must_use]
    pub fn is_bus_muted(&self, namespace: &str) -> bool {
        self.bus.is_muted(namespace)
    }

    /// Returns the cached `u64` schema hash for the mounted bus at `namespace`.
    #[must_use]
    pub fn bus_schema_hash(&self, namespace: &str) -> Option<u64> {
        let idx = self
            .bus
            .buses()
            .iter()
            .position(|b| b.namespace() == namespace)?;
        self.bus.cached_schema_hash(idx)
    }

    /// Borrows the mounted core humanoid `FPINST01` network, if present.
    #[must_use]
    pub fn core(&self) -> Option<&Instinct> {
        self.core.as_ref()
    }

    /// Borrows the mounted `FPACK02` metadata header, if a pack is mounted.
    #[must_use]
    pub fn metadata(&self) -> Option<&PackMetadata> {
        self.metadata.as_ref()
    }

    /// Borrows the isolated multi-bus router.
    #[must_use]
    pub fn bus(&self) -> &InstinctBus {
        &self.bus
    }

    /// Borrows the flat pre-allocated prediction buffer populated by the latest [`Self::step`].
    #[must_use]
    pub fn bus_predictions(&self) -> &[f32] {
        &self.bus_output_buf[..self.last_bus_scalars]
    }

    /// Returns the latest prediction slice for `namespace` if it was unmuted and
    /// evaluated on the most recent [`Self::step`].
    #[must_use]
    pub fn bus_prediction(&self, namespace: &str) -> Option<&[f32]> {
        let idx = self
            .bus
            .buses()
            .iter()
            .position(|b| b.namespace() == namespace)?;
        if !self.bus_active_flags.get(idx).copied().unwrap_or(false) {
            return None;
        }
        let &(start, len) = self.bus_output_ranges.get(idx)?;
        self.bus_output_buf.get(start..start + len)
    }

    /// Zero-alloc checked route + forward prediction into `out` against the
    /// mounted [`InstinctBus`].
    pub fn route_and_predict_into(
        &self,
        namespace: &str,
        target_class: &RigClass,
        expected_hash: Option<u64>,
        root: (Vec3, Quat),
        tips: &[Vec3],
        out: &mut [f32],
    ) -> Result<usize, RigError> {
        self.bus
            .route_and_predict_into(namespace, target_class, expected_hash, root, tips, out)
    }

    /// Advances simulation vitals, Gagge dermal physiology, neural FACS facial
    /// control, 8-band spectral skin optics, and all unmuted `FPINST02` buses.
    pub fn step(
        &mut self,
        dt_s: f32,
        effort: f32,
        fear: f32,
        arousal: f32,
        speech_visemes: Option<&[f32; 6]>,
    ) -> LivingPlayerFrame {
        let dt = if dt_s.is_finite() && dt_s > 0.0 {
            dt_s
        } else {
            0.0
        };
        let eff = clean_unit(effort);
        let fr = clean_unit(fear);
        let ar = clean_unit(arousal);

        // 1. Advance headless simulation physiological snapshot.
        self.sim_snapshot.step_lightweight(dt, eff, fr, ar);

        self.finish_step(dt, eff, fr, ar, speech_visemes)
    }

    /// Advances Gagge dermal physiology, neural FACS facial control, 8-band
    /// spectral skin optics, and unmuted `FPINST02` buses driven directly by an
    /// authoritative [`SimLivingSnapshot`] (e.g. from `LiveSurvivalKernel`).
    pub fn step_with_sim_snapshot(
        &mut self,
        dt_s: f32,
        snapshot: SimLivingSnapshot,
        speech_visemes: Option<&[f32; 6]>,
    ) -> LivingPlayerFrame {
        let dt = if dt_s.is_finite() && dt_s > 0.0 {
            dt_s
        } else {
            0.0
        };
        self.sim_snapshot = snapshot.sanitized();
        let eff = self.sim_snapshot.effort;
        let fr = self.sim_snapshot.fear;
        let ar = self.sim_snapshot.arousal;

        self.finish_step(dt, eff, fr, ar, speech_visemes)
    }

    fn finish_step(
        &mut self,
        dt: f32,
        eff: f32,
        fr: f32,
        ar: f32,
        speech_visemes: Option<&[f32; 6]>,
    ) -> LivingPlayerFrame {
        // 2. Advance multi-region Gagge skin vitals.
        let drive = Drive {
            oxygen: 42.0 * eff,
            airflow_ms: 0.5 + 3.5 * eff,
            fear: fr,
            embarrassment: 0.5 * ar,
        };
        if dt > 0.25 {
            self.skin_vitals.advance(dt, &drive, &self.surroundings);
        } else if dt > 0.0 {
            self.skin_vitals.step(dt, &drive, &self.surroundings);
        }

        // 3. Build sanitized facial/spectral vitals input.
        let sp_o2 = self.sp_o2_override.unwrap_or(self.sim_snapshot.sp_o2);
        let vitals_input = LivingVitalsInput {
            heart_bpm: self.sim_snapshot.heart_bpm,
            breath_depth: self.sim_snapshot.breath_depth,
            breath_rate: self.sim_snapshot.breath_rate,
            fatigue_mean: self.sim_snapshot.fatigue_mean,
            fear: self.sim_snapshot.fear,
            arousal: self.sim_snapshot.arousal,
            core_temp_c: self.sim_snapshot.core_temp_c,
            flush: self.sim_snapshot.flush,
            sweat: self.sim_snapshot.sweat,
            sp_o2,
        }
        .sanitized();

        // 4. Advance LivingPersonaFace (unified blink/gaze/pulse + 8-band spectral skin).
        let mut muscles = Default::default();
        let mut resting = self.face.resting;
        let mut face_out = self.face.step_with_vitals(
            dt,
            &self.skin_vitals,
            &vitals_input,
            speech_visemes,
            &mut muscles,
            &mut resting,
        );
        self.face.resting = resting;

        // Honor actor-specific melanin when it differs from the static cast member default,
        // caching identical sanitized spectral inputs to avoid redundant 8-band solves.
        let clean_melanin = clean_unit(self.melanin);
        if (clean_melanin - self.face.cast.skin_tone).abs() > 1e-4 {
            let mut spectral_in = SpectralSkinInput::from_physiological_skin(
                &face_out.skin,
                clean_melanin,
                vitals_input.sp_o2,
            );
            if face_out.dermal_flush < 0.0 {
                let pallor_scale = (1.0 + 0.65 * face_out.dermal_flush).clamp(0.25, 1.0);
                spectral_in.blood_volume = (spectral_in.blood_volume * pallor_scale).clamp(0.0, 1.0);
                spectral_in.flush = 0.0;
            } else {
                spectral_in.flush = spectral_in.flush.max(face_out.dermal_flush);
            }
            spectral_in.sweat = spectral_in.sweat.max(face_out.dermal_sweat);
            spectral_in.vein_prominence = spectral_in.vein_prominence.max(face_out.dermal_veins);
            if let Some((prev_in, prev_eval)) = self.last_override_spectral
                && prev_in == spectral_in
            {
                face_out.spectral_skin = prev_eval;
            } else {
                let eval = evaluate_spectral_skin(&spectral_in);
                self.last_override_spectral = Some((spectral_in, eval));
                face_out.spectral_skin = eval;
            }
        } else {
            self.last_override_spectral = None;
        }

        // 5. Evaluate all unmuted FPINST02 buses strictly isolated, zero heap allocs.
        let mut active_bus_count = 0usize;
        let mut bus_output_scalars = 0usize;
        for (idx, rig) in self.bus.buses().iter().enumerate() {
            let ns = rig.namespace();
            if self.bus.is_muted(ns) {
                self.bus_active_flags[idx] = false;
                continue;
            }
            let (start, len) = self.bus_output_ranges[idx];
            let hash = self.bus.cached_schema_hash(idx);
            let out_slice = &mut self.bus_output_buf[start..start + len];
            if let Ok(written) = self.bus.route_and_predict_into(
                ns,
                rig.rig_class(),
                hash,
                self.pose_root,
                &self.pose_tips,
                out_slice,
            ) {
                self.bus_active_flags[idx] = true;
                active_bus_count += 1;
                bus_output_scalars = bus_output_scalars.max(start + written);
            } else {
                self.bus_active_flags[idx] = false;
            }
        }
        self.last_bus_scalars = bus_output_scalars;

        LivingPlayerFrame {
            sim: self.sim_snapshot,
            face: face_out,
            active_bus_count,
            bus_output_scalars,
        }
    }
}

#[derive(Clone, Debug)]
struct PendingCrowdAgent {
    species_id: usize,
    rig_class: RigClass,
    lod: CrowdLod,
    input: Vec<f32>,
    seed: u64,
}

fn build_crowd_species_rigs() -> [RigInstinct; 4] {
    [
        build_starter_species_rig(
            RigClass::BipedCore,
            "Hips",
            1.0,
            &["LeftHand", "RightHand", "LeftFoot", "RightFoot", "Head"],
            &["Spine", "LeftUpLeg"],
            0.05,
        ),
        build_starter_species_rig(
            RigClass::Quadruped,
            "HorsePelvis",
            1.1,
            &["FL_Hoof", "FR_Hoof", "BL_Hoof", "BR_Hoof"],
            &["Spine", "Neck"],
            0.08,
        ),
        build_starter_species_rig(
            RigClass::Avian,
            "BirdRoot",
            0.6,
            &["L_WingTip", "R_WingTip", "TailTip"],
            &["L_Wing", "R_Wing"],
            0.11,
        ),
        build_starter_species_rig(
            RigClass::Arachnid,
            "Thorax",
            0.5,
            &[
                "Leg1_Tip", "Leg2_Tip", "Leg3_Tip", "Leg4_Tip", "Leg5_Tip", "Leg6_Tip", "Leg7_Tip",
                "Leg8_Tip",
            ],
            &["Cephalothorax", "Abdomen"],
            0.14,
        ),
    ]
}

/// Multi-species NPC/fauna crowd runtime for `foreplay-player`.
///
/// Wraps [`CrowdInstinctBank`] and its integrated [`CrowdVitalsSoA`] for
/// heterogeneous [`RigClass::BipedCore`], [`RigClass::Quadruped`],
/// [`RigClass::Avian`], and [`RigClass::Arachnid`] crowds with strict cached
/// `u64` schema-hash and [`RigError::ClassMismatch`] protection.
#[derive(Clone, Debug)]
pub struct PlayerLivingRuntime {
    crowd: CrowdInstinctBank,
    species_ids: [usize; 4],
    species_hashes: [u64; 4],
    awaiting_starter: bool,
    pending_agents: Vec<PendingCrowdAgent>,
}

impl PlayerLivingRuntime {
    /// Builds a pre-reserved heterogeneous crowd containing `agent_count` agents
    /// distributed round-robin across `BipedCore`, `Quadruped`, `Avian`, and
    /// `Arachnid` species buckets.
    ///
    /// Non-blocking (`< 10 ms`): returns immediately using either the process-wide
    /// cached starter [`FaceInstinct`] or a neutral placeholder while at most one
    /// background thread trains the starter and hot-swaps it via [`Self::poll_starter`].
    #[must_use]
    pub fn new_crowd(agent_count: usize) -> Self {
        if let Some(ready) = CROWD_STARTER_FACE_INSTINCT.get() {
            return Self::new_crowd_with_face_instinct(agent_count, ready);
        }
        ensure_crowd_starter_face_loading();
        let placeholder = FaceInstinct::neutral(CROWD_PENDING_STARTER_SOURCE);
        Self::build_crowd(agent_count, &placeholder, true)
    }

    /// Deterministic constructor using an explicit [`FaceInstinct`] with zero
    /// background starter training or pending swap state.
    #[must_use]
    pub fn new_crowd_with_face_instinct(agent_count: usize, face: &FaceInstinct) -> Self {
        Self::build_crowd(agent_count, face, false)
    }

    fn build_crowd(agent_count: usize, face: &FaceInstinct, awaiting_starter: bool) -> Self {
        let mut crowd = CrowdInstinctBank::new(face);
        let [biped_rig, quad_rig, avian_rig, arach_rig] = build_crowd_species_rigs();

        let species_ids = [
            crowd.register_rig_species(&biped_rig),
            crowd.register_rig_species(&quad_rig),
            crowd.register_rig_species(&avian_rig),
            crowd.register_rig_species(&arach_rig),
        ];
        let species_hashes = [
            biped_rig.schema_hash(),
            quad_rig.schema_hash(),
            avian_rig.schema_hash(),
            arach_rig.schema_hash(),
        ];

        crowd.reserve_agents(agent_count);
        let mut pending_agents = if awaiting_starter {
            Vec::with_capacity(agent_count)
        } else {
            Vec::new()
        };
        for i in 0..agent_count {
            let slot = i % CROWD_SPECIES_CLASSES.len();
            let sp_id = species_ids[slot];
            let cls = &CROWD_SPECIES_CLASSES[slot];
            let lod = match i % 3 {
                0 => CrowdLod::HeroLod0,
                1 => CrowdLod::MidLod1,
                _ => CrowdLod::CrowdLod2,
            };
            let phase = (i as f32) * 0.13;
            let input = [phase.sin() * 0.25, phase.cos() * 0.25, 0.5];
            let ctx = FaceContext {
                effort: ((i % 5) as f32) * 0.15,
                fear: ((i % 3) as f32) * 0.1,
                arousal: 0.2,
                ..FaceContext::default()
            };
            let seed = 0xA11CE_u64 + i as u64;
            let _ = crowd.add_agent_checked(sp_id, cls, lod, &input, ctx, seed);
            if awaiting_starter {
                pending_agents.push(PendingCrowdAgent {
                    species_id: sp_id,
                    rig_class: cls.clone(),
                    lod,
                    input: input.to_vec(),
                    seed,
                });
            }
        }

        Self {
            crowd,
            species_ids,
            species_hashes,
            awaiting_starter,
            pending_agents,
        }
    }

    /// Returns `true` while this crowd is running on the lightweight neutral
    /// [`FaceInstinct`] placeholder awaiting the process-wide background starter.
    #[must_use]
    pub const fn is_awaiting_starter(&self) -> bool {
        self.awaiting_starter
    }

    /// Polls the process-wide background starter [`FaceInstinct`] and performs a
    /// one-time hot-swap into the crowd bank while preserving all agents, inputs,
    /// live [`CrowdVitalsSoA`], and [`FaceContext`] state.
    ///
    /// Returns `true` on the single call that mounts the trained starter.
    pub fn poll_starter(&mut self) -> bool {
        if !self.awaiting_starter {
            return false;
        }
        let Some(trained) = CROWD_STARTER_FACE_INSTINCT.get() else {
            return false;
        };

        let mut next = CrowdInstinctBank::new(trained);
        let [biped_rig, quad_rig, avian_rig, arach_rig] = build_crowd_species_rigs();
        self.species_ids = [
            next.register_rig_species(&biped_rig),
            next.register_rig_species(&quad_rig),
            next.register_rig_species(&avian_rig),
            next.register_rig_species(&arach_rig),
        ];
        self.species_hashes = [
            biped_rig.schema_hash(),
            quad_rig.schema_hash(),
            avian_rig.schema_hash(),
            arach_rig.schema_hash(),
        ];

        next.reserve_agents(self.pending_agents.len());
        for (idx, rec) in self.pending_agents.iter().enumerate() {
            let ctx = self
                .crowd
                .agent_face_context(idx)
                .copied()
                .unwrap_or_default();
            let _ = next.add_agent_checked(
                rec.species_id,
                &rec.rig_class,
                rec.lod,
                &rec.input,
                ctx,
                rec.seed,
            );
        }
        *next.vitals_mut() = self.crowd.vitals().clone();

        self.crowd = next;
        self.pending_agents.clear();
        self.pending_agents.shrink_to_fit();
        self.awaiting_starter = false;
        true
    }

    /// Borrows the underlying [`CrowdInstinctBank`].
    #[must_use]
    pub fn crowd(&self) -> &CrowdInstinctBank {
        &self.crowd
    }

    /// Mutably borrows the underlying [`CrowdInstinctBank`].
    #[must_use]
    pub fn crowd_mut(&mut self) -> &mut CrowdInstinctBank {
        &mut self.crowd
    }

    /// Borrows the integrated [`CrowdVitalsSoA`] owned by the crowd bank.
    #[must_use]
    pub fn vitals(&self) -> &CrowdVitalsSoA {
        self.crowd.vitals()
    }

    /// Mutably borrows the integrated [`CrowdVitalsSoA`] owned by the crowd bank.
    #[must_use]
    pub fn vitals_mut(&mut self) -> &mut CrowdVitalsSoA {
        self.crowd.vitals_mut()
    }

    /// Returns total registered agents across all species buckets.
    #[must_use]
    pub fn agent_count(&self) -> usize {
        self.crowd.agent_count()
    }

    /// Returns the bucket ID for one of the four built-in crowd species classes.
    #[must_use]
    pub fn species_id(&self, rig_class: &RigClass) -> Option<usize> {
        let slot = CROWD_SPECIES_CLASSES.iter().position(|c| c == rig_class)?;
        Some(self.species_ids[slot])
    }

    /// Returns the cached `u64` schema hash for one of the four built-in crowd species classes.
    #[must_use]
    pub fn species_schema_hash(&self, rig_class: &RigClass) -> Option<u64> {
        let slot = CROWD_SPECIES_CLASSES.iter().position(|c| c == rig_class)?;
        Some(self.species_hashes[slot])
    }

    /// Sets one agent's `(effort, fear, arousal)` physiological drive.
    pub fn set_agent_drive(&mut self, agent_idx: usize, effort: f32, fear: f32, arousal: f32) -> bool {
        self.crowd.set_agent_drive(agent_idx, effort, fear, arousal)
    }

    /// Verifies `agent_idx` belongs to `(target_namespace, target_class, expected_hash)`.
    pub fn route_agent_checked(
        &self,
        agent_idx: usize,
        target_namespace: &str,
        target_class: &RigClass,
        expected_hash: Option<u64>,
    ) -> Result<usize, RigError> {
        self.crowd
            .route_agent_checked(agent_idx, target_namespace, target_class, expected_hash)
    }

    /// Updates one agent's input vector after verifying `target_class`.
    pub fn set_agent_input_checked(
        &mut self,
        agent_idx: usize,
        target_class: &RigClass,
        input: &[f32],
    ) -> Result<(), RigError> {
        self.crowd
            .set_agent_input_checked(agent_idx, target_class, input)?;
        if self.awaiting_starter
            && let Some(rec) = self.pending_agents.get_mut(agent_idx)
        {
            rec.input.clear();
            rec.input.extend_from_slice(input);
        }
        Ok(())
    }

    /// Appends one agent after verifying `target_class` matches `species_id`.
    pub fn add_agent_checked(
        &mut self,
        species_id: usize,
        target_class: &RigClass,
        lod: CrowdLod,
        initial_input: &[f32],
        face_ctx: FaceContext,
        seed: u64,
    ) -> Result<usize, RigError> {
        let idx = self.crowd.add_agent_checked(
            species_id,
            target_class,
            lod,
            initial_input,
            face_ctx,
            seed,
        )?;
        if self.awaiting_starter {
            self.pending_agents.push(PendingCrowdAgent {
                species_id,
                rig_class: target_class.clone(),
                lod,
                input: initial_input.to_vec(),
                seed,
            });
        }
        Ok(idx)
    }

    /// Evaluates one species bucket after strict [`RigClass`] verification.
    pub fn step_species_checked(
        &mut self,
        species_id: usize,
        target_class: &RigClass,
        dt_s: f32,
    ) -> Result<usize, RigError> {
        self.crowd
            .step_species_checked(species_id, target_class, dt_s)
    }

    /// Atomically verifies all four species routes against their cached `u64`
    /// schema hashes and steps vitals, faces, and species MLPs with zero
    /// steady-state heap allocations.
    pub fn step(&mut self, dt_s: f32) -> Result<CrowdStepStats, RigError> {
        let _ = self.poll_starter();
        let routes = [
            (
                self.species_ids[0],
                CROWD_SPECIES_NAMESPACES[0],
                &CROWD_SPECIES_CLASSES[0],
                Some(self.species_hashes[0]),
            ),
            (
                self.species_ids[1],
                CROWD_SPECIES_NAMESPACES[1],
                &CROWD_SPECIES_CLASSES[1],
                Some(self.species_hashes[1]),
            ),
            (
                self.species_ids[2],
                CROWD_SPECIES_NAMESPACES[2],
                &CROWD_SPECIES_CLASSES[2],
                Some(self.species_hashes[2]),
            ),
            (
                self.species_ids[3],
                CROWD_SPECIES_NAMESPACES[3],
                &CROWD_SPECIES_CLASSES[3],
                Some(self.species_hashes[3]),
            ),
        ];
        self.crowd.step_multi_species_checked(dt_s, &routes)
    }
}

#[inline]
fn clean_unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn build_starter_species_rig(
    rig_class: RigClass,
    root: &str,
    scale_m: f32,
    tips: &[&str],
    channel_names: &[&str],
    bias_seed: f32,
) -> RigInstinct {
    let channels: Vec<RigChannel> = channel_names
        .iter()
        .map(|&name| {
            RigChannel::new(
                &rig_class,
                name.to_owned(),
                root.to_owned(),
                false,
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            )
        })
        .collect();
    let tip_vec: Vec<String> = tips.iter().map(|&t| t.to_owned()).collect();
    let schema = RigSchema::new(rig_class, root.to_owned(), scale_m, tip_vec, channels);
    let in_dim = schema.input_dim();
    let out_dim = schema.output_dim();
    let hidden = 16usize;

    let mut w1 = vec![0.0f32; in_dim * hidden];
    for h in 0..hidden {
        for i in 0..in_dim {
            let phase = ((h * 13 + i * 7) as f32) * 0.31 + bias_seed * 10.0;
            w1[h * in_dim + i] = phase.sin() * 0.08;
        }
    }
    let b1 = vec![bias_seed; hidden];

    let mut w2 = vec![0.0f32; hidden * out_dim];
    for o in 0..out_dim {
        for h in 0..hidden {
            let phase = ((o * 11 + h * 5) as f32) * 0.27 - bias_seed * 6.0;
            w2[o * hidden + h] = phase.cos() * 0.1;
        }
    }
    let b2: Vec<f32> = (0..out_dim)
        .map(|o| ((o as f32) * 0.17 + bias_seed).sin() * 0.15)
        .collect();

    RigInstinct {
        schema,
        mean: vec![0.0; in_dim],
        scale: vec![1.0; in_dim],
        sizes: vec![in_dim, hidden, out_dim],
        layers: vec![(w1, b1), (w2, b2)],
        sources: "foreplay-player living_runtime starter".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_motion::{PackBusInfo, PackMetadata};

    fn make_pack_bus_info(rig: &RigInstinct) -> PackBusInfo {
        PackBusInfo {
            rig_class: rig.rig_class().as_label(),
            namespace: rig.namespace().to_owned(),
            schema_hash: rig.schema_hash(),
            root: rig.schema.root.clone(),
            tip_count: rig.schema.tips.len(),
            channel_count: rig.schema.channels.len(),
            holdout_err_deg: 0.25,
            tips: rig.schema.tips.clone(),
            channels: rig.schema.channels.iter().map(|c| c.name.clone()).collect(),
        }
    }

    #[test]
    fn living_player_actor_couples_sim_vitals_face_and_spectral_skin() {
        let mut actor = LivingPlayerActor::new(0.22);
        let calm = actor.step(1.0 / 60.0, 0.0, 0.0, 0.1, None);

        // Sustained high exertion + fear (30 s at 10 Hz / 0.1 s steps keeps skin_vitals accurate).
        let mut stressed = calm.clone();
        for _ in 0..300 {
            stressed = actor.step(0.1, 0.9, 0.7, 0.8, Some(&[0.5, 0.1, 0.2, 0.0, 0.0, 0.6]));
        }

        assert!(
            stressed.sim.heart_bpm > calm.sim.heart_bpm + 40.0,
            "expected HR rise: calm={}, stressed={}",
            calm.sim.heart_bpm,
            stressed.sim.heart_bpm
        );
        assert!(
            stressed.sim.fatigue_mean > calm.sim.fatigue_mean + 0.3,
            "expected fatigue build: calm={}, stressed={}",
            calm.sim.fatigue_mean,
            stressed.sim.fatigue_mean
        );
        assert!(
            stressed.face.skin.exertion_sweat > calm.face.skin.exertion_sweat + 0.3,
            "expected sweat rise: calm={}, stressed={}",
            calm.face.skin.exertion_sweat,
            stressed.face.skin.exertion_sweat
        );
        let flush_delta = (stressed.face.dermal_flush - calm.face.dermal_flush).abs();
        assert!(
            flush_delta > 0.15,
            "expected measurable dermal flush shift: calm={}, stressed={}",
            calm.face.dermal_flush,
            stressed.face.dermal_flush
        );
        let erythema_delta = (stressed.face.spectral_skin.erythema_index
            - calm.face.spectral_skin.erythema_index)
            .abs();
        assert!(
            erythema_delta > 0.02,
            "expected spectral erythema shift: calm={}, stressed={}",
            calm.face.spectral_skin.erythema_index,
            stressed.face.spectral_skin.erythema_index
        );
        // Facial muscles must respond measurably and stay finite/bounded.
        assert!(stressed.face.muscles.jaw_open.is_finite());
        assert!(
            stressed.face.muscles.jaw_open > calm.face.muscles.jaw_open + 0.1,
            "expected speech/pant jaw opening: calm={}, stressed={}",
            calm.face.muscles.jaw_open,
            stressed.face.muscles.jaw_open
        );
        assert!(stressed.face.spectral_skin.subsurface_radii_mm[0] > stressed.face.spectral_skin.subsurface_radii_mm[1]);
        assert!(stressed.face.spectral_skin.subsurface_radii_mm[1] >= stressed.face.spectral_skin.subsurface_radii_mm[2]);
        assert!(stressed.face.spectral_skin.subsurface_radii_mm[2] > 0.0);

        // Low-SpO2 hypoxia shifts spectral cyanosis_index > 0.25.
        actor.set_hypoxia_spo2(Some(0.70));
        let hypoxic = actor.step(0.1, 0.9, 0.7, 0.8, None);
        assert!(
            hypoxic.face.spectral_skin.cyanosis_index > 0.25,
            "expected hypoxia cyanosis_index > 0.25, got {}",
            hypoxic.face.spectral_skin.cyanosis_index
        );
    }

    #[test]
    fn living_player_actor_fpack02_roundtrip_and_class_isolation() {
        let biped_core = build_starter_species_rig(
            RigClass::BipedCore,
            "Hips",
            1.0,
            &["LeftHand", "RightHand", "LeftFoot", "RightFoot", "Head"],
            &["Spine", "LeftUpLeg"],
            0.04,
        );
        let biped_anat = build_starter_species_rig(
            RigClass::BipedAnatomy,
            "pelvis",
            0.85,
            &["LeftHand"],
            &["PelvisSoft"],
            0.09,
        );
        let quad = build_starter_species_rig(
            RigClass::Quadruped,
            "HorsePelvis",
            1.1,
            &["FL_Hoof", "FR_Hoof"],
            &["Neck"],
            0.13,
        );
        let core_hash = biped_core.schema_hash();
        let anat_hash = biped_anat.schema_hash();
        let quad_hash = quad.schema_hash();

        let metadata = PackMetadata {
            name: "living-runtime-test".into(),
            rig_mode: "multi-bus".into(),
            buses: vec![
                make_pack_bus_info(&biped_core),
                make_pack_bus_info(&biped_anat),
                make_pack_bus_info(&quad),
            ],
            ..PackMetadata::default()
        };
        let pack = InstinctPack::new_multi_bus(
            metadata,
            None,
            vec![biped_core.clone(), biped_anat.clone(), quad.clone()],
        )
        .with_face(FaceInstinct::train_default_starter());
        let bytes = pack.to_bytes();
        assert!(bytes.starts_with(b"FPACK02"));

        let mut actor = LivingPlayerActor::new(0.30);
        let mounted = actor.mount_fpack02_bytes(&bytes).expect("mount FPACK02");
        assert_eq!(mounted, 3);
        assert_eq!(actor.bus_schema_hash("/rig/biped/core"), Some(core_hash));
        assert_eq!(actor.bus_schema_hash(BIPED_ANATOMY_NAMESPACE), Some(anat_hash));
        assert_eq!(actor.bus_schema_hash("/rig/quadruped"), Some(quad_hash));

        // `/rig/biped/anatomy` MUST stay muted until explicitly enabled.
        assert!(actor.is_bus_muted(BIPED_ANATOMY_NAMESPACE));
        let mut anat_out = [0.0f32; 6];
        let muted_err = actor
            .route_and_predict_into(
                BIPED_ANATOMY_NAMESPACE,
                &RigClass::BipedAnatomy,
                Some(anat_hash),
                (Vec3::ZERO, Quat::IDENTITY),
                &[Vec3::new(0.2, 0.9, 0.1)],
                &mut anat_out,
            )
            .unwrap_err();
        assert_eq!(
            muted_err,
            RigError::BusMuted(BIPED_ANATOMY_NAMESPACE.to_owned())
        );

        // Valid BipedCore prediction succeeds into caller stack buffer (zero-alloc).
        let mut core_out = [0.0f32; 12];
        let written = actor
            .route_and_predict_into(
                "/rig/biped/core",
                &RigClass::BipedCore,
                Some(core_hash),
                (Vec3::ZERO, Quat::IDENTITY),
                &[Vec3::Y; 5],
                &mut core_out,
            )
            .expect("BipedCore route");
        assert_eq!(written, 12);
        assert!(core_out.iter().all(|v| v.is_finite()));

        // Stepping evaluates only the two unmuted buses (BipedCore + Quadruped).
        actor.set_bus_pose_query((Vec3::ZERO, Quat::IDENTITY), &[Vec3::Y; 5]);
        let frame = actor.step(1.0 / 60.0, 0.2, 0.1, 0.2, None);
        assert_eq!(frame.active_bus_count, 2);
        assert!(actor.bus_prediction("/rig/biped/core").is_some());
        assert!(actor.bus_prediction(BIPED_ANATOMY_NAMESPACE).is_none());

        // Unmute anatomy, then verify RigClass::Quadruped -> /rig/biped/anatomy fails with ClassMismatch.
        actor.set_bus_muted(BIPED_ANATOMY_NAMESPACE, false);
        assert!(!actor.is_bus_muted(BIPED_ANATOMY_NAMESPACE));
        let cross_err = actor
            .route_and_predict_into(
                BIPED_ANATOMY_NAMESPACE,
                &RigClass::Quadruped,
                Some(anat_hash),
                (Vec3::ZERO, Quat::IDENTITY),
                &[Vec3::new(0.2, 0.9, 0.1)],
                &mut anat_out,
            )
            .unwrap_err();
        assert_eq!(
            cross_err,
            RigError::ClassMismatch {
                expected: RigClass::BipedAnatomy,
                got: RigClass::Quadruped,
            }
        );

        // Tampered metadata schema_hash must be rejected on mount.
        let mut bad_meta = PackMetadata {
            name: "tampered".into(),
            rig_mode: "multi-bus".into(),
            buses: vec![PackBusInfo {
                schema_hash: anat_hash ^ 0xDEAD,
                ..make_pack_bus_info(&biped_anat)
            }],
            ..PackMetadata::default()
        };
        bad_meta.buses.push(make_pack_bus_info(&biped_core));
        let bad_pack = InstinctPack::new_multi_bus(bad_meta, None, vec![biped_core, biped_anat]);
        assert!(actor.mount_fpack02_bytes(&bad_pack.to_bytes()).is_err());
    }

    #[test]
    fn player_living_runtime_steps_heterogeneous_crowd_zero_crossfire() {
        let mut runtime = PlayerLivingRuntime::new_crowd(32);
        assert_eq!(runtime.agent_count(), 32);

        // Drive exertion across the crowd and step 20 ticks.
        for i in 0..32 {
            assert!(runtime.set_agent_drive(i, 0.75, 0.25, 0.4));
        }
        for _ in 0..20 {
            let stats = runtime.step(1.0 / 60.0).expect("heterogeneous crowd step");
            assert_eq!(stats.total_agents, 32);
        }

        // Verify all vitals and outputs are finite and physiologically bounded.
        let vitals = runtime.vitals();
        assert_eq!(vitals.len(), 32);
        for i in 0..32 {
            assert!(vitals.heart_bpm[i].is_finite() && (45.0..=200.0).contains(&vitals.heart_bpm[i]));
            assert!(vitals.core_temp_c[i].is_finite() && (34.0..=41.5).contains(&vitals.core_temp_c[i]));
            assert!(vitals.fatigue[i].is_finite() && (0.0..=1.0).contains(&vitals.fatigue[i]));
            assert!(vitals.sp_o2[i].is_finite() && (0.85..=0.995).contains(&vitals.sp_o2[i]));
            let out = runtime.crowd().agent_body_output(i).expect("agent output");
            assert_eq!(out.len(), 12);
            assert!(out.iter().all(|v| v.is_finite()));
        }

        // Strict cross-class rejections across all four species.
        let biped_idx = 0; // slot 0 % 4 == BipedCore
        let quad_idx = 1; // slot 1 % 4 == Quadruped
        let avian_idx = 2; // slot 2 % 4 == Avian
        let arach_idx = 3; // slot 3 % 4 == Arachnid

        let err_q2b = runtime
            .route_agent_checked(quad_idx, "/rig/biped/core", &RigClass::BipedCore, None)
            .unwrap_err();
        assert_eq!(
            err_q2b,
            RigError::ClassMismatch {
                expected: RigClass::Quadruped,
                got: RigClass::BipedCore,
            }
        );

        let err_a2q = runtime
            .route_agent_checked(avian_idx, "/rig/quadruped", &RigClass::Quadruped, None)
            .unwrap_err();
        assert_eq!(
            err_a2q,
            RigError::ClassMismatch {
                expected: RigClass::Avian,
                got: RigClass::Quadruped,
            }
        );

        let err_s2a = runtime
            .step_species_checked(
                runtime.species_id(&RigClass::Arachnid).unwrap(),
                &RigClass::Avian,
                1.0 / 60.0,
            )
            .unwrap_err();
        assert_eq!(
            err_s2a,
            RigError::ClassMismatch {
                expected: RigClass::Arachnid,
                got: RigClass::Avian,
            }
        );

        let err_in = runtime
            .set_agent_input_checked(biped_idx, &RigClass::Arachnid, &[0.1, 0.2])
            .unwrap_err();
        assert_eq!(
            err_in,
            RigError::ClassMismatch {
                expected: RigClass::BipedCore,
                got: RigClass::Arachnid,
            }
        );

        // Matching route with exact cached schema hash succeeds.
        let arach_hash = runtime.species_schema_hash(&RigClass::Arachnid).unwrap();
        assert_eq!(
            runtime.route_agent_checked(arach_idx, "/rig/arachnid", &RigClass::Arachnid, Some(arach_hash)),
            Ok(runtime.species_id(&RigClass::Arachnid).unwrap())
        );
    }

    #[test]
    fn player_living_runtime_new_crowd_is_non_blocking_under_50ms() {
        let t0 = std::time::Instant::now();
        let mut runtime = PlayerLivingRuntime::new_crowd(64);
        let elapsed = t0.elapsed();
        eprintln!(
            "[W3-2] PlayerLivingRuntime::new_crowd(64) latency = {} us ({:.3} ms), awaiting_starter={}",
            elapsed.as_micros(),
            elapsed.as_secs_f64() * 1000.0,
            runtime.is_awaiting_starter()
        );
        assert!(
            elapsed < std::time::Duration::from_millis(50),
            "new_crowd(64) stalled for {:.3} ms (limit < 50 ms)",
            elapsed.as_secs_f64() * 1000.0
        );
        assert_eq!(runtime.agent_count(), 64);
        let stats = runtime.step(1.0 / 60.0).expect("non-blocking crowd step");
        assert_eq!(stats.total_agents, 64);

        // Explicit FaceInstinct constructor is also instant and never awaits starter.
        let neutral = FaceInstinct::neutral("explicit-test");
        let explicit = PlayerLivingRuntime::new_crowd_with_face_instinct(16, &neutral);
        assert!(!explicit.is_awaiting_starter());
        assert_eq!(explicit.agent_count(), 16);

        // Default LivingPlayerActor matches face.cast.skin_tone cleanly (no redundant melanin mismatch).
        let default_actor = LivingPlayerActor::default();
        assert!(
            (default_actor.melanin - default_actor.face.cast.skin_tone).abs() <= 1e-6,
            "default actor melanin ({}) should match cast skin_tone ({})",
            default_actor.melanin,
            default_actor.face.cast.skin_tone
        );
    }
}
