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

use bevy_math::{EulerRot, Quat, Vec3};
use foreplay_eris::society::{
    AcousticBroadcast, CrowdAcousticProfile, DualCultureField, PersonaTraits,
};
use foreplay_motion::crowd_instinct::{CrowdAgentSnapshot, VitalStepSummary};
use foreplay_motion::instinct::{IN as INSTINCT_IN_DIM, Instinct, ask as encode_biped_instinct_input};
use foreplay_motion::openxr_face::{Fpxr68Clip, OpenXr68};
use foreplay_motion::{
    CrowdInstinctBank, CrowdLod, CrowdStepStats, CrowdVitalsSoA, FaceContext, FaceInstinct,
    FaceMuscleState, InstinctBus, InstinctPack, PackMetadata, RigChannel, RigClass, RigError,
    RigInstinct, RigSchema,
};

// Keep `living_runtime` locked to `InstinctCrowdGpuRunner`'s exact 18-dim contract.
const _: () = assert!(INSTINCT_IN_DIM == foreplay_render::instinct_crowd_gpu::INSTINCT_IN_DIM);
use foreplay_persona::society_face_bridge::{
    SocietyAcousticPacket, SocietyCrowdProfile, SocietyDualCulture, SocietyPersonaCue,
    SocietyTraitProfile, apply_society_cue_to_face, evaluate_society_persona_cue,
};
use foreplay_persona::{
    LivingFaceTickOutput, LivingPersonaFace, LivingVitalsInput, SpectralSkinEvaluation,
    SpectralSkinInput, evaluate_spectral_skin,
};
use foreplay_sim::SimLivingSnapshot;
use foreplay_skin::{Drive, Physique, Surroundings, Vitals};

// Compile-time ABI parity guards between `foreplay-eris::society` and
// `foreplay-persona::society_face_bridge` zero-alloc POD mirrors.
const _: () = assert!(
    std::mem::size_of::<SocietyDualCulture>() == std::mem::size_of::<DualCultureField>()
);
const _: () = assert!(
    std::mem::size_of::<SocietyCrowdProfile>() == std::mem::size_of::<CrowdAcousticProfile>()
);
const _: () = assert!(
    std::mem::size_of::<SocietyTraitProfile>() == std::mem::size_of::<PersonaTraits>()
);
const _: () = assert!(
    std::mem::size_of::<SocietyAcousticPacket>() == std::mem::size_of::<AcousticBroadcast>()
);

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

/// Combined zero-alloc output of stepping a [`LivingPersonaFace`] from live
/// society climate inputs via `foreplay_persona::society_face_bridge`.
#[derive(Clone, Debug, PartialEq)]
pub struct SocietyFaceStepReceipt {
    /// Derived society persona cue (viseme, delivery, voice cue, gait cycle & urgency).
    pub cue: SocietyPersonaCue,
    /// Resulting facial muscle activations, dermal physiology, and 8-band spectral skin output.
    pub face_output: LivingFaceTickOutput,
}

/// Lossless zero-alloc conversion from [`DualCultureField`] into its POD mirror
/// [`SocietyDualCulture`].
#[inline]
#[must_use]
pub const fn society_dual_culture_from_eris(dual: &DualCultureField) -> SocietyDualCulture {
    SocietyDualCulture {
        channels: dual.channels,
    }
}

/// Lossless zero-alloc conversion from [`CrowdAcousticProfile`] into its POD mirror
/// [`SocietyCrowdProfile`].
#[inline]
#[must_use]
pub const fn society_crowd_profile_from_eris(
    profile: &CrowdAcousticProfile,
) -> SocietyCrowdProfile {
    SocietyCrowdProfile {
        total_people: profile.total_people,
        happy: profile.happy,
        angry: profile.angry,
        panic: profile.panic,
        mourn: profile.mourn,
        density: profile.density,
        distance_m: profile.distance_m,
        ambient_db_spl: profile.ambient_db_spl,
    }
}

/// Lossless zero-alloc conversion from [`PersonaTraits`] into its POD mirror
/// [`SocietyTraitProfile`].
#[inline]
#[must_use]
pub const fn society_trait_profile_from_eris(traits: PersonaTraits) -> SocietyTraitProfile {
    SocietyTraitProfile {
        skepticism: traits.skepticism,
        social: traits.social,
        status: traits.status,
        impulsive: traits.impulsive,
        town: traits.town,
        salt: traits.salt,
    }
}

/// Lossless zero-alloc conversion from [`AcousticBroadcast`] into its POD mirror
/// [`SocietyAcousticPacket`].
#[inline]
#[must_use]
pub const fn society_acoustic_packet_from_eris(
    packet: &AcousticBroadcast,
) -> SocietyAcousticPacket {
    SocietyAcousticPacket {
        meme_id: packet.meme_id,
        town: packet.town,
        effort_code: packet.effort_code,
        barge_in: packet.barge_in,
        range_m: packet.range_m,
        headline_bytes: packet.headline_bytes,
        headline_len: packet.headline_len,
        viseme_hints: packet.viseme_hints,
    }
}

/// Zero-alloc bridge forwarding POD `society_face_bridge` climate inputs into a
/// live [`LivingPersonaFace`], updating FACS muscles, viseme lip-lock, dermal
/// flush/sweat/pallor, 8-band spectral skin, and returning the gait/voice cue.
#[must_use]
pub fn step_living_face_from_society(
    dual: &SocietyDualCulture,
    profile: &SocietyCrowdProfile,
    traits: SocietyTraitProfile,
    heard: Option<&SocietyAcousticPacket>,
    face: &mut LivingPersonaFace,
    dt_s: f32,
) -> SocietyFaceStepReceipt {
    let cue = evaluate_society_persona_cue(dual, profile, traits, heard);
    let face_output = apply_society_cue_to_face(&cue, face, dt_s);
    SocietyFaceStepReceipt { cue, face_output }
}

/// Zero-alloc convenience bridge converting live `foreplay_eris::society` values
/// into POD `society_face_bridge` mirrors and stepping `face`.
#[must_use]
pub fn step_living_face_from_eris_society(
    dual: &DualCultureField,
    profile: &CrowdAcousticProfile,
    traits: PersonaTraits,
    heard: Option<&AcousticBroadcast>,
    face: &mut LivingPersonaFace,
    dt_s: f32,
) -> SocietyFaceStepReceipt {
    let pod_dual = society_dual_culture_from_eris(dual);
    let pod_profile = society_crowd_profile_from_eris(profile);
    let pod_traits = society_trait_profile_from_eris(traits);
    let pod_heard = heard.map(society_acoustic_packet_from_eris);
    step_living_face_from_society(
        &pod_dual,
        &pod_profile,
        pod_traits,
        pod_heard.as_ref(),
        face,
        dt_s,
    )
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

    /// Steps this actor's [`LivingPersonaFace`] directly from POD
    /// `society_face_bridge` climate inputs (FACS, viseme, gait, dermal
    /// flush/sweat/pallor, and 8-band spectral skin) with zero allocations.
    #[must_use]
    pub fn step_face_from_society(
        &mut self,
        dual: &SocietyDualCulture,
        profile: &SocietyCrowdProfile,
        traits: SocietyTraitProfile,
        heard: Option<&SocietyAcousticPacket>,
        dt_s: f32,
    ) -> SocietyFaceStepReceipt {
        step_living_face_from_society(dual, profile, traits, heard, &mut self.face, dt_s)
    }

    /// Steps this actor's [`LivingPersonaFace`] directly from live
    /// `foreplay_eris::society` values via zero-alloc POD mirror conversion.
    #[must_use]
    pub fn step_face_from_eris_society(
        &mut self,
        dual: &DualCultureField,
        profile: &CrowdAcousticProfile,
        traits: PersonaTraits,
        heard: Option<&AcousticBroadcast>,
        dt_s: f32,
    ) -> SocietyFaceStepReceipt {
        step_living_face_from_eris_society(dual, profile, traits, heard, &mut self.face, dt_s)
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
enum BipedFaceSource {
    Clip {
        clip: Fpxr68Clip,
        time_s: f32,
        looping: bool,
    },
    Override(OpenXr68),
}

#[derive(Clone, Debug)]
struct BipedFacePlayback {
    agent_idx: usize,
    weight: f32,
    source: BipedFaceSource,
    blended_state: FaceMuscleState,
}

fn clip_loop_period_sec(clip: &Fpxr68Clip) -> f32 {
    let fps = clip.fps();
    if clip.is_empty() || !fps.is_finite() || fps <= 0.0 {
        return 0.0;
    }
    (clip.frame_count() as f64 / f64::from(fps)) as f32
}

fn sample_clip_at_time(clip: &Fpxr68Clip, time_s: f32, looping: bool) -> Option<OpenXr68> {
    if !looping || clip.frame_count() <= 1 || !time_s.is_finite() {
        return clip.sample_at_time(time_s);
    }
    let period_s = clip_loop_period_sec(clip);
    let fps = clip.fps();
    if !period_s.is_finite() || period_s <= 0.0 || !fps.is_finite() || fps <= 0.0 {
        return clip.sample_at_time(time_s);
    }
    let wrapped = time_s.rem_euclid(period_s);
    if wrapped <= clip.duration_sec() {
        return clip.sample_at_time(wrapped);
    }
    let len = clip.frame_count();
    let pos = (f64::from(wrapped) * f64::from(fps)).clamp(0.0, len as f64);
    let alpha = (pos - (len - 1) as f64).clamp(0.0, 1.0) as f32;
    Some(clip.frame(len - 1)?.lerp(clip.frame(0)?, alpha))
}

fn advance_clip_time(time_s: f32, dt_s: f32, period_s: f32, looping: bool) -> f32 {
    if !period_s.is_finite() || period_s <= 0.0 {
        return 0.0;
    }
    let cur = if time_s.is_finite() && time_s > 0.0 {
        time_s
    } else {
        0.0
    };
    let next = cur + clean_dt(dt_s);
    if looping {
        next.rem_euclid(period_s)
    } else {
        next.min(period_s)
    }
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
///
/// When [`Self::poll_starter`] hot-swaps the background-trained [`FaceInstinct`],
/// every agent is snapshotted via [`CrowdInstinctBank::snapshot_agent`] and
/// atomically restored via [`CrowdInstinctBank::restore_agent`] alongside the
/// cloned [`CrowdVitalsSoA`], preserving bit-exact `FaceMicroLife`, `body_out`,
/// `face_state`, `face_context`, `gait_drive`, `lod`, `seed`, and `input`.
///
/// Opt-in human `BipedCore`/`BipedFace` playback of [`Fpxr68Clip`] / [`OpenXr68`]
/// frames is default-off (`Vec::new()`, zero steady-state overhead and zero
/// animal-face touches).
#[derive(Clone, Debug)]
pub struct PlayerLivingRuntime {
    crowd: CrowdInstinctBank,
    species_ids: [usize; 4],
    species_hashes: [u64; 4],
    awaiting_starter: bool,
    retained_body_outputs: Vec<f32>,
    retained_body_ranges: Vec<(usize, usize)>,
    retained_gait_phases: Vec<f32>,
    retained_micro_life_elapsed_s: f32,
    gpu_pose_bridge_enabled: bool,
    crowd_gpu_biped_indices: Vec<usize>,
    crowd_gpu_inputs: Vec<[f32; INSTINCT_IN_DIM]>,
    biped_face_playbacks: Vec<BipedFacePlayback>,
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
        }

        Self {
            crowd,
            species_ids,
            species_hashes,
            awaiting_starter,
            retained_body_outputs: Vec::new(),
            retained_body_ranges: Vec::new(),
            retained_gait_phases: Vec::new(),
            retained_micro_life_elapsed_s: 0.0,
            gpu_pose_bridge_enabled: false,
            crowd_gpu_biped_indices: Vec::new(),
            crowd_gpu_inputs: Vec::new(),
            biped_face_playbacks: Vec::new(),
        }
    }

    /// Returns `true` while this crowd is running on the lightweight neutral
    /// [`FaceInstinct`] placeholder awaiting the process-wide background starter.
    #[must_use]
    pub const fn is_awaiting_starter(&self) -> bool {
        self.awaiting_starter
    }

    /// Enables the opt-in zero-alloc GPU crowd pose bridge, pre-allocating the
    /// reusable `18`-dim biped input buffer matching `InstinctCrowdGpuRunner`'s
    /// input contract and flat retained body-output buffer.
    ///
    /// Idempotent: calling again after enabling performs no allocations.
    pub fn enable_gpu_crowd_pose_bridge(&mut self) {
        if self.gpu_pose_bridge_enabled {
            return;
        }
        self.gpu_pose_bridge_enabled = true;
        let count = self.crowd.agent_count();
        self.sync_retained_body_outputs();

        self.crowd_gpu_biped_indices.clear();
        for idx in 0..count {
            if self.crowd.agent_rig_class(idx) == Some(&RigClass::BipedCore) {
                self.crowd_gpu_biped_indices.push(idx);
            }
        }
        self.crowd_gpu_inputs.clear();
        self.crowd_gpu_inputs
            .resize(self.crowd_gpu_biped_indices.len(), [0.0; INSTINCT_IN_DIM]);
        self.encode_gpu_crowd_inputs(0.0);
    }

    /// Returns `true` when the GPU crowd pose bridge has been enabled.
    #[must_use]
    pub const fn is_gpu_crowd_pose_bridge_enabled(&self) -> bool {
        self.gpu_pose_bridge_enabled
    }

    /// Borrows the reusable `18`-dim GPU input vectors for all `BipedCore`
    /// agents matching `InstinctCrowdGpuRunner`'s input contract (`&[]` until
    /// [`Self::enable_gpu_crowd_pose_bridge`] is called).
    #[must_use]
    pub fn crowd_gpu_inputs(&self) -> &[[f32; INSTINCT_IN_DIM]] {
        &self.crowd_gpu_inputs
    }

    /// Borrows the flat packed body-output buffer retained across all crowd
    /// agents (populated by [`Self::enable_gpu_crowd_pose_bridge`] + `step()`
    /// and always snapshotted across [`Self::poll_starter`] hot-swaps).
    #[must_use]
    pub fn latest_crowd_body_outputs(&self) -> &[f32] {
        &self.retained_body_outputs
    }

    /// Returns an agent's body output slice directly from the underlying
    /// [`CrowdInstinctBank`] (preserved verbatim across [`Self::poll_starter`]
    /// hot-swaps via [`CrowdInstinctBank::snapshot_agent`] / `restore_agent`).
    #[must_use]
    pub fn retained_agent_body_output(&self, agent_idx: usize) -> Option<&[f32]> {
        self.crowd.agent_body_output(agent_idx)
    }

    /// Returns an agent's 65-channel facial muscle state, applying any active
    /// opt-in human [`Fpxr68Clip`] / [`OpenXr68`] override when `weight > 0.0`.
    #[must_use]
    pub fn retained_agent_face_state(&self, agent_idx: usize) -> Option<&FaceMuscleState> {
        if !self.biped_face_playbacks.is_empty()
            && let Some(pos) = self.find_biped_face_playback(agent_idx)
            && self.biped_face_playbacks[pos].weight > 0.0
        {
            return Some(&self.biped_face_playbacks[pos].blended_state);
        }
        self.crowd.agent_face_state(agent_idx)
    }

    /// Returns an agent's vitals-modulated gait drive directly from the
    /// underlying [`CrowdInstinctBank`] (preserved verbatim across hot-swaps).
    #[must_use]
    pub fn retained_agent_gait_drive(&self, agent_idx: usize) -> Option<f32> {
        self.crowd.agent_gait_drive(agent_idx)
    }

    /// Returns the [`VitalStepSummary`] recorded by the most recent vital step.
    #[must_use]
    pub fn last_vital_summary(&self) -> VitalStepSummary {
        self.crowd.last_vital_summary()
    }

    /// Elapsed simulation time accumulated by this crowd runtime.
    #[must_use]
    pub const fn retained_micro_life_elapsed_s(&self) -> f32 {
        self.retained_micro_life_elapsed_s
    }

    /// Attaches an opt-in human [`Fpxr68Clip`] playback to a `BipedCore` /
    /// `BipedFace` agent with `blend_weight` clamped to `[0.0, 1.0]`
    /// (non-finite/negative maps to `0.0`, preserving live neural state).
    ///
    /// Rejects empty clips, out-of-bounds indices, and non-`BipedCore`/`BipedFace`
    /// rigs with zero mutation.
    pub fn set_biped_face_clip(
        &mut self,
        agent_idx: usize,
        clip: Fpxr68Clip,
        blend_weight: f32,
        looping: bool,
    ) -> Result<(), RigError> {
        self.validate_biped_face_agent(agent_idx)?;
        if clip.is_empty() {
            return Err(RigError::InvalidNetwork);
        }
        self.upsert_biped_face_playback(
            agent_idx,
            clean_unit(blend_weight),
            BipedFaceSource::Clip {
                clip,
                time_s: 0.0,
                looping,
            },
        );
        Ok(())
    }

    /// Attaches an opt-in single-frame human [`OpenXr68`] override to a
    /// `BipedCore` / `BipedFace` agent with `blend_weight` clamped to
    /// `[0.0, 1.0]` (non-finite/negative maps to `0.0`, preserving live state).
    ///
    /// Rejects out-of-bounds indices and non-`BipedCore`/`BipedFace` rigs with
    /// zero mutation.
    pub fn set_biped_face_override(
        &mut self,
        agent_idx: usize,
        frame: OpenXr68,
        blend_weight: f32,
    ) -> Result<(), RigError> {
        self.validate_biped_face_agent(agent_idx)?;
        self.upsert_biped_face_playback(
            agent_idx,
            clean_unit(blend_weight),
            BipedFaceSource::Override(frame.clamped()),
        );
        Ok(())
    }

    /// Clears any active [`Fpxr68Clip`] or [`OpenXr68`] override on `agent_idx`.
    pub fn clear_biped_face_clip(&mut self, agent_idx: usize) {
        if let Some(pos) = self.find_biped_face_playback(agent_idx) {
            self.biped_face_playbacks.swap_remove(pos);
        }
    }

    /// Clears all active opt-in human [`Fpxr68Clip`] / [`OpenXr68`] overrides.
    pub fn clear_all_biped_face_overrides(&mut self) {
        self.biped_face_playbacks.clear();
    }

    /// Returns the number of active opt-in human face clip/override bindings
    /// (`0` when default-off).
    #[must_use]
    pub fn biped_face_override_count(&self) -> usize {
        self.biped_face_playbacks.len()
    }

    /// Returns the current clip playback timestamp in seconds for `agent_idx`,
    /// if a [`Fpxr68Clip`] is currently attached.
    #[must_use]
    pub fn biped_face_playback_time_s(&self, agent_idx: usize) -> Option<f32> {
        let pos = self.find_biped_face_playback(agent_idx)?;
        match self.biped_face_playbacks[pos].source {
            BipedFaceSource::Clip { time_s, .. } => Some(time_s),
            BipedFaceSource::Override(_) => None,
        }
    }

    /// Class-checked step helper delegating to [`OpenXr68::step_face_instinct_checked`].
    ///
    /// Strictly accepts only [`RigClass::BipedFace`]; rejects all other rig
    /// classes with [`RigError::ClassMismatch`] and zero mutation to `state`.
    pub fn step_biped_face_openxr_checked(
        instinct: &FaceInstinct,
        target_class: &RigClass,
        ctx: &FaceContext,
        sample: &OpenXr68,
        blend_weight: f32,
        state: &mut FaceMuscleState,
        dt_s: f32,
    ) -> Result<(), RigError> {
        sample.step_face_instinct_checked(instinct, target_class, ctx, blend_weight, state, dt_s)
    }

    fn validate_biped_face_agent(&self, agent_idx: usize) -> Result<(), RigError> {
        let Some(cls) = self.crowd.agent_rig_class(agent_idx) else {
            return Err(RigError::InvalidNetwork);
        };
        if matches!(cls, RigClass::BipedCore | RigClass::BipedFace) {
            Ok(())
        } else {
            Err(RigError::ClassMismatch {
                expected: RigClass::BipedFace,
                got: cls.clone(),
            })
        }
    }

    #[inline]
    fn find_biped_face_playback(&self, agent_idx: usize) -> Option<usize> {
        self.biped_face_playbacks
            .iter()
            .position(|entry| entry.agent_idx == agent_idx)
    }

    fn upsert_biped_face_playback(
        &mut self,
        agent_idx: usize,
        weight: f32,
        source: BipedFaceSource,
    ) {
        let mut blended_state = self
            .crowd
            .agent_face_state(agent_idx)
            .copied()
            .unwrap_or_else(FaceMuscleState::neutral);
        if weight > 0.0 {
            let sample = match &source {
                BipedFaceSource::Clip {
                    clip,
                    time_s,
                    looping,
                } => sample_clip_at_time(clip, *time_s, *looping),
                BipedFaceSource::Override(frame) => Some(*frame),
            };
            if let Some(frame) = sample {
                frame.blend_into_face_muscle_state(&mut blended_state, weight);
            }
        }
        let entry = BipedFacePlayback {
            agent_idx,
            weight,
            source,
            blended_state,
        };
        if let Some(pos) = self.find_biped_face_playback(agent_idx) {
            self.biped_face_playbacks[pos] = entry;
        } else {
            self.biped_face_playbacks.push(entry);
        }
    }

    fn update_biped_face_playbacks(&mut self, dt_s: f32) {
        for entry in &mut self.biped_face_playbacks {
            let is_biped = matches!(
                self.crowd.agent_rig_class(entry.agent_idx),
                Some(RigClass::BipedCore | RigClass::BipedFace)
            );
            if !is_biped {
                continue;
            }
            let base = self
                .crowd
                .agent_face_state(entry.agent_idx)
                .copied()
                .unwrap_or_else(FaceMuscleState::neutral);
            let sample = match &mut entry.source {
                BipedFaceSource::Clip {
                    clip,
                    time_s,
                    looping,
                } => {
                    let sampled = sample_clip_at_time(clip, *time_s, *looping);
                    let period_s = if *looping {
                        clip_loop_period_sec(clip)
                    } else {
                        clip.duration_sec()
                    };
                    *time_s = advance_clip_time(*time_s, dt_s, period_s, *looping);
                    sampled
                }
                BipedFaceSource::Override(frame) => Some(*frame),
            };
            let mut out = base;
            if entry.weight > 0.0
                && let Some(frame) = sample
            {
                frame.blend_into_face_muscle_state(&mut out, entry.weight);
            }
            entry.blended_state = out;
        }
    }

    /// Polls the process-wide background starter [`FaceInstinct`] and performs a
    /// one-time hot-swap into the crowd bank via
    /// [`CrowdInstinctBank::snapshot_agent`] / `restore_agent`, preserving
    /// bit-exact `FaceMicroLife`, `body_out`, `face_state`, `face_context`,
    /// `gait_drive`, `lod`, `seed`, `input`, and `vitals`.
    ///
    /// Returns `true` on the single call that mounts the trained starter.
    pub fn poll_starter(&mut self) -> bool {
        if !self.awaiting_starter {
            return false;
        }
        let Some(trained) = CROWD_STARTER_FACE_INSTINCT.get() else {
            return false;
        };
        self.swap_starter_bank(trained)
    }

    fn swap_starter_bank(&mut self, trained: &FaceInstinct) -> bool {
        if !self.awaiting_starter {
            return false;
        }

        let count = self.crowd.agent_count();
        let mut snapshots: Vec<(usize, CrowdAgentSnapshot)> = Vec::with_capacity(count);
        for idx in 0..count {
            let Some(snap) = self.crowd.snapshot_agent(idx) else {
                return false;
            };
            let Some(slot) = CROWD_SPECIES_CLASSES.iter().position(|c| c == &snap.rig_class)
            else {
                return false;
            };
            snapshots.push((slot, snap));
        }

        let mut next = CrowdInstinctBank::new(trained);
        let [biped_rig, quad_rig, avian_rig, arach_rig] = build_crowd_species_rigs();
        let next_species_ids = [
            next.register_rig_species(&biped_rig),
            next.register_rig_species(&quad_rig),
            next.register_rig_species(&avian_rig),
            next.register_rig_species(&arach_rig),
        ];
        let next_species_hashes = [
            biped_rig.schema_hash(),
            quad_rig.schema_hash(),
            avian_rig.schema_hash(),
            arach_rig.schema_hash(),
        ];

        next.reserve_agents(count);
        for (idx, (slot, snap)) in snapshots.iter().enumerate() {
            let added = next.add_agent_checked(
                next_species_ids[*slot],
                &snap.rig_class,
                snap.lod,
                &snap.input,
                snap.face_context,
                snap.seed,
            );
            if added.is_err() || !next.restore_agent(idx, snap) {
                return false;
            }
        }
        *next.vitals_mut() = self.crowd.vitals().clone();

        self.crowd = next;
        self.species_ids = next_species_ids;
        self.species_hashes = next_species_hashes;
        self.awaiting_starter = false;
        self.sync_retained_body_outputs();
        true
    }

    fn sync_retained_body_outputs(&mut self) {
        let count = self.crowd.agent_count();
        self.retained_body_ranges.clear();
        self.retained_body_outputs.clear();
        self.retained_body_ranges.reserve(count);
        let mut offset = 0usize;
        for idx in 0..count {
            let slice = self.crowd.agent_body_output(idx).unwrap_or(&[]);
            let len = slice.len();
            self.retained_body_ranges.push((offset, len));
            self.retained_body_outputs.extend_from_slice(slice);
            offset = offset.saturating_add(len);
        }
        if self.retained_gait_phases.len() != count {
            self.retained_gait_phases.resize(count, 0.0);
            for (idx, phase) in self.retained_gait_phases.iter_mut().enumerate() {
                if *phase == 0.0 {
                    *phase = (idx as f32) * 0.37;
                }
            }
        }
    }

    fn refresh_retained_body_outputs(&mut self, eval_frame: u64) {
        let count = self.retained_body_ranges.len().min(self.crowd.agent_count());
        for idx in 0..count {
            let lod = self.crowd.agent_lod(idx).unwrap_or(CrowdLod::CrowdLod2);
            if lod.is_due(idx, eval_frame)
                && let Some(src) = self.crowd.agent_body_output(idx)
            {
                let (start, len) = self.retained_body_ranges[idx];
                if src.len() == len {
                    self.retained_body_outputs[start..start + len].copy_from_slice(src);
                }
            }
        }
    }

    fn encode_gpu_crowd_inputs(&mut self, dt_s: f32) {
        let vitals = self.crowd.vitals();
        let v_len = vitals.len();
        let dt = clean_dt(dt_s);

        for (slot, &agent_idx) in self.crowd_gpu_biped_indices.iter().enumerate() {
            if slot >= self.crowd_gpu_inputs.len() {
                break;
            }
            let drive = self
                .retained_agent_gait_drive_raw(agent_idx)
                .clamp(0.0, 1.0);
            let fatigue = if agent_idx < v_len {
                clean_unit(vitals.fatigue[agent_idx])
            } else {
                0.0
            };
            let fear = if agent_idx < v_len {
                clean_unit(vitals.fear[agent_idx])
            } else {
                0.0
            };
            let breath_phase = if agent_idx < v_len && vitals.breath_phase[agent_idx].is_finite() {
                vitals.breath_phase[agent_idx]
            } else {
                0.0
            };
            let breath_depth = if agent_idx < v_len {
                clean_unit(vitals.breath_depth[agent_idx])
            } else {
                0.2
            };

            let phase = if let Some(p) = self.retained_gait_phases.get_mut(agent_idx) {
                let speed_rad_s = 1.6 + 6.8 * drive * (1.0 - 0.3 * fatigue);
                *p = (*p + dt * speed_rad_s).rem_euclid(std::f32::consts::TAU);
                *p
            } else {
                0.0
            };

            let body = self.retained_agent_body_output(agent_idx).unwrap_or(&[]);
            let raw_yaw = body.first().copied().unwrap_or(0.0);
            let raw_pitch = body.get(1).copied().unwrap_or(0.0);
            let raw_roll = body.get(2).copied().unwrap_or(0.0);
            let yaw = if raw_yaw.is_finite() {
                raw_yaw.clamp(-1.0, 1.0) * 0.35 + (phase * 0.5).sin() * 0.08 * drive
            } else {
                0.0
            };
            let pitch = if raw_pitch.is_finite() {
                (0.06 * drive + raw_pitch.clamp(-1.0, 1.0) * 0.12).clamp(-0.35, 0.35)
            } else {
                0.06 * drive
            };
            let roll = if raw_roll.is_finite() {
                (raw_roll.clamp(-1.0, 1.0) * 0.08 + phase.sin() * 0.05 * drive).clamp(-0.25, 0.25)
            } else {
                phase.sin() * 0.05 * drive
            };
            let hips_rot = Quat::from_euler(EulerRot::YXZ, yaw, pitch, roll);

            let (sin_p, cos_p) = phase.sin_cos();
            let stride = (0.04 + 0.34 * drive * (1.0 - 0.25 * fatigue)).clamp(0.0, 0.45);
            let step_lift = 0.03 + 0.14 * drive;
            let arm_amp = 0.05 + 0.28 * drive;
            let breath_bob = 0.015 * breath_depth * breath_phase.sin();
            let crouch = -0.05 * fatigue - 0.04 * fear;

            let left_hand = Vec3::new(
                -0.24,
                0.12 + arm_amp * 0.2 * (-sin_p).max(0.0) + crouch,
                0.08 + arm_amp * (-sin_p),
            );
            let right_hand = Vec3::new(
                0.24,
                0.12 + arm_amp * 0.2 * sin_p.max(0.0) + crouch,
                0.08 + arm_amp * sin_p,
            );
            let left_foot = Vec3::new(
                -0.12,
                -0.82 - crouch * 0.4 + step_lift * sin_p.max(0.0),
                stride * sin_p,
            );
            let right_foot = Vec3::new(
                0.12,
                -0.82 - crouch * 0.4 + step_lift * (-sin_p).max(0.0),
                stride * (-sin_p),
            );
            let head = Vec3::new(
                cos_p * 0.03 * drive,
                0.62 + breath_bob + crouch,
                0.02 + 0.08 * drive,
            );

            let encoded = encode_biped_instinct_input(
                (Vec3::ZERO, hips_rot),
                [left_hand, right_hand, left_foot, right_foot, head],
            );
            self.crowd_gpu_inputs[slot] = encoded;
        }
    }

    #[inline]
    fn retained_agent_gait_drive_raw(&self, agent_idx: usize) -> f32 {
        let raw = self.crowd.agent_gait_drive(agent_idx).unwrap_or(0.0);
        if raw.is_finite() { raw } else { 0.0 }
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
        if self.gpu_pose_bridge_enabled || !self.retained_body_ranges.is_empty() {
            let slice = self.crowd.agent_body_output(idx).unwrap_or(&[]);
            let start = self.retained_body_outputs.len();
            self.retained_body_ranges.push((start, slice.len()));
            self.retained_body_outputs.extend_from_slice(slice);
            self.retained_gait_phases.push((idx as f32) * 0.37);
        }
        if self.gpu_pose_bridge_enabled && target_class == &RigClass::BipedCore {
            self.crowd_gpu_biped_indices.push(idx);
            self.crowd_gpu_inputs.push([0.0; INSTINCT_IN_DIM]);
            self.encode_gpu_crowd_inputs(0.0);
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
        let dt_safe = clean_dt(dt_s);
        let stats = self.crowd.step_multi_species_checked(dt_safe, &routes)?;
        self.retained_micro_life_elapsed_s += dt_safe;
        if !self.biped_face_playbacks.is_empty() {
            self.update_biped_face_playbacks(dt_safe);
        }
        if self.gpu_pose_bridge_enabled {
            self.refresh_retained_body_outputs(stats.frame);
            self.encode_gpu_crowd_inputs(dt_safe);
        }
        Ok(stats)
    }
}

#[inline]
fn clean_dt(dt_s: f32) -> f32 {
    if dt_s.is_finite() && dt_s > 0.0 {
        dt_s.clamp(0.0, 1.0)
    } else {
        0.0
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

    #[test]
    fn poll_starter_preserves_agent_state_and_micro_life_elapsed_across_hotswap() {
        let placeholder = FaceInstinct::neutral(CROWD_PENDING_STARTER_SOURCE);
        let mut runtime = PlayerLivingRuntime::build_crowd(24, &placeholder, true);
        assert!(runtime.is_awaiting_starter());

        // Step while agent 0 (BipedCore) is HeroLod0 so its face/body/vitals evolve to non-trivial state.
        for i in 0..24 {
            assert!(runtime.set_agent_drive(i, 0.85, 0.35, 0.6));
        }
        for _ in 0..24 {
            let stats = runtime.step(1.0 / 60.0).expect("pre-swap crowd step");
            assert_eq!(stats.total_agents, 24);
        }

        // Note: `poll_starter()` inside `step()` may already have swapped if another test
        // populated `CROWD_STARTER_FACE_INSTINCT`; build a fresh placeholder runtime if so
        // and drive it directly via `crowd_mut().step_living_crowd(...)` to test swap deterministically.
        if !runtime.is_awaiting_starter() {
            runtime = PlayerLivingRuntime::build_crowd(24, &placeholder, true);
            for i in 0..24 {
                assert!(runtime.set_agent_drive(i, 0.85, 0.35, 0.6));
            }
            for _ in 0..24 {
                let _ = runtime.crowd_mut().step_living_crowd(1.0 / 60.0);
                runtime.retained_micro_life_elapsed_s += 1.0 / 60.0;
            }
        }
        assert!(runtime.is_awaiting_starter());

        // Mutate LODs AWAY from their `i % 3` constructor defaults so restoring stale `rec.lod` fails.
        assert_eq!(runtime.crowd().agent_lod(0), Some(CrowdLod::HeroLod0));
        assert_eq!(runtime.crowd().agent_lod(1), Some(CrowdLod::MidLod1));
        assert_eq!(runtime.crowd().agent_lod(2), Some(CrowdLod::CrowdLod2));
        runtime.crowd_mut().set_agent_lod(0, CrowdLod::CrowdLod2); // BipedCore -> non-face LOD
        runtime.crowd_mut().set_agent_lod(1, CrowdLod::CrowdLod2); // Quadruped -> not due on frame 0
        runtime.crowd_mut().set_agent_lod(2, CrowdLod::HeroLod0); // Avian -> due every tick

        let pre_elapsed = runtime.retained_micro_life_elapsed_s();
        assert!(pre_elapsed > 0.39);
        let pre_lods: Vec<CrowdLod> = (0..24)
            .map(|i| runtime.crowd().agent_lod(i).unwrap())
            .collect();
        let pre_bodies: Vec<Vec<f32>> = (0..24)
            .map(|i| runtime.crowd().agent_body_output(i).unwrap().to_vec())
            .collect();
        let pre_faces: Vec<FaceMuscleState> = (0..24)
            .map(|i| *runtime.crowd().agent_face_state(i).unwrap())
            .collect();
        let pre_ctxs: Vec<FaceContext> = (0..24)
            .map(|i| *runtime.crowd().agent_face_context(i).unwrap())
            .collect();
        let pre_gaits: Vec<f32> = (0..24)
            .map(|i| runtime.crowd().agent_gait_drive(i).unwrap())
            .collect();
        let pre_vitals = runtime.vitals().clone();
        assert!(pre_bodies[1].iter().any(|&v| v != 0.0), "expected non-zero pre-swap body");
        assert_ne!(
            pre_faces[0],
            FaceMuscleState::neutral(),
            "expected non-neutral pre-swap face on BipedCore agent 0"
        );

        let trained = FaceInstinct::train_default_starter();
        assert!(runtime.swap_starter_bank(&trained));
        assert!(!runtime.is_awaiting_starter());
        assert!(!runtime.swap_starter_bank(&trained), "swap must be one-shot");
        assert!(!runtime.is_gpu_crowd_pose_bridge_enabled());

        // All writable bank state (including MUTATED live LODs) + retained snapshots preserved.
        assert_eq!(runtime.vitals(), &pre_vitals);
        assert_eq!(runtime.retained_micro_life_elapsed_s(), pre_elapsed);
        assert!(!runtime.latest_crowd_body_outputs().is_empty());
        assert_eq!(runtime.crowd().agent_lod(0), Some(CrowdLod::CrowdLod2));
        assert_eq!(runtime.crowd().agent_lod(1), Some(CrowdLod::CrowdLod2));
        assert_eq!(runtime.crowd().agent_lod(2), Some(CrowdLod::HeroLod0));
        for i in 0..24 {
            assert_eq!(runtime.crowd().agent_lod(i).unwrap(), pre_lods[i]);
            assert_eq!(runtime.crowd().agent_face_context(i).unwrap(), &pre_ctxs[i]);
            assert_eq!(
                runtime.retained_agent_body_output(i).unwrap(),
                pre_bodies[i].as_slice(),
                "agent {i} body output must be preserved across hot-swap"
            );
            assert_eq!(
                runtime.retained_agent_face_state(i).unwrap(),
                &pre_faces[i],
                "agent {i} face state must be preserved across hot-swap"
            );
            assert_eq!(
                runtime.retained_agent_gait_drive(i).unwrap(),
                pre_gaits[i],
                "agent {i} gait drive must be preserved across hot-swap"
            );
        }

        // First post-swap step evaluates frame 0 in `next`; staggered CrowdLod2 agent 1 is NOT due,
        // so its retained body output must still equal pre_bodies[1] instead of zero.
        let post_stats = runtime.step(1.0 / 60.0).expect("post-swap step");
        assert_eq!(post_stats.frame, 0);
        assert!(!CrowdLod::CrowdLod2.is_due(1, 0));
        assert_eq!(
            runtime.retained_agent_body_output(1).unwrap(),
            pre_bodies[1].as_slice(),
            "staggered CrowdLod2 agent 1 must retain pre-swap body output on swap tick"
        );

        // [G1] Past tick 16 with bridge disabled, mutating agent 2's input must update
        // `retained_agent_body_output(2)` to match the live bank (never frozen at pre-swap!).
        for _ in 0..16 {
            let _ = runtime.step(1.0 / 60.0).expect("post-swap settle step");
        }
        runtime
            .set_agent_input_checked(2, &RigClass::Avian, &[2.4, -2.1, 1.9])
            .expect("update Avian agent 2 input");
        for _ in 0..4 {
            let _ = runtime.step(1.0 / 60.0).expect("post-input-change step");
        }
        assert_eq!(
            runtime.retained_agent_body_output(2).unwrap(),
            runtime.crowd().agent_body_output(2).unwrap(),
            "retained_agent_body_output must read live bank output once stale flag clears"
        );
        assert_ne!(
            runtime.retained_agent_body_output(2).unwrap(),
            pre_bodies[2].as_slice(),
            "retained_agent_body_output must not stay frozen after input mutation"
        );

        // [G2] BipedCore agent 0 dropped to non-face CrowdLod2 across the swap must keep its
        // prior non-neutral face state instead of flipping to neutral.
        assert_eq!(
            runtime.retained_agent_face_state(0).unwrap(),
            &pre_faces[0],
            "non-face LOD BipedCore agent 0 must retain pre-swap face state"
        );
        assert_ne!(
            runtime.retained_agent_face_state(0).unwrap(),
            &FaceMuscleState::neutral()
        );
    }

    #[test]
    fn gpu_crowd_pose_bridge_empty_crowd_add_agent_and_extreme_dt_are_safe() {
        let neutral = FaceInstinct::neutral("bridge-empty-test");
        let mut runtime = PlayerLivingRuntime::new_crowd_with_face_instinct(0, &neutral);
        runtime.enable_gpu_crowd_pose_bridge();
        assert!(runtime.is_gpu_crowd_pose_bridge_enabled());
        assert!(runtime.crowd_gpu_inputs().is_empty());
        assert!(runtime.latest_crowd_body_outputs().is_empty());

        // [G3] Adding a BipedCore agent after enabling bridge on an empty crowd must keep
        // retained body buffers and gait phase tracking synchronized.
        let biped_id = runtime.species_id(&RigClass::BipedCore).unwrap();
        let idx = runtime
            .add_agent_checked(
                biped_id,
                &RigClass::BipedCore,
                CrowdLod::HeroLod0,
                &[0.15, -0.25, 0.4],
                FaceContext::default(),
                0xBEEF,
            )
            .expect("add BipedCore agent after bridge enable");
        assert_eq!(idx, 0);
        assert_eq!(runtime.crowd_gpu_inputs().len(), 1);
        assert_eq!(runtime.latest_crowd_body_outputs().len(), 12);
        assert!(runtime.set_agent_drive(0, 0.9, 0.2, 0.5));

        let initial_vec = runtime.crowd_gpu_inputs()[0];
        for _ in 0..10 {
            let _ = runtime.step(1.0 / 60.0).expect("step after dynamic add");
        }
        assert_ne!(
            runtime.crowd_gpu_inputs()[0],
            initial_vec,
            "dynamically added agent gait phase must advance instead of freezing at 0.0"
        );
        assert!(runtime.latest_crowd_body_outputs().iter().any(|&v| v != 0.0));

        // [G4] Extreme/non-finite dt_s must never produce NaN/Inf in inputs or elapsed time.
        for extreme_dt in [f32::MAX, f32::INFINITY, f32::NAN, -5.0] {
            let _ = runtime.step(extreme_dt).expect("extreme dt step");
            assert!(
                runtime.retained_micro_life_elapsed_s().is_finite(),
                "elapsed time became non-finite after dt={extreme_dt}"
            );
            for vec in runtime.crowd_gpu_inputs() {
                assert!(
                    vec.iter().all(|v| v.is_finite()),
                    "non-finite GPU input after dt={extreme_dt}: {vec:?}"
                );
                let up_norm = (vec[15] * vec[15] + vec[16] * vec[16] + vec[17] * vec[17]).sqrt();
                assert!(
                    (up_norm - 1.0).abs() < 1e-4,
                    "up vector not unit length after dt={extreme_dt}: {up_norm}"
                );
            }
        }
    }

    #[test]
    fn gpu_crowd_pose_bridge_emits_finite_18d_inputs_with_zero_steady_state_allocs() {
        let neutral = FaceInstinct::neutral("bridge-test");
        let mut runtime = PlayerLivingRuntime::new_crowd_with_face_instinct(32, &neutral);
        assert!(!runtime.is_gpu_crowd_pose_bridge_enabled());
        assert!(runtime.crowd_gpu_inputs().is_empty());
        assert!(runtime.latest_crowd_body_outputs().is_empty());

        runtime.enable_gpu_crowd_pose_bridge();
        assert!(runtime.is_gpu_crowd_pose_bridge_enabled());
        // 32 round-robin agents across 4 species -> 8 BipedCore agents.
        assert_eq!(runtime.crowd_gpu_inputs().len(), 8);
        assert_eq!(runtime.latest_crowd_body_outputs().len(), 32 * 12);

        for i in 0..32 {
            assert!(runtime.set_agent_drive(i, 0.8, 0.2, 0.45));
        }

        // Warm-up tick stabilizes buffers.
        let _ = runtime.step(1.0 / 60.0).expect("warm-up step");
        let inputs_ptr = runtime.crowd_gpu_inputs().as_ptr();
        let inputs_cap = runtime.crowd_gpu_inputs.capacity();
        let inputs_len = runtime.crowd_gpu_inputs().len();
        let body_ptr = runtime.latest_crowd_body_outputs().as_ptr();
        let body_cap = runtime.retained_body_outputs.capacity();
        let body_len = runtime.latest_crowd_body_outputs().len();
        let first_frame_vec0 = runtime.crowd_gpu_inputs()[0];

        // Steady-state stepping must NOT reallocate either bridge buffer.
        for _ in 0..60 {
            let stats = runtime.step(1.0 / 60.0).expect("steady-state step");
            assert_eq!(stats.total_agents, 32);
            assert_eq!(runtime.crowd_gpu_inputs().as_ptr(), inputs_ptr);
            assert_eq!(runtime.crowd_gpu_inputs.capacity(), inputs_cap);
            assert_eq!(runtime.crowd_gpu_inputs().len(), inputs_len);
            assert_eq!(runtime.latest_crowd_body_outputs().as_ptr(), body_ptr);
            assert_eq!(runtime.retained_body_outputs.capacity(), body_cap);
            assert_eq!(runtime.latest_crowd_body_outputs().len(), body_len);
        }

        // Verify all 18-dim vectors are finite, non-degenerate, and evolved over time.
        let inputs = runtime.crowd_gpu_inputs();
        assert_eq!(inputs[0].len(), foreplay_render::instinct_crowd_gpu::INSTINCT_IN_DIM);
        for (slot, vec) in inputs.iter().enumerate() {
            assert!(vec.iter().all(|v| v.is_finite()), "non-finite input at slot {slot}: {vec:?}");
            let norm_sq: f32 = vec.iter().map(|v| v * v).sum();
            assert!(norm_sq > 0.5, "degenerate input vector at slot {slot}: {vec:?}");
            // Slots 15..18 encode the hips-local unit up vector.
            let up_norm = (vec[15] * vec[15] + vec[16] * vec[16] + vec[17] * vec[17]).sqrt();
            assert!((up_norm - 1.0).abs() < 1e-4, "up vector not unit length at slot {slot}: {up_norm}");
        }
        assert_ne!(inputs[0], first_frame_vec0, "gait inputs must evolve across steps");
        assert!(runtime.latest_crowd_body_outputs().iter().all(|v| v.is_finite()));
        assert!(runtime.latest_crowd_body_outputs().iter().any(|&v| v != 0.0));
    }

    #[test]
    fn society_face_bridge_modulates_calm_vs_barge_in_and_sanitizes_degenerate_inputs() {
        use foreplay_eris::society::{
            AcousticRing, HostIncident, MemeKind, OutletKind, SimpleRoadGraph, SocietyState,
            SupplyLedger,
        };
        use foreplay_persona::crowd_lod::GAIT_BRISK_WALK;
        use foreplay_persona::face_cast::default_cast_member;
        use foreplay_persona::society_face_bridge::MAX_VISEME_ID;

        let graph = SimpleRoadGraph::ring(8, 2);
        let mut society =
            SocietyState::new(&graph, SupplyLedger::new(100_000, 50_000, 50_000, 200));
        let _ = society.media.broadcast(
            0,
            MemeKind::Cultural,
            OutletKind::Radio,
            u32::MAX,
            "Harbor festival music at the plaza",
        );
        let _ = society.media.broadcast(
            0,
            MemeKind::ProductAd,
            OutletKind::Ad,
            u32::MAX,
            "Fresh warm bread at the market",
        );
        let _ = society.report_incident(
            &graph,
            HostIncident::Crash {
                edge: 1,
                driver: 10,
                severity_u8: 250,
            },
            None,
        );
        let _ = society.report_incident(
            &graph,
            HostIncident::Fire {
                edge: 3,
                severity_u8: 255,
            },
            None,
        );
        let _ = society.report_incident(
            &graph,
            HostIncident::RoadBlock {
                edge: 5,
                severity_u8: 240,
            },
            None,
        );
        for (edge, headline) in [(7, "Bridge is totally safe"), (1, "No delays at all")] {
            let id = society
                .media
                .broadcast(1, MemeKind::Rumor, OutletKind::Eristagram, edge, headline)
                .expect("rumor broadcast should fit");
            assert!(society.media.repeat_broadcast(id, 10));
            assert!(society.media.apply_reality_check(id, 1.0));
        }

        let calm_dual = society.town_dual_culture(0);
        let calm_profile = society.town_acoustic_profile(&graph, 0, 200, 15.0);
        let alert_dual = society.town_dual_culture(1);
        let alert_profile = society.town_acoustic_profile(&graph, 1, 800, 6.0);
        let mut ring = AcousticRing::new();
        assert!(society.collect_acoustics(1, &mut ring) >= 3);
        let shout = ring.as_slice()[0];
        assert!(shout.barge_in);
        let traits = PersonaTraits {
            skepticism: 60,
            social: 190,
            status: 150,
            impulsive: 160,
            town: 0,
            salt: 1,
        };

        let starter = FaceInstinct::train_default_starter();
        let mut calm_face = LivingPersonaFace::new(default_cast_member(), starter.clone(), 42);
        let mut alert_face = LivingPersonaFace::new(default_cast_member(), starter, 42);

        let mut calm_receipt = None;
        let mut alert_receipt = None;
        for _ in 0..24 {
            calm_receipt = Some(step_living_face_from_eris_society(
                &calm_dual,
                &calm_profile,
                traits,
                None,
                &mut calm_face,
                1.0 / 30.0,
            ));
            alert_receipt = Some(step_living_face_from_eris_society(
                &alert_dual,
                &alert_profile,
                traits,
                Some(&shout),
                &mut alert_face,
                1.0 / 30.0,
            ));
        }
        let calm = calm_receipt.expect("calm society face receipt");
        let alert = alert_receipt.expect("alert society face receipt");

        assert!(!calm.cue.barge_in_alert);
        assert!(alert.cue.barge_in_alert);
        assert_eq!(calm.cue.viseme_id, 0);
        assert!((1..=MAX_VISEME_ID).contains(&alert.cue.viseme_id));
        assert_eq!(alert.cue.gait_cycle, GAIT_BRISK_WALK);
        assert_ne!(calm.cue.gait_cycle, GAIT_BRISK_WALK);
        assert!(alert.cue.gait_urgency > calm.cue.gait_urgency + 0.45);
        assert!(alert.face_output.skin.blush_intensity > calm.face_output.skin.blush_intensity + 0.2);
        assert!(
            alert.face_output.spectral_skin.erythema_index
                > calm.face_output.spectral_skin.erythema_index + 0.05
        );
        let tension = |out: &LivingFaceTickOutput| -> f32 {
            let m = &out.muscles;
            0.5 * (m.corrugator[0] + m.corrugator[1])
                + 0.5 * (m.frontalis_inner[0] + m.frontalis_inner[1])
                + 0.5 * (m.levator_palpebrae[0] + m.levator_palpebrae[1])
                + 0.5 * (m.risorius[0] + m.risorius[1])
                + 0.5 * (m.lip_tighten[0] + m.lip_tighten[1])
        };
        assert!(tension(&alert.face_output) > tension(&calm.face_output) + 0.4);

        let bad_dual = SocietyDualCulture {
            channels: [
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                -0.0,
                f32::NAN,
                f32::INFINITY,
                -5.0,
                f32::NAN,
            ],
        };
        let bad_profile = SocietyCrowdProfile {
            total_people: u32::MAX,
            happy: -0.0,
            angry: f32::NAN,
            panic: f32::INFINITY,
            mourn: f32::NEG_INFINITY,
            density: f32::NAN,
            distance_m: f32::NEG_INFINITY,
            ambient_db_spl: f32::NAN,
        };
        let bad_pkt = SocietyAcousticPacket {
            meme_id: u32::MAX,
            town: u16::MAX,
            effort_code: u8::MAX,
            barge_in: true,
            range_m: f32::NAN,
            headline_bytes: [0xFF; 96],
            headline_len: u8::MAX,
            viseme_hints: [u8::MAX, 200, 15, 0, 10, 0, 0, 0],
        };
        let mut actor = LivingPlayerActor::default();
        for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, -1.0] {
            let bad = actor.step_face_from_society(
                &bad_dual,
                &bad_profile,
                society_trait_profile_from_eris(traits),
                Some(&bad_pkt),
                bad_dt,
            );
            for v in [
                bad.cue.culture_affinity,
                bad.cue.gait_urgency,
                bad.cue.vitals.heart_bpm,
                bad.cue.vitals.flush,
                bad.cue.vitals.sweat,
                bad.cue.skin.heart_rate_bpm,
                bad.cue.skin.adrenaline,
                bad.cue.skin.exertion_sweat,
                bad.cue.skin.blush_intensity,
            ] {
                assert!(v.is_finite(), "non-finite cue field after dt={bad_dt}: {v}");
                if v == 0.0 {
                    assert!(!v.is_sign_negative(), "negative zero cue field after dt={bad_dt}");
                }
            }
            assert!(bad.face_output.dermal_flush.is_finite());
            assert!(bad.face_output.dermal_sweat.is_finite());
            assert!(bad.face_output.pallor.is_finite());
            assert!(bad.face_output.muscles.jaw_open.is_finite());
            assert!(bad.face_output.context.to_array().iter().all(|v| v.is_finite()));
            assert!(
                bad.face_output
                    .spectral_skin
                    .albedo_rgb
                    .iter()
                    .all(|v| v.is_finite())
            );
        }
    }

    fn build_test_fpxr68_bytes(frames: &[[f32; 68]], fps: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(24 + frames.len() * 68 * 4);
        out.extend_from_slice(b"FPXR6801");
        out.extend_from_slice(&(frames.len() as u32).to_le_bytes());
        out.extend_from_slice(&68u32.to_le_bytes());
        out.extend_from_slice(&fps.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes()); // FPXR6801_FLAG_EYE_GAZE_POPULATED
        for frame in frames {
            for &v in frame {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn swap_starter_bank_preserves_bit_exact_micro_life_and_full_snapshot_vs_reference() {
        let placeholder = FaceInstinct::neutral(CROWD_PENDING_STARTER_SOURCE);
        let mut swapped = PlayerLivingRuntime::build_crowd(16, &placeholder, true);
        let mut reference = PlayerLivingRuntime::build_crowd(16, &placeholder, false);

        for i in 0..16 {
            assert!(swapped.set_agent_drive(i, 0.8, 0.3, 0.55));
            assert!(reference.set_agent_drive(i, 0.8, 0.3, 0.55));
        }

        // Advance both deterministically for 6 seconds (> BLINK_INTERVAL_MAX_S = 5.5s)
        // so blink/saccade/micro-life RNG diverges from seed and completes a blink.
        let mut saw_blink_before = false;
        for _ in 0..360 {
            let _ = swapped.crowd_mut().step_living_crowd(1.0 / 60.0);
            swapped.retained_micro_life_elapsed_s += 1.0 / 60.0;
            let _ = reference.crowd_mut().step_living_crowd(1.0 / 60.0);
            reference.retained_micro_life_elapsed_s += 1.0 / 60.0;
            saw_blink_before |= reference
                .crowd()
                .agent_micro_life(0)
                .unwrap()
                .is_blinking();
        }
        assert!(saw_blink_before, "expected at least one blink before swap");

        // Mutate live LOD and input on both identically before swapping.
        swapped.crowd_mut().set_agent_lod(4, CrowdLod::CrowdLod2);
        reference.crowd_mut().set_agent_lod(4, CrowdLod::CrowdLod2);
        swapped
            .set_agent_input_checked(2, &RigClass::Avian, &[0.75, -0.5, 0.25])
            .unwrap();
        reference
            .set_agent_input_checked(2, &RigClass::Avian, &[0.75, -0.5, 0.25])
            .unwrap();

        let trained = FaceInstinct::train_default_starter();
        assert!(swapped.swap_starter_bank(&trained));
        assert!(!swapped.is_awaiting_starter());

        // Immediately post-swap: every snapshot field matches unswapped reference bit-for-bit.
        assert_eq!(swapped.vitals(), reference.vitals());
        assert_eq!(swapped.last_vital_summary(), reference.last_vital_summary());
        for i in 0..16 {
            let s_snap = swapped.crowd().snapshot_agent(i).unwrap();
            let r_snap = reference.crowd().snapshot_agent(i).unwrap();
            assert_eq!(s_snap.rig_class, r_snap.rig_class);
            assert_eq!(s_snap.lod, r_snap.lod);
            assert_eq!(s_snap.seed, r_snap.seed);
            assert_eq!(s_snap.gait_drive.to_bits(), r_snap.gait_drive.to_bits());
            assert_eq!(s_snap.face_context, r_snap.face_context);
            assert_eq!(s_snap.face_state, r_snap.face_state);
            assert_eq!(s_snap.input, r_snap.input);
            assert_eq!(s_snap.body_out, r_snap.body_out);
            assert_eq!(
                format!("{:?}", s_snap.micro_life),
                format!("{:?}", r_snap.micro_life),
                "agent {i} FaceMicroLife must be bit-exact immediately after swap"
            );
        }

        // Continue stepping 360 more ticks (6 s) on HeroLod0 BipedCore agents (0 and 12):
        // FaceMicroLife depends only on vitals/context (not FaceInstinct MLP weights),
        // so continuation MUST stay bit-exact with the unswapped reference bank.
        let mut saw_blink_after = false;
        for tick in 0..360 {
            let _ = swapped.crowd_mut().step_living_crowd(1.0 / 60.0);
            let _ = reference.crowd_mut().step_living_crowd(1.0 / 60.0);
            for hero_idx in [0, 12] {
                let s_ml = swapped.crowd().agent_micro_life(hero_idx).unwrap();
                let r_ml = reference.crowd().agent_micro_life(hero_idx).unwrap();
                assert_eq!(
                    s_ml.is_blinking(),
                    r_ml.is_blinking(),
                    "tick {tick} hero {hero_idx} blink mismatch across hot-swap"
                );
                assert_eq!(
                    format!("{s_ml:?}"),
                    format!("{r_ml:?}"),
                    "tick {tick} hero {hero_idx} FaceMicroLife diverged across hot-swap"
                );
                saw_blink_after |= s_ml.is_blinking();
            }
        }
        assert!(
            saw_blink_after,
            "expected blink continuation after hot-swap"
        );
    }

    #[test]
    fn fpxr68_clip_and_openxr68_playback_respects_weights_and_biped_isolation() {
        let mut frame0 = [0.0f32; 68];
        frame0[12] = 0.25; // eyes_closed_l
        frame0[24] = 0.80; // jaw_drop
        frame0[32] = 0.70; // lip_corner_puller_l
        frame0[33] = 0.60; // lip_corner_puller_r

        let mut frame1 = [0.0f32; 68];
        frame1[12] = 0.90;
        frame1[24] = 0.20;
        frame1[32] = 0.15;
        frame1[33] = 0.15;

        let blob = build_test_fpxr68_bytes(&[frame0, frame1], 30.0);
        let clip = Fpxr68Clip::from_bytes(&blob).expect("decode FPXR6801 clip");
        let sample0 = clip.sample_at_time(0.0).unwrap();
        let sample1 = clip.sample_at_time(1.0 / 30.0).unwrap();

        let placeholder = FaceInstinct::neutral(CROWD_PENDING_STARTER_SOURCE);
        let mut runtime = PlayerLivingRuntime::build_crowd(8, &placeholder, true);
        assert_eq!(runtime.biped_face_override_count(), 0);
        let _ = runtime.crowd_mut().step_living_crowd(1.0 / 60.0);

        // Non-biped and out-of-bounds indices must be rejected with zero mutation.
        for bad_idx in [1usize, 2, 3, 99] {
            let before_face = runtime.retained_agent_face_state(bad_idx).copied();
            let err_clip = runtime
                .set_biped_face_clip(bad_idx, clip.clone(), 0.75, true)
                .unwrap_err();
            let err_ov = runtime
                .set_biped_face_override(bad_idx, sample0, 0.75)
                .unwrap_err();
            if bad_idx < 8 {
                assert!(matches!(
                    err_clip,
                    RigError::ClassMismatch {
                        expected: RigClass::BipedFace,
                        ..
                    }
                ));
                assert!(matches!(
                    err_ov,
                    RigError::ClassMismatch {
                        expected: RigClass::BipedFace,
                        ..
                    }
                ));
            } else {
                assert_eq!(err_clip, RigError::InvalidNetwork);
                assert_eq!(err_ov, RigError::InvalidNetwork);
            }
            assert_eq!(runtime.biped_face_override_count(), 0);
            assert_eq!(
                runtime.retained_agent_face_state(bad_idx).copied(),
                before_face
            );
        }

        // Single-frame override weight sweep: {0.0, 0.5, 1.0, NaN, -1.0}.
        let base_face = *runtime.crowd().agent_face_state(0).unwrap();
        let target_face = sample0.to_face_muscle_state().clamped();
        for w in [0.0f32, 0.5, 1.0, f32::NAN, -1.0] {
            runtime
                .set_biped_face_override(0, sample0, w)
                .expect("BipedCore override accepted");
            let got = *runtime.retained_agent_face_state(0).unwrap();
            assert!(got.values.iter().all(|v| v.is_finite()));
            let mut expected = base_face;
            if w.is_finite() && w > 0.0 {
                expected.blend_with(&target_face, w);
            }
            assert_eq!(got, expected, "unexpected blended face for weight={w}");
        }

        // Non-finite / out-of-range raw OpenXr68 values must never inject NaNs.
        let mut dirty = [0.0f32; 68];
        dirty[24] = f32::NAN;
        dirty[32] = f32::INFINITY;
        dirty[33] = -2.0;
        dirty[12] = 5.0;
        runtime
            .set_biped_face_override(0, OpenXr68::from_raw(dirty), 1.0)
            .expect("dirty frame sanitized");
        let sanitized_face = *runtime.retained_agent_face_state(0).unwrap();
        assert!(sanitized_face.values.iter().all(|v| v.is_finite()));

        // Clip playback advances across step(), wraps when looping, survives hot-swap, and clears cleanly.
        runtime
            .set_biped_face_clip(0, clip, 1.0, false)
            .expect("BipedCore clip accepted");
        assert_eq!(runtime.biped_face_playback_time_s(0), Some(0.0));
        assert_eq!(
            *runtime.retained_agent_face_state(0).unwrap(),
            sample0.to_face_muscle_state().clamped()
        );
        let _ = runtime.step(1.0 / 30.0).expect("advance clip step 1");
        let _ = runtime.step(1.0 / 30.0).expect("advance clip step 2");
        assert_eq!(
            *runtime.retained_agent_face_state(0).unwrap(),
            sample1.to_face_muscle_state().clamped()
        );
        runtime.clear_biped_face_clip(0);
        assert_eq!(runtime.biped_face_override_count(), 0);
        assert_eq!(
            runtime.retained_agent_face_state(0),
            runtime.crowd().agent_face_state(0)
        );

        // Direct OpenXr68::step_face_instinct_checked wrapper rejects all non-BipedFace classes.
        let instinct = FaceInstinct::train_default_starter();
        let ctx = FaceContext {
            effort: 0.3,
            arousal: 0.4,
            ..FaceContext::default()
        };
        let init = FaceMuscleState::neutral();
        for non_face in [
            RigClass::BipedCore,
            RigClass::BipedAnatomy,
            RigClass::Quadruped,
            RigClass::Avian,
            RigClass::Arachnid,
        ] {
            let mut st = init;
            let err = PlayerLivingRuntime::step_biped_face_openxr_checked(
                &instinct,
                &non_face,
                &ctx,
                &sample0,
                0.5,
                &mut st,
                1.0 / 60.0,
            )
            .unwrap_err();
            assert_eq!(
                err,
                RigError::ClassMismatch {
                    expected: RigClass::BipedFace,
                    got: non_face,
                }
            );
            assert_eq!(st, init);
        }

        let mut base_step = init;
        instinct
            .step_checked(&RigClass::BipedFace, &ctx, &mut base_step, 1.0 / 60.0)
            .unwrap();
        let mut results = [init; 5];
        for (i, w) in [0.0f32, 0.5, 1.0, f32::NAN, -1.0].into_iter().enumerate() {
            PlayerLivingRuntime::step_biped_face_openxr_checked(
                &instinct,
                &RigClass::BipedFace,
                &ctx,
                &sample0,
                w,
                &mut results[i],
                1.0 / 60.0,
            )
            .expect("BipedFace step succeeds");
            assert!(results[i].values.iter().all(|v| v.is_finite()));
        }
        assert_eq!(results[0], base_step);
        assert_eq!(results[3], base_step);
        assert_eq!(results[4], base_step);
        let jaw_idx = FaceMuscleState::channel_index("jaw_open").expect("jaw_open channel");
        assert!(results[2].values[jaw_idx] > results[1].values[jaw_idx]);
        assert!(results[1].values[jaw_idx] > results[0].values[jaw_idx]);
    }

    #[test]
    fn player_living_runtime_surfaces_non_zero_last_vital_summary() {
        let placeholder = FaceInstinct::neutral(CROWD_PENDING_STARTER_SOURCE);
        let mut runtime = PlayerLivingRuntime::build_crowd(16, &placeholder, true);
        assert_eq!(runtime.last_vital_summary().lanes_stepped, 0);
        assert!(!runtime.last_vital_summary().dt_valid);

        for i in 0..16 {
            assert!(runtime.set_agent_drive(i, 0.85, 0.3, 0.6));
        }
        for _ in 0..20 {
            let _ = runtime.crowd_mut().step_living_crowd(1.0 / 60.0);
        }
        let s = runtime.last_vital_summary();
        assert_eq!(s, runtime.crowd().last_vital_summary());
        assert_eq!(s, runtime.vitals().last_vital_summary());
        assert_eq!(s.lanes_stepped, 16);
        assert_eq!(s.finite_lanes, 16);
        assert!(s.dt_valid);
        assert!(s.effective_dt_s > 0.0);
        assert!(s.mean_heart_norm > 0.0);
        assert!(s.mean_fatigue > 0.0);
        assert!(s.max_fatigue >= s.mean_fatigue);
        assert!(s.min_sp_o2 > 0.8);

        // Summary survives hot-swap intact.
        let trained = FaceInstinct::train_default_starter();
        assert!(runtime.swap_starter_bank(&trained));
        assert_eq!(runtime.last_vital_summary(), s);

        // Non-finite dt flags dt_valid = false and effective_dt_s = 0.0.
        let _ = runtime.crowd_mut().step_living_crowd(f32::NAN);
        assert!(!runtime.last_vital_summary().dt_valid);
        assert_eq!(runtime.last_vital_summary().effective_dt_s, 0.0);
    }

    #[test]
    fn fpxr68_looping_playback_includes_final_frame_interval() {
        let mut frame0 = [0.0f32; 68];
        frame0[24] = 0.80; // jaw_drop
        let mut frame1 = [0.0f32; 68];
        frame1[24] = 0.20;
        let mut frame2 = [0.0f32; 68];
        frame2[24] = 0.50;

        let clip2 = Fpxr68Clip::from_bytes(&build_test_fpxr68_bytes(&[frame0, frame1], 30.0))
            .expect("decode 2-frame clip");
        let f0 = clip2.sample_at_time(0.0).unwrap().to_face_muscle_state().clamped();
        let f1 = clip2.sample_at_time(1.0 / 30.0).unwrap().to_face_muscle_state().clamped();
        let mid_wrap = clip2
            .frame(1)
            .unwrap()
            .lerp(clip2.frame(0).unwrap(), 0.5)
            .to_face_muscle_state()
            .clamped();

        let placeholder = FaceInstinct::neutral(CROWD_PENDING_STARTER_SOURCE);
        let mut runtime = PlayerLivingRuntime::build_crowd(4, &placeholder, false);

        // 2-frame 30 FPS looping clip stepped at 1/30s must visit frame 0 -> frame 1 -> frame 0.
        runtime
            .set_biped_face_clip(0, clip2.clone(), 1.0, true)
            .expect("attach 2-frame looping clip");
        let _ = runtime.step(1.0 / 30.0).expect("step 1 (samples f0)");
        assert_eq!(*runtime.retained_agent_face_state(0).unwrap(), f0);
        let t1 = runtime.biped_face_playback_time_s(0).unwrap();
        assert!(
            (t1 - 1.0 / 30.0).abs() < 1e-6,
            "expected playback time 1/30s after first step, got {t1}"
        );
        let _ = runtime.step(1.0 / 30.0).expect("step 2 (samples f1)");
        assert_eq!(*runtime.retained_agent_face_state(0).unwrap(), f1);
        let t2 = runtime.biped_face_playback_time_s(0).unwrap();
        assert!(t2.abs() < 1e-6, "expected wrap back to 0.0 after final interval, got {t2}");
        let _ = runtime.step(1.0 / 30.0).expect("step 3 (wraps to f0)");
        assert_eq!(*runtime.retained_agent_face_state(0).unwrap(), f0);

        // Half-frame stepping over the final interval [1/30, 2/30) linearly wraps f1 -> f0.
        runtime
            .set_biped_face_clip(0, clip2, 1.0, true)
            .expect("re-attach 2-frame looping clip");
        let _ = runtime.step(0.5 / 30.0).expect("advance to 0.5/30");
        let _ = runtime.step(0.5 / 30.0).expect("advance to 1.0/30");
        let _ = runtime.step(0.5 / 30.0).expect("advance to 1.5/30");
        let _ = runtime.step(0.5 / 30.0).expect("sample 1.5/30 wrap midpoint");
        let jaw_idx = FaceMuscleState::channel_index("jaw_open").expect("jaw_open channel");
        let got_mid = runtime.retained_agent_face_state(0).unwrap();
        assert!(
            (got_mid.values[jaw_idx] - mid_wrap.values[jaw_idx]).abs() < 1e-5,
            "expected final-interval wrap midpoint jaw_open={}, got {}",
            mid_wrap.values[jaw_idx],
            got_mid.values[jaw_idx]
        );

        // 3-frame 30 FPS looping clip stepped at 1/30s must visit frame 0 -> frame 1 -> frame 2 -> frame 0.
        let clip3 =
            Fpxr68Clip::from_bytes(&build_test_fpxr68_bytes(&[frame0, frame1, frame2], 30.0))
                .expect("decode 3-frame clip");
        let g0 = clip3.sample_at_time(0.0).unwrap().to_face_muscle_state().clamped();
        let g1 = clip3.sample_at_time(1.0 / 30.0).unwrap().to_face_muscle_state().clamped();
        let g2 = clip3.sample_at_time(2.0 / 30.0).unwrap().to_face_muscle_state().clamped();

        runtime
            .set_biped_face_clip(0, clip3, 1.0, true)
            .expect("attach 3-frame looping clip");
        let _ = runtime.step(1.0 / 30.0).expect("3f step 1");
        assert_eq!(*runtime.retained_agent_face_state(0).unwrap(), g0);
        let _ = runtime.step(1.0 / 30.0).expect("3f step 2");
        assert_eq!(*runtime.retained_agent_face_state(0).unwrap(), g1);
        let _ = runtime.step(1.0 / 30.0).expect("3f step 3");
        assert_eq!(*runtime.retained_agent_face_state(0).unwrap(), g2);
        let _ = runtime.step(1.0 / 30.0).expect("3f step 4");
        let wrapped_g0 = runtime.retained_agent_face_state(0).unwrap();
        assert!(
            (wrapped_g0.values[jaw_idx] - g0.values[jaw_idx]).abs() < 1e-5,
            "expected wrap back to frame 0 jaw_open={}, got {}",
            g0.values[jaw_idx],
            wrapped_g0.values[jaw_idx]
        );
    }
}
