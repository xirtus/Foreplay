//! Bevy 0.20 ECS components, tool commands, and dirty-only evaluation systems
//! for Foreplay Persona characters.

use crate::body_mhr::PersonaBodyParams;
use crate::rig_eval::{PersonaRigOutput, PersonaRigSolver, RAW_EXPRESSION_COUNT};
use crate::skin_optics::{PhysiologicalSkinState, SkinComplexionParams};
use bevy_ecs::prelude::{Component, Query};
use foreplay_core::metahuman_contextual::{
    FacsControl, PhonemeToken, PhonemeVisemeCoarticulator, TimedPhoneme,
};
use serde::{Deserialize, Serialize};

/// Level-of-detail tier controlling rig, hair, and skin-optics fidelity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Component, Serialize, Deserialize)]
pub enum PersonaLodTier {
    /// Full 808-PSD rig, strand hair, and 2B/vertex Separable SSS skin optics.
    #[default]
    HeroLod0,
    /// Pruned facial rig and baked hair cards.
    NearLod1,
    /// Reduced bone set and simplified complexion shading.
    CrowdLod2,
    /// Billboard/impostor representation for distant crowds.
    ImpostorLod3,
}

/// Fine-grained dirty flags so ECS systems skip untouched Persona subsystems.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Component, Serialize, Deserialize)]
pub struct PersonaDirtyFlags {
    /// Parametric MHR body measurements changed.
    pub body_dirty: bool,
    /// Raw 263-channel facial expression weights or coarticulator state changed.
    pub expression_dirty: bool,
    /// Strand/card hair grooming parameters changed.
    pub hair_dirty: bool,
    /// Skin complexion / melanin / flush parameters changed.
    pub skin_dirty: bool,
}

impl PersonaDirtyFlags {
    /// Returns flags with every subsystem marked dirty (for initial spawn).
    #[must_use]
    pub const fn all_dirty() -> Self {
        Self {
            body_dirty: true,
            expression_dirty: true,
            hair_dirty: true,
            skin_dirty: true,
        }
    }

    /// Returns flags with every subsystem marked clean.
    #[must_use]
    pub const fn clean() -> Self {
        Self {
            body_dirty: false,
            expression_dirty: false,
            hair_dirty: false,
            skin_dirty: false,
        }
    }

    /// Returns `true` if any subsystem requires re-evaluation.
    #[must_use]
    pub const fn any_dirty(&self) -> bool {
        self.body_dirty || self.expression_dirty || self.hair_dirty || self.skin_dirty
    }
}

/// Live facial expression inputs and phoneme/viseme coarticulation state.
#[derive(Debug, Clone, PartialEq, Component)]
pub struct PersonaExpressionState {
    /// 263 raw RigLogic-compatible GUI expression weights in `[0.0, 1.0]`.
    pub raw_expressions: [f32; RAW_EXPRESSION_COUNT],
    /// Smooth phoneme-to-viseme, blink, and eye micro-saccade coarticulator.
    pub coarticulator: PhonemeVisemeCoarticulator,
}

impl Default for PersonaExpressionState {
    fn default() -> Self {
        Self {
            raw_expressions: [0.0; RAW_EXPRESSION_COUNT],
            coarticulator: PhonemeVisemeCoarticulator::default(),
        }
    }
}

/// Immutable/low-frequency character identity combining body proportions and skin optics.
#[derive(Debug, Clone, Component)]
pub struct PersonaArchetype {
    /// Display or asset name of the character archetype.
    pub name: String,
    /// Parametric MHR body proportions.
    pub body: PersonaBodyParams,
    /// Skin complexion parameters (melanin, hemoglobin flush, roughness).
    pub skin: SkinComplexionParams,
    /// Explicit library face selection, when using an authored Persona identity.
    pub face_identity: Option<crate::face_library::PersonaFaceId>,
    /// Deterministic 64-bit identity hash for caching and network replication.
    pub identity_hash: u64,
}

/// Live autonomic and respiratory physiology state for a Persona entity.
///
/// Drives cardiac pulse-wave hemoglobin flush, exertion sweating, blinking,
/// pupil dilation, and chest/ribcage respiratory expansion.
#[derive(Debug, Clone, Copy, PartialEq, Component, Serialize, Deserialize)]
pub struct PersonaPhysiologyState {
    /// Optical skin & eye physiological state (HR, adrenaline, sweat, blush, blink, pupil).
    pub skin: PhysiologicalSkinState,
    /// Respiratory rate in breaths per minute (typically `8.0..=45.0`).
    pub respiration_bpm: f32,
    /// Current respiratory cycle phase in radians.
    pub breath_phase_rad: f32,
    /// Normalized tidal breath depth in `[0.0, 1.0]`.
    pub breath_depth: f32,
    /// Accumulated physiological simulation clock in seconds.
    pub time_s: f32,
}

impl Default for PersonaPhysiologyState {
    fn default() -> Self {
        Self {
            skin: PhysiologicalSkinState::default(),
            respiration_bpm: 14.0,
            breath_phase_rad: 0.0,
            breath_depth: 0.35,
            time_s: 0.0,
        }
    }
}

impl PersonaPhysiologyState {
    /// Advances the physiological clock and respiratory phase by `dt` seconds.
    pub fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let safe_dt = dt.min(0.25);
        self.time_s += safe_dt;
        self.skin = self.skin.clamped();
        let bpm = if self.respiration_bpm.is_finite() {
            self.respiration_bpm.clamp(4.0, 60.0)
        } else {
            14.0
        };
        let freq_hz = bpm / 60.0;
        self.breath_phase_rad =
            (self.breath_phase_rad + std::f32::consts::TAU * freq_hz * safe_dt)
                .rem_euclid(std::f32::consts::TAU);
    }

    /// Returns normalized chest/ribcage expansion in `[0.0, 1.0]` for respiratory motion.
    #[must_use]
    pub fn chest_expansion_01(&self) -> f32 {
        let base_depth = if self.breath_depth.is_finite() {
            self.breath_depth.clamp(0.0, 1.0)
        } else {
            0.35
        };
        let drive = (base_depth
            + 0.35 * self.skin.exertion_sweat.clamp(0.0, 1.0)
            + 0.25 * self.skin.adrenaline.clamp(0.0, 1.0))
        .clamp(0.0, 1.0);
        let cycle = 0.5 - 0.5 * self.breath_phase_rad.cos();
        (drive * cycle).clamp(0.0, 1.0)
    }

    /// Modulates `base` skin complexion using the current autonomic state and clock.
    #[must_use]
    pub fn modulated_complexion(&self, base: &SkinComplexionParams) -> SkinComplexionParams {
        self.skin.modulate_complexion(base, self.time_s)
    }
}

/// High-level commands emitted by MCP tools or Foreplay Canvas to mutate a Persona.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum PersonaToolCommand {
    /// Selects a neutral face and its starting complexion.
    SetFaceIdentity {
        identity: crate::face_library::PersonaFaceId,
    },
    /// Sets a single raw expression channel (`0..263`) to `value`.
    SetExpressionChannel { index: usize, value: f32 },
    /// Updates primary parametric body measurements.
    SetBodyMeasurement { height_cm: f32, waist_cm: f32 },
    /// Updates skin complexion melanin and vascular flush.
    SetComplexion { melanin: f32, flush: f32 },
    /// Updates autonomic and respiratory physiology parameters.
    SetPhysiology {
        heart_rate_bpm: f32,
        adrenaline: f32,
        exertion_sweat: f32,
        blush_intensity: f32,
        respiration_bpm: f32,
    },
    /// Triggers strand-to-card hair atlas baking with the requested grid dimensions.
    BakeHairCards { atlas_cols: u32, atlas_rows: u32 },
}

/// Bridges real-time audio phoneme IDs and amplitudes into [`PersonaExpressionState::coarticulator`],
/// updating jaw/lip `raw_expressions` channels (`JawOpen`, `MouthFunnel`, `MouthPucker`, etc.)
/// and marking [`PersonaDirtyFlags::expression_dirty`] for dirty-only rig evaluation.
#[derive(Debug, Clone, PartialEq, Component, Default, Serialize, Deserialize)]
pub struct PersonaSpeechAudioBridge {
    /// Most recently applied phoneme ID (`0..=14` matching [`PhonemeToken`]).
    pub current_phoneme_id: u8,
    /// Most recently applied speech amplitude clamped to `[0.0, 1.0]`.
    pub current_amplitude: f32,
    /// Accumulated speech timeline clock in seconds.
    pub speech_time_s: f32,
}

impl PersonaSpeechAudioBridge {
    /// Maps a numeric phoneme ID (`0..=14`) to its [`PhonemeToken`], defaulting out-of-range IDs to `Sil`.
    #[must_use]
    pub const fn phoneme_from_id(phoneme_id: u8) -> PhonemeToken {
        match phoneme_id {
            1 => PhonemeToken::PP,
            2 => PhonemeToken::FF,
            3 => PhonemeToken::TH,
            4 => PhonemeToken::DD,
            5 => PhonemeToken::KK,
            6 => PhonemeToken::CH,
            7 => PhonemeToken::SS,
            8 => PhonemeToken::NN,
            9 => PhonemeToken::RR,
            10 => PhonemeToken::AA,
            11 => PhonemeToken::EE,
            12 => PhonemeToken::IH,
            13 => PhonemeToken::OH,
            14 => PhonemeToken::OU,
            _ => PhonemeToken::Sil,
        }
    }

    /// Feeds `(phoneme_id, amplitude, dt)` into `expr.coarticulator`, writes the resulting
    /// jaw and lip FACS channels into `expr.raw_expressions`, and sets `dirty.expression_dirty = true`.
    pub fn apply_phoneme(
        &mut self,
        phoneme_id: u8,
        amplitude: f32,
        dt: f32,
        expr: &mut PersonaExpressionState,
        dirty: &mut PersonaDirtyFlags,
    ) {
        let safe_dt = dt.max(0.0);
        let amp = amplitude.clamp(0.0, 1.0);
        self.current_phoneme_id = phoneme_id;
        self.current_amplitude = amp;
        self.speech_time_s += safe_dt;

        let token = Self::phoneme_from_id(phoneme_id);
        let span = safe_dt.max(0.04);
        let start = (self.speech_time_s - 0.5 * span).max(0.0);
        let timed = [TimedPhoneme::new(token, start, span, amp)];
        let facs = expr.coarticulator.step(safe_dt, self.speech_time_s, &timed);

        let jaw_start = FacsControl::JawForward.index();
        let mouth_end = FacsControl::MouthUpperUpRight.index();
        for (dst, &src) in expr.raw_expressions[jaw_start..=mouth_end]
            .iter_mut()
            .zip(&facs[jaw_start..=mouth_end])
        {
            *dst = src.clamp(0.0, 1.0);
        }
        let tongue_idx = FacsControl::TongueOut.index();
        expr.raw_expressions[tongue_idx] = facs[tongue_idx].clamp(0.0, 1.0);

        dirty.expression_dirty = true;
    }
}

/// Bevy 0.20 ECS system that evaluates only Persona entities whose `expression_dirty` flag is set,
/// writing the resulting [`PersonaRigOutput`] and clearing `expression_dirty`.
pub fn evaluate_dirty_personas_system(
    mut query: Query<(
        &mut PersonaDirtyFlags,
        &PersonaExpressionState,
        &mut PersonaRigOutput,
    )>,
) {
    let solver = PersonaRigSolver::default();
    for (mut dirty, expr, mut output) in &mut query {
        if !dirty.expression_dirty {
            continue;
        }
        *output = solver.evaluate(&expr.raw_expressions);
        dirty.expression_dirty = false;
    }
}

/// Advances all [`PersonaPhysiologyState`] components in `world` by `dt` seconds
/// and marks [`PersonaDirtyFlags::skin_dirty`] so skin optics update cleanly.
pub fn step_persona_physiology_world(world: &mut bevy_ecs::world::World, dt: f32) {
    if !dt.is_finite() || dt <= 0.0 {
        return;
    }
    let mut query = world.query::<(&mut PersonaPhysiologyState, Option<&mut PersonaDirtyFlags>)>();
    for (mut phys, dirty) in query.iter_mut(world) {
        phys.step(dt);
        if let Some(mut flags) = dirty {
            flags.skin_dirty = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::schedule::Schedule;
    use bevy_ecs::world::World;

    #[test]
    fn dirty_only_system_evaluates_dirty_and_skips_clean_entities() {
        let mut world = World::new();
        let mut schedule = Schedule::default();
        schedule.add_systems(evaluate_dirty_personas_system);

        let mut dirty_expr = PersonaExpressionState::default();
        dirty_expr.raw_expressions[0] = 0.75;
        dirty_expr.raw_expressions[12] = 0.5;

        let dirty_entity = world
            .spawn((
                PersonaDirtyFlags {
                    expression_dirty: true,
                    ..PersonaDirtyFlags::clean()
                },
                dirty_expr,
                PersonaRigOutput::default(),
            ))
            .id();

        let mut clean_expr = PersonaExpressionState::default();
        clean_expr.raw_expressions[0] = 1.0;

        let sentinel_output = PersonaRigOutput::default();
        let clean_entity = world
            .spawn((
                PersonaDirtyFlags::clean(),
                clean_expr,
                sentinel_output.clone(),
            ))
            .id();

        schedule.run(&mut world);

        let dirty_flags_after = world
            .get::<PersonaDirtyFlags>(dirty_entity)
            .expect("dirty entity should exist");
        assert!(
            !dirty_flags_after.expression_dirty,
            "expression_dirty must be cleared after evaluation"
        );

        let dirty_out_after = world
            .get::<PersonaRigOutput>(dirty_entity)
            .expect("dirty entity should have PersonaRigOutput");
        assert_ne!(
            *dirty_out_after,
            PersonaRigOutput::default(),
            "dirty entity rig output should be updated from non-zero expressions"
        );

        let clean_out_after = world
            .get::<PersonaRigOutput>(clean_entity)
            .expect("clean entity should have PersonaRigOutput");
        assert_eq!(
            *clean_out_after, sentinel_output,
            "clean entity must be skipped even with non-zero expressions"
        );
    }

    #[test]
    fn speech_bridge_drives_expression_channels_and_triggers_dirty_eval() {
        let mut world = World::new();
        let mut schedule = Schedule::default();
        schedule.add_systems(evaluate_dirty_personas_system);

        let entity = world
            .spawn((
                PersonaSpeechAudioBridge::default(),
                PersonaDirtyFlags::clean(),
                PersonaExpressionState::default(),
                PersonaRigOutput::default(),
            ))
            .id();

        // Drive an open-vowel phoneme (`AA` = 10) into the bridge.
        {
            let mut bridge_copy = world
                .get::<PersonaSpeechAudioBridge>(entity)
                .expect("bridge should exist")
                .clone();
            let mut expr = world
                .get::<PersonaExpressionState>(entity)
                .expect("expr should exist")
                .clone();
            let mut dirty = *world
                .get::<PersonaDirtyFlags>(entity)
                .expect("dirty flags should exist");

            bridge_copy.apply_phoneme(10, 0.85, 1.0 / 60.0, &mut expr, &mut dirty);
            *world.get_mut::<PersonaSpeechAudioBridge>(entity).unwrap() = bridge_copy;
            *world.get_mut::<PersonaExpressionState>(entity).unwrap() = expr;
            *world.get_mut::<PersonaDirtyFlags>(entity).unwrap() = dirty;
        }

        let expr_aa = world.get::<PersonaExpressionState>(entity).unwrap();
        assert!(
            expr_aa.raw_expressions[FacsControl::JawOpen.index()] > 0.3,
            "AA phoneme should drive JawOpen raw expression"
        );
        assert!(
            world
                .get::<PersonaDirtyFlags>(entity)
                .unwrap()
                .expression_dirty,
            "apply_phoneme must mark expression_dirty = true"
        );

        // Run dirty-only evaluation and verify output updates and dirty flag clears.
        schedule.run(&mut world);
        assert!(
            !world
                .get::<PersonaDirtyFlags>(entity)
                .unwrap()
                .expression_dirty,
            "evaluate_dirty_personas_system should clear expression_dirty"
        );
        assert_ne!(
            *world.get::<PersonaRigOutput>(entity).unwrap(),
            PersonaRigOutput::default(),
            "speech-driven dirty entity must produce non-default PersonaRigOutput"
        );

        // Drive a rounded-lip phoneme (`OU` = 14) and verify MouthPucker + MouthFunnel.
        {
            let mut bridge = world
                .get::<PersonaSpeechAudioBridge>(entity)
                .unwrap()
                .clone();
            let mut expr = world.get::<PersonaExpressionState>(entity).unwrap().clone();
            let mut dirty = *world.get::<PersonaDirtyFlags>(entity).unwrap();

            bridge.apply_phoneme(14, 0.9, 1.0 / 60.0, &mut expr, &mut dirty);
            *world.get_mut::<PersonaSpeechAudioBridge>(entity).unwrap() = bridge;
            *world.get_mut::<PersonaExpressionState>(entity).unwrap() = expr;
            *world.get_mut::<PersonaDirtyFlags>(entity).unwrap() = dirty;
        }

        let expr_ou = world.get::<PersonaExpressionState>(entity).unwrap();
        assert!(
            expr_ou.raw_expressions[FacsControl::MouthPucker.index()] > 0.4,
            "OU phoneme should drive MouthPucker raw expression"
        );
        assert!(
            expr_ou.raw_expressions[FacsControl::MouthFunnel.index()] > 0.2,
            "OU phoneme should drive MouthFunnel raw expression"
        );
    }

    #[test]
    fn physiology_state_steps_respiration_and_modulates_skin() {
        let mut world = World::new();
        let entity = world
            .spawn((
                PersonaPhysiologyState {
                    skin: PhysiologicalSkinState {
                        heart_rate_bpm: 132.0,
                        adrenaline: 0.6,
                        exertion_sweat: 0.7,
                        blush_intensity: 0.4,
                        ..PhysiologicalSkinState::default()
                    },
                    respiration_bpm: 30.0,
                    breath_phase_rad: 0.0,
                    breath_depth: 0.5,
                    time_s: 0.0,
                },
                PersonaDirtyFlags::clean(),
            ))
            .id();

        // Half a breath at 30 bpm (1s) reaches peak inhalation.
        for _ in 0..10 {
            step_persona_physiology_world(&mut world, 0.1);
        }

        let phys = world.get::<PersonaPhysiologyState>(entity).unwrap();
        assert!((phys.time_s - 1.0).abs() < 1e-4);
        assert!(
            phys.chest_expansion_01() > 0.7,
            "half-cycle at 30 bpm should be near peak chest expansion, got {}",
            phys.chest_expansion_01()
        );
        assert!(
            world.get::<PersonaDirtyFlags>(entity).unwrap().skin_dirty,
            "stepping physiology should mark skin_dirty"
        );

        let base = SkinComplexionParams::default();
        let modulated = phys.modulated_complexion(&base);
        assert!(modulated.sweat_amount > base.sweat_amount);
        assert!(modulated.hemoglobin_flush > base.hemoglobin_flush);
    }
}
