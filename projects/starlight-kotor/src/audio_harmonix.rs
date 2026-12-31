// SPDX-License-Identifier: MPL-2.0
//! Live `foreplay-audio` Harmonix 960-PPQ conductor & portal acoustic rooms integration
//! for **The Vibe** (*Project Starlight / TekkaJem*).
//!
//! Wires real engine primitives from `foreplay_audio::harmonix_gameplay_volumes` and
//! `foreplay_audio::imuse` directly into gameplay state:
//! - [`StarlightConcertConductor`]: 960-PPQ, 48 kHz multi-tempo / multi-meter
//!   [`HarmonixSongMap`] set-pieces, hardware-calibrated [`judge_rhythm_input`] routing into
//!   [`DualCombatController::register_encore_beat`], [`WaterGameplayState::emit_cymatic_calming_pulse`],
//!   progressive iMuse stem activation (`Bass -> Drums -> Keytar -> Guitar -> StarLightVocals`),
//!   and sample-accurate quantized stinger scheduling (`NextSixteenth`, `NextBeat`, `NextBar`).
//! - [`StarlightAcousticWorld`]: [`AcousticRoomVolume`] + [`AcousticPortalOpening`] +
//!   [`evaluate_listener_room_acoustics`] + [`AcousticRoomSmoother`] modeling five physically
//!   distinct galactic environments (The Platinum Dove, Ahto Pacific Ocean, Waldarian Oracle
//!   Dreadnought, LA Memorial Coliseum, and Waldaria Waterfall Cavity).

use bevy_math::{Quat, Vec3};
use foreplay_audio::encode_pcm_wav_i16;
use foreplay_audio::hardware_io::{AudioOutputBackend, AudioRingBuffer, CpalAudioDriver};
use foreplay_audio::harmonix_gameplay_volumes::{
    AcousticPortalOpening, AcousticRoomSmoother, AcousticRoomVolume, AcousticVolumeBounds,
    BarBeatTick, HARMONIX_PPQ, HarmonixError, HarmonixQuantization, HarmonixSongMap,
    ListenerRoomAcoustics, MAX_OPEN_LPF_HZ, MIN_ROOM_LPF_HZ, QuantizedStingerLaunch,
    RhythmHitJudgment, RhythmHitWindows, TempoChangeEvent, TimeSignatureEvent,
    evaluate_listener_room_acoustics, judge_rhythm_input, judge_rhythm_input_with_windows,
};
use foreplay_audio::imuse::{StemMixRule, StemRole};
use foreplay_rpg::kotor_modules::{DualCombatController, EncoreBeatReport};
use serde::{Deserialize, Serialize};
use std::f32::consts::{FRAC_PI_8, TAU};
use std::sync::Arc;
use std::time::Instant;

use crate::world_water::WaterGameplayState;

/// Canonical audio sample rate for all Starlight Harmonix concert transport timelines (48 kHz).
pub const STARLIGHT_AUDIO_SAMPLE_RATE: u32 = 48_000;

/// Canonical MIDI pulses per quarter note (960 PPQ, mirroring UE 5.9 Harmonix).
pub const STARLIGHT_HARMONIX_PPQ: u32 = HARMONIX_PPQ;

// ============================================================================
// 1. StarlightConcertConductor (Harmonix 960 PPQ + Rhythm Judge + iMuse Stems)
// ============================================================================

/// Authored multi-tempo concert & boss set-pieces across the galaxy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConcertSetPiece {
    /// Earth Coastal Pier benefit concert: 124 BPM -> 138 BPM linear ramp during Dobrai attack.
    CoastalPierBenefit,
    /// LA Memorial Coliseum anthem: 132 BPM 4/4 -> 7/8 breakdown bridge -> 140 BPM 4/4 finale.
    ColiseumAnthem,
    /// Waldaria canopy ritual: 108 BPM primal 6/8 percussion ramping to 116 BPM war-drum surge.
    WaldariaSasquatchDrums,
    /// Shattered Echo triple-arena climax: 146 BPM 4/4 -> 5/4 rift bridge ramp -> 154 BPM finale.
    ShatteredEchoFinale,
}

impl ConcertSetPiece {
    /// Stable identifier used in save snapshots and telemetry.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::CoastalPierBenefit => "coastal_pier_benefit",
            Self::ColiseumAnthem => "coliseum_anthem",
            Self::WaldariaSasquatchDrums => "waldaria_sasquatch_drums",
            Self::ShatteredEchoFinale => "shattered_echo_finale",
        }
    }

    /// Build the authored 960-PPQ, 48 kHz [`HarmonixSongMap`] for this set-piece.
    pub fn build_song_map(self) -> Result<HarmonixSongMap, HarmonixError> {
        match self {
            Self::CoastalPierBenefit => {
                // Bars 1..=8 (ticks 0..30_720): 124 BPM in 4/4 (3840 ticks/bar).
                // Bars 9..=12 (ticks 30_720..46_080): linear BPM ramp 124 -> 138 during Dobrai fighter raid.
                // Bar 13+ (tick 46_080+): holds 138 BPM for full counter-attack chorus.
                let mut map = HarmonixSongMap::new(
                    STARLIGHT_AUDIO_SAMPLE_RATE,
                    STARLIGHT_HARMONIX_PPQ,
                    124.0,
                    (4, 4),
                )?;
                let bar9_tick = map.bar_beat_tick_to_tick(BarBeatTick::new(9, 1, 0)).round() as u64;
                let bar13_tick =
                    map.bar_beat_tick_to_tick(BarBeatTick::new(13, 1, 0)).round() as u64;
                map.add_tempo_event(TempoChangeEvent::ramp(bar9_tick, 124.0, bar13_tick, 138.0))?;
                Ok(map)
            }
            Self::ColiseumAnthem => {
                // Bars 1..=8: 132 BPM in 4/4 (3840 ticks/bar -> bar 9 at tick 30_720).
                // Bars 9..=12: 132 BPM in 7/8 breakdown bridge (3360 ticks/bar -> bar 13 at tick 44_160).
                // Bar 13+: 140 BPM back in 4/4 for the 90,000-seat stadium finale chorus.
                let mut map = HarmonixSongMap::new(
                    STARLIGHT_AUDIO_SAMPLE_RATE,
                    STARLIGHT_HARMONIX_PPQ,
                    132.0,
                    (4, 4),
                )?;
                map.add_time_signature_at_bar(9, 7, 8)?;
                map.add_time_signature_at_bar(13, 4, 4)?;
                let bar13_tick =
                    map.bar_beat_tick_to_tick(BarBeatTick::new(13, 1, 0)).round() as u64;
                map.add_tempo_event(TempoChangeEvent::step(bar13_tick, 140.0))?;
                Ok(map)
            }
            Self::WaldariaSasquatchDrums => {
                // Primal 6/8 canopy percussion (6 eighth-note beats * 480 ticks = 2880 ticks/bar).
                // Bars 1..=8: 108 BPM steady signal drums.
                // Bars 9..=10: linear ramp 108 -> 116 BPM as Bramble's clan enters the fray.
                let mut map = HarmonixSongMap::new(
                    STARLIGHT_AUDIO_SAMPLE_RATE,
                    STARLIGHT_HARMONIX_PPQ,
                    108.0,
                    (6, 8),
                )?;
                let bar9_tick = map.bar_beat_tick_to_tick(BarBeatTick::new(9, 1, 0)).round() as u64;
                let bar11_tick =
                    map.bar_beat_tick_to_tick(BarBeatTick::new(11, 1, 0)).round() as u64;
                map.add_tempo_event(TempoChangeEvent::ramp(bar9_tick, 108.0, bar11_tick, 116.0))?;
                Ok(map)
            }
            Self::ShatteredEchoFinale => {
                // Triple-arena climax:
                // Bars 1..=8: 146 BPM in 4/4.
                // Bars 9..=12: 5/4 rift-phase bridge ramping 146 -> 154 BPM.
                // Bar 13+: 154 BPM 4/4 final chorus.
                let mut map = HarmonixSongMap::new(
                    STARLIGHT_AUDIO_SAMPLE_RATE,
                    STARLIGHT_HARMONIX_PPQ,
                    146.0,
                    (4, 4),
                )?;
                map.add_time_signature_at_bar(9, 5, 4)?;
                map.add_time_signature_at_bar(13, 4, 4)?;
                let bar9_tick = map.bar_beat_tick_to_tick(BarBeatTick::new(9, 1, 0)).round() as u64;
                let bar13_tick =
                    map.bar_beat_tick_to_tick(BarBeatTick::new(13, 1, 0)).round() as u64;
                map.add_tempo_event(TempoChangeEvent::ramp(bar9_tick, 146.0, bar13_tick, 154.0))?;
                Ok(map)
            }
        }
    }
}

/// Coarse gameplay grade distilled from [`RhythmHitJudgment`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RhythmHitGrade {
    Perfect,
    Great,
    Good,
    Miss,
}

impl RhythmHitGrade {
    /// Classify a Harmonix [`RhythmHitJudgment`] into a gameplay grade.
    #[must_use]
    pub const fn from_judgment(judgment: RhythmHitJudgment) -> Self {
        match judgment {
            RhythmHitJudgment::Perfect { .. } => Self::Perfect,
            RhythmHitJudgment::Great { .. } => Self::Great,
            RhythmHitJudgment::Good { .. } => Self::Good,
            RhythmHitJudgment::EarlyMiss { .. } | RhythmHitJudgment::LateMiss { .. } => Self::Miss,
        }
    }
}

/// Progressive iMuse-style vertical stem layers activated by Encore rhythm streaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StarlightStemLayer {
    Bass = 0,
    Drums = 1,
    Keytar = 2,
    Guitar = 3,
    StarLightVocals = 4,
}

impl StarlightStemLayer {
    /// Ordered progression of all five Starlight concert stem layers.
    pub const ALL: [Self; 5] = [
        Self::Bass,
        Self::Drums,
        Self::Keytar,
        Self::Guitar,
        Self::StarLightVocals,
    ];

    /// Corresponding `foreplay-audio::imuse::StemRole` for mixer binding.
    #[must_use]
    pub const fn imuse_role(self) -> StemRole {
        match self {
            Self::Bass => StemRole::ExploreStem,
            Self::Drums => StemRole::StealthPulseStem,
            Self::Keytar => StemRole::CombatPercussionStem,
            Self::Guitar => StemRole::BossChoirStem,
            Self::StarLightVocals => StemRole::Custom(1),
        }
    }

    /// Corresponding `foreplay-audio::imuse::StemMixRule` gain curve across intensity `0.0..=1.0`.
    #[must_use]
    pub const fn imuse_mix_rule(self) -> StemMixRule {
        match self {
            Self::Bass => StemMixRule::always_on(),
            Self::Drums => StemMixRule {
                fade_in_start: 0.10,
                full_on_intensity: 0.25,
                duck_start: None,
                duck_end: None,
                duck_min_gain: 1.0,
                base_gain: 1.0,
            },
            Self::Keytar => StemMixRule {
                fade_in_start: 0.35,
                full_on_intensity: 0.50,
                duck_start: None,
                duck_end: None,
                duck_min_gain: 1.0,
                base_gain: 1.0,
            },
            Self::Guitar => StemMixRule {
                fade_in_start: 0.60,
                full_on_intensity: 0.75,
                duck_start: None,
                duck_end: None,
                duck_min_gain: 1.0,
                base_gain: 1.0,
            },
            Self::StarLightVocals => StemMixRule {
                fade_in_start: 0.85,
                full_on_intensity: 1.00,
                duck_start: None,
                duck_end: None,
                duck_min_gain: 1.0,
                base_gain: 1.0,
            },
        }
    }
}

/// Live iMuse vertical stem activation state driven by rhythm accuracy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StemLayerMixState {
    /// Number of active stem layers in `1..=5` (`1` = Bass only, `5` = full Star Light vocals).
    active_count: u8,
    /// Consecutive `Great` hits buffered toward unlocking the next layer.
    great_progress: u8,
}

impl Default for StemLayerMixState {
    fn default() -> Self {
        Self::new()
    }
}

impl StemLayerMixState {
    /// Starts with the foundational `Bass` groove active.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            active_count: 1,
            great_progress: 0,
        }
    }

    /// Number of currently active stem layers (`1..=5`).
    #[must_use]
    pub const fn active_layer_count(&self) -> u8 {
        self.active_count
    }

    /// Slice of currently active [`StarlightStemLayer`]s in progression order.
    #[must_use]
    pub fn active_layers(&self) -> &'static [StarlightStemLayer] {
        &StarlightStemLayer::ALL[..usize::from(self.active_count.clamp(1, 5))]
    }

    /// Highest currently active stem layer.
    #[must_use]
    pub fn highest_active_layer(&self) -> StarlightStemLayer {
        StarlightStemLayer::ALL[usize::from(self.active_count.clamp(1, 5) - 1)]
    }

    /// Normalized iMuse intensity in `0.0..=1.0` fed into [`StemMixRule::evaluate_gain`].
    #[must_use]
    pub fn imuse_intensity(&self) -> f32 {
        f32::from(self.active_count.saturating_sub(1)) / 4.0
    }

    /// Evaluate linear target gain for `layer` using its real `foreplay-audio` [`StemMixRule`].
    #[must_use]
    pub fn gain_for_layer(&self, layer: StarlightStemLayer) -> f32 {
        layer.imuse_mix_rule().evaluate_gain(self.imuse_intensity())
    }

    /// Evaluate all five stem target gains `[Bass, Drums, Keytar, Guitar, StarLightVocals]`.
    #[must_use]
    pub fn all_layer_gains(&self) -> [f32; 5] {
        let intensity = self.imuse_intensity();
        [
            StarlightStemLayer::Bass
                .imuse_mix_rule()
                .evaluate_gain(intensity),
            StarlightStemLayer::Drums
                .imuse_mix_rule()
                .evaluate_gain(intensity),
            StarlightStemLayer::Keytar
                .imuse_mix_rule()
                .evaluate_gain(intensity),
            StarlightStemLayer::Guitar
                .imuse_mix_rule()
                .evaluate_gain(intensity),
            StarlightStemLayer::StarLightVocals
                .imuse_mix_rule()
                .evaluate_gain(intensity),
        ]
    }

    /// Apply a judged beat grade and return the newly unlocked stem layer, if any.
    pub fn apply_grade(&mut self, grade: RhythmHitGrade) -> Option<StarlightStemLayer> {
        let prev = self.active_count;
        match grade {
            RhythmHitGrade::Perfect => {
                self.great_progress = 0;
                self.active_count = (self.active_count + 1).min(5);
            }
            RhythmHitGrade::Great => {
                self.great_progress = self.great_progress.saturating_add(1);
                if self.great_progress >= 2 {
                    self.great_progress = 0;
                    self.active_count = (self.active_count + 1).min(5);
                }
            }
            RhythmHitGrade::Good => {
                // Sustains current groove without dropping active layers.
            }
            RhythmHitGrade::Miss => {
                self.great_progress = 0;
                self.active_count = self.active_count.saturating_sub(1).max(1);
            }
        }
        if self.active_count > prev {
            Some(StarlightStemLayer::ALL[usize::from(self.active_count - 1)])
        } else {
            None
        }
    }
}

/// Musical combat stingers quantized to the Harmonix conductor grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StarlightStingerKind {
    /// Fast Star-Blade combo flourish (`NextSixteenth`).
    StarBladeComboFlourish,
    /// Keytar synth parry spark (`NextEighth`).
    KeytarParrySpark,
    /// Good-Vibe harmonic chord accent (`NextBeat`).
    VibeChordAccent,
    /// Full Voltekka charge-beam climax release (`NextBar`).
    VoltekkaChargeRelease,
}

impl StarlightStingerKind {
    /// Default Harmonix grid quantization for this combat stinger.
    #[must_use]
    pub const fn default_quantization(self) -> HarmonixQuantization {
        match self {
            Self::StarBladeComboFlourish => HarmonixQuantization::NextSixteenth,
            Self::KeytarParrySpark => HarmonixQuantization::NextEighth,
            Self::VibeChordAccent => HarmonixQuantization::NextBeat,
            Self::VoltekkaChargeRelease => HarmonixQuantization::NextBar,
        }
    }
}

/// Scheduled sample-accurate combat stinger queued on [`StarlightConcertConductor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScheduledStarlightStinger {
    pub kind: StarlightStingerKind,
    pub launch: QuantizedStingerLaunch,
}

/// Complete telemetry receipt returned by [`StarlightConcertConductor::judge_and_dispatch_beat`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConcertBeatOutcome {
    pub judgment: RhythmHitJudgment,
    pub grade: RhythmHitGrade,
    pub encore_report: EncoreBeatReport,
    pub active_stems_before: u8,
    pub active_stems_after: u8,
    pub newly_unlocked_stem: Option<StarlightStemLayer>,
    pub cymatic_pulse_scale: Option<f32>,
    pub chart_bar_beat_tick: BarBeatTick,
}

/// Live Harmonix 960-PPQ musical conductor for Starlight concerts, duels, and Encore Showdowns.
#[derive(Clone, Debug, PartialEq)]
pub struct StarlightConcertConductor {
    set_piece: ConcertSetPiece,
    song_map: HarmonixSongMap,
    calibration_offset_ms: f64,
    hit_windows: RhythmHitWindows,
    current_sample: u64,
    stem_state: StemLayerMixState,
    scheduled_stingers: Vec<ScheduledStarlightStinger>,
}

impl StarlightConcertConductor {
    /// Construct a conductor for `set_piece` with hardware latency `calibration_offset_ms`.
    pub fn try_new(
        set_piece: ConcertSetPiece,
        calibration_offset_ms: f64,
    ) -> Result<Self, HarmonixError> {
        let song_map = set_piece.build_song_map()?;
        let cal = if calibration_offset_ms.is_finite() {
            calibration_offset_ms
        } else {
            0.0
        };
        Ok(Self {
            set_piece,
            song_map,
            calibration_offset_ms: cal,
            hit_windows: RhythmHitWindows::default(),
            current_sample: 0,
            stem_state: StemLayerMixState::new(),
            scheduled_stingers: Vec::new(),
        })
    }

    /// Earth Coastal Pier benefit concert (124 -> 138 BPM ramp during Dobrai fighter attack).
    pub fn coastal_pier_benefit(calibration_offset_ms: f64) -> Result<Self, HarmonixError> {
        Self::try_new(ConcertSetPiece::CoastalPierBenefit, calibration_offset_ms)
    }

    /// LA Memorial Coliseum anthem (132 BPM 4/4 -> 7/8 breakdown bridge -> 140 BPM 4/4 finale).
    pub fn coliseum_anthem(calibration_offset_ms: f64) -> Result<Self, HarmonixError> {
        Self::try_new(ConcertSetPiece::ColiseumAnthem, calibration_offset_ms)
    }

    /// Waldaria Sasquatch canopy drums (108 BPM primal 6/8 percussion).
    pub fn waldaria_sasquatch_drums(calibration_offset_ms: f64) -> Result<Self, HarmonixError> {
        Self::try_new(
            ConcertSetPiece::WaldariaSasquatchDrums,
            calibration_offset_ms,
        )
    }

    /// Shattered Echo triple-arena climax (146 BPM -> 5/4 rift ramp -> 154 BPM finale).
    pub fn shattered_echo_finale(calibration_offset_ms: f64) -> Result<Self, HarmonixError> {
        Self::try_new(ConcertSetPiece::ShatteredEchoFinale, calibration_offset_ms)
    }

    #[must_use]
    pub const fn set_piece(&self) -> ConcertSetPiece {
        self.set_piece
    }

    /// Direct read-only access to the underlying `foreplay-audio` [`HarmonixSongMap`].
    #[must_use]
    pub const fn song_map(&self) -> &HarmonixSongMap {
        &self.song_map
    }

    #[must_use]
    pub const fn calibration_offset_ms(&self) -> f64 {
        self.calibration_offset_ms
    }

    pub fn set_calibration_offset_ms(&mut self, offset_ms: f64) {
        if offset_ms.is_finite() {
            self.calibration_offset_ms = offset_ms;
        }
    }

    pub fn set_hit_windows(&mut self, windows: RhythmHitWindows) {
        self.hit_windows = windows;
    }

    #[must_use]
    pub const fn current_sample(&self) -> u64 {
        self.current_sample
    }

    pub fn seek_sample(&mut self, sample: u64) {
        self.current_sample = sample;
    }

    /// Seek transport directly to a 1-based [`BarBeatTick`] position.
    pub fn seek_bar_beat_tick(&mut self, pos: BarBeatTick) -> u64 {
        let sample = self.bar_beat_tick_to_sample(pos);
        self.current_sample = sample;
        sample
    }

    #[must_use]
    pub const fn stem_state(&self) -> &StemLayerMixState {
        &self.stem_state
    }

    #[must_use]
    pub fn pending_stingers(&self) -> &[ScheduledStarlightStinger] {
        &self.scheduled_stingers
    }

    /// Current 1-based musical [`BarBeatTick`] at `current_sample`.
    #[must_use]
    pub fn current_position(&self) -> BarBeatTick {
        self.song_map.sample_to_bar_beat_tick(self.current_sample)
    }

    /// Instantaneous tempo (BPM) at `current_sample`.
    #[must_use]
    pub fn current_bpm(&self) -> f64 {
        let micros = self.song_map.sample_to_micros(self.current_sample as f64);
        self.song_map.bpm_at_micros(micros)
    }

    /// Active time signature at `current_sample`.
    #[must_use]
    pub fn current_time_signature(&self) -> TimeSignatureEvent {
        let tick = self
            .song_map
            .sample_to_tick(self.current_sample as f64)
            .floor()
            .max(0.0) as u64;
        self.song_map.time_signature_at_tick(tick)
    }

    /// Sample-accurate conversion: audio sample -> [`BarBeatTick`].
    #[must_use]
    pub fn sample_to_bar_beat_tick(&self, sample: u64) -> BarBeatTick {
        self.song_map.sample_to_bar_beat_tick(sample)
    }

    /// Sample-accurate conversion: [`BarBeatTick`] -> earliest audio sample at or after `pos`.
    ///
    /// Uses ceiling quantization (`(sample - 1e-9).ceil()`) so non-integer samples-per-tick
    /// tempos (e.g. 124 BPM, 132 BPM, 146 BPM @ 48 kHz) never fire 1 MIDI tick early and
    /// round-trip losslessly through [`Self::sample_to_bar_beat_tick`].
    #[must_use]
    pub fn bar_beat_tick_to_sample(&self, pos: BarBeatTick) -> u64 {
        let tick = self.song_map.bar_beat_tick_to_tick(pos);
        let exact_sample = self.song_map.tick_to_sample(tick);
        if !exact_sample.is_finite() || exact_sample <= 0.0 {
            0
        } else {
            (exact_sample - 1e-9).ceil().max(0.0) as u64
        }
    }

    /// Judge a rhythm input with hardware latency calibration, routing results directly into:
    /// 1. [`DualCombatController::register_encore_beat`] (Encore combo & crowd hype),
    /// 2. [`WaterGameplayState::emit_cymatic_calming_pulse`] (stronger Harmonic Cymatics wave
    ///    damping on `Perfect`, especially during `CoastalPierBenefit`), and
    /// 3. Progressive iMuse stem layer activation (`Bass -> Drums -> Keytar -> Guitar -> StarLightVocals`).
    pub fn judge_and_dispatch_beat(
        &mut self,
        input_time_ms: f64,
        chart_note_ms: f64,
        combat: &mut DualCombatController,
        water: Option<(&mut WaterGameplayState, Vec3)>,
    ) -> ConcertBeatOutcome {
        let judgment = if self.hit_windows == RhythmHitWindows::default() {
            judge_rhythm_input(input_time_ms, chart_note_ms, self.calibration_offset_ms)
        } else {
            judge_rhythm_input_with_windows(
                input_time_ms,
                chart_note_ms,
                self.calibration_offset_ms,
                self.hit_windows,
            )
        };
        let grade = RhythmHitGrade::from_judgment(judgment);

        // Keep Harmonix as single authority for hit vs miss: DualCombatController uses a 110 ms
        // hit cutoff, so any Harmonix miss inside (100..=110] ms is projected outside 110 ms.
        let raw_err = judgment.offset_ms();
        let combat_err_ms = if judgment.is_hit() {
            raw_err as f32
        } else if !raw_err.is_finite() {
            250.0_f32
        } else if raw_err.abs() <= 110.0 {
            if raw_err < 0.0 { -115.0_f32 } else { 115.0_f32 }
        } else {
            raw_err as f32
        };
        let encore_report = combat.register_encore_beat(combat_err_ms);

        let active_stems_before = self.stem_state.active_layer_count();
        let newly_unlocked_stem = self.stem_state.apply_grade(grade);
        let active_stems_after = self.stem_state.active_layer_count();

        let cymatic_pulse_scale = match (grade, water) {
            (RhythmHitGrade::Perfect, Some((water_state, origin))) => {
                // Coastal Pier benefit concerts amplify Harmonic Cymatics resonance against Neptune surf.
                let scale = if self.set_piece == ConcertSetPiece::CoastalPierBenefit {
                    1.60
                } else {
                    1.35
                };
                water_state.emit_cymatic_calming_pulse(origin, scale);
                Some(scale)
            }
            (RhythmHitGrade::Great, Some((water_state, origin))) => {
                let scale = 1.00;
                water_state.emit_cymatic_calming_pulse(origin, scale);
                Some(scale)
            }
            (RhythmHitGrade::Good, Some((water_state, origin))) => {
                let scale = 0.65;
                water_state.emit_cymatic_calming_pulse(origin, scale);
                Some(scale)
            }
            (RhythmHitGrade::Miss, _) | (_, None) => None,
        };

        let chart_us = if chart_note_ms.is_finite() && chart_note_ms > 0.0 {
            chart_note_ms * 1_000.0
        } else {
            0.0
        };
        let chart_tick = self.song_map.micros_to_tick(chart_us);
        let chart_bar_beat_tick = self.song_map.tick_to_bar_beat_tick(chart_tick);

        ConcertBeatOutcome {
            judgment,
            grade,
            encore_report,
            active_stems_before,
            active_stems_after,
            newly_unlocked_stem,
            cymatic_pulse_scale,
            chart_bar_beat_tick,
        }
    }

    /// Schedule a combat stinger using its default grid quantization (`NextSixteenth`, `NextBeat`, `NextBar`).
    pub fn schedule_stinger(&mut self, kind: StarlightStingerKind) -> ScheduledStarlightStinger {
        self.schedule_stinger_quantized(kind, kind.default_quantization())
    }

    /// Schedule a combat stinger strictly after `current_sample` at an explicit [`HarmonixQuantization`].
    pub fn schedule_stinger_quantized(
        &mut self,
        kind: StarlightStingerKind,
        quantization: HarmonixQuantization,
    ) -> ScheduledStarlightStinger {
        let launch = self
            .song_map
            .plan_quantized_stinger_launch(self.current_sample, quantization);
        let entry = ScheduledStarlightStinger { kind, launch };
        self.scheduled_stingers.push(entry);
        self.scheduled_stingers
            .sort_by_key(|s| s.launch.target_sample);
        entry
    }

    /// Advance transport by `delta_samples` and drain all stingers whose launch sample was reached.
    pub fn advance_samples(&mut self, delta_samples: u64) -> Vec<ScheduledStarlightStinger> {
        self.current_sample = self.current_sample.saturating_add(delta_samples);
        let now = self.current_sample;
        let mut fired = Vec::new();
        self.scheduled_stingers.retain(|s| {
            if s.launch.target_sample <= now {
                fired.push(*s);
                false
            } else {
                true
            }
        });
        fired
    }

    /// Advance transport by `dt_secs` seconds (rounded to sample rate) and drain triggered stingers.
    pub fn advance_seconds(&mut self, dt_secs: f64) -> Vec<ScheduledStarlightStinger> {
        if !dt_secs.is_finite() || dt_secs <= 0.0 {
            return Vec::new();
        }
        let delta_samples = (dt_secs * f64::from(self.song_map.sample_rate())).round() as u64;
        self.advance_samples(delta_samples)
    }
}

// ============================================================================
// 2. StarlightAcousticWorld (AudioGameplayVolume Rooms + Portals + Smoother)
// ============================================================================

/// Stable room volume IDs across Starlight's five signature acoustic environments.
pub const ROOM_DOVE_MAIN_HOLD: u32 = 101;
pub const ROOM_DOVE_BOARDING_AIRLOCK: u32 = 102;
pub const ROOM_DOVE_ENGINE_ROOM: u32 = 103;

pub const ROOM_AHTO_OPEN_PLAZA: u32 = 201;
pub const ROOM_AHTO_DEEP_OCEAN: u32 = 202;
pub const ROOM_AHTO_ABYSSAL_TRENCH: u32 = 203;

pub const ROOM_ORACLE_GOLD_GALLERY: u32 = 301;
pub const ROOM_ORACLE_VACUUM_EXTERIOR: u32 = 302;

pub const ROOM_COLISEUM_OPEN_BOWL: u32 = 401;
pub const ROOM_COLISEUM_PERISTYLE_TUNNEL: u32 = 402;

pub const ROOM_WALDARIA_PLUNGE_GORGE: u32 = 501;
pub const ROOM_WALDARIA_WATERFALL_CAVITY: u32 = 502;

/// Stable acoustic portal IDs for live doorway, airlock, hull-breach, and water-curtain openings.
pub const PORTAL_DOVE_HOLD_TO_AIRLOCK: u32 = 1001;
pub const PORTAL_DOVE_AIRLOCK_TO_ENGINE: u32 = 1002;
pub const PORTAL_DOVE_AIRLOCK_EXTERIOR: u32 = 1003;
pub const PORTAL_ORACLE_HULL_BREACH: u32 = 3001;
pub const PORTAL_COLISEUM_TUNNEL_ARCH: u32 = 4001;
pub const PORTAL_WALDARIA_WATER_CURTAIN: u32 = 5001;

/// Baseline pressurized acoustics for the Waldarian Oracle Gold Observation Gallery.
const ORACLE_GALLERY_BASE_EXT_LPF_HZ: f32 = 1_350.0;
const ORACLE_GALLERY_BASE_INT_LPF_HZ: f32 = 2_800.0;
const ORACLE_GALLERY_BASE_EXT_GAIN: f32 = 0.22;
const ORACLE_GALLERY_BASE_INT_GAIN: f32 = 0.50;
const ORACLE_GALLERY_BASE_REVERB_WET: f32 = 0.68;
const ORACLE_GALLERY_BASE_RT60_SECS: f32 = 2.60;

/// Physically distinct galactic acoustic environment presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AcousticEnvironmentPreset {
    /// Warm carpeted Main Hold <-> Boarding Airlock (exterior portal) <-> reverberant Engine Room.
    PlatinumDove,
    /// Open-air oceanic plaza <-> muffled underwater LPF beneath `y < 0` <-> Abyssal Trench.
    AhtoPacificOcean,
    /// Metallic curved gold observation gallery <-> hard vacuum silence on hull breach.
    OracleDreadnought,
    /// Open-air 90,000-seat stadium long slap-back reverb + Peristyle Tunnel arch.
    LaMemorialColiseum,
    /// Booming wet-cave acoustic cover behind Waldaria's plunging waterfall curtain.
    WaldariaWaterfallCavity,
}

/// Live spatial acoustic world wrapping `foreplay-audio` [`AcousticRoomVolume`],
/// [`AcousticPortalOpening`], [`evaluate_listener_room_acoustics`], and [`AcousticRoomSmoother`].
#[derive(Clone, Debug, PartialEq)]
pub struct StarlightAcousticWorld {
    preset: AcousticEnvironmentPreset,
    rooms: Vec<AcousticRoomVolume>,
    portals: Vec<AcousticPortalOpening>,
    smoother: AcousticRoomSmoother,
    hull_breach_openness: f32,
}

impl StarlightAcousticWorld {
    /// Build a physically tuned acoustic world for `preset`.
    #[must_use]
    pub fn for_preset(preset: AcousticEnvironmentPreset) -> Self {
        match preset {
            AcousticEnvironmentPreset::PlatinumDove => Self::platinum_dove(),
            AcousticEnvironmentPreset::AhtoPacificOcean => Self::ahto_pacific_ocean(),
            AcousticEnvironmentPreset::OracleDreadnought => Self::oracle_dreadnought(),
            AcousticEnvironmentPreset::LaMemorialColiseum => Self::la_memorial_coliseum(),
            AcousticEnvironmentPreset::WaldariaWaterfallCavity => Self::waldaria_waterfall_cavity(),
        }
    }

    /// **The Platinum Dove**: coordinates match `platinum_dove_interior.rs` room layout.
    #[must_use]
    pub fn platinum_dove() -> Self {
        let mut main_hold = AcousticRoomVolume::new(
            ROOM_DOVE_MAIN_HOLD,
            "Platinum Dove Main Hold (Warm Carpet)",
            10,
            AcousticVolumeBounds::aabb(Vec3::new(-7.5, -1.0, -7.5), Vec3::new(7.5, 4.2, 7.5)),
        );
        main_hold.exterior_lpf_hz = 1_100.0;
        main_hold.interior_lpf_hz = 2_400.0;
        main_hold.exterior_gain = 0.25;
        main_hold.interior_gain = 0.45;
        main_hold.reverb_wet_mix = 0.22;
        main_hold.reverb_rt60_secs = 0.45;
        main_hold.transition_time_secs = 0.30;

        let mut boarding_airlock = AcousticRoomVolume::new(
            ROOM_DOVE_BOARDING_AIRLOCK,
            "Platinum Dove Boarding Airlock",
            12,
            AcousticVolumeBounds::aabb(Vec3::new(-9.5, -1.5, 7.5), Vec3::new(6.5, 4.0, 15.5)),
        );
        boarding_airlock.exterior_lpf_hz = 650.0;
        boarding_airlock.interior_lpf_hz = 1_400.0;
        boarding_airlock.exterior_gain = 0.14;
        boarding_airlock.interior_gain = 0.30;
        boarding_airlock.reverb_wet_mix = 0.58;
        boarding_airlock.reverb_rt60_secs = 1.15;
        boarding_airlock.transition_time_secs = 0.25;

        let mut engine_room = AcousticRoomVolume::new(
            ROOM_DOVE_ENGINE_ROOM,
            "Platinum Dove Hyperdrive Engine Room",
            15,
            AcousticVolumeBounds::aabb(Vec3::new(-6.5, -0.5, 15.5), Vec3::new(6.5, 4.4, 24.5)),
        );
        engine_room.exterior_lpf_hz = 480.0;
        engine_room.interior_lpf_hz = 950.0;
        engine_room.exterior_gain = 0.12;
        engine_room.interior_gain = 0.35;
        engine_room.reverb_wet_mix = 0.78;
        engine_room.reverb_rt60_secs = 2.35;
        engine_room.transition_time_secs = 0.30;

        let portals = vec![
            AcousticPortalOpening::new(
                PORTAL_DOVE_HOLD_TO_AIRLOCK,
                ROOM_DOVE_MAIN_HOLD,
                Some(ROOM_DOVE_BOARDING_AIRLOCK),
                Vec3::new(0.0, 1.4, 7.5),
                0.65,
            )
            .with_proximity_radius(3.5),
            AcousticPortalOpening::new(
                PORTAL_DOVE_AIRLOCK_TO_ENGINE,
                ROOM_DOVE_BOARDING_AIRLOCK,
                Some(ROOM_DOVE_ENGINE_ROOM),
                Vec3::new(0.0, 1.4, 15.5),
                0.45,
            )
            .with_proximity_radius(3.5),
            // Sealed during spaceflight (`0.0`); opens smoothly to `1.0` when boarding ramp lowers.
            AcousticPortalOpening::new(
                PORTAL_DOVE_AIRLOCK_EXTERIOR,
                ROOM_DOVE_BOARDING_AIRLOCK,
                None,
                Vec3::new(-9.5, 0.5, 11.5),
                0.0,
            ),
        ];

        Self {
            preset: AcousticEnvironmentPreset::PlatinumDove,
            rooms: vec![main_hold, boarding_airlock, engine_room],
            portals,
            smoother: AcousticRoomSmoother::new(),
            hull_breach_openness: 0.0,
        }
    }

    /// **Ahto Pacific Ocean**: open-air surface plaza vs muffled underwater LPF beneath `y < 0`.
    #[must_use]
    pub fn ahto_pacific_ocean() -> Self {
        // Priority 35 wins at y >= 0.0 (exact sea surface stays open-air); any y < 0.0 drops into Deep Ocean.
        let mut open_plaza = AcousticRoomVolume::new(
            ROOM_AHTO_OPEN_PLAZA,
            "Ahto Pacific Open Air Plaza",
            35,
            AcousticVolumeBounds::aabb(
                Vec3::new(-120.0, 0.0, -120.0),
                Vec3::new(120.0, 60.0, 120.0),
            ),
        );
        open_plaza.exterior_lpf_hz = 19_500.0;
        open_plaza.interior_lpf_hz = 18_500.0;
        open_plaza.exterior_gain = 0.98;
        open_plaza.interior_gain = 0.95;
        open_plaza.reverb_wet_mix = 0.14;
        open_plaza.reverb_rt60_secs = 0.55;
        open_plaza.transition_time_secs = 0.18;

        let mut deep_ocean = AcousticRoomVolume::new(
            ROOM_AHTO_DEEP_OCEAN,
            "Ahto Pacific Submerged Water Column",
            30,
            AcousticVolumeBounds::aabb(
                Vec3::new(-250.0, -150.0, -250.0),
                Vec3::new(250.0, 0.0, 250.0),
            ),
        );
        deep_ocean.exterior_lpf_hz = 320.0;
        deep_ocean.interior_lpf_hz = 420.0;
        deep_ocean.exterior_gain = 0.35;
        deep_ocean.interior_gain = 0.65;
        deep_ocean.reverb_wet_mix = 0.72;
        deep_ocean.reverb_rt60_secs = 1.95;
        deep_ocean.transition_time_secs = 0.14;

        let mut abyssal_trench = AcousticRoomVolume::new(
            ROOM_AHTO_ABYSSAL_TRENCH,
            "Ahto Pacific Abyssal Trench",
            40,
            AcousticVolumeBounds::aabb(
                Vec3::new(-250.0, -150.0, -250.0),
                Vec3::new(250.0, -25.0, 250.0),
            ),
        );
        abyssal_trench.exterior_lpf_hz = 180.0;
        abyssal_trench.interior_lpf_hz = 240.0;
        abyssal_trench.exterior_gain = 0.22;
        abyssal_trench.interior_gain = 0.50;
        abyssal_trench.reverb_wet_mix = 0.85;
        abyssal_trench.reverb_rt60_secs = 3.20;
        abyssal_trench.transition_time_secs = 0.22;

        Self {
            preset: AcousticEnvironmentPreset::AhtoPacificOcean,
            rooms: vec![open_plaza, deep_ocean, abyssal_trench],
            portals: Vec::new(),
            smoother: AcousticRoomSmoother::new(),
            hull_breach_openness: 0.0,
        }
    }

    /// **Waldarian Oracle Dreadnought**: rotated gold observation gallery <-> hard vacuum hull breach.
    #[must_use]
    pub fn oracle_dreadnought() -> Self {
        let mut gold_gallery = AcousticRoomVolume::new(
            ROOM_ORACLE_GOLD_GALLERY,
            "Oracle Dreadnought Curved Gold Observation Gallery",
            15,
            AcousticVolumeBounds::obb(
                Vec3::new(0.0, 3.0, 0.0),
                Vec3::new(14.0, 5.0, 18.0),
                Quat::from_rotation_y(FRAC_PI_8),
            ),
        );
        gold_gallery.exterior_lpf_hz = ORACLE_GALLERY_BASE_EXT_LPF_HZ;
        gold_gallery.interior_lpf_hz = ORACLE_GALLERY_BASE_INT_LPF_HZ;
        gold_gallery.exterior_gain = ORACLE_GALLERY_BASE_EXT_GAIN;
        gold_gallery.interior_gain = ORACLE_GALLERY_BASE_INT_GAIN;
        gold_gallery.reverb_wet_mix = ORACLE_GALLERY_BASE_REVERB_WET;
        gold_gallery.reverb_rt60_secs = ORACLE_GALLERY_BASE_RT60_SECS;
        gold_gallery.transition_time_secs = 0.18;

        let mut vacuum_zone = AcousticRoomVolume::new(
            ROOM_ORACLE_VACUUM_EXTERIOR,
            "Deep Space Vacuum Hull Breach",
            25,
            AcousticVolumeBounds::aabb(
                Vec3::new(-40.0, -20.0, -60.0),
                Vec3::new(40.0, 25.0, -20.0),
            ),
        );
        vacuum_zone.exterior_lpf_hz = MIN_ROOM_LPF_HZ;
        vacuum_zone.interior_lpf_hz = MIN_ROOM_LPF_HZ;
        vacuum_zone.exterior_gain = 0.0;
        vacuum_zone.interior_gain = 0.0;
        vacuum_zone.reverb_wet_mix = 0.0;
        vacuum_zone.reverb_rt60_secs = 0.05;
        vacuum_zone.transition_time_secs = 0.10;

        let portals = vec![AcousticPortalOpening::new(
            PORTAL_ORACLE_HULL_BREACH,
            ROOM_ORACLE_GOLD_GALLERY,
            Some(ROOM_ORACLE_VACUUM_EXTERIOR),
            Vec3::new(0.0, 3.0, -18.0),
            0.0,
        )];

        Self {
            preset: AcousticEnvironmentPreset::OracleDreadnought,
            rooms: vec![gold_gallery, vacuum_zone],
            portals,
            smoother: AcousticRoomSmoother::new(),
            hull_breach_openness: 0.0,
        }
    }

    /// **LA Memorial Coliseum**: open-air 90,000-seat stadium long slap-back reverb + Peristyle Tunnel.
    #[must_use]
    pub fn la_memorial_coliseum() -> Self {
        let mut bowl = AcousticRoomVolume::new(
            ROOM_COLISEUM_OPEN_BOWL,
            "LA Memorial Coliseum 90,000-Seat Bowl",
            10,
            AcousticVolumeBounds::aabb(
                Vec3::new(-110.0, 0.0, -140.0),
                Vec3::new(110.0, 55.0, 140.0),
            ),
        );
        bowl.exterior_lpf_hz = 16_500.0;
        bowl.interior_lpf_hz = 14_000.0;
        bowl.exterior_gain = 0.92;
        bowl.interior_gain = 0.88;
        bowl.reverb_wet_mix = 0.62;
        bowl.reverb_rt60_secs = 3.80;
        bowl.transition_time_secs = 0.45;

        let mut tunnel = AcousticRoomVolume::new(
            ROOM_COLISEUM_PERISTYLE_TUNNEL,
            "Coliseum Peristyle Press Tunnel",
            20,
            AcousticVolumeBounds::aabb(
                Vec3::new(-14.0, 0.0, 115.0),
                Vec3::new(14.0, 6.0, 140.0),
            ),
        );
        tunnel.exterior_lpf_hz = 950.0;
        tunnel.interior_lpf_hz = 1_300.0;
        tunnel.exterior_gain = 0.28;
        tunnel.interior_gain = 0.45;
        tunnel.reverb_wet_mix = 0.74;
        tunnel.reverb_rt60_secs = 2.10;
        tunnel.transition_time_secs = 0.30;

        let portals = vec![
            AcousticPortalOpening::new(
                PORTAL_COLISEUM_TUNNEL_ARCH,
                ROOM_COLISEUM_PERISTYLE_TUNNEL,
                Some(ROOM_COLISEUM_OPEN_BOWL),
                Vec3::new(0.0, 3.0, 115.0),
                0.85,
            )
            .with_proximity_radius(35.0),
        ];

        Self {
            preset: AcousticEnvironmentPreset::LaMemorialColiseum,
            rooms: vec![bowl, tunnel],
            portals,
            smoother: AcousticRoomSmoother::new(),
            hull_breach_openness: 0.0,
        }
    }

    /// **Waldaria Waterfall Cavity**: booming wet-cave acoustic cover behind plunging waterfall.
    #[must_use]
    pub fn waldaria_waterfall_cavity() -> Self {
        let mut gorge = AcousticRoomVolume::new(
            ROOM_WALDARIA_PLUNGE_GORGE,
            "Waldaria Plunge Pool Gorge",
            10,
            AcousticVolumeBounds::aabb(
                Vec3::new(4.0, -2.0, -64.0),
                Vec3::new(48.0, 24.0, -24.0),
            ),
        );
        gorge.exterior_lpf_hz = 14_500.0;
        gorge.interior_lpf_hz = 12_000.0;
        gorge.exterior_gain = 0.85;
        gorge.interior_gain = 0.80;
        gorge.reverb_wet_mix = 0.36;
        gorge.reverb_rt60_secs = 1.25;
        gorge.transition_time_secs = 0.28;

        let mut cavity = AcousticRoomVolume::new(
            ROOM_WALDARIA_WATERFALL_CAVITY,
            "Waldaria Waterfall Acoustic Cavity",
            25,
            AcousticVolumeBounds::aabb(
                Vec3::new(18.0, 0.0, -30.0),
                Vec3::new(34.0, 10.0, -18.0),
            ),
        );
        cavity.exterior_lpf_hz = 520.0;
        cavity.interior_lpf_hz = 680.0;
        cavity.exterior_gain = 0.30;
        cavity.interior_gain = 0.40;
        cavity.reverb_wet_mix = 0.86;
        cavity.reverb_rt60_secs = 2.95;
        cavity.transition_time_secs = 0.28;

        let portals = vec![AcousticPortalOpening::new(
            PORTAL_WALDARIA_WATER_CURTAIN,
            ROOM_WALDARIA_WATERFALL_CAVITY,
            Some(ROOM_WALDARIA_PLUNGE_GORGE),
            Vec3::new(26.0, 3.5, -30.0),
            0.20,
        )];

        Self {
            preset: AcousticEnvironmentPreset::WaldariaWaterfallCavity,
            rooms: vec![gorge, cavity],
            portals,
            smoother: AcousticRoomSmoother::new(),
            hull_breach_openness: 0.0,
        }
    }

    #[must_use]
    pub const fn preset(&self) -> AcousticEnvironmentPreset {
        self.preset
    }

    #[must_use]
    pub fn rooms(&self) -> &[AcousticRoomVolume] {
        &self.rooms
    }

    #[must_use]
    pub fn portals(&self) -> &[AcousticPortalOpening] {
        &self.portals
    }

    #[must_use]
    pub fn room_name(&self, room_id: u32) -> Option<&str> {
        self.rooms
            .iter()
            .find(|r| r.volume_id == room_id)
            .map(|r| r.name.as_str())
    }

    /// Current hull-breach depressurization fraction (`0.0` sealed .. `1.0` hard vacuum).
    #[must_use]
    pub const fn hull_breach_openness(&self) -> f32 {
        self.hull_breach_openness
    }

    /// Set a specific acoustic portal's openness (`0.0` sealed .. `1.0` wide open).
    pub fn set_portal_openness(&mut self, portal_id: u32, openness: f32) -> bool {
        let clamped = if openness.is_finite() {
            openness.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if let Some(portal) = self.portals.iter_mut().find(|p| p.portal_id == portal_id) {
            portal.openness = clamped;
            return true;
        }
        false
    }

    /// Convenience helper for opening/closing the Platinum Dove exterior boarding airlock portal.
    pub fn set_platinum_dove_airlock_openness(&mut self, openness: f32) -> bool {
        self.set_portal_openness(PORTAL_DOVE_AIRLOCK_EXTERIOR, openness)
    }

    /// Trigger or seal a Waldarian Oracle Dreadnought hull breach (`0.0` pressurized .. `1.0` vacuum).
    ///
    /// Opens [`PORTAL_ORACLE_HULL_BREACH`] and depressurizes the curved gold observation gallery's
    /// acoustic medium proportionally so [`evaluate_listener_room_acoustics`] converges cleanly
    /// toward hard vacuum silence (`gain -> 0.0`, `reverb -> 0.0`, `lpf -> MIN_ROOM_LPF_HZ`).
    pub fn set_oracle_hull_breach(&mut self, breach_openness: f32) -> bool {
        let breach = if breach_openness.is_finite() {
            breach_openness.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if !self.set_portal_openness(PORTAL_ORACLE_HULL_BREACH, breach) {
            return false;
        }
        self.hull_breach_openness = breach;
        let air_density = 1.0 - breach;
        if let Some(gallery) = self
            .rooms
            .iter_mut()
            .find(|r| r.volume_id == ROOM_ORACLE_GOLD_GALLERY)
        {
            gallery.exterior_lpf_hz = MIN_ROOM_LPF_HZ
                * (ORACLE_GALLERY_BASE_EXT_LPF_HZ / MIN_ROOM_LPF_HZ).powf(air_density);
            gallery.interior_lpf_hz = MIN_ROOM_LPF_HZ
                * (ORACLE_GALLERY_BASE_INT_LPF_HZ / MIN_ROOM_LPF_HZ).powf(air_density);
            gallery.exterior_gain = ORACLE_GALLERY_BASE_EXT_GAIN * air_density;
            gallery.interior_gain = ORACLE_GALLERY_BASE_INT_GAIN * air_density;
            gallery.reverb_wet_mix = ORACLE_GALLERY_BASE_REVERB_WET * air_density;
            gallery.reverb_rt60_secs = 0.05 + (ORACLE_GALLERY_BASE_RT60_SECS - 0.05) * air_density;
        }
        true
    }

    /// Evaluate instantaneous listener acoustics via real `foreplay-audio`
    /// [`evaluate_listener_room_acoustics`].
    #[must_use]
    pub fn evaluate(&self, listener_pos: Vec3) -> ListenerRoomAcoustics {
        evaluate_listener_room_acoustics(listener_pos, &self.rooms, &self.portals)
    }

    /// Evaluate temporally smoothed listener acoustics over delta time `dt_secs`.
    pub fn evaluate_smoothed(&mut self, listener_pos: Vec3, dt_secs: f32) -> ListenerRoomAcoustics {
        self.smoother
            .update(listener_pos, &self.rooms, &self.portals, dt_secs)
    }

    /// Reset internal acoustic smoother state (e.g., on instant scene teleport).
    pub fn reset_smoother(&mut self) {
        self.smoother = AcousticRoomSmoother::new();
    }

    /// Returns `true` when `acoustics` represents unobstructed open air (`20 kHz` ceiling).
    #[must_use]
    pub fn is_open_air(acoustics: ListenerRoomAcoustics) -> bool {
        acoustics.active_room_id.is_none()
            && (acoustics.exterior_lpf_hz - MAX_OPEN_LPF_HZ).abs() < 1e-2
    }
}

// ============================================================================
// 3. StarlightAudioEngine (Live 48 kHz CPAL Polyphonic Synth + Portal LPF + SFX)
// ============================================================================

/// Real-time synthesized Starlight combat & traversal sound effects mixed into the 48 kHz stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StarlightSfxKind {
    /// Rising plasma resonance charge sweep before firing Voltekka.
    VoltekkaCharge,
    /// Full Voltekka plasma beam discharge (sub drop + broadband plasma roar).
    VoltekkaDischarge,
    /// Sisko/Syndicate twin-bolt blaster shot chirp.
    SiskoBlasterShot,
    /// Harmonic Good-Vibe resonance crystal chime triad.
    VibeResonanceChime,
    /// Coastal pier wood/water footstep splash transient.
    FootstepSplash,
}

impl StarlightSfxKind {
    #[must_use]
    pub const fn duration_samples(self) -> u32 {
        match self {
            Self::VoltekkaCharge => 24_000,    // 500 ms
            Self::VoltekkaDischarge => 28_800, // 600 ms
            Self::SiskoBlasterShot => 7_200,   // 150 ms
            Self::VibeResonanceChime => 19_200, // 400 ms
            Self::FootstepSplash => 5_760,     // 120 ms
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ActiveSfxVoice {
    kind: StarlightSfxKind,
    elapsed_samples: u32,
    duration_samples: u32,
    phase: f32,
    pan: f32,
    gain: f32,
}

/// Measured DSP block latency telemetry for 480-frame (10 ms @ 48 kHz) real-time callbacks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioCallbackBenchReport {
    pub blocks: usize,
    pub frames_per_block: usize,
    pub total_frames: usize,
    pub avg_block_us: f64,
    pub max_block_us: f64,
    pub budget_us: f64,
    pub rms_left: f32,
    pub rms_right: f32,
}

/// Live 48 kHz stereo Harmonix polyphonic synthesizer + resonant portal LPF + SFX mixer
/// wired directly into `foreplay_audio::hardware_io::{CpalAudioDriver, AudioRingBuffer}`.
#[derive(Debug)]
pub struct StarlightAudioEngine {
    conductor: StarlightConcertConductor,
    acoustic_world: StarlightAcousticWorld,
    driver: CpalAudioDriver,
    /// 5 Harmonix stem gains: `[Lead Synth, Bassline, Percussion, Vibe Choir Pad, Combat Drive]`.
    stem_gains: [f32; 5],
    /// Portal low-pass filter cutoff frequency in Hz (`20.0..=20_000.0`).
    lpf_cutoff_hz: f32,
    /// Gentle 1-pole resonant feedback amount (`0.0..=0.65`).
    lpf_resonance: f32,
    /// Reverb wet mix from [`StarlightAcousticWorld`] (`0.0..=1.0`).
    reverb_wet_mix: f32,
    /// Stereo 2-stage cascaded 1-pole resonant LPF memory `[L, R]`.
    lpf_stage1: [f32; 2],
    lpf_stage2: [f32; 2],
    /// Compact stereo feedback comb buffer for room reverb shimmer (zero steady-state allocs).
    reverb_buf_l: Vec<f32>,
    reverb_buf_r: Vec<f32>,
    reverb_idx: usize,
    /// Polyphonic oscillator phase accumulators (radians).
    bass_phase: f32,
    lead_phase_l: f32,
    lead_phase_r: f32,
    pad_phases: [f32; 3],
    drive_phase: f32,
    kick_phase: f32,
    noise_state: u32,
    /// Active one-shot SFX burst voices.
    sfx_voices: Vec<ActiveSfxVoice>,
    /// Master output gain (`0.0..=1.5`).
    master_gain: f32,
}

impl StarlightAudioEngine {
    /// Standard 10 ms DSP callback block size at 48 kHz (480 stereo frames).
    pub const CALLBACK_BLOCK_FRAMES: usize = 480;

    /// Initializes a headless virtual 48 kHz audio engine (`AudioOutputBackend::HeadlessVirtual`)
    /// ideal for deterministic tests, CI, and offline WAV export.
    pub fn new_virtual(
        set_piece: ConcertSetPiece,
        preset: AcousticEnvironmentPreset,
    ) -> Result<Self, HarmonixError> {
        let driver = CpalAudioDriver::new_virtual(STARLIGHT_AUDIO_SAMPLE_RATE);
        Self::with_driver(set_piece, preset, driver)
    }

    /// Attempts to start the OS hardware CPAL audio stream, falling back cleanly to
    /// `AudioOutputBackend::HeadlessVirtual` when no audio device is present.
    pub fn try_start_hardware(
        set_piece: ConcertSetPiece,
        preset: AcousticEnvironmentPreset,
    ) -> Result<Self, HarmonixError> {
        let driver = CpalAudioDriver::try_start_default_output(STARLIGHT_AUDIO_SAMPLE_RATE);
        Self::with_driver(set_piece, preset, driver)
    }

    fn with_driver(
        set_piece: ConcertSetPiece,
        preset: AcousticEnvironmentPreset,
        driver: CpalAudioDriver,
    ) -> Result<Self, HarmonixError> {
        let conductor = StarlightConcertConductor::try_new(set_piece, 0.0)?;
        let acoustic_world = StarlightAcousticWorld::for_preset(preset);
        Ok(Self {
            conductor,
            acoustic_world,
            driver,
            // Default balanced 5-stem synthwave mix: Lead, Bass, Percussion, Choir Pad, Combat Drive.
            stem_gains: [0.85, 0.90, 0.80, 0.65, 0.55],
            lpf_cutoff_hz: 18_000.0,
            lpf_resonance: 0.22,
            reverb_wet_mix: 0.18,
            lpf_stage1: [0.0; 2],
            lpf_stage2: [0.0; 2],
            reverb_buf_l: vec![0.0; 1_487], // ~31 ms prime comb length @ 48 kHz
            reverb_buf_r: vec![0.0; 1_777], // ~37 ms stereo-decorrelated comb length
            reverb_idx: 0,
            bass_phase: 0.0,
            lead_phase_l: 0.0,
            lead_phase_r: 0.0,
            pad_phases: [0.0; 3],
            drive_phase: 0.0,
            kick_phase: 0.0,
            noise_state: 0x57A2_4800,
            sfx_voices: Vec::with_capacity(16),
            master_gain: 0.72,
        })
    }

    #[must_use]
    pub fn backend(&self) -> AudioOutputBackend {
        self.driver.backend()
    }

    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.driver.sample_rate()
    }

    #[must_use]
    pub fn ring_buffer(&self) -> &Arc<AudioRingBuffer> {
        self.driver.ring_buffer()
    }

    #[must_use]
    pub const fn driver(&self) -> &CpalAudioDriver {
        &self.driver
    }

    #[must_use]
    pub const fn conductor(&self) -> &StarlightConcertConductor {
        &self.conductor
    }

    pub fn conductor_mut(&mut self) -> &mut StarlightConcertConductor {
        &mut self.conductor
    }

    #[must_use]
    pub const fn acoustic_world(&self) -> &StarlightAcousticWorld {
        &self.acoustic_world
    }

    pub fn acoustic_world_mut(&mut self) -> &mut StarlightAcousticWorld {
        &mut self.acoustic_world
    }

    /// Sets the 5 Harmonix stem gains: `[Lead Synth, Bassline, Percussion, Vibe Choir Pad, Combat Drive]`.
    pub fn set_stem_gains(&mut self, gains: [f32; 5]) {
        for (dst, g) in self.stem_gains.iter_mut().zip(gains) {
            *dst = if g.is_finite() { g.clamp(0.0, 2.0) } else { 0.0 };
        }
    }

    /// Synchronizes stem gains directly from [`StarlightConcertConductor::stem_state`] plus `combat_drive`.
    pub fn sync_stems_from_conductor(&mut self, combat_drive: f32) {
        let layer_gains = self.conductor.stem_state().all_layer_gains();
        // layer_gains = [Bass, Drums, Keytar, Guitar, StarLightVocals]
        let drive = if combat_drive.is_finite() {
            combat_drive.clamp(0.0, 1.5)
        } else {
            0.0
        };
        self.stem_gains = [
            0.35 + 0.65 * layer_gains[2], // Lead Synth (Keytar)
            0.45 + 0.55 * layer_gains[0], // Bassline
            0.30 + 0.70 * layer_gains[1], // Percussion (Drums)
            0.25 + 0.75 * layer_gains[3], // Vibe Choir Pad (Guitar/Choir)
            (0.20 + 0.55 * layer_gains[4] + 0.45 * drive).min(1.5), // Combat Drive
        ];
    }

    /// Explicitly sets the resonant portal LPF cutoff frequency in Hz (`20..=20_000`).
    pub fn set_lpf_cutoff_hz(&mut self, cutoff_hz: f32) {
        if cutoff_hz.is_finite() {
            self.lpf_cutoff_hz = cutoff_hz.clamp(20.0, MAX_OPEN_LPF_HZ);
        }
    }

    #[must_use]
    pub const fn lpf_cutoff_hz(&self) -> f32 {
        self.lpf_cutoff_hz
    }

    /// Evaluates [`StarlightAcousticWorld`] at `listener_pos` and updates portal LPF cutoff & reverb wet mix.
    pub fn update_listener_acoustics(
        &mut self,
        listener_pos: Vec3,
        dt_secs: f32,
    ) -> ListenerRoomAcoustics {
        let acoustics = self.acoustic_world.evaluate_smoothed(listener_pos, dt_secs);
        self.set_lpf_cutoff_hz(acoustics.exterior_lpf_hz);
        self.reverb_wet_mix = acoustics.reverb_wet_mix.clamp(0.0, 0.92);
        acoustics
    }

    /// Triggers a real-time synthesized SFX burst mixed into the stereo output (`pan` in `-1.0..=1.0`).
    pub fn trigger_sfx(&mut self, kind: StarlightSfxKind, pan: f32, gain: f32) {
        let clean_pan = if pan.is_finite() { pan.clamp(-1.0, 1.0) } else { 0.0 };
        let clean_gain = if gain.is_finite() { gain.clamp(0.0, 2.0) } else { 0.5 };
        if self.sfx_voices.len() >= 16 {
            self.sfx_voices.remove(0);
        }
        self.sfx_voices.push(ActiveSfxVoice {
            kind,
            elapsed_samples: 0,
            duration_samples: kind.duration_samples(),
            phase: 0.0,
            pan: clean_pan,
            gain: clean_gain,
        });
    }

    #[inline]
    fn next_white_noise(&mut self) -> f32 {
        // Fast deterministic xorshift32 white noise in [-1.0, 1.0].
        let mut x = self.noise_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.noise_state = x;
        ((x as f32) / (u32::MAX as f32)) * 2.0 - 1.0
    }

    /// Synthesizes `num_frames` live 48 kHz stereo PCM frames driven by the 960-PPQ conductor,
    /// applies the resonant portal LPF + room reverb, mixes active SFX bursts, advances the
    /// conductor sample clock, and pushes frames into [`CpalAudioDriver`] / [`AudioRingBuffer`].
    pub fn render_block(&mut self, num_frames: usize) -> Vec<[f32; 2]> {
        let sr = self.driver.sample_rate().max(8_000) as f32;
        let dt = 1.0 / sr;
        let mut out = Vec::with_capacity(num_frames);

        // Compute 1-pole LPF smoothing coefficient alpha = dt / (RC + dt) with RC = 1 / (2*pi*fc).
        let fc = self.lpf_cutoff_hz.clamp(20.0, sr * 0.45);
        let rc = 1.0 / (TAU * fc);
        let alpha = (dt / (rc + dt)).clamp(0.0005, 0.995);
        let res = self.lpf_resonance.clamp(0.0, 0.65);

        // 4-bar minor/heroic synthwave chord progression (A minor -> F major -> C major -> G major).
        const BASS_ROOTS_HZ: [f32; 4] = [110.0, 87.307, 130.813, 97.999];
        const LEAD_ARP_RATIOS: [f32; 8] = [2.0, 2.5, 3.0, 4.0, 3.0, 2.5, 3.5, 4.0];
        const PAD_CHORD_RATIOS: [[f32; 3]; 4] = [
            [2.0, 2.3784, 2.9966], // A3-C4-E4
            [2.0, 2.5198, 2.9966], // F3-A3-C4
            [2.0, 2.5198, 2.9966], // C4-E4-G4
            [2.0, 2.5198, 2.9966], // G3-B3-D4
        ];

        let base_sample = self.conductor.current_sample();
        let bpm = self.conductor.current_bpm() as f32;
        let samples_per_beat = (sr * 60.0 / bpm.max(40.0)).max(1.0);
        let samples_per_sixteenth = samples_per_beat * 0.25;
        let bar_beat = self.conductor.sample_to_bar_beat_tick(base_sample);
        let bar_idx = ((bar_beat.bar.saturating_sub(1)) as usize) % 4;
        let root_hz = BASS_ROOTS_HZ[bar_idx];
        let pad_ratios = PAD_CHORD_RATIOS[bar_idx];
        let [g_lead, g_bass, g_perc, g_pad, g_drive] = self.stem_gains;

        let rev_len_l = self.reverb_buf_l.len();
        let rev_len_r = self.reverb_buf_r.len();

        for i in 0..num_frames {
            let sample_pos = (base_sample + i as u64) as f32;
            let beat_pos = sample_pos / samples_per_beat;
            let beat_frac = beat_pos.fract();
            let beat_in_bar = (beat_pos.floor() as u32) % 4;
            let step16 = ((sample_pos / samples_per_sixteenth).floor() as usize) % 8;
            let step16_frac = (sample_pos / samples_per_sixteenth).fract();

            // 1. Bassline stem (punchy sub sine + octave sawtooth gated by 8th-note groove).
            let bass_env = (1.0 - step16_frac * 0.55).max(0.25);
            self.bass_phase = (self.bass_phase + TAU * root_hz * dt) % TAU;
            let bass_saw = (self.bass_phase / std::f32::consts::PI) - 1.0;
            let bass = (self.bass_phase.sin() * 0.70 + bass_saw * 0.30) * bass_env * g_bass * 0.30;

            // 2. Lead Synth / Keytar arpeggio (bright stereo-detuned saw/triangle).
            let lead_hz = root_hz * LEAD_ARP_RATIOS[step16];
            self.lead_phase_l = (self.lead_phase_l + TAU * lead_hz * dt) % TAU;
            self.lead_phase_r = (self.lead_phase_r + TAU * (lead_hz * 1.0045) * dt) % TAU;
            let lead_env = (-step16_frac * 4.5).exp();
            let lead_saw_l = (self.lead_phase_l / std::f32::consts::PI) - 1.0;
            let lead_saw_r = (self.lead_phase_r / std::f32::consts::PI) - 1.0;
            let lead_l = (lead_saw_l * 0.55 + self.lead_phase_l.sin() * 0.45) * lead_env * g_lead * 0.24;
            let lead_r = (lead_saw_r * 0.55 + self.lead_phase_r.sin() * 0.45) * lead_env * g_lead * 0.24;

            // 3. Percussion stem (960-PPQ synced kick, snare noise burst, crisp 16th hi-hat).
            let noise = self.next_white_noise();
            let kick_env = if beat_in_bar == 0 || beat_in_bar == 2 {
                (-beat_frac * 18.0).exp()
            } else {
                0.0
            };
            let kick_freq = 48.0 + 130.0 * (-beat_frac * 28.0).exp();
            self.kick_phase = (self.kick_phase + TAU * kick_freq * dt) % TAU;
            let kick = self.kick_phase.sin() * kick_env * 0.45;
            let snare_env = if beat_in_bar == 1 || beat_in_bar == 3 {
                (-beat_frac * 16.0).exp()
            } else {
                0.0
            };
            let snare = noise * snare_env * 0.30;
            let hat = noise * (-step16_frac * 32.0).exp() * 0.16;
            let perc = (kick + snare + hat) * g_perc;

            // 4. Vibe Choir Pad (detuned stereo triad).
            let mut pad_l = 0.0_f32;
            let mut pad_r = 0.0_f32;
            for (v, &ratio) in pad_ratios.iter().enumerate() {
                let hz = root_hz * ratio;
                self.pad_phases[v] = (self.pad_phases[v] + TAU * hz * dt) % TAU;
                let s = self.pad_phases[v].sin();
                let c = (self.pad_phases[v] * 2.0 + 0.4 * (v as f32)).sin() * 0.25;
                if v % 2 == 0 {
                    pad_l += (s + c) * 0.35;
                    pad_r += (s * 0.85 - c) * 0.35;
                } else {
                    pad_l += (s * 0.85 - c) * 0.35;
                    pad_r += (s + c) * 0.35;
                }
            }
            pad_l *= g_pad * 0.20;
            pad_r *= g_pad * 0.20;

            // 5. Combat Drive / StarLight harmonic shimmer (high-energy rich upper harmonics!).
            let drive_hz = root_hz * 4.0;
            self.drive_phase = (self.drive_phase + TAU * drive_hz * dt) % TAU;
            let drive_sig = ((self.drive_phase.sin() * 2.4).tanh()
                + (self.drive_phase * 3.0).sin() * 0.45)
                * g_drive
                * 0.16;

            // Mix active one-shot SFX bursts.
            let mut sfx_l = 0.0_f32;
            let mut sfx_r = 0.0_f32;
            for voice in &mut self.sfx_voices {
                if voice.elapsed_samples < voice.duration_samples {
                    let progress = (voice.elapsed_samples as f32) / (voice.duration_samples as f32);
                    let sfx_sample = match voice.kind {
                        StarlightSfxKind::VoltekkaCharge => {
                            let hz = 180.0 + 1_320.0 * progress * progress;
                            voice.phase = (voice.phase + TAU * hz * dt) % TAU;
                            (voice.phase.sin() * 0.65 + (voice.phase * 2.0).sin() * 0.35)
                                * (0.25 + 0.75 * progress)
                        }
                        StarlightSfxKind::VoltekkaDischarge => {
                            let hz = 160.0 * (1.0 - 0.65 * progress);
                            voice.phase = (voice.phase + TAU * hz * dt) % TAU;
                            let env = (1.0 - progress).powf(1.5);
                            (voice.phase.sin() * 0.55 + noise * 0.60) * env
                        }
                        StarlightSfxKind::SiskoBlasterShot => {
                            let hz = 1_850.0 * (-progress * 3.4).exp() + 210.0;
                            voice.phase = (voice.phase + TAU * hz * dt) % TAU;
                            let env = (1.0 - progress).powf(1.8);
                            (voice.phase.sin() * 1.8).tanh() * env
                        }
                        StarlightSfxKind::VibeResonanceChime => {
                            let hz = 880.0;
                            voice.phase = (voice.phase + TAU * hz * dt) % TAU;
                            let env = (-progress * 4.2).exp();
                            (voice.phase.sin()
                                + (voice.phase * 1.2599).sin() * 0.7
                                + (voice.phase * 1.4983).sin() * 0.5)
                                * 0.38
                                * env
                        }
                        StarlightSfxKind::FootstepSplash => {
                            let env = (-progress * 9.0).exp();
                            let thump = (progress * TAU * 7.0).sin() * 0.4;
                            (noise * 0.65 + thump) * env
                        }
                    } * voice.gain
                        * 0.42;
                    let pan_l = ((1.0 - voice.pan) * 0.5).clamp(0.0, 1.0);
                    let pan_r = ((1.0 + voice.pan) * 0.5).clamp(0.0, 1.0);
                    sfx_l += sfx_sample * pan_l;
                    sfx_r += sfx_sample * pan_r;
                    voice.elapsed_samples += 1;
                }
            }

            let raw_l = (bass + lead_l + perc + pad_l + drive_sig + sfx_l) * self.master_gain;
            let raw_r = (bass + lead_r + perc + pad_r + drive_sig + sfx_r) * self.master_gain;

            // Real 1-pole resonant low-pass filter (cascaded 2-stage for crisp bulkhead muffling).
            let fb_l = (self.lpf_stage1[0] - self.lpf_stage2[0]) * res;
            self.lpf_stage1[0] += alpha * ((raw_l + fb_l) - self.lpf_stage1[0]);
            self.lpf_stage2[0] += alpha * (self.lpf_stage1[0] - self.lpf_stage2[0]);

            let fb_r = (self.lpf_stage1[1] - self.lpf_stage2[1]) * res;
            self.lpf_stage1[1] += alpha * ((raw_r + fb_r) - self.lpf_stage1[1]);
            self.lpf_stage2[1] += alpha * (self.lpf_stage1[1] - self.lpf_stage2[1]);

            let filt_l = self.lpf_stage2[0];
            let filt_r = self.lpf_stage2[1];

            // Lightweight stereo room comb reverb scaled by AcousticWorld wet mix.
            let idx_l = self.reverb_idx % rev_len_l;
            let idx_r = self.reverb_idx % rev_len_r;
            let delayed_l = self.reverb_buf_l[idx_l];
            let delayed_r = self.reverb_buf_r[idx_r];
            self.reverb_buf_l[idx_l] = (filt_l + delayed_r * 0.42).clamp(-1.5, 1.5);
            self.reverb_buf_r[idx_r] = (filt_r + delayed_l * 0.42).clamp(-1.5, 1.5);
            self.reverb_idx = self.reverb_idx.wrapping_add(1);

            let wet = self.reverb_wet_mix;
            let dry = 1.0 - wet * 0.45;
            let final_l = (filt_l * dry + delayed_l * wet).tanh();
            let final_r = (filt_r * dry + delayed_r * wet).tanh();

            out.push([final_l, final_r]);
        }

        // Prune finished SFX voices cleanly.
        self.sfx_voices
            .retain(|v| v.elapsed_samples < v.duration_samples);

        // Advance Harmonix 960-PPQ conductor sample clock and push stereo PCM to CPAL ringbuffer.
        let _fired_stingers = self.conductor.advance_samples(num_frames as u64);
        let _pushed = self.driver.push_frames(&out);
        out
    }

    /// Renders `seconds` of live 48 kHz stereo PCM audio and encodes a RIFF/WAVE 16-bit clip
    /// via `foreplay_audio::encode_pcm_wav_i16`.
    pub fn render_wav_clip(&mut self, seconds: f32) -> Vec<u8> {
        let clamped_secs = if seconds.is_finite() {
            seconds.clamp(0.01, 30.0)
        } else {
            0.25
        };
        let total_frames = (clamped_secs * (self.driver.sample_rate() as f32)).round() as usize;
        let mut all_frames = Vec::with_capacity(total_frames);
        let mut remaining = total_frames;
        while remaining > 0 {
            let chunk = remaining.min(Self::CALLBACK_BLOCK_FRAMES);
            let block = self.render_block(chunk);
            if self.driver.is_virtual() {
                let _ = self.driver.pump_virtual(chunk);
            }
            all_frames.extend_from_slice(&block);
            remaining -= chunk;
        }
        encode_pcm_wav_i16(&all_frames, self.driver.sample_rate())
    }

    /// Benchmarks `blocks` real-time 480-frame (10 ms @ 48 kHz) DSP callbacks and returns
    /// average/max callback latency in microseconds alongside stereo RMS levels.
    pub fn bench_audio_callback_us(&mut self, blocks: usize) -> AudioCallbackBenchReport {
        let blocks = blocks.max(1);
        let mut total_us = 0.0_f64;
        let mut max_us = 0.0_f64;
        let mut sum_sq_l = 0.0_f64;
        let mut sum_sq_r = 0.0_f64;
        let mut total_frames = 0_usize;

        for _ in 0..blocks {
            let t0 = Instant::now();
            let frames = self.render_block(Self::CALLBACK_BLOCK_FRAMES);
            let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
            if self.driver.is_virtual() {
                let _ = self.driver.pump_virtual(Self::CALLBACK_BLOCK_FRAMES);
            }
            total_us += elapsed_us;
            if elapsed_us > max_us {
                max_us = elapsed_us;
            }
            for [l, r] in frames {
                sum_sq_l += f64::from(l) * f64::from(l);
                sum_sq_r += f64::from(r) * f64::from(r);
                total_frames += 1;
            }
        }

        let inv_n = 1.0 / (total_frames.max(1) as f64);
        AudioCallbackBenchReport {
            blocks,
            frames_per_block: Self::CALLBACK_BLOCK_FRAMES,
            total_frames,
            avg_block_us: total_us / (blocks as f64),
            max_block_us: max_us,
            budget_us: 10_000.0,
            rms_left: (sum_sq_l * inv_n).sqrt() as f32,
            rms_right: (sum_sq_r * inv_n).sqrt() as f32,
        }
    }
}

/// Computes stereo `(rms_left, rms_right)` and high-frequency spectral brightness proxy
/// (mean absolute first-difference `|x[n] - x[n-1]|`) for an interleaved stereo PCM buffer.
#[must_use]
pub fn analyze_stereo_pcm(frames: &[[f32; 2]]) -> (f32, f32, f32) {
    if frames.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut sq_l = 0.0_f64;
    let mut sq_r = 0.0_f64;
    let mut hf_diff = 0.0_f64;
    for (idx, &[l, r]) in frames.iter().enumerate() {
        sq_l += f64::from(l) * f64::from(l);
        sq_r += f64::from(r) * f64::from(r);
        if idx > 0 {
            let [pl, pr] = frames[idx - 1];
            hf_diff += f64::from((l - pl).abs() + (r - pr).abs()) * 0.5;
        }
    }
    let n = frames.len() as f64;
    let rms_l = (sq_l / n).sqrt() as f32;
    let rms_r = (sq_r / n).sqrt() as f32;
    let hf_brightness = (hf_diff / (frames.len().saturating_sub(1).max(1) as f64)) as f32;
    (rms_l, rms_r, hf_brightness)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::combat::build_dual_combat;
    use foreplay_rpg::kotor_modules::CombatPlayMode;

    #[test]
    fn song_maps_roundtrip_sample_tick_bar_beat_across_tempo_ramps_and_4_4_to_7_8_meter_shifts() {
        // 1. Coastal Pier Benefit: 124 BPM -> 138 BPM linear ramp across bars 9..13
        let pier = StarlightConcertConductor::coastal_pier_benefit(0.0).unwrap();
        let pier_map = pier.song_map();
        assert_eq!(pier_map.sample_rate(), 48_000);
        assert_eq!(pier_map.ppq(), 960);

        let bar9_tick = pier_map.bar_beat_tick_to_tick(BarBeatTick::new(9, 1, 0));
        let bar11_tick = pier_map.bar_beat_tick_to_tick(BarBeatTick::new(11, 1, 0));
        let bar13_tick = pier_map.bar_beat_tick_to_tick(BarBeatTick::new(13, 1, 0));
        assert!((pier_map.bpm_at_tick(0.0) - 124.0).abs() < 1e-9);
        assert!((pier_map.bpm_at_tick(bar9_tick) - 124.0).abs() < 1e-9);
        assert!((pier_map.bpm_at_tick(bar11_tick) - 131.0).abs() < 1e-9);
        assert!((pier_map.bpm_at_tick(bar13_tick) - 138.0).abs() < 1e-9);
        assert!((pier_map.bpm_at_tick(bar13_tick + 3840.0) - 138.0).abs() < 1e-9);

        for pos in [
            BarBeatTick::new(1, 1, 0),
            BarBeatTick::new(9, 3, 480),
            BarBeatTick::new(11, 2, 240),
            BarBeatTick::new(14, 4, 720),
        ] {
            let tick = pier_map.bar_beat_tick_to_tick(pos);
            let sample_f = pier_map.tick_to_sample(tick);
            let tick_back = pier_map.sample_to_tick(sample_f);
            assert!(
                (tick_back - tick).abs() < 1e-6,
                "coastal pier tick roundtrip mismatch at {pos:?}: {tick} vs {tick_back}"
            );
            let sample_u = pier.bar_beat_tick_to_sample(pos);
            assert_eq!(pier.sample_to_bar_beat_tick(sample_u), pos);
        }

        // 2. Coliseum Anthem: 132 BPM 4/4 -> Bar 9 7/8 breakdown -> Bar 13 140 BPM 4/4 finale
        let coliseum = StarlightConcertConductor::coliseum_anthem(0.0).unwrap();
        let col_map = coliseum.song_map();

        // Bar 9 starts at 8 * 3840 = 30_720 ticks; 4 bars of 7/8 = 4 * 3360 = 13_440 ticks -> Bar 13 = 44_160.
        assert_eq!(
            col_map.bar_beat_tick_to_tick(BarBeatTick::new(9, 1, 0)),
            30_720.0
        );
        assert_eq!(
            col_map.bar_beat_tick_to_tick(BarBeatTick::new(13, 1, 0)),
            44_160.0
        );
        let sig_bar9 = col_map.time_signature_at_tick(30_720);
        assert_eq!((sig_bar9.numerator, sig_bar9.denominator), (7, 8));
        let sig_bar13 = col_map.time_signature_at_tick(44_160);
        assert_eq!((sig_bar13.numerator, sig_bar13.denominator), (4, 4));
        assert!((col_map.bpm_at_tick(30_720.0) - 132.0).abs() < 1e-9);
        assert!((col_map.bpm_at_tick(44_160.0) - 140.0).abs() < 1e-9);

        for pos in [
            BarBeatTick::new(4, 2, 480),
            BarBeatTick::new(9, 7, 240),  // 7th eighth-note beat inside 7/8 breakdown
            BarBeatTick::new(11, 5, 120), // mid 7/8 breakdown
            BarBeatTick::new(13, 1, 0),   // 140 BPM 4/4 finale downbeat
            BarBeatTick::new(15, 3, 600), // finale chorus
        ] {
            let tick = col_map.bar_beat_tick_to_tick(pos);
            let sample_u = coliseum.bar_beat_tick_to_sample(pos);
            assert_eq!(
                coliseum.sample_to_bar_beat_tick(sample_u),
                pos,
                "coliseum roundtrip failed at {pos:?}"
            );
            let sample_f = col_map.tick_to_sample(tick);
            assert!((col_map.sample_to_tick(sample_f) - tick).abs() < 1e-6);
        }

        // 3. Waldaria Sasquatch Drums (6/8 @ 108 -> 116 BPM) & Shattered Echo Finale (146 -> 154 BPM, 5/4 bridge)
        let waldaria = StarlightConcertConductor::waldaria_sasquatch_drums(0.0).unwrap();
        assert_eq!(
            (
                waldaria.song_map().time_signature_at_tick(0).numerator,
                waldaria.song_map().time_signature_at_tick(0).denominator
            ),
            (6, 8)
        );
        let w_pos = BarBeatTick::new(9, 6, 240);
        assert_eq!(
            waldaria.sample_to_bar_beat_tick(waldaria.bar_beat_tick_to_sample(w_pos)),
            w_pos
        );

        let echo = StarlightConcertConductor::shattered_echo_finale(0.0).unwrap();
        let e_pos = BarBeatTick::new(10, 5, 480); // 5th beat in 5/4 rift bridge
        assert_eq!(
            echo.sample_to_bar_beat_tick(echo.bar_beat_tick_to_sample(e_pos)),
            e_pos
        );
        assert!(echo.song_map().bpm_at_tick(echo.song_map().bar_beat_tick_to_tick(e_pos)) > 146.0);
    }

    #[test]
    fn perfect_beat_upgrades_encore_combo_activates_stems_and_damps_coastal_pier_waves() {
        // +35 ms hardware audio/display calibration offset
        let mut conductor = StarlightConcertConductor::coastal_pier_benefit(35.0).unwrap();
        let mut combat = build_dual_combat(77, CombatPlayMode::EncoreShowdown);
        let mut water = WaterGameplayState::new();
        let pier_stage = Vec3::new(0.0, 3.0, -14.0);

        assert_eq!(conductor.stem_state().active_layer_count(), 1);
        assert_eq!(
            conductor.stem_state().active_layers(),
            &[StarlightStemLayer::Bass]
        );
        assert!((water.wave_energy_scale_at(pier_stage) - 1.0).abs() < 1e-6);

        // Input at 1038 ms with +35 ms calibration against 1000 ms chart note => +3 ms Perfect!
        let hit1 = conductor.judge_and_dispatch_beat(
            1_038.0,
            1_000.0,
            &mut combat,
            Some((&mut water, pier_stage)),
        );
        assert_eq!(hit1.grade, RhythmHitGrade::Perfect);
        assert!(hit1.judgment.is_hit());
        assert!(hit1.encore_report.perfect);
        assert_eq!(hit1.encore_report.combo, 1);
        assert_eq!(combat.encore_combo, 1);
        assert_eq!(hit1.active_stems_before, 1);
        assert_eq!(hit1.active_stems_after, 2);
        assert_eq!(hit1.newly_unlocked_stem, Some(StarlightStemLayer::Drums));
        assert!(hit1.cymatic_pulse_scale.unwrap() > 1.5);

        // Neptune wave energy on Coastal Pier is heavily damped by the Perfect cymatic pulse!
        let damped_after_perfect = water.wave_energy_scale_at(pier_stage);
        assert!(
            damped_after_perfect < 0.15,
            "expected strong Coastal Pier cymatic damping (< 0.15), got {damped_after_perfect}"
        );

        // Compare against a Great beat on a fresh water state: Perfect pulse must damp strictly more!
        let mut water_great = WaterGameplayState::new();
        let mut combat_great = build_dual_combat(77, CombatPlayMode::EncoreShowdown);
        let mut conductor_great = StarlightConcertConductor::coastal_pier_benefit(0.0).unwrap();
        let great_hit = conductor_great.judge_and_dispatch_beat(
            1_040.0,
            1_000.0,
            &mut combat_great,
            Some((&mut water_great, pier_stage)),
        );
        assert_eq!(great_hit.grade, RhythmHitGrade::Great);
        assert!(
            damped_after_perfect < water_great.wave_energy_scale_at(pier_stage),
            "Perfect beat must emit stronger cymatic wave damping than Great"
        );

        // Three more Perfect beats unlock Keytar -> Guitar -> StarLightVocals!
        let expected_unlocks = [
            StarlightStemLayer::Keytar,
            StarlightStemLayer::Guitar,
            StarlightStemLayer::StarLightVocals,
        ];
        for (i, expected_layer) in expected_unlocks.into_iter().enumerate() {
            let note_ms = 2_000.0 + (i as f64) * 500.0;
            let outcome = conductor.judge_and_dispatch_beat(
                note_ms + 35.0,
                note_ms,
                &mut combat,
                Some((&mut water, pier_stage)),
            );
            assert_eq!(outcome.grade, RhythmHitGrade::Perfect);
            assert_eq!(outcome.newly_unlocked_stem, Some(expected_layer));
        }

        assert_eq!(conductor.stem_state().active_layer_count(), 5);
        assert_eq!(
            conductor.stem_state().all_layer_gains(),
            [1.0, 1.0, 1.0, 1.0, 1.0]
        );
        assert_eq!(combat.encore_combo, 4);

        // A Miss inside (100..110] ms (e.g. +105 ms) resets Encore combo and drops 1 stem layer.
        let miss = conductor.judge_and_dispatch_beat(
            4_140.0, // 4140 - 35 - 4000 = +105 ms (Harmonix LateMiss)
            4_000.0,
            &mut combat,
            Some((&mut water, pier_stage)),
        );
        assert_eq!(miss.grade, RhythmHitGrade::Miss);
        assert!(!miss.judgment.is_hit());
        assert_eq!(combat.encore_combo, 0);
        assert_eq!(miss.active_stems_after, 4);
        assert_eq!(miss.cymatic_pulse_scale, None);
    }

    #[test]
    fn quantized_stinger_scheduling_aligns_star_blade_and_voltekka_across_meter_shift() {
        let mut conductor = StarlightConcertConductor::coliseum_anthem(0.0).unwrap();
        // Seek right onto Bar 9 downbeat (the 7/8 breakdown bridge @ 132 BPM).
        let bar9_sample = conductor.seek_bar_beat_tick(BarBeatTick::new(9, 1, 0));

        let flourish = conductor.schedule_stinger(StarlightStingerKind::StarBladeComboFlourish);
        let accent = conductor.schedule_stinger(StarlightStingerKind::VibeChordAccent);
        let voltekka = conductor.schedule_stinger(StarlightStingerKind::VoltekkaChargeRelease);

        assert_eq!(
            flourish.launch.quantization,
            HarmonixQuantization::NextSixteenth
        );
        assert_eq!(accent.launch.quantization, HarmonixQuantization::NextBeat);
        assert_eq!(voltekka.launch.quantization, HarmonixQuantization::NextBar);

        assert!(flourish.launch.target_sample > bar9_sample);
        assert!(accent.launch.target_sample > flourish.launch.target_sample);
        assert!(voltekka.launch.target_sample > accent.launch.target_sample);
        assert_eq!(voltekka.launch.target_bar_beat_tick, BarBeatTick::new(10, 1, 0));

        // Advancing exactly to `accent.target_sample` fires flourish & accent, leaving voltekka queued.
        let delta = accent.launch.target_sample - bar9_sample;
        let fired_mid = conductor.advance_samples(delta);
        assert_eq!(fired_mid.len(), 2);
        assert_eq!(fired_mid[0].kind, StarlightStingerKind::StarBladeComboFlourish);
        assert_eq!(fired_mid[1].kind, StarlightStingerKind::VibeChordAccent);
        assert_eq!(conductor.pending_stingers().len(), 1);

        // Advancing to Bar 10 downbeat releases the Voltekka charge stinger!
        let rem = voltekka.launch.target_sample - conductor.current_sample();
        let fired_bar = conductor.advance_samples(rem);
        assert_eq!(fired_bar.len(), 1);
        assert_eq!(fired_bar[0].kind, StarlightStingerKind::VoltekkaChargeRelease);
        assert!(conductor.pending_stingers().is_empty());
    }

    #[test]
    fn platinum_dove_airlock_portal_smoothly_shifts_lpf_and_reverb_wet_mix() {
        let mut dove = StarlightAcousticWorld::platinum_dove();
        let hold_pos = Vec3::new(0.0, 1.5, 0.0);
        let airlock_pos = Vec3::new(-2.0, 1.5, 11.5);
        let engine_pos = Vec3::new(0.0, 1.5, 20.0);

        // Verify distinct room signatures: warm carpeted Main Hold vs reverberant Engine Room.
        let hold = dove.evaluate(hold_pos);
        let engine = dove.evaluate(engine_pos);
        assert_eq!(hold.active_room_id, Some(ROOM_DOVE_MAIN_HOLD));
        assert_eq!(engine.active_room_id, Some(ROOM_DOVE_ENGINE_ROOM));
        assert!(
            engine.reverb_wet_mix > hold.reverb_wet_mix + 0.35,
            "Engine Room ({}) must be far more reverberant than carpeted Main Hold ({})",
            engine.reverb_wet_mix,
            hold.reverb_wet_mix
        );

        // Closed exterior airlock portal (openness = 0.0)
        assert!(dove.set_platinum_dove_airlock_openness(0.0));
        let closed = dove.evaluate(airlock_pos);
        assert_eq!(closed.active_room_id, Some(ROOM_DOVE_BOARDING_AIRLOCK));

        // Half-open and wide-open exterior airlock portal
        assert!(dove.set_platinum_dove_airlock_openness(0.5));
        let half_open = dove.evaluate(airlock_pos);

        assert!(dove.set_platinum_dove_airlock_openness(1.0));
        let open = dove.evaluate(airlock_pos);

        assert!(
            open.exterior_lpf_hz > half_open.exterior_lpf_hz
                && half_open.exterior_lpf_hz > closed.exterior_lpf_hz,
            "LPF must increase monotonically as airlock opens: closed={}, half={}, open={}",
            closed.exterior_lpf_hz,
            half_open.exterior_lpf_hz,
            open.exterior_lpf_hz
        );
        assert!(
            open.reverb_wet_mix < closed.reverb_wet_mix,
            "Opening exterior airlock must vent indoor reverb: closed={}, open={}",
            closed.reverb_wet_mix,
            open.reverb_wet_mix
        );

        // Verify temporal smoother transitions smoothly without step discontinuities
        dove.reset_smoother();
        assert!(dove.set_platinum_dove_airlock_openness(0.0));
        let s0 = dove.evaluate_smoothed(airlock_pos, 1.0 / 60.0);
        assert!(dove.set_platinum_dove_airlock_openness(1.0));
        let s1 = dove.evaluate_smoothed(airlock_pos, 0.15);
        let s2 = dove.evaluate_smoothed(airlock_pos, 0.50);
        assert!(s1.exterior_lpf_hz > s0.exterior_lpf_hz);
        assert!(s2.exterior_lpf_hz > s1.exterior_lpf_hz);
        assert!(s2.reverb_wet_mix < s0.reverb_wet_mix);
    }

    #[test]
    fn ahto_pacific_diving_underwater_sharply_muffles_high_frequencies() {
        let ahto = StarlightAcousticWorld::ahto_pacific_ocean();

        let surface = ahto.evaluate(Vec3::new(0.0, 2.0, 0.0));
        let exact_waterline = ahto.evaluate(Vec3::new(0.0, 0.0, 0.0));
        let submerged = ahto.evaluate(Vec3::new(0.0, -3.5, 0.0));
        let abyssal = ahto.evaluate(Vec3::new(0.0, -40.0, 0.0));

        assert_eq!(surface.active_room_id, Some(ROOM_AHTO_OPEN_PLAZA));
        assert_eq!(exact_waterline.active_room_id, Some(ROOM_AHTO_OPEN_PLAZA));
        assert_eq!(submerged.active_room_id, Some(ROOM_AHTO_DEEP_OCEAN));
        assert_eq!(abyssal.active_room_id, Some(ROOM_AHTO_ABYSSAL_TRENCH));

        assert!(
            submerged.exterior_lpf_hz < surface.exterior_lpf_hz * 0.05,
            "Underwater LPF ({} Hz) must sharply muffle surface LPF ({} Hz)",
            submerged.exterior_lpf_hz,
            surface.exterior_lpf_hz
        );
        assert!(abyssal.exterior_lpf_hz < submerged.exterior_lpf_hz);
        assert!(submerged.reverb_wet_mix > surface.reverb_wet_mix);
    }

    #[test]
    fn oracle_dreadnought_coliseum_and_waldaria_waterfall_cavity_acoustics() {
        // 1. Waldarian Oracle Dreadnought: curved metallic gold gallery -> vacuum silence on hull breach
        let mut oracle = StarlightAcousticWorld::oracle_dreadnought();
        let gallery_pos = Vec3::new(0.0, 3.0, 0.0);
        let pressurized = oracle.evaluate(gallery_pos);
        assert_eq!(pressurized.active_room_id, Some(ROOM_ORACLE_GOLD_GALLERY));
        assert!(pressurized.reverb_wet_mix > 0.55);
        assert!(pressurized.exterior_lpf_hz > 1_000.0);

        assert!(oracle.set_oracle_hull_breach(1.0));
        let breached = oracle.evaluate(gallery_pos);
        assert!(breached.exterior_gain < 1e-4);
        assert!(breached.reverb_wet_mix < 1e-4);
        assert!((breached.exterior_lpf_hz - MIN_ROOM_LPF_HZ).abs() < 1e-3);

        // 2. LA Memorial Coliseum: long stadium slap-back RT60 > 3.0s
        let coliseum = StarlightAcousticWorld::la_memorial_coliseum();
        let center_field = coliseum.evaluate(Vec3::new(0.0, 2.0, 0.0));
        let tunnel = coliseum.evaluate(Vec3::new(0.0, 2.0, 125.0));
        assert_eq!(center_field.active_room_id, Some(ROOM_COLISEUM_OPEN_BOWL));
        assert_eq!(tunnel.active_room_id, Some(ROOM_COLISEUM_PERISTYLE_TUNNEL));
        assert!(center_field.reverb_rt60_secs >= 3.5);
        assert!(center_field.exterior_lpf_hz > 15_000.0);
        assert!(tunnel.exterior_lpf_hz > 5_000.0); // open tunnel arch couples crowd roar from the bowl

        // 3. Waldaria Waterfall Cavity: booming low-passed wet-cave acoustic cover behind falls
        let mut waldaria = StarlightAcousticWorld::waldaria_waterfall_cavity();
        let gorge = waldaria.evaluate(Vec3::new(26.0, 3.0, -45.0));
        let behind_falls = waldaria.evaluate(Vec3::new(26.0, 3.0, -22.0));
        assert_eq!(gorge.active_room_id, Some(ROOM_WALDARIA_PLUNGE_GORGE));
        assert_eq!(
            behind_falls.active_room_id,
            Some(ROOM_WALDARIA_WATERFALL_CAVITY)
        );
        assert!(behind_falls.exterior_lpf_hz < gorge.exterior_lpf_hz * 0.25);
        assert!(behind_falls.reverb_wet_mix > gorge.reverb_wet_mix + 0.35);
        assert!(behind_falls.reverb_rt60_secs > 2.5);

        // Parting the waterfall curtain increases exterior LPF bleed into the cavity
        assert!(waldaria.set_portal_openness(PORTAL_WALDARIA_WATER_CURTAIN, 0.85));
        let parted = waldaria.evaluate(Vec3::new(26.0, 3.0, -22.0));
        assert!(parted.exterior_lpf_hz > behind_falls.exterior_lpf_hz * 3.0);
    }

    #[test]
    fn stem_progression_rules_nan_safety_and_platinum_dove_hatch_proximity() {
        // Verify all 5 iMuse StemRoles are distinct
        let mut roles: Vec<StemRole> = StarlightStemLayer::ALL
            .iter()
            .map(|l| l.imuse_role())
            .collect();
        roles.sort();
        roles.dedup();
        assert_eq!(roles.len(), 5);

        // Non-finite calibration / input safety + Great x2 & Good sustain behavior
        let mut conductor = StarlightConcertConductor::coastal_pier_benefit(f64::NAN).unwrap();
        assert_eq!(conductor.calibration_offset_ms(), 0.0);
        let mut combat = build_dual_combat(9, CombatPlayMode::EncoreShowdown);

        // Good sustains layer 1 without dropping
        let good = conductor.judge_and_dispatch_beat(1_080.0, 1_000.0, &mut combat, None);
        assert_eq!(good.grade, RhythmHitGrade::Good);
        assert_eq!(good.active_stems_after, 1);

        // Two consecutive Greats unlock Drums (layer 2)
        let g1 = conductor.judge_and_dispatch_beat(1_040.0, 1_000.0, &mut combat, None);
        assert_eq!(g1.grade, RhythmHitGrade::Great);
        assert_eq!(g1.active_stems_after, 1);
        let g2 = conductor.judge_and_dispatch_beat(1_460.0, 1_500.0, &mut combat, None);
        assert_eq!(g2.grade, RhythmHitGrade::Great);
        assert_eq!(g2.newly_unlocked_stem, Some(StarlightStemLayer::Drums));
        assert_eq!(g2.active_stems_after, 2);

        // NaN input safely yields Miss and steps down 1 layer (never below 1)
        let nan_miss = conductor.judge_and_dispatch_beat(f64::NAN, 2_000.0, &mut combat, None);
        assert_eq!(nan_miss.grade, RhythmHitGrade::Miss);
        assert_eq!(nan_miss.active_stems_after, 1);
        assert_eq!(combat.encore_combo, 0);

        // Tempo ramp telemetry via advance_seconds across Coastal Pier raid
        conductor.seek_bar_beat_tick(BarBeatTick::new(9, 1, 0));
        let bpm_start = conductor.current_bpm();
        assert!(conductor.advance_seconds(3.5).is_empty());
        let bpm_mid = conductor.current_bpm();
        assert!(conductor.advance_seconds(5.0).is_empty());
        let bpm_end = conductor.current_bpm();
        assert!((bpm_start - 124.0).abs() < 1e-3);
        assert!(bpm_mid > bpm_start && bpm_mid < 138.0);
        assert!((bpm_end - 138.0).abs() < 1e-6);

        // Platinum Dove exterior open-air check & NaN portal clamp
        let mut dove = StarlightAcousticWorld::platinum_dove();
        assert!(dove.set_platinum_dove_airlock_openness(f32::NAN));
        let near_hatch = dove.evaluate(Vec3::new(0.0, 1.4, 8.2));
        let deep_airlock = dove.evaluate(Vec3::new(-2.0, 1.5, 11.5));
        assert!(near_hatch.exterior_lpf_hz > deep_airlock.exterior_lpf_hz);
        let outside = dove.evaluate(Vec3::new(-25.0, 1.5, 11.5));
        assert!(StarlightAcousticWorld::is_open_air(outside));
    }

    #[test]
    fn measured_acoustic_telemetry_snapshot() {
        let mut dove = StarlightAcousticWorld::platinum_dove();
        let hold = dove.evaluate(Vec3::new(0.0, 1.5, 0.0));
        let engine = dove.evaluate(Vec3::new(0.0, 1.5, 20.0));
        let airlock_closed = dove.evaluate(Vec3::new(-2.0, 1.5, 11.5));
        dove.set_platinum_dove_airlock_openness(1.0);
        let airlock_open = dove.evaluate(Vec3::new(-2.0, 1.5, 11.5));

        let ahto = StarlightAcousticWorld::ahto_pacific_ocean();
        let ahto_surface = ahto.evaluate(Vec3::new(0.0, 2.0, 0.0));
        let ahto_dive = ahto.evaluate(Vec3::new(0.0, -4.0, 0.0));
        let ahto_abyss = ahto.evaluate(Vec3::new(0.0, -40.0, 0.0));

        let mut oracle = StarlightAcousticWorld::oracle_dreadnought();
        let oracle_press = oracle.evaluate(Vec3::new(0.0, 3.0, 0.0));
        oracle.set_oracle_hull_breach(1.0);
        let oracle_vac = oracle.evaluate(Vec3::new(0.0, 3.0, 0.0));

        let coliseum = StarlightAcousticWorld::la_memorial_coliseum();
        let bowl = coliseum.evaluate(Vec3::new(0.0, 2.0, 0.0));

        let waldaria = StarlightAcousticWorld::waldaria_waterfall_cavity();
        let gorge = waldaria.evaluate(Vec3::new(26.0, 3.0, -45.0));
        let cavity = waldaria.evaluate(Vec3::new(26.0, 3.0, -22.0));

        eprintln!(
            "MEASURED_ACOUSTICS | dove_hold={:.0}Hz/wet={:.2} dove_engine={:.0}Hz/wet={:.2} airlock_closed={:.0}Hz/wet={:.2} airlock_open={:.0}Hz/wet={:.2} | ahto_surf={:.0}Hz ahto_dive={:.0}Hz ahto_abyss={:.0}Hz | oracle_press={:.0}Hz/wet={:.2} oracle_vac={:.0}Hz/gain={:.2} | coliseum_rt60={:.2}s/{:.0}Hz | waldaria_gorge={:.0}Hz cavity={:.0}Hz/wet={:.2}",
            hold.exterior_lpf_hz,
            hold.reverb_wet_mix,
            engine.exterior_lpf_hz,
            engine.reverb_wet_mix,
            airlock_closed.exterior_lpf_hz,
            airlock_closed.reverb_wet_mix,
            airlock_open.exterior_lpf_hz,
            airlock_open.reverb_wet_mix,
            ahto_surface.exterior_lpf_hz,
            ahto_dive.exterior_lpf_hz,
            ahto_abyss.exterior_lpf_hz,
            oracle_press.exterior_lpf_hz,
            oracle_press.reverb_wet_mix,
            oracle_vac.exterior_lpf_hz,
            oracle_vac.exterior_gain,
            bowl.reverb_rt60_secs,
            bowl.exterior_lpf_hz,
            gorge.exterior_lpf_hz,
            cavity.exterior_lpf_hz,
            cavity.reverb_wet_mix,
        );
    }

    #[test]
    fn live_48khz_cpal_audio_engine_outputs_nonzero_stereo_pcm_and_wav_clip() {
        let mut engine = StarlightAudioEngine::new_virtual(
            ConcertSetPiece::CoastalPierBenefit,
            AcousticEnvironmentPreset::PlatinumDove,
        )
        .unwrap();
        assert_eq!(engine.backend(), AudioOutputBackend::HeadlessVirtual);
        assert_eq!(engine.sample_rate(), 48_000);

        engine.trigger_sfx(StarlightSfxKind::VibeResonanceChime, 0.25, 0.9);
        engine.trigger_sfx(StarlightSfxKind::VoltekkaDischarge, -0.25, 0.85);

        let block = engine.render_block(StarlightAudioEngine::CALLBACK_BLOCK_FRAMES);
        assert_eq!(block.len(), 480);
        assert_eq!(engine.ring_buffer().available_read(), 480);

        let pumped = engine.driver().pump_virtual(480);
        assert_eq!(pumped, block);

        let (rms_l, rms_r, hf) = analyze_stereo_pcm(&pumped);
        assert!(rms_l > 0.05, "expected non-zero left RMS > 0.05, got {rms_l}");
        assert!(rms_r > 0.05, "expected non-zero right RMS > 0.05, got {rms_r}");
        assert!(hf > 0.01, "expected rich harmonic spectrum, got hf={hf}");

        // Encode real 16-bit stereo RIFF/WAVE clip via foreplay_audio::encode_pcm_wav_i16.
        let wav = engine.render_wav_clip(0.25);
        assert!(wav.len() > 44_000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
    }

    #[test]
    fn portal_lpf_shift_from_18000hz_to_650hz_measurably_muffles_spectrum_and_amplitude() {
        let mut open_engine = StarlightAudioEngine::new_virtual(
            ConcertSetPiece::CoastalPierBenefit,
            AcousticEnvironmentPreset::PlatinumDove,
        )
        .unwrap();
        open_engine.set_lpf_cutoff_hz(18_000.0);

        let mut sealed_engine = StarlightAudioEngine::new_virtual(
            ConcertSetPiece::CoastalPierBenefit,
            AcousticEnvironmentPreset::PlatinumDove,
        )
        .unwrap();
        sealed_engine.set_lpf_cutoff_hz(650.0);

        // Render 4 blocks (40 ms = 1920 frames) on both engines from identical starting state.
        let mut open_pcm = Vec::new();
        let mut sealed_pcm = Vec::new();
        for _ in 0..4 {
            open_pcm.extend_from_slice(&open_engine.render_block(480));
            let _ = open_engine.driver().pump_virtual(480);
            sealed_pcm.extend_from_slice(&sealed_engine.render_block(480));
            let _ = sealed_engine.driver().pump_virtual(480);
        }

        let (open_rms_l, open_rms_r, open_hf) = analyze_stereo_pcm(&open_pcm);
        let (sealed_rms_l, sealed_rms_r, sealed_hf) = analyze_stereo_pcm(&sealed_pcm);

        assert!(open_rms_l > 0.05 && open_rms_r > 0.05);
        assert!(sealed_rms_l > 0.01 && sealed_rms_r > 0.01);
        assert!(
            sealed_hf < open_hf * 0.35,
            "650 Hz sealed bulkhead LPF must cut high-frequency brightness by >65%: open_hf={open_hf:.5}, sealed_hf={sealed_hf:.5}"
        );
        assert!(
            sealed_rms_l < open_rms_l * 0.95,
            "650 Hz sealed bulkhead LPF must measurably attenuate RMS: open={open_rms_l:.4}, sealed={sealed_rms_l:.4}"
        );
        eprintln!(
            "PORTAL_LPF | open_18k_rms=({:.4}, {:.4}) open_hf={:.5} | sealed_650_rms=({:.4}, {:.4}) sealed_hf={:.5}",
            open_rms_l, open_rms_r, open_hf, sealed_rms_l, sealed_rms_r, sealed_hf
        );
    }

    #[test]
    fn dsp_480_frame_callback_benchmark_runs_well_under_10ms_budget() {
        let mut engine = StarlightAudioEngine::new_virtual(
            ConcertSetPiece::ShatteredEchoFinale,
            AcousticEnvironmentPreset::LaMemorialColiseum,
        )
        .unwrap();
        engine.trigger_sfx(StarlightSfxKind::VoltekkaCharge, 0.0, 0.8);
        engine.trigger_sfx(StarlightSfxKind::SiskoBlasterShot, 0.4, 0.7);
        engine.trigger_sfx(StarlightSfxKind::FootstepSplash, -0.3, 0.6);

        let report = engine.bench_audio_callback_us(50);
        assert_eq!(report.blocks, 50);
        assert_eq!(report.frames_per_block, 480);
        assert!(report.rms_left > 0.04 && report.rms_right > 0.04);
        assert!(
            report.avg_block_us < 5_000.0,
            "480-frame DSP callback avg ({:.1} us) must be well under 10,000 us (10 ms) budget",
            report.avg_block_us
        );
        eprintln!(
            "AUDIO_BENCH | blocks={} avg_us={:.1} max_us={:.1} budget_us={:.0} rms=({:.4}, {:.4})",
            report.blocks, report.avg_block_us, report.max_block_us, report.budget_us, report.rms_left, report.rms_right
        );
    }
}
