//! Clean-Room `iMUSE`-Style Beat/Bar-Synchronized Interactive Music Director (`foreplay-audio::imuse`).
//!
//! Licensed under **`MPL-2.0`**. Designed completely clean-room from first-principles musical
//! DSP specifications (informed by behavioral concepts from interactive scoring systems like
//! LucasArts iMUSE / `TheForceEngine` without copying any upstream code or assets).
//!
//! # Capabilities
//! - **Sample-Accurate Musical Grid:** Maps `current_sample_pos` + `sample_rate` + `bpm` +
//!   `beats_per_bar` deterministically to `(bar, beat, sub_beat_phase)` with zero long-term drift.
//! - **Quantized Horizontal Cue Transitions:** Schedules cue switches on exact [`TransitionQuantize::NextBeat`],
//!   [`TransitionQuantize::NextBar`], or [`TransitionQuantize::ImmediateCrossfade`] boundaries using
//!   equal-power sine/cosine crossfading for constant loudness and zero clicks.
//! - **Vertical Stem Layering:** Supports intensity-driven (`0.0..=1.0`) stem layers (such as
//!   [`StemRole::ExploreStem`], [`StemRole::StealthPulseStem`], [`StemRole::CombatPercussionStem`],
//!   and [`StemRole::BossChoirStem`]) with per-sample gain slewing and automatic ducking.
//! - **Beat-Aligned Stinger Injection:** Triggers one-shot musical stingers quantized to exact beat
//!   or bar boundaries with optional smooth music-bed ducking.

use crate::db_to_linear;
use crate::timeline::SAMPLE_RATE;
use std::collections::{BTreeMap, VecDeque};
use std::f32::consts::FRAC_PI_2;
use std::sync::Arc;
use thiserror::Error;

/// Default gain-slew smoothing duration in milliseconds for vertical stem fades (zero-click).
pub const DEFAULT_STEM_SLEW_MS: f32 = 60.0;
/// Default equal-power horizontal cue crossfade duration in milliseconds.
pub const DEFAULT_CROSSFADE_MS: f32 = 250.0;

/// Exact musical time coordinates derived from sample position, BPM, and meter.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct MusicalPosition {
    /// Absolute sample index since director start or tempo reset.
    pub sample_pos: u64,
    /// Zero-based bar (measure) index.
    pub bar: u64,
    /// Zero-based beat index within the current bar (`0..beats_per_bar`).
    pub beat: u32,
    /// Fractional progress within the current beat in `[0.0, 1.0)`.
    pub sub_beat_phase: f32,
}

/// Errors produced when configuring or controlling [`ImuseDirector`].
#[derive(Clone, PartialEq, Debug, Error)]
pub enum ImuseError {
    #[error("invalid sample rate {0} Hz (must be > 0)")]
    InvalidSampleRate(u32),
    #[error("invalid tempo {0} BPM (must be finite and > 0)")]
    InvalidBpm(f64),
    #[error("invalid beats_per_bar {0} (must be >= 1)")]
    InvalidBeatsPerBar(u32),
    #[error("music cue '{0}' not found in director")]
    CueNotFound(String),
    #[error("music cue '{0}' has no stems or empty audio buffers")]
    EmptyCue(String),
    #[error("stinger '{0}' has empty audio buffer")]
    EmptyStinger(String),
}

/// Musical quantization mode for horizontal cue transitions.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum TransitionQuantize {
    /// Switch on the next exact beat boundary with equal-power crossfade.
    NextBeat { crossfade_ms: f32 },
    /// Switch on the next exact bar (downbeat) boundary with equal-power crossfade.
    NextBar { crossfade_ms: f32 },
    /// Crossfade immediately starting on the next rendered sample.
    ImmediateCrossfade { crossfade_ms: f32 },
}

impl Default for TransitionQuantize {
    fn default() -> Self {
        Self::NextBar {
            crossfade_ms: DEFAULT_CROSSFADE_MS,
        }
    }
}

/// Musical quantization mode for one-shot stinger injection.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum StingerQuantize {
    /// Align stinger start to the next exact beat boundary.
    #[default]
    NextBeat,
    /// Align stinger start to the next exact bar downbeat boundary.
    NextBar,
    /// Fire immediately on the next rendered sample.
    Immediate,
}

/// Vertical musical stem role inside a layered interactive cue.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum StemRole {
    ExploreStem,
    StealthPulseStem,
    CombatPercussionStem,
    BossChoirStem,
    Custom(u16),
}

/// Smooth intensity-to-gain response curve for a vertical stem layer.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct StemMixRule {
    /// Intensity at which this stem begins fading in (`0.0..=1.0`).
    pub fade_in_start: f32,
    /// Intensity at which this stem reaches `base_gain`.
    pub full_on_intensity: f32,
    /// Optional intensity above which this stem begins ducking down.
    pub duck_start: Option<f32>,
    /// Optional intensity at which this stem reaches `duck_min_gain`.
    pub duck_end: Option<f32>,
    /// Residual linear gain when fully ducked (`0.0..=1.0`).
    pub duck_min_gain: f32,
    /// Nominal linear gain when active (`0.0..=2.0`).
    pub base_gain: f32,
}

impl Default for StemMixRule {
    fn default() -> Self {
        Self::always_on()
    }
}

impl StemMixRule {
    /// Constant unity gain across all gameplay intensities.
    #[must_use]
    pub const fn always_on() -> Self {
        Self {
            fade_in_start: 0.0,
            full_on_intensity: 0.0,
            duck_start: None,
            duck_end: None,
            duck_min_gain: 1.0,
            base_gain: 1.0,
        }
    }

    /// Exploration bed: full at low intensity (`0.0..=0.35`), smoothly ducks to `0.2` in heavy combat.
    #[must_use]
    pub const fn explore() -> Self {
        Self {
            fade_in_start: 0.0,
            full_on_intensity: 0.0,
            duck_start: Some(0.35),
            duck_end: Some(0.85),
            duck_min_gain: 0.20,
            base_gain: 1.0,
        }
    }

    /// Stealth pulse stem: enters smoothly at `0.15..=0.35` and ducks gently under full boss layers.
    #[must_use]
    pub const fn stealth_pulse() -> Self {
        Self {
            fade_in_start: 0.15,
            full_on_intensity: 0.35,
            duck_start: Some(0.70),
            duck_end: Some(0.95),
            duck_min_gain: 0.30,
            base_gain: 1.0,
        }
    }

    /// Combat percussion stem: enters between `0.40` and `0.68` intensity.
    #[must_use]
    pub const fn combat_percussion() -> Self {
        Self {
            fade_in_start: 0.40,
            full_on_intensity: 0.68,
            duck_start: None,
            duck_end: None,
            duck_min_gain: 1.0,
            base_gain: 1.0,
        }
    }

    /// Boss choir / climax stem: enters between `0.70` and `0.95` intensity.
    #[must_use]
    pub const fn boss_choir() -> Self {
        Self {
            fade_in_start: 0.70,
            full_on_intensity: 0.95,
            duck_start: None,
            duck_end: None,
            duck_min_gain: 1.0,
            base_gain: 1.0,
        }
    }

    /// Evaluates the target linear stem gain for `intensity` (`0.0..=1.0`) using smoothstep curves.
    #[must_use]
    pub fn evaluate_gain(&self, intensity: f32) -> f32 {
        let x = intensity.clamp(0.0, 1.0);
        let base = self.base_gain.clamp(0.0, 2.0);
        let in_gain = if self.full_on_intensity <= self.fade_in_start {
            if x >= self.fade_in_start { 1.0 } else { 0.0 }
        } else {
            let t = ((x - self.fade_in_start) / (self.full_on_intensity - self.fade_in_start))
                .clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };

        let duck_factor = match (self.duck_start, self.duck_end) {
            (Some(ds), Some(de)) if de > ds && x > ds => {
                let t = ((x - ds) / (de - ds)).clamp(0.0, 1.0);
                let s = t * t * (3.0 - 2.0 * t);
                let min_g = self.duck_min_gain.clamp(0.0, 1.0);
                1.0 - s * (1.0 - min_g)
            }
            _ => 1.0,
        };

        base * in_gain * duck_factor
    }
}

/// Single loopable stereo stem track belonging to a [`MusicCue`].
#[derive(Clone, Debug)]
pub struct MusicStem {
    pub role: StemRole,
    pub samples: Arc<Vec<[f32; 2]>>,
    pub mix_rule: StemMixRule,
}

impl MusicStem {
    /// Creates a stem with explicit stereo PCM frames and mix curve.
    #[must_use]
    pub fn new(role: StemRole, samples: Arc<Vec<[f32; 2]>>, mix_rule: StemMixRule) -> Self {
        Self {
            role,
            samples,
            mix_rule,
        }
    }
}

/// Loopable horizontal music cue composed of one or more synchronized vertical [`MusicStem`]s.
#[derive(Clone, Debug)]
pub struct MusicCue {
    pub name: String,
    pub stems: Vec<MusicStem>,
    /// Optional tempo override applied when this cue becomes active.
    pub bpm: Option<f64>,
    /// Optional time signature numerator override applied when this cue becomes active.
    pub beats_per_bar: Option<u32>,
}

impl MusicCue {
    /// Creates a new music cue with name and vertical stems.
    #[must_use]
    pub fn new(name: impl Into<String>, stems: Vec<MusicStem>) -> Self {
        Self {
            name: name.into(),
            stems,
            bpm: None,
            beats_per_bar: None,
        }
    }

    /// Attaches an explicit BPM and meter override to this cue.
    #[must_use]
    pub fn with_tempo(mut self, bpm: f64, beats_per_bar: u32) -> Self {
        self.bpm = Some(bpm);
        self.beats_per_bar = Some(beats_per_bar);
        self
    }

    fn max_len(&self) -> usize {
        self.stems
            .iter()
            .map(|s| s.samples.len())
            .max()
            .unwrap_or(0)
    }
}

/// One-shot musical stinger asset aligned to beat/bar boundaries on playback.
#[derive(Clone, Debug)]
pub struct StingerClip {
    pub name: String,
    pub samples: Arc<Vec<[f32; 2]>>,
    pub gain: f32,
    /// Optional music-bed ducking attenuation in dB while the stinger plays (e.g., `-4.0`).
    pub music_duck_db: f32,
}

impl StingerClip {
    /// Creates a new stinger clip with unity gain and zero music ducking.
    #[must_use]
    pub fn new(name: impl Into<String>, samples: Arc<Vec<[f32; 2]>>) -> Self {
        Self {
            name: name.into(),
            samples,
            gain: 1.0,
            music_duck_db: 0.0,
        }
    }
}

/// Diagnostic events emitted by [`ImuseDirector`] when quantized cues or stingers trigger.
#[derive(Clone, PartialEq, Debug)]
pub enum ImuseEvent {
    CueTransitionTriggered {
        from_cue: Option<String>,
        to_cue: String,
        sample_pos: u64,
        musical_pos: MusicalPosition,
    },
    CueCrossfadeCompleted {
        active_cue: String,
        sample_pos: u64,
    },
    StingerFired {
        name: String,
        sample_pos: u64,
        musical_pos: MusicalPosition,
    },
}

#[derive(Clone, Debug)]
struct ActiveCuePlayback {
    cue_name: String,
    stems: Vec<MusicStem>,
    stem_gains: Vec<f32>,
    cursor: usize,
    loop_len: usize,
}

impl ActiveCuePlayback {
    fn from_cue(cue: &MusicCue, intensity: f32) -> Self {
        let stem_gains = cue
            .stems
            .iter()
            .map(|s| s.mix_rule.evaluate_gain(intensity))
            .collect();
        let loop_len = cue.max_len();
        Self {
            cue_name: cue.name.clone(),
            stems: cue.stems.clone(),
            stem_gains,
            cursor: 0,
            loop_len,
        }
    }

    fn next_sample(&mut self, intensity: f32, max_slew_step: f32) -> [f32; 2] {
        if self.loop_len == 0 {
            return [0.0, 0.0];
        }
        let mut out = [0.0_f32; 2];
        for (stem, cur_gain) in self.stems.iter().zip(self.stem_gains.iter_mut()) {
            let target = stem.mix_rule.evaluate_gain(intensity);
            *cur_gain = slew_towards(*cur_gain, target, max_slew_step);
            if *cur_gain > 1e-6 && !stem.samples.is_empty() {
                let frame = stem.samples[self.cursor % stem.samples.len()];
                out[0] += frame[0] * *cur_gain;
                out[1] += frame[1] * *cur_gain;
            }
        }
        self.cursor = (self.cursor + 1) % self.loop_len;
        out
    }
}

#[derive(Clone, Debug)]
struct PendingCueTransition {
    target_cue: String,
    trigger_sample: u64,
    crossfade_samples: u64,
}

#[derive(Clone, Debug)]
struct ScheduledStinger {
    name: String,
    samples: Arc<Vec<[f32; 2]>>,
    gain: f32,
    music_duck_linear: f32,
    trigger_sample: u64,
    cursor: usize,
    fired: bool,
}

/// Clean-room `iMUSE` Beat/Bar-Synchronized Interactive Music Director.
#[derive(Clone, Debug)]
pub struct ImuseDirector {
    sample_rate: u32,
    bpm: f64,
    beats_per_bar: u32,
    current_sample_pos: u64,
    intensity: f32,
    master_gain: f32,
    stem_slew_ms: f32,
    cues: BTreeMap<String, MusicCue>,
    active: Option<ActiveCuePlayback>,
    outgoing: Option<ActiveCuePlayback>,
    crossfade_pos: u64,
    crossfade_total: u64,
    pending_transition: Option<PendingCueTransition>,
    stingers: Vec<ScheduledStinger>,
    current_duck_gain: f32,
    events: VecDeque<ImuseEvent>,
}

impl Default for ImuseDirector {
    fn default() -> Self {
        Self {
            sample_rate: SAMPLE_RATE,
            bpm: 120.0,
            beats_per_bar: 4,
            current_sample_pos: 0,
            intensity: 0.0,
            master_gain: 1.0,
            stem_slew_ms: DEFAULT_STEM_SLEW_MS,
            cues: BTreeMap::new(),
            active: None,
            outgoing: None,
            crossfade_pos: 0,
            crossfade_total: 0,
            pending_transition: None,
            stingers: Vec::new(),
            current_duck_gain: 1.0,
            events: VecDeque::new(),
        }
    }
}

impl ImuseDirector {
    /// Creates a new interactive music director with exact sample rate, tempo, and time signature.
    pub fn new(sample_rate: u32, bpm: f64, beats_per_bar: u32) -> Result<Self, ImuseError> {
        if sample_rate == 0 {
            return Err(ImuseError::InvalidSampleRate(sample_rate));
        }
        if !bpm.is_finite() || bpm <= 0.0 {
            return Err(ImuseError::InvalidBpm(bpm));
        }
        if beats_per_bar == 0 {
            return Err(ImuseError::InvalidBeatsPerBar(beats_per_bar));
        }
        Ok(Self {
            sample_rate,
            bpm,
            beats_per_bar,
            ..Self::default()
        })
    }

    /// Sample rate in Hz.
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Current tempo in beats per minute.
    #[must_use]
    pub const fn bpm(&self) -> f64 {
        self.bpm
    }

    /// Number of beats per musical bar/measure.
    #[must_use]
    pub const fn beats_per_bar(&self) -> u32 {
        self.beats_per_bar
    }

    /// Current exact sample clock position.
    #[must_use]
    pub const fn current_sample_pos(&self) -> u64 {
        self.current_sample_pos
    }

    /// Current gameplay intensity parameter in `0.0..=1.0`.
    #[must_use]
    pub const fn intensity(&self) -> f32 {
        self.intensity
    }

    /// Sets target gameplay intensity (`0.0..=1.0`) for vertical stem mixing (slewed click-free).
    pub fn set_intensity(&mut self, intensity: f32) {
        self.intensity = if intensity.is_finite() {
            intensity.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    /// Sets vertical stem gain slew smoothing time in milliseconds.
    pub fn set_stem_slew_ms(&mut self, slew_ms: f32) {
        self.stem_slew_ms = if slew_ms.is_finite() {
            slew_ms.clamp(0.0, 5000.0)
        } else {
            DEFAULT_STEM_SLEW_MS
        };
    }

    /// Sets master output linear gain (`0.0..=2.0`).
    pub fn set_master_gain(&mut self, gain: f32) {
        self.master_gain = if gain.is_finite() {
            gain.clamp(0.0, 2.0)
        } else {
            1.0
        };
    }

    /// Updates tempo and meter dynamically.
    pub fn set_tempo(&mut self, bpm: f64, beats_per_bar: u32) -> Result<(), ImuseError> {
        if !bpm.is_finite() || bpm <= 0.0 {
            return Err(ImuseError::InvalidBpm(bpm));
        }
        if beats_per_bar == 0 {
            return Err(ImuseError::InvalidBeatsPerBar(beats_per_bar));
        }
        self.bpm = bpm;
        self.beats_per_bar = beats_per_bar;
        Ok(())
    }

    /// Exact number of samples per beat at the current sample rate and BPM.
    #[must_use]
    pub fn samples_per_beat(&self) -> f64 {
        f64::from(self.sample_rate) * 60.0 / self.bpm
    }

    /// Computes exact `(bar, beat, sub_beat_phase)` at `sample_pos`.
    #[must_use]
    pub fn musical_position_at(&self, sample_pos: u64) -> MusicalPosition {
        compute_musical_pos_raw(sample_pos, self.sample_rate, self.bpm, self.beats_per_bar)
    }

    /// Current `(bar, beat, sub_beat_phase)` at `current_sample_pos`.
    #[must_use]
    pub fn musical_position(&self) -> MusicalPosition {
        self.musical_position_at(self.current_sample_pos)
    }

    /// Computes the exact sample index of the next beat boundary strictly after `sample_pos`.
    #[must_use]
    pub fn next_beat_sample_after(&self, sample_pos: u64) -> u64 {
        let spb = self.samples_per_beat();
        let pos = self.musical_position_at(sample_pos);
        let current_whole_beat = pos.bar * u64::from(self.beats_per_bar) + u64::from(pos.beat);
        let target_beat = current_whole_beat + 1;
        snap_beat_to_sample(target_beat, spb).max(sample_pos + 1)
    }

    /// Computes the exact sample index of the next bar downbeat strictly after `sample_pos`.
    #[must_use]
    pub fn next_bar_sample_after(&self, sample_pos: u64) -> u64 {
        let spb = self.samples_per_beat();
        let pos = self.musical_position_at(sample_pos);
        let target_beat = (pos.bar + 1) * u64::from(self.beats_per_bar);
        snap_beat_to_sample(target_beat, spb).max(sample_pos + 1)
    }

    /// Registers a [`MusicCue`] into the director library.
    pub fn register_cue(&mut self, cue: MusicCue) -> Result<(), ImuseError> {
        if cue.stems.is_empty() || cue.max_len() == 0 {
            return Err(ImuseError::EmptyCue(cue.name));
        }
        if let Some(bpm) = cue.bpm
            && (!bpm.is_finite() || bpm <= 0.0)
        {
            return Err(ImuseError::InvalidBpm(bpm));
        }
        if let Some(bpb) = cue.beats_per_bar
            && bpb == 0
        {
            return Err(ImuseError::InvalidBeatsPerBar(bpb));
        }
        self.cues.insert(cue.name.clone(), cue);
        Ok(())
    }

    /// Immediately starts playing `cue_name` as the active music cue (no quantization delay).
    pub fn start_cue(&mut self, cue_name: &str) -> Result<(), ImuseError> {
        let cue = self
            .cues
            .get(cue_name)
            .ok_or_else(|| ImuseError::CueNotFound(cue_name.to_string()))?
            .clone();
        if let Some(bpm) = cue.bpm {
            self.bpm = bpm;
        }
        if let Some(bpb) = cue.beats_per_bar {
            self.beats_per_bar = bpb;
        }
        self.active = Some(ActiveCuePlayback::from_cue(&cue, self.intensity));
        self.outgoing = None;
        self.pending_transition = None;
        self.crossfade_pos = 0;
        self.crossfade_total = 0;
        Ok(())
    }

    /// Schedules a horizontal cue transition aligned to [`TransitionQuantize`].
    ///
    /// Returns the exact sample index at which the transition will activate.
    pub fn request_transition(
        &mut self,
        target_cue: &str,
        quantize: TransitionQuantize,
    ) -> Result<u64, ImuseError> {
        if !self.cues.contains_key(target_cue) {
            return Err(ImuseError::CueNotFound(target_cue.to_string()));
        }

        let (trigger_sample, crossfade_ms) = match quantize {
            TransitionQuantize::NextBeat { crossfade_ms } => (
                self.next_beat_sample_after(self.current_sample_pos),
                crossfade_ms,
            ),
            TransitionQuantize::NextBar { crossfade_ms } => (
                self.next_bar_sample_after(self.current_sample_pos),
                crossfade_ms,
            ),
            TransitionQuantize::ImmediateCrossfade { crossfade_ms } => {
                (self.current_sample_pos, crossfade_ms)
            }
        };

        let crossfade_samples = ms_to_samples(crossfade_ms, self.sample_rate);
        self.pending_transition = Some(PendingCueTransition {
            target_cue: target_cue.to_string(),
            trigger_sample,
            crossfade_samples,
        });
        Ok(trigger_sample)
    }

    /// Schedules a beat/bar-aligned or immediate stinger clip, returning its exact trigger sample.
    pub fn trigger_stinger(
        &mut self,
        clip: StingerClip,
        quantize: StingerQuantize,
    ) -> Result<u64, ImuseError> {
        if clip.samples.is_empty() {
            return Err(ImuseError::EmptyStinger(clip.name));
        }

        let trigger_sample = match quantize {
            StingerQuantize::NextBeat => self.next_beat_sample_after(self.current_sample_pos),
            StingerQuantize::NextBar => self.next_bar_sample_after(self.current_sample_pos),
            StingerQuantize::Immediate => self.current_sample_pos,
        };

        let music_duck_linear = db_to_linear(clip.music_duck_db.min(0.0)).clamp(0.0, 1.0);
        self.stingers.push(ScheduledStinger {
            name: clip.name,
            samples: clip.samples,
            gain: clip.gain.clamp(0.0, 4.0),
            music_duck_linear,
            trigger_sample,
            cursor: 0,
            fired: false,
        });

        Ok(trigger_sample)
    }

    /// Name of the currently sounding primary cue, if any.
    #[must_use]
    pub fn active_cue_name(&self) -> Option<&str> {
        self.active.as_ref().map(|a| a.cue_name.as_str())
    }

    /// Name and scheduled trigger sample of any pending horizontal transition.
    #[must_use]
    pub fn pending_transition(&self) -> Option<(&str, u64)> {
        self.pending_transition
            .as_ref()
            .map(|p| (p.target_cue.as_str(), p.trigger_sample))
    }

    /// Current smoothed linear gain of a stem role on the active cue.
    #[must_use]
    pub fn active_stem_gain(&self, role: StemRole) -> Option<f32> {
        let active = self.active.as_ref()?;
        active
            .stems
            .iter()
            .zip(active.stem_gains.iter())
            .find(|(s, _)| s.role == role)
            .map(|(_, &g)| g)
    }

    /// Number of queued or currently sounding stingers.
    #[must_use]
    pub fn scheduled_stinger_count(&self) -> usize {
        self.stingers.len()
    }

    /// Drains all emitted [`ImuseEvent`]s since the previous call.
    pub fn drain_events(&mut self) -> Vec<ImuseEvent> {
        self.events.drain(..).collect()
    }

    /// Renders `out_stereo.len()` stereo `f32` frames at the current tempo and stem mix state.
    pub fn render_block(&mut self, out_stereo: &mut [[f32; 2]]) {
        let max_slew_step = if self.stem_slew_ms <= 0.0 {
            1.0
        } else {
            1.0 / (ms_to_samples(self.stem_slew_ms, self.sample_rate).max(1) as f32)
        };
        let duck_slew_step = 1.0 / (ms_to_samples(15.0, self.sample_rate).max(1) as f32);

        for frame in out_stereo.iter_mut() {
            let sample_idx = self.current_sample_pos;

            // 1. Activate pending horizontal cue transition if we reached its quantized boundary.
            if let Some(pending) = &self.pending_transition
                && sample_idx >= pending.trigger_sample
            {
                let pending = self.pending_transition.take();
                if let Some(p) = pending {
                    self.activate_transition(&p, sample_idx);
                }
            }

            // 2. Mix active cue and optional equal-power outgoing crossfade cue.
            let mut music = if let Some(active) = &mut self.active {
                active.next_sample(self.intensity, max_slew_step)
            } else {
                [0.0, 0.0]
            };

            if let Some(outgoing) = &mut self.outgoing {
                let old_sample = outgoing.next_sample(self.intensity, max_slew_step);
                if self.crossfade_total == 0 {
                    self.outgoing = None;
                } else {
                    let t = ((self.crossfade_pos as f32) / (self.crossfade_total as f32))
                        .clamp(0.0, 1.0);
                    let angle = t * FRAC_PI_2;
                    let in_weight = angle.sin();
                    let out_weight = angle.cos();
                    music[0] = music[0] * in_weight + old_sample[0] * out_weight;
                    music[1] = music[1] * in_weight + old_sample[1] * out_weight;

                    self.crossfade_pos += 1;
                    if self.crossfade_pos >= self.crossfade_total {
                        self.outgoing = None;
                        if let Some(active) = &self.active {
                            self.events.push_back(ImuseEvent::CueCrossfadeCompleted {
                                active_cue: active.cue_name.clone(),
                                sample_pos: sample_idx + 1,
                            });
                        }
                    }
                }
            }

            // 3. Fire and mix beat-aligned stingers + compute smooth music ducking target.
            let mut stinger_mix = [0.0_f32; 2];
            let mut target_duck = 1.0_f32;

            for stinger in &mut self.stingers {
                if sample_idx >= stinger.trigger_sample && stinger.cursor < stinger.samples.len() {
                    if !stinger.fired {
                        stinger.fired = true;
                        let pos = compute_musical_pos_raw(
                            sample_idx,
                            self.sample_rate,
                            self.bpm,
                            self.beats_per_bar,
                        );
                        self.events.push_back(ImuseEvent::StingerFired {
                            name: stinger.name.clone(),
                            sample_pos: sample_idx,
                            musical_pos: pos,
                        });
                    }
                    let s = stinger.samples[stinger.cursor];
                    stinger_mix[0] += s[0] * stinger.gain;
                    stinger_mix[1] += s[1] * stinger.gain;
                    stinger.cursor += 1;
                    target_duck = target_duck.min(stinger.music_duck_linear);
                }
            }

            self.current_duck_gain =
                slew_towards(self.current_duck_gain, target_duck, duck_slew_step);

            let combined_l =
                (music[0] * self.current_duck_gain + stinger_mix[0]) * self.master_gain;
            let combined_r =
                (music[1] * self.current_duck_gain + stinger_mix[1]) * self.master_gain;
            frame[0] = combined_l.clamp(-1.0, 1.0);
            frame[1] = combined_r.clamp(-1.0, 1.0);

            self.current_sample_pos += 1;
        }

        // Remove completed stingers after block rendering (never inside sample loop).
        self.stingers.retain(|s| s.cursor < s.samples.len());
    }

    fn activate_transition(&mut self, pending: &PendingCueTransition, sample_idx: u64) {
        let Some(next_cue) = self.cues.get(&pending.target_cue).cloned() else {
            return;
        };

        let musical_pos = self.musical_position_at(sample_idx);
        let from_cue = self.active.as_ref().map(|a| a.cue_name.clone());

        if let Some(bpm) = next_cue.bpm {
            self.bpm = bpm;
        }
        if let Some(bpb) = next_cue.beats_per_bar {
            self.beats_per_bar = bpb;
        }

        let new_playback = ActiveCuePlayback::from_cue(&next_cue, self.intensity);
        if pending.crossfade_samples > 0 && self.active.is_some() {
            self.outgoing = self.active.take();
            self.crossfade_pos = 0;
            self.crossfade_total = pending.crossfade_samples;
        } else {
            self.outgoing = None;
            self.crossfade_pos = 0;
            self.crossfade_total = 0;
        }
        self.active = Some(new_playback);

        self.events.push_back(ImuseEvent::CueTransitionTriggered {
            from_cue,
            to_cue: pending.target_cue.clone(),
            sample_pos: sample_idx,
            musical_pos,
        });
    }
}

fn compute_musical_pos_raw(
    sample_pos: u64,
    sample_rate: u32,
    bpm: f64,
    beats_per_bar: u32,
) -> MusicalPosition {
    let spb = f64::from(sample_rate) * 60.0 / bpm;
    let total_beats = (sample_pos as f64) / spb;
    let whole_beat = (total_beats + 1e-11).floor() as u64;
    let bpb = u64::from(beats_per_bar);
    let bar = whole_beat / bpb;
    let beat = (whole_beat % bpb) as u32;
    let sub_beat_phase = (total_beats - (whole_beat as f64)).clamp(0.0, 1.0 - 1e-7) as f32;
    MusicalPosition {
        sample_pos,
        bar,
        beat,
        sub_beat_phase,
    }
}

fn snap_beat_to_sample(beat_index: u64, samples_per_beat: f64) -> u64 {
    let raw = (beat_index as f64) * samples_per_beat;
    if (raw - raw.round()).abs() < 1e-9 {
        raw.round() as u64
    } else {
        raw.ceil() as u64
    }
}

fn ms_to_samples(ms: f32, sample_rate: u32) -> u64 {
    if !ms.is_finite() || ms <= 0.0 {
        return 0;
    }
    ((f64::from(ms) * 0.001) * f64::from(sample_rate)).round() as u64
}

#[inline]
fn slew_towards(current: f32, target: f32, max_step: f32) -> f32 {
    let delta = target - current;
    if delta.abs() <= max_step {
        target
    } else {
        current + delta.signum() * max_step
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn constant_stem(role: StemRole, val: f32, len: usize, rule: StemMixRule) -> MusicStem {
        MusicStem::new(role, Arc::new(vec![[val, val]; len]), rule)
    }

    fn sine_stem(role: StemRole, freq_hz: f32, len: usize, rule: StemMixRule) -> MusicStem {
        let mut pcm = Vec::with_capacity(len);
        for i in 0..len {
            let s = (i as f32 * freq_hz * std::f32::consts::TAU / 48_000.0).sin() * 0.4;
            pcm.push([s, s]);
        }
        MusicStem::new(role, Arc::new(pcm), rule)
    }

    #[test]
    fn musical_grid_tracks_bar_beat_and_sub_beat_phase_exactly() {
        // 120 BPM @ 48,000 Hz = 24,000 samples/beat, 96,000 samples/bar (4/4)
        let director = ImuseDirector::new(48_000, 120.0, 4).expect("valid director");

        let p0 = director.musical_position_at(0);
        assert_eq!(p0.bar, 0);
        assert_eq!(p0.beat, 0);
        assert!(p0.sub_beat_phase.abs() < 1e-6);

        let p_mid = director.musical_position_at(12_000);
        assert_eq!(p_mid.bar, 0);
        assert_eq!(p_mid.beat, 0);
        assert!((p_mid.sub_beat_phase - 0.5).abs() < 1e-5);

        let p_bar1_beat2 = director.musical_position_at(96_000 + 2 * 24_000 + 6_000);
        assert_eq!(p_bar1_beat2.bar, 1);
        assert_eq!(p_bar1_beat2.beat, 2);
        assert!((p_bar1_beat2.sub_beat_phase - 0.25).abs() < 1e-5);

        assert_eq!(director.next_beat_sample_after(12_000), 24_000);
        assert_eq!(director.next_bar_sample_after(12_000), 96_000);
    }

    #[test]
    fn quantized_horizontal_transitions_trigger_on_exact_beat_and_bar_boundaries() {
        let mut director = ImuseDirector::new(48_000, 120.0, 4).expect("valid director");
        let explore = MusicCue::new(
            "explore",
            vec![sine_stem(
                StemRole::ExploreStem,
                220.0,
                48_000,
                StemMixRule::always_on(),
            )],
        );
        let combat = MusicCue::new(
            "combat",
            vec![sine_stem(
                StemRole::CombatPercussionStem,
                440.0,
                48_000,
                StemMixRule::always_on(),
            )],
        );
        director.register_cue(explore).expect("register explore");
        director.register_cue(combat).expect("register combat");
        director.start_cue("explore").expect("start explore");

        // Advance 10,000 samples mid-beat (beat 0)
        let mut buf = vec![[0.0; 2]; 10_000];
        director.render_block(&mut buf);
        assert_eq!(director.active_cue_name(), Some("explore"));

        // Request NextBar transition -> must fire at exact sample 96,000 (bar 1, beat 0)
        let trigger_bar = director
            .request_transition(
                "combat",
                TransitionQuantize::NextBar {
                    crossfade_ms: 100.0,
                },
            )
            .expect("request NextBar");
        assert_eq!(trigger_bar, 96_000);

        // Render up to 95,999 -> still explore!
        let mut pre = vec![[0.0; 2]; 86_000];
        director.render_block(&mut pre);
        assert_eq!(director.active_cue_name(), Some("explore"));

        // Next sample crosses 96,000 -> transitions cleanly at exact sample 96,000
        let mut cross = vec![[0.0; 2]; 8_000];
        director.render_block(&mut cross);
        assert_eq!(director.active_cue_name(), Some("combat"));

        let events = director.drain_events();
        assert!(events.iter().any(|ev| matches!(
            ev,
            ImuseEvent::CueTransitionTriggered {
                sample_pos: 96_000,
                musical_pos,
                ..
            } if musical_pos.bar == 1 && musical_pos.beat == 0
        )));

        // Verify ImmediateCrossfade and NextBeat scheduling as well
        let next_beat_sample = director
            .request_transition(
                "explore",
                TransitionQuantize::NextBeat { crossfade_ms: 50.0 },
            )
            .expect("request NextBeat");
        assert_eq!(next_beat_sample, 120_000);

        let imm_sample = director
            .request_transition(
                "explore",
                TransitionQuantize::ImmediateCrossfade { crossfade_ms: 20.0 },
            )
            .expect("request ImmediateCrossfade");
        assert_eq!(imm_sample, director.current_sample_pos());
    }

    #[test]
    fn vertical_stems_fade_and_duck_smoothly_without_clicks() {
        let mut director = ImuseDirector::new(48_000, 120.0, 4).expect("valid director");
        let layered = MusicCue::new(
            "dynamic_dungeon",
            vec![
                constant_stem(StemRole::ExploreStem, 0.25, 4800, StemMixRule::explore()),
                constant_stem(
                    StemRole::StealthPulseStem,
                    0.25,
                    4800,
                    StemMixRule::stealth_pulse(),
                ),
                constant_stem(
                    StemRole::CombatPercussionStem,
                    0.25,
                    4800,
                    StemMixRule::combat_percussion(),
                ),
                constant_stem(
                    StemRole::BossChoirStem,
                    0.25,
                    4800,
                    StemMixRule::boss_choir(),
                ),
            ],
        );
        director.register_cue(layered).expect("register layered");
        director.set_stem_slew_ms(50.0);
        director.set_intensity(0.0);
        director
            .start_cue("dynamic_dungeon")
            .expect("start layered");

        assert!((director.active_stem_gain(StemRole::ExploreStem).unwrap() - 1.0).abs() < 1e-5);
        assert!(director.active_stem_gain(StemRole::BossChoirStem).unwrap() < 1e-5);

        // Jump gameplay intensity instantaneously from 0.0 -> 1.0 and inspect sample-to-sample continuity
        director.set_intensity(1.0);
        let mut out = vec![[0.0; 2]; 4_800]; // 100 ms
        director.render_block(&mut out);

        // Max step delta between adjacent samples must be tiny (zero clicks!)
        let mut max_step_delta = 0.0_f32;
        for w in out.windows(2) {
            let d = (w[1][0] - w[0][0]).abs();
            if d > max_step_delta {
                max_step_delta = d;
            }
        }
        assert!(
            max_step_delta < 0.002,
            "stem fade step delta {max_step_delta} indicates an audible click"
        );

        // ExploreStem ducked smoothly to 0.20 while CombatPercussion + BossChoir reached 1.0
        assert!((director.active_stem_gain(StemRole::ExploreStem).unwrap() - 0.20).abs() < 1e-4);
        assert!(
            (director
                .active_stem_gain(StemRole::CombatPercussionStem)
                .unwrap()
                - 1.0)
                .abs()
                < 1e-4
        );
        assert!((director.active_stem_gain(StemRole::BossChoirStem).unwrap() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn stinger_injection_aligns_to_exact_beat_boundary() {
        let mut director = ImuseDirector::new(48_000, 120.0, 4).expect("valid director");
        let bed = MusicCue::new(
            "silent_bed",
            vec![constant_stem(
                StemRole::ExploreStem,
                0.0,
                48_000,
                StemMixRule::always_on(),
            )],
        );
        director.register_cue(bed).expect("register");
        director.start_cue("silent_bed").expect("start");

        // Advance to sample 5,000 (mid beat 0)
        let mut warmup = vec![[0.0; 2]; 5_000];
        director.render_block(&mut warmup);

        // Trigger stinger aligned to NextBeat -> must fire at exact sample 24,000
        let stinger = StingerClip::new("parry_horn", Arc::new(vec![[0.75, -0.75]; 128]));
        let scheduled = director
            .trigger_stinger(stinger, StingerQuantize::NextBeat)
            .expect("trigger stinger");
        assert_eq!(scheduled, 24_000);

        // Render up to 24,256 samples (covers 5,000..24,256)
        let mut out = vec![[0.0; 2]; 19_256];
        director.render_block(&mut out);

        // Before sample 24,000 (index 19,000 in `out`), stinger is silent
        assert_eq!(out[18_999], [0.0, 0.0]);
        // At exact beat boundary sample 24,000 (index 19,000 in `out`), stinger starts cleanly
        assert_eq!(out[19_000], [0.75, -0.75]);
        assert_eq!(out[19_127], [0.75, -0.75]);
        assert_eq!(out[19_128], [0.0, 0.0]);

        let events = director.drain_events();
        assert!(events.iter().any(|e| matches!(
            e,
            ImuseEvent::StingerFired {
                name,
                sample_pos: 24_000,
                musical_pos
            } if name == "parry_horn" && musical_pos.bar == 0 && musical_pos.beat == 1
        )));
        assert_eq!(director.scheduled_stinger_count(), 0);
    }

    #[test]
    fn stinger_ducks_music_bed_smoothly_and_aligns_next_bar() {
        let mut director = ImuseDirector::new(48_000, 120.0, 4).expect("valid director");
        let bed = MusicCue::new(
            "steady_bed",
            vec![constant_stem(
                StemRole::ExploreStem,
                0.5,
                48_000,
                StemMixRule::always_on(),
            )],
        );
        director.register_cue(bed).expect("register");
        director.start_cue("steady_bed").expect("start");

        // Advance to sample 2,000 (bar 0, beat 0)
        let mut pre = vec![[0.0; 2]; 2_000];
        director.render_block(&mut pre);

        let mut stinger = StingerClip::new("boss_intro", Arc::new(vec![[0.0, 0.0]; 2_400]));
        stinger.music_duck_db = -12.0; // ~0.25 linear ducking
        let bar_sample = director
            .trigger_stinger(stinger, StingerQuantize::NextBar)
            .expect("trigger next bar");
        assert_eq!(bar_sample, 96_000);

        // Render across bar 1 boundary (94,000 samples up to 96,000 + 2,400 + 2,000)
        let mut block = vec![[0.0; 2]; 98_400];
        director.render_block(&mut block);

        // Before bar 1, music bed remains unducked at 0.5
        assert!((block[93_999][0] - 0.5).abs() < 1e-5);
        // After ducking settles during stinger (sample 96_000 + 1500 => index 95_500), bed is ducked near 0.5 * 0.25 = 0.125
        assert!(block[95_500][0] < 0.20);
        // After stinger ends and duck recovers (index 98_399), bed recovers toward 0.5
        assert!(block[98_399][0] > 0.45);
    }
}
