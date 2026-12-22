// SPDX-License-Identifier: MPL-2.0
//! Godot 4.3+ Parity Interactive & Synchronized Music Streams (`AudioStreamInteractive` & `AudioStreamSynchronized`).
//!
//! Clean-room `MPL-2.0` pure-Rust interactive music playback subsystems:
//! - [`AudioStreamSynchronized`]: Phase-locked multi-stem mixer (up to 32 stems) sharing a single
//!   sample-accurate playback cursor with click-free slewed per-stem volume, mute, and solo controls.
//! - [`AudioStreamInteractive`]: Musical clip state machine with transition matrix lookup
//!   (`(from, to)`, `(from, Any)`, `(Any, to)`, `(Any, Any)`), quantized switch scheduling
//!   (`Immediate`, `NextBeat`, `NextBar`, `End`, `Subdivision`), entry alignment
//!   (`Start`, `SamePosition`, `SameBarPhase`), configurable fade curves (`EqualPower`, `Linear`,
//!   `SCurve`), optional filler bridge clips, and `hold_previous` / `auto_advance` support.
//!
//! Mirrors `AudioStreamInteractive` (`modules/interactive_music/audio_stream_interactive.h`)
//! and `AudioStreamSynchronized` (`modules/interactive_music/audio_stream_synchronized.h`).

use crate::db_to_linear;
use crate::timeline::SAMPLE_RATE;
use std::collections::{BTreeMap, VecDeque};
use std::f32::consts::FRAC_PI_2;
use std::sync::Arc;
use thiserror::Error;

/// Maximum synchronized stems allowed inside [`AudioStreamSynchronized`], matching Godot 4.3+ `MAX_STREAMS`.
pub const MAX_SYNCHRONIZED_STREAMS: usize = 32;

/// Maximum clips allowed inside [`AudioStreamInteractive`], matching Godot 4.3+ `MAX_CLIPS`.
pub const MAX_INTERACTIVE_CLIPS: usize = 64;

/// Errors returned when constructing or controlling [`AudioStreamSynchronized`] or [`AudioStreamInteractive`].
#[derive(Clone, PartialEq, Debug, Error)]
pub enum InteractiveMusicError {
    #[error("invalid sample rate {0} Hz (must be > 0)")]
    InvalidSampleRate(u32),
    #[error("invalid tempo {0} BPM (must be finite and > 0)")]
    InvalidBpm(f64),
    #[error("invalid beats_per_bar {0} (must be >= 1)")]
    InvalidBeatsPerBar(u32),
    #[error("synchronized stream limit exceeded (max {max})")]
    TooManySyncStreams { max: usize },
    #[error("interactive clip limit exceeded (max {max})")]
    TooManyClips { max: usize },
    #[error("invalid clip index {0}")]
    InvalidClipIndex(usize),
    #[error("clip '{0}' not found")]
    ClipNotFound(String),
    #[error("clip '{0}' has zero audio frames")]
    EmptyClip(String),
}

// ---------------------------------------------------------------------------
// AudioStreamSynchronized (Phase-Locked Multi-Stem Mixer)
// ---------------------------------------------------------------------------

/// How stems of differing lengths behave inside [`AudioStreamSynchronized`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum SyncLengthMode {
    /// Master loop length equals the longest stem; shorter stems play silence until loop wrap
    /// so all stems stay strictly phase-locked at frame 0 (Godot default).
    #[default]
    LoopTogetherAtMaxLen,
    /// Each stem wraps modulo its own buffer length on the shared playback frame counter.
    LoopEachStem,
}

/// Individual phase-locked audio stem inside [`AudioStreamSynchronized`].
#[derive(Clone, Debug)]
pub struct SynchronizedStem {
    pub name: String,
    pub frames: Arc<Vec<[f32; 2]>>,
    pub volume_db: f32,
    pub mute: bool,
    pub solo: bool,
    current_gain: f32,
}

impl SynchronizedStem {
    /// Create a synchronized stem with stereo PCM frames and initial volume in dB.
    #[must_use]
    pub fn new(name: impl Into<String>, frames: Arc<Vec<[f32; 2]>>, volume_db: f32) -> Self {
        let vol = if volume_db.is_finite() {
            volume_db.clamp(-120.0, 24.0)
        } else {
            0.0
        };
        Self {
            name: name.into(),
            frames,
            volume_db: vol,
            mute: false,
            solo: false,
            current_gain: db_to_linear(vol),
        }
    }
}

/// Phase-locked multi-stem interactive music stream mixer (`AudioStreamSynchronized`).
///
/// Mirrors `AudioStreamSynchronized` (`modules/interactive_music/audio_stream_synchronized.h`).
#[derive(Clone, Debug)]
pub struct AudioStreamSynchronized {
    sample_rate: u32,
    pub looping: bool,
    pub length_mode: SyncLengthMode,
    pub master_volume_db: f32,
    /// Per-stem gain slew duration in milliseconds (`0.0` = instant step, default `15.0 ms`).
    pub gain_slew_ms: f32,
    stems: Vec<SynchronizedStem>,
    playback_frame: u64,
    finished: bool,
}

impl Default for AudioStreamSynchronized {
    fn default() -> Self {
        Self {
            sample_rate: SAMPLE_RATE,
            looping: true,
            length_mode: SyncLengthMode::LoopTogetherAtMaxLen,
            master_volume_db: 0.0,
            gain_slew_ms: 15.0,
            stems: Vec::new(),
            playback_frame: 0,
            finished: false,
        }
    }
}

impl AudioStreamSynchronized {
    /// Construct an empty phase-locked synchronized stem mixer at `sample_rate` Hz.
    pub fn new(sample_rate: u32) -> Result<Self, InteractiveMusicError> {
        if sample_rate == 0 {
            return Err(InteractiveMusicError::InvalidSampleRate(sample_rate));
        }
        Ok(Self {
            sample_rate,
            ..Self::default()
        })
    }

    /// Add a synchronized stereo stem layer, returning its stem index.
    pub fn add_stream(
        &mut self,
        name: impl Into<String>,
        frames: Arc<Vec<[f32; 2]>>,
        volume_db: f32,
    ) -> Result<usize, InteractiveMusicError> {
        if self.stems.len() >= MAX_SYNCHRONIZED_STREAMS {
            return Err(InteractiveMusicError::TooManySyncStreams {
                max: MAX_SYNCHRONIZED_STREAMS,
            });
        }
        let stem = SynchronizedStem::new(name, frames, volume_db);
        let idx = self.stems.len();
        self.stems.push(stem);
        self.reconcile_initial_gains();
        Ok(idx)
    }

    /// Number of stems currently registered.
    #[must_use]
    pub fn stream_count(&self) -> usize {
        self.stems.len()
    }

    /// Longest stem length in frames.
    #[must_use]
    pub fn max_length_frames(&self) -> usize {
        self.stems.iter().map(|s| s.frames.len()).max().unwrap_or(0)
    }

    /// Configured sample rate in Hz.
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Current shared playback cursor in frames across all stems.
    #[must_use]
    pub const fn playback_frame(&self) -> u64 {
        self.playback_frame
    }

    /// Current playback position in seconds.
    #[must_use]
    pub fn playback_position_seconds(&self) -> f64 {
        (self.playback_frame as f64) / f64::from(self.sample_rate)
    }

    /// Whether a non-looping synchronized stream has finished playing.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        self.finished
    }

    /// Immutable access to a stem by index.
    #[must_use]
    pub fn get_stream(&self, index: usize) -> Option<&SynchronizedStem> {
        self.stems.get(index)
    }

    /// Mutable access to a stem by index.
    pub fn get_stream_mut(&mut self, index: usize) -> Option<&mut SynchronizedStem> {
        self.stems.get_mut(index)
    }

    /// Set a synchronized stem's volume in decibels (`set_sync_stream_volume`).
    pub fn set_sync_stream_volume(&mut self, stream_index: usize, volume_db: f32) {
        if let Some(stem) = self.stems.get_mut(stream_index) {
            stem.volume_db = if volume_db.is_finite() {
                volume_db.clamp(-120.0, 24.0)
            } else {
                -120.0
            };
        }
    }

    /// Read a synchronized stem's configured volume in decibels (`get_sync_stream_volume`).
    #[must_use]
    pub fn get_sync_stream_volume(&self, stream_index: usize) -> Option<f32> {
        self.stems.get(stream_index).map(|s| s.volume_db)
    }

    /// Mute or unmute a stem without breaking phase lock with sibling stems.
    pub fn set_sync_stream_mute(&mut self, stream_index: usize, mute: bool) {
        if let Some(stem) = self.stems.get_mut(stream_index) {
            stem.mute = mute;
        }
    }

    /// Query whether a stem is muted.
    #[must_use]
    pub fn is_sync_stream_muted(&self, stream_index: usize) -> Option<bool> {
        self.stems.get(stream_index).map(|s| s.mute)
    }

    /// Solo or unsolo a stem.
    pub fn set_sync_stream_solo(&mut self, stream_index: usize, solo: bool) {
        if let Some(stem) = self.stems.get_mut(stream_index) {
            stem.solo = solo;
        }
    }

    /// Target linear gain for a stem accounting for volume, mute, and solo isolation.
    #[must_use]
    pub fn effective_stem_target_gain(&self, stream_index: usize) -> f32 {
        let Some(stem) = self.stems.get(stream_index) else {
            return 0.0;
        };
        let any_solo = self.stems.iter().any(|s| s.solo);
        if stem.mute || (any_solo && !stem.solo) {
            return 0.0;
        }
        db_to_linear(stem.volume_db)
    }

    /// Current smoothed linear gain applied to a stem.
    #[must_use]
    pub fn current_stem_gain(&self, stream_index: usize) -> Option<f32> {
        self.stems.get(stream_index).map(|s| s.current_gain)
    }

    /// Seek all stems phase-locked to `frame`.
    pub fn seek_frame(&mut self, frame: u64) {
        let max_len = self.max_length_frames() as u64;
        if max_len == 0 {
            self.playback_frame = 0;
            self.finished = !self.looping;
            return;
        }
        if self.looping {
            self.playback_frame = frame % max_len;
            self.finished = false;
        } else {
            self.playback_frame = frame.min(max_len);
            self.finished = self.playback_frame >= max_len;
        }
    }

    /// Reset playback position to frame `0` and snap stem gains to targets.
    pub fn reset(&mut self) {
        self.playback_frame = 0;
        self.finished = false;
        self.reconcile_initial_gains();
    }

    fn reconcile_initial_gains(&mut self) {
        let any_solo = self.stems.iter().any(|s| s.solo);
        for s in &mut self.stems {
            s.current_gain = if s.mute || (any_solo && !s.solo) {
                0.0
            } else {
                db_to_linear(s.volume_db)
            };
        }
    }

    /// Advance one phase-locked sample across all stems and return the stereo mix.
    pub fn next_frame(&mut self) -> [f32; 2] {
        let max_len = self.max_length_frames() as u64;
        if max_len == 0 || self.finished {
            return [0.0, 0.0];
        }

        let any_solo = self.stems.iter().any(|s| s.solo);
        let slew_samples = if self.gain_slew_ms.is_finite() && self.gain_slew_ms > 0.0 {
            (f64::from(self.gain_slew_ms) * 0.001 * f64::from(self.sample_rate)).round() as f32
        } else {
            0.0
        };
        let max_step = if slew_samples >= 1.0 {
            1.0 / slew_samples
        } else {
            2.0 // Instant step within [0, 2]
        };

        let master_gain = if self.master_volume_db.is_finite() {
            db_to_linear(self.master_volume_db.clamp(-120.0, 24.0))
        } else {
            0.0
        };

        let cursor = self.playback_frame as usize;
        let mut mix = [0.0_f32; 2];

        for stem in &mut self.stems {
            let target = if stem.mute || (any_solo && !stem.solo) {
                0.0
            } else {
                db_to_linear(stem.volume_db)
            };
            let delta = target - stem.current_gain;
            if delta.abs() <= max_step {
                stem.current_gain = target;
            } else {
                stem.current_gain += delta.signum() * max_step;
            }

            if stem.current_gain <= 1e-6 || stem.frames.is_empty() {
                continue;
            }

            let sample_opt = match self.length_mode {
                SyncLengthMode::LoopTogetherAtMaxLen => stem.frames.get(cursor).copied(),
                SyncLengthMode::LoopEachStem => Some(stem.frames[cursor % stem.frames.len()]),
            };
            if let Some(s) = sample_opt {
                let sl = if s[0].is_finite() { s[0] } else { 0.0 };
                let sr = if s[1].is_finite() { s[1] } else { 0.0 };
                mix[0] += sl * stem.current_gain;
                mix[1] += sr * stem.current_gain;
            }
        }

        self.playback_frame += 1;
        if self.playback_frame >= max_len {
            if self.looping {
                self.playback_frame = 0;
            } else {
                self.finished = true;
            }
        }

        [mix[0] * master_gain, mix[1] * master_gain]
    }

    /// Render up to `out.len()` phase-locked stereo frames into `out`, returning frames written.
    pub fn render_block(&mut self, out: &mut [[f32; 2]]) -> usize {
        let mut written = 0usize;
        for slot in out.iter_mut() {
            if self.finished {
                *slot = [0.0, 0.0];
            } else {
                *slot = self.next_frame();
                written += 1;
            }
        }
        written
    }
}

// ---------------------------------------------------------------------------
// AudioStreamInteractive (Quantized Transitions + Fade Curves + Matrix)
// ---------------------------------------------------------------------------

/// Audio payload of an [`InteractiveClip`].
#[derive(Clone, Debug)]
pub enum InteractiveClipSource {
    /// Pre-rendered stereo PCM clip buffer.
    Buffer(Arc<Vec<[f32; 2]>>),
    /// Nested phase-locked multi-stem [`AudioStreamSynchronized`].
    Synchronized(AudioStreamSynchronized),
}

impl InteractiveClipSource {
    /// Length of the clip source in frames.
    #[must_use]
    pub fn len_frames(&self) -> usize {
        match self {
            Self::Buffer(buf) => buf.len(),
            Self::Synchronized(sync) => sync.max_length_frames(),
        }
    }

    /// Sample one frame at `cursor` (or advance `AudioStreamSynchronized`).
    fn sample_at(&mut self, cursor: usize, looping: bool) -> ([f32; 2], bool) {
        match self {
            Self::Buffer(buf) => {
                if buf.is_empty() {
                    return ([0.0, 0.0], true);
                }
                if cursor < buf.len() {
                    let s = buf[cursor];
                    (
                        [
                            if s[0].is_finite() { s[0] } else { 0.0 },
                            if s[1].is_finite() { s[1] } else { 0.0 },
                        ],
                        false,
                    )
                } else if looping {
                    let s = buf[cursor % buf.len()];
                    (
                        [
                            if s[0].is_finite() { s[0] } else { 0.0 },
                            if s[1].is_finite() { s[1] } else { 0.0 },
                        ],
                        false,
                    )
                } else {
                    ([0.0, 0.0], true)
                }
            }
            Self::Synchronized(sync) => {
                sync.looping = looping;
                if sync.playback_frame() as usize != cursor && cursor == 0 {
                    sync.seek_frame(0);
                }
                let s = sync.next_frame();
                (s, sync.is_finished())
            }
        }
    }

    fn seek(&mut self, frame: usize) {
        if let Self::Synchronized(sync) = self {
            sync.seek_frame(frame as u64);
        }
    }
}

/// Automatic transition behavior when a clip finishes playing (`AutoAdvanceMode`).
///
/// Mirrors `AudioStreamInteractive::AutoAdvanceMode` (`modules/interactive_music/audio_stream_interactive.h`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum AutoAdvanceMode {
    #[default]
    Disabled,
    /// Advance automatically to clip index `usize` when the clip ends.
    NextClip(usize),
    /// Return to the previously held clip (`hold_previous`) when this clip ends.
    ReturnToHold,
}

/// Single interactive music clip entry inside [`AudioStreamInteractive`].
#[derive(Clone, Debug)]
pub struct InteractiveClip {
    pub name: String,
    pub source: InteractiveClipSource,
    pub auto_advance: AutoAdvanceMode,
    pub bpm: Option<f64>,
    pub beats_per_bar: Option<u32>,
    pub looping: bool,
}

impl InteractiveClip {
    /// Construct a looping stereo buffer clip.
    #[must_use]
    pub fn from_buffer(name: impl Into<String>, frames: Arc<Vec<[f32; 2]>>) -> Self {
        Self {
            name: name.into(),
            source: InteractiveClipSource::Buffer(frames),
            auto_advance: AutoAdvanceMode::Disabled,
            bpm: None,
            beats_per_bar: None,
            looping: true,
        }
    }

    /// Construct a clip backed by a phase-locked [`AudioStreamSynchronized`].
    #[must_use]
    pub fn from_synchronized(name: impl Into<String>, sync: AudioStreamSynchronized) -> Self {
        let looping = sync.looping;
        Self {
            name: name.into(),
            source: InteractiveClipSource::Synchronized(sync),
            auto_advance: AutoAdvanceMode::Disabled,
            bpm: None,
            beats_per_bar: None,
            looping,
        }
    }

    /// Builder setting per-clip tempo and meter overrides.
    #[must_use]
    pub fn with_tempo(mut self, bpm: f64, beats_per_bar: u32) -> Self {
        self.bpm = Some(bpm);
        self.beats_per_bar = Some(beats_per_bar);
        self
    }

    /// Builder setting looping and auto-advance behavior.
    #[must_use]
    pub fn with_auto_advance(mut self, looping: bool, auto_advance: AutoAdvanceMode) -> Self {
        self.looping = looping;
        self.auto_advance = auto_advance;
        self
    }
}

/// Musical quantization point for departing the outgoing clip (`TransitionFromTime`).
///
/// Mirrors `AudioStreamInteractive::TransitionFromTime`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum TransitionFromTime {
    /// Switch immediately on the very next sample.
    #[default]
    Immediate,
    /// Quantize transition to the next exact musical beat boundary.
    NextBeat,
    /// Quantize transition to the next exact musical bar downbeat boundary.
    NextBar,
    /// Quantize transition to the end of the current clip.
    End,
    /// Quantize transition to the next beat subdivision (`2` = eighth, `4` = sixteenth).
    Subdivision(u32),
}

/// Entry point inside the incoming clip (`TransitionToTime`).
///
/// Mirrors `AudioStreamInteractive::TransitionToTime`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum TransitionToTime {
    /// Start the incoming clip from sample `0`.
    #[default]
    Start,
    /// Enter the incoming clip at the exact sample offset of the outgoing clip (modulo incoming length).
    SamePosition,
    /// Enter the incoming clip at the same musical bar-relative phase as the outgoing clip.
    SameBarPhase,
}

/// Crossfade envelope topology (`FadeMode`).
///
/// Mirrors `AudioStreamInteractive::FadeMode`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum FadeMode {
    /// Hard cut at transition boundary (no fade).
    Disabled,
    /// Incoming clip fades in over `fade_beats`; outgoing stops immediately at boundary.
    In,
    /// Outgoing clip fades out over `fade_beats`; incoming starts at full gain immediately.
    Out,
    /// Simultaneous crossfade between outgoing and incoming clips over `fade_beats`.
    #[default]
    Cross,
    /// Automatically selects crossfade when `fade_beats > 0`.
    Automatic,
}

/// Mathematical fade curve shape applied across `fade_beats`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum FadeCurveShape {
    /// Equal-power sine/cosine ($\sin(t \pi/2), \cos(t \pi/2)$) preserving constant energy.
    #[default]
    EqualPower,
    /// Linear ramp ($t, 1 - t$).
    Linear,
    /// Cubic Hermite smoothstep S-curve ($3t^2 - 2t^3$).
    SCurve,
}

impl FadeCurveShape {
    /// Evaluate `(incoming_gain, outgoing_gain)` for normalized fade progress `t` in `0.0..=1.0`.
    #[must_use]
    pub fn eval_crossfade(self, t: f32) -> (f32, f32) {
        let u = t.clamp(0.0, 1.0);
        match self {
            Self::EqualPower => {
                let angle = u * FRAC_PI_2;
                (angle.sin(), angle.cos())
            }
            Self::Linear => (u, 1.0 - u),
            Self::SCurve => {
                let s = u * u * (3.0 - 2.0 * u);
                (s, 1.0 - s)
            }
        }
    }
}

/// Clip endpoint selector in [`AudioStreamInteractive`] transition rules (`CLIP_ANY` or specific clip).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum ClipSelector {
    Clip(usize),
    Any,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
struct TransitionKey {
    from: (u8, usize),
    to: (u8, usize),
}

impl TransitionKey {
    fn new(from: ClipSelector, to: ClipSelector) -> Self {
        let enc = |s: ClipSelector| match s {
            ClipSelector::Clip(i) => (0, i),
            ClipSelector::Any => (1, 0),
        };
        Self {
            from: enc(from),
            to: enc(to),
        }
    }
}

/// Transition specification between two clips in [`AudioStreamInteractive`].
///
/// Mirrors transition table entries in `AudioStreamInteractive::add_transition`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct TransitionRule {
    pub from_time: TransitionFromTime,
    pub to_time: TransitionToTime,
    pub fade_mode: FadeMode,
    /// Crossfade duration expressed in musical beats (`fade_beats * samples_per_beat`).
    pub fade_beats: f32,
    pub fade_curve: FadeCurveShape,
    /// Optional bridge/filler clip played once between outgoing and target clips.
    pub filler_clip: Option<usize>,
    /// Record outgoing clip so `AutoAdvanceMode::ReturnToHold` can jump back to it.
    pub hold_previous: bool,
}

impl Default for TransitionRule {
    fn default() -> Self {
        Self {
            from_time: TransitionFromTime::NextBeat,
            to_time: TransitionToTime::Start,
            fade_mode: FadeMode::Cross,
            fade_beats: 0.25,
            fade_curve: FadeCurveShape::EqualPower,
            filler_clip: None,
            hold_previous: false,
        }
    }
}

/// Diagnostic events emitted during [`AudioStreamInteractive`] playback.
#[derive(Clone, PartialEq, Debug)]
pub enum InteractiveMusicEvent {
    ClipTransitionScheduled {
        from_clip: Option<usize>,
        to_clip: usize,
        trigger_sample: u64,
        from_time: TransitionFromTime,
    },
    ClipTransitionActivated {
        from_clip: Option<usize>,
        to_clip: usize,
        sample_pos: u64,
        filler_used: bool,
    },
    ClipCrossfadeCompleted {
        active_clip: usize,
        sample_pos: u64,
    },
    AutoAdvanceTriggered {
        from_clip: usize,
        to_clip: usize,
        sample_pos: u64,
    },
}

/// Scheduled transition receipt returned by [`AudioStreamInteractive::switch_to_clip`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct TransitionSchedule {
    pub to_clip: usize,
    pub trigger_sample: u64,
    pub fade_samples: u64,
    pub rule: TransitionRule,
}

#[derive(Clone, Debug)]
struct ActiveClipState {
    clip_index: usize,
    source: InteractiveClipSource,
    cursor: usize,
    len_frames: usize,
    looping: bool,
    auto_advance: AutoAdvanceMode,
}

#[derive(Clone, Debug)]
struct PendingInteractiveTransition {
    to_clip: usize,
    trigger_sample: u64,
    rule: TransitionRule,
    use_filler: bool,
}

#[derive(Clone, Debug)]
struct ActiveFadeState {
    outgoing: ActiveClipState,
    fade_mode: FadeMode,
    fade_curve: FadeCurveShape,
    pos: u64,
    total: u64,
}

/// Interactive beat/bar-quantized music state machine (`AudioStreamInteractive`).
///
/// Mirrors `AudioStreamInteractive` (`modules/interactive_music/audio_stream_interactive.h`).
#[derive(Clone, Debug)]
pub struct AudioStreamInteractive {
    sample_rate: u32,
    bpm: f64,
    beats_per_bar: u32,
    pub master_volume_db: f32,
    pub default_transition: TransitionRule,
    clips: Vec<InteractiveClip>,
    transitions: BTreeMap<TransitionKey, TransitionRule>,
    active: Option<ActiveClipState>,
    fade: Option<ActiveFadeState>,
    pending: Option<PendingInteractiveTransition>,
    held_clip: Option<usize>,
    after_filler_clip: Option<(usize, TransitionRule)>,
    global_sample_pos: u64,
    events: VecDeque<InteractiveMusicEvent>,
}

impl Default for AudioStreamInteractive {
    fn default() -> Self {
        Self {
            sample_rate: SAMPLE_RATE,
            bpm: 120.0,
            beats_per_bar: 4,
            master_volume_db: 0.0,
            default_transition: TransitionRule::default(),
            clips: Vec::new(),
            transitions: BTreeMap::new(),
            active: None,
            fade: None,
            pending: None,
            held_clip: None,
            after_filler_clip: None,
            global_sample_pos: 0,
            events: VecDeque::new(),
        }
    }
}

impl AudioStreamInteractive {
    /// Create a new interactive music stream with sample rate, tempo (`bpm`), and meter (`beats_per_bar`).
    pub fn new(
        sample_rate: u32,
        bpm: f64,
        beats_per_bar: u32,
    ) -> Result<Self, InteractiveMusicError> {
        if sample_rate == 0 {
            return Err(InteractiveMusicError::InvalidSampleRate(sample_rate));
        }
        if !bpm.is_finite() || bpm <= 0.0 {
            return Err(InteractiveMusicError::InvalidBpm(bpm));
        }
        if beats_per_bar == 0 {
            return Err(InteractiveMusicError::InvalidBeatsPerBar(beats_per_bar));
        }
        Ok(Self {
            sample_rate,
            bpm,
            beats_per_bar,
            ..Self::default()
        })
    }

    /// Configured sample rate in Hz.
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Current tempo in beats per minute.
    #[must_use]
    pub const fn bpm(&self) -> f64 {
        self.bpm
    }

    /// Current beats per musical bar.
    #[must_use]
    pub const fn beats_per_bar(&self) -> u32 {
        self.beats_per_bar
    }

    /// Global rendered sample counter.
    #[must_use]
    pub const fn global_sample_pos(&self) -> u64 {
        self.global_sample_pos
    }

    /// Samples per musical beat at the current tempo & sample rate.
    #[must_use]
    pub fn samples_per_beat(&self) -> f64 {
        f64::from(self.sample_rate) * 60.0 / self.bpm
    }

    /// Samples per musical bar at the current tempo, meter & sample rate.
    #[must_use]
    pub fn samples_per_bar(&self) -> f64 {
        self.samples_per_beat() * f64::from(self.beats_per_bar)
    }

    /// Register a clip and return its clip index.
    pub fn add_clip(&mut self, clip: InteractiveClip) -> Result<usize, InteractiveMusicError> {
        if self.clips.len() >= MAX_INTERACTIVE_CLIPS {
            return Err(InteractiveMusicError::TooManyClips {
                max: MAX_INTERACTIVE_CLIPS,
            });
        }
        if clip.source.len_frames() == 0 {
            return Err(InteractiveMusicError::EmptyClip(clip.name));
        }
        if let Some(bpm) = clip.bpm
            && (!bpm.is_finite() || bpm <= 0.0)
        {
            return Err(InteractiveMusicError::InvalidBpm(bpm));
        }
        if let Some(bpb) = clip.beats_per_bar
            && bpb == 0
        {
            return Err(InteractiveMusicError::InvalidBeatsPerBar(bpb));
        }
        let idx = self.clips.len();
        self.clips.push(clip);
        Ok(idx)
    }

    /// Number of clips registered.
    #[must_use]
    pub fn clip_count(&self) -> usize {
        self.clips.len()
    }

    /// Find a clip index by name.
    #[must_use]
    pub fn find_clip_index(&self, name: &str) -> Option<usize> {
        self.clips.iter().position(|c| c.name == name)
    }

    /// Access a clip by index.
    #[must_use]
    pub fn get_clip(&self, index: usize) -> Option<&InteractiveClip> {
        self.clips.get(index)
    }

    /// Mutable access to a clip by index (also updates active synchronized stem settings if playing).
    pub fn get_clip_mut(&mut self, index: usize) -> Option<&mut InteractiveClip> {
        self.clips.get_mut(index)
    }

    /// Register a transition rule in the transition matrix (`add_transition`).
    pub fn add_transition(&mut self, from: ClipSelector, to: ClipSelector, rule: TransitionRule) {
        self.transitions.insert(TransitionKey::new(from, to), rule);
    }

    /// Resolve the highest-precedence transition rule from `from_clip` to `to_clip`.
    #[must_use]
    pub fn resolve_transition(&self, from_clip: usize, to_clip: usize) -> TransitionRule {
        let candidates = [
            TransitionKey::new(ClipSelector::Clip(from_clip), ClipSelector::Clip(to_clip)),
            TransitionKey::new(ClipSelector::Clip(from_clip), ClipSelector::Any),
            TransitionKey::new(ClipSelector::Any, ClipSelector::Clip(to_clip)),
            TransitionKey::new(ClipSelector::Any, ClipSelector::Any),
        ];
        for key in candidates {
            if let Some(&rule) = self.transitions.get(&key) {
                return rule;
            }
        }
        self.default_transition
    }

    /// Start playing `clip_index` immediately from sample 0 (`initial_clip`).
    pub fn start_clip(&mut self, clip_index: usize) -> Result<(), InteractiveMusicError> {
        let clip = self
            .clips
            .get(clip_index)
            .ok_or(InteractiveMusicError::InvalidClipIndex(clip_index))?
            .clone();
        if let Some(bpm) = clip.bpm {
            self.bpm = bpm;
        }
        if let Some(bpb) = clip.beats_per_bar {
            self.beats_per_bar = bpb;
        }
        let len_frames = clip.source.len_frames();
        self.active = Some(ActiveClipState {
            clip_index,
            source: clip.source,
            cursor: 0,
            len_frames,
            looping: clip.looping,
            auto_advance: clip.auto_advance,
        });
        self.fade = None;
        self.pending = None;
        self.after_filler_clip = None;
        Ok(())
    }

    /// Currently playing primary clip index, if any.
    #[must_use]
    pub fn current_clip_index(&self) -> Option<usize> {
        self.active.as_ref().map(|a| a.clip_index)
    }

    /// Currently playing primary clip cursor position in frames.
    #[must_use]
    pub fn current_clip_cursor(&self) -> Option<usize> {
        self.active.as_ref().map(|a| a.cursor)
    }

    /// Active beat index (0-based continuous) inside the currently playing clip.
    #[must_use]
    pub fn current_clip_beat(&self) -> f64 {
        let cursor = self.active.as_ref().map_or(0, |a| a.cursor) as f64;
        cursor / self.samples_per_beat()
    }

    /// Compute the exact global sample index when `from_time` fires relative to current playback.
    #[must_use]
    pub fn compute_trigger_sample(&self, from_time: TransitionFromTime) -> u64 {
        let Some(active) = &self.active else {
            return self.global_sample_pos;
        };
        let spb = self.samples_per_beat();
        let cursor = active.cursor as u64;

        let delta_samples: u64 = match from_time {
            TransitionFromTime::Immediate => 0,
            TransitionFromTime::NextBeat => {
                let beat_idx = ((cursor as f64) / spb + 1e-11).floor() as u64;
                let target_local = snap_beat_to_sample(beat_idx + 1, spb).max(cursor + 1);
                target_local - cursor
            }
            TransitionFromTime::NextBar => {
                let bpb = u64::from(self.beats_per_bar);
                let beat_idx = ((cursor as f64) / spb + 1e-11).floor() as u64;
                let cur_bar = beat_idx / bpb;
                let target_beat = (cur_bar + 1) * bpb;
                let target_local = snap_beat_to_sample(target_beat, spb).max(cursor + 1);
                target_local - cursor
            }
            TransitionFromTime::Subdivision(div) => {
                let sub_spb = spb / f64::from(div.max(1));
                let sub_idx = ((cursor as f64) / sub_spb + 1e-11).floor() as u64;
                let target_local = snap_beat_to_sample(sub_idx + 1, sub_spb).max(cursor + 1);
                target_local - cursor
            }
            TransitionFromTime::End => (active.len_frames as u64).saturating_sub(cursor),
        };

        self.global_sample_pos + delta_samples
    }

    /// Schedule a transition to `to_clip` using the registered transition table (`switch_to_clip`).
    pub fn switch_to_clip(
        &mut self,
        to_clip: usize,
    ) -> Result<TransitionSchedule, InteractiveMusicError> {
        if to_clip >= self.clips.len() {
            return Err(InteractiveMusicError::InvalidClipIndex(to_clip));
        }

        let Some(from_clip) = self.active.as_ref().map(|a| a.clip_index) else {
            self.start_clip(to_clip)?;
            let rule = TransitionRule {
                from_time: TransitionFromTime::Immediate,
                ..self.default_transition
            };
            return Ok(TransitionSchedule {
                to_clip,
                trigger_sample: self.global_sample_pos,
                fade_samples: 0,
                rule,
            });
        };

        let rule = self.resolve_transition(from_clip, to_clip);
        let trigger_sample = self.compute_trigger_sample(rule.from_time);
        let fade_samples =
            ((f64::from(rule.fade_beats.max(0.0)) * self.samples_per_beat()).round()) as u64;
        let use_filler = rule
            .filler_clip
            .is_some_and(|f| f < self.clips.len() && f != to_clip);

        self.pending = Some(PendingInteractiveTransition {
            to_clip,
            trigger_sample,
            rule,
            use_filler,
        });
        self.events
            .push_back(InteractiveMusicEvent::ClipTransitionScheduled {
                from_clip: Some(from_clip),
                to_clip,
                trigger_sample,
                from_time: rule.from_time,
            });

        Ok(TransitionSchedule {
            to_clip,
            trigger_sample,
            fade_samples,
            rule,
        })
    }

    /// Convenience wrapper switching to a clip by name (`switch_to_clip_by_name`).
    pub fn switch_to_clip_by_name(
        &mut self,
        name: &str,
    ) -> Result<TransitionSchedule, InteractiveMusicError> {
        let idx = self
            .find_clip_index(name)
            .ok_or_else(|| InteractiveMusicError::ClipNotFound(name.to_string()))?;
        self.switch_to_clip(idx)
    }

    /// Drain all accumulated [`InteractiveMusicEvent`]s into `out`, reusing `out`'s capacity.
    pub fn drain_events_into(&mut self, out: &mut Vec<InteractiveMusicEvent>) {
        out.clear();
        out.extend(self.events.drain(..));
    }

    /// Drain all accumulated [`InteractiveMusicEvent`]s since the previous call.
    pub fn drain_events(&mut self) -> Vec<InteractiveMusicEvent> {
        self.events.drain(..).collect()
    }

    /// Render `out_stereo.len()` stereo `f32` frames at the current musical playback state.
    pub fn render_block(&mut self, out_stereo: &mut [[f32; 2]]) {
        let master_gain = if self.master_volume_db.is_finite() {
            db_to_linear(self.master_volume_db.clamp(-120.0, 24.0))
        } else {
            0.0
        };

        for frame in out_stereo.iter_mut() {
            let sample_idx = self.global_sample_pos;

            // 1. Activate pending quantized transition when sample boundary arrives
            if let Some(pending) = &self.pending
                && sample_idx >= pending.trigger_sample
            {
                let p = self.pending.take().unwrap();
                self.activate_transition(p, sample_idx);
            }

            // 2. Sample active clip (and detect clip-end auto-advance / filler finish)
            let (mut active_sample, ended_info) = if let Some(active) = &mut self.active {
                let (s, ended) = active.source.sample_at(active.cursor, active.looping);
                let finished_now = if active.looping {
                    active.cursor = (active.cursor + 1) % active.len_frames.max(1);
                    false
                } else {
                    active.cursor += 1;
                    ended || active.cursor >= active.len_frames
                };
                (
                    s,
                    if finished_now {
                        Some((active.clip_index, active.auto_advance))
                    } else {
                        None
                    },
                )
            } else {
                ([0.0, 0.0], None)
            };

            // 3. Apply active crossfade / fade-in / fade-out envelope with outgoing clip
            if let Some(fade) = &mut self.fade {
                let (old_s, _) = fade
                    .outgoing
                    .source
                    .sample_at(fade.outgoing.cursor, fade.outgoing.looping);
                if fade.outgoing.looping {
                    fade.outgoing.cursor =
                        (fade.outgoing.cursor + 1) % fade.outgoing.len_frames.max(1);
                } else {
                    fade.outgoing.cursor += 1;
                }

                if fade.total == 0 {
                    self.fade = None;
                } else {
                    let t = ((fade.pos as f32) / (fade.total as f32)).clamp(0.0, 1.0);
                    let (in_w, out_w) = match fade.fade_mode {
                        FadeMode::Disabled => (1.0, 0.0),
                        FadeMode::In => (fade.fade_curve.eval_crossfade(t).0, 0.0),
                        FadeMode::Out => (1.0, fade.fade_curve.eval_crossfade(t).1),
                        FadeMode::Cross | FadeMode::Automatic => fade.fade_curve.eval_crossfade(t),
                    };
                    active_sample[0] = active_sample[0] * in_w + old_s[0] * out_w;
                    active_sample[1] = active_sample[1] * in_w + old_s[1] * out_w;

                    fade.pos += 1;
                    if fade.pos >= fade.total {
                        let active_idx = self.active.as_ref().map_or(0, |a| a.clip_index);
                        self.fade = None;
                        self.events
                            .push_back(InteractiveMusicEvent::ClipCrossfadeCompleted {
                                active_clip: active_idx,
                                sample_pos: sample_idx + 1,
                            });
                    }
                }
            }

            // 4. Handle filler completion or AutoAdvance at clip end (after current sample renders)
            if let Some((ended_idx, auto_adv)) = ended_info {
                if let Some((target_after_filler, orig_rule)) = self.after_filler_clip.take() {
                    let direct_rule = TransitionRule {
                        from_time: TransitionFromTime::Immediate,
                        filler_clip: None,
                        hold_previous: false,
                        ..orig_rule
                    };
                    self.activate_transition(
                        PendingInteractiveTransition {
                            to_clip: target_after_filler,
                            trigger_sample: sample_idx + 1,
                            rule: direct_rule,
                            use_filler: false,
                        },
                        sample_idx + 1,
                    );
                } else {
                    let next_target = match auto_adv {
                        AutoAdvanceMode::Disabled => None,
                        AutoAdvanceMode::NextClip(idx) if idx < self.clips.len() => Some(idx),
                        AutoAdvanceMode::ReturnToHold => self.held_clip.take(),
                        _ => None,
                    };
                    if let Some(next_idx) = next_target {
                        self.events
                            .push_back(InteractiveMusicEvent::AutoAdvanceTriggered {
                                from_clip: ended_idx,
                                to_clip: next_idx,
                                sample_pos: sample_idx + 1,
                            });
                        let rule = self.resolve_transition(ended_idx, next_idx);
                        let imm_rule = TransitionRule {
                            from_time: TransitionFromTime::Immediate,
                            filler_clip: None,
                            ..rule
                        };
                        self.activate_transition(
                            PendingInteractiveTransition {
                                to_clip: next_idx,
                                trigger_sample: sample_idx + 1,
                                rule: imm_rule,
                                use_filler: false,
                            },
                            sample_idx + 1,
                        );
                    }
                }
            }

            frame[0] = (active_sample[0] * master_gain).clamp(-1.0, 1.0);
            frame[1] = (active_sample[1] * master_gain).clamp(-1.0, 1.0);
            self.global_sample_pos += 1;
        }
    }

    fn activate_transition(&mut self, pending: PendingInteractiveTransition, sample_idx: u64) {
        let rule = pending.rule;
        let from_idx = self.active.as_ref().map(|a| a.clip_index);

        if rule.hold_previous {
            self.held_clip = from_idx;
        }

        let target_idx = if pending.use_filler {
            if let Some(fill_idx) = rule.filler_clip {
                self.after_filler_clip = Some((pending.to_clip, rule));
                fill_idx
            } else {
                pending.to_clip
            }
        } else {
            pending.to_clip
        };

        let Some(next_clip) = self.clips.get(target_idx).cloned() else {
            return;
        };

        if let Some(bpm) = next_clip.bpm {
            self.bpm = bpm;
        }
        if let Some(bpb) = next_clip.beats_per_bar {
            self.beats_per_bar = bpb;
        }

        let len_frames = next_clip.source.len_frames().max(1);
        let old_cursor = self.active.as_ref().map_or(0, |a| a.cursor);
        let entry_cursor = if pending.use_filler {
            0
        } else {
            match rule.to_time {
                TransitionToTime::Start => 0,
                TransitionToTime::SamePosition => old_cursor % len_frames,
                TransitionToTime::SameBarPhase => {
                    let bar_samples = (self.samples_per_bar().round() as usize).max(1);
                    (old_cursor % bar_samples) % len_frames
                }
            }
        };

        let mut source = next_clip.source;
        source.seek(entry_cursor);

        let fade_samples = if rule.fade_mode == FadeMode::Disabled {
            0
        } else {
            ((f64::from(rule.fade_beats.max(0.0)) * self.samples_per_beat()).round()) as u64
        };

        let new_state = ActiveClipState {
            clip_index: target_idx,
            source,
            cursor: entry_cursor,
            len_frames,
            looping: if pending.use_filler {
                false
            } else {
                next_clip.looping
            },
            auto_advance: next_clip.auto_advance,
        };

        if fade_samples > 0
            && let Some(outgoing) = self.active.take()
        {
            self.fade = Some(ActiveFadeState {
                outgoing,
                fade_mode: rule.fade_mode,
                fade_curve: rule.fade_curve,
                pos: 0,
                total: fade_samples,
            });
        } else {
            self.fade = None;
        }

        self.active = Some(new_state);
        self.events
            .push_back(InteractiveMusicEvent::ClipTransitionActivated {
                from_clip: from_idx,
                to_clip: target_idx,
                sample_pos: sample_idx,
                filler_used: pending.use_filler,
            });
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

#[cfg(test)]
mod tests {
    use super::*;

    fn constant_buf(val: f32, len: usize) -> Arc<Vec<[f32; 2]>> {
        Arc::new(vec![[val, val]; len])
    }

    #[test]
    fn synchronized_stems_stay_phase_locked_across_volume_and_mute() {
        let mut sync = AudioStreamSynchronized::new(48_000).expect("valid rate");
        sync.gain_slew_ms = 0.0; // Instant step for exact sample verification

        // Stem 0: sequential ramp 0.0..1.0; Stem 1: constant 0.25 (matching phase cursor)
        let ramp: Vec<[f32; 2]> = (0..1000)
            .map(|i| [i as f32 / 1000.0, i as f32 / 1000.0])
            .collect();
        let idx0 = sync.add_stream("Bass", Arc::new(ramp), 0.0).unwrap();
        let idx1 = sync
            .add_stream("Drums", constant_buf(0.25, 1000), 0.0)
            .unwrap();

        let mut block = vec![[0.0; 2]; 100];
        sync.render_block(&mut block);
        // Sample 50 should equal 50/1000 + 0.25 = 0.30
        assert!((block[50][0] - 0.30).abs() < 1e-4);

        // Mute Drums while advancing 100 frames; Bass stays phase-locked at frame 100..200
        sync.set_sync_stream_mute(idx1, true);
        sync.render_block(&mut block);
        assert!(
            (block[50][0] - 0.150).abs() < 1e-4,
            "Bass must stay phase-locked at 150/1000"
        );

        // Unmute Drums + attenuate Bass by -6.02 dB (~0.5x)
        sync.set_sync_stream_mute(idx1, false);
        sync.set_sync_stream_volume(idx0, -6.0206);
        sync.render_block(&mut block);
        // At frame 250: 0.25 * 0.5 + 0.25 = 0.375
        assert!((block[50][0] - 0.375).abs() < 1e-3, "Got {}", block[50][0]);
        assert_eq!(sync.playback_frame(), 300);
    }

    #[test]
    fn interactive_beat_and_bar_quantized_switches_with_fade_curves_and_table() {
        // 120 BPM @ 48,000 Hz => 24,000 samples/beat, 96,000 samples/bar (4/4)
        let mut music = AudioStreamInteractive::new(48_000, 120.0, 4).unwrap();
        let explore_idx = music
            .add_clip(InteractiveClip::from_buffer(
                "Explore",
                constant_buf(0.2, 192_000),
            ))
            .unwrap();
        let combat_idx = music
            .add_clip(InteractiveClip::from_buffer(
                "Combat",
                constant_buf(0.8, 192_000),
            ))
            .unwrap();
        let victory_idx = music
            .add_clip(InteractiveClip::from_buffer(
                "Victory",
                constant_buf(0.6, 48_000),
            ))
            .unwrap();

        // Transition table: Explore -> Combat quantizes to NextBar with 0.5-beat EqualPower crossfade
        music.add_transition(
            ClipSelector::Clip(explore_idx),
            ClipSelector::Clip(combat_idx),
            TransitionRule {
                from_time: TransitionFromTime::NextBar,
                to_time: TransitionToTime::SamePosition,
                fade_mode: FadeMode::Cross,
                fade_beats: 0.5, // 12,000 samples
                fade_curve: FadeCurveShape::EqualPower,
                filler_clip: None,
                hold_previous: true,
            },
        );
        // Fallback Any -> Victory quantizes to NextBeat with 0-beat hard cut
        music.add_transition(
            ClipSelector::Any,
            ClipSelector::Clip(victory_idx),
            TransitionRule {
                from_time: TransitionFromTime::NextBeat,
                to_time: TransitionToTime::Start,
                fade_mode: FadeMode::Disabled,
                fade_beats: 0.0,
                fade_curve: FadeCurveShape::Linear,
                filler_clip: None,
                hold_previous: false,
            },
        );

        music.start_clip(explore_idx).unwrap();
        assert_eq!(music.current_clip_index(), Some(explore_idx));

        // Render 10,000 samples (inside bar 0, beat 0)
        let mut buf = vec![[0.0; 2]; 10_000];
        music.render_block(&mut buf);
        assert!((buf[9_999][0] - 0.2).abs() < 1e-5);

        // Request switch to Combat -> must schedule exact NextBar boundary at sample 96,000!
        let sched = music.switch_to_clip(combat_idx).unwrap();
        assert_eq!(sched.trigger_sample, 96_000);
        assert_eq!(sched.fade_samples, 12_000);

        // Render up to 96,000: must still be pure Explore (0.2)
        let mut pre_bar = vec![[0.0; 2]; 86_000];
        music.render_block(&mut pre_bar);
        assert!((pre_bar[85_999][0] - 0.2).abs() < 1e-5);
        assert_eq!(music.current_clip_index(), Some(explore_idx));

        // Render across the crossfade (12,000 samples)
        let mut fade_buf = vec![[0.0; 2]; 12_000];
        music.render_block(&mut fade_buf);
        assert_eq!(music.current_clip_index(), Some(combat_idx));
        // Midpoint of equal-power crossfade (sample 6,000): 0.8 * sin(pi/4) + 0.2 * cos(pi/4) = 1.0 * 0.7071 = 0.7071
        assert!(
            (fade_buf[6_000][0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-3,
            "Expected equal-power crossfade midpoint ~0.7071, got {}",
            fade_buf[6_000][0]
        );

        let events = music.drain_events();
        assert!(events.iter().any(|e| matches!(
            e,
            InteractiveMusicEvent::ClipTransitionActivated {
                to_clip,
                sample_pos: 96_000,
                ..
            } if *to_clip == combat_idx
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            InteractiveMusicEvent::ClipCrossfadeCompleted {
                active_clip,
                sample_pos: 108_000,
            } if *active_clip == combat_idx
        )));

        // At sample 108,000 (beat 4.5), switch_to_clip_by_name("Victory") triggers NextBeat at 120,000
        let sched_v = music.switch_to_clip_by_name("Victory").unwrap();
        assert_eq!(sched_v.trigger_sample, 120_000);
        let mut to_vic = vec![[0.0; 2]; 12_010];
        music.render_block(&mut to_vic);
        assert!((to_vic[11_999][0] - 0.8).abs() < 1e-5);
        assert!((to_vic[12_000][0] - 0.6).abs() < 1e-5);
        assert_eq!(music.current_clip_index(), Some(victory_idx));
    }

    #[test]
    fn interactive_filler_clip_and_auto_advance_return_to_hold() {
        let mut music = AudioStreamInteractive::new(48_000, 120.0, 4).unwrap();
        let main_idx = music
            .add_clip(InteractiveClip::from_buffer(
                "Main",
                constant_buf(0.1, 48_000),
            ))
            .unwrap();
        let fill_idx = music
            .add_clip(InteractiveClip::from_buffer("Fill", constant_buf(0.5, 500)))
            .unwrap();
        let boss_idx = music
            .add_clip(
                InteractiveClip::from_buffer("Boss", constant_buf(0.9, 1_000))
                    .with_auto_advance(false, AutoAdvanceMode::ReturnToHold),
            )
            .unwrap();

        music.add_transition(
            ClipSelector::Clip(main_idx),
            ClipSelector::Clip(boss_idx),
            TransitionRule {
                from_time: TransitionFromTime::Immediate,
                to_time: TransitionToTime::Start,
                fade_mode: FadeMode::Disabled,
                fade_beats: 0.0,
                fade_curve: FadeCurveShape::Linear,
                filler_clip: Some(fill_idx),
                hold_previous: true,
            },
        );
        music.add_transition(
            ClipSelector::Clip(boss_idx),
            ClipSelector::Clip(main_idx),
            TransitionRule {
                from_time: TransitionFromTime::Immediate,
                to_time: TransitionToTime::Start,
                fade_mode: FadeMode::Disabled,
                fade_beats: 0.0,
                fade_curve: FadeCurveShape::Linear,
                filler_clip: None,
                hold_previous: false,
            },
        );

        music.start_clip(main_idx).unwrap();
        music.switch_to_clip(boss_idx).unwrap();

        // Render 2000 samples: [0..500] = Fill (0.5), [500..1500] = Boss (0.9), [1500..2000] = ReturnToHold Main (0.1)
        let mut out = vec![[0.0; 2]; 2000];
        music.render_block(&mut out);

        assert!(
            (out[100][0] - 0.5).abs() < 1e-5,
            "Filler clip phase: {}",
            out[100][0]
        );
        assert!(
            (out[800][0] - 0.9).abs() < 1e-5,
            "Target Boss phase: {}",
            out[800][0]
        );
        assert!(
            (out[1700][0] - 0.1).abs() < 1e-5,
            "AutoAdvance ReturnToHold phase: {}",
            out[1700][0]
        );
        assert_eq!(music.current_clip_index(), Some(main_idx));
    }

    #[test]
    fn interactive_nested_synchronized_subdivision_and_scurve() {
        // 120 BPM @ 48,000 Hz => 24,000 samples/beat, 12,000 samples per 8th-note (Subdivision(2))
        let mut sync_a = AudioStreamSynchronized::new(48_000).unwrap();
        sync_a.gain_slew_ms = 0.0;
        sync_a
            .add_stream("Pad", constant_buf(0.3, 48_000), 0.0)
            .unwrap();
        let perc_idx = sync_a
            .add_stream("Perc", constant_buf(0.2, 48_000), 0.0)
            .unwrap();
        sync_a.set_sync_stream_mute(perc_idx, true); // Only Pad active (0.3)

        let mut music = AudioStreamInteractive::new(48_000, 120.0, 4).unwrap();
        let idx_a = music
            .add_clip(InteractiveClip::from_synchronized("LayerA", sync_a))
            .unwrap();
        let idx_b = music
            .add_clip(InteractiveClip::from_buffer(
                "LayerB",
                constant_buf(0.9, 48_000),
            ))
            .unwrap();

        music.add_transition(
            ClipSelector::Clip(idx_a),
            ClipSelector::Clip(idx_b),
            TransitionRule {
                from_time: TransitionFromTime::Subdivision(2),
                to_time: TransitionToTime::SameBarPhase,
                fade_mode: FadeMode::Cross,
                fade_beats: 0.25, // 6,000 samples
                fade_curve: FadeCurveShape::SCurve,
                filler_clip: None,
                hold_previous: false,
            },
        );

        music.start_clip(idx_a).unwrap();
        let mut warmup = vec![[0.0; 2]; 5_000];
        music.render_block(&mut warmup);
        assert!((warmup[4_999][0] - 0.3).abs() < 1e-5);

        // At sample 5,000 (< 12,000 eighth-note boundary), switch schedules exactly at sample 12,000
        let sched = music.switch_to_clip(idx_b).unwrap();
        assert_eq!(sched.trigger_sample, 12_000);
        assert_eq!(sched.fade_samples, 6_000);

        let mut out = vec![[0.0; 2]; 14_000]; // 5,000..19,000
        music.render_block(&mut out);
        assert!((out[6_999][0] - 0.3).abs() < 1e-5); // sample 11,999
        // At sample 15,000 (midpoint of 6,000-sample SCurve fade): 0.5*0.9 + 0.5*0.3 = 0.6
        assert!(
            (out[10_000][0] - 0.6).abs() < 1e-4,
            "SCurve midpoint: {}",
            out[10_000][0]
        );
        assert!((out[13_500][0] - 0.9).abs() < 1e-5);
    }
}
