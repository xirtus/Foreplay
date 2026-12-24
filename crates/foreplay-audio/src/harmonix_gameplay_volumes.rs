// SPDX-License-Identifier: MPL-2.0
//! UE 5.9 `Harmonix` Variable-Tempo Musical Transport, Rhythm Input Judge,
//! and `AudioGameplayVolume` Spatial Room & Portal Acoustic Interpolator.
//!
//! Clean-room `MPL-2.0` Rust implementation covering Roadmap `#071–#076`:
//! - **Harmonix Conductor (`HarmonixSongMap`, `TempoChangeEvent`, `TimeSignatureEvent`):**
//!   `960 PPQ` conductor track supporting instantaneous step tempo changes, exact analytical
//!   closed-form linear BPM ramps, and mid-song meter shifts (`4/4`, `3/4`, `7/8`, etc.),
//!   providing bidirectional `audio_sample <-> microseconds <-> midi_tick <-> BarBeatTick`.
//! - **Rhythm Input Judge & Quantized Stinger Launcher (`judge_rhythm_input`, `HarmonixQuantization`):**
//!   Hardware latency calibration (`calibration_offset_ms`), signed millisecond offset
//!   classification (`Perfect`, `Great`, `Good`, `EarlyMiss`, `LateMiss`), and sample-accurate
//!   strictly-next subdivision launching (`NextSixteenth`, `NextEighth`, `NextBeat`, `NextBar`).
//! - **AudioGameplayVolume (`AcousticRoomVolume`, `AcousticPortalOpening`, `evaluate_listener_room_acoustics`):**
//!   Priority-sorted nested AABB/OBB acoustic zones coupled through doorway openness (`0.0..=1.0`)
//!   with smooth perceptual log-Hz LPF, attenuation, and reverb wet-mix interpolation.

use bevy_math::{Quat, Vec3};
use thiserror::Error;

/// Default MIDI pulses per quarter note mirroring UE 5.9 `Harmonix::Midi::Constants::GTicksPerQuarterNoteInt`.
pub const HARMONIX_PPQ: u32 = 960;

/// Maximum open-air low-pass cutoff frequency in Hz when unobstructed.
pub const MAX_OPEN_LPF_HZ: f32 = 20_000.0;

/// Minimum audible low-pass cutoff frequency in Hz for sealed rooms.
pub const MIN_ROOM_LPF_HZ: f32 = 120.0;

/// Microseconds per minute (`60 * 1_000_000`).
const MICROS_PER_MINUTE: f64 = 60_000_000.0;

#[inline]
fn sanitize_f32(val: f32, fallback: f32) -> f32 {
    if val.is_finite() { val } else { fallback }
}

#[inline]
fn sanitize_vec3(v: Vec3) -> Vec3 {
    Vec3::new(
        sanitize_f32(v.x, 0.0),
        sanitize_f32(v.y, 0.0),
        sanitize_f32(v.z, 0.0),
    )
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    let clamped = t.clamp(0.0, 1.0);
    a + (b - a) * clamped
}

#[inline]
fn log_lerp_hz(hz_a: f32, hz_b: f32, t: f32) -> f32 {
    let a = sanitize_f32(hz_a, MAX_OPEN_LPF_HZ).clamp(MIN_ROOM_LPF_HZ, MAX_OPEN_LPF_HZ);
    let b = sanitize_f32(hz_b, MAX_OPEN_LPF_HZ).clamp(MIN_ROOM_LPF_HZ, MAX_OPEN_LPF_HZ);
    let clamped = t.clamp(0.0, 1.0);
    a * (b / a).powf(clamped)
}

/// Errors returned when constructing or editing [`HarmonixSongMap`].
#[derive(Clone, PartialEq, Debug, Error)]
pub enum HarmonixError {
    #[error("invalid sample rate {0} Hz (must be > 0)")]
    InvalidSampleRate(u32),
    #[error("invalid PPQ {0} (must be > 0)")]
    InvalidPpq(u32),
    #[error("invalid tempo {0} BPM (must be finite and > 0)")]
    InvalidBpm(f64),
    #[error("invalid tempo ramp range: start_tick {start_tick} >= end_tick {end_tick}")]
    InvalidRampRange { start_tick: u64, end_tick: u64 },
    #[error(
        "tempo ramp ending at tick {ramp_end_tick} overlaps subsequent event at tick {next_tick}"
    )]
    OverlappingTempoRamp { ramp_end_tick: u64, next_tick: u64 },
    #[error("conductor tempo track requires an initial tempo event at tick 0")]
    MissingInitialTempo,
    #[error("invalid time signature {numerator}/{denominator}")]
    InvalidTimeSignature { numerator: u16, denominator: u16 },
    #[error("time signature denominator {denominator} does not evenly divide 4 * PPQ ({four_ppq})")]
    IncompatibleDenominator { denominator: u16, four_ppq: u32 },
    #[error("conductor time signature track requires an initial time signature at tick 0")]
    MissingInitialTimeSignature,
    #[error("duplicate conductor event at tick {0}")]
    DuplicateConductorTick(u64),
}

/// Shape of a tempo segment starting at [`TempoChangeEvent::tick`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum TempoCurve {
    /// Instantaneous step change to `bpm` at `tick`.
    Step,
    /// Smooth linear BPM ramp from `bpm` at `tick` to `end_bpm` at `end_tick`.
    LinearRamp { end_tick: u64, end_bpm: f64 },
}

/// Conductor tempo event on the MIDI tick timeline.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct TempoChangeEvent {
    pub tick: u64,
    pub bpm: f64,
    pub curve: TempoCurve,
}

impl TempoChangeEvent {
    /// Construct an instantaneous step tempo change at `tick`.
    #[must_use]
    pub const fn step(tick: u64, bpm: f64) -> Self {
        Self {
            tick,
            bpm,
            curve: TempoCurve::Step,
        }
    }

    /// Construct a linear BPM ramp from `(start_tick, start_bpm)` to `(end_tick, end_bpm)`.
    #[must_use]
    pub const fn ramp(start_tick: u64, start_bpm: f64, end_tick: u64, end_bpm: f64) -> Self {
        Self {
            tick: start_tick,
            bpm: start_bpm,
            curve: TempoCurve::LinearRamp { end_tick, end_bpm },
        }
    }
}

/// Conductor time signature event on the MIDI tick timeline.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TimeSignatureEvent {
    pub tick: u64,
    pub numerator: u16,
    pub denominator: u16,
}

impl TimeSignatureEvent {
    /// Construct a time signature event at `tick` (e.g. `4/4`, `3/4`, `7/8`).
    #[must_use]
    pub const fn new(tick: u64, numerator: u16, denominator: u16) -> Self {
        Self {
            tick,
            numerator,
            denominator,
        }
    }
}

/// 1-based musical bar/beat with 0-based sub-beat MIDI ticks (960 PPQ by default).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BarBeatTick {
    /// 1-based bar (measure) number (`1..`).
    pub bar: u32,
    /// 1-based beat within the bar (`1..=numerator`).
    pub beat: u16,
    /// 0-based MIDI ticks elapsed within the current beat (`0..ticks_per_beat`).
    pub tick: u32,
}

impl BarBeatTick {
    /// Construct a musical position from 1-based `bar`, 1-based `beat`, and 0-based `tick`.
    #[must_use]
    pub const fn new(bar: u32, beat: u16, tick: u32) -> Self {
        Self { bar, beat, tick }
    }
}

/// Musical subdivision grid for quantized stinger / clip launching.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum HarmonixQuantization {
    NextSixteenth,
    NextEighth,
    NextBeat,
    NextBar,
}

/// Planned sample-accurate stinger launch target returned by [`HarmonixSongMap`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct QuantizedStingerLaunch {
    pub quantization: HarmonixQuantization,
    pub target_sample: u64,
    pub target_tick: u64,
    pub target_bar_beat_tick: BarBeatTick,
}

/// Symmetric millisecond timing windows for [`judge_rhythm_input_with_windows`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct RhythmHitWindows {
    pub perfect_ms: f64,
    pub great_ms: f64,
    pub good_ms: f64,
}

impl Default for RhythmHitWindows {
    fn default() -> Self {
        Self {
            perfect_ms: 25.0,
            great_ms: 55.0,
            good_ms: 100.0,
        }
    }
}

/// Rhythm gameplay hit judgment with signed millisecond error (`< 0` early, `> 0` late).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum RhythmHitJudgment {
    Perfect { offset_ms: f64 },
    Great { offset_ms: f64 },
    Good { offset_ms: f64 },
    EarlyMiss { offset_ms: f64 },
    LateMiss { offset_ms: f64 },
}

impl RhythmHitJudgment {
    /// Signed timing offset in milliseconds (`(input_time_ms - calibration_offset_ms) - chart_note_ms`).
    #[must_use]
    pub const fn offset_ms(&self) -> f64 {
        match *self {
            Self::Perfect { offset_ms }
            | Self::Great { offset_ms }
            | Self::Good { offset_ms }
            | Self::EarlyMiss { offset_ms }
            | Self::LateMiss { offset_ms } => offset_ms,
        }
    }

    /// Returns `true` if the judgment counts as a hit (`Perfect`, `Great`, or `Good`).
    #[must_use]
    pub const fn is_hit(&self) -> bool {
        matches!(
            self,
            Self::Perfect { .. } | Self::Great { .. } | Self::Good { .. }
        )
    }

    /// Normalized score weight (`1.0`, `0.75`, `0.4`, or `0.0` on miss).
    #[must_use]
    pub const fn score_multiplier(&self) -> f32 {
        match self {
            Self::Perfect { .. } => 1.0,
            Self::Great { .. } => 0.75,
            Self::Good { .. } => 0.4,
            Self::EarlyMiss { .. } | Self::LateMiss { .. } => 0.0,
        }
    }
}

/// Judge a player's rhythm input against a charted note using default Harmonix timing windows
/// (`<= 25 ms` `Perfect`, `<= 55 ms` `Great`, `<= 100 ms` `Good`, otherwise `EarlyMiss`/`LateMiss`).
///
/// Positive `calibration_offset_ms` compensates for positive audio/display output latency:
/// `offset_ms = (input_time_ms - calibration_offset_ms) - chart_note_ms`.
#[must_use]
pub fn judge_rhythm_input(
    input_time_ms: f64,
    chart_note_ms: f64,
    calibration_offset_ms: f64,
) -> RhythmHitJudgment {
    judge_rhythm_input_with_windows(
        input_time_ms,
        chart_note_ms,
        calibration_offset_ms,
        RhythmHitWindows::default(),
    )
}

/// Judge a player's rhythm input with custom [`RhythmHitWindows`].
#[must_use]
pub fn judge_rhythm_input_with_windows(
    input_time_ms: f64,
    chart_note_ms: f64,
    calibration_offset_ms: f64,
    windows: RhythmHitWindows,
) -> RhythmHitJudgment {
    if !input_time_ms.is_finite()
        || !chart_note_ms.is_finite()
        || !calibration_offset_ms.is_finite()
    {
        return RhythmHitJudgment::LateMiss {
            offset_ms: f64::INFINITY,
        };
    }

    let perfect_ms = if windows.perfect_ms.is_finite() {
        windows.perfect_ms.max(0.0)
    } else {
        25.0
    };
    let great_ms = if windows.great_ms.is_finite() {
        windows.great_ms.max(perfect_ms)
    } else {
        55.0_f64.max(perfect_ms)
    };
    let good_ms = if windows.good_ms.is_finite() {
        windows.good_ms.max(great_ms)
    } else {
        100.0_f64.max(great_ms)
    };

    let offset_ms = (input_time_ms - calibration_offset_ms) - chart_note_ms;
    let abs_err = offset_ms.abs();

    if abs_err <= perfect_ms {
        RhythmHitJudgment::Perfect { offset_ms }
    } else if abs_err <= great_ms {
        RhythmHitJudgment::Great { offset_ms }
    } else if abs_err <= good_ms {
        RhythmHitJudgment::Good { offset_ms }
    } else if offset_ms < 0.0 {
        RhythmHitJudgment::EarlyMiss { offset_ms }
    } else {
        RhythmHitJudgment::LateMiss { offset_ms }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct TempoSegment {
    start_tick: u64,
    end_tick: u64,
    start_us: f64,
    start_bpm: f64,
    end_bpm: f64,
}

impl TempoSegment {
    #[inline]
    fn is_constant(&self) -> bool {
        (self.end_bpm - self.start_bpm).abs() <= 1e-12 || self.end_tick == u64::MAX
    }

    #[inline]
    fn span_ticks(&self) -> f64 {
        (self.end_tick - self.start_tick) as f64
    }

    fn tick_to_micros(&self, tick: f64, ppq: u32) -> f64 {
        let u = (tick - self.start_tick as f64).max(0.0);
        let ppq_f = f64::from(ppq);
        if self.is_constant() {
            return self.start_us + u * MICROS_PER_MINUTE / (ppq_f * self.start_bpm);
        }

        let span = self.span_ticks();
        let slope = (self.end_bpm - self.start_bpm) / span;
        let r = slope * u / self.start_bpm;
        if r.abs() < 1e-9 {
            self.start_us
                + u * MICROS_PER_MINUTE / (ppq_f * self.start_bpm) * (1.0 - 0.5 * r + (r * r) / 3.0)
        } else {
            self.start_us + (MICROS_PER_MINUTE / (ppq_f * slope)) * r.ln_1p()
        }
    }

    fn micros_to_tick(&self, micros: f64, ppq: u32) -> f64 {
        let dt = (micros - self.start_us).max(0.0);
        let ppq_f = f64::from(ppq);
        if self.is_constant() {
            return self.start_tick as f64 + dt * (ppq_f * self.start_bpm) / MICROS_PER_MINUTE;
        }

        let span = self.span_ticks();
        let slope = (self.end_bpm - self.start_bpm) / span;
        let alpha = (ppq_f * slope * dt) / MICROS_PER_MINUTE;
        if alpha.abs() < 1e-9 {
            self.start_tick as f64
                + dt * (ppq_f * self.start_bpm) / MICROS_PER_MINUTE
                    * (1.0 + 0.5 * alpha + (alpha * alpha) / 6.0)
        } else {
            self.start_tick as f64 + (self.start_bpm / slope) * alpha.exp_m1()
        }
    }

    fn bpm_at_tick(&self, tick: f64) -> f64 {
        if self.is_constant() {
            return self.start_bpm;
        }
        let frac = ((tick - self.start_tick as f64) / self.span_ticks()).clamp(0.0, 1.0);
        self.start_bpm + (self.end_bpm - self.start_bpm) * frac
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct TimeSignatureSegment {
    start_tick: u64,
    start_bar_zero: u32,
    numerator: u16,
    denominator: u16,
    ticks_per_beat: u32,
    ticks_per_bar: u32,
}

/// Variable-tempo, variable-meter musical conductor song map mirroring UE 5.9 `FSongMaps`.
///
/// Supports bidirectional `audio_sample <-> microseconds <-> midi_tick <-> BarBeatTick`
/// conversions across step tempo shifts, closed-form analytical linear BPM ramps, and
/// arbitrary time signatures (`4/4`, `3/4`, `7/8`, etc.).
#[derive(Clone, PartialEq, Debug)]
pub struct HarmonixSongMap {
    sample_rate: u32,
    ppq: u32,
    tempo_events: Vec<TempoChangeEvent>,
    time_sig_events: Vec<TimeSignatureEvent>,
    tempo_segments: Vec<TempoSegment>,
    time_sig_segments: Vec<TimeSignatureSegment>,
}

impl HarmonixSongMap {
    /// Create a song map initialized at tick `0` with constant `initial_bpm` and `initial_time_sig`.
    pub fn new(
        sample_rate: u32,
        ppq: u32,
        initial_bpm: f64,
        initial_time_sig: (u16, u16),
    ) -> Result<Self, HarmonixError> {
        Self::from_tracks(
            sample_rate,
            ppq,
            vec![TempoChangeEvent::step(0, initial_bpm)],
            vec![TimeSignatureEvent::new(
                0,
                initial_time_sig.0,
                initial_time_sig.1,
            )],
        )
    }

    /// Build a song map from conductor tempo and time-signature event lists.
    pub fn from_tracks(
        sample_rate: u32,
        ppq: u32,
        tempo_events: Vec<TempoChangeEvent>,
        time_sig_events: Vec<TimeSignatureEvent>,
    ) -> Result<Self, HarmonixError> {
        if sample_rate == 0 {
            return Err(HarmonixError::InvalidSampleRate(sample_rate));
        }
        if ppq == 0 {
            return Err(HarmonixError::InvalidPpq(ppq));
        }

        let mut map = Self {
            sample_rate,
            ppq,
            tempo_events,
            time_sig_events,
            tempo_segments: Vec::new(),
            time_sig_segments: Vec::new(),
        };
        map.rebuild()?;
        Ok(map)
    }

    /// Insert or replace a conductor tempo event and recompile segments.
    pub fn add_tempo_event(&mut self, event: TempoChangeEvent) -> Result<(), HarmonixError> {
        let mut next_events = self.tempo_events.clone();
        if let Some(existing) = next_events.iter_mut().find(|e| e.tick == event.tick) {
            *existing = event;
        } else {
            next_events.push(event);
        }
        let segments = Self::compile_tempo_segments(self.ppq, &mut next_events)?;
        self.tempo_events = next_events;
        self.tempo_segments = segments;
        Ok(())
    }

    /// Insert or replace a conductor time signature event and recompile meter segments.
    pub fn add_time_signature_event(
        &mut self,
        event: TimeSignatureEvent,
    ) -> Result<(), HarmonixError> {
        let mut next_events = self.time_sig_events.clone();
        if let Some(existing) = next_events.iter_mut().find(|e| e.tick == event.tick) {
            *existing = event;
        } else {
            next_events.push(event);
        }
        let segments = Self::compile_time_sig_segments(self.ppq, &mut next_events)?;
        self.time_sig_events = next_events;
        self.time_sig_segments = segments;
        Ok(())
    }

    /// Add a time signature event starting on 1-based `bar` (`>= 1`) computed from prior bars.
    pub fn add_time_signature_at_bar(
        &mut self,
        bar: u32,
        numerator: u16,
        denominator: u16,
    ) -> Result<(), HarmonixError> {
        let bar_clamped = bar.max(1);
        let tick = self
            .bar_beat_tick_to_tick(BarBeatTick::new(bar_clamped, 1, 0))
            .round()
            .max(0.0) as u64;
        self.add_time_signature_event(TimeSignatureEvent::new(tick, numerator, denominator))
    }

    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    #[must_use]
    pub const fn ppq(&self) -> u32 {
        self.ppq
    }

    fn rebuild(&mut self) -> Result<(), HarmonixError> {
        let tempo_segments = Self::compile_tempo_segments(self.ppq, &mut self.tempo_events)?;
        let time_sig_segments =
            Self::compile_time_sig_segments(self.ppq, &mut self.time_sig_events)?;
        self.tempo_segments = tempo_segments;
        self.time_sig_segments = time_sig_segments;
        Ok(())
    }

    fn compile_tempo_segments(
        ppq: u32,
        events: &mut [TempoChangeEvent],
    ) -> Result<Vec<TempoSegment>, HarmonixError> {
        events.sort_by_key(|e| e.tick);
        if events.first().is_none_or(|e| e.tick != 0) {
            return Err(HarmonixError::MissingInitialTempo);
        }

        for pair in events.windows(2) {
            if pair[0].tick == pair[1].tick {
                return Err(HarmonixError::DuplicateConductorTick(pair[0].tick));
            }
        }

        let mut segments = Vec::with_capacity(events.len() * 2);
        let mut cursor_us = 0.0_f64;

        for idx in 0..events.len() {
            let ev = events[idx];
            if !ev.bpm.is_finite() || ev.bpm <= 0.0 {
                return Err(HarmonixError::InvalidBpm(ev.bpm));
            }
            let next_event_tick = events.get(idx + 1).map_or(u64::MAX, |n| n.tick);

            match ev.curve {
                TempoCurve::Step => {
                    let seg = TempoSegment {
                        start_tick: ev.tick,
                        end_tick: next_event_tick,
                        start_us: cursor_us,
                        start_bpm: ev.bpm,
                        end_bpm: ev.bpm,
                    };
                    if next_event_tick < u64::MAX {
                        cursor_us = seg.tick_to_micros(next_event_tick as f64, ppq);
                    }
                    segments.push(seg);
                }
                TempoCurve::LinearRamp { end_tick, end_bpm } => {
                    if end_tick <= ev.tick {
                        return Err(HarmonixError::InvalidRampRange {
                            start_tick: ev.tick,
                            end_tick,
                        });
                    }
                    if !end_bpm.is_finite() || end_bpm <= 0.0 {
                        return Err(HarmonixError::InvalidBpm(end_bpm));
                    }
                    if end_tick > next_event_tick {
                        return Err(HarmonixError::OverlappingTempoRamp {
                            ramp_end_tick: end_tick,
                            next_tick: next_event_tick,
                        });
                    }
                    let ramp_seg = TempoSegment {
                        start_tick: ev.tick,
                        end_tick,
                        start_us: cursor_us,
                        start_bpm: ev.bpm,
                        end_bpm,
                    };
                    cursor_us = ramp_seg.tick_to_micros(end_tick as f64, ppq);
                    segments.push(ramp_seg);

                    if end_tick < next_event_tick {
                        let hold_seg = TempoSegment {
                            start_tick: end_tick,
                            end_tick: next_event_tick,
                            start_us: cursor_us,
                            start_bpm: end_bpm,
                            end_bpm,
                        };
                        if next_event_tick < u64::MAX {
                            cursor_us = hold_seg.tick_to_micros(next_event_tick as f64, ppq);
                        }
                        segments.push(hold_seg);
                    }
                }
            }
        }

        Ok(segments)
    }

    fn compile_time_sig_segments(
        ppq: u32,
        events: &mut [TimeSignatureEvent],
    ) -> Result<Vec<TimeSignatureSegment>, HarmonixError> {
        events.sort_by_key(|e| e.tick);
        if events.first().is_none_or(|e| e.tick != 0) {
            return Err(HarmonixError::MissingInitialTimeSignature);
        }

        for pair in events.windows(2) {
            if pair[0].tick == pair[1].tick {
                return Err(HarmonixError::DuplicateConductorTick(pair[0].tick));
            }
        }

        let four_ppq = ppq.saturating_mul(4);
        let mut segments = Vec::with_capacity(events.len());
        let mut running_bar_zero = 0_u32;

        for (idx, ev) in events.iter().enumerate() {
            if ev.numerator == 0 || ev.denominator == 0 {
                return Err(HarmonixError::InvalidTimeSignature {
                    numerator: ev.numerator,
                    denominator: ev.denominator,
                });
            }
            if !four_ppq.is_multiple_of(u32::from(ev.denominator)) {
                return Err(HarmonixError::IncompatibleDenominator {
                    denominator: ev.denominator,
                    four_ppq,
                });
            }
            let ticks_per_beat = four_ppq / u32::from(ev.denominator);
            let ticks_per_bar = ticks_per_beat.saturating_mul(u32::from(ev.numerator));

            if idx > 0 {
                let prev: &TimeSignatureSegment = &segments[idx - 1];
                let delta_ticks = ev.tick - prev.start_tick;
                let prev_bar_ticks = u64::from(prev.ticks_per_bar);
                let bars_elapsed = delta_ticks / prev_bar_ticks;
                let rem = delta_ticks % prev_bar_ticks;
                running_bar_zero = prev
                    .start_bar_zero
                    .saturating_add(bars_elapsed as u32)
                    .saturating_add(u32::from(rem > 0));
            }

            segments.push(TimeSignatureSegment {
                start_tick: ev.tick,
                start_bar_zero: running_bar_zero,
                numerator: ev.numerator,
                denominator: ev.denominator,
                ticks_per_beat,
                ticks_per_bar,
            });
        }

        Ok(segments)
    }

    fn tempo_segment_for_tick(&self, tick: f64) -> &TempoSegment {
        let clamped = tick.max(0.0);
        let idx = self
            .tempo_segments
            .partition_point(|s| (s.start_tick as f64) <= clamped);
        &self.tempo_segments[idx.saturating_sub(1)]
    }

    fn tempo_segment_for_micros(&self, micros: f64) -> &TempoSegment {
        let clamped = micros.max(0.0);
        let idx = self
            .tempo_segments
            .partition_point(|s| s.start_us <= clamped);
        &self.tempo_segments[idx.saturating_sub(1)]
    }

    fn time_sig_segment_for_tick(&self, tick: u64) -> (usize, &TimeSignatureSegment) {
        let idx = self
            .time_sig_segments
            .partition_point(|s| s.start_tick <= tick);
        let seg_idx = idx.saturating_sub(1);
        (seg_idx, &self.time_sig_segments[seg_idx])
    }

    fn time_sig_segment_for_bar_zero(&self, bar_zero: u32) -> (usize, &TimeSignatureSegment) {
        let idx = self
            .time_sig_segments
            .partition_point(|s| s.start_bar_zero <= bar_zero);
        let seg_idx = idx.saturating_sub(1);
        (seg_idx, &self.time_sig_segments[seg_idx])
    }

    /// Convert a fractional audio sample index to microseconds.
    #[must_use]
    pub fn sample_to_micros(&self, sample: f64) -> f64 {
        if !sample.is_finite() || sample <= 0.0 {
            return 0.0;
        }
        (sample * 1_000_000.0) / f64::from(self.sample_rate)
    }

    /// Convert microseconds to a fractional audio sample index.
    #[must_use]
    pub fn micros_to_sample(&self, micros: f64) -> f64 {
        if !micros.is_finite() || micros <= 0.0 {
            return 0.0;
        }
        (micros * f64::from(self.sample_rate)) / 1_000_000.0
    }

    /// Convert microseconds to the nearest rounded `u64` audio sample index.
    #[must_use]
    pub fn micros_to_sample_u64(&self, micros: f64) -> u64 {
        self.micros_to_sample(micros).round().max(0.0) as u64
    }

    /// Convert a fractional MIDI tick to exact elapsed microseconds.
    #[must_use]
    pub fn tick_to_micros(&self, tick: f64) -> f64 {
        if !tick.is_finite() || tick <= 0.0 {
            return 0.0;
        }
        self.tempo_segment_for_tick(tick)
            .tick_to_micros(tick, self.ppq)
    }

    /// Convert elapsed microseconds to fractional MIDI ticks.
    #[must_use]
    pub fn micros_to_tick(&self, micros: f64) -> f64 {
        if !micros.is_finite() || micros <= 0.0 {
            return 0.0;
        }
        self.tempo_segment_for_micros(micros)
            .micros_to_tick(micros, self.ppq)
    }

    /// Convert a fractional audio sample index directly to fractional MIDI ticks.
    #[must_use]
    pub fn sample_to_tick(&self, sample: f64) -> f64 {
        self.micros_to_tick(self.sample_to_micros(sample))
    }

    /// Convert fractional MIDI ticks directly to a fractional audio sample index.
    #[must_use]
    pub fn tick_to_sample(&self, tick: f64) -> f64 {
        self.micros_to_sample(self.tick_to_micros(tick))
    }

    /// Convert fractional MIDI ticks directly to a rounded `u64` audio sample index.
    #[must_use]
    pub fn tick_to_sample_u64(&self, tick: f64) -> u64 {
        self.tick_to_sample(tick).round().max(0.0) as u64
    }

    /// Query instantaneous tempo (BPM) at `tick`.
    #[must_use]
    pub fn bpm_at_tick(&self, tick: f64) -> f64 {
        let clamped = if tick.is_finite() { tick.max(0.0) } else { 0.0 };
        self.tempo_segment_for_tick(clamped).bpm_at_tick(clamped)
    }

    /// Query instantaneous tempo (BPM) at `micros`.
    #[must_use]
    pub fn bpm_at_micros(&self, micros: f64) -> f64 {
        self.bpm_at_tick(self.micros_to_tick(micros))
    }

    /// Query active time signature at integer MIDI `tick`.
    #[must_use]
    pub fn time_signature_at_tick(&self, tick: u64) -> TimeSignatureEvent {
        let (_, seg) = self.time_sig_segment_for_tick(tick);
        TimeSignatureEvent::new(seg.start_tick, seg.numerator, seg.denominator)
    }

    /// Convert fractional MIDI ticks into 1-based [`BarBeatTick`].
    #[must_use]
    pub fn tick_to_bar_beat_tick(&self, tick: f64) -> BarBeatTick {
        let tick_int = if tick.is_finite() && tick > 0.0 {
            (tick + 1e-6).floor() as u64
        } else {
            0
        };
        let (_, seg) = self.time_sig_segment_for_tick(tick_int);
        let ticks_past = tick_int - seg.start_tick;
        let bar_ticks = u64::from(seg.ticks_per_bar);
        let beat_ticks = u64::from(seg.ticks_per_beat);

        let bars_in_seg = (ticks_past / bar_ticks) as u32;
        let rem_bar_ticks = ticks_past % bar_ticks;
        let beat_zero = (rem_bar_ticks / beat_ticks) as u16;
        let tick_in_beat = (rem_bar_ticks % beat_ticks) as u32;

        BarBeatTick {
            bar: seg.start_bar_zero + bars_in_seg + 1,
            beat: beat_zero + 1,
            tick: tick_in_beat,
        }
    }

    /// Convert 1-based [`BarBeatTick`] into MIDI ticks.
    #[must_use]
    pub fn bar_beat_tick_to_tick(&self, pos: BarBeatTick) -> f64 {
        let bar_zero = pos.bar.saturating_sub(1);
        let beat_zero = u64::from(pos.beat.saturating_sub(1));
        let (_, seg) = self.time_sig_segment_for_bar_zero(bar_zero);

        let bar_delta = u64::from(bar_zero - seg.start_bar_zero);
        let raw_tick = seg.start_tick
            + bar_delta * u64::from(seg.ticks_per_bar)
            + beat_zero * u64::from(seg.ticks_per_beat)
            + u64::from(pos.tick);
        raw_tick as f64
    }

    /// Convert an audio sample index directly into 1-based [`BarBeatTick`].
    #[must_use]
    pub fn sample_to_bar_beat_tick(&self, sample: u64) -> BarBeatTick {
        self.tick_to_bar_beat_tick(self.sample_to_tick(sample as f64))
    }

    /// Convert 1-based [`BarBeatTick`] directly into an audio sample index.
    #[must_use]
    pub fn bar_beat_tick_to_sample(&self, pos: BarBeatTick) -> u64 {
        self.tick_to_sample_u64(self.bar_beat_tick_to_tick(pos))
    }

    /// Compute the exact sample index strictly after `current_sample` aligned to `quantization`.
    #[must_use]
    pub fn next_quantized_launch_sample(
        &self,
        current_sample: u64,
        quantization: HarmonixQuantization,
    ) -> u64 {
        self.plan_quantized_stinger_launch(current_sample, quantization)
            .target_sample
    }

    /// Compute the full [`QuantizedStingerLaunch`] plan strictly after `current_sample`.
    #[must_use]
    pub fn plan_quantized_stinger_launch(
        &self,
        current_sample: u64,
        quantization: HarmonixQuantization,
    ) -> QuantizedStingerLaunch {
        let current_tick_f = self.sample_to_tick(current_sample as f64);
        let current_tick_u = if current_tick_f.is_finite() && current_tick_f > 0.0 {
            (current_tick_f + 1e-6).floor() as u64
        } else {
            0
        };

        let (_, seg) = self.time_sig_segment_for_tick(current_tick_u);
        let bar_ticks = u64::from(seg.ticks_per_bar);
        let beat_ticks = u64::from(seg.ticks_per_beat);

        let step_ticks = match quantization {
            HarmonixQuantization::NextSixteenth => u64::from((self.ppq / 4).max(1)),
            HarmonixQuantization::NextEighth => u64::from((self.ppq / 2).max(1)),
            HarmonixQuantization::NextBeat => beat_ticks,
            HarmonixQuantization::NextBar => bar_ticks,
        };

        let ticks_past = current_tick_u - seg.start_tick;
        let current_bar_in_seg = ticks_past / bar_ticks;
        let bar_start_tick = seg.start_tick + current_bar_in_seg * bar_ticks;
        let tick_in_bar = current_tick_u - bar_start_tick;
        let mut candidate_tick = bar_start_tick + (tick_in_bar / step_ticks) * step_ticks;

        loop {
            let candidate_sample = self.tick_to_sample_u64(candidate_tick as f64);
            if candidate_sample > current_sample {
                return QuantizedStingerLaunch {
                    quantization,
                    target_sample: candidate_sample,
                    target_tick: candidate_tick,
                    target_bar_beat_tick: self.tick_to_bar_beat_tick(candidate_tick as f64),
                };
            }

            let (_, active_seg) = self.time_sig_segment_for_tick(candidate_tick);
            let active_bar_ticks = u64::from(active_seg.ticks_per_bar);
            let active_beat_ticks = u64::from(active_seg.ticks_per_beat);
            let active_step = match quantization {
                HarmonixQuantization::NextSixteenth => u64::from((self.ppq / 4).max(1)),
                HarmonixQuantization::NextEighth => u64::from((self.ppq / 2).max(1)),
                HarmonixQuantization::NextBeat => active_beat_ticks,
                HarmonixQuantization::NextBar => active_bar_ticks,
            };

            let active_bar_idx = (candidate_tick - active_seg.start_tick) / active_bar_ticks;
            let active_bar_start = active_seg.start_tick + active_bar_idx * active_bar_ticks;
            let active_bar_end = active_bar_start + active_bar_ticks;
            let next_tick = candidate_tick + active_step;
            candidate_tick = if next_tick > active_bar_end {
                active_bar_end
            } else {
                next_tick
            };
        }
    }
}

/// Spatial bounding primitive for [`AcousticRoomVolume`], supporting AABBs and rotated OBBs.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum AcousticVolumeBounds {
    Aabb {
        min: Vec3,
        max: Vec3,
    },
    Obb {
        center: Vec3,
        half_extents: Vec3,
        rotation: Quat,
    },
}

impl AcousticVolumeBounds {
    /// Construct an axis-aligned bounding box normalizing `(min, max)` per axis.
    #[must_use]
    pub fn aabb(a: Vec3, b: Vec3) -> Self {
        let va = sanitize_vec3(a);
        let vb = sanitize_vec3(b);
        Self::Aabb {
            min: va.min(vb),
            max: va.max(vb),
        }
    }

    /// Construct an oriented bounding box with normalized rotation quaternion.
    #[must_use]
    pub fn obb(center: Vec3, half_extents: Vec3, rotation: Quat) -> Self {
        let rot = if rotation.is_finite() && rotation.length_squared() > 1e-8 {
            rotation.normalize()
        } else {
            Quat::IDENTITY
        };
        let he = sanitize_vec3(half_extents).abs();
        Self::Obb {
            center: sanitize_vec3(center),
            half_extents: he,
            rotation: rot,
        }
    }

    /// Returns `true` if `point` lies inside or on the boundary of this volume.
    #[must_use]
    pub fn contains_point(&self, point: Vec3) -> bool {
        if !point.is_finite() {
            return false;
        }
        match *self {
            Self::Aabb { min, max } => {
                let lo = min.min(max);
                let hi = min.max(max);
                point.x >= lo.x
                    && point.x <= hi.x
                    && point.y >= lo.y
                    && point.y <= hi.y
                    && point.z >= lo.z
                    && point.z <= hi.z
            }
            Self::Obb {
                center,
                half_extents,
                rotation,
            } => {
                let rot = if rotation.is_finite() && rotation.length_squared() > 1e-8 {
                    rotation.normalize()
                } else {
                    Quat::IDENTITY
                };
                let local = rot.inverse() * (point - center);
                let he = half_extents.abs();
                local.x.abs() <= he.x && local.y.abs() <= he.y && local.z.abs() <= he.z
            }
        }
    }

    /// Euclidean distance from `point` to the closest surface (`0.0` when inside).
    #[must_use]
    pub fn distance_to_point(&self, point: Vec3) -> f32 {
        let p = sanitize_vec3(point);
        match *self {
            Self::Aabb { min, max } => {
                let lo = min.min(max);
                let hi = min.max(max);
                let clamped = p.clamp(lo, hi);
                p.distance(clamped)
            }
            Self::Obb {
                center,
                half_extents,
                rotation,
            } => {
                let rot = if rotation.is_finite() && rotation.length_squared() > 1e-8 {
                    rotation.normalize()
                } else {
                    Quat::IDENTITY
                };
                let local = rot.inverse() * (p - center);
                let he = half_extents.abs();
                let clamped = local.clamp(-he, he);
                local.distance(clamped)
            }
        }
    }

    /// Bounding volume in cubic meters (used as tie-breaker for nested equal-priority rooms).
    #[must_use]
    pub fn volume_m3(&self) -> f32 {
        match *self {
            Self::Aabb { min, max } => {
                let d = (max - min).abs();
                d.x * d.y * d.z
            }
            Self::Obb { half_extents, .. } => {
                let d = half_extents.abs() * 2.0;
                d.x * d.y * d.z
            }
        }
    }
}

/// Spatial acoustic zone mirroring UE 5.9 `AudioGameplayVolume` (`Filter`, `Attenuation`, and `Reverb` components).
#[derive(Clone, PartialEq, Debug)]
pub struct AcousticRoomVolume {
    pub volume_id: u32,
    pub name: String,
    /// Higher priority wins when nested rooms overlap.
    pub priority: i32,
    pub bounds: AcousticVolumeBounds,
    /// Low-pass cutoff applied to exterior sounds when the listener is inside this room.
    pub exterior_lpf_hz: f32,
    /// Low-pass cutoff applied to sounds inside this room when the listener is outside.
    pub interior_lpf_hz: f32,
    /// Linear volume multiplier for exterior sounds when the listener is inside this room.
    pub exterior_gain: f32,
    /// Linear volume multiplier for interior sounds when the listener is outside.
    pub interior_gain: f32,
    /// Interior reverb wet mix (`0.0..=1.0`).
    pub reverb_wet_mix: f32,
    /// Interior reverb decay time (`RT60` in seconds).
    pub reverb_rt60_secs: f32,
    /// Smoothing time constant in seconds for entering/exiting transitions.
    pub transition_time_secs: f32,
}

impl AcousticRoomVolume {
    /// Construct a room volume with typical indoor acoustic defaults.
    #[must_use]
    pub fn new(
        volume_id: u32,
        name: impl Into<String>,
        priority: i32,
        bounds: AcousticVolumeBounds,
    ) -> Self {
        Self {
            volume_id,
            name: name.into(),
            priority,
            bounds,
            exterior_lpf_hz: 900.0,
            interior_lpf_hz: 1_200.0,
            exterior_gain: 0.25,
            interior_gain: 0.35,
            reverb_wet_mix: 0.40,
            reverb_rt60_secs: 0.9,
            transition_time_secs: 0.35,
        }
    }
}

/// Doorway / window acoustic portal connecting a room to an adjacent room or exterior air (`None`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct AcousticPortalOpening {
    pub portal_id: u32,
    pub room_id: u32,
    /// `None` connects to open exterior air; `Some(id)` couples to another [`AcousticRoomVolume`].
    pub adjacent_room_id: Option<u32>,
    pub position: Vec3,
    /// Optional proximity falloff radius in meters (`None` applies uniformly across `room_id`).
    pub proximity_radius_m: Option<f32>,
    /// Door/portal openness (`0.0` = sealed closed, `1.0` = wide open).
    pub openness: f32,
}

impl AcousticPortalOpening {
    /// Construct a doorway portal affecting the entire room uniformly based on `openness`.
    #[must_use]
    pub const fn new(
        portal_id: u32,
        room_id: u32,
        adjacent_room_id: Option<u32>,
        position: Vec3,
        openness: f32,
    ) -> Self {
        Self {
            portal_id,
            room_id,
            adjacent_room_id,
            position,
            proximity_radius_m: None,
            openness,
        }
    }

    /// Attach a proximity falloff radius in meters around `position`.
    #[must_use]
    pub const fn with_proximity_radius(mut self, radius_m: f32) -> Self {
        self.proximity_radius_m = Some(radius_m);
        self
    }

    /// Compute effective portal coupling factor in `0.0..=1.0` for a listener at `listener_pos`.
    #[must_use]
    pub fn effective_coupling(&self, listener_pos: Vec3) -> f32 {
        let open = sanitize_f32(self.openness, 0.0).clamp(0.0, 1.0);
        if open <= 0.0 {
            return 0.0;
        }
        match self.proximity_radius_m {
            Some(radius) if radius.is_finite() && radius > 0.0 => {
                let dist = sanitize_vec3(listener_pos).distance(sanitize_vec3(self.position));
                let prox = (1.0 - dist / radius).clamp(0.0, 1.0);
                open * prox
            }
            _ => open,
        }
    }
}

/// Evaluated listener acoustic state produced by [`evaluate_listener_room_acoustics`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ListenerRoomAcoustics {
    pub active_room_id: Option<u32>,
    pub active_priority: i32,
    pub exterior_lpf_hz: f32,
    pub interior_lpf_hz: f32,
    pub exterior_gain: f32,
    pub interior_gain: f32,
    pub reverb_wet_mix: f32,
    pub reverb_rt60_secs: f32,
    pub effective_portal_openness: f32,
    pub transition_time_secs: f32,
}

impl Default for ListenerRoomAcoustics {
    fn default() -> Self {
        Self {
            active_room_id: None,
            active_priority: i32::MIN,
            exterior_lpf_hz: MAX_OPEN_LPF_HZ,
            interior_lpf_hz: MAX_OPEN_LPF_HZ,
            exterior_gain: 1.0,
            interior_gain: 1.0,
            reverb_wet_mix: 0.0,
            reverb_rt60_secs: 0.08,
            effective_portal_openness: 1.0,
            transition_time_secs: 0.35,
        }
    }
}

impl ListenerRoomAcoustics {
    /// Exponentially interpolate `self` toward `target` over frame delta `dt_secs`.
    #[must_use]
    pub fn interpolate_toward(&self, target: &Self, dt_secs: f32) -> Self {
        let dt = sanitize_f32(dt_secs, 0.0).max(0.0);
        if dt <= 0.0 {
            return *self;
        }
        let tau = sanitize_f32(target.transition_time_secs, 0.35).max(0.0);
        let alpha = if tau <= 1e-4 {
            1.0
        } else {
            (1.0 - (-dt / tau).exp()).clamp(0.0, 1.0)
        };
        Self {
            active_room_id: target.active_room_id,
            active_priority: target.active_priority,
            exterior_lpf_hz: log_lerp_hz(self.exterior_lpf_hz, target.exterior_lpf_hz, alpha),
            interior_lpf_hz: log_lerp_hz(self.interior_lpf_hz, target.interior_lpf_hz, alpha),
            exterior_gain: lerp_f32(self.exterior_gain, target.exterior_gain, alpha),
            interior_gain: lerp_f32(self.interior_gain, target.interior_gain, alpha),
            reverb_wet_mix: lerp_f32(self.reverb_wet_mix, target.reverb_wet_mix, alpha),
            reverb_rt60_secs: lerp_f32(self.reverb_rt60_secs, target.reverb_rt60_secs, alpha),
            effective_portal_openness: lerp_f32(
                self.effective_portal_openness,
                target.effective_portal_openness,
                alpha,
            ),
            transition_time_secs: target.transition_time_secs,
        }
    }
}

/// Evaluate listener room acoustics across priority-sorted nested AABBs/OBBs and doorway portals.
///
/// Behavior:
/// - Inside overlapping volumes, selects the highest-priority room (`priority DESC`, breaking ties
///   by smallest volume `m^3`, then `volume_id ASC`), mirroring UE 5.9 `UAudioGameplayVolumeSubsystem`.
/// - Closed portals (`openness = 0.0`) preserve muffled `exterior_lpf_hz`, `exterior_gain`, and
///   full room `reverb_wet_mix`.
/// - Opening portals (`openness -> 1.0`) smoothly crossfades exterior LPF/gain and interior reverb
///   wet-mix toward the adjacent room or open air (`20_000.0` Hz, `1.0` gain, `0.0` indoor reverb).
#[must_use]
pub fn evaluate_listener_room_acoustics(
    listener_pos: Vec3,
    rooms: &[AcousticRoomVolume],
    portals: &[AcousticPortalOpening],
) -> ListenerRoomAcoustics {
    let pos = sanitize_vec3(listener_pos);
    let mut containing: Vec<&AcousticRoomVolume> = rooms
        .iter()
        .filter(|r| r.bounds.contains_point(pos))
        .collect();

    if containing.is_empty() {
        // Listener is outside all rooms: outdoor audio is unobstructed; check closest room portal if any.
        let mut out = ListenerRoomAcoustics::default();
        if let Some(nearest_room) = rooms.iter().min_by(|a, b| {
            let da = a.bounds.distance_to_point(pos);
            let db = b.bounds.distance_to_point(pos);
            da.total_cmp(&db)
                .then_with(|| b.priority.cmp(&a.priority))
                .then_with(|| a.volume_id.cmp(&b.volume_id))
        }) {
            let portal_open = portals
                .iter()
                .filter(|p| {
                    (p.room_id == nearest_room.volume_id && p.adjacent_room_id.is_none())
                        || (p.adjacent_room_id == Some(nearest_room.volume_id))
                })
                .map(|p| p.effective_coupling(pos))
                .fold(0.0_f32, f32::max);
            let base_int_lpf = sanitize_f32(nearest_room.interior_lpf_hz, 1_200.0)
                .clamp(MIN_ROOM_LPF_HZ, MAX_OPEN_LPF_HZ);
            let base_int_gain = sanitize_f32(nearest_room.interior_gain, 0.35).clamp(0.0, 1.0);
            out.interior_lpf_hz = log_lerp_hz(base_int_lpf, MAX_OPEN_LPF_HZ, portal_open);
            out.interior_gain = lerp_f32(base_int_gain, 1.0, portal_open);
            out.effective_portal_openness = portal_open;
        }
        return out;
    }

    containing.sort_by(|a, b| {
        b.priority
            .cmp(&a.priority)
            .then_with(|| a.bounds.volume_m3().total_cmp(&b.bounds.volume_m3()))
            .then_with(|| a.volume_id.cmp(&b.volume_id))
    });

    let active = containing[0];
    let base_ext_lpf =
        sanitize_f32(active.exterior_lpf_hz, 900.0).clamp(MIN_ROOM_LPF_HZ, MAX_OPEN_LPF_HZ);
    let base_int_lpf =
        sanitize_f32(active.interior_lpf_hz, 1_200.0).clamp(MIN_ROOM_LPF_HZ, MAX_OPEN_LPF_HZ);
    let base_ext_gain = sanitize_f32(active.exterior_gain, 0.25).clamp(0.0, 1.0);
    let base_int_gain = sanitize_f32(active.interior_gain, 0.35).clamp(0.0, 1.0);
    let base_reverb_wet = sanitize_f32(active.reverb_wet_mix, 0.40).clamp(0.0, 1.0);
    let base_rt60 = sanitize_f32(active.reverb_rt60_secs, 0.9).clamp(0.05, 10.0);
    let transition_time_secs = sanitize_f32(active.transition_time_secs, 0.35).clamp(0.0, 10.0);

    // Find the strongest coupled portal attached to `active.volume_id`.
    let mut best_coupling = 0.0_f32;
    let mut best_adjacent: Option<&AcousticRoomVolume> = None;

    for portal in portals {
        let other_id = if portal.room_id == active.volume_id {
            portal.adjacent_room_id
        } else if portal.adjacent_room_id == Some(active.volume_id) {
            Some(portal.room_id)
        } else {
            continue;
        };

        let coupling = portal.effective_coupling(pos);
        if coupling > best_coupling {
            best_coupling = coupling;
            best_adjacent = other_id.and_then(|id| rooms.iter().find(|r| r.volume_id == id));
        }
    }

    let (target_ext_lpf, target_ext_gain, target_reverb_wet, target_rt60) = match best_adjacent {
        Some(adj) => (
            sanitize_f32(adj.exterior_lpf_hz, MAX_OPEN_LPF_HZ)
                .clamp(MIN_ROOM_LPF_HZ, MAX_OPEN_LPF_HZ)
                .max(base_ext_lpf),
            sanitize_f32(adj.exterior_gain, 1.0)
                .clamp(0.0, 1.0)
                .max(base_ext_gain),
            sanitize_f32(adj.reverb_wet_mix, 0.0).clamp(0.0, 1.0),
            sanitize_f32(adj.reverb_rt60_secs, 0.08).clamp(0.05, 10.0),
        ),
        None => (MAX_OPEN_LPF_HZ, 1.0, 0.0, 0.08),
    };

    let reverb_blend = best_coupling * 0.5;
    ListenerRoomAcoustics {
        active_room_id: Some(active.volume_id),
        active_priority: active.priority,
        exterior_lpf_hz: log_lerp_hz(base_ext_lpf, target_ext_lpf, best_coupling),
        interior_lpf_hz: base_int_lpf,
        exterior_gain: lerp_f32(base_ext_gain, target_ext_gain, best_coupling),
        interior_gain: base_int_gain,
        reverb_wet_mix: lerp_f32(base_reverb_wet, target_reverb_wet, reverb_blend),
        reverb_rt60_secs: lerp_f32(base_rt60, target_rt60, reverb_blend),
        effective_portal_openness: best_coupling,
        transition_time_secs,
    }
}

/// Stateful temporal smoother wrapping [`evaluate_listener_room_acoustics`].
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct AcousticRoomSmoother {
    current: ListenerRoomAcoustics,
    initialized: bool,
}

impl AcousticRoomSmoother {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            current: ListenerRoomAcoustics {
                active_room_id: None,
                active_priority: i32::MIN,
                exterior_lpf_hz: MAX_OPEN_LPF_HZ,
                interior_lpf_hz: MAX_OPEN_LPF_HZ,
                exterior_gain: 1.0,
                interior_gain: 1.0,
                reverb_wet_mix: 0.0,
                reverb_rt60_secs: 0.08,
                effective_portal_openness: 1.0,
                transition_time_secs: 0.35,
            },
            initialized: false,
        }
    }

    #[must_use]
    pub const fn current(&self) -> ListenerRoomAcoustics {
        self.current
    }

    /// Update smoothed room acoustics for `listener_pos` across time step `dt_secs`.
    pub fn update(
        &mut self,
        listener_pos: Vec3,
        rooms: &[AcousticRoomVolume],
        portals: &[AcousticPortalOpening],
        dt_secs: f32,
    ) -> ListenerRoomAcoustics {
        let target = evaluate_listener_room_acoustics(listener_pos, rooms, portals);
        if !self.initialized {
            self.current = target;
            self.initialized = true;
        } else {
            self.current = self.current.interpolate_toward(&target, dt_secs);
        }
        self.current
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_4;

    #[test]
    fn songmap_bidirectional_roundtrip_across_step_tempo_and_meter_shift() {
        // Bar 1 (4/4) at 120 BPM = 4 beats = 3840 ticks = 2.0 s = 2_000_000 us = 96_000 samples @ 48 kHz.
        // At tick 3840 (Bar 2, Beat 1): shift to 160 BPM AND 7/8 time signature!
        let mut map = HarmonixSongMap::new(48_000, HARMONIX_PPQ, 120.0, (4, 4)).unwrap();
        map.add_tempo_event(TempoChangeEvent::step(3840, 160.0))
            .unwrap();
        map.add_time_signature_event(TimeSignatureEvent::new(3840, 7, 8))
            .unwrap();

        assert!((map.tick_to_micros(3840.0) - 2_000_000.0).abs() < 1e-6);
        assert_eq!(map.tick_to_sample_u64(3840.0), 96_000);
        assert_eq!(map.tick_to_bar_beat_tick(3840.0), BarBeatTick::new(2, 1, 0));

        // 7/8 bar has 7 eighth-note beats * 480 ticks = 3360 ticks -> Bar 3 starts at 3840 + 3360 = 7200 ticks.
        // At 160 BPM, 1 quarter (960 ticks) = 375_000 us, so 3360 ticks (3.5 quarters) = 1_312_500 us.
        let bar3_tick = 7200_u64;
        let expected_us = 2_000_000.0 + 1_312_500.0;
        assert!((map.tick_to_micros(bar3_tick as f64) - expected_us).abs() < 1e-6);
        assert!((map.micros_to_tick(expected_us) - bar3_tick as f64).abs() < 1e-6);

        // Mid-bar position in 7/8: Bar 2, Beat 5, Tick 240 -> 3840 + 4*480 + 240 = 6000 ticks
        let pos = BarBeatTick::new(2, 5, 240);
        let tick = map.bar_beat_tick_to_tick(pos);
        assert!((tick - 6000.0).abs() < 1e-9);

        let sample = map.bar_beat_tick_to_sample(pos);
        assert_eq!(map.sample_to_bar_beat_tick(sample), pos);
        let rt_micros = map.sample_to_micros(sample as f64);
        assert!((map.micros_to_sample_u64(rt_micros) as i64 - sample as i64).abs() <= 1);
        assert!((map.sample_to_tick(map.tick_to_sample(6000.0)) - 6000.0).abs() < 1e-6);
    }

    #[test]
    fn songmap_analytical_linear_tempo_ramp_exact_roundtrip() {
        // Ramp linearly from 100 BPM at tick 1920 to 180 BPM at tick 5760, then hold 180 BPM.
        let mut map = HarmonixSongMap::new(48_000, HARMONIX_PPQ, 100.0, (4, 4)).unwrap();
        map.add_tempo_event(TempoChangeEvent::ramp(1920, 100.0, 5760, 180.0))
            .unwrap();

        assert!((map.bpm_at_tick(960.0) - 100.0).abs() < 1e-9);
        assert!((map.bpm_at_tick(3840.0) - 140.0).abs() < 1e-9);
        assert!((map.bpm_at_tick(7680.0) - 180.0).abs() < 1e-9);

        for &tick in &[0.0, 1920.0, 2400.0, 3840.0, 5760.0, 8160.0] {
            let us = map.tick_to_micros(tick);
            let tick_back = map.micros_to_tick(us);
            assert!(
                (tick_back - tick).abs() < 1e-8,
                "tick {tick} -> us {us} -> {tick_back}"
            );

            let sample = map.tick_to_sample(tick);
            let tick_from_sample = map.sample_to_tick(sample);
            assert!((tick_from_sample - tick).abs() < 1e-8);
        }
    }

    #[test]
    fn songmap_meter_shift_4_4_to_3_4_and_7_8_bar_boundaries() {
        let mut map = HarmonixSongMap::new(44_100, HARMONIX_PPQ, 120.0, (4, 4)).unwrap();
        // Bar 2 becomes 3/4 (2880 ticks), Bar 3 becomes 7/8 (3360 ticks)
        map.add_time_signature_at_bar(2, 3, 4).unwrap();
        map.add_time_signature_at_bar(3, 7, 8).unwrap();

        assert_eq!(map.bar_beat_tick_to_tick(BarBeatTick::new(1, 1, 0)), 0.0);
        assert_eq!(map.bar_beat_tick_to_tick(BarBeatTick::new(2, 1, 0)), 3840.0);
        assert_eq!(
            map.bar_beat_tick_to_tick(BarBeatTick::new(3, 1, 0)),
            3840.0 + 2880.0
        );
        assert_eq!(
            map.bar_beat_tick_to_tick(BarBeatTick::new(4, 1, 0)),
            3840.0 + 2880.0 + 3360.0
        );
        assert_eq!(
            map.tick_to_bar_beat_tick(3840.0 + 2880.0 + 3360.0 + 480.0),
            BarBeatTick::new(4, 2, 0)
        );
    }

    #[test]
    fn quantized_stinger_launch_aligns_sixteenth_beat_and_bar_across_bpm_shift() {
        // At 48 kHz: 120 BPM => 24000 samples/beat, 6000 samples/16th, 96000 samples/bar (4/4).
        // At tick 3840 (sample 96_000): jump to 160 BPM (18000 samples/beat, 4500 samples/16th) & 7/8!
        let mut map = HarmonixSongMap::new(48_000, HARMONIX_PPQ, 120.0, (4, 4)).unwrap();
        map.add_tempo_event(TempoChangeEvent::step(3840, 160.0))
            .unwrap();
        map.add_time_signature_event(TimeSignatureEvent::new(3840, 7, 8))
            .unwrap();

        // Inside Bar 1 at sample 1000:
        assert_eq!(
            map.next_quantized_launch_sample(1_000, HarmonixQuantization::NextSixteenth),
            6_000
        );
        assert_eq!(
            map.next_quantized_launch_sample(1_000, HarmonixQuantization::NextBeat),
            24_000
        );
        assert_eq!(
            map.next_quantized_launch_sample(1_000, HarmonixQuantization::NextBar),
            96_000
        );

        // Exactly on Bar 2 downbeat (sample 96_000, 160 BPM, 7/8):
        // 16th note = 4500 samples; 1 eighth-note beat in 7/8 = 480 ticks = 9000 samples;
        // 1 bar of 7/8 = 7 * 9000 = 63_000 samples => Bar 3 at 96_000 + 63_000 = 159_000.
        assert_eq!(
            map.next_quantized_launch_sample(96_000, HarmonixQuantization::NextSixteenth),
            100_500
        );
        assert_eq!(
            map.next_quantized_launch_sample(96_000, HarmonixQuantization::NextBeat),
            105_000
        );
        assert_eq!(
            map.next_quantized_launch_sample(96_000, HarmonixQuantization::NextBar),
            159_000
        );
    }

    #[test]
    fn rhythm_input_judge_windows_and_latency_calibration() {
        // Without calibration: 0 ms -> Perfect, -40 ms -> Great, +80 ms -> Good, -150 -> EarlyMiss, +150 -> LateMiss.
        assert_eq!(
            judge_rhythm_input(1000.0, 1000.0, 0.0),
            RhythmHitJudgment::Perfect { offset_ms: 0.0 }
        );
        assert_eq!(
            judge_rhythm_input(960.0, 1000.0, 0.0),
            RhythmHitJudgment::Great { offset_ms: -40.0 }
        );
        assert_eq!(
            judge_rhythm_input(1080.0, 1000.0, 0.0),
            RhythmHitJudgment::Good { offset_ms: 80.0 }
        );
        assert_eq!(
            judge_rhythm_input(850.0, 1000.0, 0.0),
            RhythmHitJudgment::EarlyMiss { offset_ms: -150.0 }
        );
        assert_eq!(
            judge_rhythm_input(1150.0, 1000.0, 0.0),
            RhythmHitJudgment::LateMiss { offset_ms: 150.0 }
        );

        // With +45 ms Bluetooth/display latency calibration: pressing at 1045 ms aligns to 0 ms Perfect!
        let calibrated = judge_rhythm_input(1045.0, 1000.0, 45.0);
        assert!(
            matches!(calibrated, RhythmHitJudgment::Perfect { offset_ms } if offset_ms.abs() < 1e-9)
        );
        assert!(calibrated.is_hit());
        assert_eq!(calibrated.score_multiplier(), 1.0);
    }

    #[test]
    fn songmap_rejects_invalid_conductor_inputs() {
        assert_eq!(
            HarmonixSongMap::new(0, HARMONIX_PPQ, 120.0, (4, 4)),
            Err(HarmonixError::InvalidSampleRate(0))
        );
        assert_eq!(
            HarmonixSongMap::new(48_000, HARMONIX_PPQ, -10.0, (4, 4)),
            Err(HarmonixError::InvalidBpm(-10.0))
        );
        assert_eq!(
            HarmonixSongMap::new(48_000, HARMONIX_PPQ, 120.0, (4, 7)),
            Err(HarmonixError::IncompatibleDenominator {
                denominator: 7,
                four_ppq: 3840
            })
        );
    }

    #[test]
    fn audiogameplay_volume_nested_priority_sorting_and_obb_containment() {
        let mut outer = AcousticRoomVolume::new(
            1,
            "Warehouse",
            5,
            AcousticVolumeBounds::aabb(Vec3::splat(-20.0), Vec3::splat(20.0)),
        );
        outer.reverb_wet_mix = 0.70;
        outer.exterior_lpf_hz = 1_500.0;

        // Inner rotated 45-deg OBB booth with higher priority (20 > 5)
        let mut inner_booth = AcousticRoomVolume::new(
            2,
            "SoundBooth",
            20,
            AcousticVolumeBounds::obb(
                Vec3::ZERO,
                Vec3::new(3.0, 3.0, 3.0),
                Quat::from_rotation_y(FRAC_PI_4),
            ),
        );
        inner_booth.reverb_wet_mix = 0.10;
        inner_booth.exterior_lpf_hz = 400.0;

        let rooms = vec![outer, inner_booth];

        // Inside booth -> priority 20 SoundBooth wins
        let inside_booth = evaluate_listener_room_acoustics(Vec3::new(1.0, 0.0, 1.0), &rooms, &[]);
        assert_eq!(inside_booth.active_room_id, Some(2));
        assert!((inside_booth.reverb_wet_mix - 0.10).abs() < 1e-5);
        assert!((inside_booth.exterior_lpf_hz - 400.0).abs() < 1e-3);

        // Outside booth (rotated corner would miss if AABB, inside Warehouse) -> Warehouse wins
        let in_warehouse = evaluate_listener_room_acoustics(Vec3::new(8.0, 0.0, 0.0), &rooms, &[]);
        assert_eq!(in_warehouse.active_room_id, Some(1));
        assert!((in_warehouse.reverb_wet_mix - 0.70).abs() < 1e-5);

        // Outside all rooms -> open air
        let outside = evaluate_listener_room_acoustics(Vec3::new(50.0, 0.0, 0.0), &rooms, &[]);
        assert_eq!(outside.active_room_id, None);
        assert_eq!(outside.exterior_lpf_hz, MAX_OPEN_LPF_HZ);
        assert_eq!(outside.exterior_gain, 1.0);
    }

    #[test]
    fn audiogameplay_volume_portal_doorway_closed_vs_open_crossfade() {
        let mut room = AcousticRoomVolume::new(
            10,
            "Cathedral",
            10,
            AcousticVolumeBounds::aabb(Vec3::splat(-10.0), Vec3::splat(10.0)),
        );
        room.exterior_lpf_hz = 600.0;
        room.exterior_gain = 0.15;
        room.reverb_wet_mix = 0.80;

        let closed_door = AcousticPortalOpening::new(1, 10, None, Vec3::new(10.0, 0.0, 0.0), 0.0);
        let half_door = AcousticPortalOpening::new(1, 10, None, Vec3::new(10.0, 0.0, 0.0), 0.5);
        let open_door = AcousticPortalOpening::new(1, 10, None, Vec3::new(10.0, 0.0, 0.0), 1.0);

        let eval_closed =
            evaluate_listener_room_acoustics(Vec3::ZERO, &[room.clone()], &[closed_door]);
        let eval_half = evaluate_listener_room_acoustics(Vec3::ZERO, &[room.clone()], &[half_door]);
        let eval_open = evaluate_listener_room_acoustics(Vec3::ZERO, &[room], &[open_door]);

        // Closed door preserves muffled exterior LPF, heavy exterior attenuation, and full interior reverb
        assert!((eval_closed.exterior_lpf_hz - 600.0).abs() < 1e-3);
        assert!((eval_closed.exterior_gain - 0.15).abs() < 1e-5);
        assert!((eval_closed.reverb_wet_mix - 0.80).abs() < 1e-5);

        // Monotonic doorway crossfade as door opens 0.0 -> 0.5 -> 1.0
        assert!(eval_closed.exterior_lpf_hz < eval_half.exterior_lpf_hz);
        assert!(eval_half.exterior_lpf_hz < eval_open.exterior_lpf_hz);
        assert!((eval_open.exterior_lpf_hz - MAX_OPEN_LPF_HZ).abs() < 1e-2);

        assert!(eval_closed.exterior_gain < eval_half.exterior_gain);
        assert!(eval_half.exterior_gain < eval_open.exterior_gain);
        assert!((eval_open.exterior_gain - 1.0).abs() < 1e-5);

        assert!(eval_closed.reverb_wet_mix > eval_half.reverb_wet_mix);
        assert!(eval_half.reverb_wet_mix > eval_open.reverb_wet_mix);
        assert!((eval_open.reverb_wet_mix - 0.40).abs() < 1e-5);
    }

    #[test]
    fn audiogameplay_volume_temporal_smoother_prevents_abrupt_snaps() {
        let mut room = AcousticRoomVolume::new(
            1,
            "Bunker",
            1,
            AcousticVolumeBounds::aabb(Vec3::splat(-5.0), Vec3::splat(5.0)),
        );
        room.exterior_lpf_hz = 500.0;
        room.exterior_gain = 0.10;
        room.transition_time_secs = 0.5;
        let rooms = [room];

        let mut smoother = AcousticRoomSmoother::new();
        // Start outside
        let s0 = smoother.update(Vec3::new(20.0, 0.0, 0.0), &rooms, &[], 0.016);
        assert_eq!(s0.exterior_lpf_hz, MAX_OPEN_LPF_HZ);

        // Step inside Bunker: one 16 ms tick moves partially rather than snapping instantly to 500 Hz
        let s1 = smoother.update(Vec3::ZERO, &rooms, &[], 0.016);
        assert!(s1.exterior_lpf_hz < MAX_OPEN_LPF_HZ && s1.exterior_lpf_hz > 500.0);
        assert!(s1.exterior_gain < 1.0 && s1.exterior_gain > 0.10);

        // After 5 seconds, converges to target
        let mut s_final = s1;
        for _ in 0..300 {
            s_final = smoother.update(Vec3::ZERO, &rooms, &[], 0.016);
        }
        assert!((s_final.exterior_lpf_hz - 500.0).abs() < 5.0);
        assert!((s_final.exterior_gain - 0.10).abs() < 0.01);
    }

    #[test]
    fn audiogameplay_volume_adjacent_room_portal_couples_reverb_and_proximity() {
        let mut dry_hall = AcousticRoomVolume::new(
            1,
            "DryHall",
            5,
            AcousticVolumeBounds::aabb(Vec3::new(-10.0, -3.0, -5.0), Vec3::new(0.0, 3.0, 5.0)),
        );
        dry_hall.reverb_wet_mix = 0.10;
        dry_hall.exterior_lpf_hz = 700.0;

        let mut wet_cavern = AcousticRoomVolume::new(
            2,
            "WetCavern",
            5,
            AcousticVolumeBounds::aabb(Vec3::new(0.01, -3.0, -5.0), Vec3::new(20.0, 3.0, 5.0)),
        );
        wet_cavern.reverb_wet_mix = 0.90;
        wet_cavern.exterior_lpf_hz = 12_000.0;

        let door =
            AcousticPortalOpening::new(1, 1, Some(2), Vec3::ZERO, 1.0).with_proximity_radius(8.0);
        let rooms = [dry_hall, wet_cavern];

        // Standing right at doorway (0,0,0) -> full coupling blends dry hall reverb up toward cavern
        let near_door =
            evaluate_listener_room_acoustics(Vec3::new(-0.5, 0.0, 0.0), &rooms, &[door]);
        // Standing far from doorway (-7.5,0,0) -> weak coupling keeps dry hall dry
        let far_from_door =
            evaluate_listener_room_acoustics(Vec3::new(-7.5, 0.0, 0.0), &rooms, &[door]);

        assert_eq!(near_door.active_room_id, Some(1));
        assert!(near_door.reverb_wet_mix > far_from_door.reverb_wet_mix);
        assert!(near_door.exterior_lpf_hz > far_from_door.exterior_lpf_hz);
    }
}
