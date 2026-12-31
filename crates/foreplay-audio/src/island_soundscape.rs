// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Island soundscape: every sound of an open-world island from procedural
//! synths, no samples.
//!
//! - Beds through [`FernbankSoundscapeEngine`]: surf and swash by shore
//!   distance, wind, rain, thunder, water splashes, the player's weapons and
//!   blade, loot chimes.
//! - Wildlife: bird song phrases (FM chirps) and cicadas by day, cricket
//!   trills at night, placed around the listener.
//! - Cars ([`EngineTelemetry`]): firing-order engine by RPM and load with
//!   intake / exhaust filtering, Doppler, tyre roll noise by surface, squeal
//!   by slip on hard ground, crunch on gravel and sand.
//! - A steam train ([`TrainTelemetry`]), see `train_voice`.
//! - One-shots ([`IslandSound`]): crashes and glass on modal resonator banks
//!   ([`ModalResonatorBank`]), explosions, footsteps by surface, UI blips,
//!   skateboard pop / land; the skateboard roll and grind is
//!   [`SkateFoleySynth`].
//! - Every world sound is placed relative to the listener with
//!   inverse-distance attenuation, equal-power panning and air
//!   absorption; the master bus is NaN-safe and soft-limited below 0 dBFS.

use crate::band_voice::{BandStem, BandVoice, VOICE};
use crate::crowd_murmur::{CrowdMoodHistogram, CrowdMurmurBed};
use crate::fernbank_soundscape::{FernbankSoundscapeEngine, SoundscapeEnvState, SoundscapeEvent};
use crate::physical_metasound::{ModalResonatorBank, SurfaceMaterialModalPreset};
use crate::procedural_synth::SkateFoleySynth;
use crate::spatial3d::AudioListener3D;
use crate::train_voice::{TrainTelemetry, TrainVoice};
use crate::voice_stream::{
    DEFAULT_RING_FRAMES, PoppedVoiceFrame, StreamViseme, VoiceStreamConsumer, VoiceStreamProducer,
    voice_stream_channel,
};
use bevy_math::Vec3;
use std::f32::consts::TAU;
use std::sync::Arc;

/// Ground under a foot or a tyre.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepSurface {
    Sand,
    WetSand,
    Grass,
    Dirt,
    Stone,
    Asphalt,
    Wood,
    Metal,
    Water,
    /// Dry fallen leaves: sparse sharp crackles.
    LeafLitter,
    /// Fresh snow: a squeaky, compressing crunch.
    Snow,
}

impl StepSurface {
    pub const ALL: [StepSurface; 11] = [Self::Sand, Self::WetSand, Self::Grass, Self::Dirt, Self::Stone, Self::Asphalt, Self::Wood, Self::Metal, Self::Water, Self::LeafLitter, Self::Snow];

    /// Hard, smooth ground: tyres squeal on it.
    #[must_use]
    pub fn hard(self) -> bool {
        matches!(self, Self::Asphalt | Self::Stone | Self::Metal | Self::Wood)
    }

    fn modal(self) -> Option<SurfaceMaterialModalPreset> {
        match self {
            Self::Stone | Self::Asphalt => Some(SurfaceMaterialModalPreset::WetConcrete),
            Self::Wood => Some(SurfaceMaterialModalPreset::HollowWood),
            Self::Metal => Some(SurfaceMaterialModalPreset::TemperedSteel),
            _ => None,
        }
    }
}

/// Continuous ambience inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IslandAmbience {
    pub distance_to_shore_m: f32,
    /// Swell / breaking energy 0..2.
    pub wave_energy: f32,
    pub rain: f32,
    pub wind_mps: f32,
    /// 0 night .. 1 day.
    pub daylight: f32,
    /// 0 bare rock / town .. 1 dense trees and grass (wildlife density).
    pub vegetation: f32,
    pub underwater_depth_m: f32,
    pub airspeed_mps: f32,
    pub wingsuit: bool,
}

impl Default for IslandAmbience {
    fn default() -> Self {
        Self { distance_to_shore_m: 60.0, wave_energy: 0.5, rain: 0.0, wind_mps: 4.0, daylight: 1.0, vegetation: 0.6, underwater_depth_m: 0.0, airspeed_mps: 0.0, wingsuit: false }
    }
}

/// One car's sound state this block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineTelemetry {
    pub pos: Vec3,
    pub vel: Vec3,
    pub rpm: f32,
    /// 0 coasting .. 1 full load.
    pub load: f32,
    /// Largest tyre slip 0..1 (squeal on hard ground, spray on loose).
    pub slip: f32,
    /// Road speed (m/s) for tyre roll noise.
    pub speed: f32,
    pub surface: StepSurface,
    /// Cylinders (4, 6, 8): firing frequency and character.
    pub cylinders: u8,
    /// The engine is running (wrecks and parked cars: false).
    pub running: bool,
}

/// A one-off sound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IslandSound {
    Footstep { pos: Vec3, surface: StepSurface, speed: f32 },
    /// Car / body impact; `impulse` in N s (5 tap .. 2000 big crash).
    Crash { pos: Vec3, impulse: f32 },
    Glass { pos: Vec3 },
    Explosion { pos: Vec3 },
    /// The player's gun (0 rifle, 1 pistol, 2 shotgun, 3 sniper, 4 coil).
    Gunshot { weapon: u8 },
    /// The player's blade swing (combo step 0, 1, 2+).
    Blade { combo: u8 },
    Splash { pos: Vec3, intensity: f32 },
    Thunder { distance_m: f32 },
    /// UI: 0 select, 1 confirm, 2 back / error, 3 toast.
    UiBlip { kind: u8 },
    Loot,
    SkatePop { pos: Vec3 },
    SkateLand { pos: Vec3, hard: bool },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Rng(u64);

impl Rng {
    #[cfg(test)]
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    pub(crate) fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / 16_777_216.0
    }
    pub(crate) fn n(&mut self) -> f32 {
        self.f() * 2.0 - 1.0
    }
}

/// State-variable filter (low, band, high).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Svf {
    lo: f32,
    bp: f32,
}

impl Svf {
    /// Trapezoidal (zero-delay feedback) state-variable filter coefficients
    /// for a block with constant cutoff `hz`, resonance `q`, and sample rate `sr`.
    pub(crate) fn coeffs(hz: f32, q: f32, sr: f32) -> (f32, f32, f32) {
        let g = (std::f32::consts::PI * (hz / sr).clamp(1e-4, 0.49)).tan();
        let k = 1.0 / q.max(0.3);
        let a1 = 1.0 / (1.0 + g * (g + k));
        (g, k, a1)
    }

    /// Run one sample using precomputed [`Self::coeffs`] (no per-sample `tan()`).
    #[inline]
    pub(crate) fn run_coeffs(&mut self, x: f32, g: f32, k: f32, a1: f32) -> (f32, f32, f32) {
        let v3 = x - self.lo;
        let v1 = a1 * self.bp + g * a1 * v3;
        let v2 = self.lo + g * v1;
        self.bp = 2.0 * v1 - self.bp;
        self.lo = 2.0 * v2 - self.lo;
        if !self.lo.is_finite() || !self.bp.is_finite() {
            *self = Self::default();
            return (0.0, 0.0, 0.0);
        }
        (v2, v1, x - k * v1 - v2)
    }

    /// Trapezoidal (zero-delay feedback) state-variable filter: stable at any
    /// cutoff and Q. Returns (low, band, high).
    pub(crate) fn run(&mut self, x: f32, hz: f32, q: f32, sr: f32) -> (f32, f32, f32) {
        let (g, k, a1) = Self::coeffs(hz, q, sr);
        self.run_coeffs(x, g, k, a1)
    }
}

/// Listener-relative placement: stereo gains and an air-absorption cutoff.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Place {
    pub(crate) l: f32,
    pub(crate) r: f32,
    pub(crate) air_hz: f32,
}

pub(crate) fn place(listener: &AudioListener3D, pos: Vec3, unit: f32, max_d: f32) -> Place {
    if !pos.is_finite()
        || !listener.position.is_finite()
        || !unit.is_finite()
        || !max_d.is_finite()
        || max_d <= 0.0
    {
        return Place { l: 0.0, r: 0.0, air_hz: 18_000.0 };
    }
    let diff = pos - listener.position;
    let d = diff.length();
    if !d.is_finite() {
        return Place { l: 0.0, r: 0.0, air_hz: 18_000.0 };
    }
    let g = if d > max_d {
        0.0
    } else {
        let ref_dist = unit.max(0.001);
        let max_dist = max_d.max(ref_dist + 0.001);
        let atten = if d <= ref_dist {
            1.0
        } else if d >= max_dist {
            0.0
        } else {
            let denom = ref_dist + (d - ref_dist);
            if denom > 1e-6 { (ref_dist / denom).clamp(0.0, 1.0) } else { 1.0 }
        };
        atten * (1.0 - (d / max_d).powi(4)).max(0.0)
    };
    let [l, r] = if d <= 1e-6 {
        [std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2]
    } else {
        let pan = (diff / d).dot(listener.right()).clamp(-1.0, 1.0);
        let angle = (pan + 1.0) * std::f32::consts::FRAC_PI_4;
        [angle.cos(), angle.sin()]
    };
    // equal power at centre is -3 dB: normalise so a centred sound keeps unit gain
    let k = std::f32::consts::SQRT_2 * g;
    Place { l: l * k, r: r * k, air_hz: (18_000.0 / (1.0 + d * 0.012)).max(900.0) }
}

#[derive(Clone, Copy, Debug)]
enum ShotKind {
    Step { surface: StepSurface, speed: f32 },
    Crash { impulse: f32 },
    Glass,
    Explosion,
    Blip { kind: u8 },
    Pop,
    Land { hard: bool },
}

/// A positioned one-shot voice.
#[derive(Clone, Debug)]
struct OneShot {
    kind: ShotKind,
    pos: Vec3,
    age: u32,
    len: u32,
    bank: Option<ModalResonatorBank>,
    f1: Svf,
    f2: Svf,
    air: Svf,
    phase: f32,
    grains: [(u32, f32); 6],
}

/// Running car voice.
#[derive(Clone, Debug)]
struct EngineVoice {
    id: u32,
    tel: EngineTelemetry,
    rpm: f32,
    load: f32,
    gain: f32,
    phase: f32,
    sub: f32,
    exhaust: Svf,
    intake: Svf,
    road: Svf,
    squeal: Svf,
    air: Svf,
    vib: f32,
    stale: u32,
}

/// A bird phrase or an insect / cricket voice in the trees around the listener.
#[derive(Clone, Copy, Debug, Default)]
struct Critter {
    active: bool,
    kind: u8, // 0 bird, 1 cicada, 2 cricket
    pos: Vec3,
    age: u32,
    len: u32,
    f0: f32,
    phase: f32,
    phase2: f32,
    notes: u8,
    bp: Svf,
}

/// [`AcousticPulse::source_kind`] tag for a recorded [`BandVoice`] emission.
pub const PULSE_SOURCE_RECORDED: u8 = 0;
/// [`AcousticPulse::source_kind`] tag for a streaming [`StreamVoiceSlot`] emission.
pub const PULSE_SOURCE_STREAMING: u8 = 1;

/// Acoustic emission pulse recorded during [`IslandSoundscape::render`] for each
/// active voice (`28 B` exact POD, zero heap allocations).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AcousticPulse {
    pub slot: u32,
    pub pos: [f32; 3],
    pub db_spl: f32,
    pub effort_kind: u8,
    pub source_kind: u8,
    pub rms: f32,
}

const _: () = assert!(std::mem::size_of::<AcousticPulse>() == 28);

#[inline]
fn make_acoustic_pulse(
    slot: u32,
    pos: Vec3,
    effort: VoiceEffort,
    source_kind: u8,
    rms: f32,
) -> AcousticPulse {
    let clean_rms = if rms.is_finite() { rms.max(0.0) } else { 0.0 };
    let db_raw = effort.db_spl_1m() + 20.0 * (clean_rms / 0.15).max(1e-3).log10();
    let db_spl = if db_raw.is_finite() {
        db_raw.clamp(0.0, 110.0)
    } else {
        0.0
    };
    AcousticPulse {
        slot,
        pos: [pos.x, pos.y, pos.z],
        db_spl,
        effort_kind: effort.effort_kind(),
        source_kind,
        rms: clean_rms,
    }
}

/// Computes pre-attenuation source RMS across `[start_s, start_s + n/sr)` from raw stems.
fn stem_slice_rms(stems: &[BandStem], start_s: f64, n: usize, sr: f32) -> f32 {
    if stems.is_empty() || n == 0 {
        return 0.0;
    }
    let step = 1.0 / f64::from(sr);
    let mut sum_sq = 0.0_f64;
    for i in 0..n {
        let t = start_s + (i as f64) * step;
        if !(t >= 0.0) {
            continue;
        }
        let mut s = 0.0_f32;
        for stem in stems {
            let x = t * f64::from(stem.rate);
            if x >= 0.0 {
                if let Some(&v) = stem.samples.get(x as usize) {
                    s += v;
                }
            }
        }
        sum_sq += f64::from(s) * f64::from(s);
    }
    (sum_sq / (n as f64)).sqrt() as f32
}

struct RecordedVoice {
    who: u32,
    voice: BandVoice,
    effort: VoiceEffort,
    source: Arc<[BandStem]>,
    source_told: f64,
    source_played: f64,
}

/// Causal 4-tap Catmull-Rom cubic Hermite interpolation over `[p0, p1, p2, p3]`
/// at fractional offset `t` in `[0.0, 1.0)` on interval `[p1, p2]`.
#[inline]
fn catmull_rom(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let raw = p1
        + 0.5
            * t
            * (p2 - p0
                + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3
                    + t * (3.0 * (p1 - p2) + p3 - p0)));
    if raw.is_finite() {
        raw.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// One pre-allocated 3D spatial streaming voice slot inside [`IslandSoundscape`].
///
/// Consumes `20 ms` SPSC frames across arbitrary host render block sizes with
/// zero dropped samples, zero heap allocations, 4-tap Catmull-Rom resampling,
/// and sample-locked viseme tracking.
#[derive(Debug)]
struct StreamVoiceSlot {
    producer: Option<VoiceStreamProducer>,
    consumer: VoiceStreamConsumer,
    active: bool,
    pos: Vec3,
    effort: VoiceEffort,
    gains: [f32; 2],
    gains_initialized: bool,
    air: Svf,
    cur_frame: PoppedVoiceFrame,
    cursor: usize,
    phase: f64,
    /// Last 3 source samples carried seamlessly across `20 ms` frame boundaries
    /// for causal 4-tap Catmull-Rom interpolation.
    hist: [f32; 3],
    viseme_cursor: usize,
    latest_viseme: Option<(u64, StreamViseme)>,
}

impl StreamVoiceSlot {
    fn new(ring_frames: usize) -> Self {
        let (producer, consumer) = voice_stream_channel(ring_frames);
        Self {
            producer: Some(producer),
            consumer,
            active: false,
            pos: Vec3::ZERO,
            effort: VoiceEffort::Conversational,
            gains: [0.0; 2],
            gains_initialized: false,
            air: Svf::default(),
            cur_frame: PoppedVoiceFrame::default(),
            cursor: 0,
            phase: 0.0,
            hist: [0.0; 3],
            viseme_cursor: 0,
            latest_viseme: None,
        }
    }

    fn reset_playback(&mut self) {
        self.cur_frame.len = 0;
        self.cur_frame.viseme_len = 0;
        self.cursor = 0;
        self.phase = 0.0;
        self.hist = [0.0; 3];
        self.viseme_cursor = 0;
        self.latest_viseme = None;
        self.air = Svf::default();
    }

    #[inline]
    fn push_hist(hist: &mut [f32; 3], samples: &[f32]) {
        let n = samples.len();
        if n >= 3 {
            *hist = [samples[n - 3], samples[n - 2], samples[n - 1]];
        } else if n == 2 {
            *hist = [hist[2], samples[0], samples[1]];
        } else if n == 1 {
            *hist = [hist[1], hist[2], samples[0]];
        }
    }

    fn load_next_frame(&mut self) -> bool {
        while self.consumer.pop_live_frame(&mut self.cur_frame) {
            self.cursor = 0;
            self.viseme_cursor = 0;
            if self.cur_frame.len > 0 {
                return true;
            }
        }
        false
    }

    fn render(&mut self, listener: &AudioListener3D, sr: f32, out: &mut [[f32; 2]]) -> f32 {
        if !self.active || out.is_empty() {
            return 0.0;
        }
        let cur_epoch = self.consumer.epoch();
        if self.cur_frame.len > 0 && self.cur_frame.epoch != cur_epoch {
            self.reset_playback();
        }

        let pl = place(
            listener,
            self.pos,
            self.effort.ref_distance_m(),
            self.effort.max_distance_m(),
        );
        let now = [pl.l, pl.r];
        let was = if self.gains_initialized {
            self.gains
        } else {
            self.gains_initialized = true;
            now
        };
        let culled = was == [0.0, 0.0] && now == [0.0, 0.0];
        let stationary = was == now;
        let (g, svf_k, a1) = if culled {
            self.air = Svf::default();
            (0.0, 0.0, 0.0)
        } else {
            Svf::coeffs(pl.air_hz, 0.7, sr)
        };

        let n_len = out.len();
        let inv_n = 1.0 / (n_len as f32);
        let mut idx = 0usize;
        let mut sum_sq = 0.0_f32;
        let mut rendered_samples = 0usize;

        while idx < n_len {
            // Ensure we have an active frame with remaining samples.
            if self.cur_frame.len == 0
                || self.cursor >= self.cur_frame.len
                || self.phase >= self.cur_frame.len as f64
            {
                if self.cur_frame.len > 0 {
                    let old_len = self.cur_frame.len;
                    Self::push_hist(&mut self.hist, &self.cur_frame.samples[..old_len]);
                    if self.phase >= old_len as f64 {
                        self.phase -= old_len as f64;
                    } else {
                        self.phase = 0.0;
                    }
                }
                if !self.load_next_frame() {
                    self.cur_frame.len = 0;
                    self.cur_frame.viseme_len = 0;
                    self.cursor = 0;
                    self.phase = 0.0;
                    self.hist = [0.0; 3];
                    self.viseme_cursor = 0;
                    self.latest_viseme = None;
                    if !culled {
                        // Drain remaining air filter state smoothly with silence.
                        if stationary {
                            let gl = now[0];
                            let gr = now[1];
                            for o in &mut out[idx..] {
                                let (s, _, _) = self.air.run_coeffs(0.0, g, svf_k, a1);
                                o[0] += s * gl;
                                o[1] += s * gr;
                            }
                        } else {
                            for (off, o) in out[idx..].iter_mut().enumerate() {
                                let u = ((idx + off + 1) as f32) * inv_n;
                                let (s, _, _) = self.air.run_coeffs(0.0, g, svf_k, a1);
                                o[0] += s * (was[0] + (now[0] - was[0]) * u);
                                o[1] += s * (was[1] + (now[1] - was[1]) * u);
                            }
                        }
                    }
                    break;
                }
                // Advance past short frames if fractional phase carried past frame length.
                while self.phase >= self.cur_frame.len as f64 {
                    while self.viseme_cursor < self.cur_frame.viseme_len {
                        self.latest_viseme = Some((
                            self.cur_frame.epoch,
                            self.cur_frame.visemes[self.viseme_cursor],
                        ));
                        self.viseme_cursor += 1;
                    }
                    let old_len = self.cur_frame.len;
                    Self::push_hist(&mut self.hist, &self.cur_frame.samples[..old_len]);
                    self.phase -= old_len as f64;
                    if !self.load_next_frame() {
                        self.cur_frame.len = 0;
                        self.cur_frame.viseme_len = 0;
                        self.cursor = 0;
                        self.phase = 0.0;
                        self.hist = [0.0; 3];
                        self.viseme_cursor = 0;
                        self.latest_viseme = None;
                        break;
                    }
                }
                if self.cur_frame.len == 0 {
                    continue;
                }
            }

            let frame_sr = if self.cur_frame.sample_rate > 0 {
                f64::from(self.cur_frame.sample_rate)
            } else {
                f64::from(sr)
            };
            let is_unity_rate =
                (frame_sr - f64::from(sr)).abs() < 0.5 && self.phase.fract() == 0.0;

            if is_unity_rate {
                let start = self.phase as usize;
                self.cursor = start;
                let avail = self.cur_frame.len - start;
                let chunk = (n_len - idx).min(avail);
                let end_cursor = start + chunk;

                while self.viseme_cursor < self.cur_frame.viseme_len
                    && usize::from(self.cur_frame.visemes[self.viseme_cursor].offset_samples)
                        < end_cursor
                {
                    self.latest_viseme = Some((
                        self.cur_frame.epoch,
                        self.cur_frame.visemes[self.viseme_cursor],
                    ));
                    self.viseme_cursor += 1;
                }

                if !culled {
                    let src = &self.cur_frame.samples[start..end_cursor];
                    let dst = &mut out[idx..idx + chunk];
                    if stationary {
                        let gl = now[0];
                        let gr = now[1];
                        for (o, &raw) in dst.iter_mut().zip(src) {
                            sum_sq += raw * raw;
                            let (s, _, _) = self.air.run_coeffs(raw, g, svf_k, a1);
                            o[0] += s * gl;
                            o[1] += s * gr;
                        }
                    } else {
                        for (off, (o, &raw)) in dst.iter_mut().zip(src).enumerate() {
                            sum_sq += raw * raw;
                            let u = ((idx + off + 1) as f32) * inv_n;
                            let (s, _, _) = self.air.run_coeffs(raw, g, svf_k, a1);
                            o[0] += s * (was[0] + (now[0] - was[0]) * u);
                            o[1] += s * (was[1] + (now[1] - was[1]) * u);
                        }
                    }
                    rendered_samples += chunk;
                } else {
                    for &raw in &self.cur_frame.samples[start..end_cursor] {
                        sum_sq += raw * raw;
                    }
                    rendered_samples += chunk;
                }

                self.cursor = end_cursor;
                self.phase = end_cursor as f64;
                idx += chunk;
            } else {
                let step = frame_sr / f64::from(sr);
                let frame_len = self.cur_frame.len;
                let frame_len_f = frame_len as f64;
                let h0 = self.hist[0];
                let h1 = self.hist[1];
                let h2 = self.hist[2];
                let samples = &self.cur_frame.samples[..frame_len];
                while idx < n_len && self.phase < frame_len_f {
                    let i = self.phase as usize;
                    let frac = (self.phase - i as f64) as f32;
                    let (p0, p1, p2) = match i {
                        0 => (h0, h1, h2),
                        1 => (h1, h2, samples[0]),
                        2 => (h2, samples[0], samples[1]),
                        _ => (samples[i - 3], samples[i - 2], samples[i - 1]),
                    };
                    let p3 = samples[i];
                    let raw = catmull_rom(p0, p1, p2, p3, frac);

                    self.phase += step;
                    while self.viseme_cursor < self.cur_frame.viseme_len
                        && f64::from(self.cur_frame.visemes[self.viseme_cursor].offset_samples)
                            < self.phase
                    {
                        self.latest_viseme = Some((
                            self.cur_frame.epoch,
                            self.cur_frame.visemes[self.viseme_cursor],
                        ));
                        self.viseme_cursor += 1;
                    }

                    sum_sq += raw * raw;
                    rendered_samples += 1;
                    if !culled {
                        let (s, _, _) = self.air.run_coeffs(raw, g, svf_k, a1);
                        if stationary {
                            out[idx][0] += s * now[0];
                            out[idx][1] += s * now[1];
                        } else {
                            let u = ((idx + 1) as f32) * inv_n;
                            out[idx][0] += s * (was[0] + (now[0] - was[0]) * u);
                            out[idx][1] += s * (was[1] + (now[1] - was[1]) * u);
                        }
                    }
                    idx += 1;
                }
                self.cursor = (self.phase as usize).min(frame_len);
            }
        }

        self.gains = now;
        if rendered_samples > 0 {
            (sum_sq / rendered_samples as f32).sqrt()
        } else {
            0.0
        }
    }
}

/// Procedural island audio mixer (stereo, any sample rate).
pub struct IslandSoundscape {
    sr: f32,
    listener: AudioListener3D,
    amb: IslandAmbience,
    bed: FernbankSoundscapeEngine,
    shots: Vec<OneShot>,
    engines: Vec<EngineVoice>,
    critters: [Critter; 10],
    critter_wait: f32,
    skate: SkateFoleySynth,
    skate_pos: Option<Vec3>,
    skate_gain: f32,
    train: Option<TrainVoice>,
    band: Option<BandVoice>,
    /// People who talk or sing, by the number the game gave them.
    voices: Vec<RecordedVoice>,
    /// Pre-allocated SPSC spatial streaming voice slots (`MAX_ACTIVE_VOICES`).
    stream_voices: Box<[StreamVoiceSlot]>,
    /// Unified 10,000-person acoustic crowd murmur bed (1 single DSP slot).
    murmur: CrowdMurmurBed,
    /// Zero-alloc fixed pool of per-block voice [`AcousticPulse`] emissions.
    pulses: [AcousticPulse; MAX_ACTIVE_VOICES],
    pulse_len: usize,
    voice_scratch: Vec<[f32; 2]>,
    rng: Rng,
    bed_l: Vec<f32>,
    bed_r: Vec<f32>,
    skate_buf: Vec<[f32; 2]>,
    lim: f32,
}

impl std::fmt::Debug for IslandSoundscape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IslandSoundscape").field("sr", &self.sr).field("shots", &self.shots.len()).field("engines", &self.engines.len()).finish()
    }
}

const MAX_SHOTS: usize = 48;
const MAX_ENGINES: usize = 10;

/// Fixed scratch-buffer chunk capacity for [`IslandSoundscape::render`] so
/// blocks of any length render with zero heap allocations and zero buffer growth.
/// Multiple of `fernbank_soundscape::MODAL_CHUNK_SIZE` (512) for exact bed parity.
const RENDER_CHUNK_FRAMES: usize = 1024;

/// Maximum simultaneous active NPC voices rendered by [`IslandSoundscape`].
///
/// Bounding active voices guarantees deterministic audio-thread CPU in crowded
/// towns while culling distant speakers first.
pub const MAX_ACTIVE_VOICES: usize = 16;

/// Vocal effort setting the near reference distance and maximum audible reach (m).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VoiceEffort {
    /// Quiet close-range speech (`[0.5 m, 8.0 m]`).
    Whisper,
    /// Normal spoken dialogue (`[1.5 m, 45.0 m]`).
    #[default]
    Conversational,
    /// Loud shouting across open ground (`[3.0 m, 90.0 m]`).
    Shouting,
    /// Projected singing voice (`[2.5 m, 80.0 m]`).
    Sung,
}

impl VoiceEffort {
    /// `[full_gain_m, silent_m]` attenuation bounds for this vocal effort.
    #[must_use]
    pub const fn range_m(self) -> [f32; 2] {
        match self {
            Self::Whisper => [0.5, 8.0],
            Self::Conversational => VOICE,
            Self::Shouting => [3.0, 90.0],
            Self::Sung => [2.5, 80.0],
        }
    }

    /// Near reference distance (m) inside which the voice keeps full gain.
    #[must_use]
    pub const fn ref_distance_m(self) -> f32 {
        self.range_m()[0]
    }

    /// Maximum audible reach (m) beyond which the voice is culled.
    #[must_use]
    pub const fn max_distance_m(self) -> f32 {
        self.range_m()[1]
    }

    /// Reference sound-pressure level (dB SPL) at 1 meter from the mouth.
    #[must_use]
    pub const fn db_spl_1m(self) -> f32 {
        match self {
            Self::Whisper => 40.0,
            Self::Conversational => 62.0,
            Self::Sung => 78.0,
            Self::Shouting => 88.0,
        }
    }

    /// Compact numeric tag for [`AcousticPulse::effort_kind`].
    #[must_use]
    pub const fn effort_kind(self) -> u8 {
        match self {
            Self::Whisper => 0,
            Self::Conversational => 1,
            Self::Shouting => 2,
            Self::Sung => 3,
        }
    }
}

impl IslandSoundscape {
    #[must_use]
    pub fn new(sample_rate: f32) -> Self {
        let sr = if sample_rate.is_finite() && sample_rate > 8000.0 { sample_rate } else { 48_000.0 };
        let mut bed = FernbankSoundscapeEngine::with_sample_rate(sr);
        bed.set_env(SoundscapeEnvState::silent());
        bed.snap_env_smoothers();
        Self {
            sr,
            listener: AudioListener3D::default(),
            amb: IslandAmbience { daylight: 1.0, ..IslandAmbience::default() },
            bed,
            shots: Vec::new(),
            engines: Vec::new(),
            critters: [Critter::default(); 10],
            critter_wait: 0.5,
            skate: SkateFoleySynth::new(),
            skate_pos: None,
            skate_gain: 0.0,
            train: None,
            band: None,
            voices: Vec::new(),
            stream_voices: (0..MAX_ACTIVE_VOICES)
                .map(|_| StreamVoiceSlot::new(DEFAULT_RING_FRAMES))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            murmur: CrowdMurmurBed::new(sr),
            pulses: [AcousticPulse::default(); MAX_ACTIVE_VOICES],
            pulse_len: 0,
            voice_scratch: vec![[0.0; 2]; RENDER_CHUNK_FRAMES],
            rng: Rng(0x9e37_79b9_7f4a_7c15),
            bed_l: vec![0.0; RENDER_CHUNK_FRAMES],
            bed_r: vec![0.0; RENDER_CHUNK_FRAMES],
            skate_buf: vec![[0.0; 2]; RENDER_CHUNK_FRAMES],
            lim: 1.0,
        }
    }

    #[must_use]
    pub fn sample_rate(&self) -> f32 {
        self.sr
    }

    /// Ears: camera position, look direction and velocity.
    pub fn set_listener(&mut self, pos: Vec3, forward: Vec3, vel: Vec3) {
        let f = Vec3::new(forward.x, 0.0, forward.z).normalize_or(Vec3::NEG_Z);
        self.listener = AudioListener3D { position: pos, forward: f, up: Vec3::Y, velocity: vel };
    }

    /// Surf, wind, rain, wildlife inputs.
    pub fn set_ambience(&mut self, a: IslandAmbience) {
        self.amb = a;
        self.bed.set_env(SoundscapeEnvState {
            distance_to_shore_m: a.distance_to_shore_m,
            wave_energy: a.wave_energy,
            rain_intensity: a.rain,
            wind_speed_mps: a.wind_mps,
            player_airspeed_mps: a.airspeed_mps,
            wingsuit_active: a.wingsuit,
            underwater_depth_m: a.underwater_depth_m,
        });
    }

    /// Ambience changes apply at once (no fade in), e.g. for a fresh start.
    pub fn snap_ambience(&mut self) {
        self.bed.snap_env_smoothers();
    }

    /// Update (or start) car `id`'s engine and tyres. Cars not updated for
    /// ~0.25 s fade out.
    pub fn set_engine(&mut self, id: u32, tel: EngineTelemetry) {
        if let Some(v) = self.engines.iter_mut().find(|v| v.id == id) {
            v.tel = tel;
            v.stale = 0;
            return;
        }
        let d = (tel.pos - self.listener.position).length();
        if d > 160.0 {
            return;
        }
        if self.engines.len() >= MAX_ENGINES {
            // replace the farthest
            let lp = self.listener.position;
            if let Some((k, far)) = self.engines.iter().enumerate().map(|(k, v)| (k, (v.tel.pos - lp).length())).max_by(|a, b| a.1.total_cmp(&b.1)) {
                if far <= d {
                    return;
                }
                self.engines.swap_remove(k);
            }
        }
        self.engines.push(EngineVoice { id, tel, rpm: tel.rpm, load: tel.load, gain: 0.0, phase: 0.0, sub: 0.0, exhaust: Svf::default(), intake: Svf::default(), road: Svf::default(), squeal: Svf::default(), air: Svf::default(), vib: 0.0, stale: 0 });
    }

    /// The skateboard: `Some((pos, speed m/s, roughness 0..1, grinding, airspeed))` while out.
    pub fn set_skate(&mut self, s: Option<(Vec3, f32, f32, bool, f32)>) {
        match s {
            Some((p, speed, rough, grind, air)) => {
                self.skate.set_telemetry(speed, rough, grind, air);
                self.skate_pos = Some(p);
            }
            None => {
                self.skate.set_telemetry(0.0, 0.0, false, 0.0);
            }
        }
    }

    /// The steam train; it fades when not updated for a while. `whistle` starts a blast of it.
    pub fn set_train(&mut self, tel: TrainTelemetry, whistle: bool) {
        let v = self.train.get_or_insert_with(|| TrainVoice::new(tel));
        v.tel = tel;
        v.stale = 0;
        if whistle {
            v.blow();
        }
    }

    /// People who play together, `t` seconds into their piece: each of `stems` is heard from its
    /// place. It fades when not updated for a while.
    pub fn set_band(&mut self, stems: &Arc<[BandStem]>, places: &[Vec3], t: f32) {
        self.band.get_or_insert_with(|| BandVoice::new(stems, t)).tell(stems, places, t);
    }

    /// Somebody talks or sings: `line` is heard from their `mouth`, `t` seconds into it. Tell it
    /// every tick with the time that also moves the face; it fades when not told for a while, and
    /// at once when `who` begins another line.
    pub fn set_voice(&mut self, who: u32, line: &Arc<[BandStem]>, mouth: Vec3, t: f32) {
        self.set_voice_with_effort(who, line, mouth, t, VoiceEffort::Conversational);
    }

    /// Like [`Self::set_voice`], with explicit [`VoiceEffort`] attenuation bounds.
    ///
    /// At most [`MAX_ACTIVE_VOICES`] active voices render simultaneously; when
    /// full, the farthest active speaker fades out only if the newcomer is closer.
    pub fn set_voice_with_effort(
        &mut self,
        who: u32,
        line: &Arc<[BandStem]>,
        mouth: Vec3,
        t: f32,
        effort: VoiceEffort,
    ) {
        if !mouth.is_finite() {
            self.hush(who);
            return;
        }
        let range = effort.range_m();
        let dist = mouth.distance(self.listener.position);
        if let Some(rv) = self
            .voices
            .iter_mut()
            .find(|rv| rv.who == who && rv.voice.plays(line) && !rv.voice.is_leaving())
        {
            if dist >= range[1] {
                rv.voice.leave();
                return;
            }
            rv.effort = effort;
            rv.voice.set_range(range);
            rv.voice.tell(line, &[mouth], t);
            rv.source_told = f64::from(t);
            return;
        }
        if dist >= range[1] {
            self.hush(who);
            return;
        }
        let recorded_budget = MAX_ACTIVE_VOICES.saturating_sub(self.active_stream_voices());
        if recorded_budget == 0 {
            return;
        }
        let mut active = 0usize;
        let mut farthest: Option<(usize, f32)> = None;
        let mut reuse_leaving: Option<usize> = None;
        for (idx, rv) in self.voices.iter().enumerate() {
            if rv.voice.is_leaving() {
                if rv.who == who && rv.voice.plays(line) && reuse_leaving.is_none() {
                    reuse_leaving = Some(idx);
                }
                continue;
            }
            active += 1;
            let d = rv.voice.pos().distance(self.listener.position);
            if farthest.is_none_or(|(_, fd)| d > fd) {
                farthest = Some((idx, d));
            }
        }
        if active >= recorded_budget {
            match farthest {
                Some((idx, fd)) if dist < fd => self.voices[idx].voice.leave(),
                _ => return,
            }
        }
        self.hush(who);
        if let Some(idx) = reuse_leaving {
            let rv = &mut self.voices[idx];
            rv.effort = effort;
            rv.voice.set_range(range);
            rv.voice.tell(line, &[mouth], t);
            rv.source_told = f64::from(t);
            return;
        }
        let mut v = BandVoice::alone(line, t).with_range(range);
        v.tell(line, &[mouth], t);
        self.voices.push(RecordedVoice {
            who,
            voice: v,
            effort,
            source: Arc::clone(line),
            source_told: f64::from(t),
            source_played: f64::from(t),
        });
    }

    /// `who` stops in the middle of what they say.
    pub fn hush(&mut self, who: u32) {
        self.voices
            .iter_mut()
            .filter(|rv| rv.who == who)
            .for_each(|rv| rv.voice.leave());
    }

    /// Takes exclusive ownership of the SPSC [`VoiceStreamProducer`] for `slot`
    /// (`0..MAX_ACTIVE_VOICES`). Subsequent calls for the same slot return `None`.
    pub fn take_stream_producer(&mut self, slot: usize) -> Option<VoiceStreamProducer> {
        self.stream_voices
            .get_mut(slot)
            .and_then(|s| s.producer.take())
    }

    /// Number of currently active 3D spatial streaming voice slots.
    #[must_use]
    pub fn active_stream_voices(&self) -> usize {
        self.stream_voices.iter().filter(|s| s.active).count()
    }

    /// Number of currently active recorded voices (excluding ones fading out).
    #[must_use]
    pub fn active_recorded_voices(&self) -> usize {
        self.voices.iter().filter(|rv| !rv.voice.is_leaving()).count()
    }

    /// Activates or updates a 3D spatial streaming voice on `slot` at `pos` with `effort`.
    ///
    /// Ignores non-finite positions and enforces the combined [`MAX_ACTIVE_VOICES`]
    /// cap across recorded and streaming voices by fading out the farthest active
    /// recorded voice(s) when necessary.
    pub fn set_stream_voice(&mut self, slot: usize, pos: Vec3, effort: VoiceEffort) {
        if !pos.is_finite() || slot >= self.stream_voices.len() {
            return;
        }
        let was_active = self.stream_voices[slot].active;
        if !was_active {
            let active_stream = self.active_stream_voices();
            let active_recorded = self.active_recorded_voices();
            let excess = (active_stream + active_recorded + 1).saturating_sub(MAX_ACTIVE_VOICES);
            let lp = self.listener.position;
            for _ in 0..excess {
                if let Some((idx, _)) = self
                    .voices
                    .iter()
                    .enumerate()
                    .filter(|(_, rv)| !rv.voice.is_leaving())
                    .map(|(i, rv)| (i, rv.voice.pos().distance(lp)))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                {
                    self.voices[idx].voice.leave();
                } else {
                    break;
                }
            }
        }
        let s = &mut self.stream_voices[slot];
        if !was_active {
            s.gains_initialized = false;
        }
        s.active = true;
        s.pos = pos;
        s.effort = effort;
    }

    /// Deactivates a 3D spatial streaming voice slot, barges in to stop any active
    /// producer immediately, and clears all residual playback/filter state.
    pub fn clear_stream_voice(&mut self, slot: usize) {
        if let Some(s) = self.stream_voices.get_mut(slot) {
            s.consumer.barge_in();
            s.active = false;
            s.gains = [0.0; 2];
            s.gains_initialized = false;
            s.reset_playback();
        }
    }

    /// Wait-free atomic barge-in for streaming voice `slot`: immediately drops
    /// any buffered residual samples, clears `latest_viseme`, and increments the
    /// channel epoch so stale in-flight frames are discarded.
    pub fn barge_in_stream(&mut self, slot: usize) -> Option<u64> {
        let s = self.stream_voices.get_mut(slot)?;
        let new_epoch = s.consumer.barge_in();
        s.reset_playback();
        Some(new_epoch)
    }

    /// Returns the most recent sample-locked `(epoch, StreamViseme)` leaving
    /// streaming voice `slot` (`None` once the utterance finishes draining).
    #[must_use]
    pub fn latest_stream_viseme(&self, slot: usize) -> Option<(u64, StreamViseme)> {
        self.stream_voices.get(slot).and_then(|s| s.latest_viseme)
    }

    /// Consumes and returns the most recent sample-locked `(epoch, StreamViseme)`
    /// leaving streaming voice `slot`, preventing polling loops from re-feeding
    /// stale visemes across ticks.
    pub fn take_stream_viseme(&mut self, slot: usize) -> Option<(u64, StreamViseme)> {
        self.stream_voices
            .get_mut(slot)
            .and_then(|s| s.latest_viseme.take())
    }

    /// Zero-allocation slice of [`AcousticPulse`] events emitted by audible
    /// recorded and streaming voices during the most recent [`Self::render`] call.
    #[must_use]
    pub fn acoustic_pulses(&self) -> &[AcousticPulse] {
        &self.pulses[..self.pulse_len]
    }

    /// Updates the unified 10,000-person [`CrowdMurmurBed`] histogram mixed into
    /// [`Self::render`] as a single stereo bed slot.
    pub fn set_crowd_murmur(&mut self, hist: CrowdMoodHistogram) {
        self.murmur.set_histogram(hist);
    }

    /// Alias for [`Self::render`], matching block-oriented audio mixer APIs.
    #[inline]
    pub fn render_block(&mut self, out: &mut [[f32; 2]]) {
        self.render(out);
    }

    /// How many people are heard talking now (recorded voices including ones
    /// fading out, plus active streaming voices).
    #[must_use]
    pub fn voices(&self) -> usize {
        self.voices.len() + self.active_stream_voices()
    }

    /// How many voices are actively speaking (recorded non-leaving + active streaming).
    #[cfg(test)]
    pub(crate) fn active_voices(&self) -> usize {
        self.active_recorded_voices() + self.active_stream_voices()
    }

    /// Start a one-shot.
    pub fn play(&mut self, ev: IslandSound) {
        let sr = self.sr;
        let shot = |kind: ShotKind, pos: Vec3, secs: f32, bank: Option<ModalResonatorBank>| OneShot { kind, pos, age: 0, len: (secs * sr) as u32, bank, f1: Svf::default(), f2: Svf::default(), air: Svf::default(), phase: 0.0, grains: [(0, 0.0); 6] };
        let new = match ev {
            IslandSound::Footstep { pos, surface, speed } => {
                if surface == StepSurface::Water {
                    self.bed.trigger(SoundscapeEvent::WaterSplash { intensity: (0.12 + speed * 0.04).min(0.5) });
                    return;
                }
                let bank = surface.modal().map(|p| {
                    let mut b = ModalResonatorBank::new(sr, p);
                    b.trigger_impact((0.18 + speed * 0.05).clamp(0.1, 0.6), 0.9 + self.rng.f() * 0.4);
                    b
                });
                shot(ShotKind::Step { surface, speed }, pos, 0.28, bank)
            }
            IslandSound::Crash { pos, impulse } => {
                let mut b = ModalResonatorBank::new(sr, SurfaceMaterialModalPreset::TemperedSteel);
                let v = (impulse / 900.0).clamp(0.15, 1.0);
                b.trigger_impact(v, 2.2 + self.rng.f() * 1.5);
                shot(ShotKind::Crash { impulse }, pos, 1.6 + v, Some(b))
            }
            IslandSound::Glass { pos } => {
                let mut b = ModalResonatorBank::new(sr, SurfaceMaterialModalPreset::ShatteredGlass);
                b.trigger_impact(0.9, 0.7);
                let mut s = shot(ShotKind::Glass, pos, 1.4, Some(b));
                for g in &mut s.grains {
                    *g = ((self.rng.f() * 0.9 * sr) as u32, 2500.0 + self.rng.f() * 5500.0);
                }
                s
            }
            IslandSound::Explosion { pos } => shot(ShotKind::Explosion, pos, 3.2, None),
            IslandSound::UiBlip { kind } => shot(ShotKind::Blip { kind }, self.listener.position, 0.16, None),
            IslandSound::SkatePop { pos } => {
                let mut b = ModalResonatorBank::new(sr, SurfaceMaterialModalPreset::HollowWood);
                b.trigger_impact(0.75, 0.55);
                shot(ShotKind::Pop, pos, 0.35, Some(b))
            }
            IslandSound::SkateLand { pos, hard } => {
                let mut b = ModalResonatorBank::new(sr, SurfaceMaterialModalPreset::HollowWood);
                b.trigger_impact(if hard { 1.0 } else { 0.6 }, 0.8);
                shot(ShotKind::Land { hard }, pos, 0.5, Some(b))
            }
            IslandSound::Gunshot { weapon } => {
                let archetype = match weapon {
                    0 => 0,
                    1 => 1,
                    2 => 2,
                    3 => 3,
                    _ => 4,
                };
                self.bed.trigger(SoundscapeEvent::WeaponShot { archetype });
                return;
            }
            IslandSound::Blade { combo } => {
                self.bed.trigger(SoundscapeEvent::BladeSlash { combo_step: combo });
                return;
            }
            IslandSound::Splash { pos, intensity } => {
                // the bed's splash is listener-centred: scale by distance
                let d = (pos - self.listener.position).length();
                self.bed.trigger(SoundscapeEvent::WaterSplash { intensity: intensity * (6.0 / (6.0 + d)).clamp(0.05, 1.0) });
                return;
            }
            IslandSound::Thunder { distance_m } => {
                self.bed.trigger(SoundscapeEvent::ThunderClap { distance_m });
                return;
            }
            IslandSound::Loot => {
                self.bed.trigger(SoundscapeEvent::LootChime);
                return;
            }
        };
        if self.shots.len() >= MAX_SHOTS {
            self.shots.remove(0);
        }
        self.shots.push(new);
    }

    /// Mix the next `out.len()` stereo frames (replaces `out`).
    pub fn render(&mut self, out: &mut [[f32; 2]]) {
        let n = out.len();
        if n == 0 {
            return;
        }
        let sr = self.sr;
        // beds (chunked into pre-allocated scratch buffers; zero heap alloc)
        let bed_cap = self.bed_l.len().min(self.bed_r.len());
        debug_assert!(bed_cap > 0);
        let mut offset = 0usize;
        while offset < n {
            let chunk = (n - offset).min(bed_cap);
            let bl = &mut self.bed_l[..chunk];
            let br = &mut self.bed_r[..chunk];
            self.bed.render_stereo(bl, br);
            for (o, (&l, &r)) in out[offset..offset + chunk]
                .iter_mut()
                .zip(bl.iter().zip(br.iter()))
            {
                *o = [l * 0.8, r * 0.8];
            }
            offset += chunk;
        }
        self.render_critters(out);
        // cars
        let listener = self.listener;
        let mut engines = std::mem::take(&mut self.engines);
        for v in &mut engines {
            render_engine(v, &listener, &mut self.rng, sr, out);
            v.stale += 1;
        }
        let blocks_quarter_s = ((0.25 * sr) as usize / n.max(1)).max(2) as u32;
        engines.retain(|v| v.stale < blocks_quarter_s || v.gain > 1e-3);
        self.engines = engines;
        if let Some(v) = &mut self.train {
            v.render(&listener, &mut self.rng, sr, out);
            v.stale += 1;
        }
        self.train = self.train.filter(|v| v.stale < blocks_quarter_s || v.gain > 1e-3);
        if let Some(v) = &mut self.band {
            v.render(&listener, sr, out);
            v.stale += 1;
        }
        self.band = self.band.take().filter(|v| v.stale < blocks_quarter_s || !v.silent());
        self.pulse_len = 0;
        self.murmur.render_stereo(out);
        if !self.voices.is_empty() {
            let voice_cap = self.voice_scratch.len();
            debug_assert!(voice_cap > 0);
            let block_dt = (n as f64) / f64::from(sr);
            for rv in &mut self.voices {
                let mut offset = 0usize;
                while offset < n {
                    let chunk = (n - offset).min(voice_cap);
                    let scratch = &mut self.voice_scratch[..chunk];
                    scratch.fill([0.0; 2]);
                    rv.voice.render(&listener, sr, scratch);
                    for (o, &s) in out[offset..offset + chunk].iter_mut().zip(scratch.iter()) {
                        o[0] += s[0];
                        o[1] += s[1];
                    }
                    offset += chunk;
                }
                rv.voice.stale += 1;
                if (rv.source_told - rv.source_played).abs() > 0.15 {
                    rv.source_played = rv.source_told;
                }
                if !rv.voice.is_leaving() {
                    let src_rms = stem_slice_rms(&rv.source, rv.source_played, n, sr);
                    if src_rms > 1e-4 && self.pulse_len < MAX_ACTIVE_VOICES {
                        self.pulses[self.pulse_len] = make_acoustic_pulse(
                            rv.who,
                            rv.voice.pos(),
                            rv.effort,
                            PULSE_SOURCE_RECORDED,
                            src_rms,
                        );
                        self.pulse_len += 1;
                    }
                }
                rv.source_played += block_dt;
                rv.source_told += block_dt;
            }
            self.voices.retain(|rv| !rv.voice.gone());
        }
        for (slot_idx, s) in self.stream_voices.iter_mut().enumerate() {
            let rms = s.render(&listener, sr, out);
            if rms > 1e-4 && self.pulse_len < MAX_ACTIVE_VOICES {
                self.pulses[self.pulse_len] = make_acoustic_pulse(
                    slot_idx as u32,
                    s.pos,
                    s.effort,
                    PULSE_SOURCE_STREAMING,
                    rms,
                );
                self.pulse_len += 1;
            }
        }
        // skateboard (chunked into pre-allocated scratch buffer; zero heap alloc)
        if let Some(p) = self.skate_pos {
            let pl = place(&listener, p, 2.0, 120.0);
            let target = if self.skate.board_speed > 0.05 || self.skate.is_grinding { 1.0 } else { 0.0 };
            let skate_cap = self.skate_buf.len();
            debug_assert!(skate_cap > 0);
            let mut offset = 0usize;
            while offset < n {
                let chunk = (n - offset).min(skate_cap);
                let buf = &mut self.skate_buf[..chunk];
                self.skate.generate_block(buf);
                for (o, s) in out[offset..offset + chunk].iter_mut().zip(buf.iter()) {
                    self.skate_gain += (target - self.skate_gain) * 0.0005;
                    let m = (s[0] + s[1]) * 0.5 * self.skate_gain * 0.9;
                    o[0] += m * pl.l;
                    o[1] += m * pl.r;
                }
                offset += chunk;
            }
        }
        // one-shots
        let mut shots = std::mem::take(&mut self.shots);
        for s in &mut shots {
            render_shot(s, &listener, &mut self.rng, sr, out);
        }
        shots.retain(|s| s.age < s.len);
        self.shots = shots;
        // master: sanitize, smooth limiter to -1 dBFS, soft knee
        let ceil = 0.89;
        for o in out.iter_mut() {
            for c in o.iter_mut() {
                if !c.is_finite() {
                    *c = 0.0;
                }
            }
            let peak = o[0].abs().max(o[1].abs());
            let want = if peak * self.lim > ceil { ceil / peak.max(1e-6) } else { 1.0 };
            // instant attack, ~150 ms release
            self.lim = if want < self.lim { want } else { self.lim + (want - self.lim) * (1.0 / (0.15 * sr)) };
            for c in o.iter_mut() {
                let x = *c * self.lim;
                *c = if x.abs() < 0.7 { x } else { x.signum() * (0.7 + 0.29 * ((x.abs() - 0.7) / 0.29).tanh()) };
            }
        }
    }

    fn render_critters(&mut self, out: &mut [[f32; 2]]) {
        let sr = self.sr;
        let n = out.len();
        let day = self.amb.daylight.clamp(0.0, 1.0);
        let calm = (1.0 - self.amb.rain * 1.5).clamp(0.0, 1.0) * (1.0 - (self.amb.wind_mps / 18.0).clamp(0.0, 0.8));
        let veg = self.amb.vegetation.clamp(0.0, 1.0);
        let underwater = self.amb.underwater_depth_m > 0.3;
        // spawn new phrases
        self.critter_wait -= n as f32 / sr;
        if self.critter_wait <= 0.0 && !underwater {
            // bare rock / open water far out: no wildlife at all
            let habitat = (veg / 0.1).min(1.0);
            let bird_rate = day * calm * (0.3 + veg) * habitat;
            let cricket_rate = (1.0 - day) * calm * (0.4 + veg) * habitat;
            let cicada_rate = day * calm * veg * 0.35;
            let total = bird_rate + cricket_rate + cicada_rate;
            self.critter_wait = if total > 0.02 { (0.25 + self.rng.f() * 1.6) / total } else { 1.0 };
            if total > 0.02 {
                if let Some(slot) = self.critters.iter_mut().position(|c| !c.active) {
                    let pick = self.rng.f() * total;
                    let kind = if pick < bird_rate { 0 } else if pick < bird_rate + cricket_rate { 2 } else { 1 };
                    let a = self.rng.f() * TAU;
                    let d = 6.0 + self.rng.f() * 30.0;
                    let lp = self.listener.position;
                    let pos = Vec3::new(lp.x + a.cos() * d, lp.y + 1.0 + self.rng.f() * 7.0, lp.z + a.sin() * d);
                    let (secs, f0, notes) = match kind {
                        0 => (0.6 + self.rng.f() * 1.4, 2200.0 + self.rng.f() * 2600.0, 2 + (self.rng.f() * 6.0) as u8),
                        1 => (2.5 + self.rng.f() * 4.0, 4200.0 + self.rng.f() * 1800.0, 0),
                        _ => (1.5 + self.rng.f() * 3.5, 4300.0 + self.rng.f() * 900.0, 0),
                    };
                    self.critters[slot] = Critter { active: true, kind, pos, age: 0, len: (secs * sr) as u32, f0, phase: 0.0, phase2: 0.0, notes, bp: Svf::default() };
                }
            }
        }
        let listener = self.listener;
        for c in self.critters.iter_mut().filter(|c| c.active) {
            let pl = place(&listener, c.pos, 4.0, 90.0);
            for o in out.iter_mut() {
                if c.age >= c.len {
                    c.active = false;
                    break;
                }
                let t = c.age as f32 / sr;
                let life = c.len as f32 / sr;
                let fade = (t / 0.05).min(1.0) * ((life - t) / 0.1).clamp(0.0, 1.0);
                let s = match c.kind {
                    0 => {
                        // bird: a phrase of quick FM chirps, each a falling / rising glide
                        let note_len = life / c.notes.max(1) as f32;
                        let k = (t / note_len).floor();
                        let u = (t - k * note_len) / note_len;
                        let on = u < 0.62;
                        let dir = if (k as i32) % 2 == 0 { 1.0 } else { -0.6 };
                        let f = c.f0 * (1.0 + dir * 0.35 * (u / 0.62)) * (1.0 + 0.08 * (k * 1.7).sin());
                        c.phase2 = (c.phase2 + TAU * f * 0.5 / sr) % TAU;
                        c.phase = (c.phase + TAU * f * (1.0 + 0.02 * c.phase2.sin()) / sr) % TAU;
                        let env = if on { (std::f32::consts::PI * u / 0.62).sin().powi(2) } else { 0.0 };
                        c.phase.sin() * env * 0.11
                    }
                    1 => {
                        // cicada: noise in a narrow band, pulsed at ~60-90 Hz
                        let (_, bp, _) = c.bp.run(self.rng.n(), c.f0, 9.0, sr);
                        c.phase = (c.phase + TAU * 74.0 / sr) % TAU;
                        let am = 0.5 + 0.5 * c.phase.sin();
                        let swell = (std::f32::consts::PI * t / life).sin();
                        bp * am * swell * 0.18
                    }
                    _ => {
                        // cricket: 4-5 kHz tone, 3-pulse chirps ~2.5 per second
                        c.phase = (c.phase + TAU * c.f0 / sr) % TAU;
                        let chirp = (t * 2.6).fract();
                        let pulse = if chirp < 0.18 { ((chirp / 0.06).fract() * std::f32::consts::PI).sin().max(0.0) } else { 0.0 };
                        c.phase.sin() * pulse * 0.07
                    }
                };
                let s = s * fade;
                o[0] += s * pl.l;
                o[1] += s * pl.r;
                c.age += 1;
            }
        }
    }
}

fn render_engine(v: &mut EngineVoice, listener: &AudioListener3D, rng: &mut Rng, sr: f32, out: &mut [[f32; 2]]) {
    let tel = v.tel;
    let target_gain = if v.stale > 2 { 0.0 } else { 1.0 };
    let pl = place(listener, tel.pos, 3.0, 220.0);
    // Doppler
    let to = tel.pos - listener.position;
    let d = to.length().max(0.1);
    let u = to / d;
    let doppler = ((343.0 + listener.velocity.dot(u)) / (343.0 + tel.vel.dot(u)).max(50.0)).clamp(0.7, 1.4);
    let cyl = f32::from(tel.cylinders.clamp(2, 12));
    let n = out.len() as f32;
    let rpm0 = v.rpm;
    let load0 = v.load;
    for (i, o) in out.iter_mut().enumerate() {
        let k = (i as f32 + 1.0) / n;
        v.rpm = rpm0 + (tel.rpm - rpm0) * k;
        v.load = load0 + (tel.load - load0) * k;
        v.gain += (target_gain - v.gain) * 0.0008;
        let mut s = 0.0;
        if tel.running {
            // firing frequency of a four-stroke: rpm / 60 * cylinders / 2
            let fire = (v.rpm.max(600.0) / 60.0 * cyl * 0.5) * doppler;
            v.phase += fire / sr;
            if v.phase >= 1.0 {
                v.phase -= 1.0;
                v.sub = rng.n() * 0.25;
            }
            let ph = v.phase;
            // combustion pulse: sharp attack, exponential tail, slight per-cycle jitter
            let pulse = (-ph * (9.0 + 6.0 * v.load)).exp() * (1.0 + v.sub) - 0.15;
            let half = (ph * TAU * 0.5).sin() * 0.25; // crank half-order rumble
            let raw = pulse + half;
            let cut = 180.0 + v.rpm * 0.18 + v.load * 2400.0;
            let (lo, bp, _) = v.exhaust.run(raw, cut, 1.6 + v.load * 2.0, sr);
            let intake_noise = rng.n() * (0.05 + 0.25 * v.load) * (v.rpm / 7000.0).min(1.2);
            let (_, ib, _) = v.intake.run(intake_noise, 900.0 + v.rpm * 0.35, 2.5, sr);
            s += (lo * 0.55 + bp * 0.25) * (0.45 + 0.55 * v.load) + ib * 0.6;
        }
        // tyres: roll noise, squeal (hard ground), crunch (loose ground)
        let speed = tel.speed.abs();
        if speed > 0.3 {
            let (road_lo, _, _) = v.road.run(rng.n(), if tel.surface.hard() { 380.0 } else { 1400.0 }, 0.8, sr);
            let roll = road_lo * (speed / 30.0).min(1.2) * if tel.surface.hard() { 0.35 } else { 0.55 };
            s += roll;
            if !tel.surface.hard() {
                // gravel / sand crackle
                if rng.f() < (speed / 30.0).min(1.0) * 0.08 {
                    s += rng.n() * 0.6 * (0.3 + tel.slip);
                }
            }
        }
        if tel.slip > 0.12 && tel.surface.hard() && speed > 1.0 {
            v.vib += TAU * 7.0 / sr;
            let f = 950.0 + 380.0 * tel.slip + 60.0 * v.vib.sin();
            let (_, b, _) = v.squeal.run(rng.n(), f * doppler, 28.0, sr);
            s += b * ((tel.slip - 0.12) * 3.0).clamp(0.0, 1.0) * 1.4;
        }
        let (aired, _, _) = v.air.run(s, pl.air_hz, 0.7, sr);
        let s = aired * v.gain * 0.55;
        o[0] += s * pl.l;
        o[1] += s * pl.r;
    }
}

fn render_shot(s: &mut OneShot, listener: &AudioListener3D, rng: &mut Rng, sr: f32, out: &mut [[f32; 2]]) {
    let (unit, max_d) = match s.kind {
        ShotKind::Explosion => (12.0, 1500.0),
        ShotKind::Crash { .. } => (6.0, 400.0),
        ShotKind::Blip { .. } => (1.0, 10.0),
        _ => (1.5, 70.0),
    };
    let pl = if matches!(s.kind, ShotKind::Blip { .. }) { Place { l: 1.0, r: 1.0, air_hz: 18_000.0 } } else { place(listener, s.pos, unit, max_d) };
    for o in out.iter_mut() {
        if s.age >= s.len {
            break;
        }
        let t = s.age as f32 / sr;
        let modal = s.bank.as_mut().map_or(0.0, ModalResonatorBank::process_sample);
        let x = match s.kind {
            ShotKind::Step { surface, speed } => {
                let hard = (speed / 6.0).clamp(0.3, 1.2);
                let n = rng.n();
                match surface {
                    StepSurface::Sand | StepSurface::WetSand => {
                        // granular crunch: dense clicks through a low band
                        let dens = if surface == StepSurface::Sand { 0.35 } else { 0.18 };
                        let grit = if rng.f() < dens { n } else { 0.0 };
                        let (lo, _, _) = s.f1.run(grit, if surface == StepSurface::Sand { 2600.0 } else { 900.0 }, 0.8, sr);
                        lo * (-t * 16.0).exp() * 0.9 * hard
                    }
                    StepSurface::Grass => {
                        let (_, b, _) = s.f1.run(n, 3200.0, 0.9, sr);
                        b * (-t * 20.0).exp() * (1.0 - (-t * 400.0).exp()) * 0.8 * hard
                    }
                    StepSurface::LeafLitter => {
                        // dry leaves: a short scuff and sparse bright crackles that
                        // trail off as the foot rolls
                        let crackle = if rng.f() < 0.06 * (-t * 9.0).exp() { rng.n() * 1.6 } else { 0.0 };
                        let (_, b, hp) = s.f1.run(crackle + n * 0.12, 3800.0, 0.6, sr);
                        let (lo, _, _) = s.f2.run(n, 500.0, 1.0, sr);
                        (b * 0.6 + hp * 0.5) * (-t * 7.0).exp() * hard + lo * (-t * 35.0).exp() * 0.4 * hard
                    }
                    StepSurface::Snow => {
                        // packed snow: dense grains through a mid band, a squeak on top
                        let grain = if rng.f() < 0.5 { n } else { 0.0 };
                        let (_, b, _) = s.f1.run(grain, 1400.0 + 600.0 * (t * 9.0).min(1.0), 1.3, sr);
                        let squeak = (TAU * (900.0 + 300.0 * (t * 20.0).sin()) * t).sin() * 0.08;
                        (b + squeak) * (1.0 - (-t * 60.0).exp()) * (-t * 9.0).exp() * 0.9 * hard
                    }
                    StepSurface::Dirt => {
                        let (lo, _, _) = s.f1.run(n, 700.0, 1.0, sr);
                        let thump = (TAU * 70.0 * t).sin() * (-t * 40.0).exp();
                        (lo * 0.9 + thump * 0.5) * (-t * 22.0).exp() * hard
                    }
                    _ => {
                        // heel-toe: modal ring plus a scuff
                        let (_, b, _) = s.f1.run(n, 4500.0, 0.7, sr);
                        let toe = if t > 0.045 { (-(t - 0.045) * 70.0).exp() } else { 0.0 };
                        modal * 3.0 * hard + b * ((-t * 90.0).exp() + toe * 0.6) * 0.35 * hard
                    }
                }
            }
            ShotKind::Crash { impulse } => {
                let v = (impulse / 900.0).clamp(0.15, 1.0);
                let (lo, _, _) = s.f1.run(rng.n(), 2200.0 + 2000.0 * v, 0.7, sr);
                let thud = (TAU * (55.0 + 20.0 * (-t * 8.0).exp()) * t).sin() * (-t * 9.0).exp();
                // debris rattle: sparse later ticks
                let rattle = if t > 0.08 && rng.f() < 0.02 * (-t * 2.0).exp() { rng.n() } else { 0.0 };
                (lo * (-t * 14.0).exp() * 1.1 + thud * 0.9 + modal * 2.5 + rattle * 0.5) * (0.4 + 0.6 * v)
            }
            ShotKind::Glass => {
                let (_, _, hp) = s.f1.run(rng.n(), 3000.0, 0.7, sr);
                let mut tink = 0.0;
                for g in &mut s.grains {
                    if s.age >= g.0 {
                        let dt = (s.age - g.0) as f32 / sr;
                        tink += (TAU * g.1 * dt).sin() * (-dt * 45.0).exp();
                    }
                }
                hp * (-t * 22.0).exp() * 0.9 + modal * 2.0 + tink * 0.18
            }
            ShotKind::Explosion => {
                // blast: broadband crack, then a long low rumble with crackle
                let (lo, _, _) = s.f1.run(rng.n(), 120.0 + 2500.0 * (-t * 6.0).exp(), 0.7, sr);
                let (lo2, _, _) = s.f2.run(lo, 90.0, 0.7, sr);
                let boom = (TAU * (38.0 + 50.0 * (-t * 5.0).exp()) * t).sin() * (-t * 2.2).exp();
                let crack = rng.n() * (-t * 40.0).exp();
                let crackle = if rng.f() < 0.006 * (-t * 1.2).exp() { rng.n() * 0.8 } else { 0.0 };
                crack * 0.9 + lo * 1.2 * (-t * 1.6).exp() + lo2 * 1.5 + boom * 0.9 + crackle
            }
            ShotKind::Blip { kind } => {
                let f = match kind {
                    0 => 1320.0,
                    1 => {
                        if t < 0.06 {
                            990.0
                        } else {
                            1480.0
                        }
                    }
                    2 => 330.0 * (1.0 - t),
                    _ => 880.0,
                };
                s.phase = (s.phase + TAU * f / sr) % TAU;
                let env = (t / 0.004).min(1.0) * (-t * 28.0).exp();
                (s.phase.sin() + 0.25 * (s.phase * 2.0).sin()) * env * 0.35
            }
            ShotKind::Pop => {
                let (_, b, _) = s.f1.run(rng.n(), 1800.0, 1.2, sr);
                modal * 3.0 + b * (-t * 60.0).exp() * 0.8
            }
            ShotKind::Land { hard } => {
                let (lo, _, _) = s.f1.run(rng.n(), 500.0, 0.8, sr);
                let g = if hard { 1.3 } else { 0.8 };
                (modal * 2.5 + lo * (-t * 25.0).exp() * 1.2 + (TAU * 90.0 * t).sin() * (-t * 30.0).exp() * 0.6) * g
            }
        };
        let (a, _, _) = s.air.run(x, pl.air_hz, 0.7, sr);
        o[0] += a * pl.l;
        o[1] += a * pl.r;
        s.age += 1;
    }
}

/// Every [`IslandSound`] once (and a car, a skateboard, an ambience), each
/// rendered alone: `(name, stereo frames)`. Used by the tests and by the
/// WAV examples.
#[must_use]
pub fn render_catalogue(sr: f32) -> Vec<(String, Vec<[f32; 2]>)> {
    let mut out = Vec::new();
    let near = Vec3::new(3.0, 0.0, -4.0);
    let secs = |s: f32| (s * sr) as usize;
    let mut one = |name: &str, ev: Option<IslandSound>, len: f32, setup: &dyn Fn(&mut IslandSoundscape, usize)| {
        let mut m = IslandSoundscape::new(sr);
        m.set_listener(Vec3::ZERO, Vec3::NEG_Z, Vec3::ZERO);
        m.set_ambience(IslandAmbience { distance_to_shore_m: 5000.0, wave_energy: 0.0, rain: 0.0, wind_mps: 0.0, daylight: 1.0, vegetation: 0.0, ..IslandAmbience::default() });
        m.snap_ambience();
        if let Some(e) = ev {
            m.play(e);
        }
        let total = secs(len);
        let mut buf = vec![[0.0f32; 2]; total];
        let block = 480;
        let mut k = 0;
        while k < total {
            let end = (k + block).min(total);
            setup(&mut m, k);
            m.render(&mut buf[k..end]);
            k = end;
        }
        out.push((name.to_string(), buf));
    };
    let none = |_: &mut IslandSoundscape, _: usize| {};
    for s in StepSurface::ALL {
        one(&format!("footstep_{s:?}").to_lowercase(), Some(IslandSound::Footstep { pos: Vec3::new(0.3, -1.6, -0.3), surface: s, speed: 3.0 }), 0.6, &none);
    }
    one("crash", Some(IslandSound::Crash { pos: near, impulse: 1200.0 }), 2.5, &none);
    one("glass", Some(IslandSound::Glass { pos: near }), 1.6, &none);
    one("explosion", Some(IslandSound::Explosion { pos: near * 6.0 }), 3.5, &none);
    for w in 0..5u8 {
        one(&format!("gunshot_{w}"), Some(IslandSound::Gunshot { weapon: w }), 0.8, &none);
    }
    for c in 0..3u8 {
        one(&format!("blade_{c}"), Some(IslandSound::Blade { combo: c }), 0.7, &none);
    }
    one("splash", Some(IslandSound::Splash { pos: near, intensity: 1.0 }), 1.5, &none);
    one("thunder", Some(IslandSound::Thunder { distance_m: 900.0 }), 5.0, &none);
    for k in 0..4u8 {
        one(&format!("ui_blip_{k}"), Some(IslandSound::UiBlip { kind: k }), 0.3, &none);
    }
    one("loot", Some(IslandSound::Loot), 1.2, &none);
    one("skate_pop", Some(IslandSound::SkatePop { pos: near }), 0.5, &none);
    one("skate_land", Some(IslandSound::SkateLand { pos: near, hard: true }), 0.6, &none);
    // continuous sources
    let sr2 = sr;
    one("car_rev", None, 4.0, &move |m: &mut IslandSoundscape, k: usize| {
        let t = k as f32 / sr2;
        let rpm = 900.0 + 5500.0 * (t / 2.0).min(1.0) * if t > 3.0 { 0.3 } else { 1.0 };
        m.set_engine(1, EngineTelemetry { pos: Vec3::new(4.0, 0.0, -6.0), vel: Vec3::ZERO, rpm, load: if t < 2.0 { 1.0 } else { 0.2 }, slip: 0.0, speed: 0.0, surface: StepSurface::Asphalt, cylinders: 6, running: true });
    });
    one("car_passby_skid", None, 5.0, &move |m: &mut IslandSoundscape, k: usize| {
        let t = k as f32 / sr2;
        let x = -60.0 + 24.0 * t;
        let slip = if (2.2..3.4).contains(&t) { 0.6 } else { 0.0 };
        m.set_engine(2, EngineTelemetry { pos: Vec3::new(x, 0.0, -8.0), vel: Vec3::new(24.0, 0.0, 0.0), rpm: 4200.0, load: 0.7, slip, speed: 24.0, surface: StepSurface::Asphalt, cylinders: 8, running: true });
    });
    one("car_gravel", None, 3.0, &move |m: &mut IslandSoundscape, _k: usize| {
        m.set_engine(3, EngineTelemetry { pos: Vec3::new(2.0, 0.0, -5.0), vel: Vec3::ZERO, rpm: 3000.0, load: 0.5, slip: 0.3, speed: 12.0, surface: StepSurface::Dirt, cylinders: 4, running: true });
    });
    one("skate_roll_grind", None, 4.0, &move |m: &mut IslandSoundscape, k: usize| {
        let t = k as f32 / sr2;
        m.set_skate(Some((Vec3::new(1.0, -1.0, -2.0), 6.0, 0.6, t > 2.0, 6.0)));
    });
    let amb = |name: &str, a: IslandAmbience, len: f32, out: &mut Vec<(String, Vec<[f32; 2]>)>| {
        let mut m = IslandSoundscape::new(sr);
        m.set_listener(Vec3::ZERO, Vec3::NEG_Z, Vec3::ZERO);
        m.set_ambience(a);
        m.snap_ambience();
        let mut buf = vec![[0.0f32; 2]; (len * sr) as usize];
        for c in buf.chunks_mut(480) {
            m.render(c);
        }
        out.push((name.to_string(), buf));
    };
    amb("ambience_beach_day", IslandAmbience { distance_to_shore_m: 12.0, wave_energy: 0.8, wind_mps: 5.0, daylight: 1.0, vegetation: 0.7, ..IslandAmbience::default() }, 6.0, &mut out);
    amb("ambience_town_night", IslandAmbience { distance_to_shore_m: 140.0, wave_energy: 0.4, wind_mps: 2.0, daylight: 0.0, vegetation: 0.6, ..IslandAmbience::default() }, 6.0, &mut out);
    amb("ambience_rain_wind", IslandAmbience { distance_to_shore_m: 60.0, wave_energy: 1.4, rain: 0.9, wind_mps: 16.0, daylight: 0.6, vegetation: 0.5, ..IslandAmbience::default() }, 6.0, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(b: &[[f32; 2]]) -> (f32, f32, bool) {
        let mut peak = 0.0f32;
        let mut sum = 0.0f64;
        let mut finite = true;
        for f in b {
            for &c in f {
                finite &= c.is_finite();
                peak = peak.max(c.abs());
                sum += f64::from(c * c);
            }
        }
        (peak, (sum / (b.len() * 2).max(1) as f64).sqrt() as f32, finite)
    }

    #[test]
    fn every_sound_is_audible_unclipped_and_finite() {
        for (name, buf) in render_catalogue(48_000.0) {
            let (peak, rms, finite) = stats(&buf);
            assert!(finite, "{name}: NaN / inf");
            assert!(rms > 2e-4 && peak > 0.01, "{name}: silent (peak {peak}, rms {rms})");
            assert!(peak < 0.995, "{name}: clipped (peak {peak})");
            // no flat-topped runs at the ceiling
            let pinned = buf.iter().filter(|f| f[0].abs() > 0.985 || f[1].abs() > 0.985).count();
            assert!(pinned < buf.len() / 200 + 4, "{name}: {pinned} samples pinned");
        }
    }

    #[test]
    fn sounds_are_placed_left_and_right_and_fade_with_distance() {
        let sr = 48_000.0;
        let render = |pos: Vec3| {
            let mut m = IslandSoundscape::new(sr);
            m.set_listener(Vec3::ZERO, Vec3::NEG_Z, Vec3::ZERO);
            m.set_ambience(IslandAmbience { distance_to_shore_m: 5000.0, wave_energy: 0.0, wind_mps: 0.0, vegetation: 0.0, ..IslandAmbience::default() });
            m.snap_ambience();
            m.play(IslandSound::Crash { pos, impulse: 800.0 });
            let mut b = vec![[0.0f32; 2]; 24_000];
            m.render(&mut b);
            let l: f32 = b.iter().map(|f| f[0] * f[0]).sum();
            let r: f32 = b.iter().map(|f| f[1] * f[1]).sum();
            (l, r)
        };
        let (l, r) = render(Vec3::new(8.0, 0.0, 0.0));
        assert!(r > l * 4.0, "a crash to the right is louder right: {l} {r}");
        let (l2, r2) = render(Vec3::new(-8.0, 0.0, 0.0));
        assert!(l2 > r2 * 4.0);
        let (fl, fr) = render(Vec3::new(0.0, 0.0, -80.0));
        assert!(fl + fr < (l + r) * 0.2, "80 m away is much quieter: near {} far {}", l + r, fl + fr);
    }

    #[test]
    fn engine_pitch_follows_rpm() {
        // zero crossings of the low band grow with rpm
        let sr = 48_000.0;
        let crossings = |rpm: f32| {
            let mut m = IslandSoundscape::new(sr);
            m.set_listener(Vec3::ZERO, Vec3::NEG_Z, Vec3::ZERO);
            m.set_ambience(IslandAmbience { distance_to_shore_m: 5000.0, wave_energy: 0.0, wind_mps: 0.0, vegetation: 0.0, ..IslandAmbience::default() });
            m.snap_ambience();
            let mut b = vec![[0.0f32; 2]; 480];
            let mut all = Vec::new();
            for _ in 0..100 {
                m.set_engine(7, EngineTelemetry { pos: Vec3::new(0.0, 0.0, -3.0), vel: Vec3::ZERO, rpm, load: 0.0, slip: 0.0, speed: 0.0, surface: StepSurface::Asphalt, cylinders: 4, running: true });
                m.render(&mut b);
                all.extend(b.iter().map(|f| f[0] + f[1]));
            }
            let mut lp = 0.0;
            let mut prev = 0.0;
            let mut n = 0;
            for &x in &all[24_000..] {
                lp += (x - lp) * 0.02;
                if (lp > 0.0) != (prev > 0.0) {
                    n += 1;
                }
                prev = lp;
            }
            n
        };
        let idle = crossings(1000.0);
        let high = crossings(5000.0);
        assert!(high > idle * 2, "idle {idle} vs 5000 rpm {high}");
    }

    #[test]
    fn birds_by_day_crickets_at_night() {
        let sr = 48_000.0;
        let energy = |a: IslandAmbience| {
            let mut m = IslandSoundscape::new(sr);
            m.set_listener(Vec3::ZERO, Vec3::NEG_Z, Vec3::ZERO);
            m.set_ambience(a);
            m.snap_ambience();
            let mut b = vec![[0.0f32; 2]; 480];
            let mut e = 0.0f32;
            for _ in 0..800 {
                m.render(&mut b);
                e += b.iter().map(|f| f[0] * f[0] + f[1] * f[1]).sum::<f32>();
            }
            e
        };
        let quiet = IslandAmbience { distance_to_shore_m: 5000.0, wave_energy: 0.0, wind_mps: 0.0, vegetation: 1.0, ..IslandAmbience::default() };
        let day = energy(IslandAmbience { daylight: 1.0, ..quiet });
        let night = energy(IslandAmbience { daylight: 0.0, ..quiet });
        assert!(day > 1e-3 && night > 1e-3, "wildlife audible: day {day} night {night}");
    }

    #[test]
    fn place_matches_audio_stream_player_3d_and_guards_non_finite() {
        use crate::spatial3d::{AttenuationModel, AudioStreamPlayer3D};

        let listener = AudioListener3D {
            position: Vec3::new(2.0, 1.5, -3.0),
            forward: Vec3::new(0.6, 0.0, -0.8).normalize(),
            up: Vec3::Y,
            velocity: Vec3::ZERO,
        };
        let test_points = [
            listener.position,
            listener.position + Vec3::new(0.5, 0.0, 0.0),
            listener.position + Vec3::new(-4.0, 1.0, -6.0),
            listener.position + Vec3::new(15.0, -2.0, 10.0),
            listener.position + Vec3::new(0.0, 0.0, -44.9),
            listener.position + Vec3::new(0.0, 0.0, -46.0),
        ];

        for pos in test_points {
            let unit = 1.5;
            let max_d = 45.0;
            let got = place(&listener, pos, unit, max_d);

            let mut e = AudioStreamPlayer3D::new();
            e.position = pos;
            e.unit_size = unit;
            e.max_distance = max_d;
            e.attenuation_model = AttenuationModel::InverseDistance;
            let d = (pos - listener.position).length();
            let g = if d > max_d {
                0.0
            } else {
                e.compute_distance_attenuation(d) * (1.0 - (d / max_d).powi(4)).max(0.0)
            };
            let [l, r] = e.compute_equal_power_panning(&listener);
            let k = std::f32::consts::SQRT_2 * g;
            let exp_air = (18_000.0 / (1.0 + d * 0.012)).max(900.0);

            assert!((got.l - l * k).abs() < 1e-6, "pos={pos:?} l mismatch");
            assert!((got.r - r * k).abs() < 1e-6, "pos={pos:?} r mismatch");
            assert!((got.air_hz - exp_air).abs() < 1e-4, "pos={pos:?} air mismatch");
        }

        // Non-finite positions and overflow distances must return finite silence.
        for bad in [
            Vec3::new(f32::NAN, 0.0, 0.0),
            Vec3::new(0.0, f32::INFINITY, 0.0),
            Vec3::new(f32::MAX, f32::MAX, f32::MAX),
        ] {
            let p = place(&listener, bad, 1.5, 45.0);
            assert_eq!(p.l, 0.0);
            assert_eq!(p.r, 0.0);
            assert!(p.air_hz.is_finite());
        }
    }

    #[test]
    fn render_never_reallocates_scratch_buffers_even_when_oversized() {
        let sr = 48_000.0;
        let mut m = IslandSoundscape::new(sr);
        m.set_listener(Vec3::ZERO, Vec3::NEG_Z, Vec3::ZERO);
        m.set_ambience(IslandAmbience {
            distance_to_shore_m: 15.0,
            wave_energy: 0.7,
            rain: 0.3,
            wind_mps: 6.0,
            daylight: 1.0,
            vegetation: 0.4,
            ..IslandAmbience::default()
        });
        m.snap_ambience();
        m.set_skate(Some((Vec3::new(1.0, -1.0, -2.0), 7.0, 0.5, true, 7.0)));
        let samples: Vec<f32> = (0..24_000)
            .map(|i| 0.3 * (TAU * 330.0 * i as f32 / sr).sin())
            .collect();
        let line: Arc<[BandStem]> = vec![BandStem { rate: sr, samples }].into();
        m.set_voice(1, &line, Vec3::new(2.0, 0.0, -3.0), 0.0);

        let bed_l_ptr = m.bed_l.as_ptr();
        let bed_l_cap = m.bed_l.capacity();
        let bed_r_ptr = m.bed_r.as_ptr();
        let bed_r_cap = m.bed_r.capacity();
        let voice_ptr = m.voice_scratch.as_ptr();
        let voice_cap = m.voice_scratch.capacity();
        let skate_ptr = m.skate_buf.as_ptr();
        let skate_cap = m.skate_buf.capacity();
        assert_eq!(m.bed_l.len(), RENDER_CHUNK_FRAMES);
        assert_eq!(m.bed_r.len(), RENDER_CHUNK_FRAMES);
        assert_eq!(m.voice_scratch.len(), RENDER_CHUNK_FRAMES);
        assert_eq!(m.skate_buf.len(), RENDER_CHUNK_FRAMES);

        for block_len in [256usize, 512, 1024, 3000, 4096] {
            let mut buf = vec![[0.0f32; 2]; block_len];
            m.render(&mut buf);
            let (peak, _rms, finite) = stats(&buf);
            assert!(finite, "block {block_len}: non-finite sample");
            assert!(peak > 0.001, "block {block_len}: expected audible output");
            assert_eq!(m.bed_l.as_ptr(), bed_l_ptr);
            assert_eq!(m.bed_l.capacity(), bed_l_cap);
            assert_eq!(m.bed_r.as_ptr(), bed_r_ptr);
            assert_eq!(m.bed_r.capacity(), bed_r_cap);
            assert_eq!(m.voice_scratch.as_ptr(), voice_ptr);
            assert_eq!(m.voice_scratch.capacity(), voice_cap);
            assert_eq!(m.skate_buf.as_ptr(), skate_ptr);
            assert_eq!(m.skate_buf.capacity(), skate_cap);
        }
    }

    #[test]
    fn render_preserves_sample_parity_across_chunk_boundaries() {
        let sr = 48_000.0;
        let samples: Vec<f32> = (0..16_000)
            .map(|i| 0.35 * (TAU * 440.0 * i as f32 / sr).sin())
            .collect();
        let line: Arc<[BandStem]> = vec![BandStem { rate: sr, samples }].into();

        let make = |line: &Arc<[BandStem]>| {
            let mut m = IslandSoundscape::new(sr);
            m.set_listener(Vec3::ZERO, Vec3::NEG_Z, Vec3::ZERO);
            m.set_ambience(IslandAmbience {
                distance_to_shore_m: 18.0,
                wave_energy: 0.6,
                rain: 0.25,
                wind_mps: 5.0,
                daylight: 1.0,
                vegetation: 0.0,
                ..IslandAmbience::default()
            });
            m.snap_ambience();
            m.set_skate(Some((Vec3::new(1.5, -1.0, -2.0), 6.0, 0.4, false, 5.0)));
            m.set_voice(42, line, Vec3::new(2.0, 0.0, -4.0), 0.0);
            m
        };

        let mut single = make(&line);
        let mut chunked_1024 = make(&line);
        let mut chunked_512 = make(&line);

        // Warm up one chunk so initial voice gain ramp has settled for 512 vs 3000 comparison.
        let mut warm = [[0.0f32; 2]; RENDER_CHUNK_FRAMES];
        single.render(&mut warm);
        chunked_1024.render(&mut warm);
        chunked_512.render(&mut warm);

        let mut out_single = vec![[0.0f32; 2]; 3000];
        single.render(&mut out_single);

        let mut out_1024 = vec![[0.0f32; 2]; 3000];
        for c in out_1024.chunks_mut(RENDER_CHUNK_FRAMES) {
            chunked_1024.render(c);
        }

        let mut out_512 = vec![[0.0f32; 2]; 3000];
        for c in out_512.chunks_mut(512) {
            chunked_512.render(c);
        }

        for i in 0..3000 {
            assert!(out_single[i][0].is_finite() && out_single[i][1].is_finite());
            assert!(
                (out_single[i][0] - out_1024[i][0]).abs() < 1e-6
                    && (out_single[i][1] - out_1024[i][1]).abs() < 1e-6,
                "1024-chunk mismatch at frame {i}: single={:?} chunked={:?}",
                out_single[i],
                out_1024[i]
            );
            assert!(
                (out_single[i][0] - out_512[i][0]).abs() < 1e-5
                    && (out_single[i][1] - out_512[i][1]).abs() < 1e-5,
                "512-chunk mismatch at frame {i}: single={:?} chunked={:?}",
                out_single[i],
                out_512[i]
            );
        }
    }
}
