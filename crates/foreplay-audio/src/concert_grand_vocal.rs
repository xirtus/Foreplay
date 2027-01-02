// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at
// https://mozilla.org/MPL/2.0/.

//! Clean-room physical-modeling 88-key concert grand synthesizer and offline
//! vocal pitch detector / auto-tuner using pure Rust `std`.

use std::f32::consts::{PI, TAU};

const NUM_KEYS: usize = 88;
const MIDI_MIN: u8 = 21;
const MIDI_MAX: u8 = 108;
const MAX_VOICES: usize = 16;
const NUM_PARTIALS: usize = 6;
const CONTROL_SUBBLOCK: usize = 32;
const NYQUIST_RATIO: f32 = 0.47;

/// Convert a MIDI note number to equal-tempered frequency in Hz (`A4 = 69 -> 440 Hz`).
#[inline]
fn midi_to_hz(midi: f32) -> f32 {
    440.0 * 2.0_f32.powf((midi - 69.0) / 12.0)
}

/// Convert a frequency in Hz to a continuous MIDI note number.
#[inline]
fn hz_to_midi(hz: f32) -> f32 {
    69.0 + 12.0 * (hz / 440.0).log2()
}

/// Soft limiter that stays linear below `0.8` and smoothly saturates toward `±1.0`.
#[inline]
fn soft_limit(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let ax = x.abs();
    if ax <= 0.8 {
        x
    } else {
        x.signum() * (0.8 + 0.2 * ((ax - 0.8) / 0.2).tanh())
    }
}

/// Realistic string inharmonicity coefficient `B(midi)` for an 88-key concert grand.
///
/// Wound bass strings exhibit modest stiffness (`~1.5e-4`), dipping in the tenor
/// transition and rising across plain-steel treble strings toward `C8` (`~6.6e-3`).
#[inline]
fn string_inharmonicity_b(midi: u8) -> f32 {
    let offset = (midi.saturating_sub(MIDI_MIN)) as f32;
    let bass_wound = 0.00012 * 2.0_f32.powf(-0.15 * offset);
    let treble_steel = 0.000035 * 2.0_f32.powf(offset / 11.5);
    bass_wound + treble_steel
}

/// Sympathetic harmonic coupling strength for semitone distance `diff = |k - s|`.
#[inline]
fn sympathetic_coupling(semitone_dist: u8) -> f32 {
    match semitone_dist {
        12 => 0.35, // Octave (2:1)
        19 => 0.20, // Octave + fifth (3:1)
        24 => 0.15, // Double octave (4:1)
        7 => 0.10,  // Fifth (3:2 shared partial)
        28 => 0.08, // Two octaves + major third (5:1)
        31 => 0.06, // Two octaves + fifth (6:1)
        _ => 0.0,
    }
}

#[derive(Debug, Clone, Copy)]
struct PianoVoice {
    active: bool,
    midi: u8,
    age: u64,
    key_down: bool,
    sustained: bool,
    phases: [f32; NUM_PARTIALS],
    phase_incs: [f32; NUM_PARTIALS],
    partial_amps: [f32; NUM_PARTIALS],
    partial_decays: [f32; NUM_PARTIALS],
    hammer_env: f32,
    hammer_inc: f32,
    damper_env: f32,
    damper_release_mult: f32,
}

impl PianoVoice {
    const fn empty() -> Self {
        Self {
            active: false,
            midi: 0,
            age: 0,
            key_down: false,
            sustained: false,
            phases: [0.0; NUM_PARTIALS],
            phase_incs: [0.0; NUM_PARTIALS],
            partial_amps: [0.0; NUM_PARTIALS],
            partial_decays: [1.0; NUM_PARTIALS],
            hammer_env: 0.0,
            hammer_inc: 0.0,
            damper_env: 0.0,
            damper_release_mult: 1.0,
        }
    }

    fn total_energy(&self) -> f32 {
        if !self.active {
            return 0.0;
        }
        let mut sum = 0.0_f32;
        for amp in self.partial_amps {
            sum += amp;
        }
        sum * self.damper_env
    }
}

/// Sample-free physical-modeling 88-key concert grand synthesizer (`A0..C8`).
///
/// Features per-key string inharmonicity, 6-partial additive modal synthesis in a
/// fixed 16-voice stack pool (zero heap allocations during `render_block`),
/// velocity-dependent nonlinear felt hammer brightness, sustain pedal damping,
/// and shared soundboard bridge sympathetic string resonance.
#[derive(Debug, Clone)]
pub struct ConcertGrandSynth {
    sample_rate: f32,
    voices: [PianoVoice; MAX_VOICES],
    voice_counter: u64,
    sustain_pedal_down: bool,
    key_held: [bool; NUM_KEYS],
    struck_energy: [f32; NUM_KEYS],
    sympathetic_energy: [f32; NUM_KEYS],
    symp_phases: [f32; NUM_KEYS],
    symp_phase_incs: [f32; NUM_KEYS],
    symp_oct_enabled: [bool; NUM_KEYS],
    symp_undamped_decay: f32,
    symp_damped_decay: f32,
}

impl ConcertGrandSynth {
    /// Create a new 88-key concert grand synthesizer for `sample_rate` Hz.
    pub fn new(sample_rate: f32) -> Result<Self, String> {
        if !sample_rate.is_finite() || !(8000.0..=384000.0).contains(&sample_rate) {
            return Err(format!(
                "invalid sample_rate {sample_rate}: expected finite value in 8000..=384000 Hz"
            ));
        }

        let nyquist_limit = NYQUIST_RATIO * sample_rate;
        let mut symp_phase_incs = [0.0_f32; NUM_KEYS];
        let mut symp_oct_enabled = [false; NUM_KEYS];
        for (idx, (inc, oct_enabled)) in symp_phase_incs
            .iter_mut()
            .zip(symp_oct_enabled.iter_mut())
            .enumerate()
        {
            let f_hz = midi_to_hz((MIDI_MIN + idx as u8) as f32);
            if f_hz < nyquist_limit {
                *inc = f_hz / sample_rate;
                *oct_enabled = 2.0 * f_hz < nyquist_limit;
            }
        }

        // Sub-block decay rates for sympathetic resonance (~2.8 s undamped, ~45 ms damped).
        let subblock_dt = CONTROL_SUBBLOCK as f32 / sample_rate;
        let symp_undamped_decay = (-subblock_dt / 2.8).exp();
        let symp_damped_decay = (-subblock_dt / 0.045).exp();

        Ok(Self {
            sample_rate,
            voices: [PianoVoice::empty(); MAX_VOICES],
            voice_counter: 0,
            sustain_pedal_down: false,
            key_held: [false; NUM_KEYS],
            struck_energy: [0.0; NUM_KEYS],
            sympathetic_energy: [0.0; NUM_KEYS],
            symp_phases: [0.0; NUM_KEYS],
            symp_phase_incs,
            symp_oct_enabled,
            symp_undamped_decay,
            symp_damped_decay,
        })
    }

    /// Trigger a key strike (`midi` in `21..=108`, `velocity` in `0.0..=1.0`).
    ///
    /// Out-of-range MIDI notes are ignored; non-positive velocities act as `note_off`.
    pub fn note_on(&mut self, midi: u8, velocity: f32) {
        if !(MIDI_MIN..=MIDI_MAX).contains(&midi) || !velocity.is_finite() {
            return;
        }
        if velocity <= 0.0 {
            self.note_off(midi);
            return;
        }

        let vel = velocity.clamp(0.0, 1.0);
        let key_idx = (midi - MIDI_MIN) as usize;
        self.key_held[key_idx] = true;

        let slot = self.allocate_voice_slot(midi);
        self.voice_counter = self.voice_counter.wrapping_add(1);

        let f0 = midi_to_hz(midi as f32);
        let b_coeff = string_inharmonicity_b(midi);
        let brightness = vel.powf(1.6);
        let nyquist_limit = NYQUIST_RATIO * self.sample_rate;

        // Register-dependent fundamental decay time: ~7.5 s at A0 down to ~0.65 s at C8.
        let norm_pitch = (midi - MIDI_MIN) as f32 / (NUM_KEYS - 1) as f32;
        let base_tau_s = 7.5 * (0.085_f32).powf(norm_pitch);
        let damper_tau_s = 0.14 * (0.35_f32).powf(norm_pitch);
        let damper_release_mult = (-1.0 / (self.sample_rate * damper_tau_s)).exp();

        // Felt hammer attack rises faster on harder strikes (0.8 ms .. 3.5 ms).
        let attack_s = 0.0035 - 0.0027 * vel;
        let hammer_inc = 1.0 / (self.sample_rate * attack_s).max(1.0);

        let strike_ratio = 0.13_f32;
        let mut phase_incs = [0.0_f32; NUM_PARTIALS];
        let mut partial_amps = [0.0_f32; NUM_PARTIALS];
        let mut partial_decays = [1.0_f32; NUM_PARTIALS];

        let mut weight_sum = 0.0_f32;
        for p in 0..NUM_PARTIALS {
            let n = (p + 1) as f32;
            let fn_hz = n * f0 * (1.0 + b_coeff * n * n).sqrt();
            if fn_hz >= nyquist_limit {
                phase_incs[p] = 0.0;
                partial_amps[p] = 0.0;
                partial_decays[p] = 0.0;
                continue;
            }
            phase_incs[p] = fn_hz / self.sample_rate;

            // Nonlinear felt hammer spectral slope + strike-position comb weighting.
            let spectral = 1.0 / n.powf(2.25 - 1.35 * brightness);
            let comb = (n * PI * strike_ratio).sin().abs().max(0.2);
            let amp = spectral * comb;
            partial_amps[p] = amp;
            weight_sum += amp;

            // Higher partials decay substantially faster than the fundamental.
            let partial_tau = base_tau_s / (1.0 + 0.55 * (n - 1.0) * (n - 1.0));
            partial_decays[p] = (-1.0 / (self.sample_rate * partial_tau)).exp();
        }

        let gain = 0.34 * vel.powf(1.15) / weight_sum.max(1e-6);
        for amp in &mut partial_amps {
            *amp *= gain;
        }

        self.voices[slot] = PianoVoice {
            active: true,
            midi,
            age: self.voice_counter,
            key_down: true,
            sustained: false,
            phases: [0.0; NUM_PARTIALS],
            phase_incs,
            partial_amps,
            partial_decays,
            hammer_env: 0.0,
            hammer_inc,
            damper_env: 1.0,
            damper_release_mult,
        };

        self.refresh_struck_energy();
    }

    /// Release a key (`midi` in `21..=108`).
    ///
    /// If the sustain pedal is depressed, the voice continues ringing until
    /// `set_sustain_pedal(false)` is called.
    pub fn note_off(&mut self, midi: u8) {
        if !(MIDI_MIN..=MIDI_MAX).contains(&midi) {
            return;
        }
        let key_idx = (midi - MIDI_MIN) as usize;
        self.key_held[key_idx] = false;

        for voice in &mut self.voices {
            if voice.active && voice.midi == midi && voice.key_down {
                voice.key_down = false;
                voice.sustained = self.sustain_pedal_down;
            }
        }
    }

    /// Set sustain pedal state (`true` = depressed / undamped).
    pub fn set_sustain_pedal(&mut self, down: bool) {
        self.sustain_pedal_down = down;
        if !down {
            for voice in &mut self.voices {
                if voice.active && !voice.key_down {
                    voice.sustained = false;
                }
            }
        }
    }

    /// Render the next mono audio block into `out` with zero heap allocations.
    pub fn render_block(&mut self, out: &mut [f32]) {
        if out.is_empty() {
            return;
        }
        out.fill(0.0);

        let mut offset = 0;
        while offset < out.len() {
            let chunk_len = (out.len() - offset).min(CONTROL_SUBBLOCK);
            self.step_sympathetic_resonance(chunk_len);

            for sample_out in &mut out[offset..offset + chunk_len] {
                let mut mix = 0.0_f32;

                for voice in &mut self.voices {
                    if !voice.active {
                        continue;
                    }

                    if voice.hammer_env < 1.0 {
                        voice.hammer_env = (voice.hammer_env + voice.hammer_inc).min(1.0);
                    }
                    if !voice.key_down && !voice.sustained {
                        voice.damper_env *= voice.damper_release_mult;
                    }

                    let mut voice_sample = 0.0_f32;
                    let mut energy = 0.0_f32;
                    for p in 0..NUM_PARTIALS {
                        let amp = voice.partial_amps[p];
                        if amp <= 1e-7 {
                            continue;
                        }
                        let mut ph = voice.phases[p] + voice.phase_incs[p];
                        if ph >= 1.0 {
                            ph -= ph.floor();
                        }
                        voice.phases[p] = ph;
                        voice_sample += amp * (ph * TAU).sin();
                        voice.partial_amps[p] = amp * voice.partial_decays[p];
                        energy += amp;
                    }

                    let env = voice.hammer_env * voice.damper_env;
                    mix += voice_sample * env;

                    if energy * voice.damper_env < 1e-6 {
                        voice.active = false;
                    }
                }

                // Synthesize active sympathetic string bloom across undamped keys.
                for k in 0..NUM_KEYS {
                    let symp = self.sympathetic_energy[k];
                    let inc = self.symp_phase_incs[k];
                    if symp <= 1e-6 || inc == 0.0 {
                        continue;
                    }
                    let mut ph = self.symp_phases[k] + inc;
                    if ph >= 1.0 {
                        ph -= ph.floor();
                    }
                    self.symp_phases[k] = ph;
                    let fund = (ph * TAU).sin();
                    let mut sig = 0.65 * fund;
                    if self.symp_oct_enabled[k] {
                        sig += 0.35 * (ph * 2.0 * TAU).sin();
                    }
                    mix += symp * sig * 0.045;
                }

                *sample_out = soft_limit(mix);
            }

            offset += chunk_len;
        }

        self.refresh_struck_energy();
    }

    /// Return live `(struck_energy, sympathetic_energy)` for all 88 keys (`A0..C8`).
    pub fn string_activity_88(&self) -> [(f32, f32); NUM_KEYS] {
        let mut out = [(0.0_f32, 0.0_f32); NUM_KEYS];
        for (idx, pair) in out.iter_mut().enumerate() {
            *pair = (self.struck_energy[idx], self.sympathetic_energy[idx]);
        }
        out
    }

    fn allocate_voice_slot(&self, midi: u8) -> usize {
        // 1. Free slot.
        for (idx, v) in self.voices.iter().enumerate() {
            if !v.active {
                return idx;
            }
        }
        // 2. Retrigger same MIDI note if already active.
        for (idx, v) in self.voices.iter().enumerate() {
            if v.midi == midi {
                return idx;
            }
        }
        // 3. Steal releasing or quietest/oldest voice.
        let mut best_idx = 0;
        let mut best_score = f32::INFINITY;
        for (idx, v) in self.voices.iter().enumerate() {
            let release_bonus = if !v.key_down && !v.sustained { 0.25 } else { 1.0 };
            let score = v.total_energy() * release_bonus;
            if score < best_score
                || ((score - best_score).abs() < 1e-6 && v.age < self.voices[best_idx].age)
            {
                best_score = score;
                best_idx = idx;
            }
        }
        best_idx
    }

    fn step_sympathetic_resonance(&mut self, chunk_len: usize) {
        let scale = chunk_len as f32 / CONTROL_SUBBLOCK as f32;
        let undamped_decay = self.symp_undamped_decay.powf(scale);
        let damped_decay = self.symp_damped_decay.powf(scale);

        for k in 0..NUM_KEYS {
            let undamped = self.sustain_pedal_down || self.key_held[k];
            let decay = if undamped {
                undamped_decay
            } else {
                damped_decay
            };
            self.sympathetic_energy[k] *= decay;
            if self.sympathetic_energy[k] < 1e-7 {
                self.sympathetic_energy[k] = 0.0;
            }
        }

        // Coupling intervals checked per active voice (`±7, ±12, ±19, ±24, ±28, ±31`).
        const OFFSETS: [i16; 12] = [-31, -28, -24, -19, -12, -7, 7, 12, 19, 24, 28, 31];
        let drive_gain = 0.085 * scale;

        for voice in &self.voices {
            if !voice.active {
                continue;
            }
            let v_energy = voice.total_energy();
            if v_energy <= 1e-6 {
                continue;
            }
            let src_idx = (voice.midi - MIDI_MIN) as i16;
            for &off in &OFFSETS {
                let dst_idx = src_idx + off;
                if !(0..NUM_KEYS as i16).contains(&dst_idx) {
                    continue;
                }
                let k = dst_idx as usize;
                if !(self.sustain_pedal_down || self.key_held[k]) {
                    continue;
                }
                let coupling = sympathetic_coupling(off.unsigned_abs() as u8);
                let target_excite = v_energy * coupling;
                let next = self.sympathetic_energy[k] + (target_excite - self.sympathetic_energy[k]).max(0.0) * drive_gain;
                self.sympathetic_energy[k] = next.min(1.0);
            }
        }
    }

    fn refresh_struck_energy(&mut self) {
        self.struck_energy.fill(0.0);
        for voice in &self.voices {
            if voice.active && (MIDI_MIN..=MIDI_MAX).contains(&voice.midi) {
                let idx = (voice.midi - MIDI_MIN) as usize;
                self.struck_energy[idx] =
                    (self.struck_energy[idx] + voice.total_energy()).min(1.0);
            }
        }
    }
}

/// Output of the YIN fundamental frequency estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PitchEstimate {
    /// Estimated fundamental frequency in Hz (`0.0` when unvoiced).
    pub freq_hz: f32,
    /// Periodicity confidence in `0.0..=1.0`.
    pub confidence: f32,
    /// Whether the frame is classified as pitched/voiced.
    pub voiced: bool,
}

/// Estimate the fundamental frequency of a mono audio frame using the YIN
/// cumulative mean normalized difference function (CMNDF) with parabolic lag
/// interpolation.
pub fn detect_pitch_yin(
    frame: &[f32],
    sample_rate: f32,
    min_hz: f32,
    max_hz: f32,
) -> PitchEstimate {
    let unvoiced = PitchEstimate {
        freq_hz: 0.0,
        confidence: 0.0,
        voiced: false,
    };

    if frame.len() < 4
        || !sample_rate.is_finite()
        || sample_rate <= 0.0
        || !min_hz.is_finite()
        || !max_hz.is_finite()
        || min_hz <= 0.0
        || max_hz <= min_hz
    {
        return unvoiced;
    }

    // Silence & NaN check.
    let mut sum_sq = 0.0_f64;
    for &s in frame {
        if !s.is_finite() {
            return unvoiced;
        }
        let v = s as f64;
        sum_sq += v * v;
    }
    let rms = (sum_sq / frame.len() as f64).sqrt();
    if rms < 1e-4 {
        return unvoiced;
    }

    let tau_min = ((sample_rate / max_hz).floor() as usize).max(2);
    let raw_tau_max = (sample_rate / min_hz).ceil() as usize;
    let max_allowed_tau = frame.len().saturating_sub(frame.len() / 4).max(2);
    let tau_max = raw_tau_max.min(max_allowed_tau).min(frame.len().saturating_sub(2));
    if tau_min >= tau_max {
        return unvoiced;
    }

    let half = frame.len() / 2;
    let window_len = (frame.len() - tau_max).min(half);
    if window_len < 2 {
        return unvoiced;
    }

    let mut cmndf = vec![0.0_f64; tau_max + 1];
    cmndf[0] = 1.0;

    let mut running_sum = 0.0_f64;
    for tau in 1..=tau_max {
        let mut diff = 0.0_f64;
        for j in 0..window_len {
            let delta = frame[j] as f64 - frame[j + tau] as f64;
            diff += delta * delta;
        }
        running_sum += diff;
        cmndf[tau] = if running_sum > 1e-18 {
            diff * (tau as f64) / running_sum
        } else {
            1.0
        };
    }

    // YIN absolute threshold step: locate first dip below 0.20 and descend to its minimum.
    let yin_threshold = 0.20_f64;
    let mut best_tau: Option<usize> = None;
    let mut tau = tau_min;
    while tau <= tau_max {
        if cmndf[tau] < yin_threshold {
            while tau + 1 <= tau_max && cmndf[tau + 1] < cmndf[tau] {
                tau += 1;
            }
            best_tau = Some(tau);
            break;
        }
        tau += 1;
    }

    let Some(best_tau) = best_tau else {
        // Report global minimum confidence for diagnostics, still unvoiced.
        let mut min_val = 1.0_f64;
        for &v in &cmndf[tau_min..=tau_max] {
            if v < min_val {
                min_val = v;
            }
        }
        return PitchEstimate {
            freq_hz: 0.0,
            confidence: (1.0 - min_val).clamp(0.0, 1.0) as f32,
            voiced: false,
        };
    };

    let confidence = (1.0 - cmndf[best_tau]).clamp(0.0, 1.0) as f32;

    // Parabolic interpolation around `best_tau`.
    let refined_tau = if best_tau > 1 && best_tau < tau_max {
        let s0 = cmndf[best_tau - 1];
        let s1 = cmndf[best_tau];
        let s2 = cmndf[best_tau + 1];
        let denom = 2.0 * (s0 - 2.0 * s1 + s2);
        if denom.abs() > 1e-12 {
            let shift = ((s0 - s2) / denom).clamp(-0.5, 0.5);
            best_tau as f64 + shift
        } else {
            best_tau as f64
        }
    } else {
        best_tau as f64
    };

    let freq_hz = (sample_rate as f64 / refined_tau) as f32;
    if !freq_hz.is_finite() || freq_hz < min_hz * 0.9 || freq_hz > max_hz * 1.1 {
        return unvoiced;
    }

    PitchEstimate {
        freq_hz,
        confidence,
        voiced: true,
    }
}

/// Musical scale target for pitch quantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MusicalScale {
    /// 12-tone chromatic scale (nearest semitone).
    Chromatic,
    /// Major diatonic scale rooted at pitch class `root % 12` (e.g. `0` for C major).
    Major(u8),
    /// Natural minor diatonic scale rooted at pitch class `root % 12` (e.g. `9` for A minor).
    Minor(u8),
}

/// Snap a continuous MIDI note number to the nearest degree of `scale`.
pub fn quantize_midi_to_scale(midi_f32: f32, scale: MusicalScale) -> f32 {
    if !midi_f32.is_finite() {
        return 0.0;
    }

    let intervals: &[i32] = match scale {
        MusicalScale::Chromatic => return midi_f32.round(),
        MusicalScale::Major(_) => &[0, 2, 4, 5, 7, 9, 11],
        MusicalScale::Minor(_) => &[0, 2, 3, 5, 7, 8, 10],
    };
    let root = match scale {
        MusicalScale::Chromatic => 0,
        MusicalScale::Major(r) | MusicalScale::Minor(r) => (r % 12) as i32,
    };

    let midi_f32 = midi_f32.clamp(-1024.0, 1024.0);
    let base = midi_f32.floor() as i32;
    let mut best_midi = base as f32;
    let mut best_dist = f32::INFINITY;

    for candidate in (base - 2)..=(base + 3) {
        let pc = (candidate - root).rem_euclid(12);
        if intervals.contains(&pc) {
            let dist = (midi_f32 - candidate as f32).abs();
            if dist < best_dist {
                best_dist = dist;
                best_midi = candidate as f32;
            }
        }
    }

    best_midi
}

/// Blend a detected pitch contour toward a guide contour in log-frequency space,
/// preserving natural vibrato proportionally to `1.0 - strength`.
pub fn tune_pitch_curve_to_reference(
    detected_hz: &[f32],
    guide_hz: &[f32],
    strength: f32,
) -> Vec<f32> {
    let s = if strength.is_finite() {
        strength.clamp(0.0, 1.0)
    } else {
        0.0
    };

    let mut out = Vec::with_capacity(detected_hz.len());
    for (idx, &det) in detected_hz.iter().enumerate() {
        if !det.is_finite() || det <= 0.0 {
            out.push(0.0);
            continue;
        }
        let Some(&guide) = guide_hz.get(idx) else {
            out.push(det);
            continue;
        };
        if !guide.is_finite() || guide <= 0.0 || s <= 0.0 {
            out.push(det);
            continue;
        }
        let tuned = det * (guide / det).powf(s);
        out.push(if tuned.is_finite() { tuned } else { det });
    }
    out
}

/// Configuration for offline vocal auto-tuning (`retune_vocal_mono`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TuneConfig {
    /// Target musical scale for pitch quantization.
    pub scale: MusicalScale,
    /// Correction strength in `0.0..=1.0` (`1.0` = hard snap, `0.0` = bypass).
    pub strength: f32,
    /// Minimum detectable fundamental frequency in Hz.
    pub min_hz: f32,
    /// Maximum detectable fundamental frequency in Hz.
    pub max_hz: f32,
    /// Analysis/synthesis Hann window size in samples.
    pub frame_size: usize,
    /// Hop increment between successive frames in samples.
    pub hop_size: usize,
}

impl Default for TuneConfig {
    fn default() -> Self {
        Self {
            scale: MusicalScale::Chromatic,
            strength: 0.85,
            min_hz: 70.0,
            max_hz: 1000.0,
            frame_size: 2048,
            hop_size: 512,
        }
    }
}

/// Summary metrics emitted by `retune_vocal_mono`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TuneReport {
    /// Total overlap-add frames analyzed.
    pub frames_analyzed: usize,
    /// Number of frames classified as voiced by YIN.
    pub voiced_frames: usize,
    /// Mean absolute pitch correction applied across voiced frames, in cents.
    pub mean_correction_cents: f32,
    /// Peak absolute amplitude observed in the retuned output buffer.
    pub peak_out: f32,
}

/// Convenience stateful wrapper around the vocal pitch detection and retuning pipeline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VocalPitchTuner {
    /// Active tuning configuration.
    pub config: TuneConfig,
}

impl VocalPitchTuner {
    /// Validate `config` and construct a `VocalPitchTuner`.
    pub fn new(config: TuneConfig) -> Result<Self, String> {
        validate_tune_config(&config)?;
        Ok(Self { config })
    }

    /// Run YIN F0 estimation on a single mono frame using `self.config` bounds.
    pub fn detect(&self, frame: &[f32], sample_rate: f32) -> PitchEstimate {
        detect_pitch_yin(frame, sample_rate, self.config.min_hz, self.config.max_hz)
    }

    /// Retune a mono vocal buffer according to `self.config`.
    pub fn retune(
        &self,
        samples: &[f32],
        sample_rate: f32,
    ) -> Result<(Vec<f32>, TuneReport), String> {
        retune_vocal_mono(samples, sample_rate, &self.config)
    }

    /// Blend a detected F0 contour toward `guide_hz` using `self.config.strength`.
    pub fn tune_to_reference(&self, detected_hz: &[f32], guide_hz: &[f32]) -> Vec<f32> {
        tune_pitch_curve_to_reference(detected_hz, guide_hz, self.config.strength)
    }
}

fn validate_tune_config(cfg: &TuneConfig) -> Result<(), String> {
    if cfg.frame_size < 16 {
        return Err(format!(
            "invalid frame_size {}: must be at least 16 samples",
            cfg.frame_size
        ));
    }
    if cfg.hop_size == 0 || cfg.hop_size > cfg.frame_size {
        return Err(format!(
            "invalid hop_size {} for frame_size {}",
            cfg.hop_size, cfg.frame_size
        ));
    }
    if !cfg.min_hz.is_finite() || !cfg.max_hz.is_finite() || cfg.min_hz <= 0.0 || cfg.max_hz <= cfg.min_hz {
        return Err(format!(
            "invalid pitch bounds min_hz={}, max_hz={}",
            cfg.min_hz, cfg.max_hz
        ));
    }
    if !cfg.strength.is_finite() {
        return Err(format!("invalid strength {}: must be finite", cfg.strength));
    }
    Ok(())
}

/// Linear interpolation read from `samples` with out-of-range clamped to `0.0`.
#[inline]
fn sample_linear(samples: &[f32], pos: f64) -> f32 {
    if pos < 0.0 || samples.is_empty() {
        return 0.0;
    }
    let idx0 = pos.floor() as usize;
    if idx0 >= samples.len() {
        return 0.0;
    }
    let frac = (pos - idx0 as f64) as f32;
    let s0 = samples[idx0];
    let s1 = if idx0 + 1 < samples.len() {
        samples[idx0 + 1]
    } else {
        0.0
    };
    s0 + (s1 - s0) * frac
}

/// Find the phase-aligning sample offset `delta` within `[-half_period, +half_period]`
/// so the resampled frame aligns coherently with the already-synthesized `out_buf`.
/// Minimum accumulated Hann window weight treated as valid during overlap-add.
/// Chosen well below `sin²(π / (2·N))` for large analysis windows so boundary
/// samples with tiny positive weights are preserved instead of zeroed out.
const OLA_WEIGHT_EPS: f32 = 1e-12;

fn find_best_phase_offset(
    samples: &[f32],
    out_buf: &[f32],
    win_sum: &[f32],
    pos: usize,
    frame_size: usize,
    ratio: f64,
    period_samples: f32,
    overlap_len: usize,
) -> f64 {
    if pos == 0 || overlap_len < 8 {
        return 0.0;
    }

    let half_p = (0.5 * period_samples).clamp(2.0, frame_size as f32 * 0.5).round() as isize;
    let coarse_step = ((2 * half_p) / 96).max(1);
    let center = pos as f64 + 0.5 * frame_size as f64;
    let half_frame = 0.5 * frame_size as f64;

    let eval_offset = |delta: f64| -> f64 {
        let mut dot = 0.0_f64;
        let mut norm_a = 0.0_f64;
        let mut norm_b = 0.0_f64;
        for j in 0..overlap_len {
            let out_idx = pos + j;
            if out_idx >= out_buf.len() || win_sum[out_idx] <= OLA_WEIGHT_EPS {
                continue;
            }
            let existing = (out_buf[out_idx] / win_sum[out_idx]) as f64;
            let src_pos = center + delta + (j as f64 - half_frame) * ratio;
            let cand = sample_linear(samples, src_pos) as f64;
            dot += existing * cand;
            norm_a += existing * existing;
            norm_b += cand * cand;
        }
        let denom = (norm_a * norm_b).sqrt();
        if denom > 1e-12 {
            dot / denom
        } else {
            -1.0
        }
    };

    let mut best_delta = 0.0_f64;
    let mut best_corr = -2.0_f64;
    let mut d = -half_p;
    while d <= half_p {
        let corr = eval_offset(d as f64);
        if corr > best_corr {
            best_corr = corr;
            best_delta = d as f64;
        }
        d += coarse_step;
    }

    // Fine integer search around coarse optimum.
    let fine_radius = coarse_step.max(2) as f64;
    let mut fd = (best_delta - fine_radius).round() as isize;
    let fine_end = (best_delta + fine_radius).round() as isize;
    while fd <= fine_end {
        let corr = eval_offset(fd as f64);
        if corr > best_corr {
            best_corr = corr;
            best_delta = fd as f64;
        }
        fd += 1;
    }

    // Quarter-sample refinement around best integer lag.
    let center_d = best_delta;
    for step in [-0.5_f64, -0.25, 0.25, 0.5] {
        let cand_d = center_d + step;
        let corr = eval_offset(cand_d);
        if corr > best_corr {
            best_corr = corr;
            best_delta = cand_d;
        }
    }

    best_delta
}

/// Offline mono vocal auto-tuner using YIN F0 estimation, scale quantization, and
/// phase-aligned overlap-add Hann-windowed pitch shifting.
pub fn retune_vocal_mono(
    samples: &[f32],
    sample_rate: f32,
    cfg: &TuneConfig,
) -> Result<(Vec<f32>, TuneReport), String> {
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(format!("invalid sample_rate {sample_rate}: must be finite > 0"));
    }
    validate_tune_config(cfg)?;

    if samples.is_empty() {
        return Ok((
            Vec::new(),
            TuneReport {
                frames_analyzed: 0,
                voiced_frames: 0,
                mean_correction_cents: 0.0,
                peak_out: 0.0,
            },
        ));
    }

    // Sanitize any non-finite input samples into a working buffer.
    let clean: Vec<f32> = samples
        .iter()
        .map(|&s| if s.is_finite() { s } else { 0.0 })
        .collect();

    // Very short buffers (< 32 samples) cannot hold a meaningful pitch cycle: pass safely.
    if clean.len() < 32 {
        let peak_out = clean.iter().fold(0.0_f32, |acc, &x| acc.max(x.abs()));
        return Ok((
            clean,
            TuneReport {
                frames_analyzed: 0,
                voiced_frames: 0,
                mean_correction_cents: 0.0,
                peak_out,
            },
        ));
    }

    let eff_frame = cfg.frame_size.min(clean.len());
    let eff_hop = cfg.hop_size.min((eff_frame / 2).max(1));
    let strength = cfg.strength.clamp(0.0, 1.0);
    if strength == 0.0 {
        let peak_out = clean.iter().fold(0.0_f32, |acc, &x| acc.max(x.abs()));
        return Ok((
            clean,
            TuneReport {
                frames_analyzed: 0,
                voiced_frames: 0,
                mean_correction_cents: 0.0,
                peak_out,
            },
        ));
    }

    // Midpoint symmetric Hann window via sin²(θ/2) to avoid 1 - cos(θ) cancellation
    // at window boundaries (strictly positive at every sample `0..eff_frame`).
    let mut hann = Vec::with_capacity(eff_frame);
    for n in 0..eff_frame {
        let s = (std::f64::consts::PI * (n as f64 + 0.5) / eff_frame as f64).sin();
        hann.push((s * s) as f32);
    }

    let mut out_buf = vec![0.0_f32; clean.len()];
    let mut win_sum = vec![0.0_f32; clean.len()];
    let mut analysis_buf = vec![0.0_f32; eff_frame];

    let mut frames_analyzed = 0usize;
    let mut voiced_frames = 0usize;
    let mut total_abs_cents = 0.0_f64;

    let mut pos = 0usize;
    while pos < clean.len() {
        // Fill analysis window; on trailing edge reuse last full `eff_frame` slice
        // to avoid zero-padding artifacts skewing YIN.
        let win_start = if pos + eff_frame <= clean.len() {
            pos
        } else {
            clean.len() - eff_frame
        };
        analysis_buf.copy_from_slice(&clean[win_start..win_start + eff_frame]);

        let est = detect_pitch_yin(&analysis_buf, sample_rate, cfg.min_hz, cfg.max_hz);
        frames_analyzed += 1;

        let mut ratio = 1.0_f64;
        let mut period_samples = 0.0_f32;

        if est.voiced && est.freq_hz > 0.0 {
            voiced_frames += 1;
            let detected_midi = hz_to_midi(est.freq_hz);
            let target_midi = quantize_midi_to_scale(detected_midi, cfg.scale);
            let blended_midi = detected_midi + (target_midi - detected_midi) * strength;
            let target_hz = midi_to_hz(blended_midi);

            total_abs_cents += ((blended_midi - detected_midi).abs() * 100.0) as f64;
            ratio = (target_hz / est.freq_hz).clamp(0.5, 2.0) as f64;
            period_samples = sample_rate / est.freq_hz;
        }

        let delta = if (ratio - 1.0).abs() > 1e-4 && period_samples > 0.0 {
            let overlap_len = (eff_frame - eff_hop).min(clean.len() - pos).min(512);
            find_best_phase_offset(
                &clean,
                &out_buf,
                &win_sum,
                pos,
                eff_frame,
                ratio,
                period_samples,
                overlap_len,
            )
        } else {
            0.0
        };

        let center = pos as f64 + 0.5 * eff_frame as f64;
        let half_frame = 0.5 * eff_frame as f64;
        let write_end = (pos + eff_frame).min(clean.len());

        for j in 0..(write_end - pos) {
            let out_idx = pos + j;
            let w = hann[j];
            let s = if (ratio - 1.0).abs() <= 1e-4 {
                clean[out_idx]
            } else {
                let src_pos = center + delta + (j as f64 - half_frame) * ratio;
                sample_linear(&clean, src_pos)
            };
            out_buf[out_idx] += s * w;
            win_sum[out_idx] += w;
        }

        pos += eff_hop;
    }

    let mut peak_out = 0.0_f32;
    for i in 0..out_buf.len() {
        let normalized = if win_sum[i] > OLA_WEIGHT_EPS {
            out_buf[i] / win_sum[i]
        } else {
            0.0
        };
        let bounded = if normalized.is_finite() {
            normalized.clamp(-1.5, 1.5)
        } else {
            0.0
        };
        out_buf[i] = bounded;
        peak_out = peak_out.max(bounded.abs());
    }

    let mean_correction_cents = if voiced_frames > 0 {
        (total_abs_cents / voiced_frames as f64) as f32
    } else {
        0.0
    };

    Ok((
        out_buf,
        TuneReport {
            frames_analyzed,
            voiced_frames,
            mean_correction_cents,
            peak_out,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concert_grand_rejects_invalid_sample_rate() {
        assert!(ConcertGrandSynth::new(0.0).is_err());
        assert!(ConcertGrandSynth::new(-44100.0).is_err());
        assert!(ConcertGrandSynth::new(f32::NAN).is_err());
        assert!(ConcertGrandSynth::new(44100.0).is_ok());
    }

    #[test]
    fn concert_grand_a4_excites_a3_sympathetically_when_pedal_down() {
        let mut synth = ConcertGrandSynth::new(44100.0).expect("valid sample rate");
        synth.set_sustain_pedal(true);
        synth.note_on(69, 0.85); // Strike A4 (midi 69, index 48)

        let mut block = [0.0_f32; 1024];
        for _ in 0..4 {
            synth.render_block(&mut block);
        }

        let activity = synth.string_activity_88();
        let (a4_struck, _a4_symp) = activity[(69 - MIDI_MIN) as usize];
        let (a3_struck, a3_symp) = activity[(57 - MIDI_MIN) as usize];
        let (f_sharp4_struck, f_sharp4_symp) = activity[(66 - MIDI_MIN) as usize];

        assert!(a4_struck > 0.01, "A4 should have active struck energy: {a4_struck}");
        assert_eq!(a3_struck, 0.0, "A3 was not struck, struck_energy must be 0");
        assert!(
            a3_symp > 0.0005,
            "A3 (octave below A4) should be sympathetically excited with sustain pedal down: {a3_symp}"
        );
        assert_eq!(f_sharp4_struck, 0.0);
        assert_eq!(
            f_sharp4_symp, 0.0,
            "Unrelated F#4 should not be sympathetically excited by A4"
        );
    }

    #[test]
    fn concert_grand_low_mid_high_finite_bounded_and_decays() {
        let mut synth = ConcertGrandSynth::new(48000.0).expect("valid sample rate");
        for &midi in &[21u8, 60u8, 108u8] {
            synth.note_on(midi, 0.9);
            let mut block = [0.0_f32; 512];
            let mut max_abs = 0.0_f32;
            for _ in 0..20 {
                synth.render_block(&mut block);
                for &s in &block {
                    assert!(s.is_finite(), "non-finite sample on midi {midi}");
                    assert!(s.abs() <= 1.0, "sample exceeded bound on midi {midi}: {s}");
                    max_abs = max_abs.max(s.abs());
                }
            }
            assert!(max_abs > 0.01, "expected audible output on midi {midi}");

            synth.note_off(midi);
            for _ in 0..80 {
                synth.render_block(&mut block);
            }
            let tail_peak = block.iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
            assert!(
                tail_peak < max_abs * 0.25,
                "expected significant decay after note_off on midi {midi}: tail={tail_peak}, peak={max_abs}"
            );
        }
    }

    #[test]
    fn concert_grand_pedal_off_dampens_cleanly() {
        let mut synth = ConcertGrandSynth::new(44100.0).expect("valid sample rate");
        synth.set_sustain_pedal(true);
        synth.note_on(60, 0.8);
        synth.note_off(60);

        let mut block = [0.0_f32; 512];
        for _ in 0..10 {
            synth.render_block(&mut block);
        }
        let sustained_peak = block.iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
        assert!(sustained_peak > 0.02, "note should sustain while pedal is down");

        synth.set_sustain_pedal(false);
        for _ in 0..45 {
            synth.render_block(&mut block);
        }
        let damped_peak = block.iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
        assert!(
            damped_peak < 0.005,
            "releasing sustain pedal should dampen cleanly: damped_peak={damped_peak}"
        );
    }

    #[test]
    fn concert_grand_inharmonicity_and_velocity_brightness() {
        assert!(string_inharmonicity_b(108) > string_inharmonicity_b(69));
        assert!(string_inharmonicity_b(69) > string_inharmonicity_b(45));

        let mut soft = ConcertGrandSynth::new(44100.0).expect("valid sample rate");
        let mut loud = ConcertGrandSynth::new(44100.0).expect("valid sample rate");
        soft.note_on(60, 0.2);
        loud.note_on(60, 0.95);

        let mut buf_soft = [0.0_f32; 1024];
        let mut buf_loud = [0.0_f32; 1024];
        soft.render_block(&mut buf_soft);
        loud.render_block(&mut buf_loud);

        // Compare high-frequency energy ratio via first-difference RMS / signal RMS.
        let hf_ratio = |buf: &[f32]| -> f32 {
            let mut num = 0.0_f32;
            let mut den = 0.0_f32;
            for i in 1..buf.len() {
                let d = buf[i] - buf[i - 1];
                num += d * d;
                den += buf[i] * buf[i];
            }
            (num / den.max(1e-9)).sqrt()
        };

        assert!(
            hf_ratio(&buf_loud) > hf_ratio(&buf_soft),
            "louder strike should yield brighter upper-partial ratio"
        );
    }

    #[test]
    fn yin_detects_220_and_440_clean_and_noisy_and_rejects_silence() {
        let sr = 44100.0_f32;
        let len = 2048usize;

        for &target_hz in &[220.0_f32, 440.0_f32] {
            let clean: Vec<f32> = (0..len)
                .map(|i| 0.5 * (TAU * target_hz * i as f32 / sr).sin())
                .collect();
            let est_clean = detect_pitch_yin(&clean, sr, 60.0, 1000.0);
            assert!(est_clean.voiced);
            assert!(est_clean.confidence > 0.9);
            assert!(
                (est_clean.freq_hz - target_hz).abs() <= 1.5,
                "clean {target_hz} Hz detected as {}",
                est_clean.freq_hz
            );

            // Deterministic pseudo-random low-level noise (~5% amplitude).
            let mut seed = 0x1234_5678_u32;
            let noisy: Vec<f32> = clean
                .iter()
                .map(|&s| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let n = ((seed >> 16) as f32 / 65535.0) * 2.0 - 1.0;
                    s + 0.05 * n
                })
                .collect();
            let est_noisy = detect_pitch_yin(&noisy, sr, 60.0, 1000.0);
            assert!(est_noisy.voiced);
            assert!(
                (est_noisy.freq_hz - target_hz).abs() <= 1.5,
                "noisy {target_hz} Hz detected as {}",
                est_noisy.freq_hz
            );
        }

        let silence = vec![0.0_f32; len];
        let est_sil = detect_pitch_yin(&silence, sr, 60.0, 1000.0);
        assert!(!est_sil.voiced);
        assert_eq!(est_sil.freq_hz, 0.0);
    }

    #[test]
    fn scale_quantizer_and_reference_curve_preserve_vibrato() {
        // C major: C4=60, D4=62, E4=64, F4=65, G4=67, A4=69, B4=71.
        // 61.3 is closest to D4 (62, dist 0.7) vs C4 (60, dist 1.3).
        assert_eq!(quantize_midi_to_scale(61.3, MusicalScale::Major(0)), 62.0);
        // 60.4 snaps to C4 (60).
        assert_eq!(quantize_midi_to_scale(60.4, MusicalScale::Major(0)), 60.0);
        // A minor (root 9): C5=72, B4=71, A4=69, G4=67, F4=65, E4=64, D4=62.
        // 69.45 snaps to A4 (69); 66.2 (F#4-ish) is not in A minor, snaps to F4 (65) or G4 (67) -> 67 (dist 0.8) vs 65 (dist 1.2).
        assert_eq!(quantize_midi_to_scale(69.45, MusicalScale::Minor(9)), 69.0);
        assert_eq!(quantize_midi_to_scale(66.2, MusicalScale::Minor(9)), 67.0);

        let detected = vec![446.0_f32, 440.0, 434.0, 0.0];
        let guide = vec![440.0_f32, 440.0, 440.0, 440.0];
        let blended = tune_pitch_curve_to_reference(&detected, &guide, 0.5);

        assert_eq!(blended.len(), 4);
        assert!(blended[0] > 440.0 && blended[0] < 446.0);
        assert!((blended[1] - 440.0).abs() < 1e-4);
        assert!(blended[2] < 440.0 && blended[2] > 434.0);
        assert_eq!(blended[3], 0.0);
    }

    #[test]
    fn retune_vocal_mono_shifts_446_toward_440_and_handles_edge_buffers() {
        let sr = 44100.0_f32;
        let len = 22050usize; // 0.5 s
        let sharp_446: Vec<f32> = (0..len)
            .map(|i| 0.6 * (TAU * 446.0 * i as f32 / sr).sin())
            .collect();

        let cfg = TuneConfig {
            scale: MusicalScale::Major(0),
            strength: 1.0,
            min_hz: 70.0,
            max_hz: 1000.0,
            frame_size: 2048,
            hop_size: 512,
        };

        let (retuned, report) = retune_vocal_mono(&sharp_446, sr, &cfg).expect("retune succeeds");
        assert_eq!(retuned.len(), len);
        assert!(report.frames_analyzed > 0);
        assert!(report.voiced_frames > 0);
        assert!(report.mean_correction_cents > 15.0);
        assert!(report.peak_out > 0.1 && report.peak_out <= 1.2);
        assert!(retuned.iter().all(|s| s.is_finite()));

        // Verify middle segment shifted close to A4 (440 Hz).
        let mid_start = len / 2 - 1024;
        let post = detect_pitch_yin(&retuned[mid_start..mid_start + 2048], sr, 70.0, 1000.0);
        assert!(post.voiced);
        assert!(
            (post.freq_hz - 440.0).abs() <= 2.0,
            "expected retuned pitch near 440 Hz, got {} Hz",
            post.freq_hz
        );

        // Empty and short buffers should succeed cleanly with zero NaNs.
        let (empty_out, empty_rep) = retune_vocal_mono(&[], sr, &cfg).expect("empty ok");
        assert!(empty_out.is_empty());
        assert_eq!(empty_rep.frames_analyzed, 0);

        let short = vec![0.25_f32; 100];
        let (short_out, _short_rep) = retune_vocal_mono(&short, sr, &cfg).expect("short ok");
        assert_eq!(short_out.len(), 100);
        assert!(short_out.iter().all(|s| s.is_finite()));

        let tiny = vec![0.1_f32; 12];
        let (tiny_out, tiny_rep) = retune_vocal_mono(&tiny, sr, &cfg).expect("tiny ok");
        assert_eq!(tiny_out.len(), 12);
        assert_eq!(tiny_rep.frames_analyzed, 0);
    }

    #[test]
    fn concert_grand_voice_stealing_and_vocal_tuner_wrapper() {
        let mut synth = ConcertGrandSynth::new(44100.0).expect("valid sample rate");
        for i in 0..24u8 {
            synth.note_on(36 + i * 2, 0.7);
        }
        let mut block = [0.0_f32; 256];
        synth.render_block(&mut block);
        assert!(block.iter().all(|s| s.is_finite() && s.abs() <= 1.0));

        let tuner = VocalPitchTuner::new(TuneConfig::default()).expect("valid config");
        let sr = 44100.0_f32;
        let frame: Vec<f32> = (0..2048)
            .map(|i| 0.5 * (TAU * 330.0 * i as f32 / sr).sin())
            .collect();
        let est = tuner.detect(&frame, sr);
        assert!(est.voiced);
        assert!((est.freq_hz - 330.0).abs() <= 1.5);

        let curve = tuner.tune_to_reference(&[446.0], &[440.0]);
        assert!(curve[0] > 440.0 && curve[0] < 446.0);
        let (out, rep) = tuner.retune(&frame, sr).expect("retune ok");
        assert_eq!(out.len(), frame.len());
        assert!(rep.peak_out > 0.0);
    }

    #[test]
    fn concert_grand_sympathetic_oscillators_respect_nyquist() {
        let hann_dft_mag = |buf: &[f32], sr: f32, target_hz: f32| -> f32 {
            let n = buf.len() as f32;
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            let mut win_sum = 0.0_f64;
            for (i, &s) in buf.iter().enumerate() {
                let w = 0.5 * (1.0 - (TAU * i as f32 / (n - 1.0)).cos());
                let angle = f64::from(TAU * target_hz * i as f32 / sr);
                let ws = f64::from(w * s);
                re += ws * angle.cos();
                im -= ws * angle.sin();
                win_sum += f64::from(w);
            }
            ((re * re + im * im).sqrt() * 2.0 / win_sum.max(1e-9)) as f32
        };

        let sr = 8000.0_f32;
        let idx_84 = (84 - MIDI_MIN) as usize;
        let idx_106 = (106 - MIDI_MIN) as usize;
        let idx_108 = (108 - MIDI_MIN) as usize;

        // Verify per-key Nyquist flags at 8 kHz (limit = 3760 Hz).
        let mut coupled = ConcertGrandSynth::new(sr).expect("valid sample rate");
        assert!(coupled.symp_phase_incs[idx_84] > 0.0 && coupled.symp_oct_enabled[idx_84]);
        assert!(coupled.symp_phase_incs[idx_106] > 0.0 && !coupled.symp_oct_enabled[idx_106]);
        assert_eq!(coupled.symp_phase_incs[idx_108], 0.0);
        assert!(!coupled.symp_oct_enabled[idx_108]);

        // MIDI 84 still couples into MIDI 108 energy when sustained, while audio stays muted.
        coupled.set_sustain_pedal(true);
        coupled.note_on(84, 1.0);
        let mut tmp = [0.0_f32; 256];
        coupled.render_block(&mut tmp);
        coupled.render_block(&mut tmp);
        assert!(coupled.string_activity_88()[idx_108].1 > 0.0);

        let mut muted = ConcertGrandSynth::new(sr).expect("valid sample rate");
        muted.set_sustain_pedal(true);
        muted.sympathetic_energy[idx_108] = 1.0;
        let mut buf = [0.0_f32; 1024];
        muted.render_block(&mut buf);
        assert!(
            buf.iter().all(|&s| s == 0.0),
            "sympathetic MIDI 108 above Nyquist at 8 kHz must stay silent"
        );

        // MIDI 106 keeps its 3729 Hz fundamental while suppressing its aliasing octave (~541 Hz).
        let mut oct_cut = ConcertGrandSynth::new(sr).expect("valid sample rate");
        oct_cut.set_sustain_pedal(true);
        oct_cut.sympathetic_energy[idx_106] = 1.0;
        oct_cut.render_block(&mut buf);
        let f106 = midi_to_hz(106.0);
        let mag_fund_106 = hann_dft_mag(&buf, sr, f106);
        let mag_alias_106 = hann_dft_mag(&buf, sr, sr - 2.0 * f106);
        assert!(
            mag_fund_106 > 0.005,
            "expected audible fundamental for MIDI 106 at 8 kHz, got {mag_fund_106}"
        );
        assert!(
            mag_alias_106 < mag_fund_106 * 1e-3,
            "expected aliased octave suppressed for MIDI 106: alias={mag_alias_106}, fund={mag_fund_106}"
        );

        // MIDI 84 keeps both fundamental (1046.5 Hz) and octave (2093 Hz) active at 8 kHz.
        let mut both_ok = ConcertGrandSynth::new(sr).expect("valid sample rate");
        both_ok.set_sustain_pedal(true);
        both_ok.sympathetic_energy[idx_84] = 1.0;
        both_ok.render_block(&mut buf);
        let f84 = midi_to_hz(84.0);
        let mag_fund_84 = hann_dft_mag(&buf, sr, f84);
        let mag_oct_84 = hann_dft_mag(&buf, sr, 2.0 * f84);
        assert!(
            mag_fund_84 > 0.005 && mag_oct_84 > mag_fund_84 * 0.3,
            "expected both fundamental and octave for MIDI 84 at 8 kHz: fund={mag_fund_84}, oct={mag_oct_84}"
        );

        // At 44.1 kHz, MIDI 108 retains both fundamental and octave oscillators.
        let hi_sr = ConcertGrandSynth::new(44100.0).expect("valid sample rate");
        assert!(hi_sr.symp_phase_incs[idx_108] > 0.0 && hi_sr.symp_oct_enabled[idx_108]);
    }

    #[test]
    fn retune_vocal_mono_bypass_and_active_ola_preserve_boundary_samples() {
        let sr = 44100.0_f32;
        let input = vec![0.25_f32; 4096];

        let bypass_cfg = TuneConfig {
            scale: MusicalScale::Major(0),
            strength: 0.0,
            min_hz: 70.0,
            max_hz: 1000.0,
            frame_size: 2048,
            hop_size: 512,
        };
        let (bypass_out, bypass_rep) =
            retune_vocal_mono(&input, sr, &bypass_cfg).expect("bypass ok");
        assert_eq!(bypass_out, input, "strength=0.0 bypass must preserve input exactly");
        assert_eq!(bypass_rep.mean_correction_cents, 0.0);
        assert_eq!(bypass_rep.peak_out, 0.25);

        let active_cfg = TuneConfig {
            strength: 1.0,
            ..bypass_cfg
        };
        let (active_out, _active_rep) =
            retune_vocal_mono(&input, sr, &active_cfg).expect("active ok");
        assert!(
            (active_out[0] - 0.25).abs() < 1e-5,
            "active OLA must preserve first boundary sample, got {}",
            active_out[0]
        );
        assert!(
            (active_out[active_out.len() - 1] - 0.25).abs() < 1e-5,
            "active OLA must preserve last boundary sample, got {}",
            active_out[active_out.len() - 1]
        );

        // Also confirm a voiced cosine (non-zero at sample 0) keeps its first boundary sample.
        let cos_tone: Vec<f32> = (0..4096)
            .map(|i| 0.5 * (TAU * 440.0 * i as f32 / sr).cos())
            .collect();
        let (cos_out, _cos_rep) =
            retune_vocal_mono(&cos_tone, sr, &active_cfg).expect("voiced active ok");
        assert!(
            cos_out[0].abs() > 0.25,
            "voiced active OLA dropped first sample to {}",
            cos_out[0]
        );
    }
}
