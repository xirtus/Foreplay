// SPDX-License-Identifier: MPL-2.0
//! MetaSounds-Superior Zero-Asset Procedural Soundscape Engine for Fernbank.
//!
//! Synthesizes 100% real-time, zero-allocation 48 kHz stereo PCM with zero external audio
//! assets and zero `unsafe` code:
//! - **Coastal Surf & Swash:** dual-band filtered stereo pink noise modulated by slow ocean
//!   wave-set LFOs (`0.14 Hz` surf roar + `0.28 Hz` receding foam hiss), attenuated by shore
//!   distance and muffled through a deep cascaded low-pass filter when submerged.
//! - **Rain, Wind & Wingsuit Rush:** multi-tap stochastic raindrop impulses, wind-speed
//!   resonant bandpass howl, and high-speed turbulent wingsuit airframe rush with fabric flutter.
//! - **Combat, Weather & Movement One-Shots:** Voyager Carbine supersonic crack + muzzle thump
//!   and delayed metallic bolt click, resonant steel parry clang with harmonic shimmer on perfect
//!   parries, distance-attenuated thunder claps, water splashes, and physically grounded modal
//!   footsteps routed through [`crate::modal_graph::ModalAudioGraph`].

use crate::modal_graph::{AudioMaterialSurface, CollisionAudioEvent, ModalAudioGraph};
use std::f32::consts::TAU;

/// Default studio sample rate in Hz (48 kHz).
pub const DEFAULT_SAMPLE_RATE_HZ: f32 = 48_000.0;

/// Internal chunk size for zero-allocation [`ModalAudioGraph`] rendering.
const MODAL_CHUNK_SIZE: usize = 512;

/// Fixed voice pool capacities (zero heap allocations in steady-state `trigger`/`render_stereo`).
const MAX_VOYAGER_VOICES: usize = 4;
const MAX_PARRY_VOICES: usize = 4;
const MAX_THUNDER_VOICES: usize = 2;
const MAX_SPLASH_VOICES: usize = 4;
const MAX_SLASH_VOICES: usize = 4;
const MAX_LOOT_VOICES: usize = 4;

/// Sanitize a floating-point value, mapping `NaN` / `±Inf` to `fallback`.
#[inline]
fn sanitize_f32(val: f32, fallback: f32) -> f32 {
    if val.is_finite() { val } else { fallback }
}

/// Deterministic XorShift64 PRNG for bit-exact, zero-allocation noise & droplet synthesis.
#[derive(Clone, Copy, Debug)]
struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    const fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    #[inline]
    fn next_unit_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    #[inline]
    fn next_bipolar_f32(&mut self) -> f32 {
        self.next_unit_f32() * 2.0 - 1.0
    }
}

/// Paul Kellet's 7-stage -3 dB/octave pink noise filter (fixed-size, zero allocation).
#[derive(Clone, Copy, Debug, Default)]
struct PinkNoiseFilter {
    b0: f32,
    b1: f32,
    b2: f32,
    b3: f32,
    b4: f32,
    b5: f32,
    b6: f32,
}

impl PinkNoiseFilter {
    #[inline]
    fn process(&mut self, white: f32) -> f32 {
        self.b0 = 0.99886 * self.b0 + white * 0.055_517_9;
        self.b1 = 0.99332 * self.b1 + white * 0.075_075_9;
        self.b2 = 0.96900 * self.b2 + white * 0.153_852;
        self.b3 = 0.86650 * self.b3 + white * 0.310_485_6;
        self.b4 = 0.55000 * self.b4 + white * 0.532_952_2;
        self.b5 = -0.7616 * self.b5 - white * 0.016_898_0;
        let pink =
            self.b0 + self.b1 + self.b2 + self.b3 + self.b4 + self.b5 + self.b6 + white * 0.5362;
        self.b6 = white * 0.115_926;
        pink * 0.14
    }

    fn reset(&mut self) {
        *self = Self::default();
    }
}

/// 1-pole smoothing / low-pass / high-pass helper.
#[derive(Clone, Copy, Debug, Default)]
struct OnePole {
    z1: f32,
}

impl OnePole {
    #[inline]
    fn process_lp(&mut self, x: f32, alpha: f32) -> f32 {
        self.z1 += alpha * (x - self.z1);
        self.z1
    }

    #[inline]
    fn process_hp(&mut self, x: f32, alpha: f32) -> f32 {
        self.z1 += alpha * (x - self.z1);
        x - self.z1
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
    }
}

/// Compute 1-pole filter coefficient `alpha = 1 - exp(-2 * pi * fc / sr)`.
#[inline]
fn one_pole_alpha(cutoff_hz: f32, sample_rate: f32) -> f32 {
    let fc = cutoff_hz.clamp(10.0, sample_rate * 0.45);
    (1.0 - (-TAU * fc / sample_rate).exp()).clamp(0.0001, 0.9999)
}

/// 2-pole State-Variable Filter (Chamberlin / Cytomic-style stable bandpass + lowpass).
#[derive(Clone, Copy, Debug, Default)]
struct SvfFilter {
    ic1eq: f32,
    ic2eq: f32,
    last_fc: f32,
    last_q: f32,
    last_sr: f32,
    k: f32,
    a1: f32,
    a2: f32,
    a3: f32,
}

impl SvfFilter {
    #[inline]
    fn update_coeffs(&mut self, cutoff_hz: f32, q: f32, sample_rate: f32) {
        let fc = cutoff_hz.clamp(20.0, sample_rate * 0.42);
        let q = q.clamp(0.5, 24.0);
        if fc != self.last_fc || q != self.last_q || sample_rate != self.last_sr {
            let g = crate::fast_tan_pi_f32(fc / sample_rate);
            let k = 1.0 / q;
            let a1 = 1.0 / (1.0 + g * (g + k));
            let a2 = g * a1;
            let a3 = g * a2;
            self.last_fc = fc;
            self.last_q = q;
            self.last_sr = sample_rate;
            self.k = k;
            self.a1 = a1;
            self.a2 = a2;
            self.a3 = a3;
        }
    }

    #[inline]
    fn process_cached(&mut self, x: f32) -> (f32, f32, f32) {
        let v3 = x - self.ic2eq;
        let v1 = self.a1 * self.ic1eq + self.a2 * v3;
        let v2 = self.ic2eq + self.a2 * self.ic1eq + self.a3 * v3;
        self.ic1eq = 2.0 * v1 - self.ic1eq;
        self.ic2eq = 2.0 * v2 - self.ic2eq;
        (v2, v1, x - self.k * v1 - v2)
    }

    /// Process one sample and return `(lowpass, bandpass, highpass)`.
    #[inline]
    fn process(&mut self, x: f32, cutoff_hz: f32, q: f32, sample_rate: f32) -> (f32, f32, f32) {
        self.update_coeffs(cutoff_hz, q, sample_rate);
        self.process_cached(x)
    }

    fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }
}

/// Continuous environmental telemetry driving Fernbank's procedural soundscape beds.
#[derive(Clone, Copy, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct SoundscapeEnvState {
    /// Horizontal distance from the listener to the shoreline in meters (`>= 0.0`).
    pub distance_to_shore_m: f32,
    /// Ocean swell / breaking wave intensity (`0.0` calm .. `1.0` heavy surf, up to `2.0` storm).
    pub wave_energy: f32,
    /// Precipitation intensity in `0.0..=1.0`.
    pub rain_intensity: f32,
    /// Ambient meteorological wind speed in meters per second (`0.0..=60.0`).
    pub wind_speed_mps: f32,
    /// Player airspeed relative to the airmass in meters per second (`0.0..=120.0`).
    pub player_airspeed_mps: f32,
    /// Whether the player's wingsuit is deployed (activates turbulent airframe rush + flutter).
    pub wingsuit_active: bool,
    /// Depth below the water surface in meters (`<= 0.0` means above water).
    pub underwater_depth_m: f32,
}

impl Default for SoundscapeEnvState {
    fn default() -> Self {
        Self {
            distance_to_shore_m: 18.0,
            wave_energy: 0.45,
            rain_intensity: 0.0,
            wind_speed_mps: 3.0,
            player_airspeed_mps: 0.0,
            wingsuit_active: false,
            underwater_depth_m: 0.0,
        }
    }
}

impl SoundscapeEnvState {
    /// Silent / dry reference environment (useful for isolating one-shot combat or foley bursts).
    #[must_use]
    pub const fn silent() -> Self {
        Self {
            distance_to_shore_m: 500.0,
            wave_energy: 0.0,
            rain_intensity: 0.0,
            wind_speed_mps: 0.0,
            player_airspeed_mps: 0.0,
            wingsuit_active: false,
            underwater_depth_m: 0.0,
        }
    }

    fn sanitized(self) -> Self {
        Self {
            distance_to_shore_m: sanitize_f32(self.distance_to_shore_m, 18.0).clamp(0.0, 5_000.0),
            wave_energy: sanitize_f32(self.wave_energy, 0.0).clamp(0.0, 2.0),
            rain_intensity: sanitize_f32(self.rain_intensity, 0.0).clamp(0.0, 1.0),
            wind_speed_mps: sanitize_f32(self.wind_speed_mps, 0.0).clamp(0.0, 60.0),
            player_airspeed_mps: sanitize_f32(self.player_airspeed_mps, 0.0).clamp(0.0, 120.0),
            wingsuit_active: self.wingsuit_active,
            underwater_depth_m: sanitize_f32(self.underwater_depth_m, 0.0).clamp(0.0, 200.0),
        }
    }
}

/// Discrete gameplay, combat, weather, and movement events triggered on [`FernbankSoundscapeEngine`].
#[derive(Clone, Copy, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub enum SoundscapeEvent {
    /// Physically coupled modal footstep routed through [`ModalAudioGraph`].
    Footstep {
        surface: AudioMaterialSurface,
        speed_mps: f32,
    },
    /// Voyager Carbine discharge: supersonic crack + muzzle thump + delayed metallic bolt click.
    VoyagerShot { suppressed: bool },
    /// Resonant steel blade parry clang (adds bright stereo harmonic shimmer on `perfect: true`).
    ParryClang { perfect: bool },
    /// Atmospheric thunder clap attenuated and low-pass filtered by distance in meters.
    ThunderClap { distance_m: f32 },
    /// Water impact splash combining modal water resonance, bubble plop, and foam spray.
    WaterSplash { intensity: f32 },
    /// Archetype-tuned weapon discharge (`0` = carbine, `1` = suppressed, `2` = heavy scattergun,
    /// `3+` = pulse/rail).
    WeaponShot { archetype: u8 },
    /// Melee blade slash whoosh + steel edge harmonic scaled by `combo_step` (`0`, `1`, `2+`).
    BladeSlash { combo_step: u8 },
    /// Crystalline coastal 3-note arpeggio chime on loot pickup.
    LootChime,
}

/// Multi-layer Voyager / Fernbank weapon shot voice (zero-allocation fixed struct).
#[derive(Clone, Copy, Debug, Default)]
struct VoyagerShotVoice {
    active: bool,
    suppressed: bool,
    archetype: u8,
    age_samples: u32,
    bolt_delay_samples: u32,
    thump_phase: f32,
    bolt_phase_a: f32,
    bolt_phase_b: f32,
    crack_filter: SvfFilter,
}

impl VoyagerShotVoice {
    fn trigger(&mut self, suppressed: bool, sample_rate: f32) {
        self.trigger_archetype(u8::from(suppressed), sample_rate);
    }

    fn trigger_archetype(&mut self, archetype: u8, sample_rate: f32) {
        self.active = true;
        self.suppressed = archetype == 1;
        self.archetype = archetype;
        self.age_samples = 0;
        let bolt_delay_s = match archetype {
            2 => 0.105,
            3.. => 0.042,
            _ => 0.058,
        };
        self.bolt_delay_samples = (bolt_delay_s * sample_rate) as u32;
        self.thump_phase = 0.0;
        self.bolt_phase_a = 0.0;
        self.bolt_phase_b = 0.0;
        self.crack_filter.reset();
    }

    #[inline]
    fn process(&mut self, noise: f32, sample_rate: f32) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }
        let t = (self.age_samples as f32) / sample_rate;
        let total_dur = match self.archetype {
            1 => 0.16,
            2 => 0.34,
            3.. => 0.22,
            _ => 0.24,
        };
        if t >= total_dur {
            self.active = false;
            return (0.0, 0.0);
        }

        // Archetype 2: Heavy scattergun / shotgun (deep boom + broad blast + heavy pump clack)
        if self.archetype == 2 {
            let crack_env = (-t * 28.0).exp();
            let (_, crack_bp, crack_hp) =
                self.crack_filter.process(noise, 1_850.0, 0.85, sample_rate);
            let crack = (0.72 * crack_bp + 0.28 * crack_hp) * crack_env * 0.88;

            let thump_env = (-t * 11.0).exp();
            let thump_hz = 32.0 + (142.0 - 32.0) * (-t * 26.0).exp();
            self.thump_phase = (self.thump_phase + TAU * thump_hz / sample_rate) % TAU;
            let thump = self.thump_phase.sin() * thump_env * 0.90;

            let mut pump = 0.0;
            if self.age_samples >= self.bolt_delay_samples {
                let bt = ((self.age_samples - self.bolt_delay_samples) as f32) / sample_rate;
                if bt < 0.065 {
                    let c1 = (-bt * 160.0).exp();
                    let c2 = if bt >= 0.022 {
                        (-((bt - 0.022) * 190.0)).exp() * 0.85
                    } else {
                        0.0
                    };
                    self.bolt_phase_a = (self.bolt_phase_a + TAU * 1_850.0 / sample_rate) % TAU;
                    self.bolt_phase_b = (self.bolt_phase_b + TAU * 3_120.0 / sample_rate) % TAU;
                    let metal = 0.50 * self.bolt_phase_a.sin()
                        + 0.35 * self.bolt_phase_b.sin()
                        + 0.20 * noise;
                    pump = metal * (c1 + c2) * 0.32;
                }
            }

            self.age_samples = self.age_samples.saturating_add(1);
            let l = crack * 0.94 + thump + pump * 0.90;
            let r = crack * 1.06 + thump + pump * 1.10;
            return (l, r);
        }

        // Archetype 3+: Pulse / rail discharge (high-frequency plasma chirp + crisp snap)
        if self.archetype >= 3 {
            let snap_env = (-t * 72.0).exp();
            let (_, snap_bp, snap_hp) =
                self.crack_filter.process(noise, 5_100.0, 1.35, sample_rate);
            let snap = (0.45 * snap_bp + 0.55 * snap_hp) * snap_env * 0.64;

            let chirp_env = (-t * 20.0).exp();
            let chirp_hz = 320.0 + (2_800.0 - 320.0) * (-t * 38.0).exp();
            self.thump_phase = (self.thump_phase + TAU * chirp_hz / sample_rate) % TAU;
            self.bolt_phase_a = (self.bolt_phase_a + TAU * (chirp_hz * 1.505) / sample_rate) % TAU;
            let chirp_l =
                (0.72 * self.thump_phase.sin() + 0.28 * self.bolt_phase_a.sin()) * chirp_env * 0.58;
            let chirp_r =
                (0.68 * self.thump_phase.sin() + 0.32 * self.bolt_phase_a.sin()) * chirp_env * 0.58;

            self.age_samples = self.age_samples.saturating_add(1);
            return (snap * 0.95 + chirp_l, snap * 1.05 + chirp_r);
        }

        // Archetypes 0 & 1: Voyager Carbine (bit-exact with VoyagerShot { suppressed })
        // 1. Supersonic transient crack (bright high-energy broadband burst)
        let crack_decay = if self.suppressed { 115.0 } else { 52.0 };
        let crack_env = (-t * crack_decay).exp();
        let crack_fc = if self.suppressed { 2_200.0 } else { 3_600.0 };
        let (_, crack_bp, crack_hp) = self.crack_filter.process(noise, crack_fc, 1.1, sample_rate);
        let crack_gain = if self.suppressed { 0.26 } else { 0.82 };
        let crack = (0.65 * crack_bp + 0.35 * crack_hp) * crack_env * crack_gain;

        // 2. Low-end muzzle thump (rapid downward pitch sweep)
        let thump_decay = if self.suppressed { 36.0 } else { 18.0 };
        let thump_env = (-t * thump_decay).exp();
        let start_hz = if self.suppressed { 125.0 } else { 185.0 };
        let end_hz = if self.suppressed { 54.0 } else { 40.0 };
        let thump_hz = end_hz + (start_hz - end_hz) * (-t * 42.0).exp();
        self.thump_phase = (self.thump_phase + TAU * thump_hz / sample_rate) % TAU;
        let thump_gain = if self.suppressed { 0.22 } else { 0.72 };
        let thump = self.thump_phase.sin() * thump_env * thump_gain;

        // 3. Delayed metallic bolt-carrier double click (~58 ms after firing)
        let mut bolt = 0.0;
        if self.age_samples >= self.bolt_delay_samples {
            let bt = ((self.age_samples - self.bolt_delay_samples) as f32) / sample_rate;
            if bt < 0.045 {
                let click1 = (-bt * 240.0).exp();
                let click2 = if bt >= 0.011 {
                    (-((bt - 0.011) * 280.0)).exp() * 0.75
                } else {
                    0.0
                };
                self.bolt_phase_a = (self.bolt_phase_a + TAU * 2_950.0 / sample_rate) % TAU;
                self.bolt_phase_b = (self.bolt_phase_b + TAU * 4_720.0 / sample_rate) % TAU;
                let metal =
                    0.55 * self.bolt_phase_a.sin() + 0.35 * self.bolt_phase_b.sin() + 0.15 * noise;
                bolt = metal * (click1 + click2) * 0.34;
            }
        }

        self.age_samples = self.age_samples.saturating_add(1);
        // Subtle stereo spread on the crack & bolt reflections
        let l = crack * 0.96 + thump + bolt * 0.92;
        let r = crack * 1.04 + thump + bolt * 1.08;
        (l, r)
    }
}

/// Melee blade slash voice (swept turbulent whoosh + steel edge whistle, zero allocation).
#[derive(Clone, Copy, Debug, Default)]
struct BladeSlashVoice {
    active: bool,
    combo_step: u8,
    age_samples: u32,
    edge_phase: f32,
    sub_phase: f32,
    whoosh_svf: SvfFilter,
}

impl BladeSlashVoice {
    fn trigger(&mut self, combo_step: u8) {
        self.active = true;
        self.combo_step = combo_step % 3;
        self.age_samples = 0;
        self.edge_phase = 0.0;
        self.sub_phase = 0.0;
        self.whoosh_svf.reset();
    }

    #[inline]
    fn process(&mut self, noise: f32, sample_rate: f32) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }
        let t = (self.age_samples as f32) / sample_rate;
        let dur = match self.combo_step {
            2 => 0.26,
            1 => 0.19,
            _ => 0.17,
        };
        if t >= dur {
            self.active = false;
            return (0.0, 0.0);
        }

        let (start_fc, end_fc, edge_hz, decay) = match self.combo_step {
            2 => (2_100.0, 290.0, 2_210.0, 12.5),
            1 => (2_650.0, 480.0, 1_760.0, 17.0),
            _ => (2_250.0, 520.0, 1_480.0, 18.5),
        };
        let env = (1.0 - (-t * 55.0).exp()) * (-t * decay).exp();
        let fc = end_fc + (start_fc - end_fc) * (-t * 14.0).exp();
        let (_, bp, hp) = self.whoosh_svf.process(noise, fc, 2.2, sample_rate);
        let whoosh = (0.78 * bp + 0.22 * hp) * env * 0.72;

        self.edge_phase = (self.edge_phase + TAU * edge_hz / sample_rate) % TAU;
        let edge = self.edge_phase.sin() * (-t * (decay * 1.4)).exp() * 0.18;

        let mut sub = 0.0;
        if self.combo_step == 2 {
            let sub_hz = 55.0 + 75.0 * (-t * 18.0).exp();
            self.sub_phase = (self.sub_phase + TAU * sub_hz / sample_rate) % TAU;
            sub = self.sub_phase.sin() * env * 0.34;
        }

        // Stereo sweep across the arc of the swing
        let sweep = (t / dur).clamp(0.0, 1.0);
        let pan = match self.combo_step {
            1 => 0.80 - 0.60 * sweep,
            _ => 0.20 + 0.60 * sweep,
        };
        let gain_l = (1.0 - pan).sqrt();
        let gain_r = pan.sqrt();
        let sig = whoosh + edge + sub;

        self.age_samples = self.age_samples.saturating_add(1);
        (sig * gain_l, sig * gain_r)
    }
}

/// Crystalline coastal loot pickup chime (3-note ascending arpeggio, zero allocation).
#[derive(Clone, Copy, Debug, Default)]
struct LootChimeVoice {
    active: bool,
    age_samples: u32,
    phases: [f32; 3],
    harmonics: [f32; 3],
}

impl LootChimeVoice {
    const NOTE_FREQS_HZ: [f32; 3] = [587.33, 880.0, 1_174.66];
    const NOTE_STARTS_S: [f32; 3] = [0.0, 0.048, 0.096];
    const NOTE_PAN: [f32; 3] = [0.32, 0.50, 0.68];

    fn trigger(&mut self) {
        self.active = true;
        self.age_samples = 0;
        self.phases = [0.0; 3];
        self.harmonics = [0.0; 3];
    }

    #[inline]
    fn process(&mut self, sample_rate: f32) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }
        let t = (self.age_samples as f32) / sample_rate;
        if t >= 0.58 {
            self.active = false;
            return (0.0, 0.0);
        }

        let mut out_l = 0.0_f32;
        let mut out_r = 0.0_f32;
        for i in 0..3 {
            let start = Self::NOTE_STARTS_S[i];
            if t >= start {
                let nt = t - start;
                let freq = Self::NOTE_FREQS_HZ[i];
                self.phases[i] = (self.phases[i] + TAU * freq / sample_rate) % TAU;
                self.harmonics[i] = (self.harmonics[i] + TAU * (freq * 2.005) / sample_rate) % TAU;
                let env = (1.0 - (-nt * 160.0).exp()) * (-nt * 7.8).exp();
                let tone =
                    (0.76 * self.phases[i].sin() + 0.24 * self.harmonics[i].sin()) * env * 0.28;
                let pan = Self::NOTE_PAN[i];
                out_l += tone * (1.0 - pan).sqrt();
                out_r += tone * pan.sqrt();
            }
        }

        self.age_samples = self.age_samples.saturating_add(1);
        (out_l, out_r)
    }
}

/// Resonant steel parry clang voice with harmonic stereo shimmer on `perfect: true`.
#[derive(Clone, Copy, Debug, Default)]
struct ParryClangVoice {
    active: bool,
    perfect: bool,
    age_samples: u32,
    phases_l: [f32; 6],
    phases_r: [f32; 6],
    shimmer_l: [f32; 3],
    shimmer_r: [f32; 3],
}

impl ParryClangVoice {
    const BASE_FREQS_HZ: [f32; 6] = [685.0, 1_190.0, 1_845.0, 2_670.0, 3_890.0, 5_240.0];
    const BASE_AMPS: [f32; 6] = [0.30, 0.26, 0.22, 0.17, 0.12, 0.09];
    const BASE_DECAYS: [f32; 6] = [4.5, 5.8, 7.2, 9.0, 11.5, 14.5];
    const SHIMMER_FREQS_HZ: [f32; 3] = [2_740.0, 4_110.0, 5_480.0];

    fn trigger(&mut self, perfect: bool) {
        self.active = true;
        self.perfect = perfect;
        self.age_samples = 0;
        self.phases_l = [0.0; 6];
        self.phases_r = [0.0; 6];
        self.shimmer_l = [0.0; 3];
        self.shimmer_r = [0.0; 3];
    }

    #[inline]
    fn process(&mut self, noise: f32, sample_rate: f32) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }
        let t = (self.age_samples as f32) / sample_rate;
        let max_dur = if self.perfect { 0.85 } else { 0.42 };
        if t >= max_dur {
            self.active = false;
            return (0.0, 0.0);
        }

        // Sharp steel-on-steel impact transient (~2 ms)
        let transient = noise * (-t * 480.0).exp() * if self.perfect { 0.48 } else { 0.34 };

        let decay_scale = if self.perfect { 0.55 } else { 1.0 };
        let level_scale = if self.perfect { 1.15 } else { 0.82 };
        let mut sum_l = transient;
        let mut sum_r = transient;

        for i in 0..6 {
            let f_l = Self::BASE_FREQS_HZ[i];
            let f_r = f_l + 1.8 * ((i as f32) + 1.0);
            self.phases_l[i] = (self.phases_l[i] + TAU * f_l / sample_rate) % TAU;
            self.phases_r[i] = (self.phases_r[i] + TAU * f_r / sample_rate) % TAU;
            let env = (-t * Self::BASE_DECAYS[i] * decay_scale).exp() * Self::BASE_AMPS[i];
            sum_l += self.phases_l[i].sin() * env * level_scale;
            sum_r += self.phases_r[i].sin() * env * level_scale;
        }

        // Harmonic stereo shimmer chord exclusively on perfect parries
        if self.perfect {
            let shimmer_env = (1.0 - (-t * 65.0).exp()) * (-t * 2.8).exp();
            for i in 0..3 {
                let f_l = Self::SHIMMER_FREQS_HZ[i];
                let f_r = f_l + 3.5 + (i as f32) * 1.4;
                self.shimmer_l[i] = (self.shimmer_l[i] + TAU * f_l / sample_rate) % TAU;
                self.shimmer_r[i] = (self.shimmer_r[i] + TAU * f_r / sample_rate) % TAU;
                let amp = (0.16 / ((i as f32) * 0.4 + 1.0)) * shimmer_env;
                sum_l += self.shimmer_l[i].sin() * amp;
                sum_r += self.shimmer_r[i].sin() * amp;
            }
        }

        self.age_samples = self.age_samples.saturating_add(1);
        (sum_l, sum_r)
    }
}

/// Atmospheric thunder clap voice with distance-based low-pass and rumble tail.
#[derive(Clone, Copy, Debug, Default)]
struct ThunderVoice {
    active: bool,
    age_samples: u32,
    distance_m: f32,
    lp_l: OnePole,
    lp_r: OnePole,
    rumble_phase: f32,
}

impl ThunderVoice {
    fn trigger(&mut self, distance_m: f32) {
        self.active = true;
        self.age_samples = 0;
        self.distance_m = sanitize_f32(distance_m, 200.0).clamp(5.0, 3_000.0);
        self.lp_l.reset();
        self.lp_r.reset();
        self.rumble_phase = 0.0;
    }

    #[inline]
    fn process(&mut self, noise_l: f32, noise_r: f32, sample_rate: f32) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }
        let t = (self.age_samples as f32) / sample_rate;
        let dur = (1.8 + (self.distance_m / 600.0)).clamp(1.8, 4.0);
        if t >= dur {
            self.active = false;
            return (0.0, 0.0);
        }

        let dist_atten = (1.0 / (1.0 + self.distance_m / 280.0)).clamp(0.12, 1.0);
        let cutoff = (1_400.0 / (1.0 + self.distance_m / 180.0)).clamp(95.0, 1_400.0);
        let alpha = one_pole_alpha(cutoff, sample_rate);

        // Initial crack + rolling sub-bass modulation
        let attack = (1.0 - (-t * 28.0).exp()).clamp(0.0, 1.0);
        let crack = (-t * 5.5).exp() * 0.65;
        let roll_env = (-t * 1.15).exp();
        self.rumble_phase = (self.rumble_phase + TAU * 3.4 / sample_rate) % TAU;
        let mod_roll = 0.65 + 0.35 * self.rumble_phase.sin();
        let env = attack * (crack + roll_env * mod_roll * 0.7) * dist_atten * 0.85;

        let l = self.lp_l.process_lp(noise_l, alpha) * env;
        let r = self.lp_r.process_lp(noise_r, alpha) * env;

        self.age_samples = self.age_samples.saturating_add(1);
        (l, r)
    }
}

/// Water splash voice (rising bubble plop + high-frequency foam spray burst).
#[derive(Clone, Copy, Debug, Default)]
struct SplashVoice {
    active: bool,
    age_samples: u32,
    intensity: f32,
    bubble_phase: f32,
    spray_svf: SvfFilter,
}

impl SplashVoice {
    fn trigger(&mut self, intensity: f32) {
        self.active = true;
        self.age_samples = 0;
        self.intensity = sanitize_f32(intensity, 0.5).clamp(0.05, 1.5);
        self.bubble_phase = 0.0;
        self.spray_svf.reset();
    }

    #[inline]
    fn process(&mut self, noise: f32, sample_rate: f32) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }
        let t = (self.age_samples as f32) / sample_rate;
        if t >= 0.48 {
            self.active = false;
            return (0.0, 0.0);
        }

        // Rising Minnaert bubble plop (220 Hz -> 680 Hz)
        let bubble_hz = 220.0 + 460.0 * (1.0 - (-t * 18.0).exp());
        self.bubble_phase = (self.bubble_phase + TAU * bubble_hz / sample_rate) % TAU;
        let bubble = self.bubble_phase.sin() * (-t * 16.0).exp() * 0.32;

        // Bandpass foam spray burst
        let (_, spray_bp, _) = self.spray_svf.process(noise, 1_900.0, 0.9, sample_rate);
        let spray = spray_bp * (-t * 7.5).exp() * 0.52;

        let out = (bubble + spray) * self.intensity;
        self.age_samples = self.age_samples.saturating_add(1);
        (out * 0.95, out * 1.05)
    }
}

/// Single stochastic raindrop resonator tap.
#[derive(Clone, Copy, Debug, Default)]
struct RaindropTap {
    ph_im: f32,
    ph_re: f32,
    d_sin: f32,
    d_cos: f32,
    coeff_sr: f32,
    env: f32,
    freq_hz: f32,
    pan_l: f32,
    pan_r: f32,
}

impl RaindropTap {
    fn new(freq_hz: f32, pan: f32) -> Self {
        let p = pan.clamp(0.0, 1.0);
        Self {
            ph_im: 0.0,
            ph_re: 1.0,
            d_sin: 0.0,
            d_cos: 1.0,
            coeff_sr: 0.0,
            env: 0.0,
            freq_hz,
            pan_l: (1.0 - p).sqrt(),
            pan_r: p.sqrt(),
        }
    }

    #[inline]
    fn trigger(&mut self, amp: f32, jitter_hz: f32, sample_rate: f32) {
        self.env = (self.env + amp).min(1.0);
        self.freq_hz = (self.freq_hz + jitter_hz).clamp(900.0, 8_500.0);
        let (ds, dc) = (TAU * self.freq_hz / sample_rate).sin_cos();
        self.d_sin = ds;
        self.d_cos = dc;
        self.coeff_sr = sample_rate;
    }

    #[inline]
    fn process_with_decay(&mut self, sample_rate: f32, decay: f32) -> (f32, f32) {
        if self.env <= 1e-5 {
            self.env = 0.0;
            return (0.0, 0.0);
        }
        if self.coeff_sr != sample_rate {
            let (ds, dc) = (TAU * self.freq_hz / sample_rate).sin_cos();
            self.d_sin = ds;
            self.d_cos = dc;
            self.coeff_sr = sample_rate;
        }
        let nim = self.ph_im * self.d_cos + self.ph_re * self.d_sin;
        let nre = self.ph_re * self.d_cos - self.ph_im * self.d_sin;
        self.ph_im = nim;
        self.ph_re = nre;
        let s = nim * self.env;
        self.env *= decay;
        (s * self.pan_l, s * self.pan_r)
    }

    fn reset(&mut self) {
        self.ph_im = 0.0;
        self.ph_re = 1.0;
        self.coeff_sr = 0.0;
        self.env = 0.0;
    }
}

/// Cascaded 2-stage (24 dB/oct) stereo underwater muffling low-pass filter.
#[derive(Clone, Copy, Debug, Default)]
struct UnderwaterFilter {
    l1: OnePole,
    l2: OnePole,
    r1: OnePole,
    r2: OnePole,
}

impl UnderwaterFilter {
    #[inline]
    fn process_with_dry_alpha(
        &mut self,
        l: f32,
        r: f32,
        depth_m: f32,
        sample_rate: f32,
        dry_alpha: f32,
    ) -> (f32, f32) {
        if depth_m <= 1e-4 {
            // Keep filter state softly tracking dry signal so entry is click-free
            let _ = self.l2.process_lp(self.l1.process_lp(l, dry_alpha), dry_alpha);
            let _ = self.r2.process_lp(self.r1.process_lp(r, dry_alpha), dry_alpha);
            return (l, r);
        }
        // Smooth transition from 420 Hz at surface break down to 160 Hz at >= 5 m depth
        let depth_t = (depth_m / 5.0).clamp(0.0, 1.0);
        let cutoff = 420.0 - 260.0 * depth_t;
        let alpha = one_pole_alpha(cutoff, sample_rate);
        let out_l = self.l2.process_lp(self.l1.process_lp(l, alpha), alpha);
        let out_r = self.r2.process_lp(self.r1.process_lp(r, alpha), alpha);
        // Subtle submersion gain attenuation
        let wet_gain = 0.85 - 0.15 * depth_t;
        (out_l * wet_gain, out_r * wet_gain)
    }

    fn reset(&mut self) {
        self.l1.reset();
        self.l2.reset();
        self.r1.reset();
        self.r2.reset();
    }
}

/// Zero-NaN true-peak brickwall soft-knee stereo limiter (`|s| <= 1.0`).
#[derive(Clone, Copy, Debug)]
struct MasterLimiter {
    ceiling: f32,
    envelope: f32,
    attack_coeff: f32,
    release_coeff: f32,
}

impl MasterLimiter {
    fn new(sample_rate: f32, ceiling: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        Self {
            ceiling: sanitize_f32(ceiling, 0.98).clamp(0.1, 1.0),
            envelope: 0.0,
            attack_coeff: (-1.0 / (0.0004 * sr)).exp(),
            release_coeff: (-1.0 / (0.055 * sr)).exp(),
        }
    }

    #[inline]
    fn process(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let l = sanitize_f32(in_l, 0.0);
        let r = sanitize_f32(in_r, 0.0);
        let peak = l.abs().max(r.abs());
        if peak > self.envelope {
            self.envelope = self.attack_coeff * self.envelope + (1.0 - self.attack_coeff) * peak;
        } else {
            self.envelope = self.release_coeff * self.envelope + (1.0 - self.release_coeff) * peak;
        }
        let gain = if self.envelope > self.ceiling && self.envelope > 1e-6 {
            self.ceiling / self.envelope
        } else {
            1.0
        };
        let ceil = self.ceiling;
        let out_l = crate::fast_tanh_f32((l * gain) / ceil) * ceil;
        let out_r = crate::fast_tanh_f32((r * gain) / ceil) * ceil;
        (
            sanitize_f32(out_l, 0.0).clamp(-1.0, 1.0),
            sanitize_f32(out_r, 0.0).clamp(-1.0, 1.0),
        )
    }

    fn reset(&mut self) {
        self.envelope = 0.0;
    }
}

/// Zero-asset, zero-allocation 48 kHz stereo procedural soundscape engine for Fernbank.
#[derive(Clone, Debug)]
pub struct FernbankSoundscapeEngine {
    sample_rate: f32,
    env: SoundscapeEnvState,

    // Smoothed environmental control parameters (click-free modulation)
    smooth_surf_gain: f32,
    smooth_rain: f32,
    smooth_wind_mps: f32,
    smooth_airspeed_mps: f32,
    smooth_wingsuit_mix: f32,
    smooth_underwater_depth: f32,

    // Deterministic stereo PRNGs & pink noise generators
    rng_l: DeterministicRng,
    rng_r: DeterministicRng,
    rng_fx: DeterministicRng,
    pink_l: PinkNoiseFilter,
    pink_r: PinkNoiseFilter,

    // Coastal surf & swash dual-band filters and wave-set LFO phases
    surf_lfo_roar: f32,
    surf_lfo_foam: f32,
    surf_roar_lp_l: OnePole,
    surf_roar_lp_r: OnePole,
    surf_foam_hp_l: OnePole,
    surf_foam_hp_r: OnePole,

    // Rain mist + 4 multi-tap droplet streams
    rain_mist_hp_l: OnePole,
    rain_mist_hp_r: OnePole,
    rain_taps: [RaindropTap; 4],

    // Ambient wind resonant bandpass howl + gust LFO
    wind_gust_phase: f32,
    wind_svf_l: SvfFilter,
    wind_svf_r: SvfFilter,

    // Wingsuit turbulent airframe rush + fabric flutter LFO
    wingsuit_flutter_phase: f32,
    wingsuit_svf_l: SvfFilter,
    wingsuit_svf_r: SvfFilter,
    wingsuit_rumble_lp_l: OnePole,
    wingsuit_rumble_lp_r: OnePole,

    // Fixed-capacity one-shot voice pools (zero heap allocation)
    voyager_voices: [VoyagerShotVoice; MAX_VOYAGER_VOICES],
    voyager_cursor: usize,
    parry_voices: [ParryClangVoice; MAX_PARRY_VOICES],
    parry_cursor: usize,
    thunder_voices: [ThunderVoice; MAX_THUNDER_VOICES],
    thunder_cursor: usize,
    splash_voices: [SplashVoice; MAX_SPLASH_VOICES],
    splash_cursor: usize,
    slash_voices: [BladeSlashVoice; MAX_SLASH_VOICES],
    slash_cursor: usize,
    loot_voices: [LootChimeVoice; MAX_LOOT_VOICES],
    loot_cursor: usize,

    // Embedded physical modal audio graph for footsteps & material impacts
    modal_graph: ModalAudioGraph,
    modal_buf_l: Vec<f32>,
    modal_buf_r: Vec<f32>,
    footstep_parity: bool,

    // Master underwater muffling filter & brickwall limiter
    underwater_filter: UnderwaterFilter,
    limiter: MasterLimiter,
}

impl Default for FernbankSoundscapeEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl FernbankSoundscapeEngine {
    /// Construct a 48 kHz stereo [`FernbankSoundscapeEngine`] with all DSP state and
    /// [`ModalAudioGraph`] scratch buffers pre-allocated upfront.
    #[must_use]
    pub fn new() -> Self {
        Self::with_sample_rate(DEFAULT_SAMPLE_RATE_HZ)
    }

    /// Construct a [`FernbankSoundscapeEngine`] at a custom sample rate (`8_000..=192_000` Hz).
    #[must_use]
    pub fn with_sample_rate(sample_rate_hz: f32) -> Self {
        let sr = sanitize_f32(sample_rate_hz, DEFAULT_SAMPLE_RATE_HZ).clamp(8_000.0, 192_000.0);
        let env = SoundscapeEnvState::default();
        let modal_graph = ModalAudioGraph::default_collision_graph(sr, MODAL_CHUNK_SIZE)
            .expect("built-in 5-node collision DAG is acyclic and always compiles");

        let mut engine = Self {
            sample_rate: sr,
            env,
            smooth_surf_gain: Self::compute_surf_gain(&env),
            smooth_rain: env.rain_intensity,
            smooth_wind_mps: env.wind_speed_mps,
            smooth_airspeed_mps: env.player_airspeed_mps,
            smooth_wingsuit_mix: if env.wingsuit_active { 1.0 } else { 0.0 },
            smooth_underwater_depth: env.underwater_depth_m,
            rng_l: DeterministicRng::new(0x4645_524E_4241_4E4B),
            rng_r: DeterministicRng::new(0x534F_554E_4453_4350),
            rng_fx: DeterministicRng::new(0x564F_5941_4745_5231),
            pink_l: PinkNoiseFilter::default(),
            pink_r: PinkNoiseFilter::default(),
            surf_lfo_roar: 0.0,
            surf_lfo_foam: 1.15,
            surf_roar_lp_l: OnePole::default(),
            surf_roar_lp_r: OnePole::default(),
            surf_foam_hp_l: OnePole::default(),
            surf_foam_hp_r: OnePole::default(),
            rain_mist_hp_l: OnePole::default(),
            rain_mist_hp_r: OnePole::default(),
            rain_taps: [
                RaindropTap::new(1_850.0, 0.20),
                RaindropTap::new(3_120.0, 0.42),
                RaindropTap::new(4_680.0, 0.64),
                RaindropTap::new(6_340.0, 0.84),
            ],
            wind_gust_phase: 0.0,
            wind_svf_l: SvfFilter::default(),
            wind_svf_r: SvfFilter::default(),
            wingsuit_flutter_phase: 0.0,
            wingsuit_svf_l: SvfFilter::default(),
            wingsuit_svf_r: SvfFilter::default(),
            wingsuit_rumble_lp_l: OnePole::default(),
            wingsuit_rumble_lp_r: OnePole::default(),
            voyager_voices: [VoyagerShotVoice::default(); MAX_VOYAGER_VOICES],
            voyager_cursor: 0,
            parry_voices: [ParryClangVoice::default(); MAX_PARRY_VOICES],
            parry_cursor: 0,
            thunder_voices: [ThunderVoice::default(); MAX_THUNDER_VOICES],
            thunder_cursor: 0,
            splash_voices: [SplashVoice::default(); MAX_SPLASH_VOICES],
            splash_cursor: 0,
            slash_voices: [BladeSlashVoice::default(); MAX_SLASH_VOICES],
            slash_cursor: 0,
            loot_voices: [LootChimeVoice::default(); MAX_LOOT_VOICES],
            loot_cursor: 0,
            modal_graph,
            modal_buf_l: vec![0.0; MODAL_CHUNK_SIZE],
            modal_buf_r: vec![0.0; MODAL_CHUNK_SIZE],
            footstep_parity: false,
            underwater_filter: UnderwaterFilter::default(),
            limiter: MasterLimiter::new(sr, 0.98),
        };
        engine.set_env(env);
        engine
    }

    /// Configured output sample rate in Hz.
    #[must_use]
    pub const fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Read the current sanitized environmental state.
    #[must_use]
    pub const fn env(&self) -> SoundscapeEnvState {
        self.env
    }

    /// Update continuous environmental parameters (sanitized against `NaN`/`±Inf`).
    pub fn set_env(&mut self, env: SoundscapeEnvState) {
        self.env = env.sanitized();
    }

    /// Snap parameter smoothers immediately to the current [`SoundscapeEnvState`] (useful
    /// on scene teleports or deterministic test setup without waiting for slew convergence).
    pub fn snap_env_smoothers(&mut self) {
        self.smooth_surf_gain = Self::compute_surf_gain(&self.env);
        self.smooth_rain = self.env.rain_intensity;
        self.smooth_wind_mps = self.env.wind_speed_mps;
        self.smooth_airspeed_mps = self.env.player_airspeed_mps;
        self.smooth_wingsuit_mix = if self.env.wingsuit_active { 1.0 } else { 0.0 };
        self.smooth_underwater_depth = self.env.underwater_depth_m;
    }

    /// Trigger a discrete gameplay, combat, weather, or movement soundscape event.
    ///
    /// Performs **zero heap allocations**.
    pub fn trigger(&mut self, event: SoundscapeEvent) {
        match event {
            SoundscapeEvent::Footstep { surface, speed_mps } => {
                let speed = sanitize_f32(speed_mps, 3.0).clamp(0.1, 25.0);
                let impulse = (4.5 + speed * 2.4).clamp(4.5, 48.0);
                let x_pan = if self.footstep_parity { 0.18 } else { -0.18 };
                self.footstep_parity = !self.footstep_parity;
                let collision = CollisionAudioEvent {
                    surface_a: surface,
                    surface_b: surface,
                    impulse_ns: impulse,
                    slide_speed_mps: 0.0,
                    world_pos: [x_pan, -0.85, -0.45],
                    occlusion_factor: 0.0,
                };
                self.modal_graph.dispatch_collision(&collision);
            }
            SoundscapeEvent::VoyagerShot { suppressed } => {
                let slot = self.voyager_cursor;
                self.voyager_cursor = (self.voyager_cursor + 1) % MAX_VOYAGER_VOICES;
                self.voyager_voices[slot].trigger(suppressed, self.sample_rate);
            }
            SoundscapeEvent::ParryClang { perfect } => {
                let slot = self.parry_cursor;
                self.parry_cursor = (self.parry_cursor + 1) % MAX_PARRY_VOICES;
                self.parry_voices[slot].trigger(perfect);

                // Couple metallic strike into the physical modal resonator bank
                let collision = CollisionAudioEvent {
                    surface_a: AudioMaterialSurface::Steel,
                    surface_b: AudioMaterialSurface::Steel,
                    impulse_ns: if perfect { 42.0 } else { 24.0 },
                    slide_speed_mps: 0.0,
                    world_pos: [0.0, 0.0, -0.75],
                    occlusion_factor: 0.0,
                };
                self.modal_graph.dispatch_collision(&collision);
            }
            SoundscapeEvent::ThunderClap { distance_m } => {
                let slot = self.thunder_cursor;
                self.thunder_cursor = (self.thunder_cursor + 1) % MAX_THUNDER_VOICES;
                self.thunder_voices[slot].trigger(distance_m);
            }
            SoundscapeEvent::WaterSplash { intensity } => {
                let clamped = sanitize_f32(intensity, 0.5).clamp(0.05, 1.5);
                let slot = self.splash_cursor;
                self.splash_cursor = (self.splash_cursor + 1) % MAX_SPLASH_VOICES;
                self.splash_voices[slot].trigger(clamped);

                let collision = CollisionAudioEvent {
                    surface_a: AudioMaterialSurface::WaterSplash,
                    surface_b: AudioMaterialSurface::WaterSplash,
                    impulse_ns: 12.0 + clamped * 22.0,
                    slide_speed_mps: 0.0,
                    world_pos: [0.0, -0.4, -0.8],
                    occlusion_factor: 0.0,
                };
                self.modal_graph.dispatch_collision(&collision);
            }
            SoundscapeEvent::WeaponShot { archetype } => {
                let slot = self.voyager_cursor;
                self.voyager_cursor = (self.voyager_cursor + 1) % MAX_VOYAGER_VOICES;
                self.voyager_voices[slot].trigger_archetype(archetype, self.sample_rate);
            }
            SoundscapeEvent::BladeSlash { combo_step } => {
                let slot = self.slash_cursor;
                self.slash_cursor = (self.slash_cursor + 1) % MAX_SLASH_VOICES;
                self.slash_voices[slot].trigger(combo_step);
            }
            SoundscapeEvent::LootChime => {
                let slot = self.loot_cursor;
                self.loot_cursor = (self.loot_cursor + 1) % MAX_LOOT_VOICES;
                self.loot_voices[slot].trigger();
            }
        }
    }

    /// Synthesize a stereo PCM audio block in-place with **zero steady-state heap allocations**.
    ///
    /// Supports arbitrary slice lengths by chunking [`ModalAudioGraph`] execution into
    /// pre-allocated 512-frame scratch buffers. All output samples are guaranteed finite and
    /// bounded within `[-1.0, 1.0]`.
    pub fn render_stereo(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        let len = out_left.len().min(out_right.len());
        if out_left.len() > len {
            out_left[len..].fill(0.0);
        }
        if out_right.len() > len {
            out_right[len..].fill(0.0);
        }
        if len == 0 {
            return;
        }

        let sr = self.sample_rate;
        let dt = 1.0 / sr;
        let slew = (1.0 - (-1.0 / (0.020 * sr)).exp()).clamp(0.0005, 0.25);

        let target_surf_gain = Self::compute_surf_gain(&self.env);
        let target_rain = self.env.rain_intensity;
        let target_wind = self.env.wind_speed_mps;
        let target_airspeed = self.env.player_airspeed_mps;
        let target_wingsuit_mix = if self.env.wingsuit_active { 1.0 } else { 0.0 };
        let target_underwater = self.env.underwater_depth_m;

        let roar_alpha = one_pole_alpha(320.0, sr);
        let foam_alpha = one_pole_alpha(2_100.0, sr);
        let rain_mist_alpha = one_pole_alpha(3_400.0, sr);
        let wingsuit_rumble_alpha = one_pole_alpha(145.0, sr);
        let dry_uw_alpha = one_pole_alpha(18_000.0, sr);
        let drop_decay = (-1.0 / (0.004 * sr)).exp();

        // Unit-phasor LFOs replace 6 per-sample sin() + 4 % TAU operations.
        let (roar_ds, roar_dc) = (TAU * 0.14 * dt).sin_cos();
        let (mut roar_im, mut roar_re) = self.surf_lfo_roar.sin_cos();
        let (foam_ds, foam_dc) = (TAU * 0.28 * dt).sin_cos();
        let (mut foam_im, mut foam_re) = self.surf_lfo_foam.sin_cos();
        let (wind_ds, wind_dc) = (TAU * 0.19 * dt).sin_cos();
        let (mut wind_im, mut wind_re) = self.wind_gust_phase.sin_cos();
        let (wing_ds, wing_dc) = (TAU * 7.8 * dt).sin_cos();
        let (mut wing_im, mut wing_re) = self.wingsuit_flutter_phase.sin_cos();
        let (roar_off_s, roar_off_c) = 0.35_f32.sin_cos();
        let (foam_off_s, foam_off_c) = 0.45_f32.sin_cos();

        // Cache exp()-based wind/air norms while smoothers are settled.
        let mut last_wind_mps = f32::NAN;
        let mut cached_wind_norm = 0.0_f32;
        let mut last_airspeed_mps = f32::NAN;
        let mut cached_air_norm = 0.0_f32;

        let mut has_active_voices = self.voyager_voices.iter().any(|v| v.active)
            || self.parry_voices.iter().any(|v| v.active)
            || self.thunder_voices.iter().any(|v| v.active)
            || self.splash_voices.iter().any(|v| v.active)
            || self.slash_voices.iter().any(|v| v.active)
            || self.loot_voices.iter().any(|v| v.active);
        let mut smoothers_settled = (target_surf_gain - self.smooth_surf_gain).abs() <= 1e-6
            && (target_rain - self.smooth_rain).abs() <= 1e-6
            && (target_wind - self.smooth_wind_mps).abs() <= 1e-6
            && (target_airspeed - self.smooth_airspeed_mps).abs() <= 1e-6
            && (target_wingsuit_mix - self.smooth_wingsuit_mix).abs() <= 1e-6
            && (target_underwater - self.smooth_underwater_depth).abs() <= 1e-6;
        if smoothers_settled {
            self.smooth_surf_gain = target_surf_gain;
            self.smooth_rain = target_rain;
            self.smooth_wind_mps = target_wind;
            self.smooth_airspeed_mps = target_airspeed;
            self.smooth_wingsuit_mix = target_wingsuit_mix;
            self.smooth_underwater_depth = target_underwater;
        }
        let mut ctrl_countdown = 0u32;
        let mut cached_wind_gain_base = 0.0_f32;
        let mut cached_rush_gain = 0.0_f32;
        let mut offset = 0;
        while offset < len {
            let chunk = (len - offset).min(MODAL_CHUNK_SIZE);

            // Render physical modal voices (footsteps, steel parry body, water splash body)
            // directly into our pre-allocated scratch buffers — zero heap allocations.
            let _ = self.modal_graph.process_block(
                &mut self.modal_buf_l[..chunk],
                &mut self.modal_buf_r[..chunk],
            );

            for i in 0..chunk {
                if !smoothers_settled {
                    self.smooth_surf_gain += slew * (target_surf_gain - self.smooth_surf_gain);
                    self.smooth_rain += slew * (target_rain - self.smooth_rain);
                    self.smooth_wind_mps += slew * (target_wind - self.smooth_wind_mps);
                    self.smooth_airspeed_mps += slew * (target_airspeed - self.smooth_airspeed_mps);
                    self.smooth_wingsuit_mix +=
                        slew * (target_wingsuit_mix - self.smooth_wingsuit_mix);
                    self.smooth_underwater_depth +=
                        slew * (target_underwater - self.smooth_underwater_depth);
                    if (target_surf_gain - self.smooth_surf_gain).abs() <= 1e-6
                        && (target_rain - self.smooth_rain).abs() <= 1e-6
                        && (target_wind - self.smooth_wind_mps).abs() <= 1e-6
                        && (target_airspeed - self.smooth_airspeed_mps).abs() <= 1e-6
                        && (target_wingsuit_mix - self.smooth_wingsuit_mix).abs() <= 1e-6
                        && (target_underwater - self.smooth_underwater_depth).abs() <= 1e-6
                    {
                        self.smooth_surf_gain = target_surf_gain;
                        self.smooth_rain = target_rain;
                        self.smooth_wind_mps = target_wind;
                        self.smooth_airspeed_mps = target_airspeed;
                        self.smooth_wingsuit_mix = target_wingsuit_mix;
                        self.smooth_underwater_depth = target_underwater;
                        smoothers_settled = true;
                    }
                }

                let white_l = self.rng_l.next_bipolar_f32();
                let white_r = self.rng_r.next_bipolar_f32();
                let pink_l = self.pink_l.process(white_l);
                let pink_r = self.pink_r.process(white_r);

                let mut mix_l = self.modal_buf_l[i] * 0.72;
                let mut mix_r = self.modal_buf_r[i] * 0.72;

                // Advance all 4 LFO phasors branch-free.
                let n_roar_im = roar_im * roar_dc + roar_re * roar_ds;
                let n_roar_re = roar_re * roar_dc - roar_im * roar_ds;
                roar_im = n_roar_im;
                roar_re = n_roar_re;
                let n_foam_im = foam_im * foam_dc + foam_re * foam_ds;
                let n_foam_re = foam_re * foam_dc - foam_im * foam_ds;
                foam_im = n_foam_im;
                foam_re = n_foam_re;
                let n_wind_im = wind_im * wind_dc + wind_re * wind_ds;
                let n_wind_re = wind_re * wind_dc - wind_im * wind_ds;
                wind_im = n_wind_im;
                wind_re = n_wind_re;
                let n_wing_im = wing_im * wing_dc + wing_re * wing_ds;
                let n_wing_re = wing_re * wing_dc - wing_im * wing_ds;
                wing_im = n_wing_im;
                wing_re = n_wing_re;

                let refresh_ctrl = ctrl_countdown == 0;
                ctrl_countdown = if refresh_ctrl { 31 } else { ctrl_countdown - 1 };

                // --- 1. Coastal Surf & Swash Synthesizer ---
                // 0.14 Hz ocean wave-set surf roar + 0.28 Hz high-frequency receding foam hiss
                if self.smooth_surf_gain > 1e-5 {
                    let roar_s_r = roar_im * roar_off_c + roar_re * roar_off_s;
                    let foam_s_r = foam_im * foam_off_c + foam_re * foam_off_s;
                    let roar_mod_l = 0.675 + 0.325 * roar_im;
                    let roar_mod_r = 0.675 + 0.325 * roar_s_r;
                    let foam_mod_l = 0.625 + 0.375 * foam_im;
                    let foam_mod_r = 0.625 + 0.375 * foam_s_r;

                    let roar_l = self.surf_roar_lp_l.process_lp(pink_l, roar_alpha) * roar_mod_l;
                    let roar_r = self.surf_roar_lp_r.process_lp(pink_r, roar_alpha) * roar_mod_r;
                    let foam_l = self.surf_foam_hp_l.process_hp(pink_l, foam_alpha) * foam_mod_l;
                    let foam_r = self.surf_foam_hp_r.process_hp(pink_r, foam_alpha) * foam_mod_r;

                    mix_l += (roar_l * 0.72 + foam_l * 0.34) * self.smooth_surf_gain;
                    mix_r += (roar_r * 0.72 + foam_r * 0.34) * self.smooth_surf_gain;
                }

                // --- 2. Rain Multi-Tap Droplets & Mist Bed ---
                if self.smooth_rain > 1e-4 {
                    let mist_l = self.rain_mist_hp_l.process_hp(pink_l, rain_mist_alpha);
                    let mist_r = self.rain_mist_hp_r.process_hp(pink_r, rain_mist_alpha);
                    let mist_gain = self.smooth_rain * 0.26;
                    mix_l += mist_l * mist_gain;
                    mix_r += mist_r * mist_gain;

                    // Per-sample trigger probability per tap scales with rain intensity
                    let drop_prob = (self.smooth_rain * 110.0 * dt).min(0.08);
                    for tap in &mut self.rain_taps {
                        if self.rng_fx.next_unit_f32() < drop_prob {
                            let amp =
                                (0.06 + 0.14 * self.rng_fx.next_unit_f32()) * self.smooth_rain;
                            let jitter = self.rng_fx.next_bipolar_f32() * 140.0;
                            tap.trigger(amp, jitter, sr);
                        }
                        let (dl, dr) = tap.process_with_decay(sr, drop_decay);
                        mix_l += dl;
                        mix_r += dr;
                    }
                }

                // --- 3. Ambient Wind Resonant Bandpass Howl ---
                // Update slow SVF filter coefficients every 32 samples (~0.67 ms at 48 kHz).
                if self.smooth_wind_mps > 0.05 {
                    if refresh_ctrl {
                        if self.smooth_wind_mps != last_wind_mps {
                            last_wind_mps = self.smooth_wind_mps;
                            cached_wind_norm = 1.0 - (-self.smooth_wind_mps / 18.0).exp();
                        }
                        let fc_l = 210.0 + self.smooth_wind_mps * 22.0 + 45.0 * wind_im;
                        let q = 2.6 + cached_wind_norm * 3.8;
                        self.wind_svf_l.update_coeffs(fc_l, q, sr);
                        self.wind_svf_r.update_coeffs(fc_l * 1.07, q, sr);
                        cached_wind_gain_base = cached_wind_norm * 0.38;
                    }
                    let gust = 0.72 + 0.28 * wind_im;
                    let (_, bp_l, _) = self.wind_svf_l.process_cached(pink_l);
                    let (_, bp_r, _) = self.wind_svf_r.process_cached(pink_r);
                    let wind_gain = cached_wind_gain_base * gust;
                    mix_l += bp_l * wind_gain;
                    mix_r += bp_r * wind_gain;
                }

                // --- 4. Wingsuit & High-Airspeed Turbulent Airframe Rush ---
                if self.smooth_airspeed_mps > 0.1 {
                    if refresh_ctrl {
                        if self.smooth_airspeed_mps != last_airspeed_mps {
                            last_airspeed_mps = self.smooth_airspeed_mps;
                            cached_air_norm = 1.0 - (-self.smooth_airspeed_mps / 42.0).exp();
                        }
                        let rush_fc = 420.0 + self.smooth_airspeed_mps * 24.0;
                        self.wingsuit_svf_l.update_coeffs(rush_fc, 0.85, sr);
                        self.wingsuit_svf_r.update_coeffs(rush_fc * 1.05, 0.85, sr);
                        let mode_scale = 0.24 + 0.76 * self.smooth_wingsuit_mix;
                        cached_rush_gain = cached_air_norm * mode_scale * 0.68;
                    }
                    let flutter = 1.0 + 0.22 * self.smooth_wingsuit_mix * wing_im;
                    let exc_l = 0.65 * pink_l + 0.35 * white_l;
                    let exc_r = 0.65 * pink_r + 0.35 * white_r;
                    let (_, rush_l, _) = self.wingsuit_svf_l.process_cached(exc_l);
                    let (_, rush_r, _) = self.wingsuit_svf_r.process_cached(exc_r);
                    let rumble_l = self
                        .wingsuit_rumble_lp_l
                        .process_lp(pink_l, wingsuit_rumble_alpha);
                    let rumble_r = self
                        .wingsuit_rumble_lp_r
                        .process_lp(pink_r, wingsuit_rumble_alpha);

                    mix_l += (rush_l * flutter + rumble_l * 0.55 * self.smooth_wingsuit_mix)
                        * cached_rush_gain;
                    mix_r += (rush_r * flutter + rumble_r * 0.55 * self.smooth_wingsuit_mix)
                        * cached_rush_gain;
                }

                // --- 5. Fixed-Pool Combat, Weather & Splash One-Shots ---
                if has_active_voices {
                    let white_fx = self.rng_fx.next_bipolar_f32();
                    let mut still_active = false;
                    for voice in &mut self.voyager_voices {
                        if voice.active {
                            let (vl, vr) = voice.process(white_fx, sr);
                            mix_l += vl;
                            mix_r += vr;
                            still_active |= voice.active;
                        }
                    }
                    for voice in &mut self.parry_voices {
                        if voice.active {
                            let (vl, vr) = voice.process(white_fx, sr);
                            mix_l += vl;
                            mix_r += vr;
                            still_active |= voice.active;
                        }
                    }
                    for voice in &mut self.thunder_voices {
                        if voice.active {
                            let (vl, vr) = voice.process(pink_l, pink_r, sr);
                            mix_l += vl;
                            mix_r += vr;
                            still_active |= voice.active;
                        }
                    }
                    for voice in &mut self.splash_voices {
                        if voice.active {
                            let (vl, vr) = voice.process(white_fx, sr);
                            mix_l += vl;
                            mix_r += vr;
                            still_active |= voice.active;
                        }
                    }
                    for voice in &mut self.slash_voices {
                        if voice.active {
                            let (vl, vr) = voice.process(white_fx, sr);
                            mix_l += vl;
                            mix_r += vr;
                            still_active |= voice.active;
                        }
                    }
                    for voice in &mut self.loot_voices {
                        if voice.active {
                            let (vl, vr) = voice.process(sr);
                            mix_l += vl;
                            mix_r += vr;
                            still_active |= voice.active;
                        }
                    }
                    has_active_voices = still_active;
                }

                // --- 6. Underwater Cascaded 24 dB/oct Low-Pass Muffling ---
                let (uw_l, uw_r) = self.underwater_filter.process_with_dry_alpha(
                    mix_l,
                    mix_r,
                    self.smooth_underwater_depth,
                    sr,
                    dry_uw_alpha,
                );

                // --- 7. Master Zero-NaN Brickwall Limiter (|s| <= 1.0) ---
                let (lim_l, lim_r) = self.limiter.process(uw_l, uw_r);
                out_left[offset + i] = lim_l;
                out_right[offset + i] = lim_r;
            }

            offset += chunk;
        }

        // Write normalized LFO phases back so subsequent blocks start unit-accurate.
        self.surf_lfo_roar = roar_im.atan2(roar_re).rem_euclid(TAU);
        self.surf_lfo_foam = foam_im.atan2(foam_re).rem_euclid(TAU);
        self.wind_gust_phase = wind_im.atan2(wind_re).rem_euclid(TAU);
        self.wingsuit_flutter_phase = wing_im.atan2(wing_re).rem_euclid(TAU);
    }

    /// Reset all procedural oscillators, filters, PRNGs, voice pools, and the modal graph.
    pub fn reset(&mut self) {
        self.rng_l = DeterministicRng::new(0x4645_524E_4241_4E4B);
        self.rng_r = DeterministicRng::new(0x534F_554E_4453_4350);
        self.rng_fx = DeterministicRng::new(0x564F_5941_4745_5231);
        self.pink_l.reset();
        self.pink_r.reset();
        self.surf_lfo_roar = 0.0;
        self.surf_lfo_foam = 1.15;
        self.surf_roar_lp_l.reset();
        self.surf_roar_lp_r.reset();
        self.surf_foam_hp_l.reset();
        self.surf_foam_hp_r.reset();
        self.rain_mist_hp_l.reset();
        self.rain_mist_hp_r.reset();
        for tap in &mut self.rain_taps {
            tap.reset();
        }
        self.wind_gust_phase = 0.0;
        self.wind_svf_l.reset();
        self.wind_svf_r.reset();
        self.wingsuit_flutter_phase = 0.0;
        self.wingsuit_svf_l.reset();
        self.wingsuit_svf_r.reset();
        self.wingsuit_rumble_lp_l.reset();
        self.wingsuit_rumble_lp_r.reset();
        self.voyager_voices = [VoyagerShotVoice::default(); MAX_VOYAGER_VOICES];
        self.voyager_cursor = 0;
        self.parry_voices = [ParryClangVoice::default(); MAX_PARRY_VOICES];
        self.parry_cursor = 0;
        self.thunder_voices = [ThunderVoice::default(); MAX_THUNDER_VOICES];
        self.thunder_cursor = 0;
        self.splash_voices = [SplashVoice::default(); MAX_SPLASH_VOICES];
        self.splash_cursor = 0;
        self.slash_voices = [BladeSlashVoice::default(); MAX_SLASH_VOICES];
        self.slash_cursor = 0;
        self.loot_voices = [LootChimeVoice::default(); MAX_LOOT_VOICES];
        self.loot_cursor = 0;
        self.modal_graph.reset();
        self.modal_buf_l.fill(0.0);
        self.modal_buf_r.fill(0.0);
        self.footstep_parity = false;
        self.underwater_filter.reset();
        self.limiter.reset();
        self.snap_env_smoothers();
    }

    #[inline]
    fn compute_surf_gain(env: &SoundscapeEnvState) -> f32 {
        let atten = (-env.distance_to_shore_m / 45.0).exp();
        (env.wave_energy * 0.58 * atten).clamp(0.0, 1.2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        (sum_sq / (samples.len() as f64)).sqrt() as f32
    }

    /// Compute power in `[low_hz, high_hz]` and overall Hann-windowed spectral centroid via DFT.
    fn band_energy_and_centroid(
        samples: &[f32],
        sample_rate: f32,
        low_hz: f32,
        high_hz: f32,
    ) -> (f64, f32) {
        let n = samples.len();
        let half = n / 2;
        let two_pi_over_n = std::f64::consts::TAU / (n as f64);

        let windowed: Vec<f64> = samples
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let w = 0.5 * (1.0 - (two_pi_over_n * (i as f64)).cos());
                f64::from(s) * w
            })
            .collect();

        let mut band_power = 0.0_f64;
        let mut weighted_sum = 0.0_f64;
        let mut total_power = 0.0_f64;

        for k in (1..half).step_by(2) {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            let w = two_pi_over_n * (k as f64);
            for (i, &s) in windowed.iter().enumerate() {
                let ang = w * (i as f64);
                re += s * ang.cos();
                im -= s * ang.sin();
            }
            let power = re * re + im * im;
            let freq = (k as f64) * f64::from(sample_rate) / (n as f64);
            if freq >= f64::from(low_hz) && freq <= f64::from(high_hz) {
                band_power += power;
            }
            weighted_sum += freq * power;
            total_power += power;
        }

        let centroid = if total_power <= 1e-18 {
            0.0
        } else {
            (weighted_sum / total_power) as f32
        };
        (band_power, centroid)
    }

    #[test]
    fn zero_nan_bounded_stereo_output_across_all_states() {
        let mut engine = FernbankSoundscapeEngine::new();
        let states = [
            SoundscapeEnvState::default(),
            SoundscapeEnvState::silent(),
            SoundscapeEnvState {
                distance_to_shore_m: 0.0,
                wave_energy: 2.0,
                rain_intensity: 1.0,
                wind_speed_mps: 60.0,
                player_airspeed_mps: 110.0,
                wingsuit_active: true,
                underwater_depth_m: 0.0,
            },
            SoundscapeEnvState {
                distance_to_shore_m: 5.0,
                wave_energy: 1.5,
                rain_intensity: 0.8,
                wind_speed_mps: 25.0,
                player_airspeed_mps: 12.0,
                wingsuit_active: false,
                underwater_depth_m: 8.0,
            },
            // Adversarial NaN / Inf / negative inputs must sanitize cleanly.
            SoundscapeEnvState {
                distance_to_shore_m: f32::NAN,
                wave_energy: f32::INFINITY,
                rain_intensity: f32::NEG_INFINITY,
                wind_speed_mps: f32::NAN,
                player_airspeed_mps: f32::INFINITY,
                wingsuit_active: true,
                underwater_depth_m: -5.0,
            },
        ];

        let mut left = vec![0.0_f32; 512];
        let mut right = vec![0.0_f32; 512];

        for (idx, state) in states.iter().enumerate() {
            engine.set_env(*state);
            engine.trigger(SoundscapeEvent::Footstep {
                surface: AudioMaterialSurface::ALL[idx % AudioMaterialSurface::ALL.len()],
                speed_mps: 6.0,
            });
            engine.trigger(SoundscapeEvent::VoyagerShot {
                suppressed: idx % 2 == 1,
            });
            engine.trigger(SoundscapeEvent::ParryClang {
                perfect: idx % 2 == 0,
            });
            engine.trigger(SoundscapeEvent::ThunderClap {
                distance_m: 50.0 + (idx as f32) * 120.0,
            });
            engine.trigger(SoundscapeEvent::WaterSplash { intensity: 1.2 });

            for _ in 0..4 {
                engine.render_stereo(&mut left, &mut right);
                for (&l, &r) in left.iter().zip(right.iter()) {
                    assert!(
                        l.is_finite() && l.abs() <= 1.0,
                        "state {idx}: invalid L sample {l}"
                    );
                    assert!(
                        r.is_finite() && r.abs() <= 1.0,
                        "state {idx}: invalid R sample {r}"
                    );
                }
            }
        }
    }

    #[test]
    fn underwater_low_pass_muffling_reduces_high_frequency_energy() {
        let render_env = |underwater_depth_m: f32| -> Vec<f32> {
            let mut engine = FernbankSoundscapeEngine::new();
            engine.set_env(SoundscapeEnvState {
                distance_to_shore_m: 4.0,
                wave_energy: 1.0,
                rain_intensity: 0.9,
                wind_speed_mps: 18.0,
                player_airspeed_mps: 0.0,
                wingsuit_active: false,
                underwater_depth_m,
            });
            engine.snap_env_smoothers();

            let mut l = vec![0.0_f32; 512];
            let mut r = vec![0.0_f32; 512];
            // Warm up filters
            for _ in 0..4 {
                engine.render_stereo(&mut l, &mut r);
            }
            let mut mono = Vec::with_capacity(2048);
            for _ in 0..4 {
                engine.render_stereo(&mut l, &mut r);
                for i in 0..512 {
                    mono.push(0.5 * (l[i] + r[i]));
                }
            }
            mono
        };

        let surface = render_env(0.0);
        let submerged = render_env(4.0);

        let (hf_surface, centroid_surface) =
            band_energy_and_centroid(&surface, DEFAULT_SAMPLE_RATE_HZ, 1_200.0, 12_000.0);
        let (hf_submerged, centroid_submerged) =
            band_energy_and_centroid(&submerged, DEFAULT_SAMPLE_RATE_HZ, 1_200.0, 12_000.0);

        assert!(
            hf_surface > 1e-3,
            "surface high-frequency energy unexpectedly low: {hf_surface}"
        );
        assert!(
            hf_submerged < hf_surface * 0.12,
            "underwater LPF must strongly muffle HF energy: surface={hf_surface:.3}, submerged={hf_submerged:.3}"
        );
        assert!(
            centroid_submerged < centroid_surface * 0.45,
            "underwater spectral centroid must drop sharply: surface={centroid_surface:.1} Hz, submerged={centroid_submerged:.1} Hz"
        );
    }

    #[test]
    fn wingsuit_high_airspeed_raises_wind_rush_rms_monotonically() {
        let measure_rms = |airspeed_mps: f32, wingsuit_active: bool| -> f32 {
            let mut engine = FernbankSoundscapeEngine::new();
            let mut env = SoundscapeEnvState::silent();
            env.player_airspeed_mps = airspeed_mps;
            env.wingsuit_active = wingsuit_active;
            engine.set_env(env);
            engine.snap_env_smoothers();

            let mut l = vec![0.0_f32; 512];
            let mut r = vec![0.0_f32; 512];
            for _ in 0..2 {
                engine.render_stereo(&mut l, &mut r);
            }
            let mut buf = Vec::with_capacity(4096);
            for _ in 0..8 {
                engine.render_stereo(&mut l, &mut r);
                buf.extend_from_slice(&l);
            }
            rms(&buf)
        };

        let speeds = [0.0_f32, 15.0, 35.0, 60.0, 90.0];
        let mut prev = -1.0_f32;
        for &spd in &speeds {
            let r = measure_rms(spd, true);
            assert!(
                r > prev,
                "wingsuit wind-rush RMS must increase monotonically: speed={spd} m/s gave {r}, prev={prev}"
            );
            prev = r;
        }

        let rms_freefall = measure_rms(50.0, false);
        let rms_wingsuit = measure_rms(50.0, true);
        assert!(
            rms_wingsuit > rms_freefall * 2.0,
            "deployed wingsuit should amplify turbulent airframe rush: wingsuit={rms_wingsuit}, freefall={rms_freefall}"
        );
    }

    #[test]
    fn voyager_carbine_shot_and_perfect_parry_produce_distinct_spectral_bursts() {
        let render_event = |event: SoundscapeEvent, blocks: usize| -> Vec<f32> {
            let mut engine = FernbankSoundscapeEngine::new();
            engine.set_env(SoundscapeEnvState::silent());
            engine.snap_env_smoothers();
            engine.trigger(event);

            let mut l = vec![0.0_f32; 512];
            let mut r = vec![0.0_f32; 512];
            let mut mono = Vec::with_capacity(blocks * 512);
            for _ in 0..blocks {
                engine.render_stereo(&mut l, &mut r);
                for i in 0..512 {
                    mono.push(0.5 * (l[i] + r[i]));
                }
            }
            mono
        };

        // 8 blocks = 4096 samples (~85 ms) captures shot crack + thump + 58 ms bolt click
        let shot_loud = render_event(SoundscapeEvent::VoyagerShot { suppressed: false }, 8);
        let shot_supp = render_event(SoundscapeEvent::VoyagerShot { suppressed: true }, 8);
        let parry_norm = render_event(SoundscapeEvent::ParryClang { perfect: false }, 16);
        let parry_perf = render_event(SoundscapeEvent::ParryClang { perfect: true }, 16);

        let rms_loud = rms(&shot_loud[..1024]);
        let rms_supp = rms(&shot_supp[..1024]);
        assert!(
            rms_loud > rms_supp * 1.8 && rms_supp > 0.01,
            "unsuppressed shot should be louder than suppressed: loud={rms_loud}, supp={rms_supp}"
        );

        // Verify delayed metallic bolt click around 58 ms (sample 2784..3500)
        let bolt_window_rms = rms(&shot_supp[2750..3400]);
        let pre_bolt_rms = rms(&shot_supp[2100..2600]);
        assert!(
            bolt_window_rms > pre_bolt_rms * 1.5,
            "delayed bolt click should stand out after suppressed decay: bolt={bolt_window_rms}, pre={pre_bolt_rms}"
        );

        // Compare Voyager shot (sub-bass thump + broadband crack) vs perfect steel parry (high-Q metallic shimmer)
        let (shot_low_e, shot_centroid) =
            band_energy_and_centroid(&shot_loud[..2048], DEFAULT_SAMPLE_RATE_HZ, 30.0, 260.0);
        let (parry_low_e, parry_centroid) =
            band_energy_and_centroid(&parry_perf[..2048], DEFAULT_SAMPLE_RATE_HZ, 30.0, 260.0);
        assert!(
            shot_low_e > parry_low_e * 3.0,
            "Voyager shot must carry stronger low-end muzzle thump: shot={shot_low_e:.2}, parry={parry_low_e:.2}"
        );
        assert!(
            parry_centroid > shot_centroid + 350.0,
            "perfect steel parry should have brighter metallic centroid than Voyager shot: parry={parry_centroid:.1} Hz, shot={shot_centroid:.1} Hz"
        );

        // Perfect parry should sustain longer and carry stronger high-frequency shimmer than normal parry
        let tail_norm = rms(&parry_norm[4096..8192]);
        let tail_perf = rms(&parry_perf[4096..8192]);
        assert!(
            tail_perf > tail_norm * 1.6,
            "perfect parry harmonic shimmer must ring longer than normal parry: perf={tail_perf}, norm={tail_norm}"
        );
    }

    #[test]
    fn coastal_surf_attenuates_with_distance_and_modal_footsteps_differ_by_surface() {
        let measure_surf = |distance_to_shore_m: f32| -> f32 {
            let mut engine = FernbankSoundscapeEngine::new();
            let mut env = SoundscapeEnvState::silent();
            env.distance_to_shore_m = distance_to_shore_m;
            env.wave_energy = 1.0;
            engine.set_env(env);
            engine.snap_env_smoothers();

            let mut l = vec![0.0_f32; 512];
            let mut r = vec![0.0_f32; 512];
            let mut buf = Vec::with_capacity(4096);
            for _ in 0..8 {
                engine.render_stereo(&mut l, &mut r);
                buf.extend_from_slice(&l);
            }
            rms(&buf)
        };

        let near = measure_surf(2.0);
        let mid = measure_surf(40.0);
        let far = measure_surf(160.0);
        assert!(
            near > mid * 1.8 && mid > far * 3.0,
            "surf must attenuate smoothly with shore distance: near={near}, mid={mid}, far={far}"
        );

        let footstep_centroid = |surface: AudioMaterialSurface| -> f32 {
            let mut engine = FernbankSoundscapeEngine::new();
            engine.set_env(SoundscapeEnvState::silent());
            engine.snap_env_smoothers();
            engine.trigger(SoundscapeEvent::Footstep {
                surface,
                speed_mps: 5.5,
            });
            let mut l = vec![0.0_f32; 512];
            let mut r = vec![0.0_f32; 512];
            let mut mono = Vec::with_capacity(2048);
            for _ in 0..4 {
                engine.render_stereo(&mut l, &mut r);
                for i in 0..512 {
                    mono.push(0.5 * (l[i] + r[i]));
                }
            }
            band_energy_and_centroid(&mono, DEFAULT_SAMPLE_RATE_HZ, 50.0, 12_000.0).1
        };

        let wood_c = footstep_centroid(AudioMaterialSurface::Wood);
        let steel_c = footstep_centroid(AudioMaterialSurface::Steel);
        let glass_c = footstep_centroid(AudioMaterialSurface::Glass);
        assert!(
            wood_c < steel_c && steel_c < glass_c,
            "modal footsteps must preserve material spectral ordering: wood={wood_c:.1}, steel={steel_c:.1}, glass={glass_c:.1}"
        );
    }

    #[test]
    fn zero_allocation_steady_state_render_stereo() {
        let mut engine = FernbankSoundscapeEngine::new();

        // Snapshot internal buffer addresses & capacities before steady-state loop.
        let ptr_l_before = engine.modal_buf_l.as_ptr();
        let cap_l_before = engine.modal_buf_l.capacity();
        let ptr_r_before = engine.modal_buf_r.as_ptr();
        let cap_r_before = engine.modal_buf_r.capacity();
        let modal_nodes_before = engine.modal_graph.node_count();
        let modal_cap_before = engine.modal_graph.max_block_size();

        // Pre-allocate caller stereo buffers across multiple sizes (including > 512 chunk size).
        let mut buf_l = vec![0.0_f32; 2048];
        let mut buf_r = vec![0.0_f32; 2048];
        let block_sizes = [64_usize, 256, 512, 1024, 2048];

        for iter in 0..120 {
            let n = block_sizes[iter % block_sizes.len()];
            engine.set_env(SoundscapeEnvState {
                distance_to_shore_m: (iter as f32) * 0.5,
                wave_energy: 0.8,
                rain_intensity: 0.6,
                wind_speed_mps: 14.0,
                player_airspeed_mps: 45.0,
                wingsuit_active: iter % 2 == 0,
                underwater_depth_m: if iter % 5 == 0 { 2.0 } else { 0.0 },
            });
            if iter % 3 == 0 {
                engine.trigger(SoundscapeEvent::Footstep {
                    surface: AudioMaterialSurface::Stone,
                    speed_mps: 4.5,
                });
                engine.trigger(SoundscapeEvent::VoyagerShot { suppressed: false });
                engine.trigger(SoundscapeEvent::ParryClang { perfect: true });
                engine.trigger(SoundscapeEvent::ThunderClap { distance_m: 150.0 });
                engine.trigger(SoundscapeEvent::WaterSplash { intensity: 0.9 });
                engine.trigger(SoundscapeEvent::WeaponShot {
                    archetype: (iter % 4) as u8,
                });
                engine.trigger(SoundscapeEvent::BladeSlash {
                    combo_step: (iter % 3) as u8,
                });
                engine.trigger(SoundscapeEvent::LootChime);
            }

            engine.render_stereo(&mut buf_l[..n], &mut buf_r[..n]);
            for i in 0..n {
                assert!(buf_l[i].is_finite() && buf_l[i].abs() <= 1.0);
                assert!(buf_r[i].is_finite() && buf_r[i].abs() <= 1.0);
            }
        }

        // Verify zero buffer reallocations or graph growth occurred during steady-state rendering.
        assert_eq!(engine.modal_buf_l.as_ptr(), ptr_l_before);
        assert_eq!(engine.modal_buf_l.capacity(), cap_l_before);
        assert_eq!(engine.modal_buf_r.as_ptr(), ptr_r_before);
        assert_eq!(engine.modal_buf_r.capacity(), cap_r_before);
        assert_eq!(engine.modal_graph.node_count(), modal_nodes_before);
        assert_eq!(engine.modal_graph.max_block_size(), modal_cap_before);
    }

    #[test]
    fn deterministic_bit_exact_pcm() {
        let run_session = || -> (Vec<u32>, Vec<u32>) {
            let mut engine = FernbankSoundscapeEngine::new();
            engine.set_env(SoundscapeEnvState {
                distance_to_shore_m: 12.0,
                wave_energy: 0.85,
                rain_intensity: 0.65,
                wind_speed_mps: 16.0,
                player_airspeed_mps: 48.0,
                wingsuit_active: true,
                underwater_depth_m: 0.0,
            });

            let mut l = vec![0.0_f32; 256];
            let mut r = vec![0.0_f32; 256];
            let mut bits_l = Vec::with_capacity(2048);
            let mut bits_r = Vec::with_capacity(2048);

            let events = [
                SoundscapeEvent::Footstep {
                    surface: AudioMaterialSurface::WetAsphalt,
                    speed_mps: 6.2,
                },
                SoundscapeEvent::VoyagerShot { suppressed: false },
                SoundscapeEvent::ParryClang { perfect: true },
                SoundscapeEvent::ThunderClap { distance_m: 180.0 },
                SoundscapeEvent::WaterSplash { intensity: 0.85 },
            ];

            for (step, &ev) in events.iter().enumerate() {
                if step == 3 {
                    let mut env = engine.env();
                    env.underwater_depth_m = 2.5;
                    engine.set_env(env);
                }
                engine.trigger(ev);
                for _ in 0..2 {
                    engine.render_stereo(&mut l, &mut r);
                    bits_l.extend(l.iter().map(|s| s.to_bits()));
                    bits_r.extend(r.iter().map(|s| s.to_bits()));
                }
            }
            (bits_l, bits_r)
        };

        let (a_l, a_r) = run_session();
        let (b_l, b_r) = run_session();
        assert_eq!(a_l, b_l, "left channel PCM must be bit-exact across runs");
        assert_eq!(a_r, b_r, "right channel PCM must be bit-exact across runs");
    }

    #[test]
    fn weapon_archetypes_blade_slashes_and_loot_chime_synthesize_bounded_stereo_energy() {
        let measure = |event: SoundscapeEvent, frames: usize| -> (f32, f32) {
            let mut engine = FernbankSoundscapeEngine::new();
            engine.set_env(SoundscapeEnvState::silent());
            engine.snap_env_smoothers();
            engine.trigger(event);

            let mut l = vec![0.0_f32; frames];
            let mut r = vec![0.0_f32; frames];
            engine.render_stereo(&mut l, &mut r);

            let mut peak = 0.0_f32;
            for (&sl, &sr) in l.iter().zip(r.iter()) {
                assert!(sl.is_finite() && (-1.0..=1.0).contains(&sl));
                assert!(sr.is_finite() && (-1.0..=1.0).contains(&sr));
                peak = peak.max(sl.abs()).max(sr.abs());
            }
            (peak, rms(&l).max(rms(&r)))
        };

        for archetype in 0..=3 {
            let (peak, energy) = measure(SoundscapeEvent::WeaponShot { archetype }, 4096);
            assert!(
                peak > 0.08 && energy > 0.01,
                "WeaponShot archetype={archetype} should produce bounded non-zero PCM: peak={peak}, rms={energy}"
            );
        }

        for combo_step in 0..=2 {
            let (peak, energy) = measure(SoundscapeEvent::BladeSlash { combo_step }, 4096);
            assert!(
                peak > 0.05 && energy > 0.008,
                "BladeSlash combo_step={combo_step} should produce bounded non-zero PCM: peak={peak}, rms={energy}"
            );
        }

        let (loot_peak, loot_rms) = measure(SoundscapeEvent::LootChime, 8192);
        assert!(
            loot_peak > 0.10 && loot_rms > 0.02,
            "LootChime should produce bounded non-zero PCM: peak={loot_peak}, rms={loot_rms}"
        );
    }
}
