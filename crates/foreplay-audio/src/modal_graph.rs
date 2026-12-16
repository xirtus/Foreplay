// SPDX-License-Identifier: MPL-2.0
//! MetaSounds-Superior Physical-Modal Audio-Node DAG Coupled to Collision Impulses.
//!
//! Clean-room Rust DSP graph wrapping [`crate::physical_metasound::ModalResonatorBank`]
//! and [`crate::physical_metasound::AcousticOcclusionFilter`] as composable audio nodes:
//! - Directed Acyclic Graph (DAG) with strict cycle rejection and deterministic topological
//!   compilation into a flat linear execution plan.
//! - Zero steady-state heap allocations in [`ModalAudioGraph::process_block`] at 48 kHz.
//! - Physically grounded surface materials ([`AudioMaterialSurface`]) coupled to rigid-body
//!   [`CollisionAudioEvent`] impulses, continuous contact scrape/roll synthesis, UTD-style
//!   low-pass occlusion, 3D stereo panning with fractional-delay Doppler shift, and a
//!   zero-NaN brickwall [`AudioNodeKind::MasterLimiter`].

use crate::physical_metasound::{
    AcousticOcclusionFilter, AcousticOcclusionState, ModalModeSpec, ModalResonatorBank,
    SurfaceMaterialModalPreset, MODAL_MODE_COUNT,
};
use crate::spatial3d::AudioListener3D;
use bevy_math::Vec3;
use std::f32::consts::{FRAC_PI_4, TAU};

/// Default audio graph sample rate in Hz (48 kHz studio standard).
pub const DEFAULT_SAMPLE_RATE_HZ: f32 = 48_000.0;

/// Default maximum audio block size in frames for pre-allocated node scratch buffers.
pub const DEFAULT_MAX_BLOCK_SIZE: usize = 512;

/// Speed of sound in dry air at 20 °C (m/s) used for Doppler pitch shifting.
const SPEED_OF_SOUND_MPS: f32 = 343.0;

/// Fixed power-of-two delay line capacity (frames) for [`AudioNodeKind::StereoPannerDoppler`].
const DOPPLER_DELAY_CAPACITY: usize = 4096;
const DOPPLER_DELAY_MASK: usize = DOPPLER_DELAY_CAPACITY - 1;

/// Sanitize a floating-point value, mapping `NaN` / `±Inf` to `fallback`.
#[inline]
fn sanitize_f32(val: f32, fallback: f32) -> f32 {
    if val.is_finite() {
        val
    } else {
        fallback
    }
}

/// Deterministic XorShift64 PRNG for zero-allocation, bit-exact continuous scrape excitation.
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
        // 24-bit uniform mantissa in [0.0, 1.0)
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    #[inline]
    fn next_bipolar_f32(&mut self) -> f32 {
        self.next_unit_f32() * 2.0 - 1.0
    }
}

/// Stable identifier for a node inside a [`ModalAudioGraph`].
#[derive(
    Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, serde::Serialize, serde::Deserialize,
)]
pub struct AudioNodeId(pub usize);

/// Errors returned while mutating, compiling, or executing a [`ModalAudioGraph`].
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error)]
pub enum ModalGraphError {
    #[error("audio node {0:?} does not exist in graph")]
    NodeNotFound(AudioNodeId),
    #[error("self-loop on audio node {0:?} is not permitted in a DAG")]
    SelfLoop(AudioNodeId),
    #[error("connecting {from:?} -> {to:?} would introduce a cycle in the audio DAG")]
    CycleDetected { from: AudioNodeId, to: AudioNodeId },
    #[error("audio graph has uncompiled topology changes; call compile() before process_block()")]
    GraphNotCompiled,
    #[error("requested block size {requested} exceeds pre-allocated capacity {capacity}")]
    BlockSizeExceeded { requested: usize, capacity: usize },
    #[error("stereo output buffer length mismatch: left={left}, right={right}")]
    ChannelLengthMismatch { left: usize, right: usize },
}

/// Physical acoustic surface materials with calibrated modal frequency ratios,
/// quality factors ($Q$), and contact-roll micro-asperity roughness.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, serde::Serialize, serde::Deserialize)]
pub enum AudioMaterialSurface {
    Wood,
    Stone,
    Steel,
    Glass,
    WaterSplash,
    WetAsphalt,
    Foliage,
}

impl AudioMaterialSurface {
    /// All seven physical acoustic material surfaces.
    pub const ALL: [Self; 7] = [
        Self::Wood,
        Self::Stone,
        Self::Steel,
        Self::Glass,
        Self::WaterSplash,
        Self::WetAsphalt,
        Self::Foliage,
    ];

    /// Fundamental modal resonance frequency in Hz at unit object size.
    #[must_use]
    pub const fn base_frequency_hz(self) -> f32 {
        match self {
            Self::Stone => 115.0,
            Self::WetAsphalt => 135.0,
            Self::Wood => 165.0,
            Self::Foliage => 260.0,
            Self::Steel => 420.0,
            Self::WaterSplash => 740.0,
            Self::Glass => 1120.0,
        }
    }

    /// Impact hardness in `0.0..=1.0` controlling transient pulse sharpness.
    #[must_use]
    pub const fn hardness(self) -> f32 {
        match self {
            Self::Foliage => 0.14,
            Self::WaterSplash => 0.22,
            Self::WetAsphalt => 0.36,
            Self::Wood => 0.45,
            Self::Stone => 0.58,
            Self::Steel => 0.95,
            Self::Glass => 0.98,
        }
    }

    /// Surface micro-asperity roughness in `0.0..=1.0` driving continuous contact scrape/roll.
    #[must_use]
    pub const fn contact_roll_roughness(self) -> f32 {
        match self {
            Self::Glass => 0.08,
            Self::Steel => 0.16,
            Self::WaterSplash => 0.24,
            Self::Wood => 0.48,
            Self::Foliage => 0.62,
            Self::WetAsphalt => 0.74,
            Self::Stone => 0.86,
        }
    }

    /// Map this surface onto the closest underlying [`SurfaceMaterialModalPreset`] in
    /// [`crate::physical_metasound`].
    #[must_use]
    pub const fn modal_preset(self) -> SurfaceMaterialModalPreset {
        match self {
            Self::Wood => SurfaceMaterialModalPreset::HollowWood,
            Self::Stone | Self::WetAsphalt => SurfaceMaterialModalPreset::WetConcrete,
            Self::Steel => SurfaceMaterialModalPreset::TemperedSteel,
            Self::Glass => SurfaceMaterialModalPreset::ShatteredGlass,
            Self::WaterSplash => SurfaceMaterialModalPreset::CeramicTile,
            Self::Foliage => SurfaceMaterialModalPreset::CarbonFiberBoard,
        }
    }

    /// Default size-scale calibration factor passed to [`ModalResonatorBank`] so every
    /// [`AudioMaterialSurface`] sits at its calibrated [`Self::base_frequency_hz`].
    #[must_use]
    pub const fn preset_size_scale(self) -> f32 {
        match self {
            Self::Wood | Self::Steel | Self::Glass => 1.0,
            Self::Stone => 0.96,
            Self::WetAsphalt => 0.82,
            Self::WaterSplash => 0.92,
            Self::Foliage => 1.12,
        }
    }

    /// Physically grounded modal partial ratios, quality factors ($Q$), and amplitudes.
    #[must_use]
    pub const fn modal_modes(self) -> [ModalModeSpec; MODAL_MODE_COUNT] {
        match self {
            Self::Wood => SurfaceMaterialModalPreset::HollowWood.modes(),
            Self::Stone => SurfaceMaterialModalPreset::WetConcrete.modes(),
            Self::Steel => SurfaceMaterialModalPreset::TemperedSteel.modes(),
            Self::Glass => SurfaceMaterialModalPreset::ShatteredGlass.modes(),
            Self::WaterSplash => [
                ModalModeSpec { freq_ratio: 1.00, quality_factor: 18.0, amplitude: 0.46 },
                ModalModeSpec { freq_ratio: 1.38, quality_factor: 16.0, amplitude: 0.38 },
                ModalModeSpec { freq_ratio: 1.94, quality_factor: 14.0, amplitude: 0.30 },
                ModalModeSpec { freq_ratio: 2.62, quality_factor: 12.0, amplitude: 0.22 },
                ModalModeSpec { freq_ratio: 3.45, quality_factor: 10.5, amplitude: 0.16 },
                ModalModeSpec { freq_ratio: 4.30, quality_factor: 9.0, amplitude: 0.11 },
                ModalModeSpec { freq_ratio: 5.55, quality_factor: 7.5, amplitude: 0.08 },
                ModalModeSpec { freq_ratio: 7.10, quality_factor: 6.5, amplitude: 0.05 },
            ],
            Self::WetAsphalt => [
                ModalModeSpec { freq_ratio: 1.00, quality_factor: 7.0, amplitude: 0.50 },
                ModalModeSpec { freq_ratio: 1.48, quality_factor: 6.2, amplitude: 0.35 },
                ModalModeSpec { freq_ratio: 2.12, quality_factor: 5.6, amplitude: 0.24 },
                ModalModeSpec { freq_ratio: 2.95, quality_factor: 5.0, amplitude: 0.17 },
                ModalModeSpec { freq_ratio: 4.05, quality_factor: 4.5, amplitude: 0.12 },
                ModalModeSpec { freq_ratio: 5.35, quality_factor: 4.0, amplitude: 0.08 },
                ModalModeSpec { freq_ratio: 7.20, quality_factor: 3.6, amplitude: 0.05 },
                ModalModeSpec { freq_ratio: 9.40, quality_factor: 3.2, amplitude: 0.03 },
            ],
            Self::Foliage => [
                ModalModeSpec { freq_ratio: 1.00, quality_factor: 4.5, amplitude: 0.44 },
                ModalModeSpec { freq_ratio: 1.63, quality_factor: 4.0, amplitude: 0.36 },
                ModalModeSpec { freq_ratio: 2.48, quality_factor: 3.6, amplitude: 0.28 },
                ModalModeSpec { freq_ratio: 3.71, quality_factor: 3.3, amplitude: 0.22 },
                ModalModeSpec { freq_ratio: 5.15, quality_factor: 3.0, amplitude: 0.16 },
                ModalModeSpec { freq_ratio: 6.80, quality_factor: 2.8, amplitude: 0.12 },
                ModalModeSpec { freq_ratio: 8.95, quality_factor: 2.5, amplitude: 0.08 },
                ModalModeSpec { freq_ratio: 11.40, quality_factor: 2.2, amplitude: 0.05 },
            ],
        }
    }

    /// Combined surface contact roughness in `0.05..=1.0` for a pair of contacting materials.
    #[must_use]
    pub fn combined_roughness(self, other: Self) -> f32 {
        (0.5 * (self.contact_roll_roughness() + other.contact_roll_roughness())).clamp(0.05, 1.0)
    }
}

/// Rigid-body physics collision and continuous contact telemetry routed into [`ModalAudioGraph`].
#[derive(Clone, Copy, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct CollisionAudioEvent {
    pub surface_a: AudioMaterialSurface,
    pub surface_b: AudioMaterialSurface,
    /// Normal collision impulse magnitude in Newton-seconds (`N·s`).
    pub impulse_ns: f32,
    /// Tangential sliding or rolling speed in meters per second (`m/s`).
    pub slide_speed_mps: f32,
    /// World-space contact position `[x, y, z]` in meters.
    pub world_pos: [f32; 3],
    /// Geometric acoustic occlusion factor in `0.0..=1.0` (`0.0` = unobstructed).
    pub occlusion_factor: f32,
}

impl CollisionAudioEvent {
    /// Convert `impulse_ns` into a bounded normalized strike velocity in `0.0..=1.0`.
    #[must_use]
    pub fn normalized_strike_velocity(&self) -> f32 {
        let imp = sanitize_f32(self.impulse_ns, 0.0).max(0.0);
        if imp <= 1e-6 {
            0.0
        } else {
            (1.0 - (-imp / 18.0).exp()).clamp(0.0, 1.0)
        }
    }

    /// World position as a [`Vec3`].
    #[must_use]
    pub fn world_pos_vec3(&self) -> Vec3 {
        Vec3::new(
            sanitize_f32(self.world_pos[0], 0.0),
            sanitize_f32(self.world_pos[1], 0.0),
            sanitize_f32(self.world_pos[2], 0.0),
        )
    }
}

/// Node roles composable inside a [`ModalAudioGraph`] DAG.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, serde::Serialize, serde::Deserialize)]
pub enum AudioNodeKind {
    /// Dual-body physical modal impact voice wrapping [`ModalResonatorBank`].
    ModalImpactVoice,
    /// Continuous tangential friction / rolling roughness resonator.
    ContinuousScrapeNode,
    /// Geometric acoustic occlusion low-pass filter wrapping [`AcousticOcclusionFilter`].
    LowPassOcclusionFilter,
    /// 3D equal-power stereo panner with distance attenuation and fractional-delay Doppler.
    StereoPannerDoppler,
    /// Zero-NaN true-peak brickwall soft-knee master limiter.
    MasterLimiter,
}

/// Dual-body modal impact voice wrapping two [`ModalResonatorBank`] instances.
#[derive(Clone, Debug)]
struct ModalImpactVoiceState {
    bank_a: ModalResonatorBank,
    bank_b: ModalResonatorBank,
    surface_a: AudioMaterialSurface,
    surface_b: AudioMaterialSurface,
}

impl ModalImpactVoiceState {
    fn new(sample_rate: f32) -> Self {
        Self {
            bank_a: ModalResonatorBank::new(sample_rate, AudioMaterialSurface::Wood.modal_preset()),
            bank_b: ModalResonatorBank::new(sample_rate, AudioMaterialSurface::Stone.modal_preset()),
            surface_a: AudioMaterialSurface::Wood,
            surface_b: AudioMaterialSurface::Stone,
        }
    }

    fn trigger(
        &mut self,
        surface_a: AudioMaterialSurface,
        surface_b: AudioMaterialSurface,
        strike_velocity: f32,
        size_scale_a: f32,
        size_scale_b: f32,
    ) {
        let vel = sanitize_f32(strike_velocity, 0.0).clamp(0.0, 1.0);
        if vel <= 1e-5 {
            return;
        }
        self.surface_a = surface_a;
        self.surface_b = surface_b;

        let preset_a = surface_a.modal_preset();
        if self.bank_a.preset() != preset_a {
            self.bank_a.set_preset(preset_a);
        }
        let preset_b = surface_b.modal_preset();
        if self.bank_b.preset() != preset_b {
            self.bank_b.set_preset(preset_b);
        }

        let scale_a = sanitize_f32(size_scale_a, 1.0).clamp(0.2, 5.0) * surface_a.preset_size_scale();
        let scale_b = sanitize_f32(size_scale_b, 1.0).clamp(0.2, 5.0) * surface_b.preset_size_scale();

        self.bank_a.trigger_impact(vel, scale_a);
        self.bank_b.trigger_impact(vel * 0.65, scale_b);
    }

    fn process(&mut self, in_l: &[f32], in_r: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        for i in 0..out_l.len() {
            let a = self.bank_a.process_sample();
            let b = self.bank_b.process_sample();
            let mono = (0.65 * a + 0.35 * b).clamp(-1.0, 1.0);
            out_l[i] = sanitize_f32(in_l[i], 0.0) + mono;
            out_r[i] = sanitize_f32(in_r[i], 0.0) + mono;
        }
    }

    fn reset(&mut self) {
        self.bank_a.reset();
        self.bank_b.reset();
    }
}

/// 2-pole constant-0-dB-peak resonant bandpass filter for continuous scrape/roll formants.
#[derive(Clone, Copy, Debug, Default)]
struct BandpassMode {
    b0: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl BandpassMode {
    fn configure(&mut self, freq_hz: f32, q: f32, sample_rate: f32) {
        let sr = sample_rate.max(8_000.0);
        let f = freq_hz.clamp(40.0, sr * 0.42);
        let q = q.clamp(1.2, 40.0);
        let w0 = TAU * f / sr;
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        self.b0 = alpha / a0;
        self.b2 = -alpha / a0;
        self.a1 = (-2.0 * w0.cos()) / a0;
        self.a2 = (1.0 - alpha) / a0;
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = -self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// Continuous contact friction / rolling asperity synthesizer.
#[derive(Clone, Debug)]
struct ContinuousScrapeState {
    sample_rate: f32,
    surface_a: AudioMaterialSurface,
    surface_b: AudioMaterialSurface,
    target_speed_mps: f32,
    smoothed_speed: f32,
    grain_phase: f32,
    mode_lo: BandpassMode,
    mode_hi: BandpassMode,
    rng: DeterministicRng,
}

impl ContinuousScrapeState {
    fn new(sample_rate: f32) -> Self {
        let mut state = Self {
            sample_rate,
            surface_a: AudioMaterialSurface::Wood,
            surface_b: AudioMaterialSurface::Stone,
            target_speed_mps: 0.0,
            smoothed_speed: 0.0,
            grain_phase: 0.0,
            mode_lo: BandpassMode::default(),
            mode_hi: BandpassMode::default(),
            rng: DeterministicRng::new(0x5343_5241_5045_5F31),
        };
        state.reconfigure_filters();
        state
    }

    fn set_contact(
        &mut self,
        surface_a: AudioMaterialSurface,
        surface_b: AudioMaterialSurface,
        slide_speed_mps: f32,
    ) {
        self.surface_a = surface_a;
        self.surface_b = surface_b;
        self.target_speed_mps = sanitize_f32(slide_speed_mps, 0.0).clamp(0.0, 60.0);
        self.reconfigure_filters();
    }

    fn reconfigure_filters(&mut self) {
        let modes_a = self.surface_a.modal_modes();
        let speed_pitch = 1.0 + (self.target_speed_mps / 18.0).clamp(0.0, 1.5) * 0.45;
        let f_lo = self.surface_a.base_frequency_hz() * modes_a[0].freq_ratio * speed_pitch;
        let f_hi = self.surface_b.base_frequency_hz() * modes_a[2].freq_ratio * speed_pitch;
        let q_lo = (modes_a[0].quality_factor * 0.25).clamp(2.0, 18.0);
        let q_hi = (modes_a[2].quality_factor * 0.22).clamp(2.0, 16.0);
        self.mode_lo.configure(f_lo, q_lo, self.sample_rate);
        self.mode_hi.configure(f_hi, q_hi, self.sample_rate);
    }

    fn process(&mut self, in_l: &[f32], in_r: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        let roughness = self.surface_a.combined_roughness(self.surface_b);
        let slew = 0.012_f32;
        let dt = 1.0 / self.sample_rate;

        for i in 0..out_l.len() {
            self.smoothed_speed += slew * (self.target_speed_mps - self.smoothed_speed);
            let sample = if self.smoothed_speed > 0.005 {
                // Monotonic saturating velocity drive in (0.0, 1.0)
                let vel_norm = 1.0 - (-self.smoothed_speed / 8.0).exp();
                let grain_rate_hz = 25.0 + self.smoothed_speed * (35.0 + 90.0 * roughness);
                self.grain_phase += grain_rate_hz * dt;
                let grain_impulse = if self.grain_phase >= 1.0 {
                    self.grain_phase -= self.grain_phase.floor();
                    self.rng.next_bipolar_f32() * (0.45 + 0.55 * roughness)
                } else {
                    0.0
                };
                let grit = self.rng.next_bipolar_f32() * (0.18 + 0.82 * roughness);
                let exc = (grit + grain_impulse) * vel_norm;

                let r_lo = self.mode_lo.process(exc);
                let r_hi = self.mode_hi.process(exc);
                let raw = (0.58 * r_lo + 0.42 * r_hi) * (0.28 + 0.72 * roughness) * vel_norm;
                raw.tanh().clamp(-1.0, 1.0)
            } else {
                0.0
            };

            out_l[i] = sanitize_f32(in_l[i], 0.0) + sample;
            out_r[i] = sanitize_f32(in_r[i], 0.0) + sample;
        }
    }

    fn reset(&mut self) {
        self.target_speed_mps = 0.0;
        self.smoothed_speed = 0.0;
        self.grain_phase = 0.0;
        self.mode_lo.reset();
        self.mode_hi.reset();
    }
}

/// Stereo 2-pole (12 dB/oct) occlusion filter node wrapping [`AcousticOcclusionFilter`].
#[derive(Clone, Copy, Debug)]
struct LowPassOcclusionState {
    stage1_l: AcousticOcclusionFilter,
    stage1_r: AcousticOcclusionFilter,
    stage2_l: AcousticOcclusionFilter,
    stage2_r: AcousticOcclusionFilter,
    occlusion_factor: f32,
}

impl LowPassOcclusionState {
    fn new(sample_rate: f32) -> Self {
        Self {
            stage1_l: AcousticOcclusionFilter::new(sample_rate),
            stage1_r: AcousticOcclusionFilter::new(sample_rate),
            stage2_l: AcousticOcclusionFilter::new(sample_rate),
            stage2_r: AcousticOcclusionFilter::new(sample_rate),
            occlusion_factor: 0.0,
        }
    }

    fn set_occlusion(&mut self, occlusion_factor: f32) {
        self.occlusion_factor = sanitize_f32(occlusion_factor, 0.0).clamp(0.0, 1.0);
    }

    fn occlusion_state(&self) -> AcousticOcclusionState {
        let occ = self.occlusion_factor;
        if occ <= 1e-4 {
            AcousticOcclusionState::unobstructed()
        } else {
            let portal = (1.0 - occ).clamp(0.0, 1.0);
            AcousticOcclusionState {
                direct_occluded: true,
                occlusion_factor: occ,
                wall_count: if occ > 0.65 {
                    2
                } else {
                    u8::from(occ > 0.25)
                },
                wall_thickness_m: occ * 0.8,
                diffraction_angle_rad: occ * 1.8,
                diffraction_detour_m: occ * 3.5,
                portal_openness: portal * portal,
                material_absorption: (occ * 0.92).clamp(0.0, 1.0),
            }
        }
    }

    fn process(&mut self, in_l: &[f32], in_r: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        out_l.copy_from_slice(in_l);
        out_r.copy_from_slice(in_r);
        let state = self.occlusion_state();
        self.stage1_l.process_block(&state, out_l);
        self.stage1_r.process_block(&state, out_r);
        if self.occlusion_factor > 1e-4 {
            self.stage2_l.process_block(&state, out_l);
            self.stage2_r.process_block(&state, out_r);
        }
    }

    fn reset(&mut self) {
        self.occlusion_factor = 0.0;
        self.stage1_l.reset();
        self.stage1_r.reset();
        self.stage2_l.reset();
        self.stage2_r.reset();
    }
}

/// 3D equal-power stereo panner with distance attenuation and pre-allocated fractional-delay Doppler.
#[derive(Clone, Debug)]
struct StereoPannerDopplerState {
    sample_rate: f32,
    world_pos: Vec3,
    source_velocity: Vec3,
    ref_distance: f32,
    delay_l: Vec<f32>,
    delay_r: Vec<f32>,
    write_pos: usize,
    smoothed_delay_frames: f32,
    smoothed_gain_l: f32,
    smoothed_gain_r: f32,
    initialized: bool,
}

impl StereoPannerDopplerState {
    fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate,
            world_pos: Vec3::new(0.0, 0.0, -1.0),
            source_velocity: Vec3::ZERO,
            ref_distance: 1.0,
            delay_l: vec![0.0; DOPPLER_DELAY_CAPACITY],
            delay_r: vec![0.0; DOPPLER_DELAY_CAPACITY],
            write_pos: 0,
            smoothed_delay_frames: 4.0,
            smoothed_gain_l: FRAC_PI_4.cos(),
            smoothed_gain_r: FRAC_PI_4.sin(),
            initialized: false,
        }
    }

    fn set_spatial(&mut self, world_pos: [f32; 3], source_velocity: [f32; 3]) {
        self.world_pos = Vec3::new(
            sanitize_f32(world_pos[0], 0.0),
            sanitize_f32(world_pos[1], 0.0),
            sanitize_f32(world_pos[2], -1.0),
        );
        self.source_velocity = Vec3::new(
            sanitize_f32(source_velocity[0], 0.0),
            sanitize_f32(source_velocity[1], 0.0),
            sanitize_f32(source_velocity[2], 0.0),
        );
    }

    fn process(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
        listener: &AudioListener3D,
    ) {
        let to_source = self.world_pos - listener.position;
        let dist = to_source.length();
        let dir = if dist > 1e-4 {
            to_source / dist
        } else {
            Vec3::NEG_Z
        };

        // Inverse-distance attenuation clamped at reference distance.
        let eff_dist = dist.max(self.ref_distance);
        let atten = (self.ref_distance / eff_dist).clamp(0.02, 1.0);

        // Equal-power stereo panning along listener right axis.
        let right = listener.right();
        let pan = right.dot(dir).clamp(-1.0, 1.0);
        let angle = (pan + 1.0) * FRAC_PI_4; // [0, pi/2]
        let target_gain_l = angle.cos() * atten;
        let target_gain_r = angle.sin() * atten;

        // Acoustic propagation delay + Doppler rate shift.
        let rel_vel = (self.source_velocity - listener.velocity).dot(dir);
        let doppler_ratio = (SPEED_OF_SOUND_MPS / (SPEED_OF_SOUND_MPS + rel_vel)).clamp(0.5, 2.0);
        let base_delay = ((dist / SPEED_OF_SOUND_MPS) * self.sample_rate)
            .clamp(2.0, (DOPPLER_DELAY_CAPACITY - 16) as f32);
        let delay_delta_per_sample = 1.0 - doppler_ratio;

        if !self.initialized {
            self.smoothed_delay_frames = base_delay;
            self.smoothed_gain_l = target_gain_l;
            self.smoothed_gain_r = target_gain_r;
            self.initialized = true;
        }

        let slew = 0.02_f32;
        let max_delay = (DOPPLER_DELAY_CAPACITY - 8) as f32;

        for i in 0..out_l.len() {
            let x_l = sanitize_f32(in_l[i], 0.0);
            let x_r = sanitize_f32(in_r[i], 0.0);

            self.delay_l[self.write_pos] = x_l;
            self.delay_r[self.write_pos] = x_r;

            // Track target propagation delay smoothly plus Doppler velocity drift.
            self.smoothed_delay_frames +=
                0.005 * (base_delay - self.smoothed_delay_frames) + delay_delta_per_sample;
            self.smoothed_delay_frames = self.smoothed_delay_frames.clamp(1.0, max_delay);

            let int_delay = self.smoothed_delay_frames.floor() as usize;
            let frac = self.smoothed_delay_frames - (int_delay as f32);

            let idx0 = self.write_pos.wrapping_sub(int_delay) & DOPPLER_DELAY_MASK;
            let idx1 = self.write_pos.wrapping_sub(int_delay + 1) & DOPPLER_DELAY_MASK;

            let d_l = self.delay_l[idx0] * (1.0 - frac) + self.delay_l[idx1] * frac;
            let d_r = self.delay_r[idx0] * (1.0 - frac) + self.delay_r[idx1] * frac;

            self.write_pos = (self.write_pos + 1) & DOPPLER_DELAY_MASK;

            self.smoothed_gain_l += slew * (target_gain_l - self.smoothed_gain_l);
            self.smoothed_gain_r += slew * (target_gain_r - self.smoothed_gain_r);

            let mono = 0.5 * (d_l + d_r);
            out_l[i] = mono * self.smoothed_gain_l;
            out_r[i] = mono * self.smoothed_gain_r;
        }
    }

    fn reset(&mut self) {
        self.delay_l.fill(0.0);
        self.delay_r.fill(0.0);
        self.write_pos = 0;
        self.smoothed_delay_frames = 4.0;
        self.smoothed_gain_l = FRAC_PI_4.cos();
        self.smoothed_gain_r = FRAC_PI_4.sin();
        self.initialized = false;
    }
}

/// Zero-NaN true-peak brickwall soft-knee stereo master limiter.
#[derive(Clone, Copy, Debug)]
struct MasterLimiterState {
    ceiling: f32,
    envelope: f32,
    attack_coeff: f32,
    release_coeff: f32,
}

impl MasterLimiterState {
    fn new(sample_rate: f32, ceiling: f32) -> Self {
        let sr = sample_rate.max(8_000.0);
        let attack_coeff = (-1.0 / (0.0005 * sr)).exp();
        let release_coeff = (-1.0 / (0.060 * sr)).exp();
        Self {
            ceiling: sanitize_f32(ceiling, 0.98).clamp(0.05, 1.0),
            envelope: 0.0,
            attack_coeff,
            release_coeff,
        }
    }

    fn set_ceiling(&mut self, ceiling: f32) {
        self.ceiling = sanitize_f32(ceiling, 0.98).clamp(0.05, 1.0);
    }

    fn process(&mut self, in_l: &[f32], in_r: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        let ceil = self.ceiling;
        for i in 0..out_l.len() {
            let l = sanitize_f32(in_l[i], 0.0);
            let r = sanitize_f32(in_r[i], 0.0);
            let peak = l.abs().max(r.abs());

            if peak > self.envelope {
                self.envelope = self.attack_coeff * self.envelope + (1.0 - self.attack_coeff) * peak;
            } else {
                self.envelope =
                    self.release_coeff * self.envelope + (1.0 - self.release_coeff) * peak;
            }

            let gain = if self.envelope > ceil && self.envelope > 1e-6 {
                ceil / self.envelope
            } else {
                1.0
            };

            // Soft saturation + hard brickwall clamp guarantee finite output in [-ceil, ceil].
            let lim_l = (l * gain / ceil).tanh() * ceil;
            let lim_r = (r * gain / ceil).tanh() * ceil;
            out_l[i] = sanitize_f32(lim_l, 0.0).clamp(-ceil, ceil);
            out_r[i] = sanitize_f32(lim_r, 0.0).clamp(-ceil, ceil);
        }
    }

    fn reset(&mut self) {
        self.envelope = 0.0;
    }
}

#[derive(Clone, Debug)]
enum NodeRuntime {
    ModalImpactVoice(Box<ModalImpactVoiceState>),
    ContinuousScrapeNode(ContinuousScrapeState),
    LowPassOcclusionFilter(LowPassOcclusionState),
    StereoPannerDoppler(StereoPannerDopplerState),
    MasterLimiter(MasterLimiterState),
}

impl NodeRuntime {
    fn kind(&self) -> AudioNodeKind {
        match self {
            Self::ModalImpactVoice(_) => AudioNodeKind::ModalImpactVoice,
            Self::ContinuousScrapeNode(_) => AudioNodeKind::ContinuousScrapeNode,
            Self::LowPassOcclusionFilter(_) => AudioNodeKind::LowPassOcclusionFilter,
            Self::StereoPannerDoppler(_) => AudioNodeKind::StereoPannerDoppler,
            Self::MasterLimiter(_) => AudioNodeKind::MasterLimiter,
        }
    }

    fn process(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
        listener: &AudioListener3D,
    ) {
        match self {
            Self::ModalImpactVoice(s) => s.process(in_l, in_r, out_l, out_r),
            Self::ContinuousScrapeNode(s) => s.process(in_l, in_r, out_l, out_r),
            Self::LowPassOcclusionFilter(s) => s.process(in_l, in_r, out_l, out_r),
            Self::StereoPannerDoppler(s) => s.process(in_l, in_r, out_l, out_r, listener),
            Self::MasterLimiter(s) => s.process(in_l, in_r, out_l, out_r),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::ModalImpactVoice(s) => s.reset(),
            Self::ContinuousScrapeNode(s) => s.reset(),
            Self::LowPassOcclusionFilter(s) => s.reset(),
            Self::StereoPannerDoppler(s) => s.reset(),
            Self::MasterLimiter(s) => s.reset(),
        }
    }
}

#[derive(Clone, Debug)]
struct GraphNode {
    id: AudioNodeId,
    runtime: NodeRuntime,
    input_indices: Vec<usize>,
    out_l: Vec<f32>,
    out_r: Vec<f32>,
}

/// Composable physical-modal audio DAG with topological compilation and zero-allocation
/// real-time stereo block processing.
#[derive(Clone, Debug)]
pub struct ModalAudioGraph {
    sample_rate: f32,
    max_block_size: usize,
    listener: AudioListener3D,
    nodes: Vec<GraphNode>,
    edges: Vec<(AudioNodeId, AudioNodeId)>,
    compiled_order: Vec<AudioNodeId>,
    output_node: Option<AudioNodeId>,
    dirty: bool,
    scratch_l: Vec<f32>,
    scratch_r: Vec<f32>,
}

impl ModalAudioGraph {
    /// Construct an empty [`ModalAudioGraph`] pre-allocating scratch buffers for up to
    /// `max_block_size` stereo frames at `sample_rate` Hz.
    #[must_use]
    pub fn new(sample_rate: f32, max_block_size: usize) -> Self {
        let sr = sanitize_f32(sample_rate, DEFAULT_SAMPLE_RATE_HZ).clamp(8_000.0, 192_000.0);
        let cap = max_block_size.max(1);
        Self {
            sample_rate: sr,
            max_block_size: cap,
            listener: AudioListener3D::default(),
            nodes: Vec::new(),
            edges: Vec::new(),
            compiled_order: Vec::new(),
            output_node: None,
            dirty: true,
            scratch_l: vec![0.0; cap],
            scratch_r: vec![0.0; cap],
        }
    }

    /// Build and compile the standard 5-node physical collision audio graph:
    /// `(ModalImpactVoice + ContinuousScrapeNode) -> LowPassOcclusionFilter -> StereoPannerDoppler -> MasterLimiter`.
    pub fn default_collision_graph(
        sample_rate: f32,
        max_block_size: usize,
    ) -> Result<Self, ModalGraphError> {
        let mut graph = Self::new(sample_rate, max_block_size);
        let impact = graph.add_node(AudioNodeKind::ModalImpactVoice);
        let scrape = graph.add_node(AudioNodeKind::ContinuousScrapeNode);
        let occlusion = graph.add_node(AudioNodeKind::LowPassOcclusionFilter);
        let panner = graph.add_node(AudioNodeKind::StereoPannerDoppler);
        let limiter = graph.add_node(AudioNodeKind::MasterLimiter);

        graph.connect(impact, occlusion)?;
        graph.connect(scrape, occlusion)?;
        graph.connect(occlusion, panner)?;
        graph.connect(panner, limiter)?;
        graph.set_output_node(limiter)?;
        graph.compile()?;
        Ok(graph)
    }

    /// Configured sample rate in Hz.
    #[must_use]
    pub const fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Maximum stereo block length supported without reallocation.
    #[must_use]
    pub const fn max_block_size(&self) -> usize {
        self.max_block_size
    }

    /// Number of nodes in the DAG.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Deterministic flat topological execution order produced by [`Self::compile`].
    #[must_use]
    pub fn execution_order(&self) -> &[AudioNodeId] {
        &self.compiled_order
    }

    /// Update the 3D audio listener used by [`AudioNodeKind::StereoPannerDoppler`] nodes.
    pub fn set_listener(&mut self, listener: AudioListener3D) {
        self.listener = listener;
    }

    /// Current 3D audio listener.
    #[must_use]
    pub const fn listener(&self) -> AudioListener3D {
        self.listener
    }

    /// Add a new DSP node to the DAG, pre-allocating its stereo output buffers.
    pub fn add_node(&mut self, kind: AudioNodeKind) -> AudioNodeId {
        let id = AudioNodeId(self.nodes.len());
        let sr = self.sample_rate;
        let runtime = match kind {
            AudioNodeKind::ModalImpactVoice => {
                NodeRuntime::ModalImpactVoice(Box::new(ModalImpactVoiceState::new(sr)))
            }
            AudioNodeKind::ContinuousScrapeNode => {
                NodeRuntime::ContinuousScrapeNode(ContinuousScrapeState::new(sr))
            }
            AudioNodeKind::LowPassOcclusionFilter => {
                NodeRuntime::LowPassOcclusionFilter(LowPassOcclusionState::new(sr))
            }
            AudioNodeKind::StereoPannerDoppler => {
                NodeRuntime::StereoPannerDoppler(StereoPannerDopplerState::new(sr))
            }
            AudioNodeKind::MasterLimiter => {
                NodeRuntime::MasterLimiter(MasterLimiterState::new(sr, 0.98))
            }
        };
        self.nodes.push(GraphNode {
            id,
            runtime,
            input_indices: Vec::new(),
            out_l: vec![0.0; self.max_block_size],
            out_r: vec![0.0; self.max_block_size],
        });
        if kind == AudioNodeKind::MasterLimiter || self.output_node.is_none() {
            self.output_node = Some(id);
        }
        self.dirty = true;
        id
    }

    /// Inspect the [`AudioNodeKind`] of a node.
    #[must_use]
    pub fn node_kind(&self, id: AudioNodeId) -> Option<AudioNodeKind> {
        self.nodes.get(id.0).map(|n| n.runtime.kind())
    }

    /// Connect directed edge `from -> to` in the DAG, rejecting missing nodes, self-loops,
    /// and any edge that would introduce a cycle.
    pub fn connect(&mut self, from: AudioNodeId, to: AudioNodeId) -> Result<(), ModalGraphError> {
        if from.0 >= self.nodes.len() {
            return Err(ModalGraphError::NodeNotFound(from));
        }
        if to.0 >= self.nodes.len() {
            return Err(ModalGraphError::NodeNotFound(to));
        }
        if from == to {
            return Err(ModalGraphError::SelfLoop(from));
        }
        if self.edges.contains(&(from, to)) {
            return Ok(());
        }
        if self.is_reachable(to, from) {
            return Err(ModalGraphError::CycleDetected { from, to });
        }

        self.edges.push((from, to));
        self.dirty = true;
        Ok(())
    }

    /// Designate which node's stereo buffer is written to the output of [`Self::process_block`].
    pub fn set_output_node(&mut self, id: AudioNodeId) -> Result<(), ModalGraphError> {
        if id.0 >= self.nodes.len() {
            return Err(ModalGraphError::NodeNotFound(id));
        }
        self.output_node = Some(id);
        Ok(())
    }

    /// Topologically compile the DAG into a flat deterministic linear execution plan using
    /// Kahn's algorithm. Must be called after adding nodes or edges before [`Self::process_block`].
    pub fn compile(&mut self) -> Result<&[AudioNodeId], ModalGraphError> {
        let n = self.nodes.len();
        let mut in_degree = vec![0usize; n];
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];

        for node in &mut self.nodes {
            node.input_indices.clear();
        }

        for &(from, to) in &self.edges {
            adj[from.0].push(to.0);
            in_degree[to.0] += 1;
            self.nodes[to.0].input_indices.push(from.0);
        }

        // Deterministic Kahn's algorithm: always pick the lowest-index ready node.
        let mut ready = vec![false; n];
        for i in 0..n {
            if in_degree[i] == 0 {
                ready[i] = true;
            }
        }

        let mut order = Vec::with_capacity(n);
        for _ in 0..n {
            let next = (0..n).find(|&i| ready[i]);
            let Some(u) = next else {
                // Graph contains a cycle (defensive guard alongside connect-time check).
                let (from, to) = self
                    .edges
                    .last()
                    .copied()
                    .unwrap_or((AudioNodeId(0), AudioNodeId(0)));
                return Err(ModalGraphError::CycleDetected { from, to });
            };
            ready[u] = false;
            order.push(self.nodes[u].id);
            for &v in &adj[u] {
                in_degree[v] -= 1;
                if in_degree[v] == 0 {
                    ready[v] = true;
                }
            }
        }

        self.compiled_order = order;
        if self.output_node.is_none() {
            self.output_node = self.compiled_order.last().copied();
        }
        self.dirty = false;
        Ok(&self.compiled_order)
    }

    /// Route a [`CollisionAudioEvent`] across all compatible nodes in the graph:
    /// triggers [`AudioNodeKind::ModalImpactVoice`] nodes on non-zero impulses, updates
    /// [`AudioNodeKind::ContinuousScrapeNode`] contact velocity, updates
    /// [`AudioNodeKind::LowPassOcclusionFilter`] severity, and positions
    /// [`AudioNodeKind::StereoPannerDoppler`] emitters.
    pub fn dispatch_collision(&mut self, event: &CollisionAudioEvent) {
        let strike_vel = event.normalized_strike_velocity();
        for node in &mut self.nodes {
            match &mut node.runtime {
                NodeRuntime::ModalImpactVoice(voice) => {
                    if strike_vel > 1e-5 {
                        voice.trigger(event.surface_a, event.surface_b, strike_vel, 1.0, 1.0);
                    }
                }
                NodeRuntime::ContinuousScrapeNode(scrape) => {
                    scrape.set_contact(event.surface_a, event.surface_b, event.slide_speed_mps);
                }
                NodeRuntime::LowPassOcclusionFilter(occ) => {
                    occ.set_occlusion(event.occlusion_factor);
                }
                NodeRuntime::StereoPannerDoppler(panner) => {
                    panner.set_spatial(event.world_pos, [0.0, 0.0, 0.0]);
                }
                NodeRuntime::MasterLimiter(_) => {}
            }
        }
    }

    /// Update continuous scrape parameters on a specific [`AudioNodeKind::ContinuousScrapeNode`].
    pub fn set_node_scrape(
        &mut self,
        id: AudioNodeId,
        surface_a: AudioMaterialSurface,
        surface_b: AudioMaterialSurface,
        slide_speed_mps: f32,
    ) -> Result<(), ModalGraphError> {
        let node = self
            .nodes
            .get_mut(id.0)
            .ok_or(ModalGraphError::NodeNotFound(id))?;
        if let NodeRuntime::ContinuousScrapeNode(scrape) = &mut node.runtime {
            scrape.set_contact(surface_a, surface_b, slide_speed_mps);
        }
        Ok(())
    }

    /// Update occlusion factor (`0.0..=1.0`) on a specific [`AudioNodeKind::LowPassOcclusionFilter`].
    pub fn set_node_occlusion(
        &mut self,
        id: AudioNodeId,
        occlusion_factor: f32,
    ) -> Result<(), ModalGraphError> {
        let node = self
            .nodes
            .get_mut(id.0)
            .ok_or(ModalGraphError::NodeNotFound(id))?;
        if let NodeRuntime::LowPassOcclusionFilter(occ) = &mut node.runtime {
            occ.set_occlusion(occlusion_factor);
        }
        Ok(())
    }

    /// Update world position and linear velocity on a [`AudioNodeKind::StereoPannerDoppler`] node.
    pub fn set_node_spatial(
        &mut self,
        id: AudioNodeId,
        world_pos: [f32; 3],
        source_velocity: [f32; 3],
    ) -> Result<(), ModalGraphError> {
        let node = self
            .nodes
            .get_mut(id.0)
            .ok_or(ModalGraphError::NodeNotFound(id))?;
        if let NodeRuntime::StereoPannerDoppler(panner) = &mut node.runtime {
            panner.set_spatial(world_pos, source_velocity);
        }
        Ok(())
    }

    /// Configure the brickwall ceiling (`0.05..=1.0`) on a [`AudioNodeKind::MasterLimiter`] node.
    pub fn set_limiter_ceiling(
        &mut self,
        id: AudioNodeId,
        ceiling: f32,
    ) -> Result<(), ModalGraphError> {
        let node = self
            .nodes
            .get_mut(id.0)
            .ok_or(ModalGraphError::NodeNotFound(id))?;
        if let NodeRuntime::MasterLimiter(lim) = &mut node.runtime {
            lim.set_ceiling(ceiling);
        }
        Ok(())
    }

    /// Execute the compiled DAG for one stereo audio block with **zero heap allocations**.
    ///
    /// Both `out_left` and `out_right` must have equal length `<= self.max_block_size()`.
    pub fn process_block(
        &mut self,
        out_left: &mut [f32],
        out_right: &mut [f32],
    ) -> Result<(), ModalGraphError> {
        if out_left.len() != out_right.len() {
            return Err(ModalGraphError::ChannelLengthMismatch {
                left: out_left.len(),
                right: out_right.len(),
            });
        }
        if self.dirty {
            return Err(ModalGraphError::GraphNotCompiled);
        }
        let n = out_left.len();
        if n > self.max_block_size {
            return Err(ModalGraphError::BlockSizeExceeded {
                requested: n,
                capacity: self.max_block_size,
            });
        }
        if n == 0 {
            return Ok(());
        }

        // Flat linear execution along topological order — zero heap allocations.
        for plan_idx in 0..self.compiled_order.len() {
            let node_idx = self.compiled_order[plan_idx].0;
            self.scratch_l[..n].fill(0.0);
            self.scratch_r[..n].fill(0.0);

            let input_count = self.nodes[node_idx].input_indices.len();
            for k in 0..input_count {
                let src_idx = self.nodes[node_idx].input_indices[k];
                let src_l = &self.nodes[src_idx].out_l[..n];
                let src_r = &self.nodes[src_idx].out_r[..n];
                for i in 0..n {
                    self.scratch_l[i] += src_l[i];
                    self.scratch_r[i] += src_r[i];
                }
            }

            let node = &mut self.nodes[node_idx];
            node.runtime.process(
                &self.scratch_l[..n],
                &self.scratch_r[..n],
                &mut node.out_l[..n],
                &mut node.out_r[..n],
                &self.listener,
            );
        }

        if let Some(out_id) = self.output_node {
            let out_node = &self.nodes[out_id.0];
            out_left.copy_from_slice(&out_node.out_l[..n]);
            out_right.copy_from_slice(&out_node.out_r[..n]);
        } else {
            out_left.fill(0.0);
            out_right.fill(0.0);
        }

        Ok(())
    }

    /// Process a stereo block through a standalone [`MasterLimiterState`] semantics on arbitrary
    /// external input buffers — useful for unit-testing brickwall NaN/Inf suppression directly.
    pub fn sanitize_and_limit_stereo(
        &mut self,
        limiter_id: AudioNodeId,
        left: &mut [f32],
        right: &mut [f32],
    ) -> Result<(), ModalGraphError> {
        if left.len() != right.len() {
            return Err(ModalGraphError::ChannelLengthMismatch {
                left: left.len(),
                right: right.len(),
            });
        }
        let n = left.len();
        if n > self.max_block_size {
            return Err(ModalGraphError::BlockSizeExceeded {
                requested: n,
                capacity: self.max_block_size,
            });
        }
        let node = self
            .nodes
            .get_mut(limiter_id.0)
            .ok_or(ModalGraphError::NodeNotFound(limiter_id))?;
        self.scratch_l[..n].copy_from_slice(left);
        self.scratch_r[..n].copy_from_slice(right);
        node.runtime.process(
            &self.scratch_l[..n],
            &self.scratch_r[..n],
            left,
            right,
            &self.listener,
        );
        Ok(())
    }

    /// Reset all DSP node states and buffers back to silence while keeping the compiled topology.
    pub fn reset(&mut self) {
        for node in &mut self.nodes {
            node.runtime.reset();
            node.out_l.fill(0.0);
            node.out_r.fill(0.0);
        }
        self.scratch_l.fill(0.0);
        self.scratch_r.fill(0.0);
    }

    fn is_reachable(&self, start: AudioNodeId, target: AudioNodeId) -> bool {
        let mut visited = vec![false; self.nodes.len()];
        let mut stack = vec![start];
        while let Some(curr) = stack.pop() {
            if curr == target {
                return true;
            }
            if visited[curr.0] {
                continue;
            }
            visited[curr.0] = true;
            for &(from, to) in &self.edges {
                if from == curr && !visited[to.0] {
                    stack.push(to);
                }
            }
        }
        false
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

    /// Compute Hann-windowed power-weighted spectral centroid in Hz via direct DFT.
    fn spectral_centroid_hz(samples: &[f32], sample_rate: f32) -> f32 {
        let n = samples.len();
        let half = n / 2;
        let mut weighted_sum = 0.0_f64;
        let mut power_sum = 0.0_f64;
        let two_pi_over_n = std::f64::consts::TAU / (n as f64);

        // Pre-window with Hann taper to suppress rectangular-window high-frequency leakage.
        let windowed: Vec<f64> = samples
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let w = 0.5 * (1.0 - (two_pi_over_n * (i as f64)).cos());
                f64::from(s) * w
            })
            .collect();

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
            weighted_sum += freq * power;
            power_sum += power;
        }

        if power_sum <= 1e-18 {
            0.0
        } else {
            (weighted_sum / power_sum) as f32
        }
    }

    #[test]
    fn dag_cycle_rejection_and_topological_compile() {
        let mut graph = ModalAudioGraph::new(DEFAULT_SAMPLE_RATE_HZ, 256);
        let a = graph.add_node(AudioNodeKind::ModalImpactVoice);
        let b = graph.add_node(AudioNodeKind::LowPassOcclusionFilter);
        let c = graph.add_node(AudioNodeKind::StereoPannerDoppler);
        let d = graph.add_node(AudioNodeKind::MasterLimiter);

        // Self-loop must be rejected.
        assert_eq!(graph.connect(a, a), Err(ModalGraphError::SelfLoop(a)));

        // Valid chain a -> b -> c -> d.
        graph.connect(a, b).expect("a -> b");
        graph.connect(b, c).expect("b -> c");
        graph.connect(c, d).expect("c -> d");

        // Direct 2-node back-edge b -> a rejected.
        assert_eq!(
            graph.connect(b, a),
            Err(ModalGraphError::CycleDetected { from: b, to: a })
        );

        // Multi-hop back-edge d -> a rejected.
        assert_eq!(
            graph.connect(d, a),
            Err(ModalGraphError::CycleDetected { from: d, to: a })
        );

        // Diamond fan-out a -> c is acyclic and must succeed.
        graph.connect(a, c).expect("diamond edge a -> c");

        let order = graph.compile().expect("acyclic DAG compiles");
        assert_eq!(order, &[a, b, c, d]);
    }

    #[test]
    fn collision_impulse_produces_bounded_nonzero_stereo_pcm() {
        let mut graph =
            ModalAudioGraph::default_collision_graph(DEFAULT_SAMPLE_RATE_HZ, 512).unwrap();

        // Place source to the right (+X) and slightly in front (-Z).
        let event = CollisionAudioEvent {
            surface_a: AudioMaterialSurface::Steel,
            surface_b: AudioMaterialSurface::Stone,
            impulse_ns: 28.0,
            slide_speed_mps: 0.0,
            world_pos: [3.0, 0.0, -1.0],
            occlusion_factor: 0.0,
        };
        graph.dispatch_collision(&event);

        let mut left = vec![0.0_f32; 512];
        let mut right = vec![0.0_f32; 512];
        let mut all_l = Vec::with_capacity(2048);
        let mut all_r = Vec::with_capacity(2048);

        for _ in 0..4 {
            graph.process_block(&mut left, &mut right).unwrap();
            for (&l, &r) in left.iter().zip(right.iter()) {
                assert!(l.is_finite() && (-1.0..=1.0).contains(&l));
                assert!(r.is_finite() && (-1.0..=1.0).contains(&r));
            }
            all_l.extend_from_slice(&left);
            all_r.extend_from_slice(&right);
        }

        let rms_l = rms(&all_l);
        let rms_r = rms(&all_r);
        assert!(rms_l > 1e-4, "left channel unexpectedly silent: {rms_l}");
        assert!(rms_r > 1e-4, "right channel unexpectedly silent: {rms_r}");
        assert!(
            rms_r > rms_l * 1.5,
            "source at +X should pan strongly right: rms_l={rms_l}, rms_r={rms_r}"
        );
    }

    #[test]
    fn distinct_spectral_centroids_for_wood_steel_and_glass() {
        let render_surface = |surface: AudioMaterialSurface| -> Vec<f32> {
            let mut graph =
                ModalAudioGraph::default_collision_graph(DEFAULT_SAMPLE_RATE_HZ, 512).unwrap();
            graph.dispatch_collision(&CollisionAudioEvent {
                surface_a: surface,
                surface_b: surface,
                impulse_ns: 24.0,
                slide_speed_mps: 0.0,
                world_pos: [0.0, 0.0, -1.0],
                occlusion_factor: 0.0,
            });
            let mut out_l = vec![0.0_f32; 512];
            let mut out_r = vec![0.0_f32; 512];
            let mut mono = Vec::with_capacity(2048);
            for _ in 0..4 {
                graph.process_block(&mut out_l, &mut out_r).unwrap();
                for i in 0..512 {
                    mono.push(0.5 * (out_l[i] + out_r[i]));
                }
            }
            mono
        };

        let wood_c = spectral_centroid_hz(&render_surface(AudioMaterialSurface::Wood), DEFAULT_SAMPLE_RATE_HZ);
        let steel_c = spectral_centroid_hz(&render_surface(AudioMaterialSurface::Steel), DEFAULT_SAMPLE_RATE_HZ);
        let glass_c = spectral_centroid_hz(&render_surface(AudioMaterialSurface::Glass), DEFAULT_SAMPLE_RATE_HZ);

        assert!(
            wood_c > 150.0 && wood_c < steel_c && steel_c < glass_c,
            "expected Wood < Steel < Glass centroids, got wood={wood_c:.1} Hz, steel={steel_c:.1} Hz, glass={glass_c:.1} Hz"
        );
        assert!(
            steel_c - wood_c > 300.0 && glass_c - steel_c > 400.0,
            "centroids not sufficiently distinct: wood={wood_c:.1} Hz, steel={steel_c:.1} Hz, glass={glass_c:.1} Hz"
        );
    }

    #[test]
    fn continuous_scrape_velocity_and_roughness_scaling() {
        let measure_scrape_rms = |surf_a: AudioMaterialSurface,
                                  surf_b: AudioMaterialSurface,
                                  speed_mps: f32|
         -> f32 {
            let mut graph =
                ModalAudioGraph::default_collision_graph(DEFAULT_SAMPLE_RATE_HZ, 512).unwrap();
            graph.dispatch_collision(&CollisionAudioEvent {
                surface_a: surf_a,
                surface_b: surf_b,
                impulse_ns: 0.0,
                slide_speed_mps: speed_mps,
                world_pos: [0.0, 0.0, -1.0],
                occlusion_factor: 0.0,
            });
            let mut l = vec![0.0_f32; 512];
            let mut r = vec![0.0_f32; 512];
            // Warm up smoother for 2 blocks, measure over next 4 blocks.
            for _ in 0..2 {
                graph.process_block(&mut l, &mut r).unwrap();
            }
            let mut captured = Vec::with_capacity(2048);
            for _ in 0..4 {
                graph.process_block(&mut l, &mut r).unwrap();
                captured.extend_from_slice(&l);
            }
            rms(&captured)
        };

        let rms_zero = measure_scrape_rms(AudioMaterialSurface::Stone, AudioMaterialSurface::Wood, 0.0);
        let rms_slow = measure_scrape_rms(AudioMaterialSurface::Stone, AudioMaterialSurface::Wood, 1.0);
        let rms_med = measure_scrape_rms(AudioMaterialSurface::Stone, AudioMaterialSurface::Wood, 6.0);
        let rms_fast = measure_scrape_rms(AudioMaterialSurface::Stone, AudioMaterialSurface::Wood, 16.0);

        assert_eq!(rms_zero, 0.0, "stationary contact must be silent");
        assert!(
            rms_zero < rms_slow && rms_slow < rms_med && rms_med < rms_fast,
            "scrape energy must scale monotonically with velocity: slow={rms_slow}, med={rms_med}, fast={rms_fast}"
        );

        let rms_glass = measure_scrape_rms(AudioMaterialSurface::Glass, AudioMaterialSurface::Glass, 8.0);
        let rms_stone = measure_scrape_rms(AudioMaterialSurface::Stone, AudioMaterialSurface::Stone, 8.0);
        assert!(
            rms_stone > rms_glass * 2.0,
            "rough stone scrape should exceed smooth glass scrape: stone={rms_stone}, glass={rms_glass}"
        );
    }

    #[test]
    fn occlusion_low_pass_attenuates_high_frequencies_and_level() {
        let render_with_occlusion = |occ: f32| -> Vec<f32> {
            let mut graph =
                ModalAudioGraph::default_collision_graph(DEFAULT_SAMPLE_RATE_HZ, 512).unwrap();
            graph.dispatch_collision(&CollisionAudioEvent {
                surface_a: AudioMaterialSurface::Glass,
                surface_b: AudioMaterialSurface::Wood,
                impulse_ns: 30.0,
                slide_speed_mps: 0.0,
                world_pos: [0.0, 0.0, -1.0],
                occlusion_factor: occ,
            });
            let mut l = vec![0.0_f32; 512];
            let mut r = vec![0.0_f32; 512];
            let mut mono = Vec::with_capacity(2048);
            for _ in 0..4 {
                graph.process_block(&mut l, &mut r).unwrap();
                for i in 0..512 {
                    mono.push(0.5 * (l[i] + r[i]));
                }
            }
            mono
        };

        let open_buf = render_with_occlusion(0.0);
        let occ_buf = render_with_occlusion(0.85);

        let open_rms = rms(&open_buf);
        let occ_rms = rms(&occ_buf);
        assert!(
            occ_rms < open_rms * 0.50,
            "occlusion should attenuate level: open={open_rms}, occluded={occ_rms}"
        );

        let open_centroid = spectral_centroid_hz(&open_buf, DEFAULT_SAMPLE_RATE_HZ);
        let occ_centroid = spectral_centroid_hz(&occ_buf, DEFAULT_SAMPLE_RATE_HZ);
        assert!(
            occ_centroid < open_centroid * 0.75,
            "occlusion LPF should lower spectral centroid: open={open_centroid:.1} Hz, occ={occ_centroid:.1} Hz"
        );
    }

    #[test]
    fn deterministic_bit_exact_pcm_and_zero_nan_limiter() {
        let run_sequence = || -> (Vec<u32>, Vec<u32>) {
            let mut graph =
                ModalAudioGraph::default_collision_graph(DEFAULT_SAMPLE_RATE_HZ, 256).unwrap();
            let events = [
                CollisionAudioEvent {
                    surface_a: AudioMaterialSurface::Wood,
                    surface_b: AudioMaterialSurface::WetAsphalt,
                    impulse_ns: 14.0,
                    slide_speed_mps: 3.5,
                    world_pos: [-2.0, 0.5, -2.5],
                    occlusion_factor: 0.25,
                },
                CollisionAudioEvent {
                    surface_a: AudioMaterialSurface::Glass,
                    surface_b: AudioMaterialSurface::Steel,
                    impulse_ns: 45.0,
                    slide_speed_mps: 0.0,
                    world_pos: [1.5, 0.0, -1.5],
                    occlusion_factor: 0.1,
                },
            ];

            let mut l = vec![0.0_f32; 256];
            let mut r = vec![0.0_f32; 256];
            let mut bits_l = Vec::new();
            let mut bits_r = Vec::new();

            for ev in &events {
                graph.dispatch_collision(ev);
                for _ in 0..3 {
                    graph.process_block(&mut l, &mut r).unwrap();
                    bits_l.extend(l.iter().map(|s| s.to_bits()));
                    bits_r.extend(r.iter().map(|s| s.to_bits()));
                }
            }
            (bits_l, bits_r)
        };

        let (a_l, a_r) = run_sequence();
        let (b_l, b_r) = run_sequence();
        assert_eq!(a_l, b_l, "left channel PCM must be bit-exact across runs");
        assert_eq!(a_r, b_r, "right channel PCM must be bit-exact across runs");

        // Verify MasterLimiter sanitizes NaN / +Inf / -Inf / +1000.0 spikes without NaN leakage.
        let mut graph = ModalAudioGraph::new(DEFAULT_SAMPLE_RATE_HZ, 64);
        let lim = graph.add_node(AudioNodeKind::MasterLimiter);
        graph.set_limiter_ceiling(lim, 0.90).unwrap();
        graph.compile().unwrap();

        let mut test_l = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1000.0, -500.0, 0.5];
        let mut test_r = vec![-1000.0, f32::NAN, 250.0, f32::NEG_INFINITY, f32::INFINITY, -0.5];
        graph
            .sanitize_and_limit_stereo(lim, &mut test_l, &mut test_r)
            .unwrap();

        for (&l, &r) in test_l.iter().zip(test_r.iter()) {
            assert!(l.is_finite() && (-0.90..=0.90).contains(&l), "bad L sample: {l}");
            assert!(r.is_finite() && (-0.90..=0.90).contains(&r), "bad R sample: {r}");
        }
    }

    #[test]
    fn all_seven_surfaces_have_valid_modal_specs_and_bounded_impacts() {
        for surface in AudioMaterialSurface::ALL {
            assert!(surface.base_frequency_hz() >= 100.0);
            assert!((0.0..=1.0).contains(&surface.hardness()));
            assert!((0.0..=1.0).contains(&surface.contact_roll_roughness()));

            let modes = surface.modal_modes();
            for m in &modes {
                assert!(m.freq_ratio >= 1.0 && m.quality_factor > 1.0 && m.amplitude > 0.0);
            }

            let mut graph =
                ModalAudioGraph::default_collision_graph(DEFAULT_SAMPLE_RATE_HZ, 256).unwrap();
            graph.dispatch_collision(&CollisionAudioEvent {
                surface_a: surface,
                surface_b: surface,
                impulse_ns: 22.0,
                slide_speed_mps: 0.0,
                world_pos: [0.0, 0.0, -1.0],
                occlusion_factor: 0.0,
            });
            let mut l = vec![0.0_f32; 256];
            let mut r = vec![0.0_f32; 256];
            graph.process_block(&mut l, &mut r).unwrap();

            let peak = l
                .iter()
                .chain(r.iter())
                .fold(0.0_f32, |acc, &s| acc.max(s.abs()));
            assert!(
                peak > 1e-3 && peak <= 1.0,
                "surface {surface:?} produced out-of-range peak {peak}"
            );
        }
    }
}
