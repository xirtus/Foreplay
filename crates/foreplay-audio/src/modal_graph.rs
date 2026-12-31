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
    AcousticOcclusionFilter, AcousticOcclusionState, MODAL_MODE_COUNT, ModalModeSpec,
    ModalResonatorBank, SurfaceMaterialModalPreset,
};
use crate::spatial3d::AudioListener3D;
use bevy_math::Vec3;
use foreplay_core::causal_field::{
    ResponseCard, ResponseCardId, ResponseEnv, ResponseEvaluation, ResponsePalette,
    WorldFieldCell32,
};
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
    if val.is_finite() { val } else { fallback }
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
                ModalModeSpec {
                    freq_ratio: 1.00,
                    quality_factor: 18.0,
                    amplitude: 0.46,
                },
                ModalModeSpec {
                    freq_ratio: 1.38,
                    quality_factor: 16.0,
                    amplitude: 0.38,
                },
                ModalModeSpec {
                    freq_ratio: 1.94,
                    quality_factor: 14.0,
                    amplitude: 0.30,
                },
                ModalModeSpec {
                    freq_ratio: 2.62,
                    quality_factor: 12.0,
                    amplitude: 0.22,
                },
                ModalModeSpec {
                    freq_ratio: 3.45,
                    quality_factor: 10.5,
                    amplitude: 0.16,
                },
                ModalModeSpec {
                    freq_ratio: 4.30,
                    quality_factor: 9.0,
                    amplitude: 0.11,
                },
                ModalModeSpec {
                    freq_ratio: 5.55,
                    quality_factor: 7.5,
                    amplitude: 0.08,
                },
                ModalModeSpec {
                    freq_ratio: 7.10,
                    quality_factor: 6.5,
                    amplitude: 0.05,
                },
            ],
            Self::WetAsphalt => [
                ModalModeSpec {
                    freq_ratio: 1.00,
                    quality_factor: 7.0,
                    amplitude: 0.50,
                },
                ModalModeSpec {
                    freq_ratio: 1.48,
                    quality_factor: 6.2,
                    amplitude: 0.35,
                },
                ModalModeSpec {
                    freq_ratio: 2.12,
                    quality_factor: 5.6,
                    amplitude: 0.24,
                },
                ModalModeSpec {
                    freq_ratio: 2.95,
                    quality_factor: 5.0,
                    amplitude: 0.17,
                },
                ModalModeSpec {
                    freq_ratio: 4.05,
                    quality_factor: 4.5,
                    amplitude: 0.12,
                },
                ModalModeSpec {
                    freq_ratio: 5.35,
                    quality_factor: 4.0,
                    amplitude: 0.08,
                },
                ModalModeSpec {
                    freq_ratio: 7.20,
                    quality_factor: 3.6,
                    amplitude: 0.05,
                },
                ModalModeSpec {
                    freq_ratio: 9.40,
                    quality_factor: 3.2,
                    amplitude: 0.03,
                },
            ],
            Self::Foliage => [
                ModalModeSpec {
                    freq_ratio: 1.00,
                    quality_factor: 4.5,
                    amplitude: 0.44,
                },
                ModalModeSpec {
                    freq_ratio: 1.63,
                    quality_factor: 4.0,
                    amplitude: 0.36,
                },
                ModalModeSpec {
                    freq_ratio: 2.48,
                    quality_factor: 3.6,
                    amplitude: 0.28,
                },
                ModalModeSpec {
                    freq_ratio: 3.71,
                    quality_factor: 3.3,
                    amplitude: 0.22,
                },
                ModalModeSpec {
                    freq_ratio: 5.15,
                    quality_factor: 3.0,
                    amplitude: 0.16,
                },
                ModalModeSpec {
                    freq_ratio: 6.80,
                    quality_factor: 2.8,
                    amplitude: 0.12,
                },
                ModalModeSpec {
                    freq_ratio: 8.95,
                    quality_factor: 2.5,
                    amplitude: 0.08,
                },
                ModalModeSpec {
                    freq_ratio: 11.40,
                    quality_factor: 2.2,
                    amplitude: 0.05,
                },
            ],
        }
    }

    /// Combined surface contact roughness in `0.05..=1.0` for a pair of contacting materials.
    #[must_use]
    pub fn combined_roughness(self, other: Self) -> f32 {
        (0.5 * (self.contact_roll_roughness() + other.contact_roll_roughness())).clamp(0.05, 1.0)
    }

    /// Map a [`ResponseCardId`] from `foreplay_core::causal_field` onto the closest [`AudioMaterialSurface`].
    #[must_use]
    pub const fn from_response_card_id(id: ResponseCardId) -> Self {
        match id {
            ResponseCardId::Granite => Self::Stone,
            ResponseCardId::WetBasalt | ResponseCardId::WetSlush | ResponseCardId::MuddyLoam => {
                Self::WetAsphalt
            }
            ResponseCardId::DryPineNeedles | ResponseCardId::PowderSnow => Self::Foliage,
            ResponseCardId::DryTimber | ResponseCardId::CharredWood => Self::Wood,
            ResponseCardId::SeaFoamWater => Self::WaterSplash,
        }
    }

    /// Canonical [`ResponseCardId`] associated with this [`AudioMaterialSurface`].
    #[must_use]
    pub const fn response_card_id(self) -> ResponseCardId {
        match self {
            Self::Wood => ResponseCardId::DryTimber,
            Self::Stone | Self::Steel | Self::Glass => ResponseCardId::Granite,
            Self::WaterSplash => ResponseCardId::SeaFoamWater,
            Self::WetAsphalt => ResponseCardId::WetBasalt,
            Self::Foliage => ResponseCardId::DryPineNeedles,
        }
    }

    /// Resolve the active [`AudioMaterialSurface`] from a live [`WorldFieldCell32`],
    /// accounting for phase transitions (standing water, mud/slush saturation, charring).
    #[must_use]
    pub fn from_causal_cell(cell: &WorldFieldCell32) -> Self {
        if cell.water_depth_m() > 0.08 || cell.liquid_fraction() > 0.85 {
            return Self::WaterSplash;
        }
        if cell.carbonization() > 0.55 {
            return Self::Wood;
        }
        let base = ResponseCardId::from_u16(cell.response_palette_id())
            .map_or(Self::Stone, Self::from_response_card_id);
        if base == Self::Stone && cell.moisture() > 0.65 {
            Self::WetAsphalt
        } else {
            base
        }
    }

    /// Calibrated 8-mode spectral partial ratios and quality factors for a [`ResponseCardId`].
    #[must_use]
    pub fn modal_modes_for_card(self, card_id: u16) -> [ModalModeSpec; MODAL_MODE_COUNT] {
        match ResponseCardId::from_u16(card_id) {
            Some(ResponseCardId::PowderSnow) => [
                ModalModeSpec {
                    freq_ratio: 1.00,
                    quality_factor: 11.0,
                    amplitude: 0.44,
                },
                ModalModeSpec {
                    freq_ratio: 1.54,
                    quality_factor: 9.8,
                    amplitude: 0.36,
                },
                ModalModeSpec {
                    freq_ratio: 2.32,
                    quality_factor: 8.6,
                    amplitude: 0.28,
                },
                ModalModeSpec {
                    freq_ratio: 3.38,
                    quality_factor: 7.4,
                    amplitude: 0.22,
                },
                ModalModeSpec {
                    freq_ratio: 4.75,
                    quality_factor: 6.4,
                    amplitude: 0.16,
                },
                ModalModeSpec {
                    freq_ratio: 6.40,
                    quality_factor: 5.5,
                    amplitude: 0.12,
                },
                ModalModeSpec {
                    freq_ratio: 8.30,
                    quality_factor: 4.8,
                    amplitude: 0.08,
                },
                ModalModeSpec {
                    freq_ratio: 10.60,
                    quality_factor: 4.2,
                    amplitude: 0.05,
                },
            ],
            Some(ResponseCardId::WetSlush) | Some(ResponseCardId::MuddyLoam) => [
                ModalModeSpec {
                    freq_ratio: 1.00,
                    quality_factor: 8.5,
                    amplitude: 0.50,
                },
                ModalModeSpec {
                    freq_ratio: 1.44,
                    quality_factor: 7.2,
                    amplitude: 0.34,
                },
                ModalModeSpec {
                    freq_ratio: 2.08,
                    quality_factor: 6.2,
                    amplitude: 0.24,
                },
                ModalModeSpec {
                    freq_ratio: 2.90,
                    quality_factor: 5.4,
                    amplitude: 0.17,
                },
                ModalModeSpec {
                    freq_ratio: 3.92,
                    quality_factor: 4.6,
                    amplitude: 0.11,
                },
                ModalModeSpec {
                    freq_ratio: 5.20,
                    quality_factor: 4.0,
                    amplitude: 0.07,
                },
                ModalModeSpec {
                    freq_ratio: 6.80,
                    quality_factor: 3.5,
                    amplitude: 0.04,
                },
                ModalModeSpec {
                    freq_ratio: 8.70,
                    quality_factor: 3.0,
                    amplitude: 0.02,
                },
            ],
            Some(ResponseCardId::CharredWood) => [
                ModalModeSpec {
                    freq_ratio: 1.00,
                    quality_factor: 22.0,
                    amplitude: 0.44,
                },
                ModalModeSpec {
                    freq_ratio: 1.78,
                    quality_factor: 19.0,
                    amplitude: 0.36,
                },
                ModalModeSpec {
                    freq_ratio: 2.84,
                    quality_factor: 16.0,
                    amplitude: 0.28,
                },
                ModalModeSpec {
                    freq_ratio: 4.12,
                    quality_factor: 13.5,
                    amplitude: 0.21,
                },
                ModalModeSpec {
                    freq_ratio: 5.65,
                    quality_factor: 11.5,
                    amplitude: 0.15,
                },
                ModalModeSpec {
                    freq_ratio: 7.35,
                    quality_factor: 9.8,
                    amplitude: 0.10,
                },
                ModalModeSpec {
                    freq_ratio: 9.10,
                    quality_factor: 8.4,
                    amplitude: 0.07,
                },
                ModalModeSpec {
                    freq_ratio: 11.20,
                    quality_factor: 7.2,
                    amplitude: 0.04,
                },
            ],
            _ => self.modal_modes(),
        }
    }

    /// Evaluate unified zero-WAV CausalField modal synthesis parameters for this explicit
    /// [`AudioMaterialSurface`] combined with a live [`WorldFieldCell32`] and [`ResponseCard`].
    #[must_use]
    pub fn causal_params(
        self,
        cell: &WorldFieldCell32,
        card: &ResponseCard,
        env: &ResponseEnv,
    ) -> CausalModalSurfaceParams {
        let reference_f0_hz = (self.base_frequency_hz()
            * (0.65 + 0.35 * card.gpu.acoustic_modal[0]))
            .clamp(35.0, 2400.0);
        build_causal_modal_params(self, reference_f0_hz, cell, card, env)
    }

    /// Evaluate unified zero-WAV CausalField modal synthesis parameters directly from a
    /// [`WorldFieldCell32`] and [`ResponsePalette`] (selecting both surface and calibrated `f_{0,0}`).
    #[must_use]
    pub fn causal_params_from_cell(
        cell: &WorldFieldCell32,
        palette: &ResponsePalette,
        env: &ResponseEnv,
    ) -> CausalModalSurfaceParams {
        let surface = Self::from_causal_cell(cell);
        let card = palette.get(cell.response_palette_id());
        let reference_f0_hz = (280.0 * card.gpu.acoustic_modal[0]).clamp(35.0, 2400.0);
        build_causal_modal_params(surface, reference_f0_hz, cell, card, env)
    }
}

/// Zero-WAV CausalField modal & granular crunch parameters derived from
/// [`WorldFieldCell32`], [`ResponseCard`], and [`ResponseEvaluation`].
#[derive(Clone, Copy, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct CausalModalSurfaceParams {
    pub surface: AudioMaterialSurface,
    pub card_id: u16,
    pub evaluation: ResponseEvaluation,
    /// Uncompacted / zero-frost reference fundamental `f_{0,0}` (Hz).
    pub reference_f0_hz: f32,
    /// Shifted center fundamental `f_0(comp, T) = f_{0,0} * (0.75 + 0.55 * comp) * (1.0 + 0.35 * frost)`.
    pub shifted_f0_hz: f32,
    pub compaction: f32,
    pub temperature_c: f32,
    pub frost_stiffness: f32,
    pub liquid_fraction: f32,
    pub moisture: f32,
    pub looseness: f32,
    pub carbonization: f32,
    pub crunch_grain_rate: f32,
    pub hardness: f32,
    pub roughness: f32,
}

impl CausalModalSurfaceParams {
    /// Poisson granular crunch impulse rate `lambda = slip_speed * looseness * crunch_grain_rate`
    /// (scaled into Hz via [`CAUSAL_CRUNCH_GRAIN_HZ_SCALE`]).
    #[must_use]
    pub fn poisson_impulse_rate_hz(&self, slip_speed_mps: f32) -> f32 {
        ContinuousScrapeState::compute_poisson_crunch_rate_hz(
            slip_speed_mps,
            self.looseness,
            self.crunch_grain_rate,
        )
    }

    /// Raw dimensionless Poisson rate product `slip_speed * looseness * crunch_grain_rate`.
    #[must_use]
    pub fn raw_poisson_lambda(&self, slip_speed_mps: f32) -> f32 {
        sanitize_f32(slip_speed_mps, 0.0).max(0.0) * self.looseness * self.crunch_grain_rate
    }
}

fn build_causal_modal_params(
    surface: AudioMaterialSurface,
    reference_f0_hz: f32,
    cell: &WorldFieldCell32,
    card: &ResponseCard,
    env: &ResponseEnv,
) -> CausalModalSurfaceParams {
    let u = cell.unpack_all();
    let evaluation = card.evaluate(cell, env);
    let comp = sanitize_f32(u.compaction, 0.5).clamp(0.0, 1.0);
    let temp = sanitize_f32(u.temperature_c, 15.0);
    let frost = ((-temp) / 15.0).clamp(0.0, 1.0);
    let liq = sanitize_f32(u.liquid_fraction, 0.0).clamp(0.0, 1.0);
    let moist = sanitize_f32(u.moisture, 0.0).clamp(0.0, 1.0);
    let loose = sanitize_f32(u.looseness, 0.0).clamp(0.0, 1.0);
    let char_f = sanitize_f32(u.carbonization, 0.0).clamp(0.0, 1.0);

    let shifted_f0_hz = reference_f0_hz * (0.75 + 0.55 * comp) * (1.0 + 0.35 * frost);
    let crunch_grain_rate = card.gpu.acoustic_modal[3].max(0.0);
    let hardness = (surface.hardness() * (0.65 + 0.35 * comp + 0.25 * frost) * (1.0 - 0.55 * liq)
        + 0.20 * char_f)
        .clamp(0.05, 1.0);
    let roughness =
        (surface.contact_roll_roughness() * (0.55 + 0.65 * loose) + 0.25 * char_f).clamp(0.05, 1.0);

    CausalModalSurfaceParams {
        surface,
        card_id: card.id,
        evaluation,
        reference_f0_hz,
        shifted_f0_hz,
        compaction: comp,
        temperature_c: temp,
        frost_stiffness: frost,
        liquid_fraction: liq,
        moisture: moist,
        looseness: loose,
        carbonization: char_f,
        crunch_grain_rate,
        hardness,
        roughness,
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

/// Scale factor converting dimensionless `slip_speed * looseness * crunch_grain_rate`
/// into real-time 48 kHz granular crunch impulse rate in Hz.
pub const CAUSAL_CRUNCH_GRAIN_HZ_SCALE: f32 = 45.0;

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
            bank_b: ModalResonatorBank::new(
                sample_rate,
                AudioMaterialSurface::Stone.modal_preset(),
            ),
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

        let scale_a =
            sanitize_f32(size_scale_a, 1.0).clamp(0.2, 5.0) * surface_a.preset_size_scale();
        let scale_b =
            sanitize_f32(size_scale_b, 1.0).clamp(0.2, 5.0) * surface_b.preset_size_scale();

        self.bank_a.trigger_impact(vel, scale_a);
        self.bank_b.trigger_impact(vel * 0.65, scale_b);
    }

    fn trigger_causal(&mut self, params: &CausalModalSurfaceParams, strike_velocity: f32) {
        let vel = sanitize_f32(strike_velocity, 0.0).clamp(0.0, 1.0);
        if vel <= 1e-5 {
            return;
        }
        self.surface_a = params.surface;
        self.surface_b = params.surface;
        let specs = params.surface.modal_modes_for_card(params.card_id);
        self.bank_a.trigger_causal_impact(
            params.reference_f0_hz,
            &specs,
            params.compaction,
            params.temperature_c,
            params.liquid_fraction,
            params.evaluation.wetness,
            params.evaluation.q_damp,
            params.hardness,
            vel,
        );
        self.bank_b.trigger_causal_impact(
            params.reference_f0_hz * 1.18,
            &specs,
            params.compaction,
            params.temperature_c,
            params.liquid_fraction,
            params.evaluation.wetness,
            params.evaluation.q_damp,
            params.hardness,
            vel * 0.55,
        );
    }

    fn update_causal(&mut self, params: &CausalModalSurfaceParams, brightness: f32) {
        self.surface_a = params.surface;
        self.surface_b = params.surface;
        let specs = params.surface.modal_modes_for_card(params.card_id);
        self.bank_a.configure_causal_modes(
            params.reference_f0_hz,
            &specs,
            params.compaction,
            params.temperature_c,
            params.liquid_fraction,
            params.evaluation.wetness,
            params.evaluation.q_damp,
            brightness,
        );
        self.bank_b.configure_causal_modes(
            params.reference_f0_hz * 1.18,
            &specs,
            params.compaction,
            params.temperature_c,
            params.liquid_fraction,
            params.evaluation.wetness,
            params.evaluation.q_damp,
            brightness,
        );
    }

    fn process(&mut self, in_l: &[f32], in_r: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        const CHUNK: usize = 128;
        let mut buf_a = [0.0_f32; CHUNK];
        let mut buf_b = [0.0_f32; CHUNK];
        let total = out_l.len();
        let mut offset = 0usize;
        while offset < total {
            let n = (total - offset).min(CHUNK);
            self.bank_a.process_block(&mut buf_a[..n]);
            self.bank_b.process_block(&mut buf_b[..n]);
            let il = &in_l[offset..offset + n];
            let ir = &in_r[offset..offset + n];
            let ol = &mut out_l[offset..offset + n];
            let or = &mut out_r[offset..offset + n];
            for i in 0..n {
                let mono = (0.65 * buf_a[i] + 0.35 * buf_b[i]).clamp(-1.0, 1.0);
                ol[i] = sanitize_f32(il[i], 0.0) + mono;
                or[i] = sanitize_f32(ir[i], 0.0) + mono;
            }
            offset += n;
        }
    }

    fn is_silent(&self) -> bool {
        self.bank_a.is_silent(1e-7) && self.bank_b.is_silent(1e-7)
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

/// Resolved material coefficients for granular contact audio. A solver can
/// provide these directly when it integrates a patch over several materials.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausalScrapeMaterial {
    pub surface: AudioMaterialSurface,
    pub card_id: u16,
    pub reference_f0_hz: f32,
    pub compaction: f32,
    pub temperature_c: f32,
    pub liquid_fraction: f32,
    pub wetness: f32,
    pub q_damp: f32,
    pub looseness: f32,
    pub crunch_grain_rate: f32,
    pub roughness: f32,
}

impl From<&CausalModalSurfaceParams> for CausalScrapeMaterial {
    fn from(params: &CausalModalSurfaceParams) -> Self {
        Self {
            surface: params.surface,
            card_id: params.card_id,
            reference_f0_hz: params.reference_f0_hz,
            compaction: params.compaction,
            temperature_c: params.temperature_c,
            liquid_fraction: params.liquid_fraction,
            wetness: params.evaluation.wetness,
            q_damp: params.evaluation.q_damp,
            looseness: params.looseness,
            crunch_grain_rate: params.crunch_grain_rate,
            roughness: params.roughness,
        }
    }
}

/// Continuous contact friction, rolling asperity, and CausalField Poisson granular crunch synthesizer.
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
    causal_bank: ModalResonatorBank,
    causal_mode: bool,
    causal_params: Option<CausalScrapeMaterial>,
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
            causal_bank: ModalResonatorBank::new(
                sample_rate,
                SurfaceMaterialModalPreset::HollowWood,
            ),
            causal_mode: false,
            causal_params: None,
            rng: DeterministicRng::new(0x5343_5241_5045_5F31),
        };
        state.reconfigure_filters();
        state
    }

    #[inline]
    fn compute_poisson_crunch_rate_hz(
        slip_speed_mps: f32,
        looseness: f32,
        crunch_grain_rate: f32,
    ) -> f32 {
        let speed = sanitize_f32(slip_speed_mps, 0.0).max(0.0);
        let loose = sanitize_f32(looseness, 0.0).clamp(0.0, 1.0);
        let rate = sanitize_f32(crunch_grain_rate, 0.0).max(0.0);
        (speed * loose * rate * CAUSAL_CRUNCH_GRAIN_HZ_SCALE).clamp(0.0, 4_000.0)
    }

    fn set_contact(
        &mut self,
        surface_a: AudioMaterialSurface,
        surface_b: AudioMaterialSurface,
        slide_speed_mps: f32,
    ) {
        self.causal_mode = false;
        self.surface_a = surface_a;
        self.surface_b = surface_b;
        self.target_speed_mps = sanitize_f32(slide_speed_mps, 0.0).clamp(0.0, 60.0);
        self.reconfigure_filters();
    }

    fn set_causal_contact(&mut self, params: &CausalModalSurfaceParams, slide_speed_mps: f32) {
        self.set_scrape_material(params.into(), slide_speed_mps);
    }

    fn set_scrape_material(&mut self, params: CausalScrapeMaterial, slide_speed_mps: f32) {
        self.causal_mode = true;
        self.causal_params = Some(params);
        self.surface_a = params.surface;
        self.surface_b = params.surface;
        self.target_speed_mps = sanitize_f32(slide_speed_mps, 0.0).clamp(0.0, 60.0);

        let vel_norm = (1.0 - (-self.target_speed_mps / 8.0).exp()).clamp(0.0, 1.0);
        let specs = params.surface.modal_modes_for_card(params.card_id);
        self.causal_bank.configure_causal_modes(
            params.reference_f0_hz,
            &specs,
            params.compaction,
            params.temperature_c,
            params.liquid_fraction,
            params.wetness,
            params.q_damp,
            (0.25 + 0.75 * vel_norm).clamp(0.2, 1.0),
        );

        let frost = ((-params.temperature_c) / 15.0).clamp(0.0, 1.0);
        let f_lo =
            params.reference_f0_hz * (0.75 + 0.55 * params.compaction) * (1.0 + 0.35 * frost);
        let f_hi = f_lo * specs[2].freq_ratio;
        let q_scale = 1.0 / (1.0 + 2.8 * params.liquid_fraction);
        let q_lo = (specs[0].quality_factor * 0.25 * q_scale).clamp(1.2, 18.0);
        let q_hi = (specs[2].quality_factor * 0.22 * q_scale).clamp(1.2, 16.0);
        self.mode_lo.configure(f_lo, q_lo, self.sample_rate);
        self.mode_hi.configure(f_hi, q_hi, self.sample_rate);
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
        let slew = 0.012_f32;
        let dt = 1.0 / self.sample_rate;

        if let Some(params) = self.causal_params.filter(|_| self.causal_mode) {
            const CHUNK: usize = 128;
            let frost = ((-params.temperature_c) / 15.0).clamp(0.0, 1.0);
            let grain_amp = (0.45 + 0.55 * (1.0 - params.liquid_fraction))
                * (0.45 + 0.55 * params.compaction + 0.25 * frost)
                * 1.85;
            let grit_scale = 0.08 + 0.32 * params.roughness + 0.14 * params.liquid_fraction;
            let sheen_scale = 0.15 + 0.35 * params.liquid_fraction;

            let mut exc_buf = [0.0_f32; CHUNK];
            let mut modal_buf = [0.0_f32; CHUNK];
            let mut sheen_buf = [0.0_f32; CHUNK];
            let mut active = [false; CHUNK];

            let total = out_l.len();
            let mut offset = 0usize;
            while offset < total {
                let n = (total - offset).min(CHUNK);
                for s in 0..n {
                    self.smoothed_speed += slew * (self.target_speed_mps - self.smoothed_speed);
                    if self.smoothed_speed > 0.005 {
                        let vel_norm = 1.0 - (-self.smoothed_speed / 8.0).exp();
                        let lambda_hz = Self::compute_poisson_crunch_rate_hz(
                            self.smoothed_speed,
                            params.looseness,
                            params.crunch_grain_rate,
                        );
                        let p_impulse = (1.0 - (-lambda_hz * dt).exp()).clamp(0.0, 0.999);
                        let poisson_imp = if self.rng.next_unit_f32() < p_impulse {
                            self.rng.next_bipolar_f32() * grain_amp
                        } else {
                            0.0
                        };
                        let micro_grit = self.rng.next_bipolar_f32() * grit_scale;
                        let exc = (poisson_imp + micro_grit) * vel_norm;
                        exc_buf[s] = exc;
                        let formant_lo = self.mode_lo.process(exc);
                        let formant_hi = self.mode_hi.process(exc);
                        sheen_buf[s] = (0.55 * formant_lo + 0.45 * formant_hi) * sheen_scale;
                        active[s] = true;
                    } else {
                        exc_buf[s] = 0.0;
                        active[s] = false;
                    }
                }
                self.causal_bank
                    .process_block_with_excitation(&exc_buf[..n], &mut modal_buf[..n]);
                let il = &in_l[offset..offset + n];
                let ir = &in_r[offset..offset + n];
                let ol = &mut out_l[offset..offset + n];
                let or = &mut out_r[offset..offset + n];
                for s in 0..n {
                    let sample = if active[s] {
                        crate::fast_tanh_f32(0.82 * modal_buf[s] + 0.30 * sheen_buf[s])
                            .clamp(-1.0, 1.0)
                    } else if modal_buf[s].abs() < 1e-6 {
                        0.0
                    } else {
                        modal_buf[s]
                    };
                    ol[s] = sanitize_f32(il[s], 0.0) + sample;
                    or[s] = sanitize_f32(ir[s], 0.0) + sample;
                }
                offset += n;
            }
            return;
        }

        let roughness = self.surface_a.combined_roughness(self.surface_b);
        for i in 0..out_l.len() {
            self.smoothed_speed += slew * (self.target_speed_mps - self.smoothed_speed);
            let sample = if self.smoothed_speed > 0.005 {
                let vel_norm = 1.0 - (-self.smoothed_speed / 8.0).exp();
                // Monotonic saturating velocity drive in (0.0, 1.0)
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
                crate::fast_tanh_f32(raw).clamp(-1.0, 1.0)
            } else if self.causal_mode {
                let tail = self.causal_bank.process_sample_with_excitation(0.0);
                if tail.abs() < 1e-6 { 0.0 } else { tail }
            } else {
                0.0
            };

            out_l[i] = sanitize_f32(in_l[i], 0.0) + sample;
            out_r[i] = sanitize_f32(in_r[i], 0.0) + sample;
        }
    }

    fn is_silent(&self) -> bool {
        self.target_speed_mps <= 0.0
            && self.smoothed_speed <= 0.005
            && (!self.causal_mode || self.causal_bank.is_silent(1e-7))
    }

    fn reset(&mut self) {
        self.target_speed_mps = 0.0;
        self.smoothed_speed = 0.0;
        self.grain_phase = 0.0;
        self.mode_lo.reset();
        self.mode_hi.reset();
        self.causal_bank.reset();
    }
}

/// Continuous excitation from a solved, loaded contact. Set to `None` on loss
/// of support to silence the lane and clear its resonator tails.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausalScrapeContact {
    pub material: CausalScrapeMaterial,
    pub slip_speed_mps: f32,
    pub gain: f32,
}

impl CausalScrapeContact {
    /// Whether this solved contact can excite continuous feedback.
    #[must_use]
    pub fn is_excited(&self) -> bool {
        self.slip_speed_mps.is_finite()
            && self.slip_speed_mps > 0.005
            && self.gain.is_finite()
            && self.gain > 0.0
    }
}

/// Allocation-free mono voice for feeding a native mixer from solved contacts.
#[derive(Clone, Debug)]
pub struct CausalScrapeVoice {
    state: ContinuousScrapeState,
    contact: Option<CausalScrapeContact>,
}

impl CausalScrapeVoice {
    #[must_use]
    pub fn new(sample_rate: u32, seed: u64) -> Self {
        let mut state = ContinuousScrapeState::new(sample_rate.max(8_000) as f32);
        state.rng = DeterministicRng::new(seed);
        Self {
            state,
            contact: None,
        }
    }

    pub fn set_contact(&mut self, contact: Option<CausalScrapeContact>) {
        let contact = contact.filter(CausalScrapeContact::is_excited);
        if contact != self.contact {
            if let Some(contact) = contact {
                self.state
                    .set_scrape_material(contact.material, contact.slip_speed_mps);
            } else {
                self.state.reset();
            }
            self.contact = contact;
        }
    }

    pub fn next_sample(&mut self) -> f32 {
        let Some(contact) = self.contact else {
            return 0.0;
        };
        let mut left = [0.0];
        let mut right = [0.0];
        self.state.process(&[0.0], &[0.0], &mut left, &mut right);
        left[0] * contact.gain.min(1.0)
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
    quiet: bool,
}

impl LowPassOcclusionState {
    fn new(sample_rate: f32) -> Self {
        Self {
            stage1_l: AcousticOcclusionFilter::new(sample_rate),
            stage1_r: AcousticOcclusionFilter::new(sample_rate),
            stage2_l: AcousticOcclusionFilter::new(sample_rate),
            stage2_r: AcousticOcclusionFilter::new(sample_rate),
            occlusion_factor: 0.0,
            quiet: true,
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
                wall_count: if occ > 0.65 { 2 } else { u8::from(occ > 0.25) },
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
        self.quiet = false;
    }

    fn mark_silent_if_drained(&mut self, out_l: &[f32], out_r: &[f32]) -> bool {
        let peak = out_l
            .iter()
            .chain(out_r.iter())
            .fold(0.0_f32, |m, &s| m.max(s.abs()));
        if peak <= 1e-8 {
            self.stage1_l.reset();
            self.stage1_r.reset();
            self.stage2_l.reset();
            self.stage2_r.reset();
            self.quiet = true;
            true
        } else {
            false
        }
    }

    fn reset(&mut self) {
        self.occlusion_factor = 0.0;
        self.quiet = true;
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
    silent_frames: usize,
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
            silent_frames: DOPPLER_DELAY_CAPACITY,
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
        self.silent_frames = 0;
    }

    fn reset(&mut self) {
        self.delay_l.fill(0.0);
        self.delay_r.fill(0.0);
        self.write_pos = 0;
        self.smoothed_delay_frames = 4.0;
        self.smoothed_gain_l = FRAC_PI_4.cos();
        self.smoothed_gain_r = FRAC_PI_4.sin();
        self.initialized = false;
        self.silent_frames = DOPPLER_DELAY_CAPACITY;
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
                self.envelope =
                    self.attack_coeff * self.envelope + (1.0 - self.attack_coeff) * peak;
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
            let lim_l = crate::fast_tanh_f32(l * gain / ceil) * ceil;
            let lim_r = crate::fast_tanh_f32(r * gain / ceil) * ceil;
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
    ContinuousScrapeNode(Box<ContinuousScrapeState>),
    LowPassOcclusionFilter(LowPassOcclusionState),
    StereoPannerDoppler(StereoPannerDopplerState),
    MasterLimiter(MasterLimiterState),
}

impl NodeRuntime {
    fn can_skip_silent(&self) -> bool {
        match self {
            Self::ModalImpactVoice(s) => s.is_silent(),
            Self::ContinuousScrapeNode(s) => s.is_silent(),
            Self::LowPassOcclusionFilter(s) => s.quiet,
            Self::StereoPannerDoppler(s) => s.silent_frames >= DOPPLER_DELAY_CAPACITY,
            Self::MasterLimiter(s) => s.envelope <= 1e-7,
        }
    }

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
    out_silent: bool,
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
                NodeRuntime::ContinuousScrapeNode(Box::new(ContinuousScrapeState::new(sr)))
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
            out_silent: true,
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

    /// Route a zero-WAV CausalField surface contact across all compatible nodes in the graph:
    /// - Evaluates [`CausalModalSurfaceParams`] from `(cell, card, env)`
    /// - Triggers [`AudioNodeKind::ModalImpactVoice`] with compaction/frost-shifted modal
    ///   frequencies and liquid-damped $Q_n$ on non-zero `impulse_ns`
    /// - Drives [`AudioNodeKind::ContinuousScrapeNode`] Poisson granular crunch
    ///   (`lambda = slip_speed * looseness * crunch_grain_rate`) across 8 damped modes
    /// - Updates [`AudioNodeKind::LowPassOcclusionFilter`] & [`AudioNodeKind::StereoPannerDoppler`].
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_causal_contact(
        &mut self,
        cell: &WorldFieldCell32,
        card: &ResponseCard,
        env: &ResponseEnv,
        impulse_ns: f32,
        slide_speed_mps: f32,
        world_pos: [f32; 3],
        occlusion_factor: f32,
    ) -> CausalModalSurfaceParams {
        let surface = AudioMaterialSurface::from_causal_cell(cell);
        let reference_f0_hz = (280.0 * card.gpu.acoustic_modal[0]).clamp(35.0, 2400.0);
        let params = build_causal_modal_params(surface, reference_f0_hz, cell, card, env);
        self.apply_causal_contact_params(
            &params,
            impulse_ns,
            slide_speed_mps,
            world_pos,
            occlusion_factor,
        );
        params
    }

    /// Convenience wrapper over [`Self::dispatch_causal_contact`] that resolves the cell's
    /// [`ResponseCard`] automatically from [`ResponsePalette`].
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_causal_contact_from_palette(
        &mut self,
        cell: &WorldFieldCell32,
        palette: &ResponsePalette,
        env: &ResponseEnv,
        impulse_ns: f32,
        slide_speed_mps: f32,
        world_pos: [f32; 3],
        occlusion_factor: f32,
    ) -> CausalModalSurfaceParams {
        let params = AudioMaterialSurface::causal_params_from_cell(cell, palette, env);
        self.apply_causal_contact_params(
            &params,
            impulse_ns,
            slide_speed_mps,
            world_pos,
            occlusion_factor,
        );
        params
    }

    /// Continuously update modal center frequencies and $Q_n$ damping during a live phase sweep
    /// (`PowderSnow -> WetSlush -> FrozenCrust -> CharredWood -> Granite`) without retriggering
    /// impacts or allocating memory.
    pub fn update_causal_surface(
        &mut self,
        cell: &WorldFieldCell32,
        card: &ResponseCard,
        env: &ResponseEnv,
        slide_speed_mps: f32,
    ) -> CausalModalSurfaceParams {
        let surface = AudioMaterialSurface::from_causal_cell(cell);
        let reference_f0_hz = (280.0 * card.gpu.acoustic_modal[0]).clamp(35.0, 2400.0);
        let params = build_causal_modal_params(surface, reference_f0_hz, cell, card, env);
        let vel_norm =
            (1.0 - (-sanitize_f32(slide_speed_mps, 0.0).max(0.0) / 8.0).exp()).clamp(0.2, 1.0);
        for node in &mut self.nodes {
            match &mut node.runtime {
                NodeRuntime::ModalImpactVoice(voice) => voice.update_causal(&params, vel_norm),
                NodeRuntime::ContinuousScrapeNode(scrape) => {
                    scrape.set_causal_contact(&params, slide_speed_mps);
                }
                _ => {}
            }
        }
        params
    }

    /// Continuously update modal center frequencies and $Q_n$ damping from a [`WorldFieldCell32`]
    /// and [`ResponsePalette`].
    pub fn update_causal_surface_from_palette(
        &mut self,
        cell: &WorldFieldCell32,
        palette: &ResponsePalette,
        env: &ResponseEnv,
        slide_speed_mps: f32,
    ) -> CausalModalSurfaceParams {
        let card = palette.get(cell.response_palette_id());
        self.update_causal_surface(cell, card, env, slide_speed_mps)
    }

    fn apply_causal_contact_params(
        &mut self,
        params: &CausalModalSurfaceParams,
        impulse_ns: f32,
        slide_speed_mps: f32,
        world_pos: [f32; 3],
        occlusion_factor: f32,
    ) {
        let imp = sanitize_f32(impulse_ns, 0.0).max(0.0);
        let strike_vel = if imp <= 1e-6 {
            0.0
        } else {
            (1.0 - (-imp / 18.0).exp()).clamp(0.0, 1.0)
        };
        for node in &mut self.nodes {
            match &mut node.runtime {
                NodeRuntime::ModalImpactVoice(voice) => {
                    if strike_vel > 1e-5 {
                        voice.trigger_causal(params, strike_vel);
                    }
                }
                NodeRuntime::ContinuousScrapeNode(scrape) => {
                    scrape.set_causal_contact(params, slide_speed_mps);
                }
                NodeRuntime::LowPassOcclusionFilter(occ) => {
                    occ.set_occlusion(occlusion_factor);
                }
                NodeRuntime::StereoPannerDoppler(panner) => {
                    panner.set_spatial(world_pos, [0.0, 0.0, 0.0]);
                }
                NodeRuntime::MasterLimiter(_) => {}
            }
        }
    }

    /// Inspect current 8 modal center frequencies (Hz) for a [`AudioNodeKind::ModalImpactVoice`]
    /// or [`AudioNodeKind::ContinuousScrapeNode`] node.
    #[must_use]
    pub fn node_modal_frequencies_hz(&self, id: AudioNodeId) -> Option<[f32; MODAL_MODE_COUNT]> {
        let node = self.nodes.get(id.0)?;
        match &node.runtime {
            NodeRuntime::ModalImpactVoice(v) => Some(v.bank_a.mode_frequencies_hz()),
            NodeRuntime::ContinuousScrapeNode(s) => Some(s.causal_bank.mode_frequencies_hz()),
            _ => None,
        }
    }

    /// Inspect current 8 modal quality factors ($Q_n$) for a [`AudioNodeKind::ModalImpactVoice`]
    /// or [`AudioNodeKind::ContinuousScrapeNode`] node.
    #[must_use]
    pub fn node_modal_quality_factors(&self, id: AudioNodeId) -> Option<[f32; MODAL_MODE_COUNT]> {
        let node = self.nodes.get(id.0)?;
        match &node.runtime {
            NodeRuntime::ModalImpactVoice(v) => Some(v.bank_a.mode_quality_factors()),
            NodeRuntime::ContinuousScrapeNode(s) => Some(s.causal_bank.mode_quality_factors()),
            _ => None,
        }
    }

    /// Inspect current Poisson granular crunch impulse rate (Hz) on a [`AudioNodeKind::ContinuousScrapeNode`].
    #[must_use]
    pub fn node_poisson_crunch_rate_hz(&self, id: AudioNodeId) -> Option<f32> {
        let node = self.nodes.get(id.0)?;
        match &node.runtime {
            NodeRuntime::ContinuousScrapeNode(s) => s.causal_params.map(|p| {
                ContinuousScrapeState::compute_poisson_crunch_rate_hz(
                    s.target_speed_mps,
                    p.looseness,
                    p.crunch_grain_rate,
                )
            }),
            _ => None,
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
            let input_count = self.nodes[node_idx].input_indices.len();
            let mut all_inputs_silent = true;
            for k in 0..input_count {
                let src_idx = self.nodes[node_idx].input_indices[k];
                if !self.nodes[src_idx].out_silent {
                    all_inputs_silent = false;
                    break;
                }
            }

            if all_inputs_silent && self.nodes[node_idx].runtime.can_skip_silent() {
                let node = &mut self.nodes[node_idx];
                if !node.out_silent {
                    node.out_l.fill(0.0);
                    node.out_r.fill(0.0);
                    node.out_silent = true;
                }
                if let NodeRuntime::StereoPannerDoppler(s) = &mut node.runtime {
                    // Re-snap spatial delay & stereo gains from current source/listener when waking.
                    s.initialized = false;
                }
                continue;
            }

            if all_inputs_silent {
                self.scratch_l[..n].fill(0.0);
                self.scratch_r[..n].fill(0.0);
            } else {
                let mut copied = false;
                for k in 0..input_count {
                    let src_idx = self.nodes[node_idx].input_indices[k];
                    if self.nodes[src_idx].out_silent {
                        continue;
                    }
                    let src_l = &self.nodes[src_idx].out_l[..n];
                    let src_r = &self.nodes[src_idx].out_r[..n];
                    if !copied {
                        self.scratch_l[..n].copy_from_slice(src_l);
                        self.scratch_r[..n].copy_from_slice(src_r);
                        copied = true;
                    } else {
                        for i in 0..n {
                            self.scratch_l[i] += src_l[i];
                            self.scratch_r[i] += src_r[i];
                        }
                    }
                }
                if !copied {
                    self.scratch_l[..n].fill(0.0);
                    self.scratch_r[..n].fill(0.0);
                }
            }

            let node = &mut self.nodes[node_idx];
            if all_inputs_silent
                && let NodeRuntime::StereoPannerDoppler(p) = &mut node.runtime
            {
                let prev_silent = p.silent_frames;
                p.process(
                    &self.scratch_l[..n],
                    &self.scratch_r[..n],
                    &mut node.out_l[..n],
                    &mut node.out_r[..n],
                    &self.listener,
                );
                p.silent_frames = prev_silent.saturating_add(n);
                node.out_silent = false;
                continue;
            }
            node.runtime.process(
                &self.scratch_l[..n],
                &self.scratch_r[..n],
                &mut node.out_l[..n],
                &mut node.out_r[..n],
                &self.listener,
            );
            node.out_silent = false;
            if all_inputs_silent {
                match &mut node.runtime {
                    NodeRuntime::LowPassOcclusionFilter(occ) => {
                        if occ.mark_silent_if_drained(&node.out_l[..n], &node.out_r[..n]) {
                            node.out_l.fill(0.0);
                            node.out_r.fill(0.0);
                            node.out_silent = true;
                        }
                    }
                    NodeRuntime::ModalImpactVoice(v) if v.is_silent() => {
                        if node.out_l[..n].iter().all(|&s| s == 0.0)
                            && node.out_r[..n].iter().all(|&s| s == 0.0)
                        {
                            node.out_l.fill(0.0);
                            node.out_r.fill(0.0);
                            node.out_silent = true;
                        }
                    }
                    NodeRuntime::MasterLimiter(lim) if lim.envelope <= 1e-7 => {
                        lim.envelope = 0.0;
                        node.out_l.fill(0.0);
                        node.out_r.fill(0.0);
                        node.out_silent = true;
                    }
                    _ => {}
                }
            }
        }

        if let Some(out_id) = self.output_node {
            let out_node = &self.nodes[out_id.0];
            if out_node.out_silent {
                out_left.fill(0.0);
                out_right.fill(0.0);
            } else {
                out_left.copy_from_slice(&out_node.out_l[..n]);
                out_right.copy_from_slice(&out_node.out_r[..n]);
            }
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
            node.out_silent = true;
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

        let wood_c = spectral_centroid_hz(
            &render_surface(AudioMaterialSurface::Wood),
            DEFAULT_SAMPLE_RATE_HZ,
        );
        let steel_c = spectral_centroid_hz(
            &render_surface(AudioMaterialSurface::Steel),
            DEFAULT_SAMPLE_RATE_HZ,
        );
        let glass_c = spectral_centroid_hz(
            &render_surface(AudioMaterialSurface::Glass),
            DEFAULT_SAMPLE_RATE_HZ,
        );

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
        let measure_scrape_rms =
            |surf_a: AudioMaterialSurface, surf_b: AudioMaterialSurface, speed_mps: f32| -> f32 {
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

        let rms_zero =
            measure_scrape_rms(AudioMaterialSurface::Stone, AudioMaterialSurface::Wood, 0.0);
        let rms_slow =
            measure_scrape_rms(AudioMaterialSurface::Stone, AudioMaterialSurface::Wood, 1.0);
        let rms_med =
            measure_scrape_rms(AudioMaterialSurface::Stone, AudioMaterialSurface::Wood, 6.0);
        let rms_fast = measure_scrape_rms(
            AudioMaterialSurface::Stone,
            AudioMaterialSurface::Wood,
            16.0,
        );

        assert_eq!(rms_zero, 0.0, "stationary contact must be silent");
        assert!(
            rms_zero < rms_slow && rms_slow < rms_med && rms_med < rms_fast,
            "scrape energy must scale monotonically with velocity: slow={rms_slow}, med={rms_med}, fast={rms_fast}"
        );

        let rms_glass = measure_scrape_rms(
            AudioMaterialSurface::Glass,
            AudioMaterialSurface::Glass,
            8.0,
        );
        let rms_stone = measure_scrape_rms(
            AudioMaterialSurface::Stone,
            AudioMaterialSurface::Stone,
            8.0,
        );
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

        let mut test_l = vec![
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1000.0,
            -500.0,
            0.5,
        ];
        let mut test_r = vec![
            -1000.0,
            f32::NAN,
            250.0,
            f32::NEG_INFINITY,
            f32::INFINITY,
            -0.5,
        ];
        graph
            .sanitize_and_limit_stereo(lim, &mut test_l, &mut test_r)
            .unwrap();

        for (&l, &r) in test_l.iter().zip(test_r.iter()) {
            assert!(
                l.is_finite() && (-0.90..=0.90).contains(&l),
                "bad L sample: {l}"
            );
            assert!(
                r.is_finite() && (-0.90..=0.90).contains(&r),
                "bad R sample: {r}"
            );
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

    #[test]
    fn causal_phase_sweep_powder_to_wet_slush_to_frozen_crust_shifts_freq_and_q() {
        use foreplay_core::causal_field::{ActiveTier, FieldCellCoord, WorldField};

        let palette = ResponsePalette::curated_default();
        let mut field = WorldField::new(1.0);
        let coord = FieldCellCoord { x: 0, y: 0, z: 0 };
        let mut snow = WorldFieldCell32::with_card(ResponseCardId::PowderSnow, -8.0);
        snow.set_active_tier(ActiveTier::Hz30);
        field.set_cell(coord, snow);

        let mut graph = ModalAudioGraph::new(DEFAULT_SAMPLE_RATE_HZ, 512);
        let impact = graph.add_node(AudioNodeKind::ModalImpactVoice);
        let scrape = graph.add_node(AudioNodeKind::ContinuousScrapeNode);
        let limiter = graph.add_node(AudioNodeKind::MasterLimiter);
        graph.connect(impact, limiter).unwrap();
        graph.connect(scrape, limiter).unwrap();
        graph.set_output_node(limiter).unwrap();
        graph.compile().unwrap();

        let scratch_ptr = graph.scratch_l.as_ptr();
        let scratch_cap = graph.scratch_l.capacity();

        // 1. Powder Snow (-8 C, low compaction, low liquid_fraction)
        let powder_cell = *field.get_cell(coord).unwrap();
        let env_cold = ResponseEnv {
            ambient_temp_c: -8.0,
            ..Default::default()
        };
        let p_powder = graph.dispatch_causal_contact_from_palette(
            &powder_cell,
            &palette,
            &env_cold,
            12.0,
            6.5,
            [0.0, 0.0, -1.0],
            0.0,
        );
        let freqs_powder = graph.node_modal_frequencies_hz(scrape).unwrap();
        let q_powder = graph.node_modal_quality_factors(scrape).unwrap();

        // Verify exact frequency law: f_0 = f_{0,0} * (0.75 + 0.55 * comp) * (1.0 + 0.35 * frost)
        let expected_frost = (8.0_f32 / 15.0).clamp(0.0, 1.0);
        let expected_f0_powder = p_powder.reference_f0_hz
            * (0.75 + 0.55 * powder_cell.compaction())
            * (1.0 + 0.35 * expected_frost);
        assert!(
            (freqs_powder[0] - expected_f0_powder).abs() < 0.25,
            "powder f0 mismatch: got={}, expected={expected_f0_powder}",
            freqs_powder[0]
        );
        assert!(
            graph.node_poisson_crunch_rate_hz(scrape).unwrap() > 100.0,
            "powder snow slip must drive high Poisson crunch rate"
        );

        let mut out_l = vec![0.0_f32; 512];
        let mut out_r = vec![0.0_f32; 512];
        graph.process_block(&mut out_l, &mut out_r).unwrap();
        assert!(out_l.iter().chain(out_r.iter()).all(|s| s.is_finite()));
        assert!(rms(&out_l) > 1e-4);

        // 2. Melt PowderSnow -> WetSlush (+12 C)
        let warm_env = ResponseEnv {
            ambient_temp_c: 12.0,
            wind_speed_mps: 8.0,
            ..Default::default()
        };
        for _ in 0..80 {
            field.step(0.15, &palette, &warm_env);
        }
        let slush_cell = *field.get_cell(coord).unwrap();
        assert_eq!(
            slush_cell.response_palette_id(),
            ResponseCardId::WetSlush.as_u16()
        );
        assert!(slush_cell.liquid_fraction() >= 0.35);

        let p_slush =
            graph.update_causal_surface_from_palette(&slush_cell, &palette, &warm_env, 6.5);
        let freqs_slush = graph.node_modal_frequencies_hz(scrape).unwrap();
        let q_slush = graph.node_modal_quality_factors(scrape).unwrap();

        assert!(
            q_slush[0] < q_powder[0] * 0.65,
            "rising liquid_fraction must damp Q_n smoothly: powder_q={}, slush_q={}",
            q_powder[0],
            q_slush[0]
        );
        assert!(
            p_slush.shifted_f0_hz < p_powder.shifted_f0_hz,
            "wet slush f0 ({}) should drop below powder snow f0 ({})",
            p_slush.shifted_f0_hz,
            p_powder.shifted_f0_hz
        );
        graph.process_block(&mut out_l, &mut out_r).unwrap();
        assert!(out_l.iter().chain(out_r.iter()).all(|s| s.is_finite()));
        assert!(rms(&out_l) > 1e-4);

        // 3. Refreeze WetSlush -> FrozenCrust (-18 C)
        let freeze_env = ResponseEnv {
            ambient_temp_c: -18.0,
            wind_speed_mps: 14.0,
            ..Default::default()
        };
        for _ in 0..140 {
            field.step(0.15, &palette, &freeze_env);
        }
        let crust_cell = *field.get_cell(coord).unwrap();
        assert!(crust_cell.temperature_c() < -5.0);
        assert!(crust_cell.compaction() > slush_cell.compaction());
        assert!(crust_cell.liquid_fraction() < slush_cell.liquid_fraction());

        let _p_crust =
            graph.update_causal_surface_from_palette(&crust_cell, &palette, &freeze_env, 6.5);
        let freqs_crust = graph.node_modal_frequencies_hz(scrape).unwrap();
        let q_crust = graph.node_modal_quality_factors(scrape).unwrap();

        assert!(
            freqs_crust[0] > freqs_slush[0] * 1.35,
            "frozen crust frost stiffness + compaction must raise modal frequency: slush={}, crust={}",
            freqs_slush[0],
            freqs_crust[0]
        );
        assert!(
            q_crust[0] > q_slush[0] * 1.5,
            "refreezing liquid must restore crisp modal Q: slush_q={}, crust_q={}",
            q_slush[0],
            q_crust[0]
        );

        graph.process_block(&mut out_l, &mut out_r).unwrap();
        assert!(out_l.iter().chain(out_r.iter()).all(|s| s.is_finite()));
        assert!(rms(&out_l) > 1e-4);

        // Confirm zero heap reallocations during continuous phase sweep
        assert_eq!(graph.scratch_l.as_ptr(), scratch_ptr);
        assert_eq!(graph.scratch_l.capacity(), scratch_cap);
    }

    #[test]
    fn causal_zero_wav_48khz_all_five_regimes_finite_non_silent() {
        let palette = ResponsePalette::curated_default();
        let env = ResponseEnv::default();

        let mut frozen_crust = WorldFieldCell32::with_card(ResponseCardId::WetSlush, -15.0);
        frozen_crust.set_liquid_fraction(0.01);
        frozen_crust.set_compaction(0.88);
        frozen_crust.set_looseness(0.22);

        let regimes = [
            (
                "powder_crunch",
                WorldFieldCell32::with_card(ResponseCardId::PowderSnow, -6.0),
            ),
            (
                "wet_slush_squelch",
                WorldFieldCell32::with_card(ResponseCardId::WetSlush, 2.0),
            ),
            ("frozen_crust_crack", frozen_crust),
            (
                "charred_timber_snap",
                WorldFieldCell32::with_card(ResponseCardId::CharredWood, 35.0),
            ),
            (
                "bare_rock_click",
                WorldFieldCell32::with_card(ResponseCardId::Granite, 18.0),
            ),
        ];

        for (label, cell) in regimes {
            let mut graph =
                ModalAudioGraph::default_collision_graph(DEFAULT_SAMPLE_RATE_HZ, 512).unwrap();
            graph.dispatch_causal_contact_from_palette(
                &cell,
                &palette,
                &env,
                16.0,
                5.0,
                [0.4, 0.0, -1.2],
                0.0,
            );

            let mut out_l = vec![0.0_f32; 512];
            let mut out_r = vec![0.0_f32; 512];
            let mut mono = Vec::with_capacity(2048);
            for _ in 0..4 {
                graph.process_block(&mut out_l, &mut out_r).unwrap();
                for i in 0..512 {
                    let l = out_l[i];
                    let r = out_r[i];
                    assert!(
                        l.is_finite() && (-1.0..=1.0).contains(&l),
                        "{label}: invalid L sample {l}"
                    );
                    assert!(
                        r.is_finite() && (-1.0..=1.0).contains(&r),
                        "{label}: invalid R sample {r}"
                    );
                    mono.push(0.5 * (l + r));
                }
            }
            let level = rms(&mono);
            assert!(
                level > 1e-4,
                "{label} must synthesize audible zero-WAV 48 kHz audio (rms={level})"
            );
        }
    }

    #[test]
    fn modal_is_silent_uses_phase_independent_envelope_at_zero_crossing() {
        let mut bank_a = ModalResonatorBank::new(48_000.0, SurfaceMaterialModalPreset::HollowWood);
        let mut bank_b = ModalResonatorBank::new(48_000.0, SurfaceMaterialModalPreset::HollowWood);
        bank_a.trigger_impact(0.1, 1.0);
        bank_b.trigger_impact(0.1, 1.0);
        let mut skipped_early = false;
        let mut future_peak = 0.0_f32;
        for _ in 0..160 {
            for _ in 0..64 {
                let s = 0.65 * bank_a.process_sample() + 0.35 * bank_b.process_sample();
                if skipped_early {
                    future_peak = future_peak.max(s.abs());
                }
            }
            if !skipped_early && bank_a.is_silent(1e-7) && bank_b.is_silent(1e-7) {
                skipped_early = true;
            }
        }
        assert!(
            future_peak <= 1e-3,
            "is_silent fired while audible ring remained (future_peak={future_peak})"
        );
    }

    #[test]
    fn drained_panner_refreshes_spatial_state_on_wake() {
        let mut graph = ModalAudioGraph::default_collision_graph(48_000.0, 512).unwrap();
        let palette = ResponsePalette::curated_default();
        let env = ResponseEnv::default();
        let cell = WorldFieldCell32::with_card(ResponseCardId::Granite, 18.0);
        let pan = *graph
            .execution_order()
            .iter()
            .find(|&&id| graph.node_kind(id) == Some(AudioNodeKind::StereoPannerDoppler))
            .expect("panner node");

        // Trigger far left so the panner initializes on the left, then drain past capacity.
        graph.dispatch_causal_contact_from_palette(&cell, &palette, &env, 16.0, 5.0, [-10.0, 0.0, -1.0], 0.0);
        let (mut l, mut r) = (vec![0.0_f32; 512], vec![0.0_f32; 512]);
        for _ in 0..4 {
            graph.process_block(&mut l, &mut r).unwrap();
        }
        // Reset voice to drain the panner completely into silent-skip state (not calling reset on panner!).
        for node in &mut graph.nodes {
            if matches!(node.runtime, NodeRuntime::ModalImpactVoice(_) | NodeRuntime::ContinuousScrapeNode(_)) {
                node.runtime.reset();
            }
        }
        for _ in 0..10 {
            graph.process_block(&mut l, &mut r).unwrap();
        }
        // Move source to far right during silence and wake with a fresh impact.
        graph.set_node_spatial(pan, [10.0, 0.0, -1.0], [0.0; 3]).unwrap();
        graph.dispatch_causal_contact_from_palette(&cell, &palette, &env, 16.0, 5.0, [10.0, 0.0, -1.0], 0.0);
        // Check first audible waking block immediately snaps to right (no stale left slew).
        let (mut energy_l, mut energy_r) = (0.0_f32, 0.0_f32);
        for _ in 0..4 {
            graph.process_block(&mut l, &mut r).unwrap();
            let bl = l.iter().map(|v| v * v).sum::<f32>();
            let br = r.iter().map(|v| v * v).sum::<f32>();
            if bl + br > 1e-6 && energy_l + energy_r == 0.0 {
                energy_l = bl;
                energy_r = br;
                break;
            }
        }
        assert!(energy_l + energy_r > 1e-6, "expected audible wake block");
        assert!(energy_r > energy_l * 4.0, "expected strong right pan on first wake block: L={energy_l} R={energy_r}");
    }

    #[test]
    fn modal_soa8_transposed_parity_denormal_and_bench() {
        use std::f64::consts::{PI as PI64, TAU as TAU64};
        use std::time::Instant;

        // Verbatim pre-optimization scalar AoS f64 direct-form bank for exact parity & B0 baseline.
        #[derive(Clone, Copy, Default)]
        struct RefMode {
            two_r_cos_w: f64,
            r_sq: f64,
            gain_a: f64,
            y1: f64,
            y2: f64,
        }
        #[derive(Clone)]
        struct RefBank {
            sr: f64,
            preset: SurfaceMaterialModalPreset,
            modes: [RefMode; MODAL_MODE_COUNT],
            rem: usize,
            total: usize,
            amp: f64,
            grit: f64,
            rng: u64,
        }
        impl RefBank {
            fn new(sr: f32, preset: SurfaceMaterialModalPreset) -> Self {
                Self {
                    sr: f64::from(sr),
                    preset,
                    modes: [RefMode::default(); MODAL_MODE_COUNT],
                    rem: 0,
                    total: 1,
                    amp: 0.0,
                    grit: 0.0,
                    rng: 0x4D4F_4441_4C5F_5253,
                }
            }
            fn trigger(&mut self, vel: f32, scale: f32) {
                let base_hz = f64::from(self.preset.base_frequency_hz()) / f64::from(scale);
                let specs = self.preset.modes();
                for (i, spec) in specs.iter().enumerate() {
                    let mb = (0.18 + 0.82 * f64::from(vel)).powf(0.32 * (i as f64));
                    let f = (base_hz * f64::from(spec.freq_ratio)).clamp(25.0, self.sr * 0.45);
                    let q = (f64::from(spec.quality_factor)
                        * (0.75 + 0.25 * f64::from(scale).sqrt()))
                    .max(1.5);
                    let a = f64::from(spec.amplitude) * mb;
                    let w = TAU64 * f / self.sr;
                    let tau = (q / (PI64 * f)).min(0.30);
                    let r = (-1.0 / (tau * self.sr)).exp().clamp(0.45, 0.99993);
                    self.modes[i].two_r_cos_w = 2.0 * r * w.cos();
                    self.modes[i].r_sq = r * r;
                    self.modes[i].gain_a = a * w.sin().abs().max(1e-4);
                }
                let eff_h = (self.preset.hardness() * (0.35 + 0.65 * vel)).clamp(0.08, 1.0);
                let pulse = (((3.2 - 3.08 * eff_h) * 0.001 * (self.sr as f32)).round() as usize)
                    .clamp(3, 256);
                self.total = pulse;
                self.rem = pulse;
                self.amp = f64::from(vel) * (std::f64::consts::FRAC_PI_2 / (pulse as f64));
                self.grit = 0.18 * f64::from(eff_h * eff_h * vel);
            }
            fn next_bipolar(&mut self) -> f64 {
                let mut x = self.rng;
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                self.rng = x;
                (((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))) * 2.0 - 1.0
            }
            fn process_block(&mut self, out: &mut [f32]) {
                for s in out.iter_mut() {
                    let exc = if self.rem > 0 {
                        let idx = self.total - self.rem;
                        self.rem -= 1;
                        let phase = ((idx as f64) + 0.5) / (self.total as f64);
                        self.amp * ((PI64 * phase).sin() + self.next_bipolar() * self.grit)
                    } else {
                        0.0
                    };
                    let mut sum = 0.0_f64;
                    for m in &mut self.modes {
                        let y = m.two_r_cos_w * m.y1 - m.r_sq * m.y2 + m.gain_a * exc;
                        m.y2 = m.y1;
                        m.y1 = y;
                        sum += y;
                    }
                    *s = (sum.tanh() as f32).clamp(-1.0, 1.0);
                }
            }
        }

        let presets = [
            (SurfaceMaterialModalPreset::TemperedSteel, 0.90_f32, 1.0_f32),
            (SurfaceMaterialModalPreset::HollowWood, 0.85, 1.15),
            (SurfaceMaterialModalPreset::ShatteredGlass, 0.95, 0.85),
            (SurfaceMaterialModalPreset::WetConcrete, 0.75, 1.30),
            (SurfaceMaterialModalPreset::CeramicTile, 0.80, 0.90),
            (SurfaceMaterialModalPreset::CarbonFiberBoard, 0.88, 1.05),
            (SurfaceMaterialModalPreset::TemperedSteel, 0.70, 1.60),
            (SurfaceMaterialModalPreset::HollowWood, 0.92, 0.70),
        ];

        // 1. Exact < 1e-5 parity across all 8 voices (64 modes) over 48,000 samples
        //    (including irregular block sizes 17, 63, 128, 512 to exercise tail path).
        const TOTAL_SAMPLES: usize = 48_000;
        let block_pattern = [17usize, 63, 128, 512, 128, 64, 31];
        let mut max_abs_diff = 0.0_f32;
        for &(preset, vel, scale) in &presets {
            let mut ref_bank = RefBank::new(DEFAULT_SAMPLE_RATE_HZ, preset);
            let mut opt_bank = ModalResonatorBank::new(DEFAULT_SAMPLE_RATE_HZ, preset);
            let mut sample_bank = ModalResonatorBank::new(DEFAULT_SAMPLE_RATE_HZ, preset);
            ref_bank.trigger(vel, scale);
            opt_bank.trigger_impact(vel, scale);
            sample_bank.trigger_impact(vel, scale);

            let mut ref_buf = vec![0.0_f32; 512];
            let mut opt_buf = vec![0.0_f32; 512];
            let mut done = 0usize;
            let mut pat = 0usize;
            while done < TOTAL_SAMPLES {
                let n = block_pattern[pat % block_pattern.len()].min(TOTAL_SAMPLES - done);
                pat += 1;
                ref_bank.process_block(&mut ref_buf[..n]);
                opt_bank.process_block(&mut opt_buf[..n]);
                for i in 0..n {
                    let s_one = sample_bank.process_sample();
                    assert!(opt_buf[i].is_finite() && (-1.0..=1.0).contains(&opt_buf[i]));
                    let d_ref = (opt_buf[i] - ref_buf[i]).abs();
                    let d_one = (opt_buf[i] - s_one).abs();
                    max_abs_diff = max_abs_diff.max(d_ref).max(d_one);
                }
                done += n;
            }
        }
        assert!(
            max_abs_diff < 1e-5,
            "modal SoA8 transposed parity exceeded 1e-5 over 48000 samples: {max_abs_diff:.3e}"
        );

        // 2. Zero NaN/Inf/subnormal stall check over 144,000 samples (3.0 s) across all presets
        //    plus extreme fast-decay causal modes (Q = 0.8 => r = 0.45).
        let mut decay_buf = vec![0.0_f32; 512];
        for &(preset, vel, scale) in &presets {
            let mut bank = ModalResonatorBank::new(DEFAULT_SAMPLE_RATE_HZ, preset);
            bank.trigger_impact(vel, scale);
            for _ in 0..(144_000 / 512) {
                bank.process_block(&mut decay_buf);
                for &s in &decay_buf {
                    assert!(
                        s.is_finite() && (-1.0..=1.0).contains(&s),
                        "non-finite/OOB sample {s}"
                    );
                    assert!(
                        s == 0.0 || s.is_normal(),
                        "subnormal sample leaked from modal bank: {s:e}"
                    );
                }
            }
            assert!(
                bank.is_silent(1e-5),
                "bank {preset:?} did not decay cleanly after 3s: energy={}",
                bank.energy()
            );
        }
        {
            let mut extreme = ModalResonatorBank::new(
                DEFAULT_SAMPLE_RATE_HZ,
                SurfaceMaterialModalPreset::WetConcrete,
            );
            let specs = AudioMaterialSurface::Foliage.modal_modes();
            extreme.trigger_causal_impact(2000.0, &specs, 0.1, 20.0, 1.0, 1.0, 10.0, 0.5, 1.0);
            for _ in 0..(48_000 / 128) {
                extreme.process_block(&mut decay_buf[..128]);
                for &s in &decay_buf[..128] {
                    assert!(s.is_finite() && (s == 0.0 || s.is_normal()));
                }
            }
            assert!(extreme.is_silent(1e-7));
        }

        // 3. Interleaved BEFORE vs AFTER throughput benchmark (32 modes, 64 modes, and 4-voice 64-mode DAG).
        const BLOCK: usize = 128;
        let rounds = if cfg!(debug_assertions) { 1 } else { 5 };
        let mut best_ref_64 = f64::MAX;
        let mut best_opt_64 = f64::MAX;
        let mut best_ref_32 = f64::MAX;
        let mut best_opt_32 = f64::MAX;
        let mut best_graph_64 = f64::MAX;

        let mut blk = [0.0_f32; BLOCK];
        let mut mix = [0.0_f32; BLOCK];
        for _ in 0..rounds {
            // 64 modes (8 voices x 8) BEFORE
            let mut refs: Vec<RefBank> = presets
                .iter()
                .map(|&(p, v, s)| {
                    let mut b = RefBank::new(DEFAULT_SAMPLE_RATE_HZ, p);
                    b.trigger(v, s);
                    b
                })
                .collect();
            let t0 = Instant::now();
            for _ in 0..(TOTAL_SAMPLES / BLOCK) {
                mix.fill(0.0);
                for b in &mut refs {
                    b.process_block(std::hint::black_box(&mut blk));
                    for i in 0..BLOCK {
                        mix[i] += blk[i];
                    }
                }
                std::hint::black_box(&mix);
            }
            best_ref_64 = best_ref_64.min(t0.elapsed().as_secs_f64() * 1e6);

            // 64 modes (8 voices x 8) AFTER
            let mut opts: Vec<ModalResonatorBank> = presets
                .iter()
                .map(|&(p, v, s)| {
                    let mut b = ModalResonatorBank::new(DEFAULT_SAMPLE_RATE_HZ, p);
                    b.trigger_impact(v, s);
                    b
                })
                .collect();
            let t1 = Instant::now();
            for _ in 0..(TOTAL_SAMPLES / BLOCK) {
                mix.fill(0.0);
                for b in &mut opts {
                    b.process_block(std::hint::black_box(&mut blk));
                    for i in 0..BLOCK {
                        mix[i] += blk[i];
                    }
                }
                std::hint::black_box(&mix);
            }
            best_opt_64 = best_opt_64.min(t1.elapsed().as_secs_f64() * 1e6);

            // 32 modes (4 voices x 8) BEFORE
            let mut refs4: Vec<RefBank> = presets[..4]
                .iter()
                .map(|&(p, v, s)| {
                    let mut b = RefBank::new(DEFAULT_SAMPLE_RATE_HZ, p);
                    b.trigger(v, s);
                    b
                })
                .collect();
            let t2 = Instant::now();
            for _ in 0..(TOTAL_SAMPLES / BLOCK) {
                mix.fill(0.0);
                for b in &mut refs4 {
                    b.process_block(std::hint::black_box(&mut blk));
                    for i in 0..BLOCK {
                        mix[i] += blk[i];
                    }
                }
                std::hint::black_box(&mix);
            }
            best_ref_32 = best_ref_32.min(t2.elapsed().as_secs_f64() * 1e6);

            // 32 modes (4 voices x 8) AFTER
            let mut opts4: Vec<ModalResonatorBank> = presets[..4]
                .iter()
                .map(|&(p, v, s)| {
                    let mut b = ModalResonatorBank::new(DEFAULT_SAMPLE_RATE_HZ, p);
                    b.trigger_impact(v, s);
                    b
                })
                .collect();
            let t3 = Instant::now();
            for _ in 0..(TOTAL_SAMPLES / BLOCK) {
                mix.fill(0.0);
                for b in &mut opts4 {
                    b.process_block(std::hint::black_box(&mut blk));
                    for i in 0..BLOCK {
                        mix[i] += blk[i];
                    }
                }
                std::hint::black_box(&mix);
            }
            best_opt_32 = best_opt_32.min(t3.elapsed().as_secs_f64() * 1e6);

            // Full 4-voice (64-mode) ModalAudioGraph stereo 48 kHz render
            let mut graph = ModalAudioGraph::new(DEFAULT_SAMPLE_RATE_HZ, BLOCK);
            let v0 = graph.add_node(AudioNodeKind::ModalImpactVoice);
            let v1 = graph.add_node(AudioNodeKind::ModalImpactVoice);
            let v2 = graph.add_node(AudioNodeKind::ModalImpactVoice);
            let v3 = graph.add_node(AudioNodeKind::ModalImpactVoice);
            let occ = graph.add_node(AudioNodeKind::LowPassOcclusionFilter);
            let pan = graph.add_node(AudioNodeKind::StereoPannerDoppler);
            let lim = graph.add_node(AudioNodeKind::MasterLimiter);
            for v in [v0, v1, v2, v3] {
                graph.connect(v, occ).unwrap();
            }
            graph.connect(occ, pan).unwrap();
            graph.connect(pan, lim).unwrap();
            graph.set_output_node(lim).unwrap();
            graph.compile().unwrap();
            graph.dispatch_collision(&CollisionAudioEvent {
                surface_a: AudioMaterialSurface::Steel,
                surface_b: AudioMaterialSurface::Glass,
                impulse_ns: 28.0,
                slide_speed_mps: 0.0,
                world_pos: [2.0, 0.0, -1.5],
                occlusion_factor: 0.25,
            });
            let mut out_l = [0.0_f32; BLOCK];
            let mut out_r = [0.0_f32; BLOCK];
            let t4 = Instant::now();
            for _ in 0..(TOTAL_SAMPLES / BLOCK) {
                graph
                    .process_block(
                        std::hint::black_box(&mut out_l),
                        std::hint::black_box(&mut out_r),
                    )
                    .unwrap();
            }
            best_graph_64 = best_graph_64.min(t4.elapsed().as_secs_f64() * 1e6);
        }

        println!(
            "[modal_bench 48000 samples @ 48 kHz] max_abs_diff={max_abs_diff:.3e} (<1e-5 PASS)\n  \
             32-mode (4v x 8m): B0={best_ref_32:.1} us -> AFTER={best_opt_32:.1} us ({:.2}x)\n  \
             64-mode (8v x 8m): B0={best_ref_64:.1} us -> AFTER={best_opt_64:.1} us ({:.2}x)\n  \
             4-voice 64-mode ModalAudioGraph stereo DAG: AFTER={best_graph_64:.1} us",
            best_ref_32 / best_opt_32,
            best_ref_64 / best_opt_64,
        );
    }
}
