// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Arena-backed procedural terrain DAG, resolution-tier inheritance, 256-bit Merkle
//! content-addressing, cycle rejection, and lazy dirty-node caching.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::num::NonZeroU32;
use std::sync::Arc;

use bevy_ecs::prelude::{Component, Resource};
use bevy_math::Vec2;
use serde::{Deserialize, Serialize};

use crate::field::TerrainChunkOutput;
use crate::gpu_pool::TerrainComputeBackend;
use crate::landform::{CarveConfig, DistortConfig, FeatureMaskConfig, GroundConfig, RouteCarveConfig, TerraceConfig};
use crate::noise::{NoiseBasis, NoiseConfig, NoiseMode};
use crate::{Result, TerrainError};

/// Generational handle identifying a node inside [`TerrainGraph`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct NodeId {
    pub index: u32,
    pub generation: NonZeroU32,
}

impl NodeId {
    /// Construct a [`NodeId`] when `generation > 0`.
    #[must_use]
    pub const fn new(index: u32, generation: u32) -> Option<Self> {
        match NonZeroU32::new(generation) {
            Some(generation) => Some(Self { index, generation }),
            None => None,
        }
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Node({}:g{})", self.index, self.generation)
    }
}

/// Per-node grid synthesis resolution tier (`256` to `8192`, or `Inherit` from upstream).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum ResolutionTier {
    Res256,
    Res512,
    Res1K,
    Res2K,
    Res4K,
    Res8K,
    #[default]
    Inherit,
}

impl ResolutionTier {
    /// Pixel grid dimension along X/Z for explicit tiers, or `None` for [`ResolutionTier::Inherit`].
    #[must_use]
    pub const fn pixels(self) -> Option<u32> {
        match self {
            Self::Res256 => Some(256),
            Self::Res512 => Some(512),
            Self::Res1K => Some(1024),
            Self::Res2K => Some(2048),
            Self::Res4K => Some(4096),
            Self::Res8K => Some(8192),
            Self::Inherit => None,
        }
    }

    const fn tag_u8(self) -> u8 {
        match self {
            Self::Res256 => 1,
            Self::Res512 => 2,
            Self::Res1K => 3,
            Self::Res2K => 4,
            Self::Res4K => 5,
            Self::Res8K => 6,
            Self::Inherit => 0,
        }
    }
}

/// Deterministic 256-bit content-addressed Merkle digest (`[u64; 4]`).
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MerkleHash(pub [u64; 4]);

impl MerkleHash {
    /// Format as lowercase 64-character hexadecimal string.
    #[must_use]
    pub fn to_hex(self) -> String {
        format!(
            "{:016x}{:016x}{:016x}{:016x}",
            self.0[0], self.0[1], self.0[2], self.0[3]
        )
    }
}

impl fmt::Debug for MerkleHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MerkleHash({})", self.to_hex())
    }
}

impl fmt::Display for MerkleHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Deterministic 256-bit ARX sponge hasher for canonical node/graph hashing.
#[derive(Clone, Debug)]
pub struct MerkleHasher {
    state: [u64; 4],
    lane: usize,
    total_words: u64,
}

impl Default for MerkleHasher {
    fn default() -> Self {
        Self::new(b"fp-terrain-merkle-v1")
    }
}

impl MerkleHasher {
    /// Initialize a domain-separated 256-bit Merkle hasher.
    #[must_use]
    pub fn new(domain: &[u8]) -> Self {
        let mut h = Self {
            state: [
                0x243F_6A88_85A3_08D3,
                0x1319_8A2E_0370_7344,
                0xA409_3822_299F_31D0,
                0x082E_FA98_EC4E_6C89,
            ],
            lane: 0,
            total_words: 0,
        };
        h.write_bytes(domain);
        h
    }

    #[inline]
    fn permute_rounds(&mut self, rounds: usize) {
        let s = &mut self.state;
        for r in 0..rounds {
            let k = 0x9E37_79B9_7F4A_7C15_u64
                .wrapping_add((r as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            s[0] = s[0].wrapping_add(s[1]).wrapping_add(k);
            s[3] = (s[3] ^ s[0]).rotate_left(32);
            s[2] = s[2].wrapping_add(s[3]);
            s[1] = (s[1] ^ s[2]).rotate_left(24);

            s[0] = s[0].wrapping_add(s[1]);
            s[3] = (s[3] ^ s[0]).rotate_left(16);
            s[2] = s[2].wrapping_add(s[3]);
            s[1] = (s[1] ^ s[2]).rotate_left(63);

            s[0] = s[0].wrapping_mul(0x94D0_49BB_1331_11EB);
            s[2] = s[2].wrapping_mul(0xBF58_476D_1CE4_E5B9);
            s.swap(1, 3);
        }
    }

    /// Mix one `u64` word into the 256-bit sponge.
    pub fn write_u64(&mut self, v: u64) {
        self.state[self.lane] ^= v;
        self.lane = (self.lane + 1) & 3;
        self.total_words = self.total_words.wrapping_add(1);
        if self.lane == 0 {
            self.permute_rounds(2);
        }
    }

    /// Mix one `u32` value.
    #[inline]
    pub fn write_u32(&mut self, v: u32) {
        self.write_u64(u64::from(v) | 0xA5A5_0000_0000_0000);
    }

    /// Mix one `u8` tag.
    #[inline]
    pub fn write_u8(&mut self, v: u8) {
        self.write_u64(u64::from(v) | 0x5A00_0000_0000_0000);
    }

    /// Mix one `bool`.
    #[inline]
    pub fn write_bool(&mut self, v: bool) {
        self.write_u8(u8::from(v));
    }

    /// Canonicalize `-0.0` -> `+0.0` and NaNs before hashing `f32`.
    #[inline]
    pub fn write_f32(&mut self, v: f32) {
        let bits = if v.is_nan() {
            0x7FC0_0000
        } else if v == 0.0 {
            0
        } else {
            v.to_bits()
        };
        self.write_u32(bits);
    }

    /// Hash a [`Vec2`].
    #[inline]
    pub fn write_vec2(&mut self, v: Vec2) {
        self.write_f32(v.x);
        self.write_f32(v.y);
    }

    /// Hash a length-prefixed byte slice.
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        for chunk in bytes.chunks(8) {
            let mut buf = [0_u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(buf));
        }
    }

    /// Hash a length-prefixed UTF-8 string.
    #[inline]
    pub fn write_str(&mut self, s: &str) {
        self.write_bytes(s.as_bytes());
    }

    /// Fold an upstream [`MerkleHash`] into the sponge.
    pub fn write_hash(&mut self, h: MerkleHash) {
        for word in h.0 {
            self.write_u64(word);
        }
    }

    /// Finalize and return the 256-bit [`MerkleHash`].
    #[must_use]
    pub fn finish(mut self) -> MerkleHash {
        self.write_u64(self.total_words ^ 0xDEAD_BEEF_CAFE_BABE);
        self.permute_rounds(8);
        MerkleHash(self.state)
    }
}

/// Multi-octave noise terrain generator parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NoiseFbmConfig {
    pub noise: NoiseConfig,
    pub base_height_m: f32,
}

impl Default for NoiseFbmConfig {
    fn default() -> Self {
        Self {
            noise: NoiseConfig::default(),
            base_height_m: 0.0,
        }
    }
}

/// Mountain synthesis mode (Wave 3 stream-power vs hero summit).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MountainMode {
    #[default]
    Imposing,
    Expansive,
}

/// Tectonic uplift / hero mountain node configuration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MountainConfig {
    pub mode: MountainMode,
    pub seed: u64,
    pub center: Vec2,
    pub radius_m: f32,
    pub peak_height_m: f32,
    pub ridge_sharpness: f32,
    pub uplift_iterations: u32,
}

impl Default for MountainConfig {
    fn default() -> Self {
        Self {
            mode: MountainMode::Imposing,
            seed: 404,
            center: Vec2::splat(256.0),
            radius_m: 220.0,
            peak_height_m: 320.0,
            ridge_sharpness: 1.6,
            uplift_iterations: 12,
        }
    }
}

pub use causeway::roads::RoadNetworkConfig;

/// Meandering S-River with alluvial floodplain & flow velocity configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SRiverConfig {
    pub waypoints: Vec<Vec2>,
    pub channel_width_m: f32,
    pub channel_depth_m: f32,
    pub meander_amplitude_m: f32,
    pub meander_wavelength_m: f32,
    pub bank_shoulder_m: f32,
    pub flow_speed_mps: f32,
    pub seed: u64,
}

impl Default for SRiverConfig {
    fn default() -> Self {
        Self {
            waypoints: vec![Vec2::new(256.0, 32.0), Vec2::new(256.0, 480.0)],
            channel_width_m: 14.0,
            channel_depth_m: 4.5,
            meander_amplitude_m: 28.0,
            meander_wavelength_m: 160.0,
            bank_shoulder_m: 12.0,
            flow_speed_mps: 2.4,
            seed: 909,
        }
    }
}

/// Grid hydraulic erosion node configuration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HydraulicErosionConfig {
    pub iterations: u32,
    pub rain_rate: f32,
    pub evaporation: f32,
    pub sediment_capacity: f32,
    pub erode_rate: f32,
    pub deposit_rate: f32,
}

impl Default for HydraulicErosionConfig {
    fn default() -> Self {
        Self {
            iterations: 16,
            rain_rate: 0.015,
            evaporation: 0.15,
            sediment_capacity: 1.5,
            erode_rate: 0.25,
            deposit_rate: 0.35,
        }
    }
}

/// Angle-of-repose thermal talus relaxation configuration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThermalErosionConfig {
    pub iterations: u32,
    pub talus_angle_deg: f32,
    pub transfer_rate: f32,
}

impl Default for ThermalErosionConfig {
    fn default() -> Self {
        Self {
            iterations: 12,
            talus_angle_deg: 36.0,
            transfer_rate: 0.45,
        }
    }
}

/// Momentum-conserving stochastic geomorphological transport configuration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StochasticTransportConfig {
    pub seed: u64,
    pub iterations: u32,
    pub momentum_retention: f32,
    pub entrainment: f32,
    pub deposition: f32,
}

impl Default for StochasticTransportConfig {
    fn default() -> Self {
        Self {
            seed: 2026,
            iterations: 10,
            momentum_retention: 0.72,
            entrainment: 0.2,
            deposition: 0.28,
        }
    }
}

/// Coupled post-road living weathering configuration (roadway resists erosion; cuts shed talus).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LivingWeatheringConfig {
    pub iterations: u32,
    pub road_erodibility: f32,
    pub shoulder_erodibility: f32,
    pub cut_erodibility: f32,
    pub rain_intensity: f32,
}

impl Default for LivingWeatheringConfig {
    fn default() -> Self {
        Self {
            iterations: 8,
            road_erodibility: 0.001,
            shoulder_erodibility: 0.15,
            cut_erodibility: 0.5,
            rain_intensity: 0.2,
        }
    }
}

/// Wind-shadowed aeolian sand dune simulation configuration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AeolianDunesConfig {
    pub seed: u64,
    pub iterations: u32,
    pub wind_dir: Vec2,
    pub wind_speed: f32,
    pub sand_supply: f32,
    pub repose_angle_deg: f32,
}

impl Default for AeolianDunesConfig {
    fn default() -> Self {
        Self {
            seed: 303,
            iterations: 10,
            wind_dir: Vec2::new(0.8944, 0.4472),
            wind_speed: 1.0,
            sand_supply: 4.0,
            repose_angle_deg: 33.0,
        }
    }
}

/// Shallow-ice approximation glaciation carving configuration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlaciationConfig {
    pub iterations: u32,
    pub snowline_m: f32,
    pub ice_flow_rate: f32,
    pub abrasion_rate: f32,
    pub moraine_deposit: f32,
}

impl Default for GlaciationConfig {
    fn default() -> Self {
        Self {
            iterations: 10,
            snowline_m: 120.0,
            ice_flow_rate: 0.35,
            abrasion_rate: 0.25,
            moraine_deposit: 0.18,
        }
    }
}

/// Post-erosion Poisson / differential vector silhouette reshaping configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VectorReshapeConfig {
    pub control_points: Vec<Vec2>,
    pub target_delta_m: f32,
    pub influence_radius_m: f32,
    pub poisson_iterations: u32,
}

impl Default for VectorReshapeConfig {
    fn default() -> Self {
        Self {
            control_points: vec![Vec2::new(256.0, 256.0)],
            target_delta_m: 24.0,
            influence_radius_m: 64.0,
            poisson_iterations: 16,
        }
    }
}

/// 2.7D stratified rock hardness & cliff overhang tagger configuration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cliff27DConfig {
    pub strata_frequency: f32,
    pub strata_hardness_contrast: f32,
    pub fracture_slope_deg: f32,
    pub overhang_depth_m: f32,
    pub seed: u64,
}

impl Default for Cliff27DConfig {
    fn default() -> Self {
        Self {
            strata_frequency: 0.12,
            strata_hardness_contrast: 0.45,
            fracture_slope_deg: 55.0,
            overhang_depth_m: 3.5,
            seed: 515,
        }
    }
}

/// Biome colorize / LUT style preset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColorizePreset {
    #[default]
    FernbankTemperate,
    RealisticAlpine,
    AthenaionMediterranean,
    AridDesert,
    Volcanic,
}

/// Analytical color & material classification node configuration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColorizeConfig {
    pub preset: ColorizePreset,
    pub snow_altitude_m: f32,
    pub rock_slope_deg: f32,
    pub moisture_weight: f32,
}

impl Default for ColorizeConfig {
    fn default() -> Self {
        Self {
            preset: ColorizePreset::FernbankTemperate,
            snow_altitude_m: 240.0,
            rock_slope_deg: 38.0,
            moisture_weight: 0.6,
        }
    }
}

/// Binary heightfield combine operator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CombineOp {
    #[default]
    Add,
    Subtract,
    Multiply,
    Min,
    Max,
    Lerp,
}

/// Binary terrain compositor configuration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CombineConfig {
    pub op: CombineOp,
    pub weight: f32,
}

/// Terminal terrain graph output configuration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutputConfig {
    pub emit_analytical_masks: bool,
    pub emit_scatter: bool,
    pub scatter_spacing_m: f32,
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            emit_analytical_masks: true,
            emit_scatter: true,
            scatter_spacing_m: 16.0,
        }
    }
}

/// Typed operator variant for every Wave 1–4 node in [`TerrainGraph`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TerrainNodeKind {
    NoiseFbm(NoiseFbmConfig),
    Mountain(MountainConfig),
    RoadNetwork(RoadNetworkConfig),
    SRiver(SRiverConfig),
    HydraulicErosion(HydraulicErosionConfig),
    ThermalErosion(ThermalErosionConfig),
    StochasticTransport(StochasticTransportConfig),
    LivingWeathering(LivingWeatheringConfig),
    AeolianDunes(AeolianDunesConfig),
    Glaciation(GlaciationConfig),
    VectorReshape(VectorReshapeConfig),
    Cliff27D(Cliff27DConfig),
    Colorize(ColorizeConfig),
    Combine(CombineConfig),
    Output(OutputConfig),
    /// Valleys and cliffs that follow tilted beds ([`crate::landform::carve_bedrock`]).
    CarveBedrock(CarveConfig),
    /// The same, with roads and trails cut in ([`crate::landform::carve_with_routes`]).
    CarveWithRoutes(RouteCarveConfig),
    /// Benches cut into a slope ([`crate::landform::terrace`]).
    Terrace(TerraceConfig),
    /// Fold-free sideways bending of ground and masks ([`crate::landform::distort_field`]).
    Distort(DistortConfig),
    /// Named mask from slope, height, facing, openness and hollows.
    FeatureMask(FeatureMaskConfig),
    /// Ground colour and plant cover from the layers below.
    PaintGround(GroundConfig),
    /// Rock, debris, sediment and water solver with a feature size in metres.
    LayeredErosion(crate::layered_erosion::LayeredErosionConfig),
}

impl TerrainNodeKind {
    /// Maximum supported input ports for this node type.
    #[must_use]
    pub const fn max_inputs(&self) -> usize {
        match self {
            Self::NoiseFbm(_) | Self::Mountain(_) => 1,
            Self::Combine(_) => 3,
            _ => 2,
        }
    }

    /// Number of required contiguous leading input ports (`0..required_inputs()`).
    #[must_use]
    pub const fn required_inputs(&self) -> usize {
        match self {
            Self::NoiseFbm(_) | Self::Mountain(_) => 0,
            Self::Combine(_) => 2,
            _ => 1,
        }
    }

    /// Stable discriminant tag for Merkle hashing.
    const fn tag_u32(&self) -> u32 {
        match self {
            Self::NoiseFbm(_) => 1,
            Self::Mountain(_) => 2,
            Self::RoadNetwork(_) => 3,
            Self::SRiver(_) => 4,
            Self::HydraulicErosion(_) => 5,
            Self::ThermalErosion(_) => 6,
            Self::StochasticTransport(_) => 7,
            Self::LivingWeathering(_) => 8,
            Self::AeolianDunes(_) => 9,
            Self::Glaciation(_) => 10,
            Self::VectorReshape(_) => 11,
            Self::Cliff27D(_) => 12,
            Self::Colorize(_) => 13,
            Self::Combine(_) => 14,
            Self::Output(_) => 15,
            Self::CarveBedrock(_) => 17,
            Self::CarveWithRoutes(_) => 22,
            Self::Terrace(_) => 18,
            Self::Distort(_) => 19,
            Self::FeatureMask(_) => 20,
            Self::PaintGround(_) => 21,
            Self::LayeredErosion(_) => 16,
        }
    }

    /// Feed canonical parameter representation into a [`MerkleHasher`].
    pub fn hash_params(&self, h: &mut MerkleHasher) {
        h.write_u32(self.tag_u32());
        match self {
            Self::NoiseFbm(c) => {
                h.write_u64(c.noise.seed);
                h.write_u32(c.noise.basis as u32);
                h.write_u32(c.noise.mode as u32);
                h.write_f32(c.noise.frequency);
                h.write_u32(c.noise.octaves);
                h.write_f32(c.noise.lacunarity);
                h.write_f32(c.noise.gain);
                h.write_f32(c.noise.amplitude);
                h.write_f32(c.noise.warp_strength);
                h.write_f32(c.noise.warp_frequency);
                h.write_vec2(c.noise.offset);
                h.write_f32(c.base_height_m);
            }
            Self::Mountain(c) => {
                h.write_u8(match c.mode {
                    MountainMode::Imposing => 0,
                    MountainMode::Expansive => 1,
                });
                h.write_u64(c.seed);
                h.write_vec2(c.center);
                h.write_f32(c.radius_m);
                h.write_f32(c.peak_height_m);
                h.write_f32(c.ridge_sharpness);
                h.write_u32(c.uplift_iterations);
            }
            Self::RoadNetwork(c) => {
                h.write_u64(c.waypoints.len() as u64);
                for &wp in &c.waypoints {
                    h.write_vec2(wp);
                }
                h.write_f32(c.road_half_width_m);
                h.write_f32(c.shoulder_width_m);
                h.write_f32(c.ditch_width_m);
                h.write_f32(c.ditch_depth_m);
                h.write_f32(c.cut_angle_deg);
                h.write_f32(c.fill_angle_deg);
                h.write_f32(c.noise_fray);
                h.write_u64(c.seed);
                if let Some(style) = c.corridor_style {
                    h.write_u8(1);
                    h.write_u8(style.material as u8);
                    h.write_u8(style.edges[0] as u8);
                    h.write_u8(style.edges[1] as u8);
                    h.write_f32(style.shoulder_m);
                    h.write_f32(style.transition_m);
                    h.write_f32(style.wheel_offset_m);
                }
            }
            Self::SRiver(c) => {
                h.write_u64(c.waypoints.len() as u64);
                for &wp in &c.waypoints {
                    h.write_vec2(wp);
                }
                h.write_f32(c.channel_width_m);
                h.write_f32(c.channel_depth_m);
                h.write_f32(c.meander_amplitude_m);
                h.write_f32(c.meander_wavelength_m);
                h.write_f32(c.bank_shoulder_m);
                h.write_f32(c.flow_speed_mps);
                h.write_u64(c.seed);
            }
            Self::HydraulicErosion(c) => {
                h.write_u32(c.iterations);
                h.write_f32(c.rain_rate);
                h.write_f32(c.evaporation);
                h.write_f32(c.sediment_capacity);
                h.write_f32(c.erode_rate);
                h.write_f32(c.deposit_rate);
            }
            Self::ThermalErosion(c) => {
                h.write_u32(c.iterations);
                h.write_f32(c.talus_angle_deg);
                h.write_f32(c.transfer_rate);
            }
            Self::StochasticTransport(c) => {
                h.write_u64(c.seed);
                h.write_u32(c.iterations);
                h.write_f32(c.momentum_retention);
                h.write_f32(c.entrainment);
                h.write_f32(c.deposition);
            }
            Self::LivingWeathering(c) => {
                h.write_u32(c.iterations);
                h.write_f32(c.road_erodibility);
                h.write_f32(c.shoulder_erodibility);
                h.write_f32(c.cut_erodibility);
                h.write_f32(c.rain_intensity);
            }
            Self::AeolianDunes(c) => {
                h.write_u64(c.seed);
                h.write_u32(c.iterations);
                h.write_vec2(c.wind_dir);
                h.write_f32(c.wind_speed);
                h.write_f32(c.sand_supply);
                h.write_f32(c.repose_angle_deg);
            }
            Self::Glaciation(c) => {
                h.write_u32(c.iterations);
                h.write_f32(c.snowline_m);
                h.write_f32(c.ice_flow_rate);
                h.write_f32(c.abrasion_rate);
                h.write_f32(c.moraine_deposit);
            }
            Self::VectorReshape(c) => {
                h.write_u64(c.control_points.len() as u64);
                for &pt in &c.control_points {
                    h.write_vec2(pt);
                }
                h.write_f32(c.target_delta_m);
                h.write_f32(c.influence_radius_m);
                h.write_u32(c.poisson_iterations);
            }
            Self::Cliff27D(c) => {
                h.write_f32(c.strata_frequency);
                h.write_f32(c.strata_hardness_contrast);
                h.write_f32(c.fracture_slope_deg);
                h.write_f32(c.overhang_depth_m);
                h.write_u64(c.seed);
            }
            Self::Colorize(c) => {
                h.write_u8(match c.preset {
                    ColorizePreset::FernbankTemperate => 0,
                    ColorizePreset::RealisticAlpine => 1,
                    ColorizePreset::AthenaionMediterranean => 2,
                    ColorizePreset::AridDesert => 3,
                    ColorizePreset::Volcanic => 4,
                });
                h.write_f32(c.snow_altitude_m);
                h.write_f32(c.rock_slope_deg);
                h.write_f32(c.moisture_weight);
            }
            Self::Combine(c) => {
                h.write_u8(match c.op {
                    CombineOp::Add => 0,
                    CombineOp::Subtract => 1,
                    CombineOp::Multiply => 2,
                    CombineOp::Min => 3,
                    CombineOp::Max => 4,
                    CombineOp::Lerp => 5,
                });
                h.write_f32(c.weight);
            }
            Self::Output(c) => {
                h.write_bool(c.emit_analytical_masks);
                h.write_bool(c.emit_scatter);
                h.write_f32(c.scatter_spacing_m);
            }
            Self::CarveBedrock(c) => hash_config(h, c),
            Self::CarveWithRoutes(c) => hash_config(h, c),
            Self::Terrace(c) => hash_config(h, c),
            Self::Distort(c) => hash_config(h, c),
            Self::FeatureMask(c) => hash_config(h, c),
            Self::PaintGround(c) => hash_config(h, c),
            Self::LayeredErosion(c) => c.hash_params(h),
        }
    }
}

/// Hash every field of a configuration, including fields added later.
fn hash_config(h: &mut MerkleHasher, config: &impl Serialize) {
    // These configurations hold only numbers, strings and options, which always serialize.
    h.write_bytes(&serde_json::to_vec(config).unwrap_or_default());
}

/// Limits the effect of any node to part of the map.
///
/// The mask is looked up by name in the node's first input. Where it is zero
/// the ground passes through bit for bit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeBlend {
    pub mask: String,
    pub strength: f32,
    #[serde(default)]
    pub invert: bool,
}

impl NodeBlend {
    fn apply(&self, before: &TerrainChunkOutput, after: &mut TerrainChunkOutput) -> Result<()> {
        let size = after.heightfield.width;
        let before = before.resample_to(size)?;
        let mask = before.masks.get(&self.mask).ok_or_else(|| {
            TerrainError::InvalidParameter(format!(
                "node blend needs a mask named `{}` on its first input",
                self.mask
            ))
        })?;
        for (i, new) in after.heightfield.data.iter_mut().enumerate() {
            let cell = i as u32;
            let mut t = mask.get_f32(cell % size, cell / size).clamp(0.0, 1.0);
            if self.invert {
                t = 1.0 - t;
            }
            t = (t * self.strength).clamp(0.0, 1.0);
            let old = before.heightfield.data[i];
            if t <= 0.0 {
                *new = old;
            } else if t < 1.0 {
                *new = old + (*new - old) * t;
            }
        }
        Ok(())
    }
}

/// One node stored inside [`TerrainGraph`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TerrainNode {
    pub id: NodeId,
    pub label: String,
    pub kind: TerrainNodeKind,
    pub resolution: ResolutionTier,
    pub inputs: Vec<Option<NodeId>>,
    /// Where this node acts. `None` means everywhere.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blend: Option<NodeBlend>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ArenaSlot {
    generation: NonZeroU32,
    node: Option<TerrainNode>,
}

/// Arena-backed procedural terrain DAG with per-node resolution tiers and content hashing.
#[derive(Clone, Debug, PartialEq, Component, Serialize, Deserialize)]
pub struct TerrainGraph {
    slots: Vec<ArenaSlot>,
    free_indices: Vec<u32>,
    pub bounds_min: Vec2,
    pub world_size_m: f32,
    default_resolution: ResolutionTier,
}

impl Default for TerrainGraph {
    fn default() -> Self {
        Self::new(Vec2::ZERO, 512.0, ResolutionTier::Res512)
    }
}

impl TerrainGraph {
    /// Create an empty terrain DAG covering `[bounds_min, bounds_min + world_size_m]`.
    #[must_use]
    pub fn new(bounds_min: Vec2, world_size_m: f32, default_resolution: ResolutionTier) -> Self {
        let resolved_default = match default_resolution {
            ResolutionTier::Inherit => ResolutionTier::Res512,
            other => other,
        };
        Self {
            slots: Vec::new(),
            free_indices: Vec::new(),
            bounds_min,
            world_size_m: if world_size_m.is_finite() && world_size_m > 0.0 {
                world_size_m
            } else {
                512.0
            },
            default_resolution: resolved_default,
        }
    }

    /// Fallback resolution used by root nodes configured with [`ResolutionTier::Inherit`].
    #[must_use]
    pub const fn default_resolution(&self) -> ResolutionTier {
        self.default_resolution
    }

    /// Update the graph's fallback root resolution (rejects [`ResolutionTier::Inherit`]).
    pub fn set_default_resolution(&mut self, tier: ResolutionTier) -> Result<()> {
        if tier == ResolutionTier::Inherit {
            return Err(TerrainError::InvalidParameter(
                "default_resolution cannot be ResolutionTier::Inherit".into(),
            ));
        }
        self.default_resolution = tier;
        Ok(())
    }

    /// Insert a new node with [`ResolutionTier::Inherit`].
    pub fn add_node(&mut self, kind: TerrainNodeKind) -> NodeId {
        self.add_node_with_resolution(kind, ResolutionTier::Inherit)
    }

    /// Insert a new node with an explicit [`ResolutionTier`].
    pub fn add_node_with_resolution(
        &mut self,
        kind: TerrainNodeKind,
        resolution: ResolutionTier,
    ) -> NodeId {
        let inputs = vec![None; kind.max_inputs()];
        if let Some(index) = self.free_indices.pop() {
            let slot = &mut self.slots[index as usize];
            let id = NodeId {
                index,
                generation: slot.generation,
            };
            slot.node = Some(TerrainNode {
                id,
                label: format!("{:?}", kind.tag_u32()),
                kind,
                resolution,
                inputs,
                blend: None,
            });
            id
        } else {
            let index = self.slots.len() as u32;
            let generation = NonZeroU32::MIN;
            let id = NodeId { index, generation };
            self.slots.push(ArenaSlot {
                generation,
                node: Some(TerrainNode {
                    id,
                    label: format!("node_{index}"),
                    kind,
                    resolution,
                    inputs,
                    blend: None,
                }),
            });
            id
        }
    }

    /// Remove a node from the arena, bumping its generation and detaching any downstream edges.
    pub fn remove_node(&mut self, id: NodeId) -> Result<TerrainNode> {
        let idx = self.resolve_slot_index(id)?;
        let removed = self.slots[idx]
            .node
            .take()
            .ok_or(TerrainError::UnknownNode {
                index: id.index,
                generation: id.generation.get(),
            })?;
        let next_gen = self.slots[idx]
            .generation
            .checked_add(1)
            .unwrap_or(NonZeroU32::MIN);
        self.slots[idx].generation = next_gen;
        self.free_indices.push(id.index);

        for slot in &mut self.slots {
            if let Some(node) = slot.node.as_mut() {
                for edge in &mut node.inputs {
                    if *edge == Some(id) {
                        *edge = None;
                    }
                }
            }
        }
        Ok(removed)
    }

    /// Borrow an immutable node by [`NodeId`].
    pub fn get_node(&self, id: NodeId) -> Result<&TerrainNode> {
        let idx = self.resolve_slot_index(id)?;
        self.slots[idx]
            .node
            .as_ref()
            .ok_or(TerrainError::UnknownNode {
                index: id.index,
                generation: id.generation.get(),
            })
    }

    /// Mutably borrow a node by [`NodeId`].
    pub fn get_node_mut(&mut self, id: NodeId) -> Result<&mut TerrainNode> {
        let idx = self.resolve_slot_index(id)?;
        self.slots[idx]
            .node
            .as_mut()
            .ok_or(TerrainError::UnknownNode {
                index: id.index,
                generation: id.generation.get(),
            })
    }

    /// Replace a node's operator parameters, preserving connections up to its new port count.
    pub fn set_node_kind(&mut self, id: NodeId, kind: TerrainNodeKind) -> Result<()> {
        let max_ports = kind.max_inputs();
        let node = self.get_node_mut(id)?;
        node.kind = kind;
        node.inputs.resize(max_ports, None);
        Ok(())
    }

    /// Limit a node to part of the map, or pass `None` to let it act everywhere.
    pub fn set_node_blend(&mut self, id: NodeId, blend: Option<NodeBlend>) -> Result<()> {
        self.get_node_mut(id)?.blend = blend;
        Ok(())
    }

    /// Update a node's [`ResolutionTier`].
    pub fn set_node_resolution(&mut self, id: NodeId, resolution: ResolutionTier) -> Result<()> {
        self.get_node_mut(id)?.resolution = resolution;
        Ok(())
    }

    /// Iterate over all live [`NodeId`]s in deterministic arena index order.
    pub fn node_ids(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.slots
            .iter()
            .filter_map(|slot| slot.node.as_ref().map(|n| n.id))
    }

    /// Number of live nodes in the graph.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.slots.iter().filter(|s| s.node.is_some()).count()
    }

    /// Connect upstream `from` output into `to`'s `input_slot`, rejecting cycles.
    pub fn connect(&mut self, from: NodeId, to: NodeId, input_slot: usize) -> Result<()> {
        let _ = self.get_node(from)?;
        let max_ports = self.get_node(to)?.kind.max_inputs();
        if input_slot >= max_ports {
            return Err(TerrainError::InvalidInputPort {
                node: to,
                port: input_slot,
                max_ports,
            });
        }
        if from == to || self.can_reach(to, from)? {
            return Err(TerrainError::CycleDetected { from, to });
        }
        self.get_node_mut(to)?.inputs[input_slot] = Some(from);
        Ok(())
    }

    /// Disconnect `input_slot` on `to`, returning the previous upstream node if any.
    pub fn disconnect(&mut self, to: NodeId, input_slot: usize) -> Result<Option<NodeId>> {
        let max_ports = self.get_node(to)?.kind.max_inputs();
        if input_slot >= max_ports {
            return Err(TerrainError::InvalidInputPort {
                node: to,
                port: input_slot,
                max_ports,
            });
        }
        let node = self.get_node_mut(to)?;
        Ok(node.inputs[input_slot].take())
    }

    /// Resolve effective pixel grid resolution for `id`, inheriting from upstream when `Inherit`.
    pub fn effective_resolution(&self, id: NodeId) -> Result<u32> {
        let mut cache = BTreeMap::new();
        self.resolve_res_cached(id, &mut cache)
    }

    /// Compute the deterministic 256-bit Merkle digest for `id` over parameters, upstream hashes,
    /// effective resolution, and world bounds.
    pub fn node_merkle_hash(&self, id: NodeId) -> Result<MerkleHash> {
        let mut res_cache = BTreeMap::new();
        let mut hash_cache = BTreeMap::new();
        self.compute_hash_cached(id, &mut res_cache, &mut hash_cache)
    }

    /// Compute deterministic topological order across the entire graph (upstream before downstream).
    pub fn topological_order(&self) -> Result<Vec<NodeId>> {
        let live: Vec<NodeId> = self.node_ids().collect();
        self.kahn_sort(&live)
    }

    /// Compute minimal topological order required to evaluate `target` (ancestors + `target`).
    pub fn topological_order_for(&self, target: NodeId) -> Result<Vec<NodeId>> {
        let _ = self.get_node(target)?;
        let mut visited = BTreeSet::new();
        let mut stack = vec![target];
        while let Some(cur) = stack.pop() {
            if !visited.insert(cur) {
                continue;
            }
            let node = self.get_node(cur)?;
            for upstream in node.inputs.iter().flatten().copied() {
                stack.push(upstream);
            }
        }
        let subset: Vec<NodeId> = visited.into_iter().collect();
        self.kahn_sort(&subset)
    }

    /// Locate the unique `TerrainNodeKind::Output` node in the graph.
    pub fn find_output_node(&self) -> Result<NodeId> {
        let outputs: Vec<NodeId> = self
            .slots
            .iter()
            .filter_map(|slot| {
                slot.node.as_ref().and_then(|n| {
                    if matches!(n.kind, TerrainNodeKind::Output(_)) {
                        Some(n.id)
                    } else {
                        None
                    }
                })
            })
            .collect();
        match outputs.as_slice() {
            [] => Err(TerrainError::MissingOutputNode),
            [single] => Ok(*single),
            many => Err(TerrainError::AmbiguousOutputNodes { count: many.len() }),
        }
    }

    /// Evaluate the unique [`TerrainNodeKind::Output`] node lazily through `cache` and `backend`.
    pub fn evaluate(
        &self,
        cache: &mut GraphCache,
        backend: &dyn TerrainComputeBackend,
    ) -> Result<EvalReport> {
        let target = self.find_output_node()?;
        self.evaluate_node(target, cache, backend)
    }

    /// Evaluate `target` and any dirty upstream ancestors through `cache` and `backend`.
    pub fn evaluate_node(
        &self,
        target: NodeId,
        cache: &mut GraphCache,
        backend: &dyn TerrainComputeBackend,
    ) -> Result<EvalReport> {
        let order = self.topological_order_for(target)?;
        let mut res_cache = BTreeMap::new();
        let mut hash_cache = BTreeMap::new();
        let mut evaluated_nodes = Vec::new();
        let mut cached_nodes = Vec::new();
        let mut step_outputs: BTreeMap<NodeId, Arc<TerrainChunkOutput>> = BTreeMap::new();

        for &id in &order {
            let node = self.get_node(id)?;
            for port in 0..node.kind.required_inputs() {
                if node.inputs.get(port).copied().flatten().is_none() {
                    return Err(TerrainError::MissingRequiredInput { node: id, port });
                }
            }

            let res = self.resolve_res_cached(id, &mut res_cache)?;
            let hash = self.compute_hash_cached(id, &mut res_cache, &mut hash_cache)?;

            if let Some(cached) = cache.entries.get(&id)
                && cached.hash == hash
            {
                cache.total_hits += 1;
                cached_nodes.push(id);
                step_outputs.insert(id, Arc::clone(&cached.output));
                continue;
            }

            let mut input_refs: Vec<&TerrainChunkOutput> = Vec::with_capacity(node.inputs.len());
            for up_id in node.inputs.iter().flatten() {
                let up_out = step_outputs.get(up_id).ok_or_else(|| {
                    TerrainError::BackendExecution(format!(
                        "missing evaluated upstream output for {up_id}"
                    ))
                })?;
                input_refs.push(up_out.as_ref());
            }

            let mut chunk =
                backend.eval_node(node, &input_refs, res, self.bounds_min, self.world_size_m)?;
            if let (Some(blend), Some(before)) = (&node.blend, input_refs.first()) {
                blend.apply(before, &mut chunk)?;
            }
            chunk.content_hash = Some(hash);
            let arc_out = Arc::new(chunk);
            cache.entries.insert(
                id,
                CachedEntry {
                    hash,
                    output: Arc::clone(&arc_out),
                },
            );
            cache.total_misses += 1;
            evaluated_nodes.push(id);
            step_outputs.insert(id, arc_out);
        }

        let target_hash = *hash_cache.get(&target).ok_or(TerrainError::UnknownNode {
            index: target.index,
            generation: target.generation.get(),
        })?;
        let output = step_outputs
            .remove(&target)
            .ok_or(TerrainError::UnknownNode {
                index: target.index,
                generation: target.generation.get(),
            })?;

        Ok(EvalReport {
            target,
            target_hash,
            output,
            hits: cached_nodes.len(),
            misses: evaluated_nodes.len(),
            evaluated_nodes,
            cached_nodes,
        })
    }

    fn resolve_slot_index(&self, id: NodeId) -> Result<usize> {
        let idx = id.index as usize;
        match self.slots.get(idx) {
            Some(slot) if slot.generation == id.generation && slot.node.is_some() => Ok(idx),
            _ => Err(TerrainError::UnknownNode {
                index: id.index,
                generation: id.generation.get(),
            }),
        }
    }

    /// Check if `start` can reach `needle` along `upstream -> downstream` edges?
    /// Note: edges are stored backwards (`node.inputs`), so `to` reaches `from` forward iff
    /// `from` can reach `to` backwards along `inputs`!
    fn can_reach(&self, forward_start: NodeId, forward_goal: NodeId) -> Result<bool> {
        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::new();
        queue.push_back(forward_goal);
        while let Some(cur) = queue.pop_front() {
            if cur == forward_start {
                return Ok(true);
            }
            if !visited.insert(cur) {
                continue;
            }
            let node = self.get_node(cur)?;
            for up in node.inputs.iter().flatten().copied() {
                queue.push_back(up);
            }
        }
        Ok(false)
    }

    fn resolve_res_cached(&self, id: NodeId, cache: &mut BTreeMap<NodeId, u32>) -> Result<u32> {
        if let Some(&res) = cache.get(&id) {
            return Ok(res);
        }
        let node = self.get_node(id)?;
        let res = if let Some(explicit) = node.resolution.pixels() {
            explicit
        } else {
            let mut max_up: Option<u32> = None;
            for up_id in node.inputs.iter().flatten().copied() {
                let up_res = self.resolve_res_cached(up_id, cache)?;
                max_up = Some(max_up.map_or(up_res, |m| m.max(up_res)));
            }
            max_up.unwrap_or_else(|| self.default_resolution.pixels().unwrap_or(512))
        };
        cache.insert(id, res);
        Ok(res)
    }

    fn compute_hash_cached(
        &self,
        id: NodeId,
        res_cache: &mut BTreeMap<NodeId, u32>,
        hash_cache: &mut BTreeMap<NodeId, MerkleHash>,
    ) -> Result<MerkleHash> {
        if let Some(&existing) = hash_cache.get(&id) {
            return Ok(existing);
        }
        let node = self.get_node(id)?;
        let eff_res = self.resolve_res_cached(id, res_cache)?;

        let mut upstream_hashes = Vec::with_capacity(node.inputs.len());
        for opt_up in &node.inputs {
            if let Some(up_id) = opt_up {
                upstream_hashes.push(Some(
                    self.compute_hash_cached(*up_id, res_cache, hash_cache)?,
                ));
            } else {
                upstream_hashes.push(None);
            }
        }

        let mut h = MerkleHasher::default();
        h.write_vec2(self.bounds_min);
        h.write_f32(self.world_size_m);
        h.write_u32(eff_res);
        h.write_u8(node.resolution.tag_u8());
        node.kind.hash_params(&mut h);
        if let Some(blend) = &node.blend {
            hash_config(&mut h, blend);
        }
        h.write_u64(upstream_hashes.len() as u64);
        for (port, up_hash) in upstream_hashes.into_iter().enumerate() {
            h.write_u32(port as u32);
            match up_hash {
                Some(uh) => {
                    h.write_bool(true);
                    h.write_hash(uh);
                }
                None => h.write_bool(false),
            }
        }

        let digest = h.finish();
        hash_cache.insert(id, digest);
        Ok(digest)
    }

    fn kahn_sort(&self, nodes: &[NodeId]) -> Result<Vec<NodeId>> {
        let member_set: BTreeSet<NodeId> = nodes.iter().copied().collect();
        let mut in_degree: BTreeMap<NodeId, usize> = BTreeMap::new();
        let mut dependents: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();

        for &id in &member_set {
            let node = self.get_node(id)?;
            let mut deg = 0_usize;
            for up in node.inputs.iter().flatten().copied() {
                if member_set.contains(&up) {
                    deg += 1;
                    dependents.entry(up).or_default().push(id);
                }
            }
            in_degree.insert(id, deg);
        }

        let mut ready: BTreeSet<NodeId> = in_degree
            .iter()
            .filter_map(|(&id, &deg)| if deg == 0 { Some(id) } else { None })
            .collect();

        let mut order = Vec::with_capacity(member_set.len());
        while let Some(cur) = ready.pop_first() {
            order.push(cur);
            if let Some(deps) = dependents.get(&cur) {
                for &dep in deps {
                    if let Some(d) = in_degree.get_mut(&dep) {
                        *d -= 1;
                        if *d == 0 {
                            ready.insert(dep);
                        }
                    }
                }
            }
        }

        if order.len() != member_set.len() {
            let remaining = member_set
                .into_iter()
                .find(|id| !order.contains(id))
                .unwrap_or(nodes[0]);
            return Err(TerrainError::CycleDetected {
                from: remaining,
                to: remaining,
            });
        }
        Ok(order)
    }
}

/// Cached evaluation entry inside [`GraphCache`].
#[derive(Clone, Debug)]
struct CachedEntry {
    hash: MerkleHash,
    output: Arc<TerrainChunkOutput>,
}

/// Lazy dirty-node cache keyed by [`NodeId`] and validated by 256-bit [`MerkleHash`].
#[derive(Clone, Debug, Default, Resource)]
pub struct GraphCache {
    entries: BTreeMap<NodeId, CachedEntry>,
    total_hits: u64,
    total_misses: u64,
}

impl GraphCache {
    /// Create an empty graph evaluation cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Look up the cached output for `node` if present.
    #[must_use]
    pub fn get(&self, node: NodeId) -> Option<&Arc<TerrainChunkOutput>> {
        self.entries.get(&node).map(|e| &e.output)
    }

    /// Look up the cached [`MerkleHash`] for `node` if present.
    #[must_use]
    pub fn get_hash(&self, node: NodeId) -> Option<MerkleHash> {
        self.entries.get(&node).map(|e| e.hash)
    }

    /// Explicitly evict `node` from the cache.
    pub fn invalidate(&mut self, node: NodeId) -> bool {
        self.entries.remove(&node).is_some()
    }

    /// Clear all cached node outputs.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Number of cached node outputs currently stored.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the cache is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Cumulative cache hits across all evaluations.
    #[must_use]
    pub const fn total_hits(&self) -> u64 {
        self.total_hits
    }

    /// Cumulative cache misses across all evaluations.
    #[must_use]
    pub const fn total_misses(&self) -> u64 {
        self.total_misses
    }
}

/// Diagnostic summary & output produced by [`TerrainGraph::evaluate`] / [`TerrainGraph::evaluate_node`].
#[derive(Clone, Debug)]
pub struct EvalReport {
    pub target: NodeId,
    pub target_hash: MerkleHash,
    pub output: Arc<TerrainChunkOutput>,
    pub hits: usize,
    pub misses: usize,
    pub evaluated_nodes: Vec<NodeId>,
    pub cached_nodes: Vec<NodeId>,
}

/// Convenience constructor for [`NoiseBasis`] presets.
#[must_use]
pub fn default_ridged_noise(seed: u64) -> NoiseFbmConfig {
    NoiseFbmConfig {
        noise: NoiseConfig {
            seed,
            basis: NoiseBasis::Simplex,
            mode: NoiseMode::Ridged,
            ..Default::default()
        },
        base_height_m: 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_pool::CpuParallelBackend;

    #[test]
    fn merkle_hash_sensitivity_and_cycle_rejection() {
        let mut graph = TerrainGraph::new(Vec2::ZERO, 512.0, ResolutionTier::Res256);
        let noise = graph.add_node(TerrainNodeKind::NoiseFbm(NoiseFbmConfig::default()));
        let erosion = graph.add_node(TerrainNodeKind::HydraulicErosion(
            HydraulicErosionConfig::default(),
        ));
        let road = graph.add_node(TerrainNodeKind::RoadNetwork(RoadNetworkConfig::default()));
        let out = graph.add_node(TerrainNodeKind::Output(OutputConfig::default()));

        graph.connect(noise, erosion, 0).unwrap();
        graph.connect(erosion, road, 0).unwrap();
        graph.connect(road, out, 0).unwrap();

        // Self-loop and backward cycle must both be rejected without mutating graph
        assert!(matches!(
            graph.connect(noise, noise, 0),
            Err(TerrainError::CycleDetected { .. })
        ));
        assert!(matches!(
            graph.connect(out, noise, 0),
            Err(TerrainError::CycleDetected { .. })
        ));
        assert!(matches!(
            graph.connect(road, erosion, 1),
            Err(TerrainError::CycleDetected { .. })
        ));

        let h_out_0 = graph.node_merkle_hash(out).unwrap();
        let h_noise_0 = graph.node_merkle_hash(noise).unwrap();

        // 1. Downstream param change alters downstream hashes, leaves upstream unchanged
        if let TerrainNodeKind::RoadNetwork(cfg) = &mut graph.get_node_mut(road).unwrap().kind {
            cfg.road_half_width_m = 6.25;
        }
        let h_noise_1 = graph.node_merkle_hash(noise).unwrap();
        let h_out_1 = graph.node_merkle_hash(out).unwrap();
        assert_eq!(h_noise_0, h_noise_1);
        assert_ne!(h_out_0, h_out_1);

        // 2. Upstream param change propagates down to every descendant
        if let TerrainNodeKind::NoiseFbm(cfg) = &mut graph.get_node_mut(noise).unwrap().kind {
            cfg.noise.seed += 1;
        }
        let h_noise_2 = graph.node_merkle_hash(noise).unwrap();
        let h_out_2 = graph.node_merkle_hash(out).unwrap();
        assert_ne!(h_noise_1, h_noise_2);
        assert_ne!(h_out_1, h_out_2);

        // 3. Resolution tier change modifies Merkle hash
        graph
            .set_node_resolution(noise, ResolutionTier::Res512)
            .unwrap();
        let h_noise_3 = graph.node_merkle_hash(noise).unwrap();
        let h_out_3 = graph.node_merkle_hash(out).unwrap();
        assert_ne!(h_noise_2, h_noise_3);
        assert_ne!(h_out_2, h_out_3);
    }

    #[test]
    fn resolution_tier_inheritance_and_override() {
        let mut graph = TerrainGraph::new(Vec2::ZERO, 1024.0, ResolutionTier::Res256);
        let a = graph.add_node(TerrainNodeKind::NoiseFbm(NoiseFbmConfig::default()));
        let b = graph.add_node(TerrainNodeKind::ThermalErosion(
            ThermalErosionConfig::default(),
        ));
        let c = graph.add_node(TerrainNodeKind::RoadNetwork(RoadNetworkConfig::default()));
        let d = graph.add_node(TerrainNodeKind::Output(OutputConfig::default()));

        graph.connect(a, b, 0).unwrap();
        graph.connect(b, c, 0).unwrap();
        graph.connect(c, d, 0).unwrap();

        // All Inherit -> resolves to graph default 256
        assert_eq!(graph.effective_resolution(a).unwrap(), 256);
        assert_eq!(graph.effective_resolution(b).unwrap(), 256);
        assert_eq!(graph.effective_resolution(c).unwrap(), 256);
        assert_eq!(graph.effective_resolution(d).unwrap(), 256);

        // Override middle node C to Res1K -> A, B remain 256; C and inheriting D become 1024
        graph.set_node_resolution(c, ResolutionTier::Res1K).unwrap();
        assert_eq!(graph.effective_resolution(a).unwrap(), 256);
        assert_eq!(graph.effective_resolution(b).unwrap(), 256);
        assert_eq!(graph.effective_resolution(c).unwrap(), 1024);
        assert_eq!(graph.effective_resolution(d).unwrap(), 1024);

        // Override D down to Res512 -> C stays 1024, D becomes 512
        graph
            .set_node_resolution(d, ResolutionTier::Res512)
            .unwrap();
        assert_eq!(graph.effective_resolution(c).unwrap(), 1024);
        assert_eq!(graph.effective_resolution(d).unwrap(), 512);
    }

    #[test]
    fn lazy_cache_hits_upstream_when_downstream_edited() {
        let mut graph = TerrainGraph::new(Vec2::ZERO, 256.0, ResolutionTier::Res256);
        let noise = graph.add_node(TerrainNodeKind::NoiseFbm(NoiseFbmConfig::default()));
        let erosion = graph.add_node(TerrainNodeKind::ThermalErosion(ThermalErosionConfig {
            iterations: 3,
            ..Default::default()
        }));
        let road = graph.add_node(TerrainNodeKind::RoadNetwork(RoadNetworkConfig::default()));
        let out = graph.add_node(TerrainNodeKind::Output(OutputConfig::default()));

        graph.connect(noise, erosion, 0).unwrap();
        graph.connect(erosion, road, 0).unwrap();
        graph.connect(road, out, 0).unwrap();

        let backend = CpuParallelBackend::new(2);
        let mut cache = GraphCache::new();

        // First evaluation: all 4 nodes are cache misses
        let r1 = graph.evaluate(&mut cache, &backend).unwrap();
        assert_eq!(r1.misses, 4);
        assert_eq!(r1.hits, 0);
        assert_eq!(r1.evaluated_nodes, vec![noise, erosion, road, out]);

        // Second evaluation with no changes: 4 hits, 0 misses
        let r2 = graph.evaluate(&mut cache, &backend).unwrap();
        assert_eq!(r2.hits, 4);
        assert_eq!(r2.misses, 0);
        assert!(r2.evaluated_nodes.is_empty());

        // Edit downstream RoadNetwork: upstream noise + erosion MUST hit cache!
        if let TerrainNodeKind::RoadNetwork(cfg) = &mut graph.get_node_mut(road).unwrap().kind {
            cfg.ditch_depth_m = 0.65;
        }
        let r3 = graph.evaluate(&mut cache, &backend).unwrap();
        assert_eq!(r3.hits, 2);
        assert_eq!(r3.misses, 2);
        assert_eq!(r3.cached_nodes, vec![noise, erosion]);
        assert_eq!(r3.evaluated_nodes, vec![road, out]);
    }

    #[test]
    fn road_corridor_edit_recooks_collision_height_and_ecology() {
        use crate::roads::corridor::{RoadCorridorStyle, RoadEdge};

        let mut graph = TerrainGraph::new(Vec2::ZERO, 64.0, ResolutionTier::Res256);
        let mut flat = NoiseFbmConfig::default();
        flat.noise.amplitude = 0.0;
        let terrain = graph.add_node(TerrainNodeKind::NoiseFbm(flat));
        let road = graph.add_node(TerrainNodeKind::RoadNetwork(RoadNetworkConfig {
            waypoints: vec![Vec2::new(6.0, 32.0), Vec2::new(58.0, 32.0)],
            road_half_width_m: 2.65,
            corridor_style: Some(RoadCorridorStyle::LOGGING_ROAD),
            ..Default::default()
        }));
        let output = graph.add_node(TerrainNodeKind::Output(OutputConfig::default()));
        graph.connect(terrain, road, 0).unwrap();
        graph.connect(road, output, 0).unwrap();
        let mut cache = GraphCache::new();
        let backend = CpuParallelBackend::new(2);
        let before = graph.evaluate(&mut cache, &backend).unwrap();
        let mut cfg = match &graph.get_node(road).unwrap().kind {
            TerrainNodeKind::RoadNetwork(cfg) => cfg.clone(),
            _ => unreachable!(),
        };
        cfg.corridor_style.as_mut().unwrap().edges[1] = RoadEdge::RaisedBank;
        graph
            .set_node_kind(road, TerrainNodeKind::RoadNetwork(cfg))
            .unwrap();
        let after = graph.evaluate(&mut cache, &backend).unwrap();
        assert_eq!(after.cached_nodes, [terrain]);
        assert_eq!(after.evaluated_nodes, [road, output]);
        let pos = Vec2::new(18.0, 36.25);
        assert!(before.output.heightfield.sample_bilinear(pos) < -0.3);
        assert!(after.output.heightfield.sample_bilinear(pos) > 0.25);
        assert_ne!(before.output.roadside.cells, after.output.roadside.cells);
        assert_ne!(before.output.scatter_points, after.output.scatter_points);
    }

    #[test]
    fn arena_generation_invalidation_serde_and_error_guards() {
        let mut graph = TerrainGraph::new(Vec2::new(-256.0, -256.0), 512.0, ResolutionTier::Res256);
        assert!(matches!(
            graph.set_default_resolution(ResolutionTier::Inherit),
            Err(TerrainError::InvalidParameter(_))
        ));
        assert!(matches!(
            graph.find_output_node(),
            Err(TerrainError::MissingOutputNode)
        ));

        let n0 = graph.add_node(TerrainNodeKind::NoiseFbm(NoiseFbmConfig::default()));
        let n1 = graph.add_node(TerrainNodeKind::Mountain(MountainConfig::default()));
        let comb = graph.add_node(TerrainNodeKind::Combine(CombineConfig {
            op: CombineOp::Add,
            weight: 1.0,
        }));
        let out = graph.add_node(TerrainNodeKind::Output(OutputConfig::default()));

        graph.connect(n0, comb, 0).unwrap();
        graph.connect(n1, comb, 1).unwrap();
        graph.connect(comb, out, 0).unwrap();

        // Invalid port rejected
        assert!(matches!(
            graph.connect(n0, out, 5),
            Err(TerrainError::InvalidInputPort { .. })
        ));

        // Remove n1 -> slot 1 on comb is detached, stale handle errors, new node reuses slot with gen 2
        graph.remove_node(n1).unwrap();
        assert!(matches!(
            graph.get_node(n1),
            Err(TerrainError::UnknownNode { .. })
        ));
        let backend = CpuParallelBackend::new(1);
        let mut cache = GraphCache::new();
        assert!(matches!(
            graph.evaluate(&mut cache, &backend),
            Err(TerrainError::MissingRequiredInput { port: 1, .. })
        ));

        let n1_reused = graph.add_node(TerrainNodeKind::Mountain(MountainConfig::default()));
        assert_eq!(n1_reused.index, n1.index);
        assert_ne!(n1_reused.generation, n1.generation);
        graph.connect(n1_reused, comb, 1).unwrap();

        // Serde JSON roundtrip preserves hashes & topology identically
        let json = serde_json::to_string(&graph).unwrap();
        let restored: TerrainGraph = serde_json::from_str(&json).unwrap();
        assert_eq!(
            graph.node_merkle_hash(out).unwrap(),
            restored.node_merkle_hash(out).unwrap()
        );
        assert_eq!(
            graph.topological_order().unwrap(),
            restored.topological_order().unwrap()
        );

        // Multiple Output nodes trigger AmbiguousOutputNodes
        let _out2 = graph.add_node(TerrainNodeKind::Output(OutputConfig::default()));
        assert!(matches!(
            graph.find_output_node(),
            Err(TerrainError::AmbiguousOutputNodes { count: 2 })
        ));
    }

    #[test]
    fn multi_resolution_dag_evaluation_and_upstream_cache_isolation() {
        let mut graph = TerrainGraph::new(Vec2::ZERO, 512.0, ResolutionTier::Res256);
        let a = graph.add_node_with_resolution(
            TerrainNodeKind::NoiseFbm(NoiseFbmConfig::default()),
            ResolutionTier::Res256,
        );
        let b = graph.add_node_with_resolution(
            TerrainNodeKind::Mountain(MountainConfig::default()),
            ResolutionTier::Res256,
        );
        let comb = graph.add_node_with_resolution(
            TerrainNodeKind::Combine(CombineConfig {
                op: CombineOp::Add,
                weight: 0.5,
            }),
            ResolutionTier::Res512,
        );
        let out = graph.add_node(TerrainNodeKind::Output(OutputConfig {
            emit_analytical_masks: true,
            emit_scatter: false,
            scatter_spacing_m: 16.0,
        }));

        graph.connect(a, comb, 0).unwrap();
        graph.connect(b, comb, 1).unwrap();
        graph.connect(comb, out, 0).unwrap();

        let backend = CpuParallelBackend::new(2);
        let mut cache = GraphCache::new();
        let rep1 = graph.evaluate(&mut cache, &backend).unwrap();
        assert_eq!(rep1.output.heightfield.width, 512);
        assert_eq!(rep1.output.heightfield.height, 512);
        assert_eq!(cache.get(a).unwrap().heightfield.width, 256);
        assert_eq!(cache.get(b).unwrap().heightfield.width, 256);
        assert_eq!(rep1.misses, 4);

        // Edit Combine weight: A and B at 256 MUST stay cached!
        if let TerrainNodeKind::Combine(cfg) = &mut graph.get_node_mut(comb).unwrap().kind {
            cfg.weight = 0.8;
        }
        let rep2 = graph.evaluate(&mut cache, &backend).unwrap();
        assert_eq!(rep2.cached_nodes, vec![a, b]);
        assert_eq!(rep2.evaluated_nodes, vec![comb, out]);
    }

    fn landform_graph() -> (TerrainGraph, [NodeId; 8]) {
        let mut graph = TerrainGraph::new(Vec2::ZERO, 1200.0, ResolutionTier::Res256);
        let kinds = [
            TerrainNodeKind::NoiseFbm(NoiseFbmConfig {
                noise: NoiseConfig {
                    amplitude: 90.0,
                    frequency: 1.0 / 700.0,
                    ..Default::default()
                },
                base_height_m: 300.0,
            }),
            TerrainNodeKind::CarveBedrock(CarveConfig::default()),
            TerrainNodeKind::CarveWithRoutes(RouteCarveConfig::default()),
            TerrainNodeKind::Distort(DistortConfig::default()),
            TerrainNodeKind::FeatureMask(FeatureMaskConfig {
                name: "gentle".into(),
                slope_deg: Some([-10.0, 12.0]),
                ..Default::default()
            }),
            TerrainNodeKind::Terrace(TerraceConfig {
                step_m: 6.0,
                ..Default::default()
            }),
            TerrainNodeKind::PaintGround(GroundConfig::default()),
            TerrainNodeKind::Output(OutputConfig::default()),
        ];
        let ids = kinds.map(|kind| graph.add_node(kind));
        for pair in ids.windows(2) {
            graph.connect(pair[0], pair[1], 0).unwrap();
        }
        (graph, ids)
    }

    #[test]
    fn landform_nodes_run_in_one_graph_and_keep_their_layers() {
        let (graph, _) = landform_graph();
        let backend = CpuParallelBackend::default();
        let out = graph
            .evaluate(&mut GraphCache::new(), &backend)
            .unwrap()
            .output;
        for name in [
            "hardness",
            "bed_tone",
            "scree_m",
            "channel",
            "gentle",
            "bench",
            "openness",
            "ground_grass",
            "ground_trees",
            "ground_r",
        ] {
            assert!(out.masks.contains_key(name), "{name}");
        }
        assert!(out.heightfield.data.iter().all(|h| h.is_finite()));
        let json = serde_json::to_string(&graph).unwrap();
        assert_eq!(serde_json::from_str::<TerrainGraph>(&json).unwrap(), graph);
    }

    #[test]
    fn a_blend_limits_any_node_and_changes_its_hash() {
        let (mut graph, ids) = landform_graph();
        let backend = CpuParallelBackend::default();
        let mut cache = GraphCache::new();
        let before = graph
            .evaluate_node(ids[4], &mut cache, &backend)
            .unwrap()
            .output;
        let everywhere = graph.evaluate_node(ids[5], &mut cache, &backend).unwrap();
        let mut blend = NodeBlend {
            mask: "gentle".into(),
            strength: 1.0,
            invert: false,
        };
        graph.set_node_blend(ids[5], Some(blend.clone())).unwrap();
        let limited = graph.evaluate_node(ids[5], &mut cache, &backend).unwrap();
        assert_ne!(everywhere.target_hash, limited.target_hash);
        let (mut kept, mut changed) = (0, 0);
        for i in 0..256 * 256_u32 {
            let at = i as usize;
            let m = before.masks["gentle"].get_f32(i % 256, i / 256);
            let (old, new) = (
                before.heightfield.data[at],
                limited.output.heightfield.data[at],
            );
            if m == 0.0 {
                assert_eq!(old.to_bits(), new.to_bits());
                kept += 1;
            } else if m == 1.0 {
                assert_eq!(new, everywhere.output.heightfield.data[at]);
                changed += 1;
            }
        }
        assert!(kept > 500 && changed > 500, "{kept} {changed}");
        blend.mask = "missing".into();
        graph.set_node_blend(ids[5], Some(blend)).unwrap();
        assert!(graph.evaluate_node(ids[5], &mut cache, &backend).is_err());
    }
}
