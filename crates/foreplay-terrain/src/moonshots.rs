// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Wild Bet Moonshots:
//! - **Wild Bet 1 (`CompactWorldSeed`):** <10 KB lossless deterministic open-world seed
//!   encoding `TerrainGraph` + road/river splines + metadata.
//! - **Wild Bet 6 (`MicroReliefWaveletUpscaler`):** <64 KB deterministic Tiny-MLP +
//!   wavelet micro-relief upscaler (1m/texel `(height, slope, strata)` -> 2cm
//!   `micro_height_delta` + `micro_normal`) + [`MICRO_RELIEF_UPSCALER_WGSL`].
//! - **Wild Bet 7 (`LiveDriveSculptSession`):** Live incremental dirty-AABB evaluation
//!   emitting `HeightField` + `RoadsideField` + `ScatterPoint`s + `rapier3d`-ready
//!   column-major heightfields + `gpu_foliage_cull::GpuFoliageInstance` batches with
//!   sub-millisecond dirty-only cache hits.

use std::sync::Arc;
use std::time::Instant;

use bevy_math::{Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_core::pcg::CatmullRomSpline3D;
use foreplay_core::pcg_graph::{
    CorridorMode, PrunePriority, PruneSpace, SelfPruneConfig, SlopeAltitudeFilter,
    SplineCorridorConfig, carve_spline_corridor, filter_by_slope_and_altitude, self_prune_bounds,
};
use foreplay_render::gpu_foliage_cull::GpuFoliageInstance;
use serde::{Deserialize, Serialize};

use crate::cliffs::StrataStack;
use crate::field::{HeightField, RoadsideCell, RoadsideField, ScatterPoint, TerrainChunkOutput};
use crate::gpu_pool::TerrainComputeBackend;
use crate::graph::{
    Cliff27DConfig, ColorizeConfig, ColorizePreset, CombineConfig, CombineOp, GraphCache,
    HydraulicErosionConfig, MerkleHash, MerkleHasher, MountainConfig, MountainMode, NodeId,
    NoiseFbmConfig, OutputConfig, ResolutionTier, RoadNetworkConfig, SRiverConfig, TerrainGraph,
    TerrainNodeKind, ThermalErosionConfig,
};
use crate::noise::{NoiseBasis, NoiseConfig, NoiseMode, fold_seed_u64, hash2_u32};
use crate::roads::{RoadSpline, RoadWidthProfile};
use crate::roadside::{RoadsideScatterKind, RoadsideZone, classify_roadside_zone, to_pcg_points};
use crate::{Result, TerrainError};

// ---------------------------------------------------------------------------
// Wild Bet 1: 10 KB AAA Open World Seed (CompactWorldSeed)
// ---------------------------------------------------------------------------

/// Magic header identifying serialized [`CompactWorldSeed`] payloads.
const WORLD_SEED_MAGIC: &[u8; 8] = b"FPWSEED1";
/// Maximum target seed size budget (10 KB = 10,240 bytes).
pub const MAX_COMPACT_WORLD_SEED_BYTES: usize = 10_240;
/// Hard decompression safety cap (4 MiB).
const MAX_DECOMPRESSED_SEED_BYTES: usize = 4 * 1024 * 1024;

/// World-level metadata bundled inside a [`CompactWorldSeed`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldSeedMetadata {
    pub name: String,
    pub author: String,
    pub world_seed: u64,
    pub sea_level_m: f32,
    pub sun_dir: Vec3,
    pub colorize_preset: ColorizePreset,
    pub tags: Vec<String>,
}

impl Default for WorldSeedMetadata {
    fn default() -> Self {
        Self {
            name: "Fernbank Highlands".into(),
            author: "Foreplay".into(),
            world_seed: 2026_0001,
            sea_level_m: 0.0,
            sun_dir: Vec3::new(0.45, 0.80, 0.38),
            colorize_preset: ColorizePreset::FernbankTemperate,
            tags: vec!["open_world".into(), "roads".into(), "rivers".into()],
        }
    }
}

/// Complete parametric world seed serializing an entire multi-node open world
/// (`TerrainGraph` + road splines + river splines + metadata) under 10 KB.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompactWorldSeed {
    pub metadata: WorldSeedMetadata,
    pub graph: TerrainGraph,
    pub road_splines: Vec<RoadSpline>,
    pub river_splines: Vec<SRiverConfig>,
}

impl CompactWorldSeed {
    /// Construct a representative multi-node open world containing mountain uplift,
    /// hydraulic/thermal erosion, meandering rivers, routed roads, 2.7D cliffs, and biome LUTs.
    #[must_use]
    pub fn demo_open_world(seed: u64) -> Self {
        let mut graph = TerrainGraph::new(Vec2::ZERO, 2048.0, ResolutionTier::Res1K);
        let noise = graph.add_node(TerrainNodeKind::NoiseFbm(NoiseFbmConfig {
            noise: NoiseConfig {
                seed,
                basis: NoiseBasis::Simplex,
                mode: NoiseMode::DomainWarp,
                frequency: 0.0025,
                octaves: 5,
                amplitude: 95.0,
                ..Default::default()
            },
            base_height_m: 20.0,
        }));
        let mountain = graph.add_node(TerrainNodeKind::Mountain(MountainConfig {
            mode: MountainMode::Imposing,
            seed: seed.wrapping_add(11),
            center: Vec2::new(1120.0, 960.0),
            radius_m: 580.0,
            peak_height_m: 420.0,
            ridge_sharpness: 1.75,
            uplift_iterations: 16,
        }));
        let combine = graph.add_node(TerrainNodeKind::Combine(CombineConfig {
            op: CombineOp::Add,
            weight: 1.0,
        }));
        let thermal = graph.add_node(TerrainNodeKind::ThermalErosion(ThermalErosionConfig {
            iterations: 10,
            talus_angle_deg: 36.0,
            transfer_rate: 0.42,
        }));
        let hydro = graph.add_node(TerrainNodeKind::HydraulicErosion(HydraulicErosionConfig {
            iterations: 14,
            ..Default::default()
        }));
        let river_cfg = SRiverConfig {
            waypoints: vec![
                Vec2::new(220.0, 140.0),
                Vec2::new(680.0, 740.0),
                Vec2::new(1240.0, 1340.0),
                Vec2::new(1880.0, 1920.0),
            ],
            channel_width_m: 18.0,
            channel_depth_m: 5.5,
            meander_amplitude_m: 44.0,
            meander_wavelength_m: 220.0,
            bank_shoulder_m: 16.0,
            flow_speed_mps: 2.8,
            seed: seed.wrapping_add(37),
        };
        let river = graph.add_node(TerrainNodeKind::SRiver(river_cfg.clone()));

        let road_pts = vec![
            Vec2::new(120.0, 1024.0),
            Vec2::new(640.0, 920.0),
            Vec2::new(1080.0, 1180.0),
            Vec2::new(1640.0, 860.0),
            Vec2::new(1960.0, 1040.0),
        ];
        let road = graph.add_node(TerrainNodeKind::RoadNetwork(RoadNetworkConfig {
            waypoints: road_pts.clone(),
            seed: seed.wrapping_add(73),
            ..Default::default()
        }));
        let cliff = graph.add_node(TerrainNodeKind::Cliff27D(Cliff27DConfig {
            seed: seed.wrapping_add(99),
            ..Default::default()
        }));
        let color = graph.add_node(TerrainNodeKind::Colorize(ColorizeConfig::default()));
        let output = graph.add_node(TerrainNodeKind::Output(OutputConfig::default()));

        let _ = graph.connect(noise, combine, 0);
        let _ = graph.connect(mountain, combine, 1);
        let _ = graph.connect(combine, thermal, 0);
        let _ = graph.connect(thermal, hydro, 0);
        let _ = graph.connect(hydro, river, 0);
        let _ = graph.connect(river, road, 0);
        let _ = graph.connect(road, cliff, 0);
        let _ = graph.connect(cliff, color, 0);
        let _ = graph.connect(color, output, 0);

        Self {
            metadata: WorldSeedMetadata {
                world_seed: seed,
                ..Default::default()
            },
            graph,
            road_splines: vec![RoadSpline::new(road_pts, RoadWidthProfile::default())],
            river_splines: vec![river_cfg],
        }
    }

    /// Encode this world seed into compact, checksummed binary bytes (`FPWSEED1` + LZ77).
    pub fn to_seed_bytes(&self) -> Result<Vec<u8>> {
        let json_bytes = serde_json::to_vec(self)
            .map_err(|e| TerrainError::Serialization(format!("json encode failed: {e}")))?;
        if json_bytes.len() > MAX_DECOMPRESSED_SEED_BYTES {
            return Err(TerrainError::Serialization(
                "world seed exceeds maximum allowed uncompressed payload".into(),
            ));
        }

        let checksum = payload_checksum(&json_bytes);
        let compressed = lz77_compress(&json_bytes);

        let mut out = Vec::with_capacity(16 + compressed.len());
        out.extend_from_slice(WORLD_SEED_MAGIC);
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&compressed);
        Ok(out)
    }

    /// Decode a [`CompactWorldSeed`] from bytes produced by [`Self::to_seed_bytes`].
    pub fn from_seed_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 16 {
            return Err(TerrainError::Serialization(
                "compact world seed truncated (< 16 bytes)".into(),
            ));
        }
        if &bytes[..8] != WORLD_SEED_MAGIC {
            return Err(TerrainError::Serialization(
                "invalid compact world seed magic header".into(),
            ));
        }
        let expected_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        if expected_len > MAX_DECOMPRESSED_SEED_BYTES {
            return Err(TerrainError::Serialization(format!(
                "decompressed size {expected_len} exceeds safety limit"
            )));
        }
        let expected_crc = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let raw_json = lz77_decompress(&bytes[16..], expected_len)?;
        let actual_crc = payload_checksum(&raw_json);
        if actual_crc != expected_crc {
            return Err(TerrainError::Serialization(format!(
                "checksum mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
            )));
        }

        serde_json::from_slice(&raw_json)
            .map_err(|e| TerrainError::Serialization(format!("json decode failed: {e}")))
    }

    /// Serialized byte length of this world seed.
    pub fn serialized_byte_size(&self) -> Result<usize> {
        Ok(self.to_seed_bytes()?.len())
    }
}

fn payload_checksum(bytes: &[u8]) -> u32 {
    let mut h = MerkleHasher::new(b"fp-world-seed-crc");
    h.write_bytes(bytes);
    let digest = h.finish();
    (digest.0[0] ^ (digest.0[0] >> 32)) as u32
}

/// Deterministic sliding-window LZ77 compressor (window <= 4096, match len 3..=18).
fn lz77_compress(src: &[u8]) -> Vec<u8> {
    if src.is_empty() {
        return Vec::new();
    }
    let mut head = [-1_i32; 4096];
    let mut prev = vec![-1_i32; src.len()];
    let mut out = Vec::with_capacity(src.len() / 2);

    let hash3 = |pos: usize| -> usize {
        if pos + 2 >= src.len() {
            return 0;
        }
        let v = (usize::from(src[pos]) << 10)
            ^ (usize::from(src[pos + 1]) << 5)
            ^ usize::from(src[pos + 2]);
        v & 4095
    };

    let mut pos = 0_usize;
    while pos < src.len() {
        let tag_pos = out.len();
        out.push(0_u8);
        let mut tag = 0_u8;

        for bit in 0..8_u8 {
            if pos >= src.len() {
                break;
            }
            let mut best_len = 0_usize;
            let mut best_dist = 0_usize;

            if pos + 3 <= src.len() {
                let h = hash3(pos);
                let mut cand = head[h];
                let mut chain_steps = 0_usize;
                let max_end = (pos + 18).min(src.len());
                while cand >= 0 && chain_steps < 32 {
                    let c_idx = cand as usize;
                    let dist = pos - c_idx;
                    if dist == 0 || dist > 4096 {
                        break;
                    }
                    let mut m_len = 0_usize;
                    while pos + m_len < max_end && src[c_idx + m_len] == src[pos + m_len] {
                        m_len += 1;
                    }
                    if m_len >= 3 && m_len > best_len {
                        best_len = m_len;
                        best_dist = dist;
                        if m_len == 18 {
                            break;
                        }
                    }
                    cand = prev[c_idx];
                    chain_steps += 1;
                }
            }

            if best_len >= 3 {
                tag |= 1_u8 << bit;
                let token: u16 = (((best_dist - 1) as u16) << 4) | ((best_len - 3) as u16);
                out.extend_from_slice(&token.to_le_bytes());
                for k in 0..best_len {
                    let p = pos + k;
                    if p + 3 <= src.len() {
                        let h = hash3(p);
                        prev[p] = head[h];
                        head[h] = p as i32;
                    }
                }
                pos += best_len;
            } else {
                out.push(src[pos]);
                if pos + 3 <= src.len() {
                    let h = hash3(pos);
                    prev[pos] = head[h];
                    head[h] = pos as i32;
                }
                pos += 1;
            }
        }
        out[tag_pos] = tag;
    }
    out
}

fn lz77_decompress(src: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(expected_len);
    let mut i = 0_usize;
    while i < src.len() && out.len() < expected_len {
        let tag = src[i];
        i += 1;
        for bit in 0..8_u8 {
            if out.len() >= expected_len || i >= src.len() {
                break;
            }
            if (tag & (1_u8 << bit)) != 0 {
                if i + 2 > src.len() {
                    return Err(TerrainError::Serialization(
                        "truncated LZ77 match token".into(),
                    ));
                }
                let token = u16::from_le_bytes([src[i], src[i + 1]]);
                i += 2;
                let dist = ((token >> 4) as usize) + 1;
                let len = ((token & 0x0F) as usize) + 3;
                if dist > out.len() {
                    return Err(TerrainError::Serialization(
                        "invalid LZ77 backreference offset".into(),
                    ));
                }
                if out.len() + len > expected_len {
                    return Err(TerrainError::Serialization(
                        "LZ77 payload exceeds expected uncompressed length".into(),
                    ));
                }
                for _ in 0..len {
                    let b = out[out.len() - dist];
                    out.push(b);
                }
            } else {
                out.push(src[i]);
                i += 1;
            }
        }
    }
    if out.len() != expected_len {
        return Err(TerrainError::Serialization(format!(
            "decompressed length mismatch: expected {expected_len}, got {}",
            out.len()
        )));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Wild Bet 6: InfiniteDiffusion-Style Tiny-MLP / Wavelet / Gabor Micro-Relief Upscaler
// ---------------------------------------------------------------------------

/// Maximum float count fitting inside a 64 KB weight table (`16,384 * 4 = 65,536 B`).
pub const MAX_MICRO_RELIEF_WEIGHTS: usize = 16_384;

const MLP_IN: usize = 14;
const MLP_H1: usize = 16;
const MLP_H2: usize = 8;
const MLP_OUT: usize = 3;
const WAVELET_ATOMS: usize = 256;
const GABOR_WEIGHTS: usize = 64;
const TOTAL_MICRO_WEIGHTS: usize = MLP_IN * MLP_H1
    + MLP_H1
    + MLP_H1 * MLP_H2
    + MLP_H2
    + MLP_H2 * MLP_OUT
    + MLP_OUT
    + WAVELET_ATOMS
    + GABOR_WEIGHTS;

/// Single 2cm micro-relief sample produced by [`MicroReliefWaveletUpscaler`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MicroReliefSample {
    /// Sub-meter high-frequency height delta in meters (`[-micro_amplitude_m, +micro_amplitude_m]`).
    pub micro_height_delta: f32,
    /// Unit micro-surface normal combining wavelet, Gabor & Tiny-MLP gradients.
    pub micro_normal: Vec3,
}

/// Upscaled 2cm-resolution micro-relief tile output.
#[derive(Clone, Debug, PartialEq)]
pub struct MicroReliefTileOutput {
    pub width: u32,
    pub height: u32,
    pub texel_size_m: f32,
    pub height_deltas: Vec<f32>,
    pub normals: Vec<Vec3>,
}

/// Deterministic `< 64 KB` `InfiniteDiffusion`-style Tiny-MLP + multi-scale Haar/Gabor
/// wavelet upscaler converting `1m/texel (height, slope, strata, root_litter)` into
/// `2cm` micro-relief detail (`micro_height_delta`, `micro_normal`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MicroReliefWaveletUpscaler {
    /// Deterministic packed weight table (`<= 16,384` floats, `< 64 KB`):
    /// `[W1(14x16), b1(16), W2(16x8), b2(8), W3(8x3), b3(3), wavelet_atoms(256), gabor(64)]`.
    pub weights: Vec<f32>,
    pub micro_amplitude_m: f32,
    pub seed: u64,
}

impl Default for MicroReliefWaveletUpscaler {
    fn default() -> Self {
        Self::new(6060)
    }
}

impl MicroReliefWaveletUpscaler {
    /// Construct a deterministic Tiny-MLP + multi-scale wavelet/Gabor micro-relief upscaler (`< 64 KB`).
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let mut weights = Vec::with_capacity(TOTAL_MICRO_WEIGHTS);
        let s32 = fold_seed_u64(seed);
        let next_signed = |idx: usize, scale: f32| -> f32 {
            let h = hash2_u32(idx as i32, (idx / 17) as i32, s32);
            let u = ((h >> 8) as f32) * (1.0 / 16_777_216.0);
            (u * 2.0 - 1.0) * scale
        };

        let mut cursor = 0_usize;
        // W1: 14 x 16
        for _ in 0..(MLP_IN * MLP_H1) {
            weights.push(next_signed(cursor, 0.34));
            cursor += 1;
        }
        // b1: 16
        for _ in 0..MLP_H1 {
            weights.push(next_signed(cursor, 0.08));
            cursor += 1;
        }
        // W2: 16 x 8
        for _ in 0..(MLP_H1 * MLP_H2) {
            weights.push(next_signed(cursor, 0.40));
            cursor += 1;
        }
        // b2: 8
        for _ in 0..MLP_H2 {
            weights.push(next_signed(cursor, 0.05));
            cursor += 1;
        }
        // W3: 8 x 3
        for _ in 0..(MLP_H2 * MLP_OUT) {
            weights.push(next_signed(cursor, 0.48));
            cursor += 1;
        }
        // b3: 3 (zero bias for balanced mean zero relief)
        weights.extend_from_slice(&[0.0, 0.0, 0.0]);
        cursor += MLP_OUT;

        // 256-float 16x16 Haar/Gabor wavelet atom dictionary
        for atom in 0..WAVELET_ATOMS {
            let ax = (atom % 16) as f32 / 16.0;
            let az = (atom / 16) as f32 / 16.0;
            let haar = if ((atom % 16) < 8) ^ ((atom / 16) < 8) {
                0.28
            } else {
                -0.28
            };
            let ripple = 0.45
                * libm::sinf(ax * std::f32::consts::TAU * 2.0)
                * libm::cosf(az * std::f32::consts::TAU * 3.0);
            let jitter = next_signed(cursor, 0.32);
            weights.push((haar + ripple + jitter).clamp(-1.0, 1.0));
            cursor += 1;
        }

        // 64-float multi-scale InfiniteDiffusion Gabor band dictionary
        for g in 0..GABOR_WEIGHTS {
            let band = (g / 16) as f32;
            let u = (g % 16) as f32 / 16.0;
            let val = 0.55 * libm::cosf(u * std::f32::consts::TAU * (band + 1.0))
                + next_signed(cursor, 0.35);
            weights.push(val.clamp(-1.0, 1.0));
            cursor += 1;
        }

        debug_assert_eq!(weights.len(), TOTAL_MICRO_WEIGHTS);
        debug_assert!(weights.len() <= MAX_MICRO_RELIEF_WEIGHTS);

        Self {
            weights,
            micro_amplitude_m: 0.06,
            seed,
        }
    }

    /// Byte size of the packed weight table (guaranteed `< 65_536` bytes).
    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        self.weights.len() * std::mem::size_of::<f32>()
    }

    /// Evaluate 2cm micro-relief (`micro_height_delta`, `micro_normal`) at `world_xz`
    /// given coarse 1m `(height, slope_deg, strata_hardness)` (`root_litter = 0.0`).
    #[must_use]
    pub fn eval_sample(
        &self,
        world_xz: Vec2,
        height: f32,
        slope_deg: f32,
        strata_hardness: f32,
    ) -> MicroReliefSample {
        self.eval_sample_with_litter(world_xz, height, slope_deg, strata_hardness, 0.0)
    }

    /// Evaluate `InfiniteDiffusion`-style 2cm micro-relief (`micro_height_delta`, `micro_normal`)
    /// at `world_xz` conditioned on `(height, slope_deg, strata_hardness, root_litter_mask)`.
    #[must_use]
    pub fn eval_sample_with_litter(
        &self,
        world_xz: Vec2,
        height: f32,
        slope_deg: f32,
        strata_hardness: f32,
        root_litter: f32,
    ) -> MicroReliefSample {
        if self.weights.len() < TOTAL_MICRO_WEIGHTS {
            return MicroReliefSample {
                micro_height_delta: 0.0,
                micro_normal: Vec3::Y,
            };
        }

        let norm_h = libm::tanhf(height * 0.015);
        let norm_slope = (slope_deg / 90.0).clamp(0.0, 1.0);
        let norm_strata = strata_hardness.clamp(0.1, 1.0);
        let norm_litter = root_litter.clamp(0.0, 1.0);

        // 4-band spatial Haar/sinusoid wavelet projection at 0.02m..0.50m scales
        let freqs = [3.5_f32, 11.0, 31.0, 78.0];
        let mut x_in = [0.0_f32; MLP_IN];
        for (band, &freq) in freqs.iter().enumerate() {
            let px = world_xz.x * freq;
            let pz = world_xz.y * freq;
            x_in[band * 2] = libm::sinf(px + pz * 0.37) * libm::cosf(pz * 0.81);
            x_in[band * 2 + 1] = libm::cosf(px * 0.73 - pz) * libm::sinf(px * 0.41 + pz);
        }
        x_in[8] = norm_h;
        x_in[9] = norm_slope;
        x_in[10] = norm_strata;
        x_in[11] = norm_litter;
        x_in[12] = norm_slope * norm_strata;
        x_in[13] = norm_litter * (1.0 - norm_slope);

        let w1_off = 0_usize;
        let b1_off = w1_off + MLP_IN * MLP_H1;
        let w2_off = b1_off + MLP_H1;
        let b2_off = w2_off + MLP_H1 * MLP_H2;
        let w3_off = b2_off + MLP_H2;
        let b3_off = w3_off + MLP_H2 * MLP_OUT;
        let atom_off = b3_off + MLP_OUT;
        let gabor_off = atom_off + WAVELET_ATOMS;

        // Layer 1: 14 -> 16 (tanh)
        let mut h1 = [0.0_f32; MLP_H1];
        for (j, out_h1) in h1.iter_mut().enumerate() {
            let mut acc = self.weights[b1_off + j];
            for (i, &xi) in x_in.iter().enumerate() {
                acc += xi * self.weights[w1_off + i * MLP_H1 + j];
            }
            *out_h1 = libm::tanhf(acc);
        }

        // Layer 2: 16 -> 8 (tanh)
        let mut h2 = [0.0_f32; MLP_H2];
        for (j, out_h2) in h2.iter_mut().enumerate() {
            let mut acc = self.weights[b2_off + j];
            for (i, &hi) in h1.iter().enumerate() {
                acc += hi * self.weights[w2_off + i * MLP_H2 + j];
            }
            *out_h2 = libm::tanhf(acc);
        }

        // Layer 3: 8 -> 3
        let mut out3 = [0.0_f32; MLP_OUT];
        for (j, o) in out3.iter_mut().enumerate() {
            let mut acc = self.weights[b3_off + j];
            for (i, &hi) in h2.iter().enumerate() {
                acc += hi * self.weights[w3_off + i * MLP_OUT + j];
            }
            *o = acc;
        }

        // Sample 256-entry 16x16 bilinear wavelet codebook at 2cm sub-texel coordinates
        let gx = (world_xz.x * 12.5).rem_euclid(16.0);
        let gz = (world_xz.y * 12.5).rem_euclid(16.0);
        let x0 = (libm::floorf(gx) as usize) % 16;
        let z0 = (libm::floorf(gz) as usize) % 16;
        let x1 = (x0 + 1) % 16;
        let z1 = (z0 + 1) % 16;
        let tx = gx - libm::floorf(gx);
        let tz = gz - libm::floorf(gz);
        let sx = tx * tx * (3.0 - 2.0 * tx);
        let sz = tz * tz * (3.0 - 2.0 * tz);
        let dsx = 6.0 * tx * (1.0 - tx);
        let dsz = 6.0 * tz * (1.0 - tz);
        let a00 = self.weights[atom_off + z0 * 16 + x0];
        let a10 = self.weights[atom_off + z0 * 16 + x1];
        let a01 = self.weights[atom_off + z1 * 16 + x0];
        let a11 = self.weights[atom_off + z1 * 16 + x1];
        let r0 = a00 + (a10 - a00) * sx;
        let r1 = a01 + (a11 - a01) * sx;
        let atom_val = r0 + (r1 - r0) * sz;
        let atom_dx = ((a10 - a00) * (1.0 - sz) + (a11 - a01) * sz) * dsx * 12.5;
        let atom_dz = (r1 - r0) * dsz * 12.5;

        // InfiniteDiffusion multi-scale anisotropic Gabor impulse synthesis (4.0/m & 16.0/m)
        let s32 = fold_seed_u64(self.seed);
        let mut gabor_val = 0.0_f32;
        let mut gabor_dx = 0.0_f32;
        let mut gabor_dz = 0.0_f32;
        for (band_idx, &(cell_freq, omega, amp_w)) in
            [(4.5_f32, 9.0_f32, 0.55_f32), (16.0_f32, 11.5_f32, 0.35_f32)]
                .iter()
                .enumerate()
        {
            let px = world_xz.x * cell_freq;
            let pz = world_xz.y * cell_freq;
            let fx = libm::floorf(px);
            let fz = libm::floorf(pz);
            let ix = fx as i32;
            let iz = fz as i32;
            let band_seed = s32.wrapping_add((band_idx as u32 + 1) * 7919);
            let dict_w = 0.75 + 0.25 * self.weights[gabor_off + band_idx * 16];
            for dz in -1_i32..=1 {
                for dx in -1_i32..=1 {
                    let h_cell = hash2_u32(ix + dx, iz + dz, band_seed);
                    let jx = (h_cell & 0xFFFF) as f32 * (1.0 / 65_536.0);
                    let jz = ((h_cell >> 16) & 0xFFFF) as f32 * (1.0 / 65_536.0);
                    let rx = px - (fx + dx as f32 + jx);
                    let rz = pz - (fz + dz as f32 + jz);
                    let r2 = rx * rx + rz * rz;
                    let theta_hash =
                        (((h_cell >> 8) & 0xFF) as f32 / 255.0) * std::f32::consts::TAU;
                    let theta_strata = norm_strata * 1.1;
                    let theta =
                        theta_strata + (theta_hash - theta_strata) * (0.2 + 0.8 * norm_litter);
                    let c_th = libm::cosf(theta);
                    let s_th = libm::sinf(theta);
                    let proj = rx * c_th + rz * s_th;
                    let env = libm::expf(-3.6 * r2);
                    let phase = proj * omega;
                    let cp = libm::cosf(phase);
                    let sp = libm::sinf(phase);
                    let w_g = amp_w * dict_w;
                    gabor_val += w_g * env * cp;
                    let d_env_dx = -7.2 * rx * env;
                    let d_env_dz = -7.2 * rz * env;
                    gabor_dx += w_g * (d_env_dx * cp - env * sp * omega * c_th) * cell_freq;
                    gabor_dz += w_g * (d_env_dz * cp - env * sp * omega * s_th) * cell_freq;
                }
            }
        }

        // Macro-micro coherence gain: rock strata sharpen crags; root litter softens stone into organic duff mounds
        let rock_gain = (0.35 + 0.65 * (0.45 * norm_slope + 0.55 * norm_strata))
            * (1.0 - 0.55 * norm_litter)
            + 0.30 * norm_litter;
        let rock_gain = rock_gain.clamp(0.15, 1.25);

        let delta_raw =
            0.48 * libm::tanhf(out3[0]) + 0.27 * atom_val + 0.25 * libm::tanhf(gabor_val);
        let micro_height_delta = (delta_raw * self.micro_amplitude_m * rock_gain)
            .clamp(-self.micro_amplitude_m, self.micro_amplitude_m);

        let grad_x = (0.38 * libm::tanhf(out3[1]) + 0.025 * atom_dx + 0.015 * gabor_dx) * rock_gain;
        let grad_z = (0.38 * libm::tanhf(out3[2]) + 0.025 * atom_dz + 0.015 * gabor_dz) * rock_gain;
        let micro_normal = Vec3::new(-grad_x, 1.0, -grad_z).normalize_or(Vec3::Y);

        MicroReliefSample {
            micro_height_delta,
            micro_normal,
        }
    }

    /// Upscale a coarse `1m/texel` window (`coarse_cells x coarse_cells`) by `subdivision`
    /// (e.g., `50` -> `0.02m` / 2cm per texel) into micro-height deltas and normals.
    pub fn upscale_tile(
        &self,
        height: &HeightField,
        strata: Option<&StrataStack>,
        tile_origin_cell: [u32; 2],
        coarse_cells: u32,
        subdivision: u32,
    ) -> Result<MicroReliefTileOutput> {
        self.upscale_tile_with_litter(
            height,
            strata,
            None,
            tile_origin_cell,
            coarse_cells,
            subdivision,
        )
    }

    /// Upscale a coarse `1m/texel` window conditioned on `(height, slope, strata, root_litter_mask)`.
    pub fn upscale_tile_with_litter(
        &self,
        height: &HeightField,
        strata: Option<&StrataStack>,
        root_litter: Option<&crate::field::MaskField>,
        tile_origin_cell: [u32; 2],
        coarse_cells: u32,
        subdivision: u32,
    ) -> Result<MicroReliefTileOutput> {
        if coarse_cells == 0 || subdivision == 0 {
            return Err(TerrainError::InvalidDimensions {
                width: coarse_cells,
                height: subdivision,
            });
        }
        let out_w = coarse_cells.saturating_mul(subdivision);
        let out_h = coarse_cells.saturating_mul(subdivision);
        let total = (out_w as usize).checked_mul(out_h as usize).ok_or(
            TerrainError::InvalidDimensions {
                width: out_w,
                height: out_h,
            },
        )?;

        let texel_size_m = height.cell_size / subdivision as f32;
        let base_origin = height.cell_world_pos(
            tile_origin_cell[0].min(height.width.saturating_sub(1)),
            tile_origin_cell[1].min(height.height.saturating_sub(1)),
        );

        let mut height_deltas = Vec::with_capacity(total);
        let mut normals = Vec::with_capacity(total);
        for z in 0..out_h {
            let wz = base_origin.y + z as f32 * texel_size_m;
            for x in 0..out_w {
                let wx = base_origin.x + x as f32 * texel_size_m;
                let wp = Vec2::new(wx, wz);
                let h = height.sample_bilinear(wp);
                let slope_deg = height.slope_at(wp).to_degrees();
                let hard = strata.map_or(0.65, |s| s.sample_hardness(Vec3::new(wx, h, wz)));
                let litter = root_litter.map_or(0.0, |m| {
                    let g = height.world_to_grid(wp);
                    let mx = (libm::roundf(g.x) as u32).min(m.width.saturating_sub(1));
                    let mz = (libm::roundf(g.y) as u32).min(m.height.saturating_sub(1));
                    m.get_f32(mx, mz)
                });
                let sample = self.eval_sample_with_litter(wp, h, slope_deg, hard, litter);
                height_deltas.push(sample.micro_height_delta);
                normals.push(sample.micro_normal);
            }
        }

        Ok(MicroReliefTileOutput {
            width: out_w,
            height: out_h,
            texel_size_m,
            height_deltas,
            normals,
        })
    }

    /// Execute [`MICRO_RELIEF_UPSAMPLE_WGSL`] directly on a live `wgpu::Device` & `wgpu::Queue`
    /// mapping `1m` `[height, slope_deg, strata_hardness, root_litter]` texels to `2cm` detail.
    #[allow(clippy::too_many_arguments)]
    pub fn upscale_tile_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        coarse_h_slope_strata_litter: &[[f32; 4]],
        coarse_w: u32,
        coarse_h: u32,
        origin_xz: Vec2,
        coarse_cell_size: f32,
        subdivision: u32,
    ) -> Result<MicroReliefTileOutput> {
        use foreplay_render::gpu_scratch::{
            ComputeBinding, create_buffer_bind_group, create_compute_bgl, create_compute_pipelines,
            create_readback_buffer, create_storage_buffer, create_storage_init_buffer,
            create_uniform_buffer, encode_compute_pass, read_mapped_pod_into,
        };
        if coarse_w == 0 || coarse_h == 0 || subdivision == 0 {
            return Err(TerrainError::InvalidDimensions {
                width: coarse_w,
                height: subdivision,
            });
        }
        let expected_coarse = coarse_w as usize * coarse_h as usize;
        if coarse_h_slope_strata_litter.len() != expected_coarse {
            return Err(TerrainError::LengthMismatch {
                context: "upscale_tile_gpu",
                expected: expected_coarse,
                got: coarse_h_slope_strata_litter.len(),
            });
        }

        let out_w = coarse_w * subdivision;
        let out_h = coarse_h * subdivision;
        let out_len = out_w as usize * out_h as usize;
        let texel_size_m = coarse_cell_size / subdivision as f32;

        let uniforms = GpuMicroReliefUniforms {
            dims: [out_w, out_h, coarse_w, coarse_h],
            origin_scale: [origin_xz.x, origin_xz.y, texel_size_m, coarse_cell_size],
            params: [
                self.micro_amplitude_m,
                fold_seed_u64(self.seed) as f32,
                0.0,
                0.0,
            ],
            seed_bits: [fold_seed_u64(self.seed), 0, 0, 0],
        };

        let bgl = create_compute_bgl(
            device,
            "micro_relief_upsample_bgl",
            &[
                ComputeBinding::Uniform,
                ComputeBinding::StorageRo,
                ComputeBinding::StorageRo,
                ComputeBinding::StorageRw,
                ComputeBinding::StorageRw,
            ],
        );
        let pipes = create_compute_pipelines(
            device,
            "micro_relief_upsample",
            MICRO_RELIEF_UPSAMPLE_WGSL,
            &bgl,
            &["cs_micro_relief_upscale"],
            None,
        );
        let u_buf = create_uniform_buffer(device, "mr_u", &uniforms);
        let w_buf = create_storage_init_buffer(
            device,
            "mr_weights",
            &self.weights,
            wgpu::BufferUsages::empty(),
        );
        let c_buf = create_storage_init_buffer(
            device,
            "mr_coarse",
            coarse_h_slope_strata_litter,
            wgpu::BufferUsages::empty(),
        );
        let d_bytes = (out_len * std::mem::size_of::<f32>()) as u64;
        let n_bytes = (out_len * std::mem::size_of::<[f32; 4]>()) as u64;
        let out_d_buf = create_storage_buffer(device, "mr_out_d", d_bytes, true);
        let out_n_buf = create_storage_buffer(device, "mr_out_n", n_bytes, true);
        let rb_d = create_readback_buffer(device, "mr_rb_d", d_bytes);
        let rb_n = create_readback_buffer(device, "mr_rb_n", n_bytes);

        let bg = create_buffer_bind_group(
            device,
            "mr_bg",
            &bgl,
            &[&u_buf, &w_buf, &c_buf, &out_d_buf, &out_n_buf],
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mr_enc"),
        });
        encode_compute_pass(
            &mut encoder,
            "mr_pass",
            &pipes[0],
            &[&bg],
            [out_w.div_ceil(8), out_h.div_ceil(8), 1],
        );
        encoder.copy_buffer_to_buffer(&out_d_buf, 0, &rb_d, 0, d_bytes);
        encoder.copy_buffer_to_buffer(&out_n_buf, 0, &rb_n, 0, n_bytes);
        queue.submit(Some(encoder.finish()));

        let mut height_deltas = Vec::with_capacity(out_len);
        read_mapped_pod_into(device, &rb_d, out_len, &mut height_deltas)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;
        let mut raw_normals: Vec<[f32; 4]> = Vec::with_capacity(out_len);
        read_mapped_pod_into(device, &rb_n, out_len, &mut raw_normals)
            .map_err(|e| TerrainError::BackendExecution(e.to_string()))?;

        let normals = raw_normals
            .into_iter()
            .map(|n| Vec3::new(n[0], n[1], n[2]).normalize_or(Vec3::Y))
            .collect();

        Ok(MicroReliefTileOutput {
            width: out_w,
            height: out_h,
            texel_size_m,
            height_deltas,
            normals,
        })
    }
}

/// GPU uniform layout matching [`MICRO_RELIEF_UPSAMPLE_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuMicroReliefUniforms {
    /// `[out_width, out_height, coarse_width, coarse_height]`
    pub dims: [u32; 4],
    /// `[origin_x, origin_z, texel_size_m, coarse_cell_size]`
    pub origin_scale: [f32; 4],
    /// `[micro_amplitude_m, 0.0, 0.0, 0.0]`
    pub params: [f32; 4],
    /// `[folded_seed_u32, 0, 0, 0]`
    pub seed_bits: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuMicroReliefUniforms>() == 64);

/// WGSL compute shader (`cs_micro_relief_upscale`) executing `InfiniteDiffusion`-style
/// multi-scale wavelet + anisotropic Gabor + Tiny-MLP micro-relief upsampling from
/// `1m` `(height, slope_deg, strata_hardness, root_litter)` to `2cm` `(micro_height_delta, micro_normal)`.
pub const MICRO_RELIEF_UPSAMPLE_WGSL: &str = r#"// MPL-2.0 Foreplay Terrain InfiniteDiffusion Tiny-MLP + Wavelet/Gabor Micro-Relief Upscaler
struct MicroReliefUniforms {
    dims: vec4<u32>,         // [out_w, out_h, coarse_w, coarse_h]
    origin_scale: vec4<f32>, // [origin_x, origin_z, texel_size_m, coarse_cell_size]
    params: vec4<f32>,       // [micro_amplitude_m, 0, 0, 0]
    seed_bits: vec4<u32>,    // [folded_seed_u32, 0, 0, 0]
};

@group(0) @binding(0) var<uniform> u_mr: MicroReliefUniforms;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> coarse_h_slope_strata_litter: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_deltas: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_normals: array<vec4<f32>>;

fn hash2_u32(ix: i32, iy: i32, seed: u32) -> u32 {
    var h: u32 = seed ^ (bitcast<u32>(ix) * 374761393u) ^ (bitcast<u32>(iy) * 668265263u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

fn sample_coarse(wx: f32, wz: f32) -> vec4<f32> {
    let cw = u_mr.dims.z;
    let ch = u_mr.dims.w;
    let cell = max(u_mr.origin_scale.w, 1e-4);
    let gx = clamp((wx - u_mr.origin_scale.x) / cell, 0.0, f32(cw - 1u));
    let gz = clamp((wz - u_mr.origin_scale.y) / cell, 0.0, f32(ch - 1u));
    let x0 = u32(floor(gx));
    let z0 = u32(floor(gz));
    let x1 = min(x0 + 1u, cw - 1u);
    let z1 = min(z0 + 1u, ch - 1u);
    let tx = gx - f32(x0);
    let tz = gz - f32(z0);
    let c00 = coarse_h_slope_strata_litter[z0 * cw + x0];
    let c10 = coarse_h_slope_strata_litter[z0 * cw + x1];
    let c01 = coarse_h_slope_strata_litter[z1 * cw + x0];
    let c11 = coarse_h_slope_strata_litter[z1 * cw + x1];
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), tz);
}

@compute @workgroup_size(8, 8, 1)
fn cs_micro_relief_upscale(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_mr.dims.x;
    let h = u_mr.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let wx = u_mr.origin_scale.x + f32(gid.x) * u_mr.origin_scale.z;
    let wz = u_mr.origin_scale.y + f32(gid.y) * u_mr.origin_scale.z;
    let coarse = sample_coarse(wx, wz);

    var x_in: array<f32, 14>;
    let freqs = array<f32, 4>(3.5, 11.0, 31.0, 78.0);
    for (var b: u32 = 0u; b < 4u; b = b + 1u) {
        let px = wx * freqs[b];
        let pz = wz * freqs[b];
        x_in[b * 2u] = sin(px + pz * 0.37) * cos(pz * 0.81);
        x_in[b * 2u + 1u] = cos(px * 0.73 - pz) * sin(px * 0.41 + pz);
    }
    let norm_slope = clamp(coarse.y / 90.0, 0.0, 1.0);
    let norm_strata = clamp(coarse.z, 0.1, 1.0);
    let norm_litter = clamp(coarse.w, 0.0, 1.0);
    x_in[8] = tanh(coarse.x * 0.015);
    x_in[9] = norm_slope;
    x_in[10] = norm_strata;
    x_in[11] = norm_litter;
    x_in[12] = norm_slope * norm_strata;
    x_in[13] = norm_litter * (1.0 - norm_slope);

    let w1_off = 0u;
    let b1_off = 224u;
    let w2_off = 240u;
    let b2_off = 368u;
    let w3_off = 376u;
    let b3_off = 400u;
    let atom_off = 403u;
    let gabor_off = 659u;

    var h1: array<f32, 16>;
    for (var j: u32 = 0u; j < 16u; j = j + 1u) {
        var acc = weights[b1_off + j];
        for (var i: u32 = 0u; i < 14u; i = i + 1u) {
            acc = acc + x_in[i] * weights[w1_off + i * 16u + j];
        }
        h1[j] = tanh(acc);
    }

    var h2: array<f32, 8>;
    for (var j: u32 = 0u; j < 8u; j = j + 1u) {
        var acc = weights[b2_off + j];
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            acc = acc + h1[i] * weights[w2_off + i * 8u + j];
        }
        h2[j] = tanh(acc);
    }

    var out3: array<f32, 3>;
    for (var j: u32 = 0u; j < 3u; j = j + 1u) {
        var acc = weights[b3_off + j];
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
            acc = acc + h2[i] * weights[w3_off + i * 3u + j];
        }
        out3[j] = acc;
    }

    let gx = (wx * 12.5) - floor((wx * 12.5) / 16.0) * 16.0;
    let gz = (wz * 12.5) - floor((wz * 12.5) / 16.0) * 16.0;
    let x0 = u32(floor(gx)) % 16u;
    let z0 = u32(floor(gz)) % 16u;
    let x1 = (x0 + 1u) % 16u;
    let z1 = (z0 + 1u) % 16u;
    let tx = fract(gx);
    let tz = fract(gz);
    let sx = tx * tx * (3.0 - 2.0 * tx);
    let sz = tz * tz * (3.0 - 2.0 * tz);
    let dsx = 6.0 * tx * (1.0 - tx);
    let dsz = 6.0 * tz * (1.0 - tz);
    let a00 = weights[atom_off + z0 * 16u + x0];
    let a10 = weights[atom_off + z0 * 16u + x1];
    let a01 = weights[atom_off + z1 * 16u + x0];
    let a11 = weights[atom_off + z1 * 16u + x1];
    let r0 = mix(a00, a10, sx);
    let r1 = mix(a01, a11, sx);
    let atom_val = mix(r0, r1, sz);
    let atom_dx = ((a10 - a00) * (1.0 - sz) + (a11 - a01) * sz) * dsx * 12.5;
    let atom_dz = (r1 - r0) * dsz * 12.5;

    let s32 = u_mr.seed_bits.x;
    let band_freqs = array<f32, 2>(4.5, 16.0);
    let band_omegas = array<f32, 2>(9.0, 11.5);
    let band_amps = array<f32, 2>(0.55, 0.35);
    var gabor_val = 0.0;
    var gabor_dx = 0.0;
    var gabor_dz = 0.0;
    for (var b: u32 = 0u; b < 2u; b = b + 1u) {
        let cell_freq = band_freqs[b];
        let omega = band_omegas[b];
        let amp_w = band_amps[b];
        let px = wx * cell_freq;
        let pz = wz * cell_freq;
        let fx = floor(px);
        let fz = floor(pz);
        let ix = i32(fx);
        let iz = i32(fz);
        let band_seed = s32 + (b + 1u) * 7919u;
        let dict_w = 0.75 + 0.25 * weights[gabor_off + b * 16u];
        for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let h_cell = hash2_u32(ix + dx, iz + dz, band_seed);
                let jx = f32(h_cell & 65535u) * (1.0 / 65536.0);
                let jz = f32((h_cell >> 16u) & 65535u) * (1.0 / 65536.0);
                let rx = px - (fx + f32(dx) + jx);
                let rz = pz - (fz + f32(dz) + jz);
                let r2 = rx * rx + rz * rz;
                let theta_hash = (f32((h_cell >> 8u) & 255u) / 255.0) * 6.28318530718;
                let theta_strata = norm_strata * 1.1;
                let theta = mix(theta_strata, theta_hash, 0.2 + 0.8 * norm_litter);
                let c_th = cos(theta);
                let s_th = sin(theta);
                let proj = rx * c_th + rz * s_th;
                let env = exp(-3.6 * r2);
                let phase = proj * omega;
                let cp = cos(phase);
                let sp = sin(phase);
                let w_g = amp_w * dict_w;
                gabor_val = gabor_val + w_g * env * cp;
                let d_env_dx = -7.2 * rx * env;
                let d_env_dz = -7.2 * rz * env;
                gabor_dx = gabor_dx + w_g * (d_env_dx * cp - env * sp * omega * c_th) * cell_freq;
                gabor_dz = gabor_dz + w_g * (d_env_dz * cp - env * sp * omega * s_th) * cell_freq;
            }
        }
    }

    let rock_gain = clamp(
        (0.35 + 0.65 * (0.45 * norm_slope + 0.55 * norm_strata)) * (1.0 - 0.55 * norm_litter) + 0.30 * norm_litter,
        0.15,
        1.25
    );
    let delta_raw = 0.48 * tanh(out3[0]) + 0.27 * atom_val + 0.25 * tanh(gabor_val);
    let amp = max(u_mr.params.x, 0.0);
    let delta = clamp(delta_raw * amp * rock_gain, -amp, amp);
    let grad_x = (0.38 * tanh(out3[1]) + 0.025 * atom_dx + 0.015 * gabor_dx) * rock_gain;
    let grad_z = (0.38 * tanh(out3[2]) + 0.025 * atom_dz + 0.015 * gabor_dz) * rock_gain;
    let n = normalize(vec3<f32>(-grad_x, 1.0, -grad_z));

    out_deltas[idx] = delta;
    out_normals[idx] = vec4<f32>(n, 0.0);
}
"#;

/// Backwards-compatible alias for [`MICRO_RELIEF_UPSAMPLE_WGSL`].
pub const MICRO_RELIEF_UPSCALER_WGSL: &str = MICRO_RELIEF_UPSAMPLE_WGSL;

// ---------------------------------------------------------------------------
// Wild Bet 7: Live "Drive & Sculpt" Session
// ---------------------------------------------------------------------------

/// Recorded local sculpt brush stroke inside [`LiveDriveSculptSession`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SculptBrushStroke {
    pub center_xz: Vec2,
    pub radius_m: f32,
    pub delta_m: f32,
}

/// Column-major `parry3d` / `rapier3d::geometry::HeightField` patch ready for physics hot-swap.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RapierHeightfieldPatch {
    /// Grid samples along Z (`height`).
    pub nrows: usize,
    /// Grid samples along X (`width`).
    pub ncols: usize,
    /// Column-major `(row_z, col_x)` elevations (`heights[iz + ix * nrows]`).
    pub heights: Vec<f32>,
    /// World-space total extent `[extent_x, 1.0, extent_z]` for `rapier3d::geometry::HeightField::new`.
    pub scale: Vec3,
    /// World-space XZ center `(center_x, 0.0, center_z)` for the physics collider body.
    pub center: Vec3,
}

/// Incremental dirty-chunk payload emitted by [`LiveDriveSculptSession::re_evaluate_dirty_region`].
#[derive(Clone, Debug, PartialEq)]
pub struct DirtyRegionUpdate {
    pub aabb_min: Vec2,
    pub aabb_max: Vec2,
    pub heightfield: HeightField,
    pub roadside: RoadsideField,
    pub scatter_points: Vec<ScatterPoint>,
    pub rapier_heightfield: RapierHeightfieldPatch,
    pub foliage_instances: Vec<GpuFoliageInstance>,
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub full_cache_hit: bool,
    pub eval_time_us: u64,
}

type CachedCorridors = (
    MerkleHash,
    RoadWidthProfile,
    Vec<(CatmullRomSpline3D, SplineCorridorConfig)>,
);

/// Live "Drive & Sculpt" session combining [`TerrainGraph`], [`GraphCache`], dirty chunk AABB
/// tracking, and sub-millisecond dirty-only cache-hit slicing for `rapier3d` + `gpu_foliage_cull`.
#[derive(Clone, Debug)]
pub struct LiveDriveSculptSession {
    graph: TerrainGraph,
    cache: GraphCache,
    dirty_aabb: Option<(Vec2, Vec2)>,
    last_region: Option<(Vec2, Vec2)>,
    cached_world: Option<Arc<TerrainChunkOutput>>,
    cached_hash: Option<MerkleHash>,
    cached_corridors: Option<CachedCorridors>,
    applied_strokes: Vec<SculptBrushStroke>,
    pending_strokes: Vec<SculptBrushStroke>,
    scatter_spacing_m: f32,
}

impl LiveDriveSculptSession {
    /// Create a live drive & sculpt session around `graph`.
    #[must_use]
    pub fn new(graph: TerrainGraph) -> Self {
        let full_min = graph.bounds_min;
        let full_max = full_min + Vec2::splat(graph.world_size_m);
        Self {
            graph,
            cache: GraphCache::new(),
            dirty_aabb: Some((full_min, full_max)),
            last_region: None,
            cached_world: None,
            cached_hash: None,
            cached_corridors: None,
            applied_strokes: Vec::new(),
            pending_strokes: Vec::new(),
            scatter_spacing_m: 12.0,
        }
    }

    /// Borrow the underlying [`TerrainGraph`].
    #[must_use]
    pub const fn graph(&self) -> &TerrainGraph {
        &self.graph
    }

    /// Mutably borrow the underlying [`TerrainGraph`] and optionally mark a dirty XZ AABB.
    pub fn graph_mut(&mut self) -> &mut TerrainGraph {
        &mut self.graph
    }

    /// Borrow the lazy [`GraphCache`].
    #[must_use]
    pub const fn cache(&self) -> &GraphCache {
        &self.cache
    }

    /// Current dirty chunk AABB `(min_xz, max_xz)`, if any.
    #[must_use]
    pub const fn dirty_aabb(&self) -> Option<(Vec2, Vec2)> {
        self.dirty_aabb
    }

    /// Mark an explicit world-space XZ AABB dirty for the next incremental re-evaluation.
    pub fn mark_dirty_aabb(&mut self, min_xz: Vec2, max_xz: Vec2) {
        let lo = min_xz.min(max_xz);
        let hi = min_xz.max(max_xz);
        self.dirty_aabb = Some(match self.dirty_aabb {
            Some((cur_lo, cur_hi)) => (cur_lo.min(lo), cur_hi.max(hi)),
            None => (lo, hi),
        });
    }

    /// Edit a [`TerrainNodeKind::RoadNetwork`] node in place and dirty only the road corridor AABB.
    pub fn update_road_node(&mut self, road_node: NodeId, cfg: RoadNetworkConfig) -> Result<()> {
        let mut lo = Vec2::splat(f32::INFINITY);
        let mut hi = Vec2::splat(f32::NEG_INFINITY);
        if let TerrainNodeKind::RoadNetwork(prev) = &self.graph.get_node(road_node)?.kind {
            for &wp in &prev.waypoints {
                lo = lo.min(wp);
                hi = hi.max(wp);
            }
        }
        for &wp in &cfg.waypoints {
            lo = lo.min(wp);
            hi = hi.max(wp);
        }
        let pad = cfg.road_half_width_m + cfg.shoulder_width_m + cfg.ditch_width_m + 18.0;
        self.graph
            .set_node_kind(road_node, TerrainNodeKind::RoadNetwork(cfg))?;
        if lo.x.is_finite() && hi.x.is_finite() {
            self.mark_dirty_aabb(lo - Vec2::splat(pad), hi + Vec2::splat(pad));
        }
        Ok(())
    }

    /// Queue a local radial sculpt brush delta and expand `dirty_aabb`.
    pub fn apply_sculpt_brush(&mut self, center_xz: Vec2, radius_m: f32, delta_m: f32) {
        let r = radius_m.max(0.5);
        let stroke = SculptBrushStroke {
            center_xz,
            radius_m: r,
            delta_m,
        };
        self.pending_strokes.push(stroke);
        self.mark_dirty_aabb(center_xz - Vec2::splat(r), center_xz + Vec2::splat(r));
    }

    /// Re-evaluate the currently tracked dirty region (or hit cache for the active window
    /// in sub-millisecond time when nothing changed).
    pub fn re_evaluate_dirty_region(
        &mut self,
        backend: &dyn TerrainComputeBackend,
    ) -> Result<DirtyRegionUpdate> {
        let default_win = self.last_region.unwrap_or_else(|| {
            let lo = self.graph.bounds_min;
            let hi = lo + Vec2::splat(self.graph.world_size_m);
            (lo, hi)
        });
        let (min_xz, max_xz) = self.dirty_aabb.unwrap_or(default_win);
        self.re_evaluate_region(min_xz, max_xz, backend)
    }

    /// Re-evaluate an explicit world XZ region `[min_xz, max_xz]` incrementally through
    /// `GraphCache` and dirty-AABB local sculpting, returning `rapier3d` + `gpu_foliage_cull` payloads.
    pub fn re_evaluate_region(
        &mut self,
        min_xz: Vec2,
        max_xz: Vec2,
        backend: &dyn TerrainComputeBackend,
    ) -> Result<DirtyRegionUpdate> {
        let t0 = Instant::now();
        let target_node = self.graph.find_output_node()?;
        let cur_hash = self.graph.node_merkle_hash(target_node)?;

        let (cache_hits, cache_misses, full_cache_hit) =
            if self.cached_hash == Some(cur_hash) && self.cached_world.is_some() {
                // Fast sub-millisecond dirty-only cache hit path: skip full DAG re-evaluation!
                let hits = self.graph.node_count();
                let clean = if self.pending_strokes.is_empty() {
                    true
                } else {
                    if let Some(world_arc) = self.cached_world.as_mut() {
                        let world_mut = Arc::make_mut(world_arc);
                        let pending = std::mem::take(&mut self.pending_strokes);
                        for stroke in &pending {
                            apply_stroke_to_heightfield(&mut world_mut.heightfield, *stroke);
                        }
                        self.applied_strokes.extend(pending);
                    }
                    false
                };
                (hits, 0_usize, clean)
            } else {
                // Evaluate DAG lazily via GraphCache (upstream unchanged nodes hit cache!).
                let report = self
                    .graph
                    .evaluate_node(target_node, &mut self.cache, backend)?;
                let mut world = (*report.output).clone();
                if !self.pending_strokes.is_empty() {
                    let pending = std::mem::take(&mut self.pending_strokes);
                    self.applied_strokes.extend(pending);
                }
                for &stroke in &self.applied_strokes {
                    apply_stroke_to_heightfield(&mut world.heightfield, stroke);
                }
                self.cached_world = Some(Arc::new(world));
                self.cached_hash = Some(cur_hash);
                (report.hits, report.misses, false)
            };

        if self
            .cached_corridors
            .as_ref()
            .is_none_or(|(h, _, _)| *h != cur_hash)
        {
            let (profile, corridors) = compile_graph_corridors(&self.graph);
            self.cached_corridors = Some((cur_hash, profile, corridors));
        }
        let (_, road_profile, corridors) =
            self.cached_corridors.as_ref().expect("corridors populated");

        let world = self
            .cached_world
            .as_ref()
            .ok_or_else(|| TerrainError::BackendExecution("missing cached world output".into()))?;

        let update = extract_dirty_region_update(
            world,
            min_xz,
            max_xz,
            self.scatter_spacing_m,
            road_profile,
            corridors,
            cache_hits,
            cache_misses,
            full_cache_hit,
            t0.elapsed().as_micros() as u64,
        )?;
        self.last_region = Some((update.aabb_min, update.aabb_max));
        self.dirty_aabb = None;
        Ok(update)
    }
}

fn compile_graph_corridors(
    graph: &TerrainGraph,
) -> (
    RoadWidthProfile,
    Vec<(CatmullRomSpline3D, SplineCorridorConfig)>,
) {
    let mut profile = RoadWidthProfile::default();
    let mut corridors = Vec::new();
    for id in graph.node_ids() {
        let Ok(node) = graph.get_node(id) else {
            continue;
        };
        match &node.kind {
            TerrainNodeKind::RoadNetwork(cfg) => {
                profile = RoadWidthProfile::from(cfg);
                if cfg.waypoints.len() >= 2 {
                    let pts3: Vec<Vec3> = cfg
                        .waypoints
                        .iter()
                        .map(|p| Vec3::new(p.x, 0.0, p.y))
                        .collect();
                    corridors.push((
                        CatmullRomSpline3D::new(pts3, false),
                        SplineCorridorConfig {
                            core_half_width: cfg.road_half_width_m.max(0.5),
                            embankment_width: (cfg.shoulder_width_m + cfg.ditch_width_m).max(0.5),
                            mode: CorridorMode::ExcludeWithEmbankmentFalloff,
                            sample_step: 1.5,
                            use_2d_xz_distance: true,
                            min_density_threshold: 0.01,
                            embankment_scale_min: 0.65,
                            embankment_biome_tag: None,
                        },
                    ));
                }
            }
            TerrainNodeKind::SRiver(cfg) if cfg.waypoints.len() >= 2 => {
                let pts3: Vec<Vec3> = cfg
                    .waypoints
                    .iter()
                    .map(|p| Vec3::new(p.x, 0.0, p.y))
                    .collect();
                corridors.push((
                    CatmullRomSpline3D::new(pts3, false),
                    SplineCorridorConfig {
                        core_half_width: (cfg.channel_width_m * 0.5).max(0.5),
                        embankment_width: cfg.bank_shoulder_m.max(1.0),
                        mode: CorridorMode::ExcludeWithEmbankmentFalloff,
                        sample_step: 2.0,
                        use_2d_xz_distance: true,
                        min_density_threshold: 0.01,
                        embankment_scale_min: 0.65,
                        embankment_biome_tag: None,
                    },
                ));
            }
            _ => {}
        }
    }
    (profile, corridors)
}

fn apply_stroke_to_heightfield(hf: &mut HeightField, stroke: SculptBrushStroke) {
    let r = stroke.radius_m.max(0.5);
    let r_sq = r * r;
    let w = hf.width as i32;
    let h = hf.height as i32;
    let x0 = (((stroke.center_xz.x - r - hf.bounds_min.x) / hf.cell_size).floor() as i32)
        .clamp(0, w - 1);
    let x1 =
        (((stroke.center_xz.x + r - hf.bounds_min.x) / hf.cell_size).ceil() as i32).clamp(0, w - 1);
    let z0 = (((stroke.center_xz.y - r - hf.bounds_min.y) / hf.cell_size).floor() as i32)
        .clamp(0, h - 1);
    let z1 =
        (((stroke.center_xz.y + r - hf.bounds_min.y) / hf.cell_size).ceil() as i32).clamp(0, h - 1);

    for gz in z0..=z1 {
        let wz = hf.bounds_min.y + gz as f32 * hf.cell_size;
        for gx in x0..=x1 {
            let wx = hf.bounds_min.x + gx as f32 * hf.cell_size;
            let dx = wx - stroke.center_xz.x;
            let dz = wz - stroke.center_xz.y;
            let d_sq = dx * dx + dz * dz;
            if d_sq < r_sq {
                let t = 1.0 - libm::sqrtf(d_sq) / r;
                let w_falloff = t * t * (3.0 - 2.0 * t);
                let idx = gz as usize * hf.width as usize + gx as usize;
                hf.data[idx] += stroke.delta_m * w_falloff;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_dirty_region_update(
    world: &TerrainChunkOutput,
    min_xz: Vec2,
    max_xz: Vec2,
    scatter_spacing_m: f32,
    road_profile: &RoadWidthProfile,
    corridors: &[(CatmullRomSpline3D, SplineCorridorConfig)],
    cache_hits: usize,
    cache_misses: usize,
    full_cache_hit: bool,
    eval_time_us: u64,
) -> Result<DirtyRegionUpdate> {
    let hf = &world.heightfield;
    let lo = min_xz.min(max_xz);
    let hi = min_xz.max(max_xz);
    let max_x_i = (hf.width - 1) as i32;
    let max_z_i = (hf.height - 1) as i32;

    let gx0 = (((lo.x - hf.bounds_min.x) / hf.cell_size).floor() as i32).clamp(0, max_x_i);
    let gz0 = (((lo.y - hf.bounds_min.y) / hf.cell_size).floor() as i32).clamp(0, max_z_i);
    let gx1 = (((hi.x - hf.bounds_min.x) / hf.cell_size).ceil() as i32).clamp(gx0, max_x_i);
    let gz1 = (((hi.y - hf.bounds_min.y) / hf.cell_size).ceil() as i32).clamp(gz0, max_z_i);

    let sub_w = (gx1 - gx0 + 1).max(2).min(hf.width as i32) as u32;
    let sub_h = (gz1 - gz0 + 1).max(2).min(hf.height as i32) as u32;
    let gx0 = (gx0 as u32).min(hf.width - sub_w);
    let gz0 = (gz0 as u32).min(hf.height - sub_h);

    let patch_origin = hf.cell_world_pos(gx0, gz0);
    let mut sub_heights = Vec::with_capacity((sub_w * sub_h) as usize);
    let mut sub_roadside = Vec::with_capacity((sub_w * sub_h) as usize);
    let rf_match = world.roadside.width == hf.width && world.roadside.height == hf.height;

    for lz in 0..sub_h {
        let gz = gz0 + lz;
        for lx in 0..sub_w {
            let gx = gx0 + lx;
            let idx = gz as usize * hf.width as usize + gx as usize;
            sub_heights.push(hf.data[idx]);
            sub_roadside.push(if rf_match {
                world.roadside.cells[idx]
            } else {
                RoadsideCell::default()
            });
        }
    }

    let patch_hf = HeightField::from_data(sub_w, sub_h, patch_origin, hf.cell_size, sub_heights)?;
    let patch_rf = RoadsideField {
        width: sub_w,
        height: sub_h,
        cells: sub_roadside,
    };

    // Build column-major parry3d / rapier3d HeightField layout: heights[iz + ix * nrows].
    let nrows = sub_h as usize;
    let ncols = sub_w as usize;
    let mut col_major = vec![0.0_f32; nrows * ncols];
    for ix in 0..ncols {
        for iz in 0..nrows {
            col_major[iz + ix * nrows] = patch_hf.data[iz * ncols + ix];
        }
    }
    let ext = patch_hf.world_extent();
    let center_xz = patch_origin + ext * 0.5;
    let rapier_heightfield = RapierHeightfieldPatch {
        nrows,
        ncols,
        heights: col_major,
        scale: Vec3::new(ext.x.max(hf.cell_size), 1.0, ext.y.max(hf.cell_size)),
        center: Vec3::new(center_xz.x, 0.0, center_xz.y),
    };

    // Local dirty-region scatter routed through `roadside` + `pcg_graph`.
    let step = ((scatter_spacing_m.max(hf.cell_size) / hf.cell_size).round() as u32).max(2);
    let mut candidate_scatter = Vec::new();
    let gx_end = gx0 + sub_w;
    let gz_end = gz0 + sub_h;

    for gz in gz0..gz_end {
        if !gz.is_multiple_of(step) {
            continue;
        }
        for gx in gx0..gx_end {
            if !gx.is_multiple_of(step) {
                continue;
            }
            let idx = gz as usize * hf.width as usize + gx as usize;
            let rc = if rf_match {
                world.roadside.cells[idx]
            } else {
                RoadsideCell::default()
            };
            let zone = classify_roadside_zone(rc, road_profile);
            if zone == RoadsideZone::TravelledWay {
                continue;
            }

            let hash = hash2_u32(gx as i32, gz as i32, 0x5CA7_7E12);
            let roll = (hash & 0xFF) as f32 / 255.0;
            let (kind, s_min, s_max, density_weight) = match zone {
                RoadsideZone::TravelledWay => continue,
                RoadsideZone::VergeShoulder => {
                    if roll > 0.25 {
                        continue;
                    }
                    (RoadsideScatterKind::CrackWeed, 0.35, 0.65, 0.55)
                }
                RoadsideZone::DrainageDitch => {
                    if roll > 0.65 {
                        continue;
                    }
                    (RoadsideScatterKind::DitchReedFern, 0.60, 1.15, 0.75)
                }
                RoadsideZone::CutOrFillSlope => {
                    if roll > 0.45 {
                        continue;
                    }
                    if rc.cut_fill_delta > 0.15 {
                        (RoadsideScatterKind::CutTalusBoulder, 0.55, 1.25, 0.70)
                    } else {
                        (RoadsideScatterKind::FillRiprapShrub, 0.60, 1.20, 0.75)
                    }
                }
                RoadsideZone::ForestEcotone => (
                    RoadsideScatterKind::EcotoneUnderstory,
                    0.75,
                    1.35,
                    rc.zone_blend.clamp(0.45, 1.0),
                ),
                RoadsideZone::Wilderness => (
                    RoadsideScatterKind::WildernessTree,
                    0.85,
                    1.45,
                    rc.zone_blend.clamp(0.5, 1.0),
                ),
            };

            let jitter_x = (((hash & 0xFF) as f32) / 255.0 - 0.5) * hf.cell_size * 0.8;
            let jitter_z = ((((hash >> 8) & 0xFF) as f32) / 255.0 - 0.5) * hf.cell_size * 0.8;
            let wp = hf.cell_world_pos(gx, gz) + Vec2::new(jitter_x, jitter_z);
            let y = hf.sample_bilinear(wp);
            let normal = hf.normal_at(wp);
            let scale_t = ((hash >> 16) & 0xFF) as f32 / 255.0;
            let scale = s_min + (s_max - s_min) * scale_t;
            let yaw_rad = (((hash >> 24) & 0xFF) as f32 / 255.0) * std::f32::consts::TAU;

            candidate_scatter.push(ScatterPoint {
                position: Vec3::new(wp.x, y, wp.y),
                normal,
                scale,
                yaw_rad,
                kind_id: kind.kind_id(),
                density_weight,
            });
        }
    }

    // Route through `pcg_graph`: slope filter -> spline corridor carving -> spatial-hashed pruning.
    let mut pcg_pts = to_pcg_points(&candidate_scatter);
    pcg_pts = filter_by_slope_and_altitude(
        pcg_pts,
        &SlopeAltitudeFilter {
            min_altitude: -10_000.0,
            max_altitude: 10_000.0,
            min_steepness_rad: 0.0,
            max_steepness_rad: 42.0_f32.to_radians(),
            altitude_falloff: 0.0,
            steepness_falloff_rad: 0.0,
            min_density_threshold: 0.01,
        },
    );
    for (spline, cfg) in corridors {
        pcg_pts = carve_spline_corridor(pcg_pts, spline, cfg);
    }
    pcg_pts = self_prune_bounds(
        pcg_pts,
        &SelfPruneConfig {
            space: PruneSpace::XzPlanar,
            priority: PrunePriority::LargestBoundsFirst,
            clearance_scale: 0.75,
            min_cell_size: 0.5,
        },
    );

    let mut scatter_points = Vec::with_capacity(pcg_pts.len());
    let mut foliage_instances = Vec::with_capacity(pcg_pts.len());
    for pt in pcg_pts {
        let normal = hf.normal_at(Vec2::new(pt.position.x, pt.position.z));
        let kind_id = match pt.biome_tag.as_str() {
            "roadside_crack_weed" => RoadsideScatterKind::CrackWeed.kind_id(),
            "roadside_ditch_reed" => RoadsideScatterKind::DitchReedFern.kind_id(),
            "roadside_cut_talus" => RoadsideScatterKind::CutTalusBoulder.kind_id(),
            "roadside_fill_riprap" => RoadsideScatterKind::FillRiprapShrub.kind_id(),
            "roadside_ecotone_shrub" => RoadsideScatterKind::EcotoneUnderstory.kind_id(),
            _ => RoadsideScatterKind::WildernessTree.kind_id(),
        };
        let scale = pt.scale.x;
        scatter_points.push(ScatterPoint {
            position: pt.position,
            normal,
            scale,
            yaw_rad: pt.rotation_yaw,
            kind_id,
            density_weight: pt.density,
        });
        let mut gpu_inst = GpuFoliageInstance::new(
            pt.position.to_array(),
            scale,
            pt.bounds_radius.max(0.25),
            pt.rotation_yaw,
            kind_id,
        );
        gpu_inst.species_flags[3] = pt.seed as u32;
        foliage_instances.push(gpu_inst);
    }

    Ok(DirtyRegionUpdate {
        aabb_min: patch_origin,
        aabb_max: patch_hf.bounds_max(),
        heightfield: patch_hf,
        roadside: patch_rf,
        scatter_points,
        rapier_heightfield,
        foliage_instances,
        cache_hits,
        cache_misses,
        full_cache_hit,
        eval_time_us,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_pool::{CpuParallelBackend, validate_wgsl_naga};

    #[test]
    fn compact_world_seed_under_10kb_and_exact_roundtrip() {
        let seed = CompactWorldSeed::demo_open_world(4242);
        let bytes = seed.to_seed_bytes().unwrap();
        assert!(
            bytes.len() < MAX_COMPACT_WORLD_SEED_BYTES,
            "full multi-node AAA world seed exceeded 10 KB: {} bytes",
            bytes.len()
        );
        assert!(
            bytes.len() < 5120,
            "expected compact seed well under 5 KB, got {} bytes",
            bytes.len()
        );

        let decoded = CompactWorldSeed::from_seed_bytes(&bytes).unwrap();
        assert_eq!(seed, decoded);

        // Corrupt payload detection
        let mut bad = bytes.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0x55;
        assert!(CompactWorldSeed::from_seed_bytes(&bad).is_err());
        assert!(CompactWorldSeed::from_seed_bytes(b"BADMAGIC").is_err());
    }

    #[test]
    fn micro_relief_upscaler_under_64kb_deterministic_and_wgsl_valid() {
        let summary =
            validate_wgsl_naga("micro_relief_upsample", MICRO_RELIEF_UPSAMPLE_WGSL).unwrap();
        assert_eq!(summary.entry_points, vec!["cs_micro_relief_upscale"]);
        assert_eq!(MICRO_RELIEF_UPSCALER_WGSL, MICRO_RELIEF_UPSAMPLE_WGSL);

        let upscaler = MicroReliefWaveletUpscaler::new(909);
        assert!(upscaler.weights.len() <= MAX_MICRO_RELIEF_WEIGHTS);
        assert!(
            upscaler.weight_bytes() < 65_536,
            "weight table must be < 64 KB, got {} bytes",
            upscaler.weight_bytes()
        );

        let s1 = upscaler.eval_sample_with_litter(Vec2::new(12.34, 56.78), 42.0, 58.0, 0.90, 0.25);
        let s2 = upscaler.eval_sample_with_litter(Vec2::new(12.34, 56.78), 42.0, 58.0, 0.90, 0.25);
        let s_no_litter = upscaler.eval_sample(Vec2::new(12.34, 56.78), 42.0, 58.0, 0.90);
        assert_eq!(s1, s2);
        assert_ne!(s1, s_no_litter);
        assert!(s1.micro_height_delta.abs() <= upscaler.micro_amplitude_m + 1e-6);
        assert!(s1.micro_normal.is_normalized());
        assert!(s1.micro_normal.y > 0.2);

        // Upscale 1m/texel grid by 50x -> 2cm/texel
        let mut hf = HeightField::new(8, 8, Vec2::ZERO, 1.0).unwrap();
        for z in 0..8 {
            for x in 0..8 {
                hf.set(x, z, x as f32 * 0.6 + z as f32 * 0.2);
            }
        }
        let strata = StrataStack::default();
        let tile = upscaler
            .upscale_tile(&hf, Some(&strata), [2, 2], 1, 50)
            .unwrap();
        assert_eq!(tile.width, 50);
        assert_eq!(tile.height, 50);
        assert!((tile.texel_size_m - 0.02).abs() < 1e-6);
        assert_eq!(tile.height_deltas.len(), 2500);
        assert_eq!(tile.normals.len(), 2500);

        // Live Metal/wgpu GPU vs CPU parity test for MICRO_RELIEF_UPSAMPLE_WGSL
        if let Some((device, queue)) = crate::gpu_pool::try_create_default_wgpu_device() {
            let cw = 4_u32;
            let ch = 4_u32;
            let subdiv = 10_u32;
            let mut coarse = Vec::with_capacity((cw * ch) as usize);
            for z in 0..ch {
                for x in 0..cw {
                    coarse.push([
                        20.0 + x as f32 * 1.5 + z as f32 * 0.5,
                        35.0 + x as f32 * 4.0,
                        0.4 + 0.1 * z as f32,
                        (x as f32 * 0.25).clamp(0.0, 1.0),
                    ]);
                }
            }
            let gpu_tile = upscaler
                .upscale_tile_gpu(&device, &queue, &coarse, cw, ch, Vec2::ZERO, 1.0, subdiv)
                .unwrap();
            assert_eq!(gpu_tile.width, cw * subdiv);
            assert_eq!(gpu_tile.height, ch * subdiv);

            let mut max_d_err = 0.0_f32;
            let mut max_n_err = 0.0_f32;
            for z in 0..gpu_tile.height {
                let wz = z as f32 * gpu_tile.texel_size_m;
                for x in 0..gpu_tile.width {
                    let wx = x as f32 * gpu_tile.texel_size_m;
                    let gx = (wx / 1.0).clamp(0.0, (cw - 1) as f32);
                    let gz = (wz / 1.0).clamp(0.0, (ch - 1) as f32);
                    let x0 = libm::floorf(gx) as usize;
                    let z0 = libm::floorf(gz) as usize;
                    let x1 = (x0 + 1).min(cw as usize - 1);
                    let z1 = (z0 + 1).min(ch as usize - 1);
                    let tx = gx - x0 as f32;
                    let tz = gz - z0 as f32;
                    let c00 = coarse[z0 * cw as usize + x0];
                    let c10 = coarse[z0 * cw as usize + x1];
                    let c01 = coarse[z1 * cw as usize + x0];
                    let c11 = coarse[z1 * cw as usize + x1];
                    let mix4 = |k: usize| {
                        let a = c00[k] + (c10[k] - c00[k]) * tx;
                        let b = c01[k] + (c11[k] - c01[k]) * tx;
                        a + (b - a) * tz
                    };
                    let cpu_s = upscaler.eval_sample_with_litter(
                        Vec2::new(wx, wz),
                        mix4(0),
                        mix4(1),
                        mix4(2),
                        mix4(3),
                    );
                    let idx = z as usize * gpu_tile.width as usize + x as usize;
                    max_d_err = max_d_err
                        .max((gpu_tile.height_deltas[idx] - cpu_s.micro_height_delta).abs());
                    max_n_err =
                        max_n_err.max((gpu_tile.normals[idx] - cpu_s.micro_normal).length());
                }
            }
            assert!(
                max_d_err < 1e-4,
                "MicroRelief GPU/CPU delta max_err = {max_d_err}"
            );
            assert!(
                max_n_err < 5e-4,
                "MicroRelief GPU/CPU normal max_err = {max_n_err}"
            );
        }
    }

    #[test]
    fn live_drive_sculpt_session_dirty_aabb_and_subms_cache_hits() {
        let mut graph = TerrainGraph::new(Vec2::ZERO, 256.0, ResolutionTier::Res256);
        let noise = graph.add_node(TerrainNodeKind::NoiseFbm(NoiseFbmConfig {
            noise: NoiseConfig {
                seed: 123,
                octaves: 3,
                amplitude: 25.0,
                ..Default::default()
            },
            base_height_m: 10.0,
        }));
        let road = graph.add_node(TerrainNodeKind::RoadNetwork(RoadNetworkConfig {
            waypoints: vec![Vec2::new(16.0, 128.0), Vec2::new(240.0, 128.0)],
            ..Default::default()
        }));
        let out = graph.add_node(TerrainNodeKind::Output(OutputConfig::default()));
        graph.connect(noise, road, 0).unwrap();
        graph.connect(road, out, 0).unwrap();

        let backend = CpuParallelBackend::new(2);
        let mut session = LiveDriveSculptSession::new(graph);

        // 1. Initial evaluation populates cache
        let r0 = session.re_evaluate_dirty_region(&backend).unwrap();
        assert_eq!(r0.cache_misses, 3);
        assert!(!r0.full_cache_hit);
        assert_eq!(
            r0.rapier_heightfield.heights.len(),
            r0.rapier_heightfield.nrows * r0.rapier_heightfield.ncols
        );
        assert_eq!(r0.foliage_instances.len(), r0.scatter_points.len());
        assert!(
            !r0.scatter_points.is_empty(),
            "expected ecological scatter points outside roadway"
        );
        assert!(
            r0.scatter_points
                .iter()
                .all(|pt| RoadsideScatterKind::from_kind_id(pt.kind_id).is_some()),
            "expected all scatter points to carry valid RoadsideScatterKind kind_ids"
        );
        assert!(
            r0.scatter_points
                .iter()
                .filter(|pt| (16.0..=240.0).contains(&pt.position.x))
                .all(|pt| (pt.position.z - 128.0).abs() > 4.5),
            "expected zero foliage inside TravelledWay roadway core along road span"
        );

        // 2. Local sculpt stroke in small AABB updates heightfield & clears dirty AABB fast
        session.apply_sculpt_brush(Vec2::new(64.0, 64.0), 14.0, 6.0);
        assert!(session.dirty_aabb().is_some());
        let r_sculpt = session.re_evaluate_dirty_region(&backend).unwrap();
        assert!(session.dirty_aabb().is_none());
        assert_eq!(r_sculpt.cache_misses, 0);
        assert!(
            r_sculpt.heightfield.sample_bilinear(Vec2::new(64.0, 64.0))
                > r0.heightfield.sample_bilinear(Vec2::new(64.0, 64.0)) + 4.0
        );

        // 3. Repeated clean query hits cache in sub-millisecond time (< 1000 us; typically < 100 us)
        let r_hit = session.re_evaluate_dirty_region(&backend).unwrap();
        assert!(r_hit.full_cache_hit);
        assert_eq!(r_hit.cache_misses, 0);
        assert!(
            r_hit.eval_time_us < 1000,
            "expected sub-millisecond dirty-only cache hit, took {} us",
            r_hit.eval_time_us
        );

        // 4. Editing downstream road hits upstream noise node in GraphCache!
        session
            .update_road_node(
                road,
                RoadNetworkConfig {
                    waypoints: vec![Vec2::new(16.0, 144.0), Vec2::new(240.0, 144.0)],
                    ..Default::default()
                },
            )
            .unwrap();
        let r_road = session.re_evaluate_dirty_region(&backend).unwrap();
        assert_eq!(r_road.cache_hits, 1, "noise node must hit GraphCache");
        assert_eq!(r_road.cache_misses, 2, "road + output re-evaluate");
    }

    #[test]
    fn moonshots_edge_cases_and_bounds() {
        // Empty graph seed still roundtrips cleanly
        let empty_seed = CompactWorldSeed {
            metadata: WorldSeedMetadata::default(),
            graph: TerrainGraph::default(),
            road_splines: Vec::new(),
            river_splines: Vec::new(),
        };
        let bytes = empty_seed.to_seed_bytes().unwrap();
        assert_eq!(
            CompactWorldSeed::from_seed_bytes(&bytes).unwrap(),
            empty_seed
        );
        assert!(empty_seed.serialized_byte_size().unwrap() < 1024);

        // Upscale tile invalid zero dimensions return InvalidDimensions
        let upscaler = MicroReliefWaveletUpscaler::default();
        let hf = HeightField::new(4, 4, Vec2::ZERO, 1.0).unwrap();
        assert!(matches!(
            upscaler.upscale_tile(&hf, None, [0, 0], 0, 50),
            Err(TerrainError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            upscaler.upscale_tile(&hf, None, [0, 0], 2, 0),
            Err(TerrainError::InvalidDimensions { .. })
        ));
    }
}
